//! Command preparation shared by captured, PTY, and streaming image sessions.

use super::OciImageConfig;
use crate::kwtty::{ExecOptions, exec_subprocess};
use crate::vsock::VsockHost;
use std::sync::Arc;
use wasmtime::{Result, bail};

pub(crate) const ROOT: &str = "/mnt/oci";
pub(crate) const BUSYBOX: &str = "/run/kw-lower/bin/busybox";
// The pinned base provides a static BusyBox even when the image has no shell.
// /proc/self/exe cannot be used here: BusyBox selects its applet by argv[0].
// Bind it to a real file first: with --distro none, /run/kw-lower is an
// absolute symlink to /, which would resolve back into the image after chroot.
pub(crate) const IMAGE_BUSYBOX: &str = "/proc/1/root/run/unkernel-rs/oci/busybox";

pub(crate) fn prepare_exec(image: &OciImageConfig, opts: &ExecOptions) -> Result<ExecOptions> {
    let user = opts
        .user
        .as_deref()
        .filter(|user| !user.is_empty())
        .or(image.user.as_deref())
        .unwrap_or("root");
    if !matches!(
        user,
        "root" | "0" | "root:root" | "root:0" | "0:root" | "0:0"
    ) {
        bail!(
            "OCI image commands currently support only root (0), requested user {user:?}; \
             explicitly set --user root or ExecOptions.user to override the image User"
        );
    }
    if opts.program.is_empty() || opts.program.contains('\0') {
        bail!("invalid OCI command program {:?}", opts.program);
    }
    let cwd = opts
        .cwd
        .as_deref()
        .or(image.working_dir.as_deref())
        .unwrap_or("/");
    if cwd.is_empty() || cwd.contains('\0') {
        bail!("invalid OCI working directory {cwd:?}");
    }

    let mut wrapped = opts.clone();
    wrapped.program = BUSYBOX.to_string();
    wrapped.args = vec![
        "chroot".into(),
        ROOT.into(),
        IMAGE_BUSYBOX.into(),
        "sh".into(),
        "-c".into(),
        // All caller-controlled values are positional parameters, never shell source.
        "CDPATH= cd -- \"$1\" || exit; shift; exec -- \"$@\"".into(),
        "unkernel-oci".into(),
        cwd.into(),
        opts.program.clone(),
    ];
    wrapped.args.extend(opts.args.iter().cloned());
    wrapped.user = Some("root".into());
    wrapped.cwd = Some("/".into());
    for (key, value) in &image.env {
        wrapped
            .env
            .entry(key.clone())
            .or_insert_with(|| value.clone());
    }
    Ok(wrapped)
}

/// Mount the guest services before any image command is started. Only proc is
/// bootstrapped outside the chroot; all other image paths resolve inside it.
pub(crate) fn prepare_guest(vsock: &Arc<VsockHost>) -> Result<()> {
    let mut proc = ExecOptions::new(
        BUSYBOX,
        [
            "sh",
            "-c",
            "set -e; \
             /run/kw-lower/bin/busybox mkdir -p /run/unkernel-rs/oci; \
             if [ ! -e /run/unkernel-rs/oci/busybox ]; then : > /run/unkernel-rs/oci/busybox; fi; \
             /run/kw-lower/bin/busybox mount -n --bind /run/kw-lower/bin/busybox /run/unkernel-rs/oci/busybox; \
             test ! -L /mnt/oci/proc && test -d /mnt/oci/proc && \
             exec /run/kw-lower/bin/busybox mount -t proc proc /mnt/oci/proc",
        ],
    );
    proc.user = Some("root".into());
    proc.cwd = Some("/".into());
    proc.timeout_ms = Some(15_000);
    run_setup(
        vsock,
        &proc,
        "mount OCI proc (the image /proc must be a directory)",
    )?;

    let script = format!(
        "set -e; \
         {IMAGE_BUSYBOX} mkdir -p /dev /sys /etc/ssl/certs; \
         {IMAGE_BUSYBOX} mount --rbind /proc/1/root/dev /dev; \
         {IMAGE_BUSYBOX} mount --rbind /proc/1/root/sys /sys; \
         if [ -f /proc/1/root/etc/resolv.conf ]; then \
           {IMAGE_BUSYBOX} cp /proc/1/root/etc/resolv.conf /etc/resolv.conf; \
         fi; \
         if [ -f /proc/1/root/etc/ssl/certs/ca-certificates.crt ]; then \
           {IMAGE_BUSYBOX} cat /proc/1/root/etc/ssl/certs/ca-certificates.crt >> /etc/ssl/certs/ca-certificates.crt; \
         fi"
    );
    let mut opts = ExecOptions::new(
        BUSYBOX,
        ["chroot", ROOT, IMAGE_BUSYBOX, "sh", "-c", &script],
    );
    opts.user = Some("root".into());
    opts.cwd = Some("/".into());
    opts.timeout_ms = Some(15_000);
    run_setup(vsock, &opts, "prepare OCI guest services")
}

pub(crate) fn run_setup(vsock: &Arc<VsockHost>, opts: &ExecOptions, action: &str) -> Result<()> {
    let result = exec_subprocess(vsock, opts)?;
    if result.exit_code != Some(0) || result.signal.is_some() {
        bail!(
            "{action} failed: {}{}",
            result.stderr_lossy(),
            result.stdout_lossy()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_command_uses_inner_cwd_and_explicit_environment_overrides() -> Result<()> {
        let image = OciImageConfig {
            working_dir: Some("/app".into()),
            env: [
                ("PATH".into(), "/custom/bin".into()),
                ("KEY".into(), "image".into()),
            ]
            .into(),
            ..Default::default()
        };
        let mut opts = ExecOptions::new("/app/program", ["a b", "'$(touch /bad)'", ""]);
        opts.env.insert("KEY".into(), "caller".into());
        opts.stdin = Some(b"input".to_vec());
        opts.timeout_ms = Some(123);
        let wrapped = prepare_exec(&image, &opts)?;
        assert_eq!(wrapped.program, BUSYBOX);
        assert_eq!(wrapped.cwd.as_deref(), Some("/"));
        assert_eq!(wrapped.args[7], "/app");
        assert_eq!(
            &wrapped.args[8..],
            &["/app/program", "a b", "'$(touch /bad)'", ""]
        );
        assert_eq!(wrapped.env["PATH"], "/custom/bin");
        assert_eq!(wrapped.env["KEY"], "caller");
        assert_eq!(wrapped.stdin, opts.stdin);
        assert_eq!(wrapped.timeout_ms, opts.timeout_ms);
        opts.cwd = Some("/override with ' quotes".into());
        assert_eq!(prepare_exec(&image, &opts)?.args[7], opts.cwd.unwrap());
        Ok(())
    }

    #[test]
    fn image_users_are_never_silently_elevated_to_root() -> Result<()> {
        let image = OciImageConfig {
            user: Some("1000".into()),
            ..Default::default()
        };
        let mut opts = ExecOptions::new("id", ["-u"]);
        assert!(
            prepare_exec(&image, &opts)
                .unwrap_err()
                .to_string()
                .contains("only root")
        );
        opts.user = Some("root".into());
        assert_eq!(prepare_exec(&image, &opts)?.user.as_deref(), Some("root"));
        opts.user = Some("nobody".into());
        assert!(prepare_exec(&OciImageConfig::default(), &opts).is_err());
        Ok(())
    }
}
