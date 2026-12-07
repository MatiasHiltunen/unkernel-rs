//! Make a base-VM workspace visible at the same path inside an OCI rootfs.

use super::runtime::{BUSYBOX, ROOT, run_setup};
use crate::kwtty::ExecOptions;
use crate::vsock::VsockHost;
use std::sync::Arc;
use wasmtime::{Result, bail};

// Retain the mounted source directory across chroot. Procfs fd links resolve the
// open directory itself, so no image binary or copy of the workspace is needed.
// The inner script is another positional argument, never interpolated with a
// guest path into shell source.
const OPEN_SOURCE: &str = r#"
set -e
exec 3<"$1"
exec /run/kw-lower/bin/busybox chroot /mnt/oci \
    /proc/1/root/run/unkernel-rs/oci/busybox sh -c "$2" unkernel-oci-mount "$1"
"#;

const BIND_SOURCE: &str = r#"
set -e
busybox=/proc/1/root/run/unkernel-rs/oci/busybox
"$busybox" mkdir -p -- "$1"
cd -P "$1"
target=$(pwd -P)
case "$target" in
    /|/proc|/proc/*|/mnt|/mnt/oci|/mnt/oci/*|/run|/run/kw-lower|/run/kw-lower/*|/run/unkernel-rs|/run/unkernel-rs/*)
        printf 'OCI mount target resolves to reserved path: %s\n' "$target" >&2
        exit 1
        ;;
    /*) ;;
    *)
        printf 'OCI mount target is outside the image root: %s\n' "$target" >&2
        exit 1
        ;;
esac
exec "$busybox" mount -n --bind /proc/self/fd/3 .
"#;

/// Validate a public guest mount path before changing any mounts in the base VM.
/// Use Linux separators even when the host runs Windows.
pub(crate) fn validate_mount_path(guest_path: &str) -> Result<()> {
    let path = guest_path.trim_end_matches('/');
    if !path.starts_with('/')
        || path.len() < 2
        || path.contains('\0')
        || path[1..]
            .split('/')
            .any(|component| component.is_empty() || component == "." || component == "..")
    {
        bail!(
            "invalid OCI mount path {guest_path:?}: expected an absolute non-root path without empty, '.' or '..' components"
        );
    }
    for reserved in [ROOT, "/proc", "/run/kw-lower", "/run/unkernel-rs"] {
        if path == reserved
            || path
                .strip_prefix(reserved)
                .is_some_and(|suffix| suffix.starts_with('/'))
            || reserved
                .strip_prefix(path)
                .is_some_and(|suffix| suffix.starts_with('/'))
        {
            bail!("OCI mount path {guest_path:?} overlaps reserved guest path {reserved}");
        }
    }
    Ok(())
}

/// Bind an already mounted base-VM workspace into the OCI root filesystem.
/// The caller must first mount procfs at `/mnt/oci/proc`.
///
/// Creating and resolving the destination after chroot gives absolute image
/// symlinks their Linux meaning. Mounting onto the resolved cwd avoids following
/// the image path again when attaching the source directory.
pub(crate) fn bind_mount(vsock: &Arc<VsockHost>, guest_path: &str) -> Result<()> {
    validate_mount_path(guest_path)?;
    let mut opts = ExecOptions::new(
        BUSYBOX,
        [
            "sh",
            "-c",
            OPEN_SOURCE,
            "unkernel-oci-mount",
            guest_path,
            BIND_SOURCE,
        ],
    );
    opts.user = Some("root".to_string());
    opts.cwd = Some("/".to_string());
    opts.timeout_ms = Some(15_000);
    run_setup(
        vsock,
        &opts,
        &format!("bind workspace {guest_path:?} into OCI image"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_mount_paths_keep_their_public_names() {
        for path in [
            "/workspace",
            "/workspace/src",
            "/workspace/",
            "/mnt/data",
            "/project's work; $(touch nope)",
            "/run/project",
            "/processes",
        ] {
            validate_mount_path(path).unwrap();
        }
    }

    #[test]
    fn mount_paths_cannot_alias_the_image_root_or_bootstrap_paths() {
        for path in [
            "",
            "workspace",
            "/",
            "////",
            "//workspace",
            "/workspace/../mnt/oci",
            "/mnt/./oci",
            "/mnt//oci",
            "/workspace/\0",
            "/proc",
            "/proc/self/fd",
            "/mnt",
            "/mnt/oci",
            "/mnt/oci/",
            "/mnt/oci/work",
            "/run",
            "/run/kw-lower",
            "/run/kw-lower/bin",
            "/run/unkernel-rs/oci",
        ] {
            assert!(validate_mount_path(path).is_err(), "accepted {path:?}");
        }
    }
}
