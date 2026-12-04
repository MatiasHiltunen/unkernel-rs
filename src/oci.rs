//! Zero-daemon OCI / Docker Registry v2 image puller & layer unpacker.
//!
//! Pulls public OCI/Docker images (Docker Hub, GHCR, Quay, Harbor) over HTTPS in pure Rust,
//! selects the `linux/arm64` (or requested architecture) manifest from multi-arch indexes,
//! unpacks gzip/plain tar layers with OCI whiteout handling into a local cache directory, and
//! returns the cached rootfs path ready to be mounted `:cow` at `/mnt/oci`.

use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use wasmtime::error::Context;
use wasmtime::{Result, bail, format_err};

pub(crate) mod metadata;
use metadata::{ImageMetadata, LINK_MODE};

const ACCEPT_MANIFEST: &str = concat!(
    "application/vnd.oci.image.index.v1+json, ",
    "application/vnd.docker.distribution.manifest.list.v2+json, ",
    "application/vnd.oci.image.manifest.v1+json, ",
    "application/vnd.docker.distribution.manifest.v2+json"
);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageRef {
    pub registry: String,
    pub repository: String,
    pub reference: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OciImageConfig {
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub working_dir: Option<String>,
}

#[derive(Debug, Clone)]
pub struct OciRootfs {
    pub rootfs_dir: PathBuf,
    pub config: OciImageConfig,
    pub from_cache: bool,
}

impl OciRootfs {
    pub(crate) fn metadata(&self) -> Option<ImageMetadata> {
        cfg!(windows).then(|| ImageMetadata::new(self.rootfs_dir.with_file_name("metadata")))
    }
}

/// Parse a Docker/OCI image reference (e.g. `alpine:3.21`, `python:3.13-alpine`, `ghcr.io/org/app:v1`).
pub fn parse_image_ref(raw: &str) -> Result<ImageRef> {
    let raw = raw.trim();
    if raw.is_empty() {
        bail!("empty OCI image reference");
    }

    // Split digest or tag
    let (name_part, reference) = if let Some((n, d)) = raw.split_once('@') {
        (n, d.to_string())
    } else if let Some(colon) = raw.rfind(':') {
        let after = &raw[colon + 1..];
        if !after.contains('/') {
            (&raw[..colon], after.to_string())
        } else {
            (raw, "latest".to_string())
        }
    } else {
        (raw, "latest".to_string())
    };

    let (registry, repository) = match name_part.split_once('/') {
        Some((first, rest))
            if first.contains('.') || first.contains(':') || first == "localhost" =>
        {
            let reg = if first == "docker.io" || first == "index.docker.io" {
                "registry-1.docker.io".to_string()
            } else {
                first.to_string()
            };
            let repo = if reg == "registry-1.docker.io" && !rest.contains('/') {
                format!("library/{rest}")
            } else {
                rest.to_string()
            };
            (reg, repo)
        }
        Some(_) => ("registry-1.docker.io".to_string(), name_part.to_string()),
        None => (
            "registry-1.docker.io".to_string(),
            format!("library/{name_part}"),
        ),
    };

    Ok(ImageRef {
        registry,
        repository,
        reference,
    })
}

fn parse_www_authenticate(header: &str) -> Option<(String, Option<String>, Option<String>)> {
    let rest = header
        .strip_prefix("Bearer ")
        .or_else(|| header.strip_prefix("bearer "))?;
    let mut realm = None;
    let mut service = None;
    let mut scope = None;
    for part in rest.split(',') {
        let part = part.trim();
        if let Some((k, v)) = part.split_once('=') {
            let val = v.trim().trim_matches('"').to_string();
            match k.trim() {
                "realm" => realm = Some(val),
                "service" => service = Some(val),
                "scope" => scope = Some(val),
                _ => {}
            }
        }
    }
    Some((realm?, service, scope))
}

fn fetch_bearer_token(www_auth: &str) -> Result<String> {
    let (realm, service, scope) = parse_www_authenticate(www_auth)
        .ok_or_else(|| format_err!("unsupported WWW-Authenticate header: {www_auth}"))?;
    let mut url = realm;
    let mut sep = if url.contains('?') { '&' } else { '?' };
    if let Some(svc) = service {
        url.push(sep);
        url.push_str("service=");
        url.push_str(&svc);
        sep = '&';
    }
    if let Some(sc) = scope {
        url.push(sep);
        url.push_str("scope=");
        url.push_str(&sc);
    }
    let resp = ureq::get(&url)
        .call()
        .map_err(|e| format_err!("OCI token request {url}: {e}"))?;
    let body: serde_json::Value = serde_json::from_reader(resp.into_reader())
        .map_err(|e| format_err!("OCI token JSON: {e}"))?;
    body.get("token")
        .or_else(|| body.get("access_token"))
        .and_then(|v| v.as_str())
        .map(ToString::to_string)
        .ok_or_else(|| format_err!("OCI token response missing token field"))
}

fn oci_get(url: &str, accept: Option<&str>, token: &mut Option<String>) -> Result<ureq::Response> {
    let make_req = |tok: &Option<String>| {
        let mut req = ureq::get(url);
        if let Some(a) = accept {
            req = req.set("Accept", a);
        }
        if let Some(t) = tok {
            req = req.set("Authorization", &format!("Bearer {t}"));
        }
        req
    };

    match make_req(token).call() {
        Ok(resp) => Ok(resp),
        Err(ureq::Error::Status(401, resp)) => {
            let www = resp
                .header("www-authenticate")
                .or_else(|| resp.header("WWW-Authenticate"))
                .ok_or_else(|| format_err!("401 from {url} without WWW-Authenticate header"))?;
            let new_tok = fetch_bearer_token(www)?;
            *token = Some(new_tok);
            make_req(token)
                .call()
                .map_err(|e| format_err!("OCI GET {url} after auth: {e}"))
        }
        Err(e) => Err(format_err!("OCI GET {url}: {e}")),
    }
}

/// Resolve directory links in the image's namespace, including absolute Linux
/// targets. No host filesystem operation is given an unresolved parent link.
fn layer_path(
    root: &Path,
    path: &Path,
    metadata: Option<&ImageMetadata>,
    follow_leaf: bool,
) -> Result<PathBuf> {
    let mut rel = PathBuf::new();
    let mut pending = path.to_owned();
    for _ in 0..=40 {
        let mut parts = pending.components();
        let mut redirect = None;
        while let Some(part) = parts.next() {
            match part {
                Component::RootDir => rel.clear(),
                Component::CurDir => {}
                Component::ParentDir => {
                    rel.pop();
                }
                Component::Prefix(_) => bail!("invalid Linux image path {}", path.display()),
                Component::Normal(name) => {
                    if cfg!(windows)
                        && (name.as_encoded_bytes().contains(&b':')
                            || name.as_encoded_bytes().ends_with(b".")
                            || name.as_encoded_bytes().ends_with(b" "))
                    {
                        bail!("invalid Windows backing filename {:?}", name);
                    }
                    rel.push(name);
                    if !follow_leaf && parts.as_path().as_os_str().is_empty() {
                        return Ok(rel);
                    }
                    let physical = root.join(&rel);
                    let target = if let Some(image) = metadata
                        && image.mode(&rel)? == Some(LINK_MODE)
                    {
                        Some(PathBuf::from(fs::read_to_string(&physical)?))
                    } else {
                        match fs::symlink_metadata(&physical) {
                            Ok(meta) if meta.is_symlink() => Some(fs::read_link(&physical)?),
                            Ok(_) => None,
                            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                            Err(e) => return Err(e.into()),
                        }
                    };
                    if let Some(target) = target {
                        rel.pop();
                        redirect = Some(target.join(parts.as_path()));
                        break;
                    }
                }
            }
        }
        let Some(next) = redirect else { return Ok(rel) };
        pending = next;
    }
    bail!(
        "too many directory links in OCI image path {}",
        path.display()
    )
}

fn remove_if_present(path: &Path) -> std::io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_dir() => fs::remove_dir_all(path),
        Ok(_) => fs::remove_file(path),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

// Whiteouts remove only lower layers, even when the tar puts the marker
// after new entries in the same directory.
fn remove_lower(
    root: &Path,
    rel: &Path,
    added: &HashSet<PathBuf>,
    metadata: Option<&ImageMetadata>,
) -> Result<()> {
    let path = root.join(rel);
    if added.contains(rel) {
        if fs::symlink_metadata(&path)?.is_dir() {
            for entry in fs::read_dir(path)? {
                remove_lower(root, &rel.join(entry?.file_name()), added, metadata)?;
            }
        }
    } else {
        remove_if_present(&path)?;
        if let Some(image) = metadata {
            remove_if_present(&image.record_path(rel)?)?;
            remove_if_present(&image.children_path(rel)?)?;
        }
    }
    Ok(())
}

fn unpack_layer_tar<R: Read>(
    reader: R,
    rootfs: &Path,
    metadata: Option<&ImageMetadata>,
) -> Result<()> {
    let mut archive = tar::Archive::new(reader);
    let mut added = HashSet::new();

    for entry in archive.entries()? {
        let mut entry = entry?;
        let raw_path = entry.path()?.into_owned();
        unpack_entry(&mut entry, &raw_path, rootfs, metadata, &mut added)
            .with_context(|| format!("unpack OCI entry {}", raw_path.display()))?;
    }
    Ok(())
}

fn unpack_entry<R: Read>(
    entry: &mut tar::Entry<'_, R>,
    raw_path: &Path,
    rootfs: &Path,
    metadata: Option<&ImageMetadata>,
    added: &mut HashSet<PathBuf>,
) -> Result<()> {
    let rel = layer_path(rootfs, raw_path, metadata, false)?;
    if rel.as_os_str().is_empty() {
        if entry.header().entry_type().is_dir()
            && let Some(image) = metadata
        {
            image.set_mode(&rel, entry.header().mode()? & 0o7777)?;
        }
        return Ok(());
    }

    // Handle OCI whiteouts (.wh.<name> and opaque dir .wh..wh..opq)
    if let Some(fname) = rel.file_name().and_then(|s| s.to_str()) {
        if fname == ".wh..wh..opq" {
            if let Some(parent) = rel.parent() {
                let dir = rootfs.join(parent);
                if dir.is_dir() {
                    for child in fs::read_dir(&dir)? {
                        remove_lower(rootfs, &parent.join(child?.file_name()), added, metadata)?;
                    }
                }
            }
            return Ok(());
        }
        if let Some(target_name) = fname.strip_prefix(".wh.") {
            if target_name.is_empty() || target_name == "." || target_name == ".." {
                bail!("invalid OCI whiteout {}", rel.display());
            }
            let target = rel.with_file_name(target_name);
            remove_lower(rootfs, &target, added, metadata)?;
            return Ok(());
        }
    }

    let dst = rootfs.join(&rel);
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }

    let etype = entry.header().entry_type();
    let mut mode = entry.header().mode()? & 0o7777;
    if etype.is_file() || etype.is_symlink() || etype.is_hard_link() {
        remove_if_present(&dst)?;
        if let Some(metadata) = metadata {
            remove_if_present(&metadata.children_path(&rel)?)?;
        }
    }
    if etype.is_dir() {
        if dst.symlink_metadata().is_ok_and(|meta| !meta.is_dir()) {
            fs::remove_file(&dst)?;
        }
        fs::create_dir_all(&dst)?;
    } else if etype.is_file() {
        let mut out = File::create_new(&dst)?;
        std::io::copy(entry, &mut out)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            out.set_permissions(fs::Permissions::from_mode(mode & 0o777))?;
        }
    } else if etype.is_symlink() {
        if metadata.is_some() {
            let target = entry
                .link_name_bytes()
                .ok_or_else(|| format_err!("missing OCI symlink target"))?;
            fs::write(&dst, &target)?;
            mode = LINK_MODE;
        } else {
            #[cfg(unix)]
            {
                let target = entry
                    .link_name()?
                    .ok_or_else(|| format_err!("missing OCI symlink target"))?;
                std::os::unix::fs::symlink(target, &dst)?;
            }
        }
    } else if etype.is_hard_link() {
        let link_target = entry
            .link_name()?
            .ok_or_else(|| format_err!("missing OCI hardlink target"))?;
        let rel_target = layer_path(rootfs, &link_target, metadata, false)?;
        let src = rootfs.join(&rel_target);
        if let Err(error) = fs::hard_link(&src, &dst) {
            if !fs::symlink_metadata(&src)?.is_file() {
                return Err(error.into());
            }
            fs::copy(&src, &dst)?;
        }
        if let Some(metadata) = metadata {
            mode = metadata
                .mode(&rel_target)?
                .ok_or_else(|| format_err!("missing OCI hardlink metadata"))?;
        }
    } else {
        return Ok(());
    }
    if let Some(metadata) = metadata {
        metadata.set_mode(&rel, mode)?;
    }
    for path in rel.ancestors() {
        if !added.insert(path.to_owned()) {
            break;
        }
    }
    Ok(())
}

/// Fetch (or load from cache) an OCI/Docker image rootfs for the given architecture (`"arm64"`).
pub fn fetch_oci_rootfs(
    image_ref: &str,
    arch: &str,
    cache_dir: &Path,
    offline: bool,
) -> Result<OciRootfs> {
    let parsed = parse_image_ref(image_ref)?;
    let mut hasher = Sha256::new();
    hasher.update(
        format!(
            "{}/{}:{}@{}",
            parsed.registry, parsed.repository, parsed.reference, arch
        )
        .as_bytes(),
    );
    let key = format!("{:x}", hasher.finalize());
    // Older Windows caches discarded link targets and modes. A new namespace
    // leaves those trees intact until an online pull can rebuild the image.
    let image_cache = cache_dir.join("oci");
    let image_cache = if cfg!(windows) {
        image_cache.join("windows-posix-v1")
    } else {
        image_cache
    };
    let img_dir = image_cache.join(&key[..24]);
    let rootfs_dir = img_dir.join("rootfs");
    let ready_marker = img_dir.join(".ready");
    let cfg_path = img_dir.join("config.json");

    let cached = || -> Result<Option<OciRootfs>> {
        if !ready_marker.is_file()
            || !rootfs_dir.is_dir()
            || (cfg!(windows) && !img_dir.join("metadata").is_dir())
        {
            return Ok(None);
        }
        let config: OciImageConfig = fs::read_to_string(&cfg_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        Ok(Some(OciRootfs {
            rootfs_dir: rootfs_dir.clone(),
            config,
            from_cache: true,
        }))
    };
    if let Some(image) = cached()? {
        return Ok(image);
    }

    if offline {
        bail!(
            "OCI image {image_ref:?} is not cached at {} and offline=true. Fetch it once without offline mode",
            rootfs_dir.display()
        );
    }

    fs::create_dir_all(&img_dir)?;
    let pull_lock = File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(img_dir.join("pull.lock"))?;
    pull_lock.lock()?;
    if let Some(image) = cached()? {
        return Ok(image);
    }
    remove_if_present(&ready_marker)?;
    let mut token: Option<String> = None;
    let base = format!("https://{}/v2/{}", parsed.registry, parsed.repository);

    // 1. Fetch manifest (or multi-arch manifest list / OCI index)
    let manifest_url = format!("{base}/manifests/{}", parsed.reference);
    let mut manifest: serde_json::Value = serde_json::from_reader(
        oci_get(&manifest_url, Some(ACCEPT_MANIFEST), &mut token)?.into_reader(),
    )
    .map_err(|e| format_err!("parse OCI manifest JSON: {e}"))?;

    if let Some(manifests) = manifest.get("manifests").and_then(|v| v.as_array()) {
        let chosen = manifests
            .iter()
            .find(|m| {
                let plat = m.get("platform");
                plat.and_then(|p| p.get("os")).and_then(|v| v.as_str()) == Some("linux")
                    && plat
                        .and_then(|p| p.get("architecture"))
                        .and_then(|v| v.as_str())
                        == Some(arch)
            })
            .or_else(|| manifests.first())
            .ok_or_else(|| format_err!("OCI index for {image_ref} has no manifests"))?;
        let digest = chosen
            .get("digest")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format_err!("OCI index entry missing digest"))?;
        let child_url = format!("{base}/manifests/{digest}");
        manifest = serde_json::from_reader(
            oci_get(&child_url, Some(ACCEPT_MANIFEST), &mut token)?.into_reader(),
        )
        .map_err(|e| format_err!("parse child OCI manifest JSON: {e}"))?;
    }

    // 2. Fetch optional image config blob (env, workdir)
    let mut img_cfg = OciImageConfig::default();
    if let Some(cfg_digest) = manifest
        .get("config")
        .and_then(|c| c.get("digest"))
        .and_then(|v| v.as_str())
    {
        let cfg_url = format!("{base}/blobs/{cfg_digest}");
        if let Ok(resp) = oci_get(&cfg_url, None, &mut token)
            && let Ok(val) = serde_json::from_reader::<_, serde_json::Value>(resp.into_reader())
            && let Some(c) = val.get("config")
        {
            if let Some(envs) = c.get("Env").and_then(|v| v.as_array()) {
                for e in envs.iter().filter_map(|v| v.as_str()) {
                    if let Some((k, v)) = e.split_once('=') {
                        img_cfg.env.insert(k.to_string(), v.to_string());
                    }
                }
            }
            if let Some(wd) = c.get("WorkingDir").and_then(|v| v.as_str())
                && !wd.is_empty()
            {
                img_cfg.working_dir = Some(wd.to_string());
            }
        }
    }

    // 3. Download and unpack each layer in order into a staging directory
    let layers = manifest
        .get("layers")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format_err!("OCI manifest for {image_ref} missing layers array"))?;

    let staging = tempfile::tempdir_in(&img_dir)?;
    let tmp_rootfs = staging.path().join("rootfs");
    fs::create_dir(&tmp_rootfs)?;
    let metadata_dir = staging.path().join("metadata");
    let metadata = cfg!(windows).then(|| ImageMetadata::new(metadata_dir.clone()));
    if metadata.is_some() {
        fs::create_dir(&metadata_dir)?;
    }

    for layer in layers {
        let digest = layer
            .get("digest")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format_err!("OCI layer missing digest"))?;
        let media_type = layer
            .get("mediaType")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let blob_url = format!("{base}/blobs/{digest}");
        let resp = oci_get(&blob_url, None, &mut token)?;
        let reader = resp.into_reader();
        if media_type.contains("gzip") || media_type.ends_with("+gzip") || media_type.is_empty() {
            unpack_layer_tar(GzDecoder::new(reader), &tmp_rootfs, metadata.as_ref())
        } else {
            unpack_layer_tar(reader, &tmp_rootfs, metadata.as_ref())
        }
        .with_context(|| format!("unpack OCI layer {digest}"))?;
    }

    // Ensure standard mount points exist for chroot bind mounts
    for d in ["proc", "dev", "sys", "tmp", "etc/ssl/certs"] {
        let rel = layer_path(&tmp_rootfs, Path::new(d), metadata.as_ref(), true)?;
        fs::create_dir_all(tmp_rootfs.join(rel))?;
    }

    if metadata.is_some() {
        let destination = img_dir.join("metadata");
        remove_if_present(&destination)?;
        fs::rename(metadata_dir, destination)?;
    }
    remove_if_present(&rootfs_dir)?;
    fs::rename(&tmp_rootfs, &rootfs_dir)?;
    fs::write(&cfg_path, serde_json::to_vec_pretty(&img_cfg)?)?;
    fs::write(&ready_marker, format!("{image_ref}\n"))?;

    Ok(OciRootfs {
        rootfs_dir,
        config: img_cfg,
        from_cache: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(entries: &[(&str, tar::EntryType, u32, &str)]) -> Result<Vec<u8>> {
        let mut tar = tar::Builder::new(Vec::new());
        for &(name, kind, mode, value) in entries {
            let mut header = tar::Header::new_gnu();
            header.set_entry_type(kind);
            header.set_mode(mode);
            let data = if kind.is_symlink() || kind.is_hard_link() {
                header.set_link_name(value)?;
                &[][..]
            } else {
                value.as_bytes()
            };
            header.set_size(data.len() as u64);
            tar.append_data(&mut header, name, data)?;
        }
        Ok(tar.into_inner()?)
    }

    #[test]
    fn portable_layers_preserve_linux_links_modes_and_whiteouts() -> Result<()> {
        use tar::EntryType::{Directory, Link, Regular, Symlink};
        let temp = tempfile::tempdir()?;
        let root = temp.path().join("rootfs");
        fs::create_dir(&root)?;
        let metadata = ImageMetadata::new(temp.path().join("metadata"));
        let lower = layer(&[
            ("usr/bin/tool", Regular, 0o751, "tool"),
            ("bin", Symlink, 0o777, "/usr/bin"),
            ("usr/bin/alias", Symlink, 0o777, "tool"),
            ("tmp", Directory, 0o1777, ""),
            ("tmp/stale", Symlink, 0o777, "missing"),
            ("tmp/nested/lower", Regular, 0o600, "lower"),
            ("old", Symlink, 0o777, "unused"),
        ])?;
        unpack_layer_tar(&lower[..], &root, Some(&metadata))?;
        let upper = layer(&[
            ("bin/copy", Link, 0o644, "usr/bin/tool"),
            ("bin/alias", Regular, 0o640, "regular now"),
            ("tmp/nested/new", Regular, 0o600, "upper"),
            ("tmp/.wh..wh..opq", Regular, 0, ""),
            (".wh.old", Regular, 0, ""),
        ])?;
        unpack_layer_tar(&upper[..], &root, Some(&metadata))?;
        assert_eq!(fs::read_to_string(root.join("bin"))?, "/usr/bin");
        assert_eq!(fs::read(root.join("usr/bin/copy"))?, b"tool");
        assert_eq!(metadata.mode(Path::new("usr/bin/copy"))?, Some(0o751));
        assert_eq!(metadata.mode(Path::new("usr/bin/alias"))?, Some(0o640));
        assert_eq!(metadata.mode(Path::new("bin"))?, Some(LINK_MODE));
        assert_eq!(metadata.mode(Path::new("tmp"))?, Some(0o1777));
        assert_eq!(fs::read(root.join("tmp/nested/new"))?, b"upper");
        for removed in ["old", "tmp/stale", "tmp/nested/lower"] {
            assert!(!root.join(removed).exists());
            assert_eq!(metadata.mode(Path::new(removed))?, None);
        }
        let nested = format!("{}module.py", "packages/".repeat(32));
        let data = layer(&[(&nested, Regular, 0o640, "source")])?;
        unpack_layer_tar(&data[..], &root, Some(&metadata))?;
        assert_eq!(fs::read(root.join(&nested))?, b"source");
        assert_eq!(metadata.mode(Path::new(&nested))?, Some(0o640));
        Ok(())
    }

    #[test]
    fn parses_docker_and_oci_image_refs() {
        let a = parse_image_ref("alpine:3.21").unwrap();
        assert_eq!(a.registry, "registry-1.docker.io");
        assert_eq!(a.repository, "library/alpine");
        assert_eq!(a.reference, "3.21");

        let b = parse_image_ref("python").unwrap();
        assert_eq!(b.registry, "registry-1.docker.io");
        assert_eq!(b.repository, "library/python");
        assert_eq!(b.reference, "latest");

        let c = parse_image_ref("ghcr.io/njannasch/app:v1.2").unwrap();
        assert_eq!(c.registry, "ghcr.io");
        assert_eq!(c.repository, "njannasch/app");
        assert_eq!(c.reference, "v1.2");
    }

    #[cfg(windows)]
    #[test]
    fn offline_boot_rejects_an_older_windows_cache_without_link_metadata() -> Result<()> {
        let cache = tempfile::tempdir()?;
        // This is the cache key written by v0.10.0 for linux/arm64 Alpine 3.21.
        let legacy = cache.path().join("oci/28d62e8ff35b2bedbbbaf09e");
        fs::create_dir_all(legacy.join("rootfs"))?;
        fs::write(legacy.join(".ready"), "alpine:3.21\n")?;
        let error = fetch_oci_rootfs("alpine:3.21", "arm64", cache.path(), true).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Fetch it once without offline mode")
        );
        assert!(legacy.join(".ready").is_file());
        Ok(())
    }
}
