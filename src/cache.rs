//! Artifact resolution, pinned HTTPS download with SHA-256 verification, native `kwpatch`
//! unpacking, and on-disk AOT compilation caching.

use crate::kwpatch::BundleParts;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use wasmtime::error::Context;
use wasmtime::{Engine, Module, Result, bail, format_err};

/// Pinned upstream `unkernel` release verified with this host ABI.
pub const DEFAULT_UNKERNEL_VERSION: &str = "0.3.0-261130-3ef745b";

/// Expected SHA-256 of `unkernel.wasm` for `DEFAULT_UNKERNEL_VERSION`.
pub const DEFAULT_BUNDLE_SHA256: &str =
    "a0a4efd7c0d321fab7fb1d287659550586fc7aad0cd41c645fe0e3f090ba12ab";

/// Expected SHA-256 of the unpacked SMP kernel for `DEFAULT_UNKERNEL_VERSION`.
pub const DEFAULT_SMP_SHA256: &str =
    "c161c121f1fad75a4323f94025ef86c2d343e3248d4a9b0ee198150b3e55ceec";

/// Expected SHA-256 of `alpine.erofs` for `DEFAULT_UNKERNEL_VERSION`.
pub const DEFAULT_ALPINE_SHA256: &str =
    "b7f5c84d35dbcb999a8b59e57928fc3411e5f153d7cbf8422dd8efee60da15af";

/// Expected SHA-256 of `debian.erofs` for `DEFAULT_UNKERNEL_VERSION`.
pub const DEFAULT_DEBIAN_SHA256: &str =
    "3287d779063081d036e1e616ef0b41c601736ad46ad778ad048644a26eaa7450";

const RELEASE_REPO: &str = "pithings/unkernel";

/// Reuse native code on disk, refresh it, or compile solely from Wasm.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum KernelCacheMode {
    Reuse,
    Rebuild,
    MemoryOnly,
}

impl KernelCacheMode {
    pub fn from_options(rebuild: bool, no_disk_cache: bool) -> Self {
        match (no_disk_cache, rebuild) {
            (true, _) => Self::MemoryOnly,
            (false, true) => Self::Rebuild,
            (false, false) => Self::Reuse,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct DistroIndex {
    distros: Vec<DistroEntry>,
}

#[derive(Debug, Clone, Deserialize)]
struct DistroEntry {
    name: String,
    file: String,
    size: u64,
    sha256: String,
}

/// Resolved kernel + initrd + cmdline + datadisk template + distro disk ready to boot.
pub struct ResolvedArtifacts {
    pub module: Module,
    pub from_cwasm_cache: bool,
    pub load_ms: u64,
    pub initrd: Vec<u8>,
    pub datadisk_template: Vec<u8>,
    pub cmdline: String,
    pub distro_path: Option<PathBuf>,
    pub cache_dir: PathBuf,
    pub cwasm_path: PathBuf,
}

/// Default cache root (`$UNKERNEL_RS_CACHE_DIR` -> `$XDG_CACHE_HOME/unkernel-rs` -> `~/.cache/unkernel-rs` -> `%LOCALAPPDATA%\unkernel-rs\cache`).
pub fn default_cache_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("UNKERNEL_RS_CACHE_DIR")
        && !dir.is_empty()
    {
        return PathBuf::from(dir);
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && Path::new(&xdg).is_absolute()
    {
        return PathBuf::from(xdg).join("unkernel-rs");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return PathBuf::from(home).join(".cache").join("unkernel-rs");
    }
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA")
        && !local_app_data.is_empty()
    {
        return PathBuf::from(local_app_data)
            .join("unkernel-rs")
            .join("cache");
    }
    if let Ok(profile) = std::env::var("USERPROFILE")
        && !profile.is_empty()
    {
        return PathBuf::from(profile).join(".cache").join("unkernel-rs");
    }
    std::env::temp_dir().join("unkernel-rs-cache")
}

fn upstream_unkernel_cache_root() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("UNKERNEL_CACHE_DIR")
        && !dir.is_empty()
    {
        return Some(PathBuf::from(dir));
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && Path::new(&xdg).is_absolute()
    {
        return Some(PathBuf::from(xdg).join("unkernel"));
    }
    std::env::var("HOME")
        .ok()
        .filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".cache").join("unkernel"))
}

/// A distro image file found in a versioned artifact cache.
pub struct CachedDistroImage {
    pub release: String,
    pub path: PathBuf,
    pub size_bytes: u64,
}

/// List distro image files in the configured cache and the upstream fallback cache.
pub fn list_cached_distro_images(cache_root: &Path) -> Result<Vec<CachedDistroImage>> {
    let upstream_root = upstream_unkernel_cache_root().filter(|root| root != cache_root);
    let mut images = Vec::new();
    for root in std::iter::once(cache_root.to_path_buf()).chain(upstream_root) {
        let Some(releases) = read_cache_dir(&root)? else {
            continue;
        };
        for directory in releases {
            let directory = directory?.path();
            let Some(release) = directory
                .file_name()
                .and_then(|name| name.to_str())
                .filter(|name| name.starts_with('v') && name.len() > 1)
            else {
                continue;
            };
            if !directory.is_dir() {
                continue;
            }
            let Some(files) = read_cache_dir(&directory)? else {
                continue;
            };
            for file in files {
                let path = file?.path();
                if !path.extension().is_some_and(|extension| {
                    extension.eq_ignore_ascii_case("erofs")
                        || extension.eq_ignore_ascii_case("ext4")
                }) {
                    continue;
                }
                let metadata = match path.metadata() {
                    Ok(metadata) => metadata,
                    Err(error) if error.kind() == ErrorKind::NotFound => continue,
                    Err(error) => {
                        return Err(error).with_context(|| format!("stat {}", path.display()));
                    }
                };
                if metadata.is_file() {
                    images.push(CachedDistroImage {
                        release: release.to_owned(),
                        path,
                        size_bytes: metadata.len(),
                    });
                }
            }
        }
    }
    images.sort_by(|a, b| a.release.cmp(&b.release).then_with(|| a.path.cmp(&b.path)));
    Ok(images)
}

fn read_cache_dir(directory: &Path) -> Result<Option<fs::ReadDir>> {
    match fs::read_dir(directory) {
        Ok(entries) => Ok(Some(entries)),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => {
            Err(error).with_context(|| format!("read cache directory {}", directory.display()))
        }
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

fn download_to_file(
    urls: &[String],
    dest: &Path,
    expected_sha256: Option<&str>,
    expected_size: Option<u64>,
) -> Result<()> {
    let parent = dest
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).with_context(|| format!("mkdir {}", parent.display()))?;
    let mut last_err = None;

    for url in urls {
        match ureq::get(url).set("User-Agent", "unkernel-rs/0.1").call() {
            Ok(resp) => {
                let mut reader = resp.into_reader();
                let mut out = tempfile::NamedTempFile::new_in(parent)?;
                let mut hasher = Sha256::new();
                let mut buf = [0u8; 64 * 1024];
                let mut size = 0u64;
                loop {
                    let n = reader.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    size += n as u64;
                    if let Some(expected) = expected_size
                        && size > expected
                    {
                        bail!("{url}: download exceeds expected size {expected}");
                    }
                    out.write_all(&buf[..n])?;
                    hasher.update(&buf[..n]);
                }
                if let Some(expected) = expected_size
                    && size != expected
                {
                    bail!("{url}: downloaded {size} bytes, expected {expected}");
                }
                out.flush()?;

                let got: String = hasher
                    .finalize()
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect();
                if let Some(expected) = expected_sha256
                    && got != expected
                {
                    last_err = Some(format!(
                        "{url}: SHA-256 mismatch (got {got}, expected {expected})"
                    ));
                    continue;
                }
                out.persist(dest)
                    .with_context(|| format!("persist download to {}", dest.display()))?;
                return Ok(());
            }
            Err(e) => {
                last_err = Some(format!("{url}: {e}"));
            }
        }
    }

    bail!(
        "failed to download {}: {}",
        dest.display(),
        last_err.unwrap_or_else(|| "no URLs".into())
    )
}

/// Ensure `unkernel.wasm` is present locally (reusing explicit path, env override, or cache,
/// or downloading pinned version over HTTPS if `offline == false`).
pub fn resolve_bundle_path(
    explicit: Option<&Path>,
    cache_root: &Path,
    version: &str,
    offline: bool,
) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if !p.exists() {
            bail!("bundle file not found: {}", p.display());
        }
        return Ok(p.to_path_buf());
    }
    if let Ok(env_path) = std::env::var("UNKERNEL_BUNDLE_PATH")
        && !env_path.is_empty()
    {
        let p = PathBuf::from(env_path);
        if p.exists() {
            return Ok(p);
        }
    }

    let ver_dir = cache_root.join(format!("v{version}"));
    let cached = ver_dir.join("unkernel.wasm");
    let expected_sha = if version == DEFAULT_UNKERNEL_VERSION {
        Some(DEFAULT_BUNDLE_SHA256)
    } else {
        None
    };

    if cached.exists() {
        if let Some(exp) = expected_sha {
            if sha256_file(&cached).ok().as_deref() == Some(exp) {
                return Ok(cached);
            }
        } else {
            return Ok(cached);
        }
    }

    if offline {
        bail!(
            "unkernel.wasm not cached at {} and --offline is set (pass --bundle PATH or run `unkernel-rs fetch`)",
            cached.display()
        );
    }

    let urls = vec![
        format!("https://cdn.jsdelivr.net/npm/unkernel@{version}/dist/unkernel.wasm"),
        format!("https://unpkg.com/unkernel@{version}/dist/unkernel.wasm"),
    ];
    download_to_file(&urls, &cached, expected_sha, None)?;
    Ok(cached)
}

/// Ensure the named distro image (`alpine`, `debian`, etc.) is available locally.
pub fn resolve_distro_path(
    distro_name: Option<&str>,
    explicit_file: Option<&Path>,
    cache_root: &Path,
    version: &str,
    offline: bool,
) -> Result<Option<PathBuf>> {
    if let Some(p) = explicit_file {
        if !p.exists() {
            bail!("distro image not found: {}", p.display());
        }
        return Ok(Some(p.to_path_buf()));
    }
    let Some(name) = distro_name else {
        return Ok(None);
    };
    if name.is_empty() || name == "none" {
        return Ok(None);
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    {
        bail!("invalid distro name {name:?} (expected [a-z0-9]+)");
    }

    let base = format!("https://github.com/{RELEASE_REPO}/releases/download/v{version}/");
    let entry = match (version, name) {
        (DEFAULT_UNKERNEL_VERSION, "alpine") => DistroEntry {
            name: name.into(),
            file: "alpine.erofs".into(),
            size: 4_046_848,
            sha256: DEFAULT_ALPINE_SHA256.into(),
        },
        (DEFAULT_UNKERNEL_VERSION, "debian") => DistroEntry {
            name: name.into(),
            file: "debian.erofs".into(),
            size: 77_791_232,
            sha256: DEFAULT_DEBIAN_SHA256.into(),
        },
        _ if offline => bail!(
            "distro {name:?} for {version} has no offline checksum (pass --distro-file PATH to use a verified local image)"
        ),
        _ => fetch_distro_entry(&base, name)?,
    };
    let release = format!("v{version}");
    let ver_dir = cache_root.join(&release);
    let upstream_dir = upstream_unkernel_cache_root().map(|root| root.join(&release));
    for dir in std::iter::once(ver_dir.clone()).chain(upstream_dir) {
        let path = dir.join(&entry.file);
        if cached_distro_matches(&path, &entry) {
            return Ok(Some(path));
        }
    }

    if offline {
        bail!(
            "no verified cached image for {name:?} in {} (run `unkernel-rs fetch` or pass --distro-file PATH)",
            ver_dir.display()
        );
    }
    let dest = ver_dir.join(&entry.file);
    let img_url = format!("{base}{}", entry.file);
    download_to_file(&[img_url], &dest, Some(&entry.sha256), Some(entry.size))?;
    Ok(Some(dest))
}

fn cached_distro_matches(path: &Path, entry: &DistroEntry) -> bool {
    fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.len() == entry.size)
        && sha256_file(path).is_ok_and(|sha256| sha256 == entry.sha256)
}

fn fetch_distro_entry(base: &str, name: &str) -> Result<DistroEntry> {
    let index_url = format!("{base}distros.json");
    let index_text = ureq::get(&index_url)
        .set("User-Agent", "unkernel-rs/0.1")
        .call()
        .with_context(|| format!("GET {index_url}"))?
        .into_string()
        .with_context(|| format!("read {index_url}"))?;
    let index: DistroIndex =
        serde_json::from_str(&index_text).with_context(|| format!("parse {index_url}"))?;
    let entry = index
        .distros
        .into_iter()
        .find(|d| d.name == name)
        .ok_or_else(|| format_err!("distro {name:?} not found in {index_url}"))?;
    if !entry
        .file
        .as_bytes()
        .first()
        .is_some_and(u8::is_ascii_alphanumeric)
        || !entry
            .file
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
        || entry.file.contains("..")
        || entry.file.ends_with('.')
    {
        bail!("unsafe distro filename in index: {:?}", entry.file);
    }
    Ok(entry)
}

#[derive(Debug, Clone, Deserialize)]
struct FreebsdBuildJson {
    files: FreebsdBuildFiles,
}

#[derive(Debug, Clone, Deserialize)]
struct FreebsdBuildFiles {
    kernel: String,
    root: String,
}

fn prepare_freebsd_artifacts(
    engine: &Engine,
    cache_root: &Path,
    offline: bool,
    epoch_enabled: bool,
    cache_mode: KernelCacheMode,
) -> Result<ResolvedArtifacts> {
    const FREEBSD_BASE: &str = "https://freebsd.deglitch.com/";
    let fb_dir = cache_root.join("freebsd");
    fs::create_dir_all(&fb_dir).with_context(|| format!("mkdir {}", fb_dir.display()))?;
    let kernel_path = fb_dir.join("freebsd.wasm");
    let root_path = fb_dir.join("freebsd-minimal.uzip");

    if !kernel_path.exists() || !root_path.exists() {
        if offline {
            bail!(
                "FreeBSD artifacts not cached at {} and --offline is set",
                fb_dir.display()
            );
        }
        let resp = ureq::get(&format!("{FREEBSD_BASE}build.json"))
            .set("User-Agent", "unkernel-rs")
            .call()
            .context("fetch freebsd.deglitch.com/build.json")?;
        let build: FreebsdBuildJson = serde_json::from_reader(resp.into_reader())
            .context("parse freebsd.deglitch.com/build.json")?;
        if !kernel_path.exists() {
            download_to_file(
                &[format!("{FREEBSD_BASE}{}", build.files.kernel)],
                &kernel_path,
                None,
                None,
            )?;
        }
        if !root_path.exists() {
            download_to_file(
                &[format!("{FREEBSD_BASE}{}", build.files.root)],
                &root_path,
                None,
                None,
            )?;
        }
    }

    let t0 = Instant::now();
    let kernel_sha = sha256_file(&kernel_path)?;
    let cwasm_name = format!(
        "freebsd-{}-wt48-mg1-{}-ep{}.cwasm",
        &kernel_sha[..12],
        std::env::consts::ARCH,
        if epoch_enabled { 1 } else { 0 }
    );
    let cwasm_path = fb_dir.join(cwasm_name);
    let (module, from_cwasm_cache) = load_or_compile(engine, &cwasm_path, cache_mode, || {
        let raw = fs::read(&kernel_path)?;
        let patched = crate::kwpatch::ensure_mutable_globals_exported(&raw)?;
        Module::new(engine, patched)
    })?;

    Ok(ResolvedArtifacts {
        module,
        from_cwasm_cache,
        load_ms: t0.elapsed().as_millis() as u64,
        initrd: Vec::new(),
        datadisk_template: Vec::new(),
        cmdline: "vfs.root.mountfrom=ufs:/dev/kwblk0.uzip".to_string(),
        distro_path: Some(root_path),
        cache_dir: fb_dir,
        cwasm_path,
    })
}

/// Load (or unpack + Cranelift-compile + cache) the SMP Wasm module, initrd, cmdline, and distro.
#[allow(clippy::too_many_arguments)]
pub fn prepare_artifacts(
    engine: &Engine,
    bundle_override: Option<&Path>,
    distro_name: Option<&str>,
    distro_file_override: Option<&Path>,
    cache_root: &Path,
    version: &str,
    offline: bool,
    epoch_enabled: bool,
    rebuild_cache: bool,
) -> Result<ResolvedArtifacts> {
    prepare_artifacts_for_cpus(
        engine,
        bundle_override,
        distro_name,
        distro_file_override,
        cache_root,
        version,
        offline,
        epoch_enabled,
        KernelCacheMode::from_options(rebuild_cache, false),
        1,
    )
}

/// Prepare the kernel for the requested CPU count. Multi-vCPU kernels expose
/// their blocking waits to the host so all workers can be interrupted at exit.
#[allow(clippy::too_many_arguments)]
pub fn prepare_artifacts_for_cpus(
    engine: &Engine,
    bundle_override: Option<&Path>,
    distro_name: Option<&str>,
    distro_file_override: Option<&Path>,
    cache_root: &Path,
    version: &str,
    offline: bool,
    epoch_enabled: bool,
    cache_mode: KernelCacheMode,
    cpus: u32,
) -> Result<ResolvedArtifacts> {
    if !(1..=crate::host::MAX_VCPUS).contains(&cpus) {
        bail!("unsupported vCPU count {cpus}");
    }
    if cpus > 1 && distro_name == Some("freebsd") {
        bail!("multiple vCPUs require the Linux SMP kernel");
    }
    if bundle_override.is_none() && distro_file_override.is_none() && distro_name == Some("freebsd")
    {
        return prepare_freebsd_artifacts(engine, cache_root, offline, epoch_enabled, cache_mode);
    }
    let ver_dir = cache_root.join(format!("v{version}"));
    fs::create_dir_all(&ver_dir).with_context(|| format!("mkdir {}", ver_dir.display()))?;

    let bundle_path = resolve_bundle_path(bundle_override, cache_root, version, offline)?;
    let distro_path = resolve_distro_path(
        distro_name,
        distro_file_override,
        cache_root,
        version,
        offline,
    )?;

    let t0 = Instant::now();
    let bundle_bytes =
        fs::read(&bundle_path).with_context(|| format!("read {}", bundle_path.display()))?;
    let bundle_sha = sha256_hex(&bundle_bytes);
    // Keep the existing single-CPU filename for the pinned upstream kernel.
    let cache_id = if bundle_sha == DEFAULT_BUNDLE_SHA256 {
        &DEFAULT_SMP_SHA256[..12]
    } else {
        &bundle_sha
    };
    let smp = cpus > 1;
    let cwasm_path = ver_dir.join(format!(
        "unkernel-smp-{cache_id}-wt48-mg1{}-{}-ep{}.cwasm",
        if smp { "-wait1" } else { "" },
        std::env::consts::ARCH,
        u8::from(epoch_enabled),
    ));
    let parts = BundleParts::parse(&bundle_bytes)?;
    let (module, from_cwasm_cache) = load_or_compile(engine, &cwasm_path, cache_mode, || {
        let wasm = crate::kwpatch::ensure_mutable_globals_exported(&parts.smp_kernel()?)?;
        let wasm = if smp {
            crate::kernel_wait::interruptible_kernel(&wasm)?
        } else {
            wasm
        };
        Module::new(engine, wasm)
    })?;
    if smp && module.get_export("kw_secondary_entry").is_none() {
        bail!("multiple vCPUs require an SMP kernel exporting kw_secondary_entry");
    }

    let load_ms = t0.elapsed().as_millis() as u64;
    Ok(ResolvedArtifacts {
        module,
        from_cwasm_cache,
        load_ms,
        initrd: parts.initrd.to_vec(),
        datadisk_template: parts.datadisk.to_vec(),
        cmdline: parts.cmdline.to_owned(),
        distro_path,
        cache_dir: ver_dir,
        cwasm_path,
    })
}

fn load_or_compile(
    engine: &Engine,
    cache_path: &Path,
    mode: KernelCacheMode,
    compile: impl FnOnce() -> Result<Module>,
) -> Result<(Module, bool)> {
    if mode == KernelCacheMode::MemoryOnly {
        return Ok((compile()?, false));
    }
    if mode == KernelCacheMode::Reuse && cache_path.is_file() {
        // SAFETY: the configured native-code cache must be writable only by trusted
        // users. Writers publish serialized modules by atomic replacement.
        if let Ok(module) = unsafe { Module::deserialize_file(engine, cache_path) } {
            return Ok((module, true));
        }
    }
    let module = compile()?;
    if let Some(dir) = cache_path.parent()
        && let Ok(serialized) = module.serialize()
        && let Ok(mut file) = tempfile::NamedTempFile::new_in(dir)
        && file.write_all(&serialized).is_ok()
    {
        let _ = file.persist(cache_path);
    }
    Ok((module, false))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_distro_requires_the_expected_digest() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("debian.erofs");
        let image = b"expected bytes";
        let entry = DistroEntry {
            name: "debian".into(),
            file: "debian.erofs".into(),
            size: image.len() as u64,
            sha256: sha256_hex(image),
        };
        fs::write(&path, image)?;
        assert!(cached_distro_matches(&path, &entry));
        fs::write(&path, b"modified bytes")?;
        assert!(!cached_distro_matches(&path, &entry));
        Ok(())
    }

    #[test]
    fn disk_cache_can_be_reused_rebuilt_or_bypassed() -> Result<()> {
        use KernelCacheMode::{MemoryOnly, Rebuild, Reuse};
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("kernel.cwasm");
        let engine = Engine::default();
        let compile = || Module::new(&engine, b"\0asm\x01\0\0\0");
        assert!(!load_or_compile(&engine, &path, MemoryOnly, compile)?.1);
        assert!(!path.exists());
        assert!(!load_or_compile(&engine, &path, Reuse, compile)?.1);
        let (_, hit) = load_or_compile(&Engine::default(), &path, Reuse, || {
            bail!("unexpected miss")
        })?;
        assert!(hit);
        assert!(!load_or_compile(&engine, &path, MemoryOnly, compile)?.1);
        assert!(!load_or_compile(&engine, &path, Rebuild, compile)?.1);
        Ok(())
    }
}
