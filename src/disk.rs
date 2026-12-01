//! Block device abstraction (`wda` read-only distro image, `wdb` persistent writable ext4
//! overlay disk) and native `KWSPARS1` (optional gzip) sparse disk template unpacker.

use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use wasmtime::error::Context;
use wasmtime::{Result, bail};

fn file_read_exact_at(file: &File, dst: &mut [u8], off: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(dst, off)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut pos = 0usize;
        while pos < dst.len() {
            let n = file.seek_read(&mut dst[pos..], off + pos as u64)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF reading block device",
                ));
            }
            pos += n;
        }
        Ok(())
    }
}

fn file_write_all_at(file: &File, src: &[u8], off: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.write_all_at(src, off)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut pos = 0usize;
        while pos < src.len() {
            let n = file.seek_write(&src[pos..], off + pos as u64)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "short write to block device",
                ));
            }
            pos += n;
        }
        Ok(())
    }
}

fn erofs_error() -> io::Error {
    #[cfg(unix)]
    {
        io::Error::from_raw_os_error(libc::EROFS)
    }
    #[cfg(not(unix))]
    {
        io::Error::new(io::ErrorKind::ReadOnlyFilesystem, "read-only disk")
    }
}

#[cfg(windows)]
fn mark_sparse(file: &File) {
    use std::os::windows::io::AsRawHandle;
    const FSCTL_SET_SPARSE: u32 = 0x0009_00C4;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn DeviceIoControl(
            h_device: *mut core::ffi::c_void,
            dw_io_control_code: u32,
            lp_in_buffer: *const core::ffi::c_void,
            n_in_buffer_size: u32,
            lp_out_buffer: *mut core::ffi::c_void,
            n_out_buffer_size: u32,
            lp_bytes_returned: *mut u32,
            lp_overlapped: *mut core::ffi::c_void,
        ) -> i32;
    }
    let mut bytes_returned: u32 = 0;
    unsafe {
        let _ = DeviceIoControl(
            file.as_raw_handle(),
            FSCTL_SET_SPARSE,
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
            0,
            &mut bytes_returned,
            std::ptr::null_mut(),
        );
    }
}

pub const F_RO: u32 = 1;
pub const F_FLUSH: u32 = 2;
pub const F_DISCARD: u32 = 4;
pub const F_WRITE_ZEROES: u32 = 8;

const KWSPARSE_MAGIC: &[u8; 8] = b"KWSPARS1";
const KWSPARSE_HEADER: usize = 24;
const COW_BLOCK_SIZE: usize = 4096;

/// Create a sparse ext4 disk file at `dest` from a bundled `unkernel.datadisk` (`KWSPARS1`,
/// gzipped or raw). Written atomically via a temporary sibling file.
pub fn create_disk_from_kwsparse(dest: &Path, raw_or_gz: &[u8]) -> Result<u64> {
    if raw_or_gz.is_empty() {
        bail!("bundle contains no unkernel.datadisk template");
    }
    let decoded;
    let bytes: &[u8] = if raw_or_gz.len() >= 2 && raw_or_gz[0] == 0x1f && raw_or_gz[1] == 0x8b {
        let mut gz = GzDecoder::new(raw_or_gz);
        let mut out = Vec::new();
        gz.read_to_end(&mut out)
            .context("gunzip unkernel.datadisk")?;
        decoded = out;
        &decoded
    } else {
        raw_or_gz
    };

    if bytes.len() < KWSPARSE_HEADER || &bytes[0..8] != KWSPARSE_MAGIC {
        bail!("not a KWSPARS1 disk template");
    }
    let size = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    let block_size = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    let nblocks = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;

    if block_size < 512 || !block_size.is_power_of_two() {
        bail!("kwsparse: invalid block size {block_size}");
    }
    let data_at = KWSPARSE_HEADER + 8 * nblocks;
    let expected_len = data_at
        .checked_add(nblocks * block_size)
        .ok_or_else(|| wasmtime::format_err!("kwsparse size overflow"))?;
    if bytes.len() != expected_len {
        bail!(
            "kwsparse: {} bytes != expected {} for {} blocks",
            bytes.len(),
            expected_len,
            nblocks
        );
    }

    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).with_context(|| format!("mkdir {}", parent.display()))?;
    }

    let tmp = dest.with_extension(format!("tmp-{}", std::process::id()));
    let res = (|| -> Result<()> {
        let f = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&tmp)
            .with_context(|| format!("create {}", tmp.display()))?;
        #[cfg(windows)]
        mark_sparse(&f);
        f.set_len(size)?;
        let mut prev: i64 = -1;
        for i in 0..nblocks {
            let idx = u64::from_le_bytes(
                bytes[KWSPARSE_HEADER + 8 * i..KWSPARSE_HEADER + 8 * (i + 1)]
                    .try_into()
                    .unwrap(),
            );
            let off = idx
                .checked_mul(block_size as u64)
                .ok_or_else(|| wasmtime::format_err!("kwsparse offset overflow"))?;
            if (idx as i64) <= prev || off + (block_size as u64) > size {
                bail!("kwsparse: invalid or unsorted block index {idx}");
            }
            prev = idx as i64;
            let blk = &bytes[data_at + i * block_size..data_at + (i + 1) * block_size];
            file_write_all_at(&f, blk, off)?;
        }
        f.sync_all()?;
        Ok(())
    })();

    if let Err(e) = res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    #[cfg(windows)]
    if dest.exists() {
        let _ = fs::remove_file(dest);
    }
    fs::rename(&tmp, dest)
        .with_context(|| format!("rename {} -> {}", tmp.display(), dest.display()))?;
    Ok(size)
}

#[derive(Serialize, Deserialize)]
struct PortableDiskSnapshot {
    base_path: PathBuf,
    size: u64,
    dirty_blocks: Vec<(u64, Vec<u8>)>,
}

/// Cloneable in-memory snapshot of a block device's 4 KiB COW overlay anchored to `base_path`.
/// Allows branching multiple independent VMs from an exact ext4 rootfs state in < 1 ms.
#[derive(Clone)]
pub struct DiskSnapshot {
    pub base_path: PathBuf,
    pub size: u64,
    dirty_blocks: HashMap<u64, Box<[u8; COW_BLOCK_SIZE]>>,
}

impl Serialize for DiskSnapshot {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        let mut dirty: Vec<(u64, Vec<u8>)> = self
            .dirty_blocks
            .iter()
            .map(|(&idx, blk)| (idx, blk.as_slice().to_vec()))
            .collect();
        dirty.sort_by_key(|(idx, _)| *idx);
        PortableDiskSnapshot {
            base_path: self.base_path.clone(),
            size: self.size,
            dirty_blocks: dirty,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for DiskSnapshot {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let p = PortableDiskSnapshot::deserialize(deserializer)?;
        let mut dirty_blocks = HashMap::with_capacity(p.dirty_blocks.len());
        for (idx, bytes) in p.dirty_blocks {
            if bytes.len() != COW_BLOCK_SIZE {
                return Err(serde::de::Error::custom(format!(
                    "invalid COW block size {} (expected {COW_BLOCK_SIZE})",
                    bytes.len()
                )));
            }
            let mut arr = Box::new([0u8; COW_BLOCK_SIZE]);
            arr.copy_from_slice(&bytes);
            dirty_blocks.insert(idx, arr);
        }
        Ok(Self {
            base_path: p.base_path,
            size: p.size,
            dirty_blocks,
        })
    }
}

impl std::fmt::Debug for DiskSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiskSnapshot")
            .field("base_path", &self.base_path)
            .field("size", &self.size)
            .field("dirty_blocks", &self.dirty_blocks.len())
            .finish()
    }
}

impl DiskSnapshot {
    pub fn dirty_block_count(&self) -> usize {
        self.dirty_blocks.len()
    }

    pub fn dirty_bytes(&self) -> usize {
        self.dirty_blocks.len() * COW_BLOCK_SIZE
    }
}

/// Host block device backing `/dev/wda`, `/dev/wdb`, etc.
pub struct BlockDevice {
    base_path: PathBuf,
    file: File,
    pub size: u64,
    pub read_only: bool,
    /// When `Some`, writes go to an in-memory 4 KiB copy-on-write overlay and never mutate `file`.
    cow: Option<Mutex<HashMap<u64, Box<[u8; COW_BLOCK_SIZE]>>>>,
}

impl BlockDevice {
    pub fn open_readonly(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open disk {}", path.display()))?;
        let size = file.metadata()?.len();
        Ok(Self {
            base_path: path.to_path_buf(),
            file,
            size,
            read_only: true,
            cow: None,
        })
    }

    /// Open a persistent data disk (read-write, read-only, or in-memory snapshot COW).
    pub fn open_data_disk(path: &Path, read_only: bool, snapshot_cow: bool) -> Result<Self> {
        if read_only || snapshot_cow {
            let file = File::open(path).with_context(|| format!("open disk {}", path.display()))?;
            let size = file.metadata()?.len();
            Ok(Self {
                base_path: path.to_path_buf(),
                file,
                size,
                read_only: read_only && !snapshot_cow,
                cow: if snapshot_cow {
                    Some(Mutex::new(HashMap::new()))
                } else {
                    None
                },
            })
        } else {
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .open(path)
                .with_context(|| format!("open writable disk {}", path.display()))?;
            let size = file.metadata()?.len();
            Ok(Self {
                base_path: path.to_path_buf(),
                file,
                size,
                read_only: false,
                cow: None,
            })
        }
    }

    /// Open a writable COW [`BlockDevice`] seeded from an existing [`DiskSnapshot`].
    /// Never mutates `snap.base_path`; further writes stay isolated to this branch.
    pub fn from_snapshot(snap: &DiskSnapshot) -> Result<Self> {
        let file = File::open(&snap.base_path)
            .with_context(|| format!("open snapshot base disk {}", snap.base_path.display()))?;
        Ok(Self {
            base_path: snap.base_path.clone(),
            file,
            size: snap.size,
            read_only: false,
            cow: Some(Mutex::new(snap.dirty_blocks.clone())),
        })
    }

    /// Capture a cloneable [`DiskSnapshot`] of this device's current state (< 1 ms for COW disks).
    pub fn snapshot(&self) -> Result<DiskSnapshot> {
        let dirty_blocks = match &self.cow {
            Some(cow_mu) => cow_mu.lock().unwrap().clone(),
            None => {
                if !self.read_only {
                    self.file.sync_data()?;
                }
                HashMap::new()
            }
        };
        Ok(DiskSnapshot {
            base_path: self.base_path.clone(),
            size: self.size,
            dirty_blocks,
        })
    }

    pub fn flags(&self) -> u32 {
        if self.read_only {
            F_RO
        } else {
            F_FLUSH | F_DISCARD | F_WRITE_ZEROES
        }
    }

    pub fn read_at(&self, mut off: u64, mut dst: &mut [u8]) -> std::io::Result<()> {
        if let Some(cow_mu) = &self.cow {
            let cow = cow_mu.lock().unwrap();
            while !dst.is_empty() {
                let blk_idx = off / COW_BLOCK_SIZE as u64;
                let in_blk = (off % COW_BLOCK_SIZE as u64) as usize;
                let take = (COW_BLOCK_SIZE - in_blk).min(dst.len());
                if let Some(blk) = cow.get(&blk_idx) {
                    dst[..take].copy_from_slice(&blk[in_blk..in_blk + take]);
                } else {
                    file_read_exact_at(&self.file, &mut dst[..take], off)?;
                }
                off += take as u64;
                dst = &mut dst[take..];
            }
            Ok(())
        } else {
            file_read_exact_at(&self.file, dst, off)
        }
    }

    pub fn write_at(&self, mut off: u64, mut src: &[u8]) -> std::io::Result<()> {
        if self.read_only {
            return Err(erofs_error());
        }
        if let Some(cow_mu) = &self.cow {
            let mut cow = cow_mu.lock().unwrap();
            while !src.is_empty() {
                let blk_idx = off / COW_BLOCK_SIZE as u64;
                let in_blk = (off % COW_BLOCK_SIZE as u64) as usize;
                let take = (COW_BLOCK_SIZE - in_blk).min(src.len());
                let entry = match cow.entry(blk_idx) {
                    std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::hash_map::Entry::Vacant(v) => {
                        let mut buf = Box::new([0u8; COW_BLOCK_SIZE]);
                        let blk_off = blk_idx * COW_BLOCK_SIZE as u64;
                        let valid_len =
                            ((self.size.saturating_sub(blk_off)) as usize).min(COW_BLOCK_SIZE);
                        if valid_len > 0 {
                            file_read_exact_at(&self.file, &mut buf[..valid_len], blk_off)?;
                        }
                        v.insert(buf)
                    }
                };
                entry[in_blk..in_blk + take].copy_from_slice(&src[..take]);
                off += take as u64;
                src = &src[take..];
            }
            Ok(())
        } else {
            file_write_all_at(&self.file, src, off)
        }
    }

    pub fn flush(&self) -> std::io::Result<()> {
        if self.read_only || self.cow.is_some() {
            return Ok(());
        }
        self.file.sync_data()
    }

    pub fn write_zeroes(&self, mut off: u64, mut len: u64) -> std::io::Result<()> {
        if self.read_only {
            return Err(erofs_error());
        }
        let zeros = [0u8; 65536];
        while len > 0 {
            let n = (len as usize).min(zeros.len());
            self.write_at(off, &zeros[..n])?;
            off += n as u64;
            len -= n as u64;
        }
        Ok(())
    }

    pub fn discard(&self, off: u64, len: u64) -> std::io::Result<()> {
        if self.read_only {
            return Err(erofs_error());
        }
        if self.cow.is_some() {
            return self.write_zeroes(off, len);
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            let rc = unsafe {
                libc::fallocate(
                    self.file.as_raw_fd(),
                    libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                    off as libc::off_t,
                    len as libc::off_t,
                )
            };
            if rc == 0 {
                return Ok(());
            }
        }
        self.write_zeroes(off, len)
    }
}
