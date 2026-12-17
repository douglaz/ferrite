//! Generic block device layer (`/dev/sda`, `/dev/nvme0n1`, ...).
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicBool, Ordering};
use crate::errno::*;
use crate::fs::{self, dev::mkdev, File, Inode, IoBuf, IoSrc, Stat, S_IFBLK};
use crate::mm::{p2v, uaccess};
use crate::sync::{SleepMutex, SpinLock};

const BLKGETSIZE: u32 = 0x1260;
const BLKSSZGET: u32 = 0x1268;
const BLKBSZGET: u32 = 0x8008_1270;
const BLKGETSIZE64: u32 = 0x8008_1272;

pub trait BlockDevice: Send + Sync {
    fn name(&self) -> &str;
    fn block_size(&self) -> u32;
    fn num_blocks(&self) -> u64;
    fn read_blocks(&self, lba: u64, buf: &mut [u8]) -> KResult<()>;
    fn write_blocks(&self, lba: u64, buf: &[u8]) -> KResult<()>;
    /// Write blocks with Force Unit Access (durable on media before completion).
    fn write_blocks_fua(&self, lba: u64, buf: &[u8]) -> KResult<()> {
        self.write_blocks(lba, buf)?;
        self.flush()
    }
    /// Zero-bounce scatter-gather read of `pfns.len()` 4 KiB pages straight into
    /// physical frames `pfns` (NVMe programs PRP1 + PRP list directly; zero copies).
    fn read_pages_dma(&self, lba: u64, pfns: &[usize]) -> KResult<()> {
        if pfns.is_empty() { return Ok(()); }
        let bs = self.block_size() as u64;
        if bs == 0 || 4096 % bs != 0 { return Err(EINVAL); }
        let spb = 4096 / bs;
        for (i, &pfn) in pfns.iter().enumerate() {
            let dst = unsafe { core::slice::from_raw_parts_mut(p2v((pfn as u64) << 12) as *mut u8, 4096) };
            self.read_blocks(lba + (i as u64) * spb, dst)?;
        }
        Ok(())
    }
    /// Zero-bounce write of `len` bytes from physically contiguous RAM at `phys` (page-aligned).
    fn write_phys_dma(&self, lba: u64, phys: u64, len: usize, fua: bool) -> KResult<()> {
        let src = unsafe { core::slice::from_raw_parts(p2v(phys) as *const u8, len) };
        if fua { self.write_blocks_fua(lba, src) } else { self.write_blocks(lba, src) }
    }
    /// Pipelined multi-command zero-bounce write of `(lba, phys, len)` runs (single doorbell per batch on NVMe).
    fn write_phys_batch(&self, items: &[(u64, u64, usize)], fua: bool) -> KResult<()> {
        for &(lba, phys, len) in items {
            if len > 0 {
                self.write_phys_dma(lba, phys, len, fua)?;
            }
        }
        Ok(())
    }
    /// Flush volatile device write caches to durable storage.
    fn flush(&self) -> KResult<()> { Ok(()) }
    /// Whether `count` blocks from `lba` may be written (NVMe: the write grant).
    fn writable(&self, _lba: u64, _count: u64) -> bool { true }
}

/// Partition slice over a parent `BlockDevice` with bounds-checked LBA offsetting.
struct PartDev {
    parent: Arc<dyn BlockDevice>,
    start_lba: u64,
    num_blocks: u64,
    name: String,
}

impl PartDev {
    fn check_range(&self, lba: u64, byte_len: usize) -> KResult<u64> {
        let bs = self.parent.block_size() as usize;
        if bs == 0 || byte_len % bs != 0 {
            return Err(EINVAL);
        }
        let nblks = (byte_len / bs) as u64;
        let end = lba.checked_add(nblks).ok_or(EINVAL)?;
        if end > self.num_blocks {
            return Err(EINVAL);
        }
        self.start_lba.checked_add(lba).ok_or(EINVAL)
    }
}

impl BlockDevice for PartDev {
    fn name(&self) -> &str { &self.name }
    fn block_size(&self) -> u32 { self.parent.block_size() }
    fn num_blocks(&self) -> u64 { self.num_blocks }
    fn read_blocks(&self, lba: u64, buf: &mut [u8]) -> KResult<()> {
        if buf.is_empty() { return Ok(()); }
        let phys = self.check_range(lba, buf.len())?;
        self.parent.read_blocks(phys, buf)
    }
    fn write_blocks(&self, lba: u64, buf: &[u8]) -> KResult<()> {
        if buf.is_empty() { return Ok(()); }
        let phys = self.check_range(lba, buf.len())?;
        self.parent.write_blocks(phys, buf)
    }
    fn write_blocks_fua(&self, lba: u64, buf: &[u8]) -> KResult<()> {
        if buf.is_empty() { return Ok(()); }
        let phys = self.check_range(lba, buf.len())?;
        self.parent.write_blocks_fua(phys, buf)
    }
    fn read_pages_dma(&self, lba: u64, pfns: &[usize]) -> KResult<()> {
        if pfns.is_empty() { return Ok(()); }
        let phys = self.check_range(lba, pfns.len() * 4096)?;
        self.parent.read_pages_dma(phys, pfns)
    }
    fn write_phys_dma(&self, lba: u64, phys: u64, len: usize, fua: bool) -> KResult<()> {
        if len == 0 { return Ok(()); }
        let start = self.check_range(lba, len)?;
        self.parent.write_phys_dma(start, phys, len, fua)
    }
    fn write_phys_batch(&self, items: &[(u64, u64, usize)], fua: bool) -> KResult<()> {
        if items.is_empty() { return Ok(()); }
        let mut translated: Vec<(u64, u64, usize)> = Vec::with_capacity(items.len());
        for &(lba, phys, len) in items {
            if len == 0 { continue; }
            let start = self.check_range(lba, len)?;
            translated.push((start, phys, len));
        }
        if translated.is_empty() { return Ok(()); }
        self.parent.write_phys_batch(&translated, fua)
    }
    fn flush(&self) -> KResult<()> { self.parent.flush() }
    fn writable(&self, lba: u64, count: u64) -> bool {
        lba.checked_add(count).is_some_and(|e| e <= self.num_blocks) && self.parent.writable(self.start_lba + lba, count)
    }
}

#[inline]
fn u32_le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
#[inline]
fn u64_le(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7]])
}

fn part_dev_name(parent_name: &str, part_num: u64) -> String {
    if parent_name.as_bytes().last().map(|b| b.is_ascii_digit()).unwrap_or(false) {
        format!("{}p{}", parent_name, part_num)
    } else {
        format!("{}{}", parent_name, part_num)
    }
}

struct BlkInode {
    dev: Arc<dyn BlockDevice>,
    /// One per disk, shared with its partitions' nodes. Held across the read and the
    /// write of each piece of a write: a write that does not cover whole blocks reads
    /// them and writes them back with its bytes in, and another write to those blocks
    /// in between would be lost.
    write_lock: Arc<SleepMutex<()>>,
    major: u64,
    minor: u64,
    ino: u64,
    /// Its name in /dev (`sda1`), for `unregister`.
    name: String,
    /// `register_one` created that node. False when the name was already taken (the node there
    /// is another disk's) or the device number does not fit one.
    owns_node: AtomicBool,
}

impl Inode for BlkInode {
    fn stat(&self) -> Stat {
        let sz = self.dev.num_blocks() * self.dev.block_size() as u64;
        Stat {
            dev: 5,
            ino: self.ino,
            mode: S_IFBLK | 0o660,
            nlink: 1,
            rdev: mkdev(self.major, self.minor),
            size: sz,
            blksize: self.dev.block_size(),
            blocks: sz / 512,
            ..Default::default()
        }
    }
    fn kind(&self) -> u32 { S_IFBLK }
    fn seekable(&self) -> bool { true }
    fn read_at(&self, off: u64, buf: &mut IoBuf, _f: Option<&File>) -> KResult<usize> {
        let bs = self.dev.block_size() as u64;
        let total = self.dev.num_blocks() * bs;
        if off >= total || buf.len() == 0 { return Ok(0) }
        let want = buf.len().min((total - off) as usize);
        let max_chunk = (256 * 1024).max(bs as usize);
        let mut done = 0usize;
        let mut kbuf = vec![0u8; max_chunk.min(want + bs as usize * 2).max(bs as usize)];
        while done < want {
            let cur_off = off + done as u64;
            let lba = cur_off / bs;
            let in_blk = (cur_off % bs) as usize;
            let rem = want - done;
            let nblks = ((in_blk + rem + bs as usize - 1) / bs as usize).min(kbuf.len() / bs as usize);
            let io_len = nblks * bs as usize;
            self.dev.read_blocks(lba, &mut kbuf[..io_len])?;
            let copy = rem.min(io_len - in_blk);
            buf.put(done, &kbuf[in_blk..in_blk + copy])?;
            done += copy;
        }
        Ok(done)
    }
    /// With `O_DSYNC` (or `O_SYNC`) on the file, the device's write cache is flushed
    /// before the write returns, and a failed flush fails the write.
    fn write_at(&self, off: u64, src: &IoSrc, f: Option<&File>) -> KResult<usize> {
        let bs = self.dev.block_size() as u64;
        let total = self.dev.num_blocks() * bs;
        if off >= total || src.len() == 0 { return Ok(0) }
        let want = src.len().min((total - off) as usize);
        let max_chunk = (256 * 1024).max(bs as usize);
        let mut done = 0usize;
        let mut kbuf = vec![0u8; max_chunk.min(want + bs as usize * 2).max(bs as usize)];
        let mut edge: Vec<u8> = Vec::new();
        while done < want {
            let cur_off = off + done as u64;
            let lba = cur_off / bs;
            let in_blk = (cur_off % bs) as usize;
            let rem = want - done;
            let nblks = ((in_blk + rem + bs as usize - 1) / bs as usize).min(kbuf.len() / bs as usize);
            let io_len = nblks * bs as usize;
            let copy = rem.min(io_len - in_blk);
            let end = in_blk + copy;
            // The caller's bytes are copied before the lock is taken: the copy can fault,
            // and a fault on a FUSE mapping waits for the FUSE server, which may itself
            // write to this disk. Under the lock, the first and last block, if this piece
            // covers them only in part, are read and their other bytes filled in.
            src.get(done, &mut kbuf[in_blk..end])?;
            let _write = self.write_lock.lock();
            if in_blk != 0 {
                edge.resize(bs as usize, 0);
                self.dev.read_blocks(lba, &mut edge)?;
                kbuf[..in_blk].copy_from_slice(&edge[..in_blk]);
            }
            if end != io_len {
                let last = io_len - bs as usize;
                edge.resize(bs as usize, 0);
                if in_blk == 0 || last != 0 {
                    self.dev.read_blocks(lba + nblks as u64 - 1, &mut edge)?;
                }
                kbuf[end..io_len].copy_from_slice(&edge[end - last..]);
            }
            self.dev.write_blocks(lba, &kbuf[..io_len])?;
            done += copy;
        }
        if f.is_some_and(|f| f.flags() & crate::uapi::fs::O_DSYNC != 0) {
            self.dev.flush()?;
        }
        Ok(done)
    }
    /// `fsync`/`fdatasync`: writes go straight to the device (no cache above it),
    /// so flushing the device's volatile write cache is all there is to do.
    fn sync(&self) -> KResult<()> { self.dev.flush() }
    fn ioctl(&self, _f: &File, cmd: u32, arg: u64) -> KResult<i64> {
        let bs = self.dev.block_size();
        let bytes = self.dev.num_blocks() * bs as u64;
        match cmd {
            BLKGETSIZE64 => { uaccess::write(arg, &bytes)?; Ok(0) }
            BLKGETSIZE => { uaccess::write(arg, &(bytes / 512))?; Ok(0) }
            BLKSSZGET | BLKBSZGET => { uaccess::write(arg, &(bs as i32))?; Ok(0) }
            _ => Err(ENOTTY),
        }
    }
    fn as_any(&self) -> &dyn Any { self }
}

static DISKS: SpinLock<Vec<Arc<BlkInode>>> = SpinLock::new(Vec::new());
/// Whole disks only, not their partitions (`flush_all` flushes each disk once).
static WHOLE_DISKS: SpinLock<Vec<Arc<dyn BlockDevice>>> = SpinLock::new(Vec::new());
static NEXT_SD: SpinLock<usize> = SpinLock::new(0);

pub fn open_blk(rdev: u64) -> KResult<Arc<dyn Inode>> {
    let maj = rdev >> 8;
    let min = rdev & 0xff;
    let disks = DISKS.lock();
    disks
        .iter()
        .find(|d| d.major == maj && d.minor == min)
        .cloned()
        .map(|d| d as Arc<dyn Inode>)
        .ok_or(ENXIO)
}

/// Look up a registered `BlockDevice` by device path (e.g. `/dev/nvme0n1`, `/dev/sda`).
pub fn lookup_by_path(path: &[u8]) -> KResult<Arc<dyn BlockDevice>> {
    let inode = fs::resolve_inode(None, path, true)?;
    let st = inode.stat();
    if (st.mode & fs::S_IFMT) != S_IFBLK {
        return Err(EINVAL);
    }
    let maj = st.rdev >> 8;
    let min = st.rdev & 0xff;
    let disks = DISKS.lock();
    disks
        .iter()
        .find(|d| d.major == maj && d.minor == min)
        .map(|d| d.dev.clone())
        .ok_or(ENXIO)
}

/// Flush the volatile write cache of every registered disk (`sync(2)`). A failure is
/// logged; `sync(2)` has no way to report it.
pub fn flush_all() {
    let disks: Vec<Arc<dyn BlockDevice>> = WHOLE_DISKS.lock().clone();
    for dev in disks {
        if let Err(e) = dev.flush() {
            crate::println!("blk: flush of {} failed: {:?}", dev.name(), e);
        }
    }
}

fn register_one(dev_name: &str, major: u64, minor: u64, dev: Arc<dyn BlockDevice>, write_lock: &Arc<SleepMutex<()>>) {
    let inode = Arc::new(BlkInode {
        dev: dev.clone(),
        write_lock: write_lock.clone(),
        major,
        minor,
        ino: fs::alloc_ino(),
        name: String::from(dev_name),
        owns_node: AtomicBool::new(false),
    });
    DISKS.lock().push(inode.clone());
    // Minors are 8 bits wide (`mkdev`, `open_blk`). A larger one, from the 17th SCSI disk on,
    // would give the node another device's number: 2048, the 129th disk's, reads as 8:0, the first
    // disk. Such a disk gets no node.
    let rdev = mkdev(major, minor);
    if rdev >> 8 != major || rdev & 0xff != minor {
        crate::println!("blk: no /dev/{}: device number {}:{} does not fit", dev_name, major, minor);
    } else if fs::dev::mknod(dev_name.as_bytes(), S_IFBLK | 0o660, rdev).is_ok() {
        inode.owns_node.store(true, Ordering::Release);
    }
    let mib = (dev.num_blocks() * dev.block_size() as u64) / (1024 * 1024);
    crate::println!(
        "blk: /dev/{} -> {} ({} sectors x {} B, {} MiB)",
        dev_name, dev.name(), dev.num_blocks(), dev.block_size(), mib
    );
}

/// Scan LBA 1 for a GPT header (`"EFI PART"`), falling back to LBA 0 MBR (`0x55AA`).
fn scan_partitions(dev_name: &str, major: u64, base_minor: u64, dev: &Arc<dyn BlockDevice>, write_lock: &Arc<SleepMutex<()>>) {
    let bs = dev.block_size() as usize;
    let total = dev.num_blocks();
    if bs < 512 || total < 3 {
        return;
    }

    // 1. GPT check at LBA 1
    let mut lba1 = vec![0u8; bs];
    if dev.read_blocks(1, &mut lba1).is_ok() && &lba1[0..8] == b"EFI PART" {
        let hdr_sz = u32_le(&lba1, 12) as usize;
        let part_lba = u64_le(&lba1, 72);
        let num_entries = (u32_le(&lba1, 80) as usize).min(128);
        let entry_size = u32_le(&lba1, 84) as usize;
        if hdr_sz >= 92 && entry_size >= 128 && entry_size <= 4096 && num_entries > 0 && part_lba >= 2 {
            let n_lbas = (num_entries * entry_size).div_ceil(bs);
            if part_lba.checked_add(n_lbas as u64).map_or(false, |e| e <= total) {
                let mut tbl = vec![0u8; n_lbas * bs];
                if dev.read_blocks(part_lba, &mut tbl).is_ok() {
                    for i in 0..num_entries {
                        let off = i * entry_size;
                        let e = &tbl[off..off + 128];
                        if e[0..16].iter().all(|&b| b == 0) {
                            continue;
                        }
                        let first_lba = u64_le(e, 32);
                        let last_lba = u64_le(e, 40);
                        if first_lba == 0 || last_lba < first_lba || last_lba >= total {
                            continue;
                        }
                        let part_num = (i + 1) as u64;
                        if part_num > 15 || base_minor + part_num > 255 {
                            continue;
                        }
                        let pdev = Arc::new(PartDev {
                            parent: dev.clone(),
                            start_lba: first_lba,
                            num_blocks: last_lba - first_lba + 1,
                            name: format!("{} [GPT #{}]", dev.name(), part_num),
                        });
                        let pname = part_dev_name(dev_name, part_num);
                        register_one(&pname, major, base_minor + part_num, pdev, write_lock);
                    }
                }
            }
        }
        return;
    }

    // 2. MBR fallback at LBA 0 (skipping FAT VBRs and protective 0xEE entries)
    let mut lba0 = vec![0u8; bs];
    if dev.read_blocks(0, &mut lba0).is_err() {
        return;
    }
    if lba0[510] != 0x55 || lba0[511] != 0xAA {
        return;
    }
    // Reject unpartitioned FAT16/FAT32 VBRs whose boot sector also ends in 0x55AA.
    if &lba0[82..87] == b"FAT32" || &lba0[54..57] == b"FAT" {
        return;
    }
    // Valid MBR partition slots have bootable flag 0x00 or 0x80.
    for i in 0..4 {
        let status = lba0[446 + i * 16];
        if status != 0x00 && status != 0x80 {
            return;
        }
    }
    for i in 0..4 {
        let off = 446 + i * 16;
        let ptype = lba0[off + 4];
        if ptype == 0 || ptype == 0xEE {
            continue;
        }
        let start_lba = u32_le(&lba0, off + 8) as u64;
        let count = u32_le(&lba0, off + 12) as u64;
        if start_lba == 0 || count == 0 {
            continue;
        }
        if start_lba.checked_add(count).map_or(true, |e| e > total) {
            continue;
        }
        let part_num = (i + 1) as u64;
        if base_minor + part_num > 255 {
            continue;
        }
        let pdev = Arc::new(PartDev {
            parent: dev.clone(),
            start_lba,
            num_blocks: count,
            name: format!("{} [MBR #{}]", dev.name(), part_num),
        });
        let pname = part_dev_name(dev_name, part_num);
        register_one(&pname, major, base_minor + part_num, pdev, write_lock);
    }
}

/// Register a block device under an explicit `/dev/<name>` with `(major, minor)`,
/// and automatically scan GPT / MBR partitions.
pub fn register_named(dev_name: &str, major: u64, minor: u64, dev: Arc<dyn BlockDevice>) -> String {
    let write_lock = Arc::new(SleepMutex::new(()));
    register_one(dev_name, major, minor, dev.clone(), &write_lock);
    WHOLE_DISKS.lock().push(dev.clone());
    scan_partitions(dev_name, major, minor, &dev, &write_lock);
    String::from(dev_name)
}

/// Linux's SCSI disk majors: 16 disks on each, 16 minors per disk (the disk and 15 partitions).
const SD_MAJORS: [u64; 16] = [8, 65, 66, 67, 68, 69, 70, 71, 128, 129, 130, 131, 132, 133, 134, 135];

/// Register a SCSI / USB Mass Storage disk as `/dev/sda`..`sdz`, `sdaa`.. with Linux's device
/// numbers: the 17th disk is `sdq` on major 65, minor 0. Minors are 8 bits wide, so a major
/// holds 16 disks; after 256 disks since boot a new one is refused.
pub fn register(dev: Arc<dyn BlockDevice>) -> String {
    let mut n = NEXT_SD.lock();
    let idx = *n;
    if idx >= SD_MAJORS.len() * 16 {
        drop(n);
        crate::println!("blk: no SCSI disk number left for {}", dev.name());
        return String::new();
    }
    *n += 1;
    drop(n);
    let letter = |i: usize| (b'a' + i as u8) as char;
    let dev_name = if idx < 26 {
        format!("sd{}", letter(idx))
    } else {
        format!("sd{}{}", letter(idx / 26 - 1), letter(idx % 26))
    };
    register_named(&dev_name, SD_MAJORS[idx / 16], (idx % 16) as u64 * 16, dev)
}

/// Remove a disk added by `register` and its partitions: their /dev nodes go, and opening
/// their device numbers fails with ENXIO. Files already open keep their inode, and so the
/// driver's device object, whose I/O the driver now refuses. A node is unlinked only if this
/// disk created it and it still has this disk's device number: names can repeat (the 257th disk
/// is `sda` again), and the node under a repeated name belongs to the disk that had it first.
pub fn unregister(dev: &Arc<dyn BlockDevice>) {
    let removed: Vec<Arc<BlkInode>> = {
        let mut disks = DISKS.lock();
        let Some((major, base)) = disks.iter().find(|d| Arc::ptr_eq(&d.dev, dev)).map(|d| (d.major, d.minor)) else { return };
        let (gone, keep) = disks.drain(..).partition(|d| d.major == major && d.minor >= base && d.minor < base + 16);
        *disks = keep;
        gone
    };
    for d in removed {
        let rdev = mkdev(d.major, d.minor);
        if d.owns_node.load(Ordering::Acquire) && fs::dev::unlink_blk(d.name.as_bytes(), rdev).is_ok() {
            crate::println!("blk: /dev/{} removed", d.name);
        }
    }
}
