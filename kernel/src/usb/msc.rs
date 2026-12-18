//! USB Mass Storage (Bulk-Only Transport + SCSI Transparent Command Set) -> `blk.rs` (`/dev/sda`).
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use crate::blk::{self, BlockDevice};
use crate::errno::*;
use crate::sync::{SleepMutex, SpinLock};
use super::xhci::{Xhci, EP_BULK_IN, EP_BULK_OUT};

const CBW_SIG: u32 = 0x4342_5355; // "USBC"
const CSW_SIG: u32 = 0x5342_5355; // "USBS"
/// Largest data phase of one READ or WRITE, whatever the block size.
const MAX_XFER: usize = 64 * 1024;
/// How long one transfer may take.
const XFER_TIMEOUT_MS: u64 = 2_000;
/// The same for the CSW of SYNCHRONIZE CACHE, which the device sends once its whole cache is on
/// the medium: the base command timeout of Linux's sd driver (SD_TIMEOUT).
const FLUSH_TIMEOUT_MS: u64 = 30_000;

/// Why a Bulk-Only command failed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fail {
    /// The disk was unplugged before the command went out.
    Gone,
    /// CSW status 1 (command failed): the device holds sense data for REQUEST SENSE.
    Check,
    /// Anything else: a failed transfer, a malformed CSW, a phase error, or a data phase
    /// that does not agree with good status.
    Io,
}

struct UsbMsc {
    xhci: Arc<Xhci>,
    slot: u8,
    /// The Bulk-Only interface, for its class reset.
    iface: u8,
    /// Unplugged: every later command fails with ENODEV before anything is sent. A disk
    /// plugged in later, even on the same slot, gets a new object; open files keep this one.
    gone: AtomicBool,
    in_dci: u8,
    out_dci: u8,
    name: String,
    block_size: u32,
    num_blocks: u64,
    tag: AtomicU32,
    /// One Bulk-Only command at a time. A FIFO sleeping lock: a flush can hold it for `FLUSH_TIMEOUT_MS`.
    io_lock: SleepMutex<()>,
    /// The device reports bogus CSW residues (see `scsi_cmd`): they are ignored.
    ignore_residue: AtomicBool,
    /// From MODE SENSE at attach: WRITE(10)/WRITE(16) honours the FUA bit (DPOFUA)...
    dpofua: bool,
    /// ...and the caching page's WCE bit (None without a whole caching page).
    write_cache: Option<bool>,
    /// The device does not implement SYNCHRONIZE CACHE, and no caching page says it has a write
    /// cache (see `flush`): none is sent from then on.
    no_sync_cache: AtomicBool,
}

impl UsbMsc {
    /// After a failed transfer: bring the endpoint back into use, unless the device is gone. When that fails,
    /// run Bulk-Only reset recovery and return an error.
    fn recover(&self, dci: u8, cc: u8) -> Result<(), Fail> {
        if self.gone.load(Ordering::Acquire) { return Err(Fail::Gone) }
        // (0xfe, 0xff: no answer, so nothing halted)
        if cc < 0xfe && !self.xhci.clear_halt(self.slot, dci, cc) {
            self.reset_recovery(cc)?;
            return Err(Fail::Io);
        }
        Ok(())
    }

    /// Bulk-Only reset recovery (USB Mass Storage Bulk-Only Transport 1.0, 5.3.4), for a device that may be
    /// out of step with the commands: the class reset, then the halt cleared on both bulk endpoints, on the
    /// device and on the controller.
    fn reset_recovery(&self, cc: u8) -> Result<(), Fail> {
        if self.gone.load(Ordering::Acquire) { return Err(Fail::Gone) }
        let reset = self.xhci.control_xfer(self.slot, [0x21, 0xff, 0, 0, self.iface, 0, 0, 0], false, &mut []);
        let bulk_in = self.xhci.clear_halt(self.slot, self.in_dci, cc);
        let bulk_out = self.xhci.clear_halt(self.slot, self.out_dci, cc);
        crate::println!("usb-msc: slot {}: reset recovery after error {}: {}", self.slot, cc,
            if reset.is_ok() && bulk_in && bulk_out { "done" } else { "failed" });
        if reset.is_ok() && bulk_in && bulk_out { Ok(()) } else { Err(Fail::Io) }
    }

    /// One Bulk-Only command: CBW, data phase (if any), CSW. Success needs good status and
    /// a data phase that agrees with it. With `exact` the whole transfer must have moved
    /// (residue 0), as READ, WRITE and READ CAPACITY need; without it the device may return
    /// less than asked (INQUIRY, REQUEST SENSE). Returns the number of valid bytes: the
    /// transfer length less the residue, or the bytes moved where residues are ignored.
    fn scsi_cmd(&self, cdb: &[u8], data_in: bool, data: &mut [u8], exact: bool) -> KResult<usize> {
        let _g = self.io_lock.lock();
        self.scsi_cmd_locked(cdb, data_in, data, exact).map_err(|f| match f {
            Fail::Gone => ENODEV,
            Fail::Check | Fail::Io => EIO,
        })
    }

    /// `scsi_cmd` for a caller that holds `io_lock`, so that a command and the REQUEST SENSE
    /// that reads its sense data cannot be separated by another command.
    fn scsi_cmd_locked(&self, cdb: &[u8], data_in: bool, data: &mut [u8], exact: bool) -> Result<usize, Fail> {
        // Checked under io_lock, which `disconnect` takes after setting it and before the
        // slot is disabled: no command of a removed disk reaches the slot's next device.
        if self.gone.load(Ordering::Acquire) { return Err(Fail::Gone) }
        let tag = self.tag.fetch_add(1, Ordering::Relaxed) + 1;
        let mut cbw = [0u8; 31];
        cbw[0..4].copy_from_slice(&CBW_SIG.to_le_bytes());
        cbw[4..8].copy_from_slice(&tag.to_le_bytes());
        cbw[8..12].copy_from_slice(&(data.len() as u32).to_le_bytes());
        cbw[12] = if data_in { 0x80 } else { 0x00 };
        cbw[13] = 0; // LUN 0
        cbw[14] = cdb.len().min(16) as u8;
        cbw[15..15 + cdb.len().min(16)].copy_from_slice(&cdb[..cdb.len().min(16)]);

        match self.xhci.bulk_xfer(self.slot, self.out_dci, false, &mut cbw, XFER_TIMEOUT_MS) {
            Ok(n) if n == cbw.len() => {}
            Ok(_) => {
                self.reset_recovery(0)?;
                return Err(Fail::Io);
            }
            Err(cc) => {
                // A command block refused: the device is out of step.
                if cc < 0xfe { self.reset_recovery(cc)?; }
                return Err(Fail::Io);
            }
        }
        let mut got = 0usize;
        let mut data_ok = true;
        if !data.is_empty() {
            let dci = if data_in { self.in_dci } else { self.out_dci };
            match self.xhci.bulk_xfer(self.slot, dci, data_in, data, XFER_TIMEOUT_MS) {
                Ok(n) => got = n,
                Err(cc) => {
                    // Clear the halt, then still read the CSW: the device sends it before it
                    // takes another command. The command has failed whatever its status says.
                    data_ok = false;
                    self.recover(dci, cc)?;
                }
            }
        }
        let mut csw = [0u8; 13];
        let csw_ms = if cdb[0] == 0x35 { FLUSH_TIMEOUT_MS } else { XFER_TIMEOUT_MS };
        let csw_len = match self.xhci.bulk_xfer(self.slot, self.in_dci, true, &mut csw, csw_ms) {
            Ok(n) => n,
            // A STALL or transfer error in place of the CSW: clear it and read the CSW once more.
            Err(cc) => {
                self.recover(self.in_dci, cc)?;
                csw = [0; 13];
                match self.xhci.bulk_xfer(self.slot, self.in_dci, true, &mut csw, csw_ms) {
                    Ok(n) => n,
                    Err(cc) => {
                        if cc < 0xfe { self.reset_recovery(cc)?; }
                        return Err(Fail::Io);
                    }
                }
            }
        };
        let sig = u32::from_le_bytes([csw[0], csw[1], csw[2], csw[3]]);
        let rtag = u32::from_le_bytes([csw[4], csw[5], csw[6], csw[7]]);
        let mut residue = u32::from_le_bytes([csw[8], csw[9], csw[10], csw[11]]) as usize;
        let status = csw[12];
        let len = data.len();
        // A status block that is not one (not 13 bytes, or not its signature or tag), or a phase error: the device
        // is out of step.
        if csw_len != csw.len() || sig != CSW_SIG || rtag != tag || status > 1 {
            self.reset_recovery(0)?;
            return Err(Fail::Io);
        }
        // A device that sends all of INQUIRY or READ CAPACITY(10) with good status and still
        // reports a residue makes its residues up: ignore them from then on, as Linux does.
        if residue != 0 && status == 0 && data_ok && got == len && matches!((cdb[0], len), (0x12, 36) | (0x25, 8)) {
            if !self.ignore_residue.swap(true, Ordering::Relaxed) {
                crate::println!("usb-msc: slot {}: bogus CSW residue, residues ignored", self.slot);
            }
        }
        // What the data phase moved counts then: a short REQUEST SENSE is still a valid one.
        if self.ignore_residue.load(Ordering::Relaxed) { residue = len - got }
        // A residue larger than the transfer is malformed whatever the status.
        if residue > len {
            return Err(Fail::Io);
        }
        if status == 1 { return Err(Fail::Check) }
        // Good status: the device must have moved at least the bytes it reports as valid.
        if !data_ok || got < len - residue || (exact && residue != 0) {
            return Err(Fail::Io);
        }
        Ok(len - residue)
    }

    /// The READ or WRITE CDB for `cnt` blocks at `lba`: the 10-byte form, or on a disk of
    /// more than 2^32 blocks the 16-byte one, whose LBA field is 64 bits wide (as Linux's sd).
    /// Sets the FUA bit (byte 1 bit 3 in both WRITE(10) and WRITE(16)) when `write && fua`.
    fn rw_cdb(&self, write: bool, lba: u64, cnt: u16, fua: bool) -> ([u8; 16], usize) {
        let mut cdb = [0u8; 16];
        if write && fua { cdb[1] = 0x08; }
        if self.num_blocks > 1 << 32 {
            cdb[0] = if write { 0x8A } else { 0x88 }; // WRITE(16) / READ(16)
            cdb[2..10].copy_from_slice(&lba.to_be_bytes());
            cdb[10..14].copy_from_slice(&(cnt as u32).to_be_bytes());
            (cdb, 16)
        } else {
            cdb[0] = if write { 0x2A } else { 0x28 }; // WRITE(10) / READ(10)
            cdb[2..6].copy_from_slice(&(lba as u32).to_be_bytes());
            cdb[7..9].copy_from_slice(&cnt.to_be_bytes());
            (cdb, 10)
        }
    }

    /// REQUEST SENSE for a caller that holds `io_lock`: (sense key, ASC, ASCQ) of current
    /// sense data, fixed or descriptor format. Deferred sense (about an earlier command)
    /// gives None: it says nothing about the command that just failed.
    fn request_sense_locked(&self) -> Option<(u8, u8, u8)> {
        let mut s = [0u8; 18];
        let n = self.scsi_cmd_locked(&[0x03, 0, 0, 0, 18, 0], true, &mut s, false).ok()?;
        match s[0] & 0x7f {
            0x70 if n >= 14 => Some((s[2] & 0x0f, s[12], s[13])),
            0x72 if n >= 4 => Some((s[1] & 0x0f, s[2], s[3])),
            _ => None,
        }
    }

    /// MODE SENSE(6) of all pages, 192 bytes, as Linux asks USB disks (some fail a request
    /// for page 08h alone): (DPOFUA, WCE). A device that answers nothing usable is taken as
    /// without FUA and with an unknown cache.
    fn mode_sense(&self) -> (bool, Option<bool>) {
        let mut b = [0u8; 192];
        match self.scsi_cmd(&[0x1A, 0, 0x3F, 0, b.len() as u8, 0], true, &mut b, false) {
            Ok(n) if n >= 4 => {
                // Only the bytes the mode data length declares (it does not count itself).
                let end = (b[0] as usize + 1).min(n);
                let pages = b.get(4 + b[3] as usize..end).unwrap_or(&[]);
                (b[2] & 0x10 != 0, caching_wce(pages))
            }
            _ => (false, None),
        }
    }

    /// WRITE(10)/WRITE(16) of whole blocks, with the FUA bit when `fua`.
    fn write_cmds(&self, lba: u64, buf: &[u8], fua: bool) -> KResult<()> {
        // Before any data is copied for the device, whatever its block size was.
        if self.gone.load(Ordering::Acquire) { return Err(ENODEV) }
        let bs = self.block_size as usize;
        if buf.len() % bs != 0 { return Err(EINVAL) }
        let mut rem = buf.len() / bs;
        let mut cur_lba = lba;
        let mut off = 0usize;
        let mut scratch = alloc::vec![0u8; MAX_XFER];
        while rem > 0 {
            let cnt = rem.min(MAX_XFER / bs) as u16;
            let bytes = (cnt as usize) * bs;
            scratch[..bytes].copy_from_slice(&buf[off..off + bytes]);
            let (cdb, n) = self.rw_cdb(true, cur_lba, cnt, fua);
            self.scsi_cmd(&cdb[..n], false, &mut scratch[..bytes], true)?;
            cur_lba += cnt as u64;
            off += bytes;
            rem -= cnt as usize;
        }
        Ok(())
    }
}

/// WCE of the caching mode page (08h) in `pages`, or None when it is missing, cut short, or
/// shorter than the SCSI-2 caching page (page length 0Ah): only a whole page is believed.
fn caching_wce(mut pages: &[u8]) -> Option<bool> {
    while pages.len() >= 2 {
        // A page in sub-page format (SPF) has a 4-byte header and is never the caching page.
        let spf = pages[0] & 0x40 != 0;
        let (hdr, len) = if spf {
            (4, u16::from_be_bytes([*pages.get(2)?, *pages.get(3)?]) as usize)
        } else {
            (2, pages[1] as usize)
        };
        let page = pages.get(..hdr + len)?;
        if !spf && page[0] & 0x3f == 0x08 {
            return (len >= 0x0a).then(|| page[2] & 0x04 != 0);
        }
        pages = &pages[hdr + len..];
    }
    None
}

impl BlockDevice for UsbMsc {
    fn name(&self) -> &str { &self.name }
    fn block_size(&self) -> u32 { self.block_size }
    fn num_blocks(&self) -> u64 { self.num_blocks }
    fn read_blocks(&self, lba: u64, buf: &mut [u8]) -> KResult<()> {
        if self.gone.load(Ordering::Acquire) { return Err(ENODEV) }
        let bs = self.block_size as usize;
        if buf.len() % bs != 0 { return Err(EINVAL) }
        let mut rem = buf.len() / bs;
        let mut cur_lba = lba;
        let mut off = 0usize;
        while rem > 0 {
            let cnt = rem.min(MAX_XFER / bs) as u16; // up to 64 KiB per command
            let (cdb, n) = self.rw_cdb(false, cur_lba, cnt, false);
            let bytes = (cnt as usize) * bs;
            self.scsi_cmd(&cdb[..n], true, &mut buf[off..off + bytes], true)?;
            cur_lba += cnt as u64;
            off += bytes;
            rem -= cnt as usize;
        }
        Ok(())
    }
    fn write_blocks(&self, lba: u64, buf: &[u8]) -> KResult<()> {
        self.write_cmds(lba, buf, false)
    }
    /// The FUA bit on a device that reports DPOFUA; otherwise the write, then a flush. A
    /// write-through disk needs neither: the write is on the medium when it completes.
    fn write_blocks_fua(&self, lba: u64, buf: &[u8]) -> KResult<()> {
        if self.dpofua && self.write_cache != Some(false) {
            self.write_cmds(lba, buf, true)
        } else {
            self.write_cmds(lba, buf, false)?;
            self.flush()
        }
    }
    /// SYNCHRONIZE CACHE(10) over the whole medium (LBA 0, 0 blocks). Commands run one at a
    /// time under `io_lock`, so it covers every write that completed before it.
    /// - WCE=0, a write-through disk: nothing to flush, nothing is sent.
    /// - No readable caching page: the command is sent. If the device answers that it does not
    ///   implement it (ILLEGAL REQUEST with ASC 20h, invalid operation code, or 24h, invalid
    ///   field in CDB), it is taken as write-through, as Linux takes any disk without that page.
    /// - Anything else that fails is EIO, including that same answer from a disk with WCE=1.
    fn flush(&self) -> KResult<()> {
        if self.gone.load(Ordering::Acquire) { return Err(ENODEV) }
        if self.write_cache == Some(false) || self.no_sync_cache.load(Ordering::Relaxed) { return Ok(()) }
        // The command and its REQUEST SENSE under one hold of io_lock: no other command can
        // replace the sense data in between.
        let g = self.io_lock.lock();
        let r = self.scsi_cmd_locked(&[0x35, 0, 0, 0, 0, 0, 0, 0, 0, 0], false, &mut [], true);
        let sense = if r == Err(Fail::Check) { self.request_sense_locked() } else { None };
        drop(g);
        match r {
            Ok(_) => Ok(()),
            Err(Fail::Gone) => Err(ENODEV),
            Err(Fail::Check) if self.write_cache.is_none() && matches!(sense, Some((0x05, 0x20 | 0x24, _))) => {
                self.no_sync_cache.store(true, Ordering::Relaxed);
                crate::println!("usb-msc: {}: no SYNCHRONIZE CACHE and no caching page, taken as write-through", self.name);
                Ok(())
            }
            Err(f) => {
                crate::println!("usb-msc: {}: SYNCHRONIZE CACHE failed ({:?}, sense {:?})", self.name, f, sense);
                Err(EIO)
            }
        }
    }
}

/// Every registered disk, for `disconnect`.
static DEVICES: SpinLock<alloc::vec::Vec<Arc<UsbMsc>>> = SpinLock::new(alloc::vec::Vec::new());

/// The device on `slot` of `xhci` is gone (unplugged, or behind a hub that went). Called
/// before the slot is disabled: mark each disk there gone, let a command in flight finish
/// (`io_lock`), then remove its /dev nodes. Files still open get ENODEV from then on. Sleeps.
pub fn disconnect(xhci: &Arc<Xhci>, slot: u8) {
    let removed = {
        let mut devs = DEVICES.lock();
        let (gone, keep): (alloc::vec::Vec<_>, _) = devs.drain(..).partition(|m| m.slot == slot && Arc::ptr_eq(&m.xhci, xhci));
        *devs = keep;
        gone
    };
    for m in removed {
        m.gone.store(true, Ordering::Release);
        // Wait for any command in flight to finish before disabling the slot.
        drop(m.io_lock.lock());
        crate::println!("usb-msc: {} on slot {} unplugged", m.name, slot);
        blk::unregister(&(m as Arc<dyn BlockDevice>));
    }
}

pub fn attach(
    xhci: &Arc<Xhci>,
    slot: u8,
    iface: u8,
    speed: u8,
    product_name: String,
    ep_in: u8,
    ep_in_mps: u16,
    ep_out: u8,
    ep_out_mps: u16,
) {
    let in_dci = (ep_in & 0x0f) * 2 + 1;
    let out_dci = (ep_out & 0x0f) * 2;
    if !xhci.configure_endpoint(slot, in_dci, EP_BULK_IN, ep_in_mps.max(64), 0, speed) {
        crate::println!("usb-msc: configure Bulk IN ep failed (slot {})", slot);
        return;
    }
    if !xhci.configure_endpoint(slot, out_dci, EP_BULK_OUT, ep_out_mps.max(64), 0, speed) {
        crate::println!("usb-msc: configure Bulk OUT ep failed (slot {})", slot);
        return;
    }

    let tmp = UsbMsc {
        xhci: xhci.clone(),
        slot,
        iface,
        gone: AtomicBool::new(false),
        in_dci,
        out_dci,
        name: product_name.clone(),
        block_size: 512,
        num_blocks: 0,
        tag: AtomicU32::new(0),
        io_lock: SleepMutex::new(()),
        ignore_residue: AtomicBool::new(false),
        dpofua: false,
        write_cache: None,
        no_sync_cache: AtomicBool::new(false),
    };

    // SCSI INQUIRY (36 bytes)
    let mut inq = [0u8; 36];
    let inq_cdb = [0x12, 0, 0, 0, 36, 0];
    let mut label = product_name;
    if tmp.scsi_cmd(&inq_cdb, true, &mut inq, false).is_ok() {
        let vend = core::str::from_utf8(&inq[8..16]).unwrap_or("").trim();
        let prod = core::str::from_utf8(&inq[16..32]).unwrap_or("").trim();
        if !prod.is_empty() {
            label = if vend.is_empty() { String::from(prod) } else { format!("{} {}", vend, prod) };
        }
    }

    // SCSI TEST UNIT READY (retry once with REQUEST SENSE to clear Unit Attention)
    let tur = [0x00u8; 6];
    if tmp.scsi_cmd(&tur, true, &mut [], true).is_err() {
        let mut sense = [0u8; 18];
        let _ = tmp.scsi_cmd(&[0x03, 0, 0, 0, 18, 0], true, &mut sense, false);
        let _ = tmp.scsi_cmd(&tur, true, &mut [], true);
    }

    // SCSI READ CAPACITY (10)
    let mut cap = [0u8; 8];
    if tmp.scsi_cmd(&[0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0], true, &mut cap, true).is_err() {
        crate::println!("usb-msc: READ_CAPACITY_10 failed on slot {}", slot);
        return;
    }
    let mut last_lba = u32::from_be_bytes([cap[0], cap[1], cap[2], cap[3]]) as u64;
    let mut block_size = u32::from_be_bytes([cap[4], cap[5], cap[6], cap[7]]);
    // A last LBA of FFFFFFFFh means the disk is too large for READ CAPACITY(10): READ
    // CAPACITY(16) (SERVICE ACTION IN(16), action 10h) gives the 64-bit value.
    if last_lba == u32::MAX as u64 {
        let mut cap16 = [0u8; 32];
        let cdb = [0x9E, 0x10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, cap16.len() as u8, 0, 0];
        match tmp.scsi_cmd(&cdb, true, &mut cap16, false) {
            Ok(n) if n >= 12 => {
                last_lba = u64::from_be_bytes(cap16[0..8].try_into().unwrap());
                block_size = u32::from_be_bytes([cap16[8], cap16[9], cap16[10], cap16[11]]);
            }
            _ => crate::println!("usb-msc: READ_CAPACITY_16 failed on slot {}, using 2^32 blocks", slot),
        }
    }
    // 0 means 512, as in Linux's sd driver.
    if block_size == 0 { block_size = 512 }
    // At least one block must fit in a command. Any such size will do for raw I/O, 520 bytes
    // included; `read_pages_dma` checks for itself that a size divides 4096.
    if !(512..=MAX_XFER).contains(&(block_size as usize)) {
        crate::println!("usb-msc: unsupported block size {} on slot {}", block_size, slot);
        return;
    }
    let Some(num_blocks) = last_lba.checked_add(1).filter(|n| n.checked_mul(block_size as u64).is_some()) else {
        crate::println!("usb-msc: unusable capacity on slot {}", slot);
        return;
    };
    let (dpofua, write_cache) = tmp.mode_sense();
    crate::println!("usb-msc: slot {}: DPOFUA {}, write cache {:?}", slot, dpofua, write_cache);
    let msc = Arc::new(UsbMsc {
        xhci: xhci.clone(),
        slot,
        iface,
        gone: AtomicBool::new(false),
        in_dci,
        out_dci,
        name: label,
        block_size,
        num_blocks,
        tag: AtomicU32::new(tmp.tag.load(Ordering::Relaxed)),
        io_lock: SleepMutex::new(()),
        ignore_residue: AtomicBool::new(tmp.ignore_residue.load(Ordering::Relaxed)),
        dpofua,
        write_cache,
        no_sync_cache: AtomicBool::new(false),
    });
    DEVICES.lock().push(msc.clone());
    blk::register(msc);
}
