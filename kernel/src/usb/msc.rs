//! USB Mass Storage (Bulk-Only Transport + SCSI Transparent Command Set) -> `blk.rs` (`/dev/sda`).
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use core::sync::atomic::{AtomicU32, Ordering};
use crate::blk::{self, BlockDevice};
use crate::errno::*;
use crate::sync::SpinLock;
use super::xhci::{Xhci, EP_BULK_IN, EP_BULK_OUT};

const CBW_SIG: u32 = 0x4342_5355; // "USBC"
const CSW_SIG: u32 = 0x5342_5355; // "USBS"
/// Largest data phase of one READ or WRITE, whatever the block size.
const MAX_XFER: usize = 64 * 1024;

struct UsbMsc {
    xhci: Arc<Xhci>,
    slot: u8,
    in_dci: u8,
    out_dci: u8,
    name: String,
    block_size: u32,
    num_blocks: u64,
    tag: AtomicU32,
    io_lock: SpinLock<()>,
}

impl UsbMsc {
    fn scsi_cmd(&self, cdb: &[u8], data_in: bool, data: &mut [u8]) -> KResult<usize> {
        let _g = self.io_lock.lock();
        let tag = self.tag.fetch_add(1, Ordering::Relaxed) + 1;
        let mut cbw = [0u8; 31];
        cbw[0..4].copy_from_slice(&CBW_SIG.to_le_bytes());
        cbw[4..8].copy_from_slice(&tag.to_le_bytes());
        cbw[8..12].copy_from_slice(&(data.len() as u32).to_le_bytes());
        cbw[12] = if data_in { 0x80 } else { 0x00 };
        cbw[13] = 0; // LUN 0
        cbw[14] = cdb.len().min(16) as u8;
        cbw[15..15 + cdb.len().min(16)].copy_from_slice(&cdb[..cdb.len().min(16)]);

        self.xhci.bulk_xfer(self.slot, self.out_dci, false, &mut cbw).map_err(|_| EIO)?;
        let mut got = 0usize;
        if !data.is_empty() {
            match self.xhci.bulk_xfer(self.slot, if data_in { self.in_dci } else { self.out_dci }, data_in, data) {
                Ok(n) => got = n,
                Err(_) => {
                    let dci = if data_in { self.in_dci } else { self.out_dci };
                    self.xhci.reset_endpoint(self.slot, dci);
                }
            }
        }
        let mut csw = [0u8; 13];
        if self.xhci.bulk_xfer(self.slot, self.in_dci, true, &mut csw).is_err() {
            self.xhci.reset_endpoint(self.slot, self.in_dci);
            self.xhci.bulk_xfer(self.slot, self.in_dci, true, &mut csw).map_err(|_| EIO)?;
        }
        let sig = u32::from_le_bytes([csw[0], csw[1], csw[2], csw[3]]);
        let rtag = u32::from_le_bytes([csw[4], csw[5], csw[6], csw[7]]);
        let status = csw[12];
        if sig != CSW_SIG || rtag != tag || status != 0 {
            return Err(EIO);
        }
        Ok(got)
    }
}

impl BlockDevice for UsbMsc {
    fn name(&self) -> &str { &self.name }
    fn block_size(&self) -> u32 { self.block_size }
    fn num_blocks(&self) -> u64 { self.num_blocks }
    fn read_blocks(&self, lba: u64, buf: &mut [u8]) -> KResult<()> {
        let bs = self.block_size as usize;
        if buf.len() % bs != 0 { return Err(EINVAL) }
        let mut rem = buf.len() / bs;
        let mut cur_lba = lba;
        let mut off = 0usize;
        while rem > 0 {
            let cnt = rem.min(MAX_XFER / bs) as u16; // up to 64 KiB per command
            let mut cdb = [0u8; 10];
            cdb[0] = 0x28; // READ(10)
            cdb[2..6].copy_from_slice(&(cur_lba as u32).to_be_bytes());
            cdb[7..9].copy_from_slice(&cnt.to_be_bytes());
            let bytes = (cnt as usize) * bs;
            self.scsi_cmd(&cdb, true, &mut buf[off..off + bytes])?;
            cur_lba += cnt as u64;
            off += bytes;
            rem -= cnt as usize;
        }
        Ok(())
    }
    fn write_blocks(&self, lba: u64, buf: &[u8]) -> KResult<()> {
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
            let mut cdb = [0u8; 10];
            cdb[0] = 0x2A; // WRITE(10)
            cdb[2..6].copy_from_slice(&(cur_lba as u32).to_be_bytes());
            cdb[7..9].copy_from_slice(&cnt.to_be_bytes());
            self.scsi_cmd(&cdb, false, &mut scratch[..bytes])?;
            cur_lba += cnt as u64;
            off += bytes;
            rem -= cnt as usize;
        }
        Ok(())
    }
}

pub fn attach(
    xhci: &Arc<Xhci>,
    slot: u8,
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
        in_dci,
        out_dci,
        name: product_name.clone(),
        block_size: 512,
        num_blocks: 0,
        tag: AtomicU32::new(0),
        io_lock: SpinLock::new(()),
    };

    // SCSI INQUIRY (36 bytes)
    let mut inq = [0u8; 36];
    let inq_cdb = [0x12, 0, 0, 0, 36, 0];
    let mut label = product_name;
    if tmp.scsi_cmd(&inq_cdb, true, &mut inq).is_ok() {
        let vend = core::str::from_utf8(&inq[8..16]).unwrap_or("").trim();
        let prod = core::str::from_utf8(&inq[16..32]).unwrap_or("").trim();
        if !prod.is_empty() {
            label = if vend.is_empty() { String::from(prod) } else { format!("{} {}", vend, prod) };
        }
    }

    // SCSI TEST UNIT READY (retry once with REQUEST SENSE to clear Unit Attention)
    let tur = [0x00u8; 6];
    if tmp.scsi_cmd(&tur, true, &mut []).is_err() {
        let mut sense = [0u8; 18];
        let _ = tmp.scsi_cmd(&[0x03, 0, 0, 0, 18, 0], true, &mut sense);
        let _ = tmp.scsi_cmd(&tur, true, &mut []);
    }

    // SCSI READ CAPACITY (10)
    let mut cap = [0u8; 8];
    if tmp.scsi_cmd(&[0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0], true, &mut cap).is_err() {
        crate::println!("usb-msc: READ_CAPACITY_10 failed on slot {}", slot);
        return;
    }
    let last_lba = u32::from_be_bytes([cap[0], cap[1], cap[2], cap[3]]) as u64;
    // 0 means 512, as in Linux's sd driver.
    let block_size = match u32::from_be_bytes([cap[4], cap[5], cap[6], cap[7]]) { 0 => 512, n => n };
    // At least one block must fit in a command. Any such size will do for raw I/O, 520 bytes
    // included; `read_pages_dma` checks for itself that a size divides 4096.
    if !(512..=MAX_XFER).contains(&(block_size as usize)) {
        crate::println!("usb-msc: unsupported block size {} on slot {}", block_size, slot);
        return;
    }
    let msc = Arc::new(UsbMsc {
        xhci: xhci.clone(),
        slot,
        in_dci,
        out_dci,
        name: label,
        block_size,
        num_blocks: last_lba + 1,
        tag: AtomicU32::new(tmp.tag.load(Ordering::Relaxed)),
        io_lock: SpinLock::new(()),
    });
    blk::register(msc);
}
