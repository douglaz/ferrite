//! USB Core: enumeration, descriptor parsing, `/sys/bus/usb/devices/*` & `/dev/bus/usb/*` (for `lsusb`).
pub mod hid;
pub mod hid_parse;
pub mod hub;
pub mod msc;
pub mod uvc;
pub mod xhci;

use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::any::Any;
use crate::errno::*;
use crate::fs::{self, dev::mkdev, File, Inode, IoBuf, IoSrc, Stat, S_IFCHR, S_IFDIR, S_IFREG};
use crate::sync::SpinLock;
use xhci::Xhci;

struct UsbDevNode {
    busnum: u8,
    devnum: u8,
    raw_descriptors: Vec<u8>,
    ino: u64,
}

impl Inode for UsbDevNode {
    fn stat(&self) -> Stat {
        Stat {
            dev: 5,
            ino: self.ino,
            mode: S_IFCHR | 0o664,
            nlink: 1,
            rdev: mkdev(189, (self.busnum as u64 - 1) * 128 + (self.devnum as u64 - 1)),
            size: self.raw_descriptors.len() as u64,
            blksize: 4096,
            ..Default::default()
        }
    }
    fn kind(&self) -> u32 { S_IFCHR }
    fn seekable(&self) -> bool { true }
    fn read_at(&self, off: u64, buf: &mut IoBuf, _f: Option<&File>) -> KResult<usize> {
        let o = off as usize;
        if o >= self.raw_descriptors.len() { return Ok(0) }
        let n = buf.len().min(self.raw_descriptors.len() - o);
        buf.put(0, &self.raw_descriptors[o..o + n])?;
        Ok(n)
    }
    fn ioctl(&self, _f: &File, _cmd: u32, _arg: u64) -> KResult<i64> { Err(ENOTTY) }
    fn as_any(&self) -> &dyn Any { self }
}

/// Enumerated USB device snapshot exposed to external class drivers (e.g. `sound::usb_audio`).
#[derive(Clone)]
pub struct UsbDeviceInfo {
    pub xhci: Arc<Xhci>,
    pub slot: u8,
    pub port: u8,
    pub speed: u8,
    pub vid: u16,
    pub pid: u16,
    pub dev_class: u8,
    pub name: String,
    pub config_desc: Vec<u8>,
}

static USB_DEVS: SpinLock<Vec<UsbDeviceInfo>> = SpinLock::new(Vec::new());

/// Return all enumerated USB devices (for class drivers like UAC1/UAC2 USB Audio).
pub fn devices() -> Vec<UsbDeviceInfo> { USB_DEVS.lock().clone() }

/// Issue standard USB `SET_INTERFACE(iface, alt_setting)` control request.
pub fn set_interface(xhci: &Arc<Xhci>, slot: u8, iface: u8, alt: u8) -> Result<(), u8> {
    let setup = [0x01, 0x0B, alt, 0x00, iface, 0x00, 0x00, 0x00];
    xhci.control_xfer(slot, setup, false, &mut []).map(|_| ())
}

static USB_NODES: SpinLock<Vec<Arc<UsbDevNode>>> = SpinLock::new(Vec::new());

fn open_usbfs(rdev: u64) -> KResult<Arc<dyn Inode>> {
    let min = fs::dev::minor(rdev);
    let (bus, dev) = (min / 128 + 1, min % 128 + 1);
    let nodes = USB_NODES.lock();
    nodes.iter().find(|n| n.busnum as u64 == bus && n.devnum as u64 == dev)
        .cloned()
        .map(|n| n as Arc<dyn Inode>)
        .ok_or(ENXIO)
}

fn put_sysfs(dir: &Arc<dyn Inode>, name: &[u8], data: &[u8]) {
    if let Ok(f) = dir.create(name, S_IFREG | 0o444, 0) {
        let _ = f.write_at(0, &IoSrc::K(data), None);
    }
}

fn remove_tmpfs_entry(dir: &Arc<dyn Inode>, name: &[u8]) {
    if let Some(t) = dir.as_any().downcast_ref::<crate::fs::tmpfs::TmpDir>() {
        t.remove_entry(name);
    } else {
        let _ = dir.unlink(name, false);
        let _ = dir.unlink(name, true);
    }
}

fn unregister_sysfs_device(
    sysfs_pair: &Option<(Arc<dyn Inode>, Arc<dyn Inode>)>,
    sys_name: &str,
    busnum: u8,
    devnum: u8,
) {
    if let Some((rdir, bdir)) = sysfs_pair {
        remove_tmpfs_entry(bdir, sys_name.as_bytes());
        remove_tmpfs_entry(rdir, sys_name.as_bytes());
    }
    if devnum > 1 {
        USB_NODES.lock().retain(|n| !(n.busnum == busnum && n.devnum == devnum));
        let dev_path = format!("bus/usb/{:03}/{:03}", busnum, devnum);
        let _ = fs::dev::unlink(dev_path.as_bytes());
    }
}

fn register_sysfs_device(
    real_devs_dir: &Arc<dyn Inode>,
    bus_devs_dir: &Arc<dyn Inode>,
    sys_name: &str,
    busnum: u8,
    devnum: u8,
    speed_str: &str,
    vid: u16,
    pid: u16,
    dev_class: u8,
    manufacturer: &str,
    product: &str,
    raw_descriptors: Vec<u8>,
) {
    let minor = (busnum as u64 - 1) * 128 + (devnum as u64 - 1);
    // Clean any stale sysfs directory/symlink left over from a prior attach on the same port.
    remove_tmpfs_entry(bus_devs_dir, sys_name.as_bytes());
    remove_tmpfs_entry(real_devs_dir, sys_name.as_bytes());
    if let Ok(d) = real_devs_dir.create(sys_name.as_bytes(), S_IFDIR | 0o755, 0) {
        let uevent = format!(
            "MAJOR=189\nMINOR={}\nDEVNAME=bus/usb/{:03}/{:03}\nDEVTYPE=usb_device\nDRIVER=usb\nPRODUCT={:x}/{:x}/100\nTYPE={}/0/0\nBUSNUM={:03}\nDEVNUM={:03}\n",
            minor, busnum, devnum, vid, pid, dev_class, busnum, devnum
        );
        put_sysfs(&d, b"uevent", uevent.as_bytes());
        let _ = d.symlink(b"subsystem", b"../../bus/usb");
        put_sysfs(&d, b"busnum", format!("{}\n", busnum).as_bytes());
        put_sysfs(&d, b"devnum", format!("{}\n", devnum).as_bytes());
        put_sysfs(&d, b"dev", format!("189:{}\n", minor).as_bytes());
        put_sysfs(&d, b"speed", format!("{}\n", speed_str).as_bytes());
        put_sysfs(&d, b"idVendor", format!("{:04x}\n", vid).as_bytes());
        put_sysfs(&d, b"idProduct", format!("{:04x}\n", pid).as_bytes());
        put_sysfs(&d, b"bDeviceClass", format!("{:02x}\n", dev_class).as_bytes());
        put_sysfs(&d, b"bConfigurationValue", b"1\n");
        if !manufacturer.is_empty() {
            put_sysfs(&d, b"manufacturer", format!("{}\n", manufacturer).as_bytes());
        }
        if !product.is_empty() {
            put_sysfs(&d, b"product", format!("{}\n", product).as_bytes());
        }
        put_sysfs(&d, b"descriptors", &raw_descriptors);
        let link_target = format!("../../../devices/usb/{}", sys_name);
        let _ = bus_devs_dir.symlink(sys_name.as_bytes(), link_target.as_bytes());
    }
    let node = Arc::new(UsbDevNode {
        busnum,
        devnum,
        raw_descriptors,
        ino: fs::alloc_ino(),
    });
    {
        let mut nodes = USB_NODES.lock();
        nodes.retain(|n| !(n.busnum == busnum && n.devnum == devnum));
        nodes.push(node);
    }
    let dev_path = format!("bus/usb/{:03}/{:03}", busnum, devnum);
    let _ = fs::dev::unlink(dev_path.as_bytes());
    let _ = fs::dev::mknod(
        dev_path.as_bytes(),
        S_IFCHR | 0o664,
        mkdev(189, minor),
    );
}

fn get_string_desc(xhci: &Arc<Xhci>, slot: u8, idx: u8) -> String {
    if idx == 0 { return String::new() }
    let mut buf = [0u8; 128];
    let setup = [0x80, 0x06, idx, 0x03, 0x09, 0x04, 128, 0x00]; // GET_DESCRIPTOR(STRING, lang=0x0409)
    let Ok(n) = xhci.control_xfer(slot, setup, true, &mut buf) else { return String::new() };
    if n < 2 || buf[1] != 0x03 { return String::new() }
    let dlen = (buf[0] as usize).min(n);
    let mut out = String::new();
    let mut i = 2;
    while i + 1 < dlen {
        let ch = u16::from_le_bytes([buf[i], buf[i + 1]]);
        if ch >= 0x20 && ch < 0x7f { out.push(ch as u8 as char); }
        i += 2;
    }
    out
}

fn speed_to_str(speed: u8) -> &'static str {
    match speed {
        2 => "1.5",
        1 => "12",
        3 => "480",
        4 => "5000",
        5 => "10000",
        _ => "12",
    }
}

fn make_root_hub_descriptors() -> Vec<u8> {
    // Standard 18-byte USB 3.0 Root Hub device descriptor + 25-byte config descriptor
    let dev: [u8; 18] = [
        18, 0x01, 0x00, 0x03, 0x09, 0x00, 0x03, 0x09,
        0x6b, 0x1d, // idVendor = 0x1d6b (Linux Foundation)
        0x03, 0x00, // idProduct = 0x0003 (3.0 root hub)
        0x07, 0x03, 0x03, 0x02, 0x01, 0x01,
    ];
    let cfg: [u8; 25] = [
        9, 0x02, 25, 0, 1, 1, 0, 0xe0, 0,
        9, 0x04, 0, 0, 1, 0x09, 0x00, 0x00, 0,
        7, 0x05, 0x81, 0x03, 4, 0, 12,
    ];
    let mut out = Vec::with_capacity(43);
    out.extend_from_slice(&dev);
    out.extend_from_slice(&cfg);
    out
}

fn alloc_devnum(bus: u8, next_devnum: &mut u8) -> u8 {
    let nodes = USB_NODES.lock();
    let mut cand = (*next_devnum).clamp(2, 127);
    for _ in 0..126 {
        if !nodes.iter().any(|n| n.busnum == bus && n.devnum == cand) {
            *next_devnum = if cand >= 127 { 2 } else { cand + 1 };
            return cand;
        }
        cand = if cand >= 127 { 2 } else { cand + 1 };
    }
    let fallback = (*next_devnum).clamp(2, 127);
    *next_devnum = if fallback >= 127 { 2 } else { fallback + 1 };
    fallback
}

pub(super) fn enumerate_device(
    ctrl: &Arc<Xhci>,
    sysfs_dirs: &KResult<(Arc<dyn Inode>, Arc<dyn Inode>)>,
    root_port: u8,
    route_string: u32,
    depth: u8,
    speed: u8,
    parent_hub_slot: u8,
    parent_port: u8,
    sys_name: String,
    next_devnum: &mut u8,
) -> Option<(u8, u8)> {
    let slot = ctrl.enable_slot()?;
    if !ctrl.address_device_ex(slot, root_port, route_string, speed, parent_hub_slot, parent_port) {
        ctrl.disable_slot(slot);
        return None;
    }
    ctrl.sleep_ms(10); // SET_ADDRESS recovery (USB 2.0 §9.2.6)

    // Read first 8 bytes of device descriptor to check bMaxPacketSize0 (for FS devices with mps < 64)
    let mut dev_desc = [0u8; 18];
    let get_dev8 = [0x80, 0x06, 0x00, 0x01, 0x00, 0x00, 8, 0];
    let mut dev8_res = ctrl.control_xfer(slot, get_dev8, true, &mut dev_desc[..8]);
    if dev8_res.is_err() {
        ctrl.sleep_ms(25);
        dev8_res = ctrl.control_xfer(slot, get_dev8, true, &mut dev_desc[..8]);
    }
    if let Err(cc) = dev8_res {
        crate::println!("usb {}: GET_DEV_DESC(8) failed (slot={}, speed={}, cc={})", sys_name, slot, speed, cc);
        ctrl.disable_slot(slot);
        return None;
    }
    if speed == 1 && dev_desc[7] > 0 && dev_desc[7] != 64 {
        let _ = ctrl.update_ep0_mps(slot, dev_desc[7] as u16);
    }
    let get_dev18 = [0x80, 0x06, 0x00, 0x01, 0x00, 0x00, 18, 0];
    if let Err(cc) = ctrl.control_xfer(slot, get_dev18, true, &mut dev_desc) {
        crate::println!("usb {}: GET_DEV_DESC(18) failed (slot={}, speed={}, cc={})", sys_name, slot, speed, cc);
        ctrl.disable_slot(slot);
        return None;
    }

    let vid = u16::from_le_bytes([dev_desc[8], dev_desc[9]]);
    let pid = u16::from_le_bytes([dev_desc[10], dev_desc[11]]);
    let dev_class = dev_desc[4];
    let mfg = get_string_desc(ctrl, slot, dev_desc[14]);
    let prod = get_string_desc(ctrl, slot, dev_desc[15]);

    // Read 9-byte config header, then full config descriptor
    let mut cfg_hdr = [0u8; 9];
    let get_cfg9 = [0x80, 0x06, 0x00, 0x02, 0x00, 0x00, 9, 0];
    if let Err(cc) = ctrl.control_xfer(slot, get_cfg9, true, &mut cfg_hdr) {
        crate::println!("usb {}: GET_CFG_DESC(9) failed (slot={}, cc={})", sys_name, slot, cc);
        ctrl.disable_slot(slot);
        return None;
    }
    let total_len = (u16::from_le_bytes([cfg_hdr[2], cfg_hdr[3]]) as usize).clamp(9, 4096);
    let mut cfg_buf = vec![0u8; total_len];
    let get_cfg_all = [0x80, 0x06, 0x00, 0x02, 0x00, 0x00, total_len as u8, (total_len >> 8) as u8];
    let cfg_got = match ctrl.control_xfer(slot, get_cfg_all, true, &mut cfg_buf) {
        Ok(n) => n,
        Err(cc) => {
            crate::println!("usb {}: GET_CFG_DESC({}) failed (slot={}, cc={})", sys_name, total_len, slot, cc);
            ctrl.disable_slot(slot);
            return None;
        }
    };
    cfg_buf.truncate(cfg_got);
    let cfg_val = cfg_buf.get(5).copied().unwrap_or(1);

    // SET_CONFIGURATION
    let set_cfg = [0x00, 0x09, cfg_val, 0x00, 0x00, 0x00, 0x00, 0x00];
    if let Err(cc) = ctrl.control_xfer(slot, set_cfg, false, &mut []) {
        crate::println!("usb {}: SET_CONFIGURATION({}) failed (slot={}, cc={})", sys_name, cfg_val, slot, cc);
        ctrl.disable_slot(slot);
        return None;
    }

    let devnum = alloc_devnum(ctrl.bus, next_devnum);
    let display_name = if !prod.is_empty() {
        if !mfg.is_empty() && !prod.starts_with(&mfg) { format!("{} {}", mfg, prod) } else { prod.clone() }
    } else {
        format!("USB Device {:04x}:{:04x}", vid, pid)
    };
    crate::println!(
        "usb {}: slot {} dev {} ({} Mbps) {:04x}:{:04x} \"{}\"",
        sys_name, slot, devnum, speed_to_str(speed), vid, pid, display_name
    );

    let dev_info = UsbDeviceInfo {
        xhci: ctrl.clone(),
        slot,
        port: root_port,
        speed,
        vid,
        pid,
        dev_class,
        name: display_name.clone(),
        config_desc: cfg_buf.clone(),
    };
    USB_DEVS.lock().push(dev_info.clone());

    let mut raw_desc = Vec::with_capacity(18 + cfg_buf.len());
    raw_desc.extend_from_slice(&dev_desc);
    raw_desc.extend_from_slice(&cfg_buf);
    if let Ok((rdir, bdir)) = sysfs_dirs {
        register_sysfs_device(
            rdir, bdir, &sys_name, ctrl.bus, devnum, speed_to_str(speed),
            vid, pid, dev_class, &mfg, &prod, raw_desc,
        );
    }

    // External USB Hub (class 0x09): delegate downstream enumeration & Interrupt IN hotplug to usb::hub
    if dev_class == 0x09 && depth < 4 {
        hub::attach(
            ctrl, sysfs_dirs, slot, root_port, route_string, depth, speed,
            parent_hub_slot, parent_port, &sys_name, &cfg_buf, next_devnum,
        );
        return Some((slot, devnum));
    }

    // Walk interfaces & endpoints in config descriptor to bind class drivers (HID & MSC)
    let mut pos = 0usize;
    let mut cur_if: Option<(u8, u8, u8, u8)> = None; // (num, class, subclass, proto)
    let mut cur_hid_rlen: u16 = 0;
    let mut msc_in: Option<(u8, u16)> = None;
    let mut msc_out: Option<(u8, u16)> = None;
    let mut hid_attached = false;

    while pos + 2 <= cfg_buf.len() {
        let dlen = cfg_buf[pos] as usize;
        let dtype = cfg_buf[pos + 1];
        if dlen < 2 || pos + dlen > cfg_buf.len() { break }
        if dtype == 4 && dlen >= 9 {
            if let (Some((n, 0x08, 0x06, 0x50)), Some((ei, em)), Some((eo, om))) = (cur_if, msc_in, msc_out) {
                msc::attach(ctrl, slot, n, speed, display_name.clone(), ei, em, eo, om);
            }
            cur_if = Some((cfg_buf[pos + 2], cfg_buf[pos + 5], cfg_buf[pos + 6], cfg_buf[pos + 7]));
            cur_hid_rlen = 0;
            msc_in = None;
            msc_out = None;
            hid_attached = false;
        } else if dtype == 0x21 && dlen >= 9 {
            // USB HID class descriptor: walk (bDescriptorType, wDescriptorLength) pairs
            let n_desc = cfg_buf[pos + 5] as usize;
            for k in 0..n_desc {
                let off = pos + 6 + k * 3;
                if off + 3 <= pos + dlen && cfg_buf[off] == 0x22 {
                    cur_hid_rlen = u16::from_le_bytes([cfg_buf[off + 1], cfg_buf[off + 2]]);
                    break;
                }
            }
        } else if dtype == 5 && dlen >= 7 {
            let ep_addr = cfg_buf[pos + 2];
            let attrs = cfg_buf[pos + 3] & 0x3;
            let mps = u16::from_le_bytes([cfg_buf[pos + 4], cfg_buf[pos + 5]]) & 0x7ff;
            let interval = cfg_buf[pos + 6];
            if let Some((if_num, cls, sub, proto)) = cur_if {
                if cls == 0x03 && !hid_attached && attrs == 3 && (ep_addr & 0x80) != 0 {
                    hid::attach(ctrl, slot, root_port, speed, vid, pid, display_name.clone(), if_num, sub, proto, cur_hid_rlen, ep_addr, mps, interval);
                    hid_attached = true;
                }
                if cls == 0x08 && sub == 0x06 && proto == 0x50 && attrs == 2 {
                    if (ep_addr & 0x80) != 0 { msc_in = Some((ep_addr, mps)); }
                    else { msc_out = Some((ep_addr, mps)); }
                }
            }
        }
        pos += dlen;
    }
    if let (Some((n, 0x08, 0x06, 0x50)), Some((ei, em)), Some((eo, om))) = (cur_if, msc_in, msc_out) {
        msc::attach(ctrl, slot, n, speed, display_name, ei, em, eo, om);
    }
    // Bind USB Audio (UAC1/UAC2) and USB Video (UVC/V4L2) class drivers dynamically
    crate::sound::usb_audio::probe_device(&dev_info);
    uvc::probe_device(&dev_info);
    Some((slot, devnum))
}

/// One controller and the devices on its root ports.
struct UsbHostState {
    ctrl: Arc<Xhci>,
    sysfs_dirs: Option<(Arc<dyn Inode>, Arc<dyn Inode>)>,
    next_devnum: u8,
    root_slots: alloc::collections::BTreeMap<u8, (u8, String, u8)>, // port -> (slot, sys_name, devnum)
}

static USB_HOSTS: SpinLock<Vec<UsbHostState>> = SpinLock::new(Vec::new());
static USB_WORKER_READY: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
/// Root ports with a change to handle, as (bus, port).
static USB_PORT_Q: SpinLock<alloc::collections::VecDeque<(u8, u8)>> = SpinLock::new(alloc::collections::VecDeque::new());
static USB_PORT_WQ: crate::task::wait::WaitQueue = crate::task::wait::WaitQueue::new();

pub fn worker_ready() -> bool {
    USB_WORKER_READY.load(core::sync::atomic::Ordering::Acquire)
}

pub(super) fn wake_worker() {
    USB_PORT_WQ.wake_all();
}

/// Run `f` on the state of controller `bus`.
fn with_host<R>(bus: u8, f: impl FnOnce(&mut UsbHostState) -> R) -> Option<R> {
    USB_HOSTS.lock().iter_mut().find(|st| st.ctrl.bus == bus).map(f)
}

pub(super) fn host_context(bus: u8) -> Option<(Arc<Xhci>, Option<(Arc<dyn Inode>, Arc<dyn Inode>)>)> {
    with_host(bus, |st| (st.ctrl.clone(), st.sysfs_dirs.clone()))
}

pub(super) fn peek_next_devnum(bus: u8) -> Option<u8> {
    with_host(bus, |st| st.next_devnum)
}

pub(super) fn store_next_devnum(bus: u8, next: u8) {
    with_host(bus, |st| st.next_devnum = next);
}

/// Queue a hotplug port-change event onto USB's own dedicated `usb_worker` thread
/// (IRQ-safe; never touches the shared `kworker` used by NVIDIA RM/NVKMS timers).
pub fn enqueue_port_change(bus: u8, port: u8) {
    {
        let mut q = USB_PORT_Q.lock();
        if !q.contains(&(bus, port)) { q.push_back((bus, port)); }
    }
    USB_PORT_WQ.wake_all();
}

/// Recursively tear down a USB slot (and any downstream children if it was an external hub),
/// unregistering class drivers, xHCI slot resources, and sysfs/devfs entries.
pub(super) fn teardown_slot(
    ctrl: &Arc<Xhci>,
    sysfs_pair: &Option<(Arc<dyn Inode>, Arc<dyn Inode>)>,
    slot: u8,
    sys_name: &str,
    devnum: u8,
) {
    for (cslot, cname, cdevnum) in hub::take_children(ctrl.bus, slot) {
        teardown_slot(ctrl, sysfs_pair, cslot, &cname, cdevnum);
    }
    USB_DEVS.lock().retain(|d| (d.xhci.bus, d.slot) != (ctrl.bus, slot));
    crate::sound::usb_audio::disconnect(ctrl.bus, slot);
    uvc::disconnect(ctrl.bus, slot);
    hid::disconnect(ctrl.bus, slot);
    // Before the slot is disabled, after which the controller can give it to another device.
    msc::disconnect(ctrl, slot);
    ctrl.disable_slot(slot);
    unregister_sysfs_device(sysfs_pair, sys_name, ctrl.bus, devnum);
}

/// Deferred root-port hotplug handler invoked on `usb_worker`.
pub fn handle_port_change(bus: u8, port: u8) {
    let Some((ctrl, sysfs_pair)) = host_context(bus) else { return };
    let status = ctrl.port_status(port);
    let csc = (status & (1 << 17)) != 0;
    let ped = (status & 2) != 0;
    ctrl.clear_port_change_bits(port);
    let connected = (status & 1) != 0;

    let already = with_host(bus, |st| st.root_slots.contains_key(&port)).unwrap_or(false);
    // Tear down any existing slot on disconnect OR on a rapid unplug+replug where CSC fired
    // (or PED dropped) before usb_worker ran.
    if !connected || (already && (csc || !ped)) {
        let removed = with_host(bus, |st| st.root_slots.remove(&port)).flatten();
        if let Some((slot, sys_name, devnum)) = removed {
            teardown_slot(&ctrl, &sysfs_pair, slot, &sys_name, devnum);
            crate::println!("usb: hotplug disconnect port {}-{} (slot {}, {})", bus, port, slot, sys_name);
        }
        // Re-read PORTSC AFTER teardown (never rely on the stale pre-teardown `connected` flag!)
        // and clear any change bits that arrived during teardown so xHCI stays armed.
        ctrl.clear_port_change_bits(port);
        if (ctrl.port_status(port) & 1) == 0 {
            return;
        }
    } else if already {
        return;
    }

    // USB 2.0 T_ATTDB connect-debounce: wait until CCS stays stably high for 150 ms
    // (handles slow VBUS ramp, contact bounce, and MCU reboot on devices like Blue Yeti).
    let mut stable_ms = 0u64;
    let mut elapsed_ms = 0u64;
    while stable_ms < 150 && elapsed_ms < 450 {
        ctrl.sleep_ms(50);
        elapsed_ms += 50;
        if (ctrl.port_status(port) & 1) != 0 {
            stable_ms += 50;
        } else {
            stable_ms = 0;
        }
    }
    ctrl.clear_port_change_bits(port);
    if (ctrl.port_status(port) & 1) == 0 {
        return;
    }

    // Retry reset + full enumeration up to 3 times with increasing settle delays.
    // USB 2.0 audio MCUs (e.g. Blue Yeti 046d:0ab7) often NACK or fail the first SET_ADDRESS
    // right after physical plug-in or MCU soft-reset.
    for attempt in 0..3u8 {
        if attempt > 0 {
            ctrl.sleep_ms(200 * attempt as u64);
            ctrl.clear_port_change_bits(port);
            if (ctrl.port_status(port) & 1) == 0 {
                return;
            }
        }
        let st_now = ctrl.port_status(port);
        let cur_spd = ((st_now >> 10) & 0xf) as u8;
        let force_reset = attempt > 0 || (cur_spd != 0 && cur_spd < 4);
        let Some(speed) = ctrl.reset_port(port, force_reset) else {
            crate::println!(
                "usb: hotplug port {}-{} reset failed (attempt {}/3, portsc={:#x})",
                bus, port, attempt + 1, ctrl.port_status(port)
            );
            continue;
        };
        let sys_name = format!("{}-{}", bus, port);
        let Some(mut next_devnum) = peek_next_devnum(bus) else { return };
        let sys_res = sysfs_pair.clone().ok_or(ENOENT);
        if let Some((slot, devnum)) = enumerate_device(
            &ctrl, &sys_res, port, 0, 0, speed, 0, 0, sys_name.clone(), &mut next_devnum,
        ) {
            with_host(bus, |st| {
                st.next_devnum = next_devnum;
                st.root_slots.insert(port, (slot, sys_name, devnum));
            });
            ctrl.clear_port_change_bits(port);
            crate::println!("usb: hotplug attach port {}-{} (slot {}, dev {})", bus, port, slot, devnum);
            return;
        }
        crate::println!(
            "usb: hotplug port {}-{} enumerate failed (attempt {}/3)",
            bus, port, attempt + 1
        );
    }

    ctrl.clear_port_change_bits(port);
    crate::println!(
        "usb: hotplug port {}-{} attach failed after 3 attempts (portsc={:#x})",
        bus, port, ctrl.port_status(port)
    );
}

/// Reset and enumerate every root port of `ctrl` that has no device yet.
fn scan_root_ports(ctrl: &Arc<Xhci>) {
    let Some((_, sysfs_pair)) = host_context(ctrl.bus) else { return };
    let sys_res = sysfs_pair.ok_or(ENOENT);
    for port in 1..=ctrl.max_ports {
        if with_host(ctrl.bus, |st| st.root_slots.contains_key(&port)) != Some(false) { continue }
        let Some(speed) = ctrl.probe_and_reset_port(port) else { continue };
        let sys_name = format!("{}-{}", ctrl.bus, port);
        let Some(mut next_devnum) = peek_next_devnum(ctrl.bus) else { return };
        if let Some((slot, devnum)) = enumerate_device(ctrl, &sys_res, port, 0, 0, speed, 0, 0, sys_name.clone(), &mut next_devnum) {
            with_host(ctrl.bus, |st| {
                st.next_devnum = next_devnum;
                st.root_slots.insert(port, (slot, sys_name, devnum));
            });
        }
    }
}

pub fn init() {
    let ctrls = xhci::init();
    if ctrls.is_empty() { return }
    fs::dev::register_chrdev(189, "usb_device", open_usbfs);

    // Create /sys/devices/usb and /sys/bus/usb/devices (symlinks to /sys/devices/usb/* for libudev/lsusb)
    let sysfs_dirs = (|| -> KResult<(Arc<dyn Inode>, Arc<dyn Inode>)> {
        let sys = crate::sysfs::root();
        let devices = sys.lookup(b"devices")?;
        let real_usb = match devices.lookup(b"usb") {
            Ok(d) => d,
            Err(_) => devices.create(b"usb", S_IFDIR | 0o755, 0)?,
        };
        let bus = sys.lookup(b"bus")?;
        let usb = match bus.lookup(b"usb") {
            Ok(d) => d,
            Err(_) => bus.create(b"usb", S_IFDIR | 0o755, 0)?,
        };
        let bus_devs = match usb.lookup(b"devices") {
            Ok(d) => d,
            Err(_) => usb.create(b"devices", S_IFDIR | 0o755, 0)?,
        };
        Ok((real_usb, bus_devs))
    })();

    // Only scan synchronously during early boot if rootfs is on USB mass storage (`root=/dev/sd*`);
    // otherwise defer port enumeration + USB 2.0 debounce to a parallel kthread (`start_async_probe`)
    // that runs concurrently with NVIDIA GSP-RM boot (cuts ~400 ms off boot and captures late USB2 ports).
    let need_sync_scan = crate::cmdline().split(' ').any(|a| a.starts_with("root=/dev/sd"));
    for ctrl in ctrls {
        if let Ok((rdir, bdir)) = &sysfs_dirs {
            register_sysfs_device(
                rdir, bdir, &format!("usb{}", ctrl.bus), ctrl.bus, 1, "5000", 0x1d6b, 0x0003, 0x09,
                "Ferrite OS", "xHCI Host Controller", make_root_hub_descriptors(),
            );
        }
        USB_HOSTS.lock().push(UsbHostState {
            ctrl: ctrl.clone(),
            sysfs_dirs: sysfs_dirs.clone().ok(),
            next_devnum: 2,
            root_slots: alloc::collections::BTreeMap::new(),
        });
        if need_sync_scan { scan_root_ports(&ctrl); }
    }
}

/// Spawn USB's own dedicated `usb_worker` kernel thread to enumerate every controller's root ports +
/// hubs after the 250 ms USB 2.0 connect-debounce window, then service hotplug events.
/// Completely isolated from `kworker` so USB never blocks NVIDIA RM/NVKMS timers!
pub fn start_async_probe() {
    let ctrls: Vec<Arc<Xhci>> = USB_HOSTS.lock().iter().map(|st| st.ctrl.clone()).collect();
    if ctrls.is_empty() { return }
    USB_WORKER_READY.store(true, core::sync::atomic::Ordering::Release);
    crate::task::kthread::spawn("usb_worker", move || {
        // Wait out remaining USB 2.0 connect-debounce window (250 ms from the last xHCI's RUN=1)
        let started = ctrls.iter().map(|c| c.started_ns.load(core::sync::atomic::Ordering::Acquire)).max().unwrap_or(0);
        let target = started.saturating_add(250_000_000);
        let now = crate::time::now();
        if now < target {
            let wq = crate::task::wait::WaitQueue::new();
            let _ = crate::task::wait::wait_until(&[&wq], Some(target), || -> Option<()> { None });
        }
        // Drain any Port Status Change events buffered before usb_worker started
        for ctrl in &ctrls { let _ = ctrl.take_pending_ports(); }
        USB_PORT_Q.lock().clear();
        for ctrl in &ctrls {
            scan_root_ports(ctrl);
            // Clear any residual root-port change bits after initial scan so xHCI is armed
            // for all subsequent EV_PORT_STATUS interrupts.
            for port in 1..=ctrl.max_ports {
                ctrl.clear_port_change_bits(port);
            }
        }
        // Service ongoing USB hotplug events (root EV_PORT_STATUS + hub Interrupt IN), purely on interrupts where the
        // controller has one. The others are asked for their events every 8 ms, a keyboard's usual interval: their
        // HID reports and port changes come in that way.
        const POLL_NS: u64 = 8_000_000;
        let polled: Vec<&Arc<Xhci>> = ctrls.iter().filter(|c| c.is_polled()).collect();
        loop {
            for ctrl in &polled { ctrl.poll(); }
            let next_poll = (!polled.is_empty()).then(|| crate::time::now() + POLL_NS);
            enum UsbEv {
                RootPort(u8, u8),
                Hub(u8, u8),
            }
            let ev = crate::task::wait::wait_until(&[&USB_PORT_WQ], next_poll, || {
                if let Some((bus, p)) = USB_PORT_Q.lock().pop_front() {
                    return Some(UsbEv::RootPort(bus, p));
                }
                if let Some((bus, h)) = hub::pop_pending() {
                    return Some(UsbEv::Hub(bus, h));
                }
                None
            });
            match ev {
                Ok(UsbEv::RootPort(bus, p)) => handle_port_change(bus, p),
                Ok(UsbEv::Hub(bus, h)) => hub::handle_change(bus, h),
                Err(_) => {}
            }
        }
    });
    crate::task::kthread::spawn("usb_recover", || xhci::recover_faults());
}
