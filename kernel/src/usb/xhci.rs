//! xHCI 1.1 USB Host Controller driver (PCI class 0x0c0330).
//! Supports QEMU `qemu-xhci` (1b36:000d) and bare-metal Intel Z690 xHCI (8086:7ae0).
use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};
use crate::mm::{frame, p2v};
use crate::pci::Dev;
use crate::sync::SpinLock;
use crate::task::wait::WaitQueue;
use crate::time;

const TRB_NORMAL: u32 = 1;
const TRB_SETUP: u32 = 2;
const TRB_DATA: u32 = 3;
const TRB_STATUS: u32 = 4;
const TRB_ISOCH: u32 = 5;
const TRB_LINK: u32 = 6;
const TRB_ENABLE_SLOT: u32 = 9;
const TRB_DISABLE_SLOT: u32 = 10;
const TRB_ADDRESS_DEV: u32 = 11;
const TRB_CONFIG_EP: u32 = 12;
const TRB_EVAL_CTX: u32 = 13;
const TRB_RESET_EP: u32 = 14;
const TRB_STOP_EP: u32 = 15;
const TRB_SET_TR_DEQ: u32 = 16;

const EV_TRANSFER: u32 = 32;
const EV_CMD_COMP: u32 = 33;
const EV_PORT_STATUS: u32 = 34;

pub const CC_SUCCESS: u8 = 1;
pub const CC_USB_TX_ERR: u8 = 4;
pub const CC_STALL: u8 = 6;
pub const CC_SHORT_PKT: u8 = 13;
/// The command does not fit the endpoint's state: for Reset Endpoint, an endpoint that is not halted.
pub const CC_CONTEXT_STATE: u8 = 19;
pub const CC_MISSED_SERVICE: u8 = 23;
pub const CC_RING_UNDERRUN: u8 = 25;
pub const CC_RING_OVERRUN: u8 = 26;

pub const EP_ISOCH_OUT: u8 = 1;
pub const EP_BULK_OUT: u8 = 2;
pub const EP_INTR_OUT: u8 = 3;
pub const EP_CTRL: u8 = 4;
pub const EP_ISOCH_IN: u8 = 5;
pub const EP_BULK_IN: u8 = 6;
pub const EP_INTR_IN: u8 = 7;

/// RW1CS Port Status Change bits in xHCI `PORTSC` (bits 17..=23: CSC, PEC, WRC, OCC, PRC, PLC, CEC).
/// Per xHCI 1.2 §4.19.2, NO new Port Status Change Event is generated for a port while ANY of these remain set.
pub const PORTSC_CHANGE_BITS: u32 =
    (1 << 17) | (1 << 18) | (1 << 19) | (1 << 20) | (1 << 21) | (1 << 22) | (1 << 23);

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct Trb {
    param: u64,
    status: u32,
    control: u32,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct ErstEntry {
    base: u64,
    size: u32,
    rsvd: u32,
}

struct Ring {
    pa: u64,
    va: *mut Trb,
    enq: usize,
    cycle: u32,
}
unsafe impl Send for Ring {}

impl Ring {
    fn new() -> Option<Self> {
        let pfn = frame::alloc_zeroed()?;
        let pa = (pfn as u64) << 12;
        let va = p2v(pa) as *mut Trb;
        // 255 usable TRBs + Link TRB at index 255
        unsafe {
            va.add(255).write_volatile(Trb {
                param: pa,
                status: 0,
                control: (TRB_LINK << 10) | (1 << 1), // Toggle Cycle
            });
        }
        Some(Self { pa, va, enq: 0, cycle: 1 })
    }
    fn push(&mut self, param: u64, status: u32, control_no_cycle: u32) -> u64 {
        let idx = self.enq;
        let trb_pa = self.pa + (idx as u64) * 16;
        let c = self.cycle;
        unsafe {
            let p = self.va.add(idx);
            (*p).param = param;
            (*p).status = status;
            fence(Ordering::Release);
            core::ptr::write_volatile(&mut (*p).control, control_no_cycle | c);
        }
        self.enq += 1;
        if self.enq == 255 {
            // Activate Link TRB with current cycle bit, then toggle cycle
            unsafe {
                let link = self.va.add(255);
                (*link).param = self.pa;
                (*link).status = 0;
                fence(Ordering::Release);
                core::ptr::write_volatile(&mut (*link).control, (TRB_LINK << 10) | (1 << 1) | c);
            }
            self.enq = 0;
            self.cycle ^= 1;
        }
        trb_pa
    }
}

/// Pages the hardware is to use, given back when this is dropped: on every way out of a start that fails.
struct DmaPages(Vec<usize>);
impl DmaPages {
    fn page(&mut self) -> Option<u64> {
        let pfn = frame::alloc_zeroed()?;
        self.0.push(pfn);
        Some((pfn as u64) << 12)
    }
    fn ring(&mut self) -> Option<Ring> {
        let r = Ring::new()?;
        self.0.push((r.pa >> 12) as usize);
        Some(r)
    }
    /// They now belong to the hardware, or to whoever frees them later.
    fn keep(mut self) { self.0.clear() }
}
impl Drop for DmaPages {
    fn drop(&mut self) { for &pfn in &self.0 { frame::put(pfn); } }
}

/// Slots are numbered per controller; `bus` (`Xhci::bus`) says whose `slot` is.
pub type IntrCallback = fn(bus: u8, slot: u8, ep_dci: u8, data: &[u8]);
/// Generic completion callback for async (e.g. Isochronous audio/video) endpoints:
/// `(bus, slot, dci, trb_pa, cc, residual)`. `trb_pa == 0` for ring underrun/overrun advisory events.
pub type XferCallback = fn(bus: u8, slot: u8, ep_dci: u8, trb_pa: u64, cc: u8, residual: u32);

struct IntrEndpoint {
    slot: u8,
    dci: u8,
    max_pkt: u16,
    dma_pa: u64,
    dma_va: *mut u8,
    cb: IntrCallback,
    owner: Weak<Xhci>,
    /// Transfers that failed since the last good one (`recover_intr`).
    fails: u8,
}
unsafe impl Send for IntrEndpoint {}

struct AsyncEndpoint {
    slot: u8,
    dci: u8,
    cb: XferCallback,
}

struct SlotState {
    out_ctx_pa: u64,
    out_ctx_va: *mut u8,
    in_ctx_pa: u64,
    in_ctx_va: *mut u8,
    rings: [Option<Ring>; 32], // indexed by DCI 1..=31
}
unsafe impl Send for SlotState {}

struct CmdResult {
    done: bool,
    cc: u8,
    slot: u8,
}

struct XferResult {
    done: bool,
    cc: u8,
    residual: u32,
    /// Which TRB of `sync_td` the event is for.
    trb: usize,
}

struct XhciInner {
    cap: u64,
    op: u64,
    rt: u64,
    db: u64,
    max_slots: u8,
    max_ports: u8,
    ctx_size: usize,
    cmd_ring: Ring,
    ev_pa: u64,
    ev_va: *const Trb,
    ev_deq: usize,
    ev_cycle: u32,
    dcbaa_va: *mut u64,
    slots: Vec<Option<Box<SlotState>>>,
    cmd_res: CmdResult,
    /// The TRB of the last command posted: only its completion sets `cmd_res`.
    cmd_trb: u64,
    // Pending synchronous transfer completion indexed by (slot, dci)
    sync_wait: Option<(u8, u8)>,
    /// The TRBs of the transfer waited for, in order: only an event for one of them completes it.
    sync_td: Vec<u64>,
    sync_res: XferResult,
    intr_eps: Vec<IntrEndpoint>,
    async_eps: Vec<AsyncEndpoint>,
    /// By slot: how many devices have left it. A fault carries the count of its time, so that it is never
    /// taken for one of the slot's next device.
    slot_gen: Vec<u64>,
}
unsafe impl Send for XhciInner {}

/// An interrupt endpoint that stopped on an error, for `recover_faults`.
struct IntrFault {
    xhci: Weak<Xhci>,
    slot: u8,
    dci: u8,
    cc: u8,
    slot_gen: u64,
}
static INTR_FAULTS: SpinLock<VecDeque<IntrFault>> = SpinLock::new(VecDeque::new());
static INTR_FAULT_WQ: WaitQueue = WaitQueue::new();

/// Start interrupt endpoints again after an error, forever. Runs on a kernel thread of its own: the waits
/// between tries must not hold up the port changes that say a device is gone.
pub fn recover_faults() -> ! {
    loop {
        let f = crate::task::wait::wait_uninterruptible(&[&INTR_FAULT_WQ], || INTR_FAULTS.lock().pop_front());
        if let Some(xhci) = f.xhci.upgrade() { xhci.recover_intr(&f) }
    }
}

pub struct Xhci {
    pub pci: Arc<Dev>,
    /// This controller's USB bus number: from 1, in PCI order over the controllers in use.
    pub bus: u8,
    pub max_ports: u8,
    pub started_ns: AtomicU64,
    inner: SpinLock<XhciInner>,
    /// One command or transfer at a time; its holder sleeps while the hardware works. In order of asking, so
    /// that a busy disk does not keep everyone else out.
    cmd_lock: crate::sync::SleepMutex<()>,
    pending_ports: SpinLock<Vec<u8>>,
    wq: WaitQueue,
    irq_count: AtomicU64,
    use_irqs: AtomicBool,
    /// It has no interrupt: `usb_worker` asks it for events (`poll`).
    polled: AtomicBool,
}

#[inline] fn r32(a: u64) -> u32 { unsafe { core::ptr::read_volatile(a as *const u32) } }
#[inline] fn w32(a: u64, v: u32) { unsafe { core::ptr::write_volatile(a as *mut u32, v) } }
#[inline] fn w64(a: u64, v: u64) {
    unsafe {
        core::ptr::write_volatile(a as *mut u32, v as u32);
        core::ptr::write_volatile((a + 4) as *mut u32, (v >> 32) as u32);
    }
}

fn delay_us(us: u64) {
    let end = time::now() + us * 1000;
    while time::now() < end { core::hint::spin_loop(); }
}

/// Each controller has an interrupt vector of its own; `ctx` is its `Xhci` (`start` keeps it alive forever).
fn xhci_irq(_vec: u8, ctx: usize) {
    let ctrl = unsafe { &*(ctx as *const Xhci) };
    ctrl.irq_count.fetch_add(1, Ordering::Relaxed);
    ctrl.use_irqs.store(true, Ordering::Release);
    ctrl.drain_events();
}

impl XhciInner {
    #[inline]
    fn ring_db(&self, slot: u8, target: u32) {
        fence(Ordering::Release);
        w32(self.db + (slot as u64) * 4, target);
    }

    /// Post a command for `wait_cmd`. The caller holds `cmd_lock`.
    fn post_cmd(&mut self, param: u64, control: u32) {
        self.cmd_res.done = false;
        self.cmd_trb = self.cmd_ring.push(param, 0, control);
        self.ring_db(0, 0);
    }

    fn arm_intr_trb(&mut self, slot: u8, dci: u8, dma_pa: u64, max_pkt: u16) {
        if let Some(Some(st)) = self.slots.get_mut(slot as usize) {
            if let Some(ring) = st.rings[dci as usize].as_mut() {
                // Normal TRB: IOC (bit 5) | ISP (bit 2)
                ring.push(dma_pa, max_pkt as u32, (TRB_NORMAL << 10) | (1 << 5) | (1 << 2));
                self.ring_db(slot, dci as u32);
            }
        }
    }

    fn poll_events_locked(&mut self, ack_irq: bool) -> (Vec<(IntrCallback, u8, u8, Vec<u8>)>, Vec<(XferCallback, u8, u8, u64, u8, u32)>, Vec<u8>) {
        let mut callbacks = Vec::new();
        let mut async_cbs = Vec::new();
        let mut port_events = Vec::new();
        let mut processed = false;
        loop {
            // xHCI §4.9.4: hardware writes param & status before toggling the
            // cycle bit in `control`. Read `control` first, acquire-fence, then
            // read `param` & `status` so we never observe a torn 16-byte TRB.
            let p = unsafe { self.ev_va.add(self.ev_deq) };
            let control = unsafe { core::ptr::read_volatile(&(*p).control) };
            if (control & 1) != self.ev_cycle {
                break;
            }
            fence(Ordering::Acquire);
            let param = unsafe { core::ptr::read_volatile(&(*p).param) };
            let status = unsafe { core::ptr::read_volatile(&(*p).status) };
            let trb = Trb { param, status, control };
            processed = true;
            let trb_type = (trb.control >> 10) & 0x3f;
            let cc = ((trb.status >> 24) & 0xff) as u8;
            match trb_type {
                EV_CMD_COMP => {
                    let slot = ((trb.control >> 24) & 0xff) as u8;
                    // Anything else is a late completion of a command that timed out.
                    if trb.param == self.cmd_trb {
                        self.cmd_res = CmdResult { done: true, cc, slot };
                    }
                }
                EV_TRANSFER => {
                    let slot = ((trb.control >> 24) & 0xff) as u8;
                    let dci = ((trb.control >> 16) & 0x1f) as u8;
                    let residual = trb.status & 0x00ff_ffff;
                    if self.sync_wait == Some((slot, dci)) {
                        // Anything else is a late event of an earlier transfer on this endpoint.
                        // A short packet before the last TRB of a bulk TD completes the TD with
                        // an event for that TRB (ISP), and a controller may send a second one for
                        // the last TRB (IOC), at once or later (xHCI 4.10.1.1.2). The first event
                        // of the TD counts; one for an earlier TD's TRB is not this TD's.
                        if !self.sync_res.done {
                            if let Some(trb) = self.sync_td.iter().position(|&pa| pa == trb.param) {
                                self.sync_res = XferResult { done: true, cc, residual, trb };
                            }
                        }
                    } else if let Some(idx) = self.intr_eps.iter().position(|e| e.slot == slot && e.dci == dci) {
                        let (max_pkt, dma_pa, dma_va, cb) = {
                            let e = &self.intr_eps[idx];
                            (e.max_pkt, e.dma_pa, e.dma_va, e.cb)
                        };
                        if cc == CC_SUCCESS || cc == CC_SHORT_PKT {
                            let got = (max_pkt as usize).saturating_sub(residual as usize);
                            if got > 0 {
                                let slice = unsafe { core::slice::from_raw_parts(dma_va, got) };
                                callbacks.push((cb, slot, dci, slice.to_vec()));
                            }
                            self.intr_eps[idx].fails = 0;
                            // Re-arm immediately for continuous HID/hub reports only when the
                            // transfer succeeded (avoid IRQ storms on halted/errored endpoints).
                            self.arm_intr_trb(slot, dci, dma_pa, max_pkt);
                        } else if !matches!(cc, 26..=28) {
                            // Any error halts the endpoint (26 to 28 are stops on request).
                            let slot_gen = self.slot_gen[slot as usize];
                            let e = &mut self.intr_eps[idx];
                            e.fails = e.fails.saturating_add(1);
                            INTR_FAULTS.lock().push_back(IntrFault { xhci: e.owner.clone(), slot, dci, cc, slot_gen });
                            INTR_FAULT_WQ.wake_all();
                        }
                    } else if let Some(ae) = self.async_eps.iter().find(|e| e.slot == slot && e.dci == dci) {
                        async_cbs.push((ae.cb, slot, dci, trb.param, cc, residual));
                    }
                }
                EV_PORT_STATUS => {
                    let port = ((trb.param >> 24) & 0xff) as u8;
                    if port > 0 && !port_events.contains(&port) {
                        port_events.push(port);
                    }
                }
                _ => {}
            }
            self.ev_deq += 1;
            if self.ev_deq == 256 {
                self.ev_deq = 0;
                self.ev_cycle ^= 1;
            }
        }
        if processed || ack_irq {
            // xHCI 1.2 §4.17.2: clear USBSTS.EINT and IMAN.IP BEFORE writing ERDP|EHB
            // so clearing EHB re-arms the interrupter without racing against new events.
            let sts = r32(self.op + 0x04);
            if sts & (1 << 3) != 0 {
                w32(self.op + 0x04, 1 << 3); // W1C EINT
            }
            let iman = r32(self.rt + 0x20);
            if iman & 1 != 0 {
                w32(self.rt + 0x20, iman | 1); // W1C IP, preserve IE
            }
            let erdp = self.ev_pa + (self.ev_deq as u64) * 16;
            w64(self.rt + 0x20 + 0x18, erdp | (1 << 3)); // clear EHB
        }
        (callbacks, async_cbs, port_events)
    }
}

impl Xhci {
    fn dispatch_cbs(&self, cbs: (Vec<(IntrCallback, u8, u8, Vec<u8>)>, Vec<(XferCallback, u8, u8, u64, u8, u32)>, Vec<u8>)) {
        for (cb, slot, dci, data) in cbs.0 { cb(self.bus, slot, dci, &data); }
        for (cb, slot, dci, trb_pa, cc, res) in cbs.1 { cb(self.bus, slot, dci, trb_pa, cc, res); }
        if !cbs.2.is_empty() {
            // Route to USB's own dedicated usb_worker (never shared kworker!).
            if crate::usb::worker_ready() {
                for port in cbs.2 {
                    crate::usb::enqueue_port_change(self.bus, port);
                }
            } else {
                let mut pp = self.pending_ports.lock();
                for port in cbs.2 {
                    if !pp.contains(&port) { pp.push(port); }
                }
            }
        }
    }

    pub fn take_pending_ports(&self) -> Vec<u8> {
        core::mem::take(&mut *self.pending_ports.lock())
    }

    fn drain_events(&self) {
        let cbs = {
            let mut g = self.inner.lock();
            g.poll_events_locked(true)
        };
        self.dispatch_cbs(cbs);
        self.wq.wake_all();
    }

    pub fn is_polled(&self) -> bool { self.polled.load(Ordering::Relaxed) }
    /// Handle the events that have come in, for a controller without an interrupt.
    pub fn poll(&self) {
        let cbs = self.inner.lock().poll_events_locked(false);
        self.dispatch_cbs(cbs);
    }

    pub fn irq_count(&self) -> u64 { self.irq_count.load(Ordering::Relaxed) }

    fn wait_cmd(&self, timeout_ms: u64) -> Option<(u8, u8)> {
        let deadline = time::now() + timeout_ms * 1_000_000;
        let can_sleep = crate::sync::can_sleep() && self.use_irqs.load(Ordering::Acquire);
        loop {
            let cbs = {
                let mut g = self.inner.lock();
                let cbs = g.poll_events_locked(false);
                if g.cmd_res.done {
                    let r = (g.cmd_res.cc, g.cmd_res.slot);
                    g.cmd_res.done = false;
                    drop(g);
                    self.dispatch_cbs(cbs);
                    return Some(r);
                }
                cbs
            };
            self.dispatch_cbs(cbs);
            if time::now() >= deadline { return None }
            if can_sleep {
                let _ = crate::task::wait::wait_uninterruptible_until(&[&self.wq], deadline, || {
                    let g = self.inner.lock();
                    if g.cmd_res.done { Some(()) } else { None }
                });
            } else {
                core::hint::spin_loop();
            }
        }
    }

    /// Wait for the transfer in `sync_wait`: (completion code, residual, index of the TRB in `sync_td`).
    fn wait_sync_xfer(&self, timeout_ms: u64) -> Option<(u8, u32, usize)> {
        let deadline = time::now() + timeout_ms * 1_000_000;
        let can_sleep = crate::sync::can_sleep() && self.use_irqs.load(Ordering::Acquire);
        loop {
            let cbs = {
                let mut g = self.inner.lock();
                let cbs = g.poll_events_locked(false);
                if g.sync_res.done {
                    let r = (g.sync_res.cc, g.sync_res.residual, g.sync_res.trb);
                    g.sync_res.done = false;
                    g.sync_wait = None;
                    drop(g);
                    self.dispatch_cbs(cbs);
                    return Some(r);
                }
                cbs
            };
            self.dispatch_cbs(cbs);
            let now = time::now();
            if now >= deadline {
                let mut g = self.inner.lock();
                g.sync_wait = None;
                return None;
            }
            if can_sleep {
                let _ = crate::task::wait::wait_uninterruptible_until(&[&self.wq], deadline, || {
                    let g = self.inner.lock();
                    if g.sync_res.done { Some(()) } else { None }
                });
            } else {
                core::hint::spin_loop();
            }
        }
    }

    /// Check if root port `port` (1-based) has a connected device; power on if needed, reset, and return xHCI speed ID.
    pub fn probe_and_reset_port(&self, port: u8) -> Option<u8> {
        self.reset_port(port, false)
    }

    /// Reset root port `port` (1-based). When `force_reset` is true, issues a fresh Port Reset (`PR=1`)
    /// even if `PED` is already 1 (required when retrying enumeration after a failed `SET_ADDRESS`).
    pub fn reset_port(&self, port: u8, force_reset: bool) -> Option<u8> {
        let portsc_addr = {
            let g = self.inner.lock();
            if port == 0 || port > g.max_ports { return None }
            g.op + 0x400 + ((port as u64 - 1) * 0x10)
        };
        let mut v = r32(portsc_addr);
        // Ensure Port Power (PP, bit 9) is enabled on real hardware xHCI controllers
        if v & (1 << 9) == 0 {
            w32(portsc_addr, 1 << 9);
            self.sleep_ms(20);
            v = r32(portsc_addr);
        }
        if v & 1 == 0 {
            self.clear_port_change_bits(port);
            return None; // CCS == 0: nothing attached
        }
        // USB3 ports may already be enabled (PED=1) on initial connect; force_reset forces a clean reset on retry.
        if (v & 2 == 0) || force_reset {
            // Preserve PP (bit 9), write PR (bit 4) without touching RW1CS bits or PED!
            w32(portsc_addr, (v & (1 << 9)) | (1 << 4));
            let deadline = time::now() + 250_000_000; // 250 ms
            loop {
                let cur = r32(portsc_addr);
                if cur & 1 == 0 {
                    // Device disconnected mid-reset
                    self.clear_port_change_bits(port);
                    return None;
                }
                if cur & (1 << 4) == 0 && cur & 2 != 0 {
                    // Clear ALL RW1CS status change bits (17..=23) so future EV_PORT_STATUS
                    // events on this port are never suppressed (xHCI 1.2 §4.19.2).
                    w32(portsc_addr, (cur & (1 << 9)) | (cur & PORTSC_CHANGE_BITS));
                    break;
                }
                if time::now() >= deadline {
                    self.clear_port_change_bits(port);
                    return None;
                }
                self.sleep_ms(1);
            }
        } else {
            self.clear_port_change_bits(port);
        }
        self.sleep_ms(25); // >= 20 ms USB reset recovery (TRSTRCY) for slower USB 2.0 audio MCUs
        let cur = r32(portsc_addr);
        if cur & PORTSC_CHANGE_BITS != 0 {
            w32(portsc_addr, (cur & (1 << 9)) | (cur & PORTSC_CHANGE_BITS));
        }
        if cur & 1 == 0 || cur & 2 == 0 { return None }
        let speed = ((cur >> 10) & 0xf) as u8;
        Some(speed)
    }

    pub fn enable_slot(&self) -> Option<u8> {
        let _cl = self.cmd_lock.lock();
        self.inner.lock().post_cmd(0, TRB_ENABLE_SLOT << 10);
        match self.wait_cmd(500) {
            Some((CC_SUCCESS, slot)) if slot > 0 => Some(slot),
            Some((cc, slot)) => {
                crate::println!("xhci: ENABLE_SLOT failed (cc={}, slot={})", cc, slot);
                None
            }
            None => {
                crate::println!("xhci: ENABLE_SLOT timed out");
                None
            }
        }
    }

    pub fn port_status(&self, port: u8) -> u32 {
        let g = self.inner.lock();
        if port == 0 || port > g.max_ports { return 0; }
        r32(g.op + 0x400 + ((port as u64 - 1) * 0x10))
    }

    pub fn clear_port_change_bits(&self, port: u8) {
        let addr = {
            let g = self.inner.lock();
            if port == 0 || port > g.max_ports { return; }
            g.op + 0x400 + ((port as u64 - 1) * 0x10)
        };
        let cur = r32(addr);
        // Preserve PP (bit 9), write 1 to all RW1CS status change bits 17..=23
        if cur & PORTSC_CHANGE_BITS != 0 {
            w32(addr, (cur & (1 << 9)) | (cur & PORTSC_CHANGE_BITS));
        }
    }

    /// Tear down active endpoints and issue `DISABLE_SLOT` for a hot-unplugged USB device,
    /// then clear DCBAA[slot] and free the slot's DMA pages.
    pub fn disable_slot(&self, slot: u8) {
        if slot == 0 { return; }
        let _cl = self.cmd_lock.lock();
        let mut intr_dma_pas: Vec<u64> = Vec::new();
        {
            let mut g = self.inner.lock();
            let mut i = 0;
            while i < g.intr_eps.len() {
                if g.intr_eps[i].slot == slot {
                    intr_dma_pas.push(g.intr_eps.swap_remove(i).dma_pa);
                } else {
                    i += 1;
                }
            }
            g.async_eps.retain(|e| e.slot != slot);
            g.slot_gen[slot as usize] += 1;
            g.post_cmd(0, ((slot as u32) << 24) | (TRB_DISABLE_SLOT << 10));
        }
        let _ = self.wait_cmd(500);
        let old_state = {
            let mut g = self.inner.lock();
            unsafe { core::ptr::write_volatile(g.dcbaa_va.add(slot as usize), 0); }
            if (slot as usize) < g.slots.len() {
                g.slots[slot as usize].take()
            } else {
                None
            }
        };
        for pa in intr_dma_pas {
            if pa != 0 { frame::put((pa >> 12) as usize); }
        }
        if let Some(st) = old_state {
            if st.out_ctx_pa != 0 { frame::put((st.out_ctx_pa >> 12) as usize); }
            if st.in_ctx_pa != 0 { frame::put((st.in_ctx_pa >> 12) as usize); }
            for ring in st.rings.into_iter().flatten() {
                if ring.pa != 0 { frame::put((ring.pa >> 12) as usize); }
            }
        }
    }

    /// Address a root or hub-downstream USB device (with xHCI Route String + TT Hub Slot/Port).
    pub fn address_device_ex(
        &self,
        slot: u8,
        root_port: u8,
        route_string: u32,
        speed: u8,
        parent_hub_slot: u8,
        parent_port: u8,
    ) -> bool {
        let _cl = self.cmd_lock.lock();
        let mut mem = DmaPages(Vec::new());
        let (Some(out_pa), Some(in_pa), Some(ep0_ring)) = (mem.page(), mem.page(), mem.ring()) else { return false };
        mem.keep(); // (the slot's from here on: `disable_slot` frees them)
        let out_va = p2v(out_pa) as *mut u8;
        let in_va = p2v(in_pa) as *mut u8;
        let ep0_pa = ep0_ring.pa;
        // xHCI 1.2 §4.3.2 Table 4-1: initial EP0 Max Packet Size is 8 (LS), 64 (FS/HS), 512 (SS).
        // Using 64 for Full-Speed avoids Babble errors on devices with bMaxPacketSize0=64 (e.g. Keychron K3);
        // enumerate_device shrinks via EVAL_CTX if bMaxPacketSize0 < 64.
        let mps: u32 = match speed {
            2 => 8,    // Low-Speed
            1 => 64,   // Full-Speed (shrunk via EVAL_CTX if bMaxPacketSize0 < 64)
            3 => 64,   // High-Speed
            _ => 512,  // SuperSpeed / SuperSpeed+
        };
        {
            let mut g = self.inner.lock();
            let csz = g.ctx_size;
            unsafe {
                // Register Output Device Context in DCBAA[slot]
                core::ptr::write_volatile(g.dcbaa_va.add(slot as usize), out_pa);
                // Input Control Context (offset 0): A0=1 (Slot) | A1=1 (EP0)
                let icc = in_va as *mut u32;
                icc.add(0).write_volatile(0);
                icc.add(1).write_volatile(0x3);
                // Slot Context (offset csz)
                let sc = in_va.add(csz) as *mut u32;
                sc.add(0).write_volatile((route_string & 0x000f_ffff) | ((speed as u32) << 20) | (1 << 27));
                sc.add(1).write_volatile((root_port as u32) << 16);
                // TT Hub Slot ID & TT Port Number when LS/FS device sits behind a HS hub
                let tt = if parent_hub_slot != 0 && (speed == 1 || speed == 2) {
                    (parent_hub_slot as u32) | ((parent_port as u32) << 8)
                } else {
                    0
                };
                sc.add(2).write_volatile(tt);
                // EP0 Context (offset 2 * csz)
                let ep0 = in_va.add(2 * csz) as *mut u32;
                ep0.add(0).write_volatile(0);
                ep0.add(1).write_volatile((3 << 1) | ((EP_CTRL as u32) << 3) | (mps << 16));
                ep0.add(2).write_volatile((ep0_pa as u32) | 1);
                ep0.add(3).write_volatile((ep0_pa >> 32) as u32);
                ep0.add(4).write_volatile(8);
            }
            let mut st = Box::new(SlotState {
                out_ctx_pa: out_pa,
                out_ctx_va: out_va,
                in_ctx_pa: in_pa,
                in_ctx_va: in_va,
                rings: core::array::from_fn(|_| None),
            });
            st.rings[1] = Some(ep0_ring);
            if (slot as usize) >= g.slots.len() {
                g.slots.resize_with(slot as usize + 1, || None);
            }
            g.slots[slot as usize] = Some(st);
            g.post_cmd(in_pa, (TRB_ADDRESS_DEV << 10) | ((slot as u32) << 24));
        }
        match self.wait_cmd(500) {
            Some((CC_SUCCESS, _)) => true,
            Some((cc, _)) => {
                crate::println!(
                    "xhci: ADDRESS_DEVICE failed (slot={}, port={}, route={:#x}, speed={}, cc={})",
                    slot, root_port, route_string, speed, cc
                );
                false
            }
            None => {
                crate::println!(
                    "xhci: ADDRESS_DEVICE timed out (slot={}, port={}, route={:#x}, speed={})",
                    slot, root_port, route_string, speed
                );
                false
            }
        }
    }

    /// Mark an addressed slot as an external USB Hub in its xHCI Slot Context (xHCI 4.6.6).
    pub fn configure_hub(&self, slot: u8, num_ports: u8, speed: u8) -> bool {
        let _cl = self.cmd_lock.lock();
        {
            let mut g = self.inner.lock();
            let csz = g.ctx_size;
            let Some(Some(st)) = g.slots.get(slot as usize) else { return false };
            let in_pa = st.in_ctx_pa;
            unsafe {
                core::ptr::write_bytes(st.in_ctx_va, 0, 4096);
                let icc = st.in_ctx_va as *mut u32;
                icc.add(1).write_volatile(1); // A0 (Slot Context)
                core::ptr::copy_nonoverlapping(st.out_ctx_va, st.in_ctx_va.add(csz), csz);
                let sc = st.in_ctx_va.add(csz) as *mut u32;
                let dw0 = sc.add(0).read_volatile() | (1 << 26); // Hub = 1
                let dw1 = (sc.add(1).read_volatile() & 0x00ff_ffff) | ((num_ports as u32) << 24);
                let mut dw2 = sc.add(2).read_volatile();
                if speed == 3 { dw2 |= 3 << 16; } // TTT = 32 FS bit-times for HS hub
                sc.add(0).write_volatile(dw0);
                sc.add(1).write_volatile(dw1);
                sc.add(2).write_volatile(dw2);
            }
            g.post_cmd(in_pa, (TRB_CONFIG_EP << 10) | ((slot as u32) << 24));
        }
        matches!(self.wait_cmd(500), Some((CC_SUCCESS, _)))
    }

    pub fn sleep_ms(&self, ms: u64) {
        if ms == 0 { return; }
        if crate::sync::can_sleep() {
            let deadline = time::now().saturating_add(ms.saturating_mul(1_000_000));
            let wq = WaitQueue::new();
            let _ = crate::task::wait::wait_uninterruptible_until(&[&wq], deadline, || -> Option<()> { None });
        } else {
            delay_us(ms * 1000);
        }
    }

    pub fn update_ep0_mps(&self, slot: u8, mps: u16) -> bool {
        let _cl = self.cmd_lock.lock();
        {
            let mut g = self.inner.lock();
            let csz = g.ctx_size;
            let Some(Some(st)) = g.slots.get(slot as usize) else { return false };
            let in_pa = st.in_ctx_pa;
            unsafe {
                core::ptr::write_bytes(st.in_ctx_va, 0, 4096);
                let icc = st.in_ctx_va as *mut u32;
                icc.add(1).write_volatile(1 << 1); // A1 (EP0)
                // Copy current EP0 context from output context
                core::ptr::copy_nonoverlapping(st.out_ctx_va.add(csz), st.in_ctx_va.add(2 * csz), csz);
                let ep0 = st.in_ctx_va.add(2 * csz) as *mut u32;
                let dw1 = ep0.add(1).read_volatile();
                ep0.add(1).write_volatile((dw1 & 0x0000_ffff) | ((mps as u32) << 16));
            }
            g.post_cmd(in_pa, (TRB_EVAL_CTX << 10) | ((slot as u32) << 24));
        }
        matches!(self.wait_cmd(500), Some((CC_SUCCESS, _)))
    }

    pub fn control_xfer(&self, slot: u8, setup: [u8; 8], data_in: bool, data: &mut [u8]) -> Result<usize, u8> {
        let _cl = self.cmd_lock.lock();
        self.control_xfer_locked(slot, setup, data_in, data)
    }

    /// `control_xfer` for a caller that already holds `self.cmd_lock`.
    fn control_xfer_locked(&self, slot: u8, setup: [u8; 8], data_in: bool, data: &mut [u8]) -> Result<usize, u8> {
        let len = data.len();
        if len > 4096 { return Err(0xff) }
        let dma_pfn = if len > 0 { Some(frame::alloc_zeroed().ok_or(0xffu8)?) } else { None };
        let dma_pa = dma_pfn.map(|p| (p as u64) << 12).unwrap_or(0);
        if let Some(pfn) = dma_pfn {
            if !data_in {
                unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), p2v((pfn as u64) << 12) as *mut u8, len); }
            }
        }
        {
            let mut g = self.inner.lock();
            let g = &mut *g;
            let Some(Some(st)) = g.slots.get_mut(slot as usize) else {
                if let Some(pfn) = dma_pfn { frame::put(pfn); }
                return Err(0xff);
            };
            let Some(ring) = st.rings[1].as_mut() else {
                if let Some(pfn) = dma_pfn { frame::put(pfn); }
                return Err(0xff);
            };
            let trt: u32 = if len == 0 { 0 } else if data_in { 3 } else { 2 };
            let setup_trb = ring.push(u64::from_le_bytes(setup), 8, (TRB_SETUP << 10) | (1 << 6) | (trt << 16));
            let data_trb = (len > 0).then(|| {
                let dir = if data_in { 1u32 << 16 } else { 0 };
                ring.push(dma_pa, len as u32, (TRB_DATA << 10) | dir)
            });
            let stat_dir = if len == 0 || !data_in { 1u32 << 16 } else { 0 };
            let status_trb = ring.push(0, 0, (TRB_STATUS << 10) | (1 << 5) | stat_dir);
            g.sync_res.done = false;
            g.sync_td.clear();
            g.sync_td.extend([setup_trb, status_trb].into_iter().chain(data_trb));
            g.sync_wait = Some((slot, 1));
            g.ring_db(slot, 1);
        }
        let res = self.wait_sync_xfer(1000);
        let out = match res {
            Some((cc, residual, _)) if cc == CC_SUCCESS || cc == CC_SHORT_PKT => {
                let got = len.saturating_sub(residual as usize);
                if let Some(pfn) = dma_pfn {
                    if data_in && got > 0 {
                        unsafe { core::ptr::copy_nonoverlapping(p2v((pfn as u64) << 12) as *const u8, data.as_mut_ptr(), got); }
                    }
                }
                Ok(got)
            }
            Some((cc, ..)) => {
                // xHCI 1.2 §4.10.2.1: a STALL (6) or Transaction Error (4) transitions
                // even EP0 (DCI 1) into Halted state. Reset EP0 + advance TR Dequeue so
                // subsequent control transfers on this device never wedge.
                if (cc == CC_STALL || cc == CC_USB_TX_ERR) && !self.reset_ep_locked_cmd(slot, 1) {
                    crate::println!("xhci: slot {}: control endpoint not reset after error {}", slot, cc);
                }
                Err(cc)
            }
            None => Err(0xfe),
        };
        let idle = res.is_some() || self.retire_xfer(slot, 1);
        if let Some(pfn) = dma_pfn.filter(|_| idle) { frame::put(pfn); }
        out
    }

    /// Internal Reset Endpoint + Set TR Dequeue helper when caller already holds `self.cmd_lock`.
    fn reset_ep_locked_cmd(&self, slot: u8, dci: u8) -> bool {
        self.inner.lock().post_cmd(0, (TRB_RESET_EP << 10) | ((dci as u32) << 16) | ((slot as u32) << 24));
        match self.wait_cmd(250) {
            Some((CC_SUCCESS, _)) => {}
            // Not halted: an endpoint that did not fail itself (the other half of a Bulk-Only pair), or one reset
            // before whose device half failed. Stopped, it can be moved past whatever is left on its ring.
            Some((CC_CONTEXT_STATE, _)) => {
                self.inner.lock().post_cmd(0, (TRB_STOP_EP << 10) | ((dci as u32) << 16) | ((slot as u32) << 24));
                if !matches!(self.wait_cmd(250), Some((CC_SUCCESS | CC_CONTEXT_STATE, _))) { return false }
                // Stopping keeps the controller's data toggle or sequence number, and Set TR Dequeue Pointer
                // below would too. The control endpoint needs neither put back: every SETUP starts it again.
                if dci >= 2 { return self.restart_ep_locked_cmd(slot, dci) }
            }
            _ => return false,
        }
        self.skip_ring(slot, dci)
    }

    /// Move a stopped endpoint's dequeue pointer past everything queued on its ring. The caller
    /// holds `cmd_lock`.
    fn skip_ring(&self, slot: u8, dci: u8) -> bool {
        let deq = {
            let g = self.inner.lock();
            let Some(Some(st)) = g.slots.get(slot as usize) else { return false };
            let Some(ring) = st.rings[dci as usize].as_ref() else { return false };
            (ring.pa + (ring.enq as u64) * 16) | (ring.cycle as u64)
        };
        self.ep_cmd(TRB_SET_TR_DEQ, deq, slot, dci) == Some(CC_SUCCESS)
    }

    /// Send an endpoint command and wait for its completion. The caller holds `cmd_lock`.
    fn ep_cmd(&self, trb_type: u32, param: u64, slot: u8, dci: u8) -> Option<u8> {
        self.inner.lock().post_cmd(param, (trb_type << 10) | ((dci as u32) << 16) | ((slot as u32) << 24));
        self.wait_cmd(500).map(|(cc, _)| cc)
    }

    /// Take the transfer that timed out on (`slot`, `dci`) back from the controller, so that its
    /// pages can be freed: stop the endpoint, then move its dequeue pointer past the transfer
    /// (xHCI 1.2 §4.6.9, §4.6.10). False if the controller did not confirm both: it may still use
    /// the pages, so the caller must not free them, ever, and the endpoint is given up. Its ring is
    /// dropped (that page is not freed either), and later transfers on it fail at once.
    /// The caller holds `cmd_lock`.
    fn retire_xfer(&self, slot: u8, dci: u8) -> bool {
        let stopped = match self.ep_cmd(TRB_STOP_EP, 0, slot, dci) {
            Some(CC_SUCCESS) => true,
            // It was not running. An error right after the timeout may have halted it, and then
            // Reset Endpoint stops it; an endpoint stopped already refuses that and stays stopped.
            Some(CC_CONTEXT_STATE) => self.ep_cmd(TRB_RESET_EP, 0, slot, dci).is_some(),
            _ => false,
        };
        let idle = stopped && self.skip_ring(slot, dci);
        if !idle {
            if let Some(Some(st)) = self.inner.lock().slots.get_mut(slot as usize) {
                st.rings[dci as usize] = None;
            }
        }
        crate::println!(
            "xhci: slot {} endpoint {}: transfer timed out, {}",
            slot, dci, if idle { "cancelled" } else { "not cancelled; endpoint given up" }
        );
        idle
    }

    /// Put a stopped endpoint that is not halted back to its start on the controller, when the caller already
    /// holds `self.cmd_lock`: its data toggle (USB 2) or sequence number (USB 3) to zero, and its ring past
    /// whatever is left on it. Reset Endpoint takes only a halted endpoint; for any other, xHCI 1.2 §4.6.8 names
    /// Configure Endpoint with the endpoint both dropped and added (§4.6.6). The endpoint keeps the parameters
    /// the controller holds for it, and its ring.
    fn restart_ep_locked_cmd(&self, slot: u8, dci: u8) -> bool {
        {
            let mut g = self.inner.lock();
            let csz = g.ctx_size;
            let Some(Some(st)) = g.slots.get(slot as usize) else { return false };
            let Some(ring) = st.rings[dci as usize].as_ref() else { return false };
            let deq = (ring.pa + (ring.enq as u64) * 16) | (ring.cycle as u64);
            let in_pa = st.in_ctx_pa;
            unsafe {
                core::ptr::write_bytes(st.in_ctx_va, 0, 4096);
                let icc = st.in_ctx_va as *mut u32;
                icc.add(0).write_volatile(1u32 << dci); // D<dci>
                icc.add(1).write_volatile(1 | (1u32 << dci)); // A0 | A<dci>
                // The Slot Context as the controller holds it; Context Entries covers this endpoint.
                core::ptr::copy_nonoverlapping(st.out_ctx_va, st.in_ctx_va.add(csz), csz);
                let sc = st.in_ctx_va.add(csz) as *mut u32;
                let dw0 = sc.add(0).read_volatile();
                let entries = ((dw0 >> 27) & 0x1f).max(dci as u32);
                sc.add(0).write_volatile((dw0 & !(0x1f << 27)) | (entries << 27));
                // The Endpoint Context likewise, with no state (bits 2:0) and the ring's free end to start from.
                let ep = st.in_ctx_va.add((1 + dci as usize) * csz) as *mut u32;
                core::ptr::copy_nonoverlapping(st.out_ctx_va.add(dci as usize * csz), ep as *mut u8, csz);
                ep.add(0).write_volatile(ep.add(0).read_volatile() & !0x7);
                ep.add(2).write_volatile(deq as u32);
                ep.add(3).write_volatile((deq >> 32) as u32);
            }
            g.post_cmd(in_pa, (TRB_CONFIG_EP << 10) | ((slot as u32) << 24));
        }
        matches!(self.wait_cmd(500), Some((CC_SUCCESS, _)))
    }

    /// Configure (or reconfigure) a non-EP0 endpoint (`dci` = ep_num*2 + dir_in) and allocate its transfer ring.
    /// `raw_max_pkt` may be the raw USB `wMaxPacketSize` descriptor field (including HS bits 12:11 additional transactions).
    pub fn configure_endpoint(&self, slot: u8, dci: u8, ep_type: u8, raw_max_pkt: u16, interval: u8, speed: u8) -> bool {
        if dci < 2 || dci >= 32 { return false }
        let _cl = self.cmd_lock.lock();
        let Some(ring) = Ring::new() else { return false };
        let ring_pa = ring.pa;
        let xhci_interval: u32 = match ep_type {
            EP_INTR_IN | EP_INTR_OUT | EP_ISOCH_IN | EP_ISOCH_OUT => {
                if speed == 1 || speed == 2 {
                    // LS/FS: bInterval in ms -> floor(log2(ms * 8)) clamped to 3..=10
                    let frames = (interval.max(1) as u32) * 8;
                    (31 - frames.leading_zeros()).clamp(3, 10)
                } else {
                    (interval.saturating_sub(1) as u32).min(15)
                }
            }
            _ => 0,
        };
        let is_isoch = ep_type == EP_ISOCH_IN || ep_type == EP_ISOCH_OUT;
        let is_periodic = is_isoch || ep_type == EP_INTR_IN || ep_type == EP_INTR_OUT;
        let pkt_size = (raw_max_pkt & 0x7ff) as u32;
        let max_burst: u32 = if speed == 3 && is_periodic { ((raw_max_pkt >> 11) & 0x3) as u32 } else { 0 };
        let cerr: u32 = if is_isoch { 0 } else { 3 }; // xHCI 4.8.2: Isoch endpoints MUST use CErr=0
        let max_esit = if is_periodic { pkt_size * (max_burst + 1) } else { 0 };
        let avg_trb = if is_periodic { max_esit } else { 1024 };
        let old_ring: Option<Ring>;
        {
            let mut g = self.inner.lock();
            let csz = g.ctx_size;
            let Some(Some(st)) = g.slots.get_mut(slot as usize) else {
                frame::put((ring_pa >> 12) as usize);
                return false;
            };
            let drop_flag: u32 = if st.rings[dci as usize].is_some() { 1u32 << dci } else { 0 };
            let in_pa = st.in_ctx_pa;
            unsafe {
                core::ptr::write_bytes(st.in_ctx_va, 0, 4096);
                let icc = st.in_ctx_va as *mut u32;
                icc.add(0).write_volatile(drop_flag);
                icc.add(1).write_volatile(1 | (1u32 << dci)); // A0 | A<dci>
                // Copy Slot Context from output context and bump Context Entries
                core::ptr::copy_nonoverlapping(st.out_ctx_va, st.in_ctx_va.add(csz), csz);
                let sc = st.in_ctx_va.add(csz) as *mut u32;
                let dw0 = sc.add(0).read_volatile();
                let cur_entries = (dw0 >> 27) & 0x1f;
                let new_entries = cur_entries.max(dci as u32);
                sc.add(0).write_volatile((dw0 & !(0x1f << 27)) | (new_entries << 27));
                // Populate Endpoint Context at offset (1 + dci) * csz
                let ep = st.in_ctx_va.add((1 + dci as usize) * csz) as *mut u32;
                ep.add(0).write_volatile(xhci_interval << 16);
                ep.add(1).write_volatile(
                    (cerr << 1)
                        | ((ep_type as u32) << 3)
                        | (max_burst << 8)
                        | (pkt_size << 16),
                );
                ep.add(2).write_volatile((ring_pa as u32) | 1);
                ep.add(3).write_volatile((ring_pa >> 32) as u32);
                ep.add(4).write_volatile(avg_trb | (max_esit << 16));
            }
            old_ring = st.rings[dci as usize].replace(ring);
            g.post_cmd(in_pa, (TRB_CONFIG_EP << 10) | ((slot as u32) << 24));
        }
        match self.wait_cmd(500) {
            Some((CC_SUCCESS, _)) => {
                if let Some(old) = old_ring { frame::put((old.pa >> 12) as usize); }
                true
            }
            // Refused: the controller changed nothing, so the endpoint still runs on the old ring
            // if it had one. That ring goes back, and the new one, which it never took, is freed.
            Some(_) => {
                if let Some(Some(st)) = self.inner.lock().slots.get_mut(slot as usize) {
                    st.rings[dci as usize] = old_ring;
                    frame::put((ring_pa >> 12) as usize);
                }
                false
            }
            // No answer: the controller may use either ring, now or later, so the old one is never
            // freed. The new one stays with the slot and is freed after Disable Slot.
            None => false,
        }
    }

    /// Stop an active endpoint (`TRB_STOP_EP`) so its DMA halts cleanly before teardown/reconfigure.
    pub fn stop_endpoint(&self, slot: u8, dci: u8) -> bool {
        if dci < 2 || dci >= 32 { return false }
        let _cl = self.cmd_lock.lock();
        self.inner.lock().post_cmd(0, (TRB_STOP_EP << 10) | ((dci as u32) << 16) | ((slot as u32) << 24));
        matches!(self.wait_cmd(250), Some((CC_SUCCESS | CC_CONTEXT_STATE, _))) // (already stopped)
    }

    /// Register an interrupt-driven completion callback for an async endpoint (USB Audio / UVC Isoch).
    pub fn register_async_cb(&self, slot: u8, dci: u8, cb: XferCallback) {
        let mut g = self.inner.lock();
        if let Some(e) = g.async_eps.iter_mut().find(|x| x.slot == slot && x.dci == dci) {
            e.cb = cb;
        } else {
            g.async_eps.push(AsyncEndpoint { slot, dci, cb });
        }
    }

    /// Unregister an async endpoint callback.
    pub fn unregister_async_cb(&self, slot: u8, dci: u8) {
        let mut g = self.inner.lock();
        g.async_eps.retain(|e| !(e.slot == slot && e.dci == dci));
    }

    /// Submit a single Isochronous TRB (`SIA = 1`) for a DMA buffer at `phys_addr`.
    /// Returns the TRB's physical address (`trb_pa`) so completions can be matched 1:1.
    pub fn submit_isoch(
        &self,
        slot: u8,
        dci: u8,
        phys_addr: u64,
        len: u32,
        pkt_size: u16,
        ioc: bool,
        isp: bool,
        ring_db: bool,
    ) -> Option<u64> {
        let mut g = self.inner.lock();
        let Some(Some(st)) = g.slots.get_mut(slot as usize) else { return None };
        let Some(ring) = st.rings[dci as usize].as_mut() else { return None };
        let tlbpc: u32 = if pkt_size > 0 && len > 0 {
            (len.div_ceil(pkt_size as u32).saturating_sub(1)).min(15)
        } else {
            0
        };
        let flags = (TRB_ISOCH << 10)
            | (1u32 << 31) // SIA=1 (Start Isoch ASAP)
            | (tlbpc << 16)
            | if ioc { 1 << 5 } else { 0 }
            | if isp { 1 << 2 } else { 0 };
        let trb_pa = ring.push(phys_addr, len & 0x1ffff, flags);
        if ring_db {
            g.ring_db(slot, dci as u32);
        }
        Some(trb_pa)
    }

    /// Ring the xHCI doorbell for `(slot, dci)` after enqueuing a batch of TRBs.
    pub fn ring_doorbell(&self, slot: u8, dci: u8) {
        let g = self.inner.lock();
        g.ring_db(slot, dci as u32);
    }

    /// Arm a continuous auto-rearming Interrupt IN endpoint (used by USB HID kbd/mouse).
    pub fn start_intr_in(self: &Arc<Self>, slot: u8, dci: u8, max_pkt: u16, cb: IntrCallback) -> bool {
        let Some(pfn) = frame::alloc_zeroed() else { return false };
        let dma_pa = (pfn as u64) << 12;
        let dma_va = p2v(dma_pa) as *mut u8;
        let mut g = self.inner.lock();
        g.intr_eps.push(IntrEndpoint { slot, dci, max_pkt, dma_pa, dma_va, cb, owner: Arc::downgrade(self), fails: 0 });
        g.arm_intr_trb(slot, dci, dma_pa, max_pkt);
        true
    }

    /// Bring an endpoint that halted on error `cc` back into use, on the device and on the controller. False
    /// when either side failed.
    pub fn clear_halt(&self, slot: u8, dci: u8, cc: u8) -> bool {
        let _cl = self.cmd_lock.lock();
        self.clear_halt_locked(slot, dci, cc)
    }

    fn clear_halt_locked(&self, slot: u8, dci: u8, cc: u8) -> bool {
        // The reset below puts the controller's data toggle back to DATA0 (xHCI 1.2 §4.6.8). The device's must
        // follow after any error, not only a STALL, and CLEAR_FEATURE(ENDPOINT_HALT) does that, halted or not
        // (USB 2.0 §9.4.5). With the two apart, the next packet is taken for a repeat and dropped.
        let ep_addr = (dci / 2) | ((dci & 1) << 7);
        let clear = || self.control_xfer_locked(slot, [0x02, 0x01, 0, 0, ep_addr, 0, 0, 0], false, &mut []);
        let mut cleared = clear();
        for _ in 0..2 {
            if cleared == Err(CC_USB_TX_ERR) { cleared = clear() }
        }
        if let Err(e) = cleared {
            crate::println!("xhci: slot {} endpoint {:#04x}: CLEAR_FEATURE failed (error {}) after error {}", slot, ep_addr, e, cc);
        }
        let reset = self.reset_ep_locked_cmd(slot, dci);
        if !reset {
            crate::println!("xhci: slot {} endpoint {:#04x}: not reset after error {}", slot, ep_addr, cc);
        }
        cleared.is_ok() && reset
    }

    /// Start an interrupt IN endpoint again after a failed transfer, a little later each time. A failed
    /// recovery counts as one more failure and is tried again; after `TRIES` failures in a row the endpoint
    /// stays stopped.
    fn recover_intr(&self, f: &IntrFault) {
        const TRIES: u8 = 8;
        let (slot, dci) = (f.slot, f.dci);
        let find = || {
            let g = self.inner.lock();
            if g.slot_gen[slot as usize] != f.slot_gen { return None }
            g.intr_eps.iter().find(|e| e.slot == slot && e.dci == dci).map(|e| (e.fails, e.dma_pa, e.max_pkt))
        };
        loop {
            let Some((fails, dma_pa, max_pkt)) = find() else { return };
            if fails > TRIES {
                crate::println!("xhci: slot {} endpoint {:#04x}: {} errors in a row (last {}), given up", slot, dci / 2 | 0x80, fails, f.cc);
                return;
            }
            self.sleep_ms(10 * fails as u64);
            // While this is held the device stays in its slot (`disable_slot`).
            let _cl = self.cmd_lock.lock();
            if find().is_none() { return }
            if self.clear_halt_locked(slot, dci, f.cc) {
                self.inner.lock().arm_intr_trb(slot, dci, dma_pa, max_pkt);
                return;
            }
            let mut g = self.inner.lock();
            if g.slot_gen[slot as usize] != f.slot_gen { return }
            let Some(e) = g.intr_eps.iter_mut().find(|e| e.slot == slot && e.dci == dci) else { return };
            e.fails = e.fails.saturating_add(1);
            crate::println!("xhci: slot {} endpoint {:#04x}: recovery failed, try {} of {}", slot, dci / 2 | 0x80, e.fails, TRIES);
        }
    }

    /// Synchronous Bulk IN or OUT transfer using scatter-gather multi-page TRB chains
    /// (up to 64 KiB per doorbell + single MSI-X completion, matching SCSI READ(10)/WRITE(10)).
    /// Each chain may take `timeout_ms`.
    pub fn bulk_xfer(&self, slot: u8, dci: u8, is_in: bool, buf: &mut [u8], timeout_ms: u64) -> Result<usize, u8> {
        let _cl = self.cmd_lock.lock();
        let total = buf.len();
        if total == 0 { return Ok(0) }
        const MAX_PAGES: usize = 16; // 64 KiB per chained TD
        let mut pfns = [0usize; MAX_PAGES];
        let npages = total.div_ceil(4096).min(MAX_PAGES);
        for i in 0..npages {
            let Some(p) = frame::alloc_zeroed() else {
                for j in 0..i { frame::put(pfns[j]); }
                return Err(0xff);
            };
            pfns[i] = p;
        }

        let mut done = 0usize;
        let mut err_cc = None;
        let mut idle = true; // the controller is done with the pages
        while done < total {
            let td_len = (total - done).min(npages * 4096);
            let td_pages = td_len.div_ceil(4096);
            if !is_in {
                let mut copied = 0usize;
                for i in 0..td_pages {
                    let c = (td_len - copied).min(4096);
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            buf.as_ptr().add(done + copied),
                            p2v((pfns[i] as u64) << 12) as *mut u8,
                            c,
                        );
                    }
                    copied += c;
                }
            }
            {
                let mut g = self.inner.lock();
                let g = &mut *g;
                let Some(Some(st)) = g.slots.get_mut(slot as usize) else { err_cc = Some(0xff); break };
                let Some(ring) = st.rings[dci as usize].as_mut() else { err_cc = Some(0xff); break };
                let mut queued = 0usize;
                g.sync_td.clear();
                for i in 0..td_pages {
                    let c = (td_len - queued).min(4096);
                    let last = i + 1 == td_pages;
                    let td_rem = ((td_pages - 1 - i) as u32).min(31) << 17;
                    let flags = (TRB_NORMAL << 10)
                        | if last { (1 << 5) | (1 << 2) } else { (1 << 4) | (1 << 2) }; // CH on non-last, IOC on last, ISP on all
                    g.sync_td.push(ring.push((pfns[i] as u64) << 12, (c as u32) | td_rem, flags));
                    queued += c;
                }
                g.sync_res.done = false;
                g.sync_wait = Some((slot, dci));
                g.ring_db(slot, dci as u32);
            }
            match self.wait_sync_xfer(timeout_ms) {
                Some((cc, residual, trb)) if cc == CC_SUCCESS || cc == CC_SHORT_PKT => {
                    // The residual counts from the end of the event's TRB, not of the TD: every
                    // TRB before that one was filled (4096 bytes each), none after it was used.
                    let trb_end = ((trb + 1) * 4096).min(td_len);
                    let got = trb_end.saturating_sub(residual as usize);
                    if is_in && got > 0 {
                        let mut copied = 0usize;
                        for i in 0..td_pages {
                            let c = (got - copied).min(4096);
                            if c == 0 { break }
                            unsafe {
                                core::ptr::copy_nonoverlapping(
                                    p2v((pfns[i] as u64) << 12) as *const u8,
                                    buf.as_mut_ptr().add(done + copied),
                                    c,
                                );
                            }
                            copied += c;
                        }
                    }
                    done += got;
                    if cc == CC_SHORT_PKT || got < td_len { break }
                }
                Some((cc, ..)) => { err_cc = Some(cc); break }
                None => { idle = self.retire_xfer(slot, dci); err_cc = Some(0xfe); break }
            }
        }
        if idle { for i in 0..npages { frame::put(pfns[i]); } }
        if let Some(cc) = err_cc { Err(cc) } else { Ok(done) }
    }
}

/// Start every xHCI controller (PCI class 0x0c0330). One that cannot be used is left out, and the others go on.
pub fn init() -> Vec<Arc<Xhci>> {
    let mut out = Vec::new();
    for pci in crate::pci::devices().iter().filter(|d| d.class == 0x0c0330) {
        if let Some(ctrl) = start(pci, out.len() as u8 + 1) { out.push(ctrl); }
    }
    out
}

/// Stop the controller whose operational registers are at `op` and reset it (HCRST). True only when it was seen to
/// halt, to finish the reset, and then to be halted with no device context array (DCBAAP 0): only then does it no
/// longer use the pages it was given. A controller that does not halt is not reset, as the specification requires.
fn reset(op: u64) -> bool {
    let halted = || r32(op + 0x04) & 1 != 0; // USBSTS.HCH
    w32(op, r32(op) & !1); // RUN = 0
    let dl = time::now() + 100_000_000;
    while !halted() && time::now() < dl { delay_us(100); }
    if !halted() { return false }
    w32(op, r32(op) | (1 << 1)); // HCRST
    let dl = time::now() + 250_000_000;
    let busy = || r32(op) & (1 << 1) != 0 || r32(op + 0x04) & (1 << 11) != 0; // HCRST, USBSTS.CNR
    while busy() && time::now() < dl { delay_us(100); }
    !busy() && halted() && r32(op + 0x30) == 0 && r32(op + 0x34) == 0
}

fn start(pci: &Arc<Dev>, bus: u8) -> Option<Arc<Xhci>> {
    if !pci.bars[0].mmio || pci.bars[0].addr == 0 { return None }
    // No DMA until the reset below: the firmware may have left the controller running on rings
    // of its own, in memory that is the kernel's now.
    if !pci.enable_decode() { return None }
    let map_len = pci.bars[0].size.clamp(0x1000, 0x20000);
    let cap = pci.map_bar(0, 0, map_len);
    // A BAR smaller than a page is mapped with what follows it, which is not the controller's.
    let bar_len = pci.bars[0].size.min(map_len);
    if bar_len < 0x20 {
        crate::println!("xhci: {} not used: its BAR has {:#x} bytes", pci.name(), bar_len);
        return None;
    }
    let cap_len = (r32(cap) & 0xff) as u64;
    let hci_ver = (r32(cap) >> 16) as u16;
    let hcs1 = r32(cap + 0x04);
    let hcs2 = r32(cap + 0x08);
    let hcc1 = r32(cap + 0x10);
    let dboff = (r32(cap + 0x14) & !0x3) as u64;
    let rtsoff = (r32(cap + 0x18) & !0x1f) as u64;

    let max_slots = ((hcs1 & 0xff) as u8).min(64);
    let max_ports = ((hcs1 >> 24) & 0xff) as u8;
    let max_scratch = (((hcs2 >> 21) & 0x1f) << 5) | ((hcs2 >> 27) & 0x1f);
    let ctx_size = if hcc1 & (1 << 2) != 0 { 64 } else { 32 };
    // Every register used below must lie inside the BAR, and inside the part of it that is mapped.
    let end = (cap_len + 0x400 + 0x10 * max_ports as u64).max(rtsoff + 0x40).max(dboff + 4 * (max_slots as u64 + 1));
    if end > bar_len {
        crate::println!("xhci: {} not used: its registers reach {:#x}, past {:#x} bytes of its BAR", pci.name(), end, bar_len);
        return None;
    }
    let op = cap + cap_len;
    let rt = cap + rtsoff;
    let db = cap + dboff;

    // BIOS-to-OS handoff via xECP USBLEGSUP (ID=1), required on bare-metal Z690
    let mut xecp = ((hcc1 >> 16) as u64) * 4;
    let mut guard = 0;
    while xecp != 0 && xecp < bar_len && guard < 32 {
        let v = r32(cap + xecp);
        if (v & 0xff) == 1 {
            if v & (1 << 16) != 0 {
                w32(cap + xecp, v | (1 << 24));
                let dl = time::now() + 50_000_000;
                while (r32(cap + xecp) & (1 << 16)) != 0 && time::now() < dl { delay_us(500); }
            }
            break;
        }
        let next = ((v >> 8) & 0xff) as u64 * 4;
        if next == 0 { break }
        xecp += next;
        guard += 1;
    }

    if !reset(op) {
        crate::println!("xhci: reset timeout on {}", pci.name());
        return None;
    }
    // The reset dropped every ring the firmware had set up. DMA is needed from here on: writing
    // ERSTBA makes the controller read the event ring segment table.
    if !pci.enable() { return None }

    // DCBAA (+ scratchpads), Command Ring, Event Ring and its segment table, all before the controller is told of any
    let mut mem = DmaPages(Vec::new());
    let alloc = (|| {
        let dcbaa_pa = mem.page()?;
        if max_scratch > 0 {
            let sp_arr_pa = mem.page()?;
            for i in 0..(max_scratch as usize).min(512) {
                let p = mem.page()?;
                unsafe { (p2v(sp_arr_pa) as *mut u64).add(i).write_volatile(p); }
            }
            unsafe { (p2v(dcbaa_pa) as *mut u64).write_volatile(sp_arr_pa); }
        }
        Some((dcbaa_pa, mem.ring()?, mem.page()?, mem.page()?))
    })();
    let Some((dcbaa_pa, cmd_ring, ev_pa, erst_pa)) = alloc else {
        crate::println!("xhci: {} not used: out of memory", pci.name());
        return None;
    };
    let dcbaa_va = p2v(dcbaa_pa) as *mut u64;
    let ev_va = p2v(ev_pa) as *const Trb;
    let erst_va = p2v(erst_pa) as *mut ErstEntry;
    unsafe { erst_va.write_volatile(ErstEntry { base: ev_pa, size: 256, rsvd: 0 }); }

    w32(op + 0x38, max_slots as u32); // MaxSlotsEn
    w64(op + 0x30, dcbaa_pa);
    w64(op + 0x18, cmd_ring.pa | 1); // CRCR with RCS=1

    // Program Interrupter 0 (rt + 0x20)
    w32(rt + 0x20 + 0x08, 1);              // ERSTSZ = 1
    w64(rt + 0x20 + 0x18, ev_pa | (1 << 3)); // ERDP
    w64(rt + 0x20 + 0x10, erst_pa);        // ERSTBA
    w32(rt + 0x20 + 0x04, 0x0000_0040);    // IMOD (~16 us)
    w32(rt + 0x20, 0x3);                   // IMAN: clear IP | set IE

    let ctrl = Arc::new(Xhci {
        pci: pci.clone(),
        bus,
        max_ports,
        started_ns: AtomicU64::new(0),
        inner: SpinLock::new(XhciInner {
            cap, op, rt, db, max_slots, max_ports, ctx_size,
            cmd_ring, ev_pa, ev_va, ev_deq: 0, ev_cycle: 1,
            dcbaa_va,
            slots: Vec::new(),
            cmd_res: CmdResult { done: false, cc: 0, slot: 0 },
            cmd_trb: 0,
            sync_wait: None,
            sync_td: Vec::new(),
            sync_res: XferResult { done: false, cc: 0, residual: 0, trb: 0 },
            intr_eps: Vec::new(),
            async_eps: Vec::new(),
            slot_gen: alloc::vec![0; 256],
        }),
        cmd_lock: crate::sync::SleepMutex::new(()),
        pending_ports: SpinLock::new(Vec::new()),
        wq: WaitQueue::new(),
        irq_count: AtomicU64::new(0),
        use_irqs: AtomicBool::new(false),
        polled: AtomicBool::new(false),
    });

    // Claim MSI-X (preferred on qemu-xhci) or MSI (Intel Z690) BEFORE starting RUN|INTE so the very
    // first interrupt is always serviced and clears IMAN.IP / USBSTS.EINT!
    // The vector is reserved first, and its handler gets the controller only once MSI-X or MSI is set up on it,
    // with a reference of its own that is never given back (a handler may still run after the vector is freed).
    let mut irq_kind = "poll";
    let mut irq_vec = 0u8;
    if let Some(vec) = crate::irq::reserve_msi() {
        if pci.enable_msix(&[vec]) {
            irq_kind = "msi-x";
            irq_vec = vec;
        } else if pci.enable_msi(vec) {
            irq_kind = "msi";
            irq_vec = vec;
        } else {
            crate::irq::free_msi(vec);
        }
    }
    if irq_vec != 0 { crate::irq::set_msi_ctx(irq_vec, xhci_irq, Arc::into_raw(ctrl.clone()) as usize); }

    ctrl.polled.store(irq_vec == 0, Ordering::Relaxed);

    // Start controller: RUN (bit 0) | INTE (bit 2, with a vector to interrupt on)
    w32(op, (1 << 0) | if irq_vec != 0 { 1 << 2 } else { 0 });
    let dl = time::now() + 100_000_000;
    while r32(op + 0x04) & 1 != 0 && time::now() < dl { delay_us(100); }
    if r32(op + 0x04) & 1 != 0 {
        crate::println!("xhci: {} not used: it did not start (usbsts={:#x})", pci.name(), r32(op + 0x04));
        pci.w16(4, pci.r16(4) & !0x4); // no more DMA, and so no MSI either
        if irq_vec != 0 {
            pci.disable_msix();
            pci.disable_msi();
            crate::irq::free_msi(irq_vec);
        }
        // Pages that the controller may still hold on to are not given back.
        if !reset(op) {
            crate::println!("xhci: {} not reset: its {} pages are kept", pci.name(), mem.0.len());
            mem.keep();
        }
        return None;
    }
    ctrl.started_ns.store(time::now(), Ordering::Release);
    mem.keep();

    crate::println!(
        "xhci: {} {:04x}:{:04x} v{}.{:02x} ({} ports, {} slots, csz={}, {} vec {})",
        pci.name(), pci.vendor, pci.device, hci_ver >> 8, hci_ver & 0xff,
        max_ports, max_slots, ctx_size, irq_kind, irq_vec
    );
    Some(ctrl)
}
