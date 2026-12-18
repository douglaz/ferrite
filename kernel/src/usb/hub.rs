//! External USB 2.0 & 3.x Hub class driver (class 0x09) with Interrupt IN hotplug.
use alloc::collections::{BTreeMap, VecDeque};
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use crate::errno::*;
use crate::fs::Inode;
use crate::sync::SpinLock;
use super::xhci::{Xhci, EP_INTR_IN};

struct HubState {
    root_port: u8,
    route_string: u32,
    depth: u8,
    speed: u8,
    parent_hub_slot: u8,
    parent_port: u8,
    sys_name: String,
    nports: u8,
    /// Downstream hub port (1..=nports) -> (child_slot, child_sys_name, child_devnum).
    child_slots: BTreeMap<u8, (u8, String, u8)>,
}

/// By (bus, slot), as is the queue.
static HUBS: SpinLock<BTreeMap<(u8, u8), HubState>> = SpinLock::new(BTreeMap::new());
static HUB_Q: SpinLock<VecDeque<(u8, u8)>> = SpinLock::new(VecDeque::new());

/// IRQ-safe Interrupt IN status-change callback for external USB hubs.
fn on_status_change(bus: u8, hub_slot: u8, _dci: u8, _data: &[u8]) {
    {
        let mut q = HUB_Q.lock();
        if !q.contains(&(bus, hub_slot)) {
            q.push_back((bus, hub_slot));
        }
    }
    super::wake_worker();
}

/// Pop the next hub (bus, slot) with a pending downstream port status change.
pub fn pop_pending() -> Option<(u8, u8)> {
    HUB_Q.lock().pop_front()
}

/// Remove a hub from the registry and return its downstream children for recursive teardown.
pub fn take_children(bus: u8, hub_slot: u8) -> Vec<(u8, String, u8)> {
    HUBS.lock()
        .remove(&(bus, hub_slot))
        .map(|h| h.child_slots.into_values().collect())
        .unwrap_or_default()
}

fn clear_port_changes(ctrl: &Arc<Xhci>, hub_slot: u8, hub_speed: u8, hp: u8, change: u16) {
    const USB2_CHANGES: [(u16, u8); 5] = [
        (1 << 0, 16), // C_PORT_CONNECTION
        (1 << 1, 17), // C_PORT_ENABLE
        (1 << 2, 18), // C_PORT_SUSPEND
        (1 << 3, 19), // C_PORT_OVER_CURRENT
        (1 << 4, 20), // C_PORT_RESET
    ];
    for &(mask, feat) in &USB2_CHANGES {
        if change & mask != 0 {
            let clr = [0x23, 0x01, feat, 0, hp, 0, 0, 0];
            let _ = ctrl.control_xfer(hub_slot, clr, false, &mut []);
        }
    }
    if hub_speed >= 4 {
        const USB3_CHANGES: [(u16, u8); 3] = [
            (1 << 5, 29), // C_BH_PORT_RESET
            (1 << 6, 25), // C_PORT_LINK_STATE
            (1 << 7, 27), // C_PORT_CONFIG_ERROR
        ];
        for &(mask, feat) in &USB3_CHANGES {
            if change & mask != 0 {
                let clr = [0x23, 0x01, feat, 0, hp, 0, 0, 0];
                let _ = ctrl.control_xfer(hub_slot, clr, false, &mut []);
            }
        }
    }
}

fn reset_downstream_port(ctrl: &Arc<Xhci>, hub_slot: u8, hub_speed: u8, hp: u8, force_reset: bool) -> Option<u8> {
    let get_st = [0xA3, 0x00, 0, 0, hp, 0, 4, 0];
    let mut st = [0u8; 4];
    if ctrl.control_xfer(hub_slot, get_st, true, &mut st).is_err() { return None }
    let status = u16::from_le_bytes([st[0], st[1]]);
    let change = u16::from_le_bytes([st[2], st[3]]);
    if change != 0 {
        clear_port_changes(ctrl, hub_slot, hub_speed, hp, change);
    }
    if status & 1 == 0 { return None } // PORT_CONNECTION == 0
    if (status & 2 == 0) || hub_speed < 4 || force_reset {
        let rst = [0x23, 0x03, 4, 0, hp, 0, 0, 0]; // SET_FEATURE(PORT_RESET)
        if ctrl.control_xfer(hub_slot, rst, false, &mut []).is_err() { return None }
        // A hub may take longer than the 10 to 20 ms the standard gives it: up to 500 ms.
        for _ in 0..25 {
            ctrl.sleep_ms(20);
            if ctrl.control_xfer(hub_slot, get_st, true, &mut st).is_err() { return None }
            // C_PORT_RESET set, or PORT_ENABLE with PORT_RESET over
            if st[2] & (1 << 4) != 0 || st[0] & 0x12 == 0x02 { break }
        }
        let clr = [0x23, 0x01, 20, 0, hp, 0, 0, 0]; // CLEAR_FEATURE(C_PORT_RESET)
        let _ = ctrl.control_xfer(hub_slot, clr, false, &mut []);
        if ctrl.control_xfer(hub_slot, get_st, true, &mut st).is_err() { return None }
        let ch2 = u16::from_le_bytes([st[2], st[3]]);
        if ch2 != 0 {
            clear_port_changes(ctrl, hub_slot, hub_speed, hp, ch2);
        }
    }
    ctrl.sleep_ms(20);
    let status2 = u16::from_le_bytes([st[0], st[1]]);
    if status2 & 1 == 0 || status2 & 2 == 0 { return None }
    let child_speed = if hub_speed >= 4 {
        4 // SuperSpeed
    } else if status2 & (1 << 9) != 0 {
        2 // Low-Speed
    } else if status2 & (1 << 10) != 0 {
        3 // High-Speed
    } else {
        1 // Full-Speed
    };
    Some(child_speed)
}

fn find_intr_in_ep(cfg_buf: &[u8]) -> Option<(u8, u16, u8)> {
    let mut pos = 0usize;
    while pos + 2 <= cfg_buf.len() {
        let dlen = cfg_buf[pos] as usize;
        let dtype = cfg_buf[pos + 1];
        if dlen < 2 || pos + dlen > cfg_buf.len() { break }
        if dtype == 5 && dlen >= 7 {
            let ep_addr = cfg_buf[pos + 2];
            let attrs = cfg_buf[pos + 3] & 0x3;
            let mps = u16::from_le_bytes([cfg_buf[pos + 4], cfg_buf[pos + 5]]) & 0x7ff;
            let interval = cfg_buf[pos + 6];
            if attrs == 3 && (ep_addr & 0x80) != 0 {
                return Some((ep_addr, mps, interval));
            }
        }
        pos += dlen;
    }
    None
}

/// Configure an external USB hub, enumerate its initially connected downstream ports,
/// and arm its Interrupt IN endpoint for live downstream hotplug.
#[allow(clippy::too_many_arguments)]
pub fn attach(
    ctrl: &Arc<Xhci>,
    sysfs_dirs: &KResult<(Arc<dyn Inode>, Arc<dyn Inode>)>,
    slot: u8,
    root_port: u8,
    route_string: u32,
    depth: u8,
    speed: u8,
    parent_hub_slot: u8,
    parent_port: u8,
    sys_name: &str,
    cfg_buf: &[u8],
    next_devnum: &mut u8,
) {
    let hub_intr = find_intr_in_ep(cfg_buf);
    let mut hub_desc = [0u8; 16];
    let desc_type: u8 = if speed >= 4 { 0x2A } else { 0x29 }; // SS Hub vs USB2 Hub
    let get_hub = [0xA0, 0x06, 0x00, desc_type, 0x00, 0x00, 16, 0x00];
    if ctrl.control_xfer(slot, get_hub, true, &mut hub_desc).is_err() || hub_desc[2] == 0 {
        return;
    }
    let nports = hub_desc[2].min(15);
    let pwr_ms = ((hub_desc[5] as u64) * 2).clamp(20, 200);
    if speed >= 4 {
        let set_depth = [0x20, 0x0C, depth, 0x00, 0x00, 0x00, 0x00, 0x00]; // SET_HUB_DEPTH
        let _ = ctrl.control_xfer(slot, set_depth, false, &mut []);
    }
    if !ctrl.configure_hub(slot, nports, speed) {
        return;
    }
    for hp in 1..=nports {
        let pwr = [0x23, 0x03, 8, 0, hp, 0, 0, 0]; // SET_FEATURE(PORT_POWER)
        let _ = ctrl.control_xfer(slot, pwr, false, &mut []);
    }
    // Wait power-on-to-power-good plus USB 2.0 connect-debounce (150 ms)
    // so slow-booting USB peripherals behind hubs finish pulling up D+.
    ctrl.sleep_ms(pwr_ms + 150);

    let mut child_slots = BTreeMap::new();
    for hp in 1..=nports {
        let mut st = [0u8; 4];
        if ctrl.control_xfer(slot, [0xA3, 0x00, 0, 0, hp, 0, 4, 0], true, &mut st).is_err() || st[0] & 1 == 0 {
            continue; // nothing connected
        }
        let child_route = route_string | ((hp as u32 & 0xf) << (depth * 4));
        // xHCI 1.2 §6.2.2: TT Hub Slot/Port for a LS/FS downstream device MUST be
        // the nearest upstream High-Speed hub (including nested HS hubs like 1-8 -> 1-8.2).
        let (tt_slot, tt_port) = if speed == 3 { (slot, hp) } else { (parent_hub_slot, parent_port) };
        let child_name = format!("{}.{}", sys_name, hp);
        for attempt in 0..3u8 {
            ctrl.sleep_ms(200 * attempt as u64);
            let Some(child_speed) = reset_downstream_port(ctrl, slot, speed, hp, attempt > 0) else { continue };
            if let Some((cslot, cdevnum)) = super::enumerate_device(
                ctrl, sysfs_dirs, root_port, child_route, depth + 1,
                child_speed, tt_slot, tt_port, child_name.clone(), next_devnum,
            ) {
                child_slots.insert(hp, (cslot, child_name, cdevnum));
                break;
            }
        }
    }

    HUBS.lock().insert((ctrl.bus, slot), HubState {
        root_port,
        route_string,
        depth,
        speed,
        parent_hub_slot,
        parent_port,
        sys_name: String::from(sys_name),
        nports,
        child_slots,
    });

    if let Some((ep_addr, mps, interval)) = hub_intr {
        let dci = (ep_addr & 0x0f) * 2 + 1;
        if ctrl.configure_endpoint(slot, dci, EP_INTR_IN, mps.max(1), interval.max(1), speed) {
            let _ = ctrl.start_intr_in(slot, dci, mps.clamp(1, 8), on_status_change);
        }
    }
}

/// Service downstream port status changes on the hub in `hub_slot` of controller `bus` (invoked on `usb_worker`).
pub fn handle_change(bus: u8, hub_slot: u8) {
    let Some((ctrl, sysfs_pair)) = super::host_context(bus) else { return };
    let (root_port, route_string, depth, hub_speed, parent_hub_slot, parent_port, hub_sys_name, nports) = {
        let hubs = HUBS.lock();
        let Some(h) = hubs.get(&(bus, hub_slot)) else { return };
        (h.root_port, h.route_string, h.depth, h.speed, h.parent_hub_slot, h.parent_port, h.sys_name.clone(), h.nports)
    };

    for hp in 1..=nports {
        let get_st = [0xA3, 0x00, 0, 0, hp, 0, 4, 0];
        let mut st = [0u8; 4];
        if ctrl.control_xfer(hub_slot, get_st, true, &mut st).is_err() {
            return; // Hub itself is no longer responding (likely unplugged)
        }
        let status = u16::from_le_bytes([st[0], st[1]]);
        let change = u16::from_le_bytes([st[2], st[3]]);
        if change != 0 {
            clear_port_changes(&ctrl, hub_slot, hub_speed, hp, change);
        }
        let connected = (status & 1) != 0;
        let enabled = (status & 2) != 0;
        let c_conn = (change & 1) != 0;
        let already = HUBS.lock()
            .get(&(bus, hub_slot))
            .map(|h| h.child_slots.contains_key(&hp))
            .unwrap_or(false);

        if !connected || (already && (c_conn || !enabled)) {
            let removed = HUBS.lock().get_mut(&(bus, hub_slot)).and_then(|h| h.child_slots.remove(&hp));
            if let Some((cslot, cname, cdevnum)) = removed {
                super::teardown_slot(&ctrl, &sysfs_pair, cslot, &cname, cdevnum);
                crate::println!("usb: hub {} port {} hotplug disconnect (slot {}, {})", hub_sys_name, hp, cslot, cname);
            }
            if ctrl.control_xfer(hub_slot, get_st, true, &mut st).is_err() { return }
            let st_now = u16::from_le_bytes([st[0], st[1]]);
            let ch_now = u16::from_le_bytes([st[2], st[3]]);
            if ch_now != 0 {
                clear_port_changes(&ctrl, hub_slot, hub_speed, hp, ch_now);
            }
            if (st_now & 1) == 0 {
                continue;
            }
        } else if already || !connected {
            continue;
        }

        // Newly connected downstream device: debounce 150 ms then reset + enumerate (up to 3 attempts)
        ctrl.sleep_ms(150);
        for attempt in 0..3u8 {
            if attempt > 0 {
                ctrl.sleep_ms(200 * attempt as u64);
            }
            let Some(child_speed) = reset_downstream_port(&ctrl, hub_slot, hub_speed, hp, attempt > 0) else {
                continue;
            };
            let child_route = route_string | ((hp as u32 & 0xf) << (depth * 4));
            let (tt_slot, tt_port) = if hub_speed == 3 { (hub_slot, hp) } else { (parent_hub_slot, parent_port) };
            let child_name = format!("{}.{}", hub_sys_name, hp);
            let Some(mut next_devnum) = super::peek_next_devnum(bus) else { return };
            let sys_res = sysfs_pair.clone().ok_or(ENOENT);
            if let Some((cslot, cdevnum)) = super::enumerate_device(
                &ctrl, &sys_res, root_port, child_route, depth + 1,
                child_speed, tt_slot, tt_port, child_name.clone(), &mut next_devnum,
            ) {
                super::store_next_devnum(bus, next_devnum);
                if let Some(h) = HUBS.lock().get_mut(&(bus, hub_slot)) {
                    h.child_slots.insert(hp, (cslot, child_name.clone(), cdevnum));
                }
                crate::println!(
                    "usb: hub {} port {} hotplug attach (slot {}, dev {}, {})",
                    hub_sys_name, hp, cslot, cdevnum, child_name
                );
                break;
            }
        }
    }
}
