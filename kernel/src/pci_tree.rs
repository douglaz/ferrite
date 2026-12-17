//! The way from a PCI function up to the root bus, from the bus numbers its bridges hold.
#![deny(unsafe_code)]
//!
//! Kept free of kernel/hardware dependencies, like `usb/hid_parse.rs`, so that
//! `scripts/verify-parsers.sh` tests this exact file on the host.
use alloc::{format, string::String, vec::Vec};

/// A function whose configuration header is a bridge's (type 1), whatever its class says.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bridge {
    /// The bus it is on, and the bus it says it is on (its Primary Bus Number).
    pub bus: u8,
    pub primary: u8,
    /// The buses it claims: `sec` right behind it, up to `sub`.
    pub sec: u8,
    pub sub: u8,
    pub class: u32,
}

impl Bridge {
    fn holds(&self, bus: u8) -> bool { (self.sec..=self.sub).contains(&bus) }
    /// Its range and `o`'s share a bus (one the wrong way round claims what lies between).
    fn meets(&self, o: &Bridge) -> bool {
        self.sec.max(self.sub) >= o.sec.min(o.sub) && o.sec.max(o.sub) >= self.sec.min(self.sub)
    }
    /// What is wrong with it on its own: a PCI bridge knows the bus it is on, and leads to higher ones.
    fn fault(&self) -> Option<String> {
        let (bus, sec, sub) = (self.bus, self.sec, self.sub);
        if self.class >> 8 != 0x0604 { return Some(format!("bus {:02x} is behind class {:06x}, not a PCI bridge", sec, self.class)) }
        if self.primary != bus { return Some(format!("the bridge to bus {:02x} is on bus {:02x} and says {:02x}", sec, bus, self.primary)) }
        if bus >= sec || sec > sub { return Some(format!("the bridge to bus {:02x} is on bus {:02x} and claims {:02x}-{:02x}", sec, bus, sec, sub)) }
        None
    }
}

/// The bridge that leads to `bus`, as an index into `bridges`: there must be exactly one.
fn parent(bus: u8, bridges: &[Bridge]) -> Result<usize, String> {
    let mut leading = (0..bridges.len()).filter(|&i| bridges[i].sec == bus);
    match (leading.next(), leading.next()) {
        (Some(i), None) => Ok(i),
        _ => Err(format!("not exactly one bridge leads to bus {:02x}", bus)),
    }
}

/// The bridges from `bus` up to the root bus `root`, nearest first, as indices into `bridges`; or what is wrong.
///
/// The buses behind the topmost of them must form a tree. Every function that claims one of those buses, or is on
/// one, must be a PCI bridge (class 0604) whose Primary Bus Number is the bus it is on. Exactly one bridge leads to
/// that bus, and it holds the whole range of this one. Two bridges on one bus share no bus. So each of them hangs
/// from the topmost one by a chain of such steps, and a range that only fits inside another by its numbers is refused.
pub fn way_up(mut bus: u8, root: u8, bridges: &[Bridge]) -> Result<Vec<usize>, String> {
    let mut up: Vec<usize> = Vec::new();
    while bus != root {
        let i = parent(bus, bridges)?;
        if let Some(why) = bridges[i].fault() { return Err(why) }
        up.push(i);
        bus = bridges[i].bus; // lower than before (`fault`), so this ends
    }
    let Some(&t) = up.last() else { return Ok(up) };
    let top = &bridges[t];
    let tree: Vec<usize> = (0..bridges.len()).filter(|&i| top.meets(&bridges[i]) || top.holds(bridges[i].bus)).collect();
    for (n, &i) in tree.iter().enumerate() {
        let b = &bridges[i];
        if let Some(why) = b.fault() { return Err(why) }
        if i != t {
            // a bridge on the root bus has nothing above it: it can only be in the way of `top`
            let p = if b.bus == root { top } else { &bridges[parent(b.bus, bridges)?] };
            if b.bus != p.sec || b.sub > p.sub { return Err(clash(b, p)) }
        }
        if let Some(&o) = tree[..n].iter().find(|&&o| bridges[o].bus == b.bus && bridges[o].meets(b)) { return Err(clash(b, &bridges[o])) }
    }
    Ok(up)
}

fn clash(a: &Bridge, b: &Bridge) -> String {
    format!("the bridge on bus {:02x} (it says {:02x}) claims buses {:02x}-{:02x}, against {:02x}-{:02x} of the one on bus {:02x}",
        a.bus, a.primary, a.sec, a.sub, b.sec, b.sub, b.bus)
}
