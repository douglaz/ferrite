//! `SleepMutex::state`: bit 0 is set while the lock is held, bits 1..32 hold the number whose turn it is and
//! bits 32..63 the next number to give out. Both numbers wrap at 2^31; they are equal when nobody waits.

pub const HELD: u64 = 1;
pub const MASK: u64 = 0x7fff_ffff;
#[inline] pub const fn turn(s: u64) -> u64 { (s >> 1) & MASK }
#[inline] pub const fn next(s: u64) -> u64 { (s >> 32) & MASK }
#[inline] pub const fn held(s: u64) -> bool { s & HELD != 0 }
#[inline] pub const fn queued(s: u64) -> bool { turn(s) != next(s) }
#[inline] pub const fn pack(held: bool, turn: u64, next: u64) -> u64 {
    (next & MASK) << 32 | (turn & MASK) << 1 | held as u64
}
/// Free with nobody waiting: held.
#[inline] pub const fn try_take(s: u64) -> Option<u64> {
    if held(s) || queued(s) { None } else { Some(s | HELD) }
}
/// A number from the queue.
#[inline] pub const fn take_number(s: u64) -> u64 { pack(held(s), turn(s), next(s) + 1) }
/// Free and `mine`'s turn: held, with the turn passed on to the number after it.
#[inline] pub const fn take_turn(s: u64, mine: u64) -> Option<u64> {
    if held(s) || turn(s) != mine { None } else { Some(pack(true, mine + 1, next(s))) }
}
/// Free: held, for a caller that does not queue.
#[inline] pub const fn take_any(s: u64) -> Option<u64> {
    if held(s) { None } else { Some(s | HELD) }
}
