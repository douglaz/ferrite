//! SMP scheduler with per-CPU run queues, work-stealing, hybrid P/E-core ITMT
//! placement, `TIF_POLLING_NRFLAG` / `MWAIT` IPI-less idle wakeups, zero-atomic
//! UP fast path, EEVDF `RUN_TO_PARITY`, and tickless per-CPU preemption slices.
use alloc::collections::VecDeque;
use alloc::sync::Arc;
use core::arch::global_asm;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use crate::arch::{cpu, gdt, smp};
use crate::sync::{CachePadded, SpinLock};
use super::{State, Task, ON_CPU_OFF, ON_CPU_ON, ON_CPU_WAKE_PENDING};

pub const SLICE_NS: u64 = 4_000_000;
/// Linux CFS-style wakeup preemption granularity: avoid bouncing a streaming
/// sender off the CPU on every single write; ping-pong workloads still switch
/// immediately when the waker blocks.
pub const WAKEUP_GRAN_NS: u64 = 1_000_000;
/// Minimum runtime after a task is picked before ordinary wakeup preemption fires
/// (Linux EEVDF `RUN_TO_PARITY`); ping-pong wakers still switch immediately on block.
pub const MIN_RUN_NS: u64 = 750_000;
/// Interactive sleeper threshold: a `SCHED_OTHER` task that slept >= 2 ms
/// (compositor vblank, input event, UI frame callback) bypasses `MIN_RUN_NS`
/// to preempt continuous batch burners immediately without hurting throughput.
pub const INTERACTIVE_SLEEP_NS: u64 = 2_000_000;
/// Scheduling policy constants (Linux `<uapi/linux/sched.h>`).
pub const SCHED_OTHER: u8 = 0;
pub const SCHED_FIFO: u8 = 1;
pub const SCHED_RR: u8 = 2;
pub const SCHED_BATCH: u8 = 3;
pub const SCHED_IDLE: u8 = 5;
pub const SCHED_RESET_ON_FORK: u32 = 0x4000_0000;
/// RT safety bandwidth throttle (95 ms max continuous RT runtime per 100 ms window,
/// matching Linux `sched_rt_runtime_us = 950000 / 1000000`) so a buggy RT spin loop
/// can never hard-lock a CPU.
pub const RT_PERIOD_NS: u64 = 100_000_000;
pub const RT_RUNTIME_LIMIT_NS: u64 = 95_000_000;

/// Standard Linux CFS `sched_prio_to_weight[40]` for `nice` `-20..=+19` (~1.25x per level).
const PRIO_TO_WEIGHT: [u32; 40] = [
    /* -20 */ 88761, 71755, 56483, 46273, 36291,
    /* -15 */ 29154, 23254, 18705, 14949, 11916,
    /* -10 */  9548,  7620,  6100,  4904,  3906,
    /*  -5 */  3121,  2501,  1991,  1586,  1277,
    /*   0 */  1024,   820,   655,   526,   423,
    /*   5 */   335,   272,   215,   172,   137,
    /*  10 */   110,    87,    70,    56,    45,
    /*  15 */    36,    29,    23,    18,    15,
];

/// Scale physical runtime `dt` by CFS `nice` weight (`nice == 0` is zero-cost).
#[inline(always)]
fn scale_vruntime_delta(dt: u64, nice: i32) -> u64 {
    if nice == 0 || dt == 0 { return dt }
    let w = PRIO_TO_WEIGHT[(nice.clamp(-20, 19) + 20) as usize] as u128;
    ((dt as u128 * 1024) / w).max(1) as u64
}

#[inline]
fn slice_deadline_for(t: &Task, now_ns: u64, more: bool) -> u64 {
    if t.active_rt_prio(now_ns) > 0 {
        let pstart = t.rt_period_start.load(Ordering::Relaxed);
        let used = if pstart != 0 && now_ns.saturating_sub(pstart) < RT_PERIOD_NS {
            t.rt_runtime_ns.load(Ordering::Relaxed)
        } else {
            0
        };
        let rem_rt = RT_RUNTIME_LIMIT_NS.saturating_sub(used).max(SLICE_NS);
        if t.sched_policy.load(Ordering::Relaxed) == SCHED_RR && more {
            now_ns + SLICE_NS.min(rem_rt)
        } else {
            now_ns + rem_rt
        }
    } else if more {
        now_ns + SLICE_NS
    } else {
        u64::MAX
    }
}

/// Unified scheduler tier rank:
/// - `0`: `SCHED_IDLE`
/// - `1`: `SCHED_OTHER` / `SCHED_BATCH` (and temporarily throttled RT)
/// - `3..=101`: active `SCHED_FIFO` / `SCHED_RR` (`2 + rt_prio`)
#[inline(always)]
fn task_class_rank(t: &Task, now_ns: u64) -> u8 {
    let rt = t.active_rt_prio(now_ns);
    if rt > 0 {
        2 + rt
    } else if t.is_idle_policy() {
        0
    } else {
        1
    }
}
/// Adaptive guest `cpuidle-haltpoll` parameters (Linux `haltpoll` governor):
/// grow up to 200 us on UP (50 us on SMP) during rapid IRQ/RX/futex wakeups
/// to avoid KVM `HLT` + APIC ICR VM-exits, and decay to 0 when genuinely idle.
const HALT_POLL_START_UP_NS: u64 = 10_000;
const HALT_POLL_MAX_UP_NS: u64 = 200_000;
const HALT_POLL_START_SMP_NS: u64 = 4_000;
const HALT_POLL_MAX_SMP_NS: u64 = 50_000;

struct RunQueue {
    q: VecDeque<Arc<Task>>,
    min_vruntime: u64,
}
static RQS: [CachePadded<SpinLock<RunQueue>>; smp::MAX_CPUS] =
    [const { CachePadded::new(SpinLock::new(RunQueue { q: VecDeque::new(), min_vruntime: 0 })) }; smp::MAX_CPUS];
/// Bitmask of CPUs whose local run queue currently has >= 1 runnable task.
static RQ_NONEMPTY: AtomicU64 = AtomicU64::new(0);
/// Lock-free per-CPU queued task counts (strictly synced under `RQS[c]`).
static RQ_LEN: [AtomicU32; smp::MAX_CPUS] = [const { AtomicU32::new(0) }; smp::MAX_CPUS];
/// Lock-free mirror of each CPU's monotonic `RunQueue::min_vruntime`.
static RQ_MIN_VR: [AtomicU64; smp::MAX_CPUS] = [const { AtomicU64::new(0) }; smp::MAX_CPUS];
/// Bitmask of E-cores currently running a P-core-allowed task (for ITMT misfit pull).
static E_MIGRABLE: AtomicU64 = AtomicU64::new(0);
/// Bitmask of CPUs currently idle (polling or halted) in `idle_loop()`.
static IDLE_CPUS: AtomicU64 = AtomicU64::new(0);
/// Bitmask of idle CPUs actively polling `PerCpu::need_resched` (or in `MWAIT`):
/// wakers write `need_resched = true` and skip the expensive APIC ICR IPI!
static POLLING_CPUS: AtomicU64 = AtomicU64::new(0);

#[inline(always)]
pub fn is_fpu_owner(t: &Task) -> bool {
    core::ptr::eq(gdt::percpu().fpu_owner as *const Task, t as *const Task)
}
#[inline(always)]
pub fn is_base_owner(t: &Task) -> bool {
    core::ptr::eq(gdt::percpu().base_owner as *const Task, t as *const Task)
}
#[inline(always)]
pub fn set_base_owner_noirq(t: &Task) {
    gdt::percpu().base_owner = t as *const Task as u64;
}

/// Disassociate a dying task from live CPU FPU/FS/GS ownership before drop.
pub fn release_cpu_state(t: &Task) {
    let irq = cpu::irq_save();
    let pc = gdt::percpu();
    let p = t as *const Task as u64;
    if pc.fpu_owner == p { pc.fpu_owner = 0; }
    if pc.base_owner == p { pc.base_owner = 0; }
    cpu::irq_restore(irq);
}

/// Deferred FPU restore on return to user mode (IRQs must be disabled).
pub fn load_fpu_noirq(t: &Task) {
    let pc = gdt::percpu();
    let tp = t as *const Task;
    unsafe {
        let owner = pc.fpu_owner as *const Task;
        if !core::ptr::eq(owner, tp) {
            if !owner.is_null() {
                core::arch::asm!("xsaveopt64 [{}]", in(reg) (*owner).fpu_ptr(), in("eax") super::XCR0 as u32, in("edx") 0u32, options(nostack));
            }
            core::arch::asm!("xrstor64 [{}]", in(reg) t.fpu_ptr(), in("eax") super::XCR0 as u32, in("edx") 0u32, options(nostack));
            pc.fpu_owner = tp as u64;
        }
    }
    t.clear_need_fpu();
}

#[cold]
#[inline(never)]
unsafe fn evict_and_claim_fpu(t: &Task, src: *const super::FpuArea) {
    let irq = cpu::irq_save();
    let pc = gdt::percpu();
    let tp = t as *const Task;
    unsafe {
        let owner = pc.fpu_owner as *const Task;
        if !core::ptr::eq(owner, tp) && !owner.is_null() {
            core::arch::asm!("xsaveopt64 [{}]", in(reg) (*owner).fpu_ptr(), in("eax") super::XCR0 as u32, in("edx") 0u32, options(nostack));
        }
        core::arch::asm!("xrstor64 [{}]", in(reg) src, in("eax") super::XCR0 as u32, in("edx") 0u32, options(nostack));
        pc.fpu_owner = tp as u64;
    }
    if t.need_fpu_load() { t.clear_need_fpu(); }
    cpu::irq_restore(irq);
}

/// Load `src` into live FPU registers and make `t` the FPU owner (saving the
/// previous owner first if another task owned the FPU).
#[inline(always)]
pub fn claim_fpu_from(t: &Task, src: *const super::FpuArea) {
    let irq = cpu::irq_save();
    let pc = gdt::percpu();
    let tp = t as *const Task;
    unsafe {
        let owner = pc.fpu_owner as *const Task;
        if !core::ptr::eq(owner, tp) && !owner.is_null() {
            cpu::irq_restore(irq);
            evict_and_claim_fpu(t, src);
            return;
        }
        core::arch::asm!("xrstor64 [{}]", in(reg) src, in("eax") super::XCR0 as u32, in("edx") 0u32, options(nostack));
        pc.fpu_owner = tp as u64;
        if t.need_fpu_load() { t.clear_need_fpu(); }
    }
    cpu::irq_restore(irq);
}

/// Switch user FS_BASE/GS_BASE to `next` (IRQs disabled, `next != idle`).
/// Skips all work on `A -> IDLE -> A` (UP), and skips `swapgs; wrgsbase; swapgs`
/// whenever `next.gs_base == live_gs` (true for ~99.99% of Linux tasks).
#[inline]
fn switch_bases_noirq(next: &Task) {
    let pc = gdt::percpu();
    let np = next as *const Task;
    unsafe {
        let owner = pc.base_owner as *const Task;
        if core::ptr::eq(owner, np) { return }
        let (next_fs, next_gs) = (next.fs_base.load(Ordering::Relaxed), next.gs_base.load(Ordering::Relaxed));
        if !owner.is_null() {
            let (live_fs, live_gs): (u64, u64);
            core::arch::asm!("rdfsbase {f}", "swapgs", "rdgsbase {g}", "swapgs", f = out(reg) live_fs, g = out(reg) live_gs, options(nostack, nomem));
            (*owner).fs_base.store(live_fs, Ordering::Relaxed);
            (*owner).gs_base.store(live_gs, Ordering::Relaxed);
            if next_fs != live_fs {
                core::arch::asm!("wrfsbase {f}", f = in(reg) next_fs, options(nostack, nomem));
            }
            if next_gs != live_gs {
                core::arch::asm!("swapgs", "wrgsbase {g}", "swapgs", g = in(reg) next_gs, options(nostack, nomem));
            }
        } else {
            core::arch::asm!("wrfsbase {f}", "swapgs", "wrgsbase {g}", "swapgs", f = in(reg) next_fs, g = in(reg) next_gs, options(nostack, nomem));
        }
        pc.base_owner = np as u64;
    }
}

#[inline(always)] pub fn set_need_resched() { gdt::percpu().need_resched.store(true, Ordering::Relaxed); }
#[inline(always)] pub fn need_resched() -> bool { gdt::need_resched() }
#[inline(always)] pub fn min_vruntime() -> u64 {
    let c = (gdt::cpu_id_safe() as usize).min(smp::MAX_CPUS - 1);
    RQ_MIN_VR[c].load(Ordering::Relaxed)
}

/// Wake remote CPU `target`: sets `target`'s `PerCpu::need_resched` first (wakes
/// `POLLING_CPUS` / `MWAIT` CPUs in ~20 ns with ZERO IPI), falling back to an
/// x2APIC `RESCHED_VEC` IPI only if `target` is not actively polling (Dekker).
#[inline]
fn kick_cpu(target: usize) {
    let tbit = 1u64 << target;
    unsafe { (*smp::percpu_of(target)).need_resched.store(true, Ordering::SeqCst); }
    if (POLLING_CPUS.load(Ordering::SeqCst) & tbit) == 0 {
        crate::irq::send_ipi(smp::apic_id_of(target), crate::irq::RESCHED_VEC);
    }
}

/// Choose target CPU for a waking, newly forked, or migrated task in Intel ITMT order:
/// 1) cache-warm `last_cpu` if idle and P-core (or uniform);
/// 2) any idle P-core (on hybrid P/E CPUs);
/// 3) any idle allowed CPU (E-core or uniform);
/// 4) when all allowed CPUs are busy: least-loaded allowed CPU (min `RQ_LEN`,
///    breaking ties toward P-cores, then cache-warm/local or spread for forks).
#[inline]
fn pick_target_cpu(t: &Task, my_cpu: usize, is_new: bool, prefer_local: bool) -> (usize, bool) {
    let online = smp::online_mask();
    let aff = t.cpu_affinity.load(Ordering::Relaxed) & online;
    let aff = if aff == 0 { online } else { aff };
    let last = t.last_cpu.load(Ordering::Relaxed) as usize;
    let p_mask = smp::p_core_mask();
    let idle = IDLE_CPUS.load(Ordering::Acquire) & aff;
    if idle != 0 {
        let idle_p = idle & p_mask;
        let pool = if idle_p != 0 { idle_p } else { idle };
        let target = if !is_new && last < smp::MAX_CPUS && (pool & (1u64 << last)) != 0 {
            last
        } else if !is_new && (pool & (1u64 << my_cpu)) != 0 {
            my_cpu
        } else {
            pool.trailing_zeros() as usize
        };
        IDLE_CPUS.fetch_and(!(1u64 << target), Ordering::AcqRel);
        return (target, true);
    }
    // All allowed CPUs are busy: pick the least-loaded RQ (preferring P-cores on ties).
    let mut m = aff;
    let mut best_cpu = aff.trailing_zeros() as usize;
    let mut best_key = (u32::MAX, u8::MAX, u8::MAX);
    while m != 0 {
        let c = m.trailing_zeros() as usize;
        m &= m - 1;
        let qlen = RQ_LEN[c].load(Ordering::Relaxed);
        let is_e = if p_mask != 0 && (p_mask & (1u64 << c)) == 0 { 1u8 } else { 0u8 };
        let tie = if is_new {
            if c != my_cpu { 0u8 } else { 1u8 }
        } else if prefer_local {
            if c == my_cpu { 0u8 } else if c == last { 1u8 } else { 2u8 }
        } else if c == last {
            0u8
        } else if c == my_cpu {
            1u8
        } else {
            2u8
        };
        let key = (qlen, is_e, tie);
        if key < best_key {
            best_key = key;
            best_cpu = c;
            if key == (0, 0, 0) { break }
        }
    }
    (best_cpu, false)
}

/// Compute and store `t.vruntime` normalized to `rq.min_vruntime`.
#[inline]
fn place_on_rq(rq: &RunQueue, t: &Task, is_new: bool, is_wake: bool, now_ns: u64) -> u64 {
    let vr = if is_new {
        rq.min_vruntime
    } else if is_wake {
        let sleep_ns = now_ns.saturating_sub(t.last_sched_in.load(Ordering::Relaxed));
        let base_lag = t.vlag.load(Ordering::Relaxed).max(0) as u64;
        let credit = base_lag.saturating_add(sleep_ns / 2).min(SLICE_NS);
        rq.min_vruntime.saturating_sub(credit)
    } else {
        let lag = t.vlag.load(Ordering::Relaxed);
        if lag >= 0 {
            rq.min_vruntime.saturating_sub(lag as u64)
        } else {
            rq.min_vruntime.saturating_add(lag.unsigned_abs())
        }
    };
    t.vruntime.store(vr, Ordering::Relaxed);
    vr
}

/// Push `t` onto `RQS[target]`, optionally normalizing `t.vruntime` to `target`'s
/// local `min_vruntime`, and update `RQ_LEN` + `RQ_NONEMPTY`. Returns `(len, vr)`.
#[inline]
fn rq_push_placed(target: usize, t: Arc<Task>, is_new: bool, is_wake: bool, rebase: bool, now_ns: u64) -> (usize, u64) {
    let mut rq = RQS[target].0.lock();
    let vr = if is_new || is_wake || rebase {
        place_on_rq(&rq, &t, is_new, is_wake, now_ns)
    } else {
        t.vruntime.load(Ordering::Relaxed)
    };
    rq.q.push_back(t);
    let len = rq.q.len();
    RQ_LEN[target].store(len as u32, Ordering::Relaxed);
    if len == 1 {
        RQ_NONEMPTY.fetch_or(1u64 << target, Ordering::Release);
    }
    (len, vr)
}

/// Pop highest-priority allowed task on `my_bit` from `rq`:
/// RT (`FIFO`/`RR`, highest `rt_prio`, FIFO tie-break) > `OTHER`/`BATCH` (min `vruntime`) > `IDLE`.
#[inline]
fn rq_pop_best(rq: &mut RunQueue, my_bit: u64, now_ns: u64) -> Option<Arc<Task>> {
    if rq.q.is_empty() { return None }
    if rq.q.len() == 1 {
        return if (rq.q[0].cpu_affinity.load(Ordering::Relaxed) & my_bit) != 0 {
            rq.q.pop_front()
        } else {
            None
        };
    }
    let mut best_idx: Option<usize> = None;
    let mut best_rank: u8 = 0;
    let mut best_vr = u64::MAX;
    for (i, t) in rq.q.iter().enumerate() {
        if (t.cpu_affinity.load(Ordering::Relaxed) & my_bit) == 0 { continue }
        let rank = task_class_rank(t, now_ns);
        let vr = t.vruntime.load(Ordering::Relaxed);
        let better = match best_idx {
            None => true,
            Some(_) => {
                if rank != best_rank {
                    rank > best_rank
                } else if rank >= 3 {
                    false // FIFO order for equal-priority RT tasks
                } else {
                    vr < best_vr
                }
            }
        };
        if better {
            best_rank = rank;
            best_vr = vr;
            best_idx = Some(i);
        }
    }
    best_idx.and_then(|i| rq.q.remove(i))
}

/// Non-blocking work-stealing from busy peer CPUs (uses `try_lock`, zero deadlock).
#[inline]
fn try_steal(my_cpu: usize) -> Option<Arc<Task>> {
    let ncpus = smp::online_cpus() as usize;
    if ncpus <= 1 { return None }
    let my_bit = 1u64 << my_cpu;
    let mask = RQ_NONEMPTY.load(Ordering::Acquire) & !my_bit;
    if mask == 0 { return None }
    let now_ns = crate::time::now();
    for step in 1..ncpus {
        let v = (my_cpu + step) % ncpus;
        if (mask & (1u64 << v)) == 0 { continue }
        if let Some(mut vrq) = RQS[v].0.try_lock() {
            if let Some(t) = rq_pop_best(&mut vrq, my_bit, now_ns) {
                let src_mv = vrq.min_vruntime;
                let rem = vrq.q.len();
                RQ_LEN[v].store(rem as u32, Ordering::Relaxed);
                if rem == 0 {
                    RQ_NONEMPTY.fetch_and(!(1u64 << v), Ordering::Release);
                }
                let lag = (src_mv as i64)
                    .saturating_sub(t.vruntime.load(Ordering::Relaxed) as i64)
                    .clamp(-(SLICE_NS as i64), SLICE_NS as i64);
                t.vlag.store(lag, Ordering::Relaxed);
                drop(vrq);
                let dst_mv = RQ_MIN_VR[my_cpu].load(Ordering::Relaxed);
                let vr = if lag >= 0 {
                    dst_mv.saturating_sub(lag as u64)
                } else {
                    dst_mv.saturating_add(lag.unsigned_abs())
                };
                t.vruntime.store(vr, Ordering::Relaxed);
                return Some(t);
            }
        }
    }
    None
}

/// If `t` is currently running on another CPU, interrupt it with `KICK_VEC` so
/// it notices pending signals immediately instead of spinning until its slice ends.
#[inline]
pub fn kick_task_signal(t: &Task) {
    if smp::online_cpus() <= 1 { return }
    let cpu = t.running_cpu.load(Ordering::Acquire);
    if cpu >= 0 && cpu as u32 != gdt::cpu_id() {
        crate::irq::send_ipi(smp::apic_id_of(cpu as usize), crate::irq::KICK_VEC);
    }
}

global_asm!(r#"
.text
.global switch_stack
switch_stack:
    push %rbp
    push %rbx
    push %r12
    push %r13
    push %r14
    push %r15
    mov %rsp, (%rdi)
    mov %rsi, %rsp
    pop %r15
    pop %r14
    pop %r13
    pop %r12
    pop %rbx
    pop %rbp
    ret
.global task_entry
task_entry:
    mov %rsp, %rdi
    call finish_task_entry
    cli
    jmp trap_return
.global kthread_trampoline
kthread_trampoline:
    call finish_kthread_entry
    mov %rbx, %rdi
    jmp *%r12
"#, options(att_syntax));
unsafe extern "C" { fn switch_stack(save: *mut u64, next: u64); pub fn task_entry(); pub fn kthread_trampoline(); }

pub fn init_idle(idle: Arc<Task>) {
    unsafe {
        let pc = gdt::percpu();
        let p = Arc::into_raw(idle);
        pc.idle = p as u64;
        Arc::increment_strong_count(p);
        pc.current = p as u64;
    }
}

/// Create per-CPU idle tasks for all APs and release them into `idle_loop()`.
pub fn start_aps(
    idle_proc: Arc<super::process::Process>,
    idle_fs: Arc<SpinLock<super::FsCtx>>,
    kmm: Arc<crate::mm::vm::Mm>,
) {
    let n = smp::online_cpus() as usize;
    if n <= 1 { return }
    let empty_fdt = Arc::new(crate::sync::LazyBrRwLock::new(crate::fs::FdTable::new()));
    for cpu_id in 1..n {
        let ap_idle = Task::new(0, idle_proc.clone(), kmm.clone(), empty_fdt.clone(), idle_fs.clone());
        ap_idle.set_state(State::Running);
        let p = Arc::into_raw(ap_idle);
        unsafe {
            Arc::increment_strong_count(p);
            let pc = &mut *smp::percpu_of(cpu_id);
            pc.idle = p as u64;
            pc.current = p as u64;
        }
    }
    smp::release_aps();
}

/// Make a sleeping or new task runnable. Uses a zero-extra-atomic UP fast path
/// when `online_cpus() == 1`, and lock-free `cas_state` + `on_cpu` + per-CPU RQ
/// placement on SMP.
pub fn wake(t: &Arc<Task>) {
    let _s = crate::prof::span(crate::prof::P::Wake);
    if smp::online_cpus() <= 1 {
        let mut rq = RQS[0].0.lock();
        let s = t.state();
        if s != State::Sleeping && s != State::New { return }
        let cur = super::current();
        if core::ptr::eq(&**t, cur) {
            t.set_state(State::Running);
            return;
        }
        let pc = gdt::percpu();
        let cur_is_idle = core::ptr::eq(cur, pc.idle as *const Task);
        let now = crate::time::now();
        let cur_vr = if cur_is_idle {
            rq.min_vruntime
        } else {
            let dt = now.saturating_sub(cur.last_sched_in.load(Ordering::Relaxed));
            cur.vruntime.load(Ordering::Relaxed)
                .saturating_add(scale_vruntime_delta(dt, cur.proc.nice.load(Ordering::Relaxed)))
        };
        let sleep_ns = now.saturating_sub(t.last_sched_in.load(Ordering::Relaxed));
        let vr = if s == State::New {
            cur_vr.max(rq.min_vruntime)
        } else {
            place_on_rq(&rq, t, false, true, now)
        };
        t.vruntime.store(vr, Ordering::Relaxed);
        t.set_state(State::Runnable);
        rq.q.push_back(t.clone());
        let qlen = rq.q.len();
        RQ_LEN[0].store(qlen as u32, Ordering::Relaxed);
        let ran = now.saturating_sub(cur.last_sched_in.load(Ordering::Relaxed));
        let t_rank = task_class_rank(t, now);
        let cur_rank = if cur_is_idle { 0 } else { task_class_rank(cur, now) };
        let higher_prio = t_rank > cur_rank
            || (t_rank == 1 && cur_rank == 1 && t.proc.nice.load(Ordering::Relaxed) < cur.proc.nice.load(Ordering::Relaxed));
        let lower_prio = t_rank < cur_rank;
        let interactive_burst = s == State::Sleeping
            && t_rank == 1
            && cur_rank == 1
            && t.sched_policy.load(Ordering::Relaxed) == SCHED_OTHER
            && sleep_ns >= INTERACTIVE_SLEEP_NS
            && vr < cur_vr;
        let wants = !lower_prio && s == State::Sleeping && vr.saturating_add(WAKEUP_GRAN_NS) < cur_vr;
        if cur_is_idle || higher_prio || interactive_burst || (wants && ran >= MIN_RUN_NS) {
            set_need_resched();
        } else if wants {
            crate::time::set_slice_end(now + (MIN_RUN_NS - ran));
        } else if !lower_prio && qlen == 1 {
            crate::time::set_slice_end(now + SLICE_NS);
        }
        return;
    }

    // What the sleeper waits for was set before this call, by a plain store where a futex or a timer wakes it.
    // Every CPU must see that store before the state is read here: if `t` were found awake first, and then
    // looked and found nothing, it would sleep with no wakeup left to come.
    core::sync::atomic::fence(Ordering::SeqCst);
    // SMP path: atomically verify BOTH `state` and `on_cpu` in a single CAS on
    // `sched_state` so we can NEVER enqueue a task whose `on_cpu != ON_CPU_OFF`.
    let s = loop {
        let raw = t.sched_state.load(Ordering::Acquire);
        let (st, oc) = super::unpack_sched(raw);
        if st != State::Sleeping && st != State::New { return }
        if oc == ON_CPU_WAKE_PENDING { return }
        if oc == ON_CPU_ON {
            if t.sched_state.compare_exchange(
                raw,
                super::pack_sched(st, ON_CPU_WAKE_PENDING),
                Ordering::AcqRel,
                Ordering::Acquire,
            ).is_ok() {
                return;
            }
            continue;
        }
        if t.sched_state.compare_exchange(
            raw,
            super::pack_sched(State::Runnable, ON_CPU_OFF),
            Ordering::AcqRel,
            Ordering::Acquire,
        ).is_ok() {
            break st;
        }
    };

    let irq = cpu::irq_save();
    let pc = gdt::percpu();
    let my_cpu = pc.cpu_id as usize;
    let cur = super::current();
    let cur_is_idle = core::ptr::eq(cur, pc.idle as *const Task);
    let now = crate::time::now();
    let cur_vr = if cur_is_idle {
        RQ_MIN_VR[my_cpu].load(Ordering::Relaxed)
    } else {
        let dt = now.saturating_sub(cur.last_sched_in.load(Ordering::Relaxed));
        cur.vruntime.load(Ordering::Relaxed)
            .saturating_add(scale_vruntime_delta(dt, cur.proc.nice.load(Ordering::Relaxed)))
    };

    let is_new = s == State::New;
    let is_sleep = s == State::Sleeping;
    let sleep_ns = now.saturating_sub(t.last_sched_in.load(Ordering::Relaxed));
    let t_rank = task_class_rank(t, now);
    let (target, was_idle) = pick_target_cpu(t, my_cpu, is_new, false);
    let (qlen, vr) = rq_push_placed(target, t.clone(), is_new, is_sleep, true, now);
    if target != my_cpu {
        let already_resched = unsafe { (*smp::percpu_of(target)).need_resched.load(Ordering::Relaxed) };
        if was_idle || qlen == 1 || t_rank >= 3 || (is_sleep && t_rank >= 1 && !already_resched) {
            kick_cpu(target);
        }
    } else {
        let ran = now.saturating_sub(cur.last_sched_in.load(Ordering::Relaxed));
        let cur_rank = if cur_is_idle { 0 } else { task_class_rank(cur, now) };
        let higher_prio = t_rank > cur_rank
            || (t_rank == 1 && cur_rank == 1 && t.proc.nice.load(Ordering::Relaxed) < cur.proc.nice.load(Ordering::Relaxed));
        let lower_prio = t_rank < cur_rank;
        let interactive_burst = is_sleep
            && t_rank == 1
            && cur_rank == 1
            && t.sched_policy.load(Ordering::Relaxed) == SCHED_OTHER
            && sleep_ns >= INTERACTIVE_SLEEP_NS
            && vr < cur_vr;
        let wants = !lower_prio && is_sleep && vr.saturating_add(WAKEUP_GRAN_NS) < cur_vr;
        if cur_is_idle || higher_prio || interactive_burst || (wants && ran >= MIN_RUN_NS) {
            set_need_resched();
        } else if wants {
            crate::time::set_slice_end(now + (MIN_RUN_NS - ran));
        } else if !lower_prio && qlen == 1 {
            crate::time::set_slice_end(now + SLICE_NS);
        }
    }
    cpu::irq_restore(irq);
}

#[unsafe(no_mangle)]
extern "C" fn finish_switch() {
    let pc = gdt::percpu();
    let p = pc.prev_drop as *const Task;
    pc.prev_drop = 0;
    if p.is_null() { return }
    let prev = unsafe { Arc::from_raw(p) };
    if core::ptr::eq(p, pc.idle as *const Task) {
        drop(prev);
        return;
    }
    if smp::online_cpus() <= 1 {
        if prev.state() == State::Runnable {
            let mut rq = RQS[0].0.lock();
            rq.q.push_back(prev);
            RQ_LEN[0].store(rq.q.len() as u32, Ordering::Relaxed);
            drop(rq);
            if core::ptr::eq(pc.current as *const Task, pc.idle as *const Task) {
                set_need_resched();
            } else {
                crate::time::set_slice_end(crate::time::now() + SLICE_NS);
            }
        }
        return;
    }
    // SMP: `prev` is NEVER enqueued onto any RQ until we are off `prev`'s stack
    // and `prev.on_cpu` has transitioned to `ON_CPU_OFF`. This prevents ABBA
    // deadlocks where two CPUs each hold `prev.on_cpu == ON_CPU_ON` while
    // spinning for the other's `on_cpu == ON_CPU_OFF`.
    prev.running_cpu.store(-1, Ordering::Relaxed);
    let (requeue, from_wake) = loop {
        let raw = prev.sched_state.load(Ordering::Acquire);
        let (st, oc) = super::unpack_sched(raw);
        if st == State::Runnable {
            if prev.sched_state.compare_exchange_weak(
                raw,
                super::pack_sched(State::Runnable, ON_CPU_OFF),
                Ordering::AcqRel,
                Ordering::Acquire,
            ).is_ok() {
                break (true, false);
            }
        } else if st == State::Dead {
            if prev.sched_state.compare_exchange_weak(
                raw,
                super::pack_sched(State::Dead, ON_CPU_OFF),
                Ordering::AcqRel,
                Ordering::Acquire,
            ).is_ok() {
                break (false, false);
            }
        } else if oc == ON_CPU_WAKE_PENDING {
            // ON_CPU_WAKE_PENDING raced after schedule() checked sched_state.
            // Atomically promote (Sleeping, WAKE_PENDING) -> (Runnable, ON_CPU_OFF)
            // so no concurrent wake() can observe (Sleeping, ON_CPU_OFF) and double-enqueue.
            if prev.sched_state.compare_exchange_weak(
                raw,
                super::pack_sched(State::Runnable, ON_CPU_OFF),
                Ordering::AcqRel,
                Ordering::Acquire,
            ).is_ok() {
                break (true, true);
            }
        } else {
            if prev.sched_state.compare_exchange_weak(
                raw,
                super::pack_sched(st, ON_CPU_OFF),
                Ordering::AcqRel,
                Ordering::Acquire,
            ).is_ok() {
                break (false, false);
            }
        }
    };
    if requeue {
        let my_cpu = pc.cpu_id as usize;
        let (target, _) = pick_target_cpu(&prev, my_cpu, false, !from_wake);
        let rebase = from_wake || target != my_cpu;
        rq_push_placed(target, prev, false, from_wake, rebase, crate::time::now());
        if target != my_cpu {
            kick_cpu(target);
        } else if core::ptr::eq(pc.current as *const Task, pc.idle as *const Task) {
            set_need_resched();
        } else {
            crate::time::set_slice_end(crate::time::now() + SLICE_NS);
        }
    }
}

#[unsafe(no_mangle)]
extern "C" fn finish_task_entry(f: &mut crate::arch::trap::TrapFrame) {
    finish_switch();
    super::exit_to_user_fast(f, false, false);
}

#[unsafe(no_mangle)]
extern "C" fn finish_kthread_entry() {
    finish_switch();
    cpu::irq_enable();
}

pub fn schedule() {
    let t_in = crate::prof::tsc();
    let irq = cpu::irq_save();
    let pc = gdt::percpu();
    pc.need_resched.store(false, Ordering::Relaxed);
    let now_ns = crate::time::now();
    let is_smp = smp::online_cpus() > 1;
    let my_cpu = pc.cpu_id as usize;
    let my_bit = 1u64 << my_cpu;
    let prev_ptr = pc.current as *const Task;
    let prev = unsafe { &*prev_ptr };
    let idle = pc.idle as *const Task;
    let prev_is_idle = core::ptr::eq(prev_ptr, idle);

    let mut prev_runnable = false;
    let mut prev_allowed = true;
    let mut prev_vr = u64::MAX;
    let mut prev_dead = false;
    if !prev_is_idle {
        let kt0 = prev.kenter_tsc.load(Ordering::Relaxed);
        if kt0 != 0 {
            let kdt = cpu::rdtsc().saturating_sub(kt0);
            prev.stime_tsc.store(prev.stime_tsc.load(Ordering::Relaxed).wrapping_add(kdt), Ordering::Relaxed);
            prev.kenter_tsc.store(0, Ordering::Relaxed);
        }
        let last = prev.last_sched_in.load(Ordering::Relaxed);
        let dt = now_ns.saturating_sub(last);
        prev.utime_ns.fetch_add(dt, Ordering::Relaxed);
        if prev.rt_prio.load(Ordering::Relaxed) > 0 {
            let pstart = prev.rt_period_start.load(Ordering::Relaxed);
            if pstart == 0 || now_ns.saturating_sub(pstart) >= RT_PERIOD_NS {
                prev.rt_period_start.store(now_ns, Ordering::Relaxed);
                prev.rt_runtime_ns.store(dt, Ordering::Relaxed);
            } else {
                prev.rt_runtime_ns.fetch_add(dt, Ordering::Relaxed);
            }
        }
        let vdt = scale_vruntime_delta(dt, prev.proc.nice.load(Ordering::Relaxed));
        prev_vr = prev.vruntime.fetch_add(vdt, Ordering::Relaxed).saturating_add(vdt);
        prev.last_sched_in.store(now_ns, Ordering::Relaxed);
        let (st, was_woken) = if is_smp {
            let mut raw = prev.sched_state.load(Ordering::Acquire);
            loop {
                let (st, oc) = super::unpack_sched(raw);
                if oc == ON_CPU_WAKE_PENDING {
                    match prev.sched_state.compare_exchange_weak(
                        raw,
                        super::pack_sched(st, ON_CPU_ON),
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => break (st, true),
                        Err(v) => raw = v,
                    }
                } else {
                    break (st, false);
                }
            }
        } else {
            (prev.state(), false)
        };
        prev_dead = st == State::Dead;
        if (was_woken || st == State::Running) && !prev_dead {
            prev_runnable = true;
            prev_allowed = !is_smp || (prev.cpu_affinity.load(Ordering::Relaxed) & my_bit) != 0;
        }
    }

    let mut rq = RQS[my_cpu].0.lock();
    let prev_rank = if prev_is_idle { 0 } else { task_class_rank(prev, now_ns) };
    let picked = if prev_runnable && prev_allowed {
        // Keep `prev` unless an allowed task in our local RQ has strictly higher
        // class/RT priority, equal `SCHED_RR` priority, or lower/equal `vruntime` in same CFS/IDLE tier.
        let prev_is_fifo = prev_rank >= 3 && prev.sched_policy.load(Ordering::Relaxed) == SCHED_FIFO;
        let mut best_idx: Option<usize> = None;
        let mut best_rank: u8 = prev_rank;
        let mut best_vr = prev_vr;
        for (i, t) in rq.q.iter().enumerate() {
            if is_smp && (t.cpu_affinity.load(Ordering::Relaxed) & my_bit) == 0 { continue }
            let rank = task_class_rank(t, now_ns);
            if rank < prev_rank { continue }
            if rank == prev_rank && prev_is_fifo { continue }
            let vr = t.vruntime.load(Ordering::Relaxed);
            let beats = match best_idx {
                None => {
                    if rank > prev_rank { true }
                    else if rank >= 3 { true } // SCHED_RR rotation
                    else { vr <= best_vr }
                }
                Some(_) => {
                    if rank != best_rank { rank > best_rank }
                    else if rank >= 3 { false } // FIFO order among equal-priority RT
                    else { vr < best_vr }
                }
            };
            if beats {
                best_rank = rank;
                best_vr = vr;
                best_idx = Some(i);
            }
        }
        best_idx.and_then(|i| rq.q.remove(i))
    } else if !is_smp {
        rq_pop_best(&mut rq, u64::MAX, now_ns)
    } else {
        rq_pop_best(&mut rq, my_bit, now_ns)
    };
    let rem_len = rq.q.len();
    let more = rem_len != 0;
    RQ_LEN[my_cpu].store(rem_len as u32, Ordering::Relaxed);
    if is_smp && !more {
        RQ_NONEMPTY.fetch_and(!my_bit, Ordering::Release);
    }
    let mut mv = u64::MAX;
    if let Some(ref n) = picked {
        if task_class_rank(n, now_ns) == 1 {
            mv = mv.min(n.vruntime.load(Ordering::Relaxed));
        }
        if prev_runnable && prev_rank == 1 {
            mv = mv.min(prev_vr);
        }
        for t in rq.q.iter() {
            if task_class_rank(t, now_ns) == 1 {
                mv = mv.min(t.vruntime.load(Ordering::Relaxed));
            }
        }
    } else if prev_runnable && prev_allowed {
        if prev_rank == 1 { mv = mv.min(prev_vr); }
        for t in rq.q.iter() {
            if task_class_rank(t, now_ns) == 1 {
                mv = mv.min(t.vruntime.load(Ordering::Relaxed));
            }
        }
    } else if !prev_is_idle && !prev_dead && prev_rank == 1 {
        mv = prev_vr;
    }
    if mv != u64::MAX && mv > rq.min_vruntime {
        rq.min_vruntime = mv;
        RQ_MIN_VR[my_cpu].store(mv, Ordering::Relaxed);
    }
    if !prev_is_idle && !prev_dead {
        let lag = (rq.min_vruntime as i64)
            .saturating_sub(prev_vr as i64)
            .clamp(-(SLICE_NS as i64), SLICE_NS as i64);
        prev.vlag.store(lag, Ordering::Relaxed);
    }
    drop(rq);

    // Hybrid ITMT misfit migration: if we're an E-core running `prev` solo while
    // an allowed P-core is idle, yield `prev` so `finish_switch()` moves it to the P-core.
    let misfit_e_to_p = is_smp
        && prev_runnable
        && prev_allowed
        && picked.is_none()
        && (smp::e_core_mask() & my_bit) != 0
        && (IDLE_CPUS.load(Ordering::Acquire) & smp::p_core_mask() & prev.cpu_affinity.load(Ordering::Relaxed)) != 0;

    // Fast path: keep running `prev` without switching stacks or touching RQS.
    if picked.is_none() && prev_runnable && prev_allowed && !misfit_e_to_p {
        prev.finish_wait();
        if prev.in_kernel.load(Ordering::Relaxed) {
            prev.kenter_tsc.store(cpu::rdtsc().max(1), Ordering::Relaxed);
        }
        if is_smp && (smp::e_core_mask() & my_bit) != 0
            && (prev.cpu_affinity.load(Ordering::Relaxed) & smp::p_core_mask()) != 0
        {
            E_MIGRABLE.fetch_or(my_bit, Ordering::Release);
        }
        crate::time::set_slice_end(slice_deadline_for(prev, now_ns, more));
        if more && is_smp {
            let idle_peers = IDLE_CPUS.load(Ordering::Acquire) & !my_bit;
            if idle_peers != 0 {
                let p_peers = idle_peers & smp::p_core_mask();
                let target = (if p_peers != 0 { p_peers } else { idle_peers }).trailing_zeros() as usize;
                IDLE_CPUS.fetch_and(!(1u64 << target), Ordering::AcqRel);
                kick_cpu(target);
            }
        }
        cpu::irq_restore(irq);
        return;
    }

    let next: Arc<Task> = match picked {
        Some(n) => n,
        None => if is_smp && !misfit_e_to_p {
            match try_steal(my_cpu) {
                Some(n) => n,
                None => unsafe { Arc::increment_strong_count(idle); Arc::from_raw(idle) },
            }
        } else {
            unsafe { Arc::increment_strong_count(idle); Arc::from_raw(idle) }
        },
    };

    let next_is_idle = core::ptr::eq(Arc::as_ptr(&next), idle);
    crate::time::set_slice_end(if next_is_idle {
        u64::MAX
    } else {
        slice_deadline_for(&next, now_ns, more || prev_runnable)
    });

    if core::ptr::eq(Arc::as_ptr(&next), prev_ptr) {
        if !next_is_idle {
            next.finish_wait();
            if next.in_kernel.load(Ordering::Relaxed) {
                next.kenter_tsc.store(cpu::rdtsc().max(1), Ordering::Relaxed);
            }
        }
        drop(next);
        cpu::irq_restore(irq);
        return;
    }

    if !prev_is_idle {
        if prev_runnable {
            prev.nivcsw.fetch_add(1, Ordering::Relaxed);
        } else {
            prev.nvcsw.fetch_add(1, Ordering::Relaxed);
        }
    }

    // Mark `prev` Runnable so `finish_switch()` requeues it AFTER we switch
    // off `prev`'s stack and clear `prev.on_cpu`!
    if prev_runnable {
        prev.set_state(State::Runnable);
    }

    // If our local queue still has another runnable task and there is an idle
    // peer CPU, nudge it to steal work immediately.
    if more && is_smp {
        let idle_peers = IDLE_CPUS.load(Ordering::Acquire) & !my_bit;
        if idle_peers != 0 {
            let p_peers = idle_peers & smp::p_core_mask();
            let target = (if p_peers != 0 { p_peers } else { idle_peers }).trailing_zeros() as usize;
            IDLE_CPUS.fetch_and(!(1u64 << target), Ordering::AcqRel);
            kick_cpu(target);
        }
    }

    // On SMP, flush `prev`'s live FPU and FS/GS bases to RAM BEFORE releasing
    // `prev.on_cpu` in `finish_switch`, so another CPU can safely resume `prev`.
    if is_smp && !prev_is_idle && prev.state() != State::Dead {
        unsafe {
            if core::ptr::eq(pc.fpu_owner as *const Task, prev_ptr) {
                core::arch::asm!("xsaveopt64 [{}]", in(reg) prev.fpu_ptr(), in("eax") super::XCR0 as u32, in("edx") 0u32, options(nostack));
                pc.fpu_owner = 0;
            }
            if core::ptr::eq(pc.base_owner as *const Task, prev_ptr) {
                let (live_fs, live_gs): (u64, u64);
                core::arch::asm!("rdfsbase {f}", "swapgs", "rdgsbase {g}", "swapgs", f = out(reg) live_fs, g = out(reg) live_gs, options(nostack, nomem));
                prev.fs_base.store(live_fs, Ordering::Relaxed);
                prev.gs_base.store(live_gs, Ordering::Relaxed);
                pc.base_owner = 0;
            }
        }
    }

    let next_ptr = Arc::into_raw(next);
    let n = unsafe { &*next_ptr };
    if !next_is_idle {
        if is_smp {
            loop {
                let raw = n.sched_state.load(Ordering::Acquire);
                let (_st, oc) = super::unpack_sched(raw);
                if oc == ON_CPU_OFF {
                    if n.sched_state.compare_exchange_weak(
                        raw,
                        super::pack_sched(State::Running, ON_CPU_ON),
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ).is_ok() {
                        break;
                    }
                    continue;
                }
                cpu::pause();
            }
            n.running_cpu.store(my_cpu as i32, Ordering::Release);
            n.last_cpu.store(my_cpu as u32, Ordering::Relaxed);
        } else {
            n.set_state(State::Running);
        }
        n.last_sched_in.store(now_ns, Ordering::Relaxed);
        if n.in_kernel.load(Ordering::Relaxed) {
            n.kenter_tsc.store(cpu::rdtsc().max(1), Ordering::Relaxed);
        }
        crate::mm::vm::switch_mm_noirq(n.mm_ref());
        switch_bases_noirq(n);
        if !core::ptr::eq(pc.fpu_owner as *const Task, next_ptr) {
            n.set_need_fpu();
        }
    } else if is_smp || prev.state() == State::Dead {
        // On SMP, detach from `prev`'s Mm so idle CPUs skip TLB shootdowns.
        // On UP with a live sleeping `prev`, keep lazy-TLB loaded across idle
        // so `netperf -> idle -> netperf` avoids two serializing CR3 writes!
        crate::mm::vm::switch_to_kernel_mm();
    }
    if is_smp && (smp::e_core_mask() & my_bit) != 0 {
        if !next_is_idle && (n.cpu_affinity.load(Ordering::Relaxed) & smp::p_core_mask()) != 0 {
            E_MIGRABLE.fetch_or(my_bit, Ordering::Release);
        } else {
            E_MIGRABLE.fetch_and(!my_bit, Ordering::Release);
        }
    }

    gdt::set_kernel_stack(n.kstack_top());
    let next_is_idle = core::ptr::eq(next_ptr, pc.idle as *const Task);
    let next_is_user = !next_is_idle && n.proc.pid != 0;
    crate::time::acct_switch(next_is_idle, next_is_user, now_ns);
    pc.current = next_ptr as u64;
    unsafe {
        pc.prev_drop = prev_ptr as u64;
        let t = crate::prof::tsc();
        crate::prof::add(crate::prof::P::SchedPre, t - t_in);
        crate::prof::SWITCH_AT.store(t, Ordering::Relaxed);
        switch_stack(prev.ctx_rsp.get(), *n.ctx_rsp.get());
    }
    finish_switch();
    cpu::irq_restore(irq);
    if crate::prof::ON { crate::prof::add(crate::prof::P::SchedPost, crate::prof::tsc() - crate::prof::SWITCH_AT.load(Ordering::Relaxed)); }
}

/// Adjust per-CPU adaptive `halt_poll_ns` after waking from an actual `hlt`
/// (exact Linux `drivers/cpuidle/governors/haltpoll.c` grow/shrink rule).
#[inline]
fn adjust_halt_poll(poll_ns: u64, total_ns: u64, start_ns: u64, max_ns: u64) -> u64 {
    if total_ns < max_ns {
        if poll_ns < start_ns { start_ns } else { (poll_ns * 2).min(max_ns) }
    } else if poll_ns <= start_ns {
        0
    } else {
        poll_ns / 2
    }
}

/// Idle loop for BSP and every AP.
/// Uses Linux-style adaptive guest `cpuidle-haltpoll` on both UP (up to 200 us)
/// and SMP (up to 50 us + `TIF_POLLING_NRFLAG` / bare-metal `MONITOR`/`MWAIT`),
/// eliminating KVM `HLT` and APIC ICR VM-exits during active network / IPC
/// traffic while decaying cleanly to 0 ns (`sti; hlt`) when quiet.
pub fn idle_loop() -> ! {
    let my_cpu = gdt::cpu_id() as usize;
    let my_bit = 1u64 << my_cpu;
    let mut poll_ns: u64 = if smp::online_cpus() > 1 { HALT_POLL_START_SMP_NS } else { 0 };
    loop {
        if my_cpu == 0 { crate::poll_deferred_init(); }
        if my_cpu == 0 && crate::inet::pending() { cpu::irq_enable(); crate::inet::softirq(); }
        cpu::irq_disable();
        if my_cpu == 0 && crate::inet::pending() { cpu::irq_enable(); continue }
        let pc = gdt::percpu();

        if smp::online_cpus() <= 1 {
            if !RQS[0].0.lock().q.is_empty() {
                crate::time::acct_exit_idle();
                cpu::irq_enable();
                schedule();
                continue;
            }
            let t_start = crate::time::now();
            crate::time::acct_enter_idle();
            if poll_ns > 0 {
                cpu::irq_enable();
                let deadline = t_start.saturating_add(poll_ns);
                let mut woke = false;
                loop {
                    if crate::inet::pending() || pc.need_resched.load(Ordering::Acquire) {
                        woke = true;
                        break;
                    }
                    if crate::time::now() >= deadline { break }
                    cpu::pause();
                }
                if woke {
                    crate::time::acct_exit_idle();
                    if crate::inet::pending() { crate::inet::softirq(); }
                    schedule();
                    continue;
                }
                cpu::irq_disable();
                if crate::inet::pending() {
                    crate::time::acct_exit_idle();
                    cpu::irq_enable();
                    continue;
                }
            }
            if RQS[0].0.lock().q.is_empty() && !pc.need_resched.load(Ordering::Relaxed) {
                unsafe { core::arch::asm!("sti; hlt", options(nomem, nostack)) };
                let total_ns = crate::time::now().saturating_sub(t_start);
                poll_ns = adjust_halt_poll(poll_ns, total_ns, HALT_POLL_START_UP_NS, HALT_POLL_MAX_UP_NS);
            } else {
                crate::time::acct_exit_idle();
                cpu::irq_enable();
                schedule();
            }
            continue;
        }

        if !RQS[my_cpu].0.lock().q.is_empty() {
            crate::time::acct_exit_idle();
            crate::time::watchdog_exit_idle();
            IDLE_CPUS.fetch_and(!my_bit, Ordering::AcqRel);
            cpu::irq_enable();
            schedule();
            continue;
        }
        if let Some(stolen) = try_steal(my_cpu) {
            crate::time::acct_exit_idle();
            crate::time::watchdog_exit_idle();
            IDLE_CPUS.fetch_and(!my_bit, Ordering::AcqRel);
            rq_push_placed(my_cpu, stolen, false, false, false, crate::time::now());
            cpu::irq_enable();
            schedule();
            continue;
        }

        let t_start = crate::time::now();
        crate::time::acct_enter_idle();
        crate::time::watchdog_enter_idle();
        IDLE_CPUS.fetch_or(my_bit, Ordering::SeqCst);

        // Hybrid ITMT asymmetric packing: an idle P-core pulls a running
        // P-core-allowed task off a busy E-core so tail jobs never stall on E-cores.
        if (smp::p_core_mask() & my_bit) != 0 {
            let mut m = E_MIGRABLE.load(Ordering::Acquire);
            while m != 0 {
                let e = m.trailing_zeros() as usize;
                let ebit = 1u64 << e;
                m &= m - 1;
                if (E_MIGRABLE.fetch_and(!ebit, Ordering::AcqRel) & ebit) != 0 {
                    kick_cpu(e);
                    break;
                }
            }
        }

        let mut woke = false;
        if smp::has_mwait() {
            POLLING_CPUS.fetch_or(my_bit, Ordering::SeqCst);
            cpu::irq_enable();
            let addr = &pc.need_resched as *const core::sync::atomic::AtomicBool as usize;
            unsafe { core::arch::asm!("monitor", in("rax") addr, in("rcx") 0u64, in("rdx") 0u64, options(nostack)) };
            if !pc.need_resched.load(Ordering::Acquire)
                && (RQ_NONEMPTY.load(Ordering::Acquire) & my_bit) == 0
                && !(my_cpu == 0 && crate::inet::pending())
            {
                unsafe { core::arch::asm!("mwait", in("rax") 0u64, in("rcx") 0u64, options(nostack)) };
            }
            woke = pc.need_resched.load(Ordering::Acquire)
                || (RQ_NONEMPTY.load(Ordering::Acquire) & my_bit) != 0
                || (my_cpu == 0 && crate::inet::pending());
            cpu::irq_disable();
            POLLING_CPUS.fetch_and(!my_bit, Ordering::SeqCst);
        } else if poll_ns > 0 {
            POLLING_CPUS.fetch_or(my_bit, Ordering::SeqCst);
            cpu::irq_enable();
            let deadline = t_start.saturating_add(poll_ns);
            loop {
                if pc.need_resched.load(Ordering::Acquire)
                    || (RQ_NONEMPTY.load(Ordering::Acquire) & my_bit) != 0
                    || (my_cpu == 0 && crate::inet::pending())
                {
                    woke = true;
                    break;
                }
                if crate::time::now() >= deadline { break }
                cpu::pause();
            }
            cpu::irq_disable();
            POLLING_CPUS.fetch_and(!my_bit, Ordering::SeqCst);
        }

        if woke || (my_cpu == 0 && crate::inet::pending()) {
            crate::time::acct_exit_idle();
            crate::time::watchdog_exit_idle();
            IDLE_CPUS.fetch_and(!my_bit, Ordering::AcqRel);
            cpu::irq_enable();
            if my_cpu == 0 && crate::inet::pending() { crate::inet::softirq(); }
            schedule();
            continue;
        }
        // Dekker re-check after clearing POLLING_CPUS before halting.
        let empty = {
            let rq = RQS[my_cpu].0.lock();
            rq.q.is_empty() && !pc.need_resched.load(Ordering::SeqCst)
        };
        if empty {
            unsafe { core::arch::asm!("sti; hlt", options(nomem, nostack)) };
            IDLE_CPUS.fetch_and(!my_bit, Ordering::AcqRel);
            if !smp::has_mwait() {
                let total_ns = crate::time::now().saturating_sub(t_start);
                poll_ns = adjust_halt_poll(poll_ns, total_ns, HALT_POLL_START_SMP_NS, HALT_POLL_MAX_SMP_NS);
            }
        } else {
            crate::time::acct_exit_idle();
            crate::time::watchdog_exit_idle();
            IDLE_CPUS.fetch_and(!my_bit, Ordering::AcqRel);
            cpu::irq_enable();
            schedule();
        }
    }
}

pub fn nr_running() -> usize {
    let n = (smp::online_cpus() as usize).min(smp::MAX_CPUS);
    let mut sum = 0;
    for c in 0..n { sum += RQS[c].0.lock().q.len(); }
    sum
}

/// Number of runnable + currently-executing non-idle tasks (for `/proc/loadavg` and `procs_running`).
pub fn nr_active() -> usize {
    let n = (smp::online_cpus() as usize).min(smp::MAX_CPUS);
    let queued = nr_running();
    let idle_mask = IDLE_CPUS.load(Ordering::Relaxed);
    let busy_cpus = (0..n).filter(|&c| (idle_mask & (1u64 << c)) == 0).count();
    queued + busy_cpus
}
