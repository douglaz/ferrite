//! Linux FUSE 7.x ABI (`/dev/fuse` + `mount -t fuse`) for userspace filesystems.
//!
//! Exposes `/dev/fuse` (misc char dev 10:229) and mounts standard FUSE 7.31
//! daemons (including Rust `fuser` and `ferrite-netfs` SMB 3.1.1 mounts) directly
//! into Ferrite's VFS so every application gets native POSIX file access.
#![deny(unsafe_code)]

use alloc::collections::{BTreeMap, VecDeque};
use alloc::sync::{Arc, Weak};
use alloc::vec;
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use crate::errno::*;
use crate::sync::SpinLock;
use crate::task::wait::{wait_until, WaitQueue};
use super::{
    alloc_ino, dt_of, DirEntry, File, FsStats, Inode, IoBuf, IoSrc, Stat,
    O_ACCMODE, O_RDONLY, O_RDWR, O_WRONLY, POLLERR, POLLHUP, POLLIN, POLLOUT,
    POLLRDNORM, POLLWRNORM, S_IFDIR, S_IFLNK, S_IFMT, S_IFREG,
};

pub const FUSE_SUPER_MAGIC: u64 = 0x6573_5546;
const FUSE_KERNEL_VERSION: u32 = 7;
const FUSE_KERNEL_MINOR_VERSION: u32 = 31;
const FUSE_ROOT_ID: u64 = 1;
const FUSE_DEFAULT_MAX_WRITE: usize = 128 * 1024;
const FUSE_MAX_MAX_WRITE: usize = 1024 * 1024;
const FUSE_IN_HEADER_LEN: usize = 40;
const FUSE_OUT_HEADER_LEN: usize = 16;

// Linux FUSE opcodes
const FUSE_LOOKUP: u32 = 1;
const FUSE_FORGET: u32 = 2;
const FUSE_GETATTR: u32 = 3;
const FUSE_SETATTR: u32 = 4;
const FUSE_READLINK: u32 = 5;
const FUSE_SYMLINK: u32 = 6;
const FUSE_MKNOD: u32 = 8;
const FUSE_MKDIR: u32 = 9;
const FUSE_UNLINK: u32 = 10;
const FUSE_RMDIR: u32 = 11;
const FUSE_RENAME: u32 = 12;
const FUSE_LINK: u32 = 13;
const FUSE_OPEN: u32 = 14;
const FUSE_READ: u32 = 15;
const FUSE_WRITE: u32 = 16;
const FUSE_STATFS: u32 = 17;
const FUSE_RELEASE: u32 = 18;
const FUSE_FSYNC: u32 = 20;
const FUSE_FLUSH: u32 = 25;
const FUSE_INIT: u32 = 26;
const FUSE_OPENDIR: u32 = 27;
const FUSE_READDIR: u32 = 28;
const FUSE_RELEASEDIR: u32 = 29;
const FUSE_CREATE: u32 = 35;
const FUSE_DESTROY: u32 = 38;

// FUSE_INIT flags
const FUSE_BIG_WRITES: u32 = 1 << 5;
const FUSE_MAX_PAGES: u32 = 1 << 22;

// FUSE_SETATTR valid bitmask
const FATTR_MODE: u32 = 1 << 0;
const FATTR_UID: u32 = 1 << 1;
const FATTR_GID: u32 = 1 << 2;
const FATTR_SIZE: u32 = 1 << 3;
const FATTR_ATIME: u32 = 1 << 4;
const FATTR_MTIME: u32 = 1 << 5;

static NEXT_FUSE_DEV: AtomicU64 = AtomicU64::new(0x100);

// ---------------- Little-endian wire helpers ----------------

#[inline]
fn put_u32(v: &mut Vec<u8>, x: u32) { v.extend_from_slice(&x.to_le_bytes()); }
#[inline]
fn put_u64(v: &mut Vec<u8>, x: u64) { v.extend_from_slice(&x.to_le_bytes()); }
#[inline]
fn get_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
#[inline]
fn get_i32(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
#[inline]
fn get_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off], b[off + 1], b[off + 2], b[off + 3],
        b[off + 4], b[off + 5], b[off + 6], b[off + 7],
    ])
}

/// Decode Linux `struct fuse_attr` (88 bytes).
fn decode_attr(b: &[u8], dev_id: u64) -> Option<Stat> {
    if b.len() < 88 { return None }
    Some(Stat {
        dev: dev_id,
        ino: get_u64(b, 0),
        size: get_u64(b, 8),
        blocks: get_u64(b, 16),
        atime: (get_u64(b, 24) as i64, get_u32(b, 48) as i64),
        mtime: (get_u64(b, 32) as i64, get_u32(b, 52) as i64),
        ctime: (get_u64(b, 40) as i64, get_u32(b, 56) as i64),
        mode: get_u32(b, 60),
        nlink: get_u32(b, 64),
        uid: get_u32(b, 68),
        gid: get_u32(b, 72),
        rdev: get_u32(b, 76) as u64,
        blksize: get_u32(b, 80).max(4096),
    })
}

/// Decode `struct fuse_entry_out` (128 bytes: 40-byte prefix + 88-byte `fuse_attr`).
fn decode_entry_out(b: &[u8], dev_id: u64) -> Option<(u64, Stat)> {
    if b.len() < 128 { return None }
    let nodeid = get_u64(b, 0);
    let st = decode_attr(&b[40..128], dev_id)?;
    Some((nodeid, st))
}

/// Decode `struct fuse_attr_out` (104 bytes: 16-byte prefix + 88-byte `fuse_attr`).
fn decode_attr_out(b: &[u8], dev_id: u64) -> Option<Stat> {
    if b.len() < 104 { return None }
    decode_attr(&b[16..104], dev_id)
}

fn fuse_errno(err: i32) -> Errno {
    let code = if err < 0 { -err } else { err };
    if code <= 0 || code > 255 { EIO } else { Errno(code) }
}

// ---------------- Connection & request queue ----------------

struct PendingReply {
    wq: WaitQueue,
    done: SpinLock<Option<Result<Vec<u8>, Errno>>>,
}

impl PendingReply {
    fn new() -> Arc<Self> {
        Arc::new(Self { wq: WaitQueue::new(), done: SpinLock::new(None) })
    }
    fn complete(&self, res: Result<Vec<u8>, Errno>) {
        let mut g = self.done.lock();
        if g.is_none() {
            *g = Some(res);
            drop(g);
            self.wq.wake_all();
        }
    }
}

struct QueuedReq {
    unique: u64,
    wire: Vec<u8>,
    reply: Option<Arc<PendingReply>>,
}

struct ConnState {
    pending: VecDeque<QueuedReq>,
    inflight: BTreeMap<u64, Arc<PendingReply>>,
    closed: bool,
    initialized: bool,
}

pub struct FuseConn {
    dev_id: u64,
    owner_uid: u32,
    next_unique: AtomicU64,
    max_write: AtomicU32,
    init_unique: AtomicU64,
    req_wq: Arc<WaitQueue>,
    init_wq: WaitQueue,
    st: SpinLock<ConnState>,
}

impl FuseConn {
    fn new(owner_uid: u32, req_wq: Arc<WaitQueue>) -> Arc<Self> {
        Arc::new(Self {
            dev_id: NEXT_FUSE_DEV.fetch_add(1, Ordering::Relaxed),
            owner_uid,
            next_unique: AtomicU64::new(1),
            max_write: AtomicU32::new(FUSE_DEFAULT_MAX_WRITE as u32),
            init_unique: AtomicU64::new(0),
            req_wq,
            init_wq: WaitQueue::new(),
            st: SpinLock::new(ConnState {
                pending: VecDeque::new(),
                inflight: BTreeMap::new(),
                closed: false,
                initialized: false,
            }),
        })
    }

    pub fn owner_uid(&self) -> u32 { self.owner_uid }

    fn build_wire(&self, opcode: u32, nodeid: u64, payload: &[u8]) -> (u64, Vec<u8>) {
        let unique = self.next_unique.fetch_add(1, Ordering::Relaxed);
        let cur = crate::task::current();
        let uid = cur.proc.keuid();
        let gid = cur.proc.creds().egid;
        let pid = cur.tid as u32;
        let total = (FUSE_IN_HEADER_LEN + payload.len()) as u32;
        let mut wire = Vec::with_capacity(total as usize);
        put_u32(&mut wire, total);
        put_u32(&mut wire, opcode);
        put_u64(&mut wire, unique);
        put_u64(&mut wire, nodeid);
        put_u32(&mut wire, uid);
        put_u32(&mut wire, gid);
        put_u32(&mut wire, pid);
        put_u32(&mut wire, 0);
        wire.extend_from_slice(payload);
        (unique, wire)
    }

    /// Enqueue asynchronous `FUSE_INIT` during `mount()` (never blocks caller).
    fn enqueue_init(&self) {
        let mut payload = Vec::with_capacity(16);
        put_u32(&mut payload, FUSE_KERNEL_VERSION);
        put_u32(&mut payload, FUSE_KERNEL_MINOR_VERSION);
        put_u32(&mut payload, FUSE_MAX_MAX_WRITE as u32);
        put_u32(&mut payload, FUSE_BIG_WRITES | FUSE_MAX_PAGES);
        let (unique, wire) = self.build_wire(FUSE_INIT, 0, &payload);
        self.init_unique.store(unique, Ordering::Release);
        {
            let mut st = self.st.lock();
            if st.closed { return }
            st.pending.push_back(QueuedReq { unique, wire, reply: None });
        }
        self.req_wq.wake_all();
    }

    /// Fire-and-forget notification (`FUSE_FORGET`, `FUSE_DESTROY`).
    fn send_noreply(&self, opcode: u32, nodeid: u64, payload: &[u8]) {
        let (unique, wire) = self.build_wire(opcode, nodeid, payload);
        {
            let mut st = self.st.lock();
            if st.closed { return }
            st.pending.push_back(QueuedReq { unique, wire, reply: None });
        }
        self.req_wq.wake_all();
    }

    /// Wait for the FUSE daemon to finish its initial `FUSE_INIT` handshake.
    fn wait_init(&self) -> KResult<()> {
        wait_until(&[&self.init_wq], None, || {
            let st = self.st.lock();
            if st.closed { return Some(Err(ENOTCONN)) }
            if st.initialized { return Some(Ok(())) }
            None
        })?
    }

    /// Send a synchronous FUSE request and wait for the daemon's reply payload.
    fn call(&self, opcode: u32, nodeid: u64, payload: &[u8]) -> KResult<Vec<u8>> {
        self.wait_init()?;
        let (unique, wire) = self.build_wire(opcode, nodeid, payload);
        let reply = PendingReply::new();
        {
            let mut st = self.st.lock();
            if st.closed { return Err(ENOTCONN) }
            st.pending.push_back(QueuedReq { unique, wire, reply: Some(reply.clone()) });
        }
        self.req_wq.wake_all();

        let res = wait_until(&[&reply.wq], None, || reply.done.lock().take());
        match res {
            Ok(Ok(data)) => Ok(data),
            Ok(Err(e)) => Err(e),
            Err(e) => {
                // Interrupted by signal: remove from inflight/pending if still there.
                let mut st = self.st.lock();
                st.inflight.remove(&unique);
                st.pending.retain(|q| q.unique != unique);
                Err(e)
            }
        }
    }

    /// Abort the FUSE connection immediately (called when `/dev/fuse` is closed
    /// or receives a malformed reply): wakes all blocked VFS callers with `ENOTCONN`.
    pub fn close(&self) {
        let (pending_replies, inflight_replies): (Vec<Arc<PendingReply>>, Vec<Arc<PendingReply>>) = {
            let mut st = self.st.lock();
            if st.closed { return }
            st.closed = true;
            let pr = st.pending.drain(..).filter_map(|q| q.reply).collect();
            let ir = core::mem::take(&mut st.inflight).into_values().collect();
            (pr, ir)
        };
        for r in pending_replies { r.complete(Err(ENOTCONN)); }
        for r in inflight_replies { r.complete(Err(ENOTCONN)); }
        self.req_wq.wake_all();
        self.init_wq.wake_all();
    }

    /// Graceful unmount: fail any in-flight VFS waiters, enqueue a final
    /// `FUSE_DESTROY` for the daemon, and mark the connection closed so the
    /// daemon sees `FUSE_DESTROY` followed by `ENODEV`.
    pub fn destroy_and_close(&self) {
        let (unique, wire) = self.build_wire(FUSE_DESTROY, 0, &[]);
        let (pending_replies, inflight_replies): (Vec<Arc<PendingReply>>, Vec<Arc<PendingReply>>) = {
            let mut st = self.st.lock();
            if st.closed { return }
            st.closed = true;
            let pr = st.pending.drain(..).filter_map(|q| q.reply).collect();
            let ir = core::mem::take(&mut st.inflight).into_values().collect();
            st.pending.push_back(QueuedReq { unique, wire, reply: None });
            (pr, ir)
        };
        for r in pending_replies { r.complete(Err(ENOTCONN)); }
        for r in inflight_replies { r.complete(Err(ENOTCONN)); }
        self.req_wq.wake_all();
        self.init_wq.wake_all();
    }

    /// Daemon reads next FUSE request from `/dev/fuse`.
    fn dev_read(&self, buf: &mut IoBuf, nonblock: bool) -> KResult<usize> {
        let req = wait_until(&[&self.req_wq], None, || {
            let mut st = self.st.lock();
            if let Some(q) = st.pending.pop_front() {
                if let Some(r) = q.reply {
                    st.inflight.insert(q.unique, r);
                }
                return Some(Ok(q.wire));
            }
            if st.closed { return Some(Err(ENODEV)) }
            if nonblock { return Some(Err(EAGAIN)) }
            None
        })??;
        if buf.len() < req.len() {
            return Err(EINVAL);
        }
        buf.put(0, &req)?;
        Ok(req.len())
    }

    /// Daemon writes a FUSE reply to `/dev/fuse`.
    fn dev_write(&self, src: &IoSrc) -> KResult<usize> {
        let n = src.len();
        if n < FUSE_OUT_HEADER_LEN || n > FUSE_MAX_MAX_WRITE + 4096 {
            return Err(EINVAL);
        }
        let mut raw = vec![0u8; n];
        src.get(0, &mut raw)?;
        let out_len = get_u32(&raw, 0) as usize;
        let error = get_i32(&raw, 4);
        let unique = get_u64(&raw, 8);
        if out_len < FUSE_OUT_HEADER_LEN || out_len > n {
            return Err(EINVAL);
        }
        let body = raw[FUSE_OUT_HEADER_LEN..out_len].to_vec();

        if unique != 0 && unique == self.init_unique.load(Ordering::Acquire) {
            if error != 0 {
                self.close();
                return Ok(n);
            }
            if body.len() >= 24 {
                let mw = get_u32(&body, 20) as usize;
                let clamped = mw.clamp(4096, FUSE_MAX_MAX_WRITE) as u32;
                self.max_write.store(clamped, Ordering::Release);
            }
            {
                let mut st = self.st.lock();
                st.initialized = true;
            }
            self.init_wq.wake_all();
            return Ok(n);
        }

        // Unsolicited notifications (unique == 0) are accepted silently.
        if unique == 0 {
            return Ok(n);
        }

        let pending = self.st.lock().inflight.remove(&unique);
        if let Some(r) = pending {
            if error != 0 {
                r.complete(Err(fuse_errno(error)));
            } else {
                r.complete(Ok(body));
            }
        }
        Ok(n)
    }

    fn dev_poll(&self) -> u32 {
        let st = self.st.lock();
        if st.closed {
            return POLLERR | POLLHUP;
        }
        let mut m = POLLOUT | POLLWRNORM;
        if !st.pending.is_empty() {
            m |= POLLIN | POLLRDNORM;
        }
        m
    }
}

// ---------------- `/dev/fuse` char device ----------------

pub struct FuseDev {
    ino: u64,
    wq: Arc<WaitQueue>,
    conn: SpinLock<Option<Arc<FuseConn>>>,
}

impl FuseDev {
    pub fn open() -> Arc<dyn Inode> {
        Arc::new(Self { ino: alloc_ino(), wq: Arc::new(WaitQueue::new()), conn: SpinLock::new(None) })
    }

    fn attach(&self, conn: Arc<FuseConn>) -> KResult<()> {
        let mut g = self.conn.lock();
        if g.is_some() { return Err(EBUSY) }
        *g = Some(conn);
        Ok(())
    }

    fn conn(&self) -> Option<Arc<FuseConn>> {
        self.conn.lock().clone()
    }
}

impl Inode for FuseDev {
    fn stat(&self) -> Stat {
        Stat {
            dev: 5, ino: self.ino, mode: super::S_IFCHR | 0o666, nlink: 1,
            rdev: super::dev::mkdev(10, 229), blksize: 4096, ..Default::default()
        }
    }
    fn kind(&self) -> u32 { super::S_IFCHR }
    fn seekable(&self) -> bool { false }
    fn read_at(&self, _off: u64, buf: &mut IoBuf, file: Option<&File>) -> KResult<usize> {
        let nb = file.map(|f| f.nonblock()).unwrap_or(false);
        let Some(c) = self.conn() else { return Err(EPERM) };
        c.dev_read(buf, nb)
    }
    fn write_at(&self, _off: u64, src: &IoSrc, _file: Option<&File>) -> KResult<usize> {
        let Some(c) = self.conn() else { return Err(EPERM) };
        c.dev_write(src)
    }
    fn poll(&self, _file: &File) -> u32 {
        match self.conn() {
            Some(c) => c.dev_poll(),
            None => POLLOUT | POLLWRNORM,
        }
    }
    fn wait_queue(&self) -> Option<&WaitQueue> {
        Some(&self.wq)
    }
    fn on_close(&self, _flags: u32) {
        if let Some(c) = self.conn() {
            c.close();
        }
    }
    fn as_any(&self) -> &dyn Any { self }
}

// ---------------- FUSE VFS Inode ----------------

struct OpenHandles {
    fh: Option<u64>,
    writable: bool,
    refs: u32,
}

pub struct FuseInode {
    conn: Arc<FuseConn>,
    nodeid: u64,
    kind: u32,
    parent: Option<Weak<FuseInode>>,
    cached_stat: SpinLock<Stat>,
    handles: SpinLock<OpenHandles>,
    dir_entries: SpinLock<Vec<DirEntry>>,
    forgotten: AtomicBool,
    me: Weak<FuseInode>,
}

impl FuseInode {
    fn new(conn: Arc<FuseConn>, nodeid: u64, stat: Stat, parent: Option<&Arc<FuseInode>>, initial_fh: Option<(u64, bool)>) -> Arc<Self> {
        let kind = stat.mode & S_IFMT;
        let (fh, writable) = match initial_fh {
            Some((h, w)) => (Some(h), w),
            None => (None, false),
        };
        Arc::new_cyclic(|me| Self {
            conn,
            nodeid,
            kind,
            parent: parent.map(Arc::downgrade),
            cached_stat: SpinLock::new(stat),
            handles: SpinLock::new(OpenHandles { fh, writable, refs: 0 }),
            dir_entries: SpinLock::new(Vec::new()),
            forgotten: AtomicBool::new(false),
            me: me.clone(),
        })
    }

    pub fn conn(&self) -> &Arc<FuseConn> { &self.conn }
    pub fn owner_uid(&self) -> u32 { self.conn.owner_uid() }

    fn fetch_attr(&self) -> KResult<Stat> {
        let mut p = Vec::with_capacity(16);
        put_u32(&mut p, 0);
        put_u32(&mut p, 0);
        put_u64(&mut p, 0);
        let out = self.conn.call(FUSE_GETATTR, self.nodeid, &p)?;
        let st = decode_attr_out(&out, self.conn.dev_id).ok_or(EIO)?;
        *self.cached_stat.lock() = st;
        Ok(st)
    }

    fn ensure_open(&self, need_write: bool) -> KResult<u64> {
        {
            let h = self.handles.lock();
            if let Some(fh) = h.fh {
                if !need_write || h.writable {
                    return Ok(fh);
                }
            }
        }
        let flags = if need_write { O_RDWR } else { O_RDONLY };
        let mut p = Vec::with_capacity(8);
        put_u32(&mut p, flags);
        put_u32(&mut p, 0);
        let out = self.conn.call(FUSE_OPEN, self.nodeid, &p)?;
        if out.len() < 16 { return Err(EIO) }
        let fh = get_u64(&out, 0);
        let old_fh = {
            let mut h = self.handles.lock();
            if let Some(existing) = h.fh {
                if !need_write || h.writable {
                    // Another thread opened it concurrently; release our duplicate.
                    drop(h);
                    self.release_fh(fh, flags, false);
                    return Ok(existing);
                }
                let prev = h.fh.replace(fh);
                h.writable = true;
                prev
            } else {
                h.fh = Some(fh);
                h.writable = need_write;
                None
            }
        };
        if let Some(old) = old_fh {
            self.release_fh(old, O_RDONLY, false);
        }
        Ok(fh)
    }

    fn release_fh(&self, fh: u64, flags: u32, is_dir: bool) {
        let mut p = Vec::with_capacity(24);
        put_u64(&mut p, fh);
        put_u32(&mut p, flags);
        put_u32(&mut p, 0);
        put_u64(&mut p, 0);
        let op = if is_dir { FUSE_RELEASEDIR } else { FUSE_RELEASE };
        let _ = self.conn.call(op, self.nodeid, &p);
    }

    fn setattr_raw(&self, valid: u32, size: u64, mode: u32, uid: u32, gid: u32, atime: (i64, i64), mtime: (i64, i64)) -> KResult<()> {
        // struct fuse_setattr_in (88 bytes)
        let mut p = Vec::with_capacity(88);
        put_u32(&mut p, valid);
        put_u32(&mut p, 0); // padding
        put_u64(&mut p, 0); // fh
        put_u64(&mut p, size);
        put_u64(&mut p, 0); // lock_owner
        put_u64(&mut p, atime.0 as u64);
        put_u64(&mut p, mtime.0 as u64);
        put_u64(&mut p, 0); // ctime
        put_u32(&mut p, atime.1 as u32);
        put_u32(&mut p, mtime.1 as u32);
        put_u32(&mut p, 0); // ctimensec
        put_u32(&mut p, mode);
        put_u32(&mut p, 0); // unused4
        put_u32(&mut p, uid);
        put_u32(&mut p, gid);
        put_u32(&mut p, 0); // unused5
        let out = self.conn.call(FUSE_SETATTR, self.nodeid, &p)?;
        if let Some(st) = decode_attr_out(&out, self.conn.dev_id) {
            *self.cached_stat.lock() = st;
        }
        Ok(())
    }

    fn load_dir_snapshot(&self) -> KResult<Vec<DirEntry>> {
        let mut op_p = Vec::with_capacity(8);
        put_u32(&mut op_p, O_RDONLY);
        put_u32(&mut op_p, 0);
        let out = self.conn.call(FUSE_OPENDIR, self.nodeid, &op_p)?;
        if out.len() < 16 { return Err(EIO) }
        let fh = get_u64(&out, 0);

        let mut entries = Vec::new();
        let mut offset: u64 = 0;
        let mut res: KResult<()> = Ok(());
        for _ in 0..4096 {
            // struct fuse_read_in (40 bytes)
            let mut rp = Vec::with_capacity(40);
            put_u64(&mut rp, fh);
            put_u64(&mut rp, offset);
            put_u32(&mut rp, 65536);
            put_u32(&mut rp, 0);
            put_u64(&mut rp, 0);
            put_u32(&mut rp, 0);
            put_u32(&mut rp, 0);
            let chunk = match self.conn.call(FUSE_READDIR, self.nodeid, &rp) {
                Ok(c) => c,
                Err(e) => { res = Err(e); break; }
            };
            if chunk.is_empty() { break }
            let mut pos = 0usize;
            let mut progressed = false;
            while pos + 24 <= chunk.len() {
                let ino = get_u64(&chunk, pos);
                let next_off = get_u64(&chunk, pos + 8);
                let namelen = get_u32(&chunk, pos + 16) as usize;
                let typ = get_u32(&chunk, pos + 20) as u8;
                if pos + 24 + namelen > chunk.len() { break }
                let name = chunk[pos + 24..pos + 24 + namelen].to_vec();
                let aligned = (24 + namelen + 7) & !7;
                pos += aligned;
                offset = next_off;
                progressed = true;
                if name != b"." && name != b".." {
                    entries.push(DirEntry { ino, typ, name });
                }
            }
            if !progressed { break }
        }
        self.release_fh(fh, O_RDONLY, true);
        res?;
        Ok(entries)
    }
}

impl Drop for FuseInode {
    fn drop(&mut self) {
        if let Some(fh) = self.handles.lock().fh.take() {
            if self.kind != S_IFDIR {
                let mut p = Vec::with_capacity(24);
                put_u64(&mut p, fh);
                put_u32(&mut p, 0);
                put_u32(&mut p, 0);
                put_u64(&mut p, 0);
                self.conn.send_noreply(FUSE_RELEASE, self.nodeid, &p);
            }
        }
        if self.nodeid != FUSE_ROOT_ID && !self.forgotten.swap(true, Ordering::AcqRel) {
            let mut p = Vec::with_capacity(8);
            put_u64(&mut p, 1);
            self.conn.send_noreply(FUSE_FORGET, self.nodeid, &p);
        }
    }
}

impl Inode for FuseInode {
    fn stat(&self) -> Stat {
        match self.fetch_attr() {
            Ok(st) => st,
            Err(_) => *self.cached_stat.lock(),
        }
    }
    fn kind(&self) -> u32 { self.kind }
    fn seekable(&self) -> bool { self.kind == S_IFREG || self.kind == S_IFDIR }

    fn on_open(&self, flags: u32) -> KResult<()> {
        if self.kind == S_IFDIR { return Ok(()) }
        let acc = flags & O_ACCMODE;
        let need_write = acc == O_WRONLY || acc == O_RDWR;
        let _ = self.ensure_open(need_write)?;
        self.handles.lock().refs += 1;
        Ok(())
    }

    fn on_close(&self, flags: u32) {
        if self.kind == S_IFDIR { return }
        let to_release = {
            let mut h = self.handles.lock();
            h.refs = h.refs.saturating_sub(1);
            if h.refs == 0 {
                let w = h.writable;
                h.writable = false;
                h.fh.take().map(|fh| (fh, w))
            } else {
                None
            }
        };
        if let Some((fh, w)) = to_release {
            let mut fp = Vec::with_capacity(24);
            put_u64(&mut fp, fh);
            put_u32(&mut fp, 0);
            put_u32(&mut fp, 0);
            put_u64(&mut fp, 0);
            let _ = self.conn.call(FUSE_FLUSH, self.nodeid, &fp);
            self.release_fh(fh, if w { O_RDWR } else { flags & O_ACCMODE }, false);
        }
    }

    fn read_at(&self, off: u64, buf: &mut IoBuf, _file: Option<&File>) -> KResult<usize> {
        if self.kind == S_IFDIR { return Err(EISDIR) }
        let total = buf.len();
        if total == 0 { return Ok(0) }
        let fh = self.ensure_open(false)?;
        let max_chunk = (self.conn.max_write.load(Ordering::Acquire) as usize).max(65536);
        let mut done = 0usize;
        while done < total {
            let want = (total - done).min(max_chunk);
            let mut p = Vec::with_capacity(40);
            put_u64(&mut p, fh);
            put_u64(&mut p, off + done as u64);
            put_u32(&mut p, want as u32);
            put_u32(&mut p, 0);
            put_u64(&mut p, 0);
            put_u32(&mut p, 0);
            put_u32(&mut p, 0);
            let data = self.conn.call(FUSE_READ, self.nodeid, &p)?;
            if data.is_empty() { break }
            let n = data.len().min(want);
            buf.put(done, &data[..n])?;
            done += n;
            if n < want { break }
        }
        Ok(done)
    }

    fn write_at(&self, off: u64, src: &IoSrc, _file: Option<&File>) -> KResult<usize> {
        if self.kind == S_IFDIR { return Err(EISDIR) }
        let total = src.len();
        if total == 0 { return Ok(0) }
        let fh = self.ensure_open(true)?;
        let max_chunk = (self.conn.max_write.load(Ordering::Acquire) as usize).max(4096);
        let mut done = 0usize;
        while done < total {
            let want = (total - done).min(max_chunk);
            let mut p = vec![0u8; 40 + want];
            p[0..8].copy_from_slice(&fh.to_le_bytes());
            p[8..16].copy_from_slice(&(off + done as u64).to_le_bytes());
            p[16..20].copy_from_slice(&(want as u32).to_le_bytes());
            src.get(done, &mut p[40..40 + want])?;
            let out = self.conn.call(FUSE_WRITE, self.nodeid, &p)?;
            if out.len() < 4 { return Err(EIO) }
            let written = (get_u32(&out, 0) as usize).min(want);
            done += written;
            if written < want { break }
        }
        let end = off + done as u64;
        let mut st = self.cached_stat.lock();
        if end > st.size { st.size = end; }
        Ok(done)
    }

    fn get_page(&self, idx: u64) -> KResult<usize> {
        let pfn = crate::mm::frame::alloc_zeroed().ok_or(ENOMEM)?;
        let res = crate::mm::with_page_bytes_mut(pfn, |dst| {
            let mut ib = IoBuf::K(dst);
            self.read_at(idx * 4096, &mut ib, None).map(|_| ())
        });
        if let Err(e) = res {
            crate::mm::frame::free_pages(pfn, 0);
            return Err(e);
        }
        Ok(pfn)
    }

    fn truncate(&self, len: u64) -> KResult<()> {
        self.setattr_raw(FATTR_SIZE, len, 0, 0, 0, (0, 0), (0, 0))
    }

    fn set_mode(&self, mode: u32) -> KResult<()> {
        self.setattr_raw(FATTR_MODE, 0, mode, 0, 0, (0, 0), (0, 0))
    }

    fn set_owner(&self, uid: u32, gid: u32) -> KResult<()> {
        let mut valid = 0u32;
        if uid != u32::MAX { valid |= FATTR_UID; }
        if gid != u32::MAX { valid |= FATTR_GID; }
        if valid == 0 { return Ok(()) }
        self.setattr_raw(valid, 0, 0, uid, gid, (0, 0), (0, 0))
    }

    fn set_times(&self, atime: Option<(i64, i64)>, mtime: Option<(i64, i64)>) -> KResult<()> {
        let mut valid = 0u32;
        let a = if let Some(t) = atime { valid |= FATTR_ATIME; t } else { (0, 0) };
        let m = if let Some(t) = mtime { valid |= FATTR_MTIME; t } else { (0, 0) };
        if valid == 0 { return Ok(()) }
        self.setattr_raw(valid, 0, 0, 0, 0, a, m)
    }

    fn sync(&self) -> KResult<()> {
        let fh = match self.handles.lock().fh {
            Some(h) => h,
            None => return Ok(()),
        };
        let mut p = Vec::with_capacity(16);
        put_u64(&mut p, fh);
        put_u32(&mut p, 0);
        put_u32(&mut p, 0);
        // A server that does not implement FUSE_FSYNC (ENOSYS) has nothing to sync, as
        // on Linux (`fuse_fsync_common()`); any other error is the caller's.
        match self.conn.call(FUSE_FSYNC, self.nodeid, &p) {
            Ok(_) | Err(ENOSYS) => Ok(()),
            Err(e) => Err(e),
        }
    }

    fn lookup(&self, name: &[u8]) -> KResult<Arc<dyn Inode>> {
        if self.kind != S_IFDIR { return Err(ENOTDIR) }
        let mut p = Vec::with_capacity(name.len() + 1);
        p.extend_from_slice(name);
        p.push(0);
        let out = self.conn.call(FUSE_LOOKUP, self.nodeid, &p)?;
        let (nodeid, st) = decode_entry_out(&out, self.conn.dev_id).ok_or(ENOENT)?;
        if nodeid == 0 { return Err(ENOENT) }
        let parent = self.me.upgrade();
        Ok(FuseInode::new(self.conn.clone(), nodeid, st, parent.as_ref(), None))
    }

    fn create(&self, name: &[u8], mode: u32, rdev: u64) -> KResult<Arc<dyn Inode>> {
        if self.kind != S_IFDIR { return Err(ENOTDIR) }
        let parent = self.me.upgrade();
        if mode & S_IFMT == S_IFDIR {
            let mut p = Vec::with_capacity(8 + name.len() + 1);
            put_u32(&mut p, mode & 0o7777);
            put_u32(&mut p, 0);
            p.extend_from_slice(name);
            p.push(0);
            let out = self.conn.call(FUSE_MKDIR, self.nodeid, &p)?;
            let (nodeid, st) = decode_entry_out(&out, self.conn.dev_id).ok_or(EIO)?;
            return Ok(FuseInode::new(self.conn.clone(), nodeid, st, parent.as_ref(), None));
        }
        if mode & S_IFMT == S_IFREG || mode & S_IFMT == 0 {
            let mut p = Vec::with_capacity(16 + name.len() + 1);
            put_u32(&mut p, O_RDWR | super::O_CREAT);
            put_u32(&mut p, S_IFREG | (mode & 0o7777));
            put_u32(&mut p, 0);
            put_u32(&mut p, 0);
            p.extend_from_slice(name);
            p.push(0);
            match self.conn.call(FUSE_CREATE, self.nodeid, &p) {
                Ok(out) if out.len() >= 144 => {
                    let (nodeid, st) = decode_entry_out(&out[..128], self.conn.dev_id).ok_or(EIO)?;
                    let fh = get_u64(&out, 128);
                    return Ok(FuseInode::new(self.conn.clone(), nodeid, st, parent.as_ref(), Some((fh, true))));
                }
                Err(ENOSYS) => {
                    // Fallback to FUSE_MKNOD if daemon doesn't implement atomic CREATE.
                }
                Err(e) => return Err(e),
                Ok(_) => return Err(EIO),
            }
        }
        let mut p = Vec::with_capacity(16 + name.len() + 1);
        put_u32(&mut p, mode);
        put_u32(&mut p, rdev as u32);
        put_u32(&mut p, 0);
        put_u32(&mut p, 0);
        p.extend_from_slice(name);
        p.push(0);
        let out = self.conn.call(FUSE_MKNOD, self.nodeid, &p)?;
        let (nodeid, st) = decode_entry_out(&out, self.conn.dev_id).ok_or(EIO)?;
        Ok(FuseInode::new(self.conn.clone(), nodeid, st, parent.as_ref(), None))
    }

    fn unlink(&self, name: &[u8], dir: bool) -> KResult<()> {
        if self.kind != S_IFDIR { return Err(ENOTDIR) }
        let mut p = Vec::with_capacity(name.len() + 1);
        p.extend_from_slice(name);
        p.push(0);
        let _ = self.conn.call(if dir { FUSE_RMDIR } else { FUSE_UNLINK }, self.nodeid, &p)?;
        Ok(())
    }

    fn rename(&self, old: &[u8], newdir: &Arc<dyn Inode>, new: &[u8]) -> KResult<()> {
        let dst = newdir.as_any().downcast_ref::<FuseInode>().ok_or(EXDEV)?;
        if !Arc::ptr_eq(&self.conn, &dst.conn) { return Err(EXDEV) }
        let mut p = Vec::with_capacity(8 + old.len() + new.len() + 2);
        put_u64(&mut p, dst.nodeid);
        p.extend_from_slice(old);
        p.push(0);
        p.extend_from_slice(new);
        p.push(0);
        let _ = self.conn.call(FUSE_RENAME, self.nodeid, &p)?;
        Ok(())
    }

    fn link(&self, name: &[u8], target: &Arc<dyn Inode>) -> KResult<()> {
        let t = target.as_any().downcast_ref::<FuseInode>().ok_or(EXDEV)?;
        if !Arc::ptr_eq(&self.conn, &t.conn) { return Err(EXDEV) }
        let mut p = Vec::with_capacity(8 + name.len() + 1);
        put_u64(&mut p, t.nodeid);
        p.extend_from_slice(name);
        p.push(0);
        let _ = self.conn.call(FUSE_LINK, self.nodeid, &p)?;
        Ok(())
    }

    fn symlink(&self, name: &[u8], target: &[u8]) -> KResult<Arc<dyn Inode>> {
        if self.kind != S_IFDIR { return Err(ENOTDIR) }
        let mut p = Vec::with_capacity(name.len() + target.len() + 2);
        p.extend_from_slice(name);
        p.push(0);
        p.extend_from_slice(target);
        p.push(0);
        let out = self.conn.call(FUSE_SYMLINK, self.nodeid, &p)?;
        let (nodeid, st) = decode_entry_out(&out, self.conn.dev_id).ok_or(EIO)?;
        let parent = self.me.upgrade();
        Ok(FuseInode::new(self.conn.clone(), nodeid, st, parent.as_ref(), None))
    }

    fn readlink(&self) -> KResult<Vec<u8>> {
        if self.kind != S_IFLNK { return Err(EINVAL) }
        self.conn.call(FUSE_READLINK, self.nodeid, &[])
    }

    fn readdir(&self, pos: u64) -> KResult<Option<(DirEntry, u64)>> {
        if self.kind != S_IFDIR { return Err(ENOTDIR) }
        if pos == 0 {
            let snap = self.load_dir_snapshot()?;
            let mut g = self.dir_entries.lock();
            *g = snap;
        }
        let g = self.dir_entries.lock();
        let idx = pos as usize;
        if idx >= g.len() {
            return Ok(None);
        }
        let e = &g[idx];
        Ok(Some((DirEntry { ino: e.ino, typ: e.typ, name: e.name.clone() }, pos + 1)))
    }

    fn parent(&self) -> Option<Arc<dyn Inode>> {
        self.parent.as_ref().and_then(|w| w.upgrade()).map(|p| p as Arc<dyn Inode>)
    }

    fn fs_magic(&self) -> u64 { FUSE_SUPER_MAGIC }

    fn fs_stats(&self) -> Option<FsStats> {
        let out = self.conn.call(FUSE_STATFS, FUSE_ROOT_ID, &[]).ok()?;
        if out.len() < 80 { return None }
        let blocks = get_u64(&out, 0);
        let bfree = get_u64(&out, 8);
        let files = get_u64(&out, 24);
        let ffree = get_u64(&out, 32);
        let bsize = get_u32(&out, 40).max(4096) as u64;
        Some(FsStats { bsize, blocks, bfree, files, ffree, read_only: false })
    }

    fn as_any(&self) -> &dyn Any { self }
}

// ---------------- Mount / unmount helpers ----------------

/// Parse FUSE mount options (`fd=N,rootmode=040000,user_id=1000,group_id=1000,...`)
/// and attach a new `FuseConn` to the caller's `/dev/fuse` fd.
pub fn mount(data: &[u8], caller_uid: u32, caller_gid: u32) -> KResult<Arc<dyn Inode>> {
    let opts = core::str::from_utf8(data).map_err(|_| EINVAL)?;
    let mut fd: Option<i32> = None;
    let mut rootmode: u32 = S_IFDIR | 0o755;
    let mut uid = caller_uid;
    let mut gid = caller_gid;
    for part in opts.split(',') {
        let part = part.trim();
        if let Some(v) = part.strip_prefix("fd=") {
            fd = v.parse::<i32>().ok();
        } else if let Some(v) = part.strip_prefix("rootmode=") {
            if let Ok(m) = u32::from_str_radix(v, 8) {
                rootmode = m;
            }
        } else if let Some(v) = part.strip_prefix("user_id=") {
            if let Ok(u) = v.parse::<u32>() { uid = u; }
        } else if let Some(v) = part.strip_prefix("group_id=") {
            if let Ok(g) = v.parse::<u32>() { gid = g; }
        }
    }
    let fd = fd.ok_or(EINVAL)?;
    let f = crate::task::current().fdt().read().get(fd)?;
    let dev = f.inode.as_any().downcast_ref::<FuseDev>().ok_or(EINVAL)?;
    let conn = FuseConn::new(caller_uid, dev.wq.clone());
    dev.attach(conn.clone())?;
    conn.enqueue_init();
    let root_stat = Stat {
        dev: conn.dev_id,
        ino: FUSE_ROOT_ID,
        mode: if rootmode & S_IFMT == 0 { S_IFDIR | (rootmode & 0o7777) } else { rootmode },
        nlink: 2,
        uid,
        gid,
        blksize: 4096,
        ..Default::default()
    };
    let root = FuseInode::new(conn, FUSE_ROOT_ID, root_stat, None, None);
    let _ = dt_of(root_stat.mode);
    Ok(root)
}

/// Notify a FUSE connection on `umount()` so the userspace daemon receives
/// `FUSE_DESTROY` and exits cleanly.
pub fn on_umount(root: &Arc<dyn Inode>) {
    if let Some(fi) = root.as_any().downcast_ref::<FuseInode>() {
        fi.conn().destroy_and_close();
    }
}
