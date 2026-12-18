//! Linux-compatible `/dev/i2c-N` (major 89) driver backed by NVIDIA OpenRM's
//! `rm_i2c_transfer()`, exposing GPU display DDC/CI and EDID I2C buses to
//! userspace (`ferrite-settings`, `ddcutil`, etc.).
use alloc::boxed::Box;
use alloc::format;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::any::Any;
use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use crate::errno::*;
use crate::fs::{alloc_ino, File, Inode, IoBuf, IoSrc, Stat, S_IFCHR, S_IFDIR, S_IFREG};
use crate::mm::uaccess;
use crate::sync::{Once, SpinLock};
use super::layout::{NV_I2C_CMD_READ, NV_I2C_CMD_WRITE, NV_OK};
use super::os::NvStatus;

pub const I2C_MAJOR: u64 = 89;

const I2C_RETRIES: u32 = 0x0701;
const I2C_TIMEOUT: u32 = 0x0702;
const I2C_SLAVE: u32 = 0x0703;
const I2C_TENBIT: u32 = 0x0704;
const I2C_FUNCS: u32 = 0x0705;
const I2C_SLAVE_FORCE: u32 = 0x0706;
const I2C_RDWR: u32 = 0x0707;

const I2C_M_RD: u16 = 0x0001;
const I2C_FUNC_I2C: u64 = 0x0000_0001;
const MAX_I2C_MSG_LEN: usize = 512;
const MAX_I2C_RDWR_MSGS: usize = 42;

unsafe extern "C" {
    fn rm_i2c_transfer(
        sp: *mut c_void,
        nv: *mut c_void,
        adapter: *mut c_void,
        cmd: u32,
        addr: u8,
        reg: u8,
        len: u32,
        data: *mut u8,
    ) -> NvStatus;
}

struct NvI2cAdapter {
    index: u32,
    port: u32,
    nv: *mut c_void,
    active: AtomicBool,
}
unsafe impl Send for NvI2cAdapter {}
unsafe impl Sync for NvI2cAdapter {}

static ADAPTERS: SpinLock<Vec<&'static NvI2cAdapter>> = SpinLock::new(Vec::new());
static I2C_SYSFS_DEVS: Once<Arc<dyn Inode>> = Once::new();

#[repr(C)]
#[derive(Clone, Copy)]
struct LinuxI2cRdwrData {
    msgs: u64,
    nmsgs: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LinuxI2cMsg {
    addr: u16,
    flags: u16,
    len: u16,
    _pad: u16,
    buf: u64,
}

struct I2cFile {
    ino: u64,
    rdev: u64,
    adapter: &'static NvI2cAdapter,
    slave_addr: AtomicU32,
}

impl I2cFile {
    fn xfer(&self, is_read: bool, addr: u8, buf: &mut [u8]) -> KResult<()> {
        if !self.adapter.active.load(Ordering::Acquire) {
            return Err(ENODEV);
        }
        let cmd = if is_read { NV_I2C_CMD_READ } else { NV_I2C_CMD_WRITE };
        let adapter_ptr = self.adapter as *const NvI2cAdapter as *mut c_void;
        let st = unsafe {
            rm_i2c_transfer(
                core::ptr::null_mut(),
                self.adapter.nv,
                adapter_ptr,
                cmd,
                addr & 0x7f,
                0,
                buf.len() as u32,
                if buf.is_empty() { core::ptr::null_mut() } else { buf.as_mut_ptr() },
            )
        };
        if st == NV_OK { Ok(()) } else { Err(EIO) }
    }
}

impl Inode for I2cFile {
    fn stat(&self) -> Stat {
        Stat {
            dev: 5,
            ino: self.ino,
            mode: S_IFCHR | 0o666,
            nlink: 1,
            rdev: self.rdev,
            blksize: 4096,
            ..Default::default()
        }
    }
    fn kind(&self) -> u32 { S_IFCHR }
    fn seekable(&self) -> bool { false }
    fn as_any(&self) -> &dyn Any { self }

    fn read_at(&self, _off: u64, buf: &mut IoBuf, _file: Option<&File>) -> KResult<usize> {
        let addr = self.slave_addr.load(Ordering::Relaxed);
        if addr == 0 || addr > 0x7f {
            return Err(EINVAL);
        }
        let len = buf.len().min(MAX_I2C_MSG_LEN);
        if len == 0 {
            return Ok(0);
        }
        let mut kbuf = vec![0u8; len];
        self.xfer(true, addr as u8, &mut kbuf)?;
        buf.put(0, &kbuf)?;
        Ok(len)
    }

    fn write_at(&self, _off: u64, src: &IoSrc, _file: Option<&File>) -> KResult<usize> {
        let addr = self.slave_addr.load(Ordering::Relaxed);
        if addr == 0 || addr > 0x7f {
            return Err(EINVAL);
        }
        let len = src.len().min(MAX_I2C_MSG_LEN);
        if len == 0 {
            return Ok(0);
        }
        let mut kbuf = vec![0u8; len];
        src.get(0, &mut kbuf)?;
        self.xfer(false, addr as u8, &mut kbuf)?;
        Ok(len)
    }

    fn ioctl(&self, _file: &File, cmd: u32, arg: u64) -> KResult<i64> {
        match cmd {
            I2C_SLAVE | I2C_SLAVE_FORCE => {
                if arg > 0x7f {
                    return Err(EINVAL);
                }
                self.slave_addr.store(arg as u32, Ordering::Relaxed);
                Ok(0)
            }
            I2C_TENBIT => {
                if arg != 0 { return Err(EINVAL); }
                Ok(0)
            }
            I2C_RETRIES | I2C_TIMEOUT => Ok(0),
            I2C_FUNCS => {
                uaccess::write(arg, &I2C_FUNC_I2C)?;
                Ok(0)
            }
            I2C_RDWR => {
                let rdwr: LinuxI2cRdwrData = uaccess::read(arg)?;
                let n = rdwr.nmsgs as usize;
                if n == 0 || n > MAX_I2C_RDWR_MSGS {
                    return Err(EINVAL);
                }
                let mut msgs = Vec::with_capacity(n);
                for i in 0..n {
                    let m: LinuxI2cMsg = uaccess::read(rdwr.msgs + (i * core::mem::size_of::<LinuxI2cMsg>()) as u64)?;
                    if m.len as usize > MAX_I2C_MSG_LEN {
                        return Err(EINVAL);
                    }
                    msgs.push(m);
                }
                for m in &msgs {
                    let is_read = (m.flags & I2C_M_RD) != 0;
                    let len = m.len as usize;
                    let mut kbuf = vec![0u8; len];
                    if !is_read && len > 0 {
                        uaccess::copy_from_user(&mut kbuf, m.buf)?;
                    }
                    self.xfer(is_read, (m.addr & 0x7f) as u8, &mut kbuf)?;
                    if is_read && len > 0 {
                        uaccess::copy_to_user(m.buf, &kbuf)?;
                    }
                }
                Ok(n as i64)
            }
            _ => Err(ENOTTY),
        }
    }
}

fn open_i2c(rdev: u64) -> KResult<Arc<dyn Inode>> {
    let minor = crate::fs::dev::minor(rdev) as u32;
    let g = ADAPTERS.lock();
    let adapter = g.iter().copied().find(|a| a.index == minor).ok_or(ENODEV)?;
    if !adapter.active.load(Ordering::Acquire) {
        return Err(ENODEV);
    }
    Ok(Arc::new(I2cFile {
        ino: alloc_ino(),
        rdev,
        adapter,
        slave_addr: AtomicU32::new(0),
    }))
}

pub fn init() {
    crate::fs::dev::register_chrdev(I2C_MAJOR, "i2c", open_i2c);
    if let Ok(bus) = crate::sysfs::root().lookup(b"bus") {
        let i2c_bus = bus.lookup(b"i2c").or_else(|_| bus.create(b"i2c", S_IFDIR | 0o755, 0));
        if let Ok(b) = i2c_bus {
            if let Ok(devs) = b.lookup(b"devices").or_else(|_| b.create(b"devices", S_IFDIR | 0o755, 0)) {
                let _ = I2C_SYSFS_DEVS.set(devs);
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_i2c_add_adapter(nv: *mut c_void, port: u32) -> *mut c_void {
    if nv.is_null() {
        return core::ptr::null_mut();
    }
    let (idx, ptr) = {
        let mut g = ADAPTERS.lock();
        let idx = g.len() as u32;
        if idx >= 64 {
            return core::ptr::null_mut();
        }
        let adapter: &'static NvI2cAdapter = Box::leak(Box::new(NvI2cAdapter {
            index: idx,
            port,
            nv,
            active: AtomicBool::new(true),
        }));
        g.push(adapter);
        (idx, adapter as *const NvI2cAdapter as *mut c_void)
    };

    let dev_name = format!("i2c-{idx}");
    let _ = crate::fs::dev::mknod(
        dev_name.as_bytes(),
        S_IFCHR | 0o666,
        crate::fs::dev::mkdev(I2C_MAJOR, idx as u64),
    );
    if let Some(devs) = I2C_SYSFS_DEVS.try_get() {
        if let Ok(d) = devs.create(dev_name.as_bytes(), S_IFDIR | 0o755, 0) {
            if let Ok(f) = d.create(b"name", S_IFREG | 0o444, 0) {
                let s = format!("NVIDIA i2c adapter {port}\n");
                let _ = f.write_at(0, &IoSrc::K(s.as_bytes()), None);
            }
        }
    }
    ptr
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_i2c_del_adapter(_nv: *mut c_void, data: *mut c_void) {
    if data.is_null() {
        return;
    }
    let g = ADAPTERS.lock();
    for a in g.iter() {
        if (*a as *const NvI2cAdapter as *mut c_void) == data {
            a.active.store(false, Ordering::Release);
            break;
        }
    }
}
