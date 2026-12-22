//! Raw liburing-backed O_DIRECT file reader with registered pinned buffers.
//!
//! All struct layout lives in the C shim (`csrc/uring_shim.c`), so this file
//! only sees the small C ABI and never mirrors `io_uring_sqe`/`io_uring_params`.

use crate::StoreError;
use std::ffi::{c_int, c_uint, c_void, CString};
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

extern "C" {
    fn nchk_uring_new(entries: c_uint) -> *mut c_void;
    fn nchk_uring_free(ring: *mut c_void);
    fn nchk_uring_register_file(ring: *mut c_void, fd: c_int) -> c_int;
    fn nchk_uring_register_buffers(
        ring: *mut c_void,
        addrs: *const u64,
        lens: *const u64,
        n: c_uint,
    ) -> c_int;
    fn nchk_uring_submit_reads_fixed(
        ring: *mut c_void,
        fd: c_int,
        offsets: *const u64,
        lens: *const u32,
        addrs: *const u64,
        buf_indices: *const u32,
        user_data: *const u64,
        n: c_uint,
    ) -> c_int;
    fn nchk_uring_submit_reads_plain(
        ring: *mut c_void,
        fd: c_int,
        offsets: *const u64,
        lens: *const u32,
        addrs: *const u64,
        user_data: *const u64,
        n: c_uint,
    ) -> c_int;
    fn nchk_uring_wait_cqe(ring: *mut c_void, user_data: *mut u64, res: *mut i32) -> c_int;
    fn nchk_uring_peek_cqe(ring: *mut c_void, user_data: *mut u64, res: *mut i32) -> c_int;
    fn nchk_uring_drain_cqes(
        ring: *mut c_void,
        out_ud: *mut u64,
        out_res: *mut i32,
        max_n: c_uint,
    ) -> c_int;
}

fn c_err(rc: c_int) -> StoreError {
    StoreError::Io(io::Error::from_raw_os_error(-rc))
}

#[derive(Debug, Clone, Copy)]
pub struct ReadReq {
    pub offset: u64,
    pub len: u32,
    /// Index into the registered buffer table.
    pub dst_buf_idx: u32,
    pub user_data: u64,
}

#[derive(Debug, Clone, Copy)]
struct RegisteredBuf {
    addr: usize,
    len: usize,
}

/// O_DIRECT file + io_uring with registered pinned buffers.
pub struct IoUringFile {
    ring: *mut c_void,
    fd: c_int,
    entries: u32,
    buffers: Vec<RegisteredBuf>,
    /// True after `IORING_REGISTER_BUFFERS` succeeds; false when using the
    /// plain `IORING_OP_READ` fallback into the same pinned buffers.
    kernel_registered: bool,
    /// True after `IORING_REGISTER_FILES` succeeds for the `.nchk` fd; submissions
    /// then use `IOSQE_FIXED_FILE` (index 0) instead of a regular fd.
    file_registered: bool,
}

// The ring/file are only touched from the owning thread; Send lets the store
// move between threads when the caller guarantees no concurrent access.
unsafe impl Send for IoUringFile {}

impl IoUringFile {
    /// Open `path` with `O_RDONLY | O_DIRECT | O_CLOEXEC` and set up a ring
    /// with the given queue depth.
    pub fn open_direct(path: impl AsRef<Path>, entries: u32) -> Result<Self, StoreError> {
        let entries = entries.max(1);
        let cpath = CString::new(path.as_ref().as_os_str().as_bytes())
            .map_err(|_| StoreError::Invalid("path contains NUL".into()))?;
        let fd = unsafe {
            libc::open(
                cpath.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECT | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(StoreError::Io(io::Error::last_os_error()));
        }
        let ring = unsafe { nchk_uring_new(entries as c_uint) };
        if ring.is_null() {
            let err = io::Error::last_os_error();
            unsafe {
                libc::close(fd);
            }
            return Err(StoreError::Io(err));
        }
        // Register the `.nchk` fd so SQEs can use IOSQE_FIXED_FILE; if the
        // kernel rejects registration, transparently keep using the regular fd.
        let file_registered = unsafe { nchk_uring_register_file(ring, fd) } == 0;
        Ok(IoUringFile {
            ring,
            fd,
            entries,
            buffers: Vec::new(),
            kernel_registered: false,
            file_registered,
        })
    }

    pub fn entries(&self) -> u32 {
        self.entries
    }

    pub fn registered_count(&self) -> usize {
        self.buffers.len()
    }

    pub fn registered_len(&self, idx: usize) -> Option<usize> {
        self.buffers.get(idx).map(|b| b.len)
    }

    pub fn registered_addr(&self, idx: usize) -> Option<*const u8> {
        self.buffers.get(idx).map(|b| b.addr as *const u8)
    }

    pub fn is_kernel_registered(&self) -> bool {
        self.kernel_registered
    }

    pub fn is_file_registered(&self) -> bool {
        self.file_registered
    }

    /// Register 4K-aligned buffers with `IORING_REGISTER_BUFFERS`. Each entry
    /// becomes one fixed-buffer slot addressable by `dst_buf_idx`.
    pub fn register_buffers(&mut self, addrs: &[*const u8], lens: &[usize]) -> Result<(), StoreError> {
        if self.buffer_table_ready() {
            return Err(StoreError::Invalid(
                "buffers already registered on this ring".into(),
            ));
        }
        self.validate_buffers(addrs, lens)?;
        let rc = self.kernel_register(addrs, lens);
        if rc < 0 {
            return Err(c_err(rc));
        }
        self.store_buffer_table(addrs, lens);
        self.kernel_registered = true;
        Ok(())
    }

    /// Try `IORING_REGISTER_BUFFERS` over the pinned RAM slots. If the kernel
    /// rejects it with `ENOMEM` because RLIMIT_MEMLOCK is smaller than the
    /// arena, keep the buffer table and transparently fall back to
    /// `IORING_OP_READ` into the same zero-copy pinned slots. Returns true if
    /// fixed-buffer registration succeeded.
    pub fn register_buffers_or_fallback(
        &mut self,
        addrs: &[*const u8],
        lens: &[usize],
    ) -> Result<bool, StoreError> {
        if self.buffer_table_ready() {
            return Err(StoreError::Invalid(
                "buffers already registered on this ring".into(),
            ));
        }
        self.validate_buffers(addrs, lens)?;
        let rc = self.kernel_register(addrs, lens);
        if rc == -libc::ENOMEM {
            self.store_buffer_table(addrs, lens);
            self.kernel_registered = false;
            return Ok(false);
        }
        if rc < 0 {
            return Err(c_err(rc));
        }
        self.store_buffer_table(addrs, lens);
        self.kernel_registered = true;
        Ok(true)
    }

    fn buffer_table_ready(&self) -> bool {
        !self.buffers.is_empty() || self.kernel_registered
    }

    fn validate_buffers(&self, addrs: &[*const u8], lens: &[usize]) -> Result<(), StoreError> {
        if addrs.is_empty() || addrs.len() != lens.len() {
            return Err(StoreError::Invalid(
                "register_buffers: empty or length mismatch".into(),
            ));
        }
        for (&a, &l) in addrs.iter().zip(lens) {
            if a.is_null() || l == 0 {
                return Err(StoreError::Invalid("null/zero registered buffer".into()));
            }
            if !(a as usize).is_multiple_of(4096) || l % 4096 != 0 {
                return Err(StoreError::Invalid(format!(
                    "registered buffer must be 4K aligned: addr={:p} len={l}",
                    a
                )));
            }
        }
        Ok(())
    }

    fn kernel_register(&self, addrs: &[*const u8], lens: &[usize]) -> c_int {
        let raw_addrs: Vec<u64> = addrs.iter().map(|p| *p as usize as u64).collect();
        let raw_lens: Vec<u64> = lens.iter().map(|l| *l as u64).collect();
        unsafe {
            nchk_uring_register_buffers(
                self.ring,
                raw_addrs.as_ptr(),
                raw_lens.as_ptr(),
                addrs.len() as c_uint,
            )
        }
    }

    fn store_buffer_table(&mut self, addrs: &[*const u8], lens: &[usize]) {
        self.buffers = addrs
            .iter()
            .zip(lens)
            .map(|(p, l)| RegisteredBuf {
                addr: *p as usize,
                len: *l,
            })
            .collect();
    }

    /// Batch submit fixed-buffer reads. Returns the number of SQEs accepted
    /// (non-blocking; if the ring is full a prefix may be returned and the
    /// caller must resubmit the remainder after waiting for completions).
    pub fn submit_reads(&mut self, reads: &[ReadReq]) -> Result<usize, StoreError> {
        if reads.is_empty() {
            return Ok(0);
        }
        if self.buffers.is_empty() {
            return Err(StoreError::Invalid(
                "submit_reads requires registered buffers".into(),
            ));
        }
        use smallvec::SmallVec;
        let mut offsets = SmallVec::<[u64; 80]>::with_capacity(reads.len());
        let mut lens = SmallVec::<[u32; 80]>::with_capacity(reads.len());
        let mut addrs = SmallVec::<[u64; 80]>::with_capacity(reads.len());
        let mut idxs = SmallVec::<[u32; 80]>::with_capacity(reads.len());
        let mut uds = SmallVec::<[u64; 80]>::with_capacity(reads.len());
        for r in reads {
            let reg = self.buffers.get(r.dst_buf_idx as usize).ok_or_else(|| {
                StoreError::Invalid(format!(
                    "dst_buf_idx {} >= registered {}",
                    r.dst_buf_idx,
                    self.buffers.len()
                ))
            })?;
            if r.offset % 4096 != 0 || !(r.len as usize).is_multiple_of(4096) {
                return Err(StoreError::Invalid(format!(
                    "O_DIRECT request not 4K aligned: offset={} len={}",
                    r.offset, r.len
                )));
            }
            if r.len as usize > reg.len {
                return Err(StoreError::Invalid(format!(
                    "read len {} exceeds registered buffer {} len {}",
                    r.len, r.dst_buf_idx, reg.len
                )));
            }
            offsets.push(r.offset);
            lens.push(r.len);
            addrs.push(reg.addr as u64);
            idxs.push(r.dst_buf_idx);
            uds.push(r.user_data);
        }
        let rc = if self.kernel_registered {
            unsafe {
                nchk_uring_submit_reads_fixed(
                    self.ring,
                    self.fd,
                    offsets.as_ptr(),
                    lens.as_ptr(),
                    addrs.as_ptr(),
                    idxs.as_ptr(),
                    uds.as_ptr(),
                    reads.len() as c_uint,
                )
            }
        } else {
            unsafe {
                nchk_uring_submit_reads_plain(
                    self.ring,
                    self.fd,
                    offsets.as_ptr(),
                    lens.as_ptr(),
                    addrs.as_ptr(),
                    uds.as_ptr(),
                    reads.len() as c_uint,
                )
            }
        };
        if rc < 0 {
            return Err(c_err(rc));
        }
        Ok(rc as usize)
    }

    /// Convenience wrapper for `&[(offset, len, dst_buf_idx)]`; `user_data`
    /// is set to `dst_buf_idx as u64`.
    pub fn submit_reads_simple(&mut self, reads: &[(u64, u32, u32)]) -> Result<usize, StoreError> {
        let reqs: Vec<ReadReq> = reads
            .iter()
            .map(|&(offset, len, dst)| ReadReq {
                offset,
                len,
                dst_buf_idx: dst,
                user_data: dst as u64,
            })
            .collect();
        self.submit_reads(&reqs)
    }

    /// Block until one completion is available; returns `(user_data, res)`.
    pub fn wait_cqe(&mut self) -> Result<(u64, i32), StoreError> {
        let mut ud: u64 = 0;
        let mut res: i32 = 0;
        let rc = unsafe { nchk_uring_wait_cqe(self.ring, &mut ud, &mut res) };
        if rc < 0 {
            return Err(c_err(rc));
        }
        Ok((ud, res))
    }

    /// Batch-drain ready CQEs with a single CQ advance. Returns the number of
    /// completions written into `out_ud`/`out_res` (0 when the CQ is empty).
    pub fn drain_cqes(
        &mut self,
        out_ud: &mut [u64],
        out_res: &mut [i32],
    ) -> Result<usize, StoreError> {
        if out_ud.len() != out_res.len() {
            return Err(StoreError::Invalid(
                "drain_cqes: output slice length mismatch".into(),
            ));
        }
        if out_ud.is_empty() {
            return Ok(0);
        }
        let rc = unsafe {
            nchk_uring_drain_cqes(
                self.ring,
                out_ud.as_mut_ptr(),
                out_res.as_mut_ptr(),
                out_ud.len() as c_uint,
            )
        };
        if rc < 0 {
            return Err(c_err(rc));
        }
        Ok(rc as usize)
    }

    /// Non-blocking completion poll; `Ok(None)` when the CQ is empty.
    pub fn peek_cqe(&mut self) -> Result<Option<(u64, i32)>, StoreError> {
        let mut ud: u64 = 0;
        let mut res: i32 = 0;
        let rc = unsafe { nchk_uring_peek_cqe(self.ring, &mut ud, &mut res) };
        if rc < 0 {
            return Err(c_err(rc));
        }
        if rc == 0 {
            Ok(None)
        } else {
            Ok(Some((ud, res)))
        }
    }

    pub fn file_size(&self) -> Result<u64, StoreError> {
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::fstat(self.fd, &mut st) };
        if rc != 0 {
            return Err(StoreError::Io(io::Error::last_os_error()));
        }
        Ok(st.st_size as u64)
    }
}

impl Drop for IoUringFile {
    fn drop(&mut self) {
        if !self.ring.is_null() {
            unsafe {
                nchk_uring_free(self.ring);
            }
            self.ring = std::ptr::null_mut();
        }
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
            self.fd = -1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{alloc_zeroed, dealloc, Layout};

    /// Regression test for `nemochonk serve`: the server creates and prewarms
    /// the io_uring ring on the main thread, then submits NVMe reads from HTTP
    /// worker threads under `Mutex<Engine>`. `IORING_SETUP_SINGLE_ISSUER` fails
    /// on the second thread with `-EEXIST` (`os error 17`).
    #[test]
    fn io_uring_file_submits_from_different_thread_without_eexist() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!(
            "nchk_uring_xthread_{}.bin",
            std::process::id()
        ));
        let mut payload = vec![0u8; 8192];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(31).wrapping_add(7);
        }
        std::fs::write(&path, &payload).unwrap();

        let layout = Layout::from_size_align(4096, 4096).unwrap();
        let buf = unsafe { alloc_zeroed(layout) };
        assert!(!buf.is_null());
        let buf_addr = buf as usize;

        let res = std::panic::catch_unwind(|| {
            let mut f = IoUringFile::open_direct(&path, 8).unwrap();
            let _ = f.register_buffers_or_fallback(&[buf_addr as *const u8], &[4096]).unwrap();
            // First submission on creator thread (like prewarm_store).
            f.submit_reads_simple(&[(0, 4096, 0)]).unwrap();
            let (ud, n) = f.wait_cqe().unwrap();
            assert_eq!(ud, 0);
            assert_eq!(n, 4096);
            let slice0 = unsafe { std::slice::from_raw_parts(buf_addr as *const u8, 4096) };
            assert_eq!(slice0, &payload[..4096]);

            // Move to a worker thread and submit again (like nemochonk serve).
            let handle = std::thread::spawn(move || {
                f.submit_reads_simple(&[(4096, 4096, 0)]).unwrap();
                let (ud2, n2) = f.wait_cqe().unwrap();
                assert_eq!(ud2, 0);
                assert_eq!(n2, 4096);
            });
            handle.join().unwrap();
            let slice1 = unsafe { std::slice::from_raw_parts(buf_addr as *const u8, 4096) };
            assert_eq!(slice1, &payload[4096..8192]);
        });

        unsafe { dealloc(buf, layout) };
        let _ = std::fs::remove_file(&path);
        res.unwrap();
    }
}
