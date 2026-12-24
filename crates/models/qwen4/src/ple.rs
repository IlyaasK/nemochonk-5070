//! Layer-1 Async `pread`/`O_DIRECT` NVMe PLE (Per-Layer N-gram Embedding) lookup engine.
//!
//! `model-00001-of-00004.safetensors` (`20.480 GB`) contains EXCLUSIVELY the 128 FP8 E4M3
//! n-gram shards (`1,250,028 x 128` bytes each) + scalar `weight_scale = 0.005126953125`.
//! Instead of loading 19.07 GiB into RAM, each token requires ONLY `16 * 128 B = 2 KiB`
//! of random NVMe reads, launched asynchronously BEFORE Layer 0 so latency is 100% hidden
//! behind Layer 0 GDN + MoE!

use crate::config::{
    qwen4_token_ids, DEFAULT_PLE_HEAD_VOCAB_SIZES, DEFAULT_PLE_MULTIPLIERS,
    DEFAULT_PLE_WEIGHT_SCALE,
};
use nemochonk_model::{ModelError, Result};
use nemochonk_quant_lowbit::exl3::{decode_exl3_ngram_row_f32, EXL3_NGRAM_ROW_DIM_QWEN4};
use nemochonk_quant_lowbit::lamq::f16_bits_to_f32;
use nemochonk_store::nvfp4_cpu::E4M3_TO_F32;
use serde_json::Value;
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::BTreeMap;
use std::ffi::CString;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

pub const PLE_NUM_SHARDS: usize = 128;
pub const PLE_SHARD_ROWS: usize = 1_250_028;
pub const PLE_HEAD_DIM: usize = 128;
pub const PLE_NUM_HEADS: usize = 16;
pub const PLE_EMBED_DIM: usize = PLE_NUM_HEADS * PLE_HEAD_DIM; // 2048

/// Rolling n-gram history state (initialized to `[eos, eos]`, resets AFTER each EOS `<|endoftext|> = 248044`,
/// matching official `Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos` bit-for-bit!).
#[derive(Debug, Clone, Copy)]
pub struct PleNgramState {
    pub prev1: u32,
    pub prev2: u32,
    pub eos_token_id: u32,
}

impl Default for PleNgramState {
    fn default() -> Self {
        Self::new(qwen4_token_ids::ENDOFTEXT)
    }
}

impl PleNgramState {
    pub fn new(eos_token_id: u32) -> Self {
        PleNgramState {
            prev1: eos_token_id,
            prev2: eos_token_id,
            eos_token_id,
        }
    }

    pub fn reset(&mut self) {
        self.prev1 = self.eos_token_id;
        self.prev2 = self.eos_token_id;
    }

    /// Advance state with token `tok` and return `(shifted[0], shifted[1], shifted[2])` for hashing.
    /// Per official `_shift_right_ignore_eos`, an EOS token itself still sees prior tokens in its segment,
    /// and resets `prev1`/`prev2` to `eos_reset_token` for the FOLLOWING token.
    pub fn step(&mut self, tok: u32, eos_reset_token: u32) -> (u32, u32, u32) {
        let out = (tok, self.prev1, self.prev2);
        if tok == eos_reset_token {
            self.prev1 = eos_reset_token;
            self.prev2 = eos_reset_token;
        } else {
            self.prev2 = self.prev1;
            self.prev1 = tok;
        }
        out
    }
}

/// Deterministic hash parameters loaded from `layers.1.ple.ple_embedding.*`.
#[derive(Debug, Clone)]
pub struct PleHashParams {
    pub multipliers: [i64; 3],
    pub head_offsets: [i64; PLE_NUM_HEADS],
    pub head_vocab_sizes: [i64; PLE_NUM_HEADS],
    pub weight_scale: f32,
    pub eos_reset_token: u32,
    pub shard_rows: usize,
}

impl Default for PleHashParams {
    fn default() -> Self {
        let mut offsets = [0i64; PLE_NUM_HEADS];
        let mut acc = 0i64;
        for (i, &sz) in DEFAULT_PLE_HEAD_VOCAB_SIZES.iter().enumerate() {
            offsets[i] = acc;
            acc += sz;
        }
        PleHashParams {
            multipliers: DEFAULT_PLE_MULTIPLIERS,
            head_offsets: offsets,
            head_vocab_sizes: DEFAULT_PLE_HEAD_VOCAB_SIZES,
            weight_scale: DEFAULT_PLE_WEIGHT_SCALE,
            eos_reset_token: qwen4_token_ids::ENDOFTEXT,
            shard_rows: PLE_SHARD_ROWS,
        }
    }
}

impl PleHashParams {
    /// Compute the 16 `(shard_id, local_row)` lookup addresses for `(tok, prev1, prev2)`,
    /// matching official `Qwen4MoeTextNGramEmbedding.forward` bit-for-bit:
    /// - Heads `0..8` (bigrams):  `((t0 * m0) ^ (t1 * m1)) % vocab[h] + offset[h]`
    /// - Heads `8..16` (trigrams): `((t0 * m0) ^ (t1 * m1) ^ (t2 * m2)) % vocab[h] + offset[h]`
    pub fn compute_rows(&self, tok: u32, prev1: u32, prev2: u32) -> [(usize, usize); PLE_NUM_HEADS] {
        let m0 = self.multipliers[0] as u64;
        let m1 = self.multipliers[1] as u64;
        let m2 = self.multipliers[2] as u64;
        let t0 = tok as u64;
        let t1 = prev1 as u64;
        let t2 = prev2 as u64;

        let bigram = t0.wrapping_mul(m0) ^ t1.wrapping_mul(m1);
        let trigram = bigram ^ t2.wrapping_mul(m2);

        let mut out = [(0usize, 0usize); PLE_NUM_HEADS];
        for (h, slot) in out.iter_mut().enumerate() {
            let vocab = self.head_vocab_sizes[h].max(1) as u64;
            let mixed = if h < 8 { bigram } else { trigram };
            let local = (mixed % vocab) as i64;
            let global_row = (self.head_offsets[h] + local) as usize;
            let shard = (global_row / self.shard_rows).min(PLE_NUM_SHARDS - 1);
            let row_in_shard = global_row % self.shard_rows;
            *slot = (shard, row_in_shard);
        }
        out
    }
}

/// Parsed byte offsets of the 128 FP8 shards inside `model-00001-of-00004.safetensors`.
#[derive(Debug, Clone)]
pub struct PleShardLayout {
    pub file_path: PathBuf,
    /// Absolute byte offset in the file for each `shard_{0..127}.weight`.
    pub shard_offsets: [u64; PLE_NUM_SHARDS],
    pub weight_scale: f32,
}

impl PleShardLayout {
    /// Parse ONLY the safetensors header of `shard1_path` (never mmaps the 20.48 GB payload!).
    pub fn parse_header(shard1_path: impl AsRef<Path>) -> Result<Self> {
        let path = shard1_path.as_ref().to_path_buf();
        let mut f = File::open(&path)?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        let mut hdr_bytes = vec![0u8; header_len];
        f.read_exact(&mut hdr_bytes)?;
        let data_base = 8u64 + header_len as u64;

        let mut map: BTreeMap<String, Value> = serde_json::from_slice(&hdr_bytes)?;
        map.remove("__metadata__");

        let mut shard_offsets = [0u64; PLE_NUM_SHARDS];
        for (i, slot) in shard_offsets.iter_mut().enumerate() {
            let key = format!(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
            );
            let entry = map
                .get(&key)
                .ok_or_else(|| ModelError::NotFound(format!("PLE shard tensor {key}")))?;
            let start = entry
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .and_then(|a| a.first())
                .and_then(|v| v.as_u64())
                .ok_or_else(|| ModelError::Invalid(format!("bad data_offsets for {key}")))?;
            *slot = data_base + start;
        }

        let scale_key =
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
        let weight_scale = if let Some(entry) = map.get(scale_key) {
            let start = entry
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .and_then(|a| a.first())
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            f.seek(SeekFrom::Start(data_base + start))?;
            let mut sb = [0u8; 4];
            f.read_exact(&mut sb)?;
            f32::from_le_bytes(sb)
        } else {
            DEFAULT_PLE_WEIGHT_SCALE
        };

        Ok(PleShardLayout {
            file_path: path,
            shard_offsets,
            weight_scale,
        })
    }

    #[inline]
    pub fn row_byte_offset(&self, shard: usize, row: usize) -> u64 {
        self.shard_offsets[shard] + (row as u64) * (PLE_HEAD_DIM as u64)
    }
}

/// 4 KiB-aligned bounce buffer for `O_DIRECT` `pread` reads (up to 8 KiB handles any
/// 128-byte row even if it straddles a 4 KiB page boundary).
struct AlignedBounce {
    ptr: *mut u8,
    layout: Layout,
}

unsafe impl Send for AlignedBounce {}

impl AlignedBounce {
    fn new(size: usize) -> Self {
        let size = size.next_multiple_of(4096);
        let layout = Layout::from_size_align(size, 4096).expect("valid 4K layout");
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "OOM allocating 4K bounce buffer");
        AlignedBounce { ptr, layout }
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
    }
}

impl Drop for AlignedBounce {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

#[inline]
fn f32_to_bf16_rn(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

/// Direct `O_DIRECT` (with transparent buffered `pread` fallback on tmpfs/unaligned FS)
/// reader for `2 KiB/tok` NVMe PLE lookups.
struct DirectPleFd {
    fd: libc::c_int,
    direct: bool,
}

impl DirectPleFd {
    fn open(path: &Path) -> std::io::Result<Self> {
        let cpath = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "NUL in path"))?;
        // Buffered pread + POSIX_FADV_RANDOM: disables 128 KiB sequential readahead while
        // caching hot 4 KiB n-gram pages in reclaimable OS page cache (0 MemAvailable loss!).
        let fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        unsafe {
            let _ = libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_RANDOM);
        }
        Ok(DirectPleFd { fd, direct: false })
    }

    /// Thread-safe helper reading 128 FP8 E4M3 bytes at `abs_offset` using caller-owned bounce buffer.
    fn read_head_bf16_with_bounce(
        fd: libc::c_int,
        direct: bool,
        bounce: &mut AlignedBounce,
        abs_offset: u64,
        scale: f32,
        dst_bf16: &mut [u16],
    ) -> std::io::Result<()> {
        debug_assert_eq!(dst_bf16.len(), PLE_HEAD_DIM);
        let e4m3 = &*E4M3_TO_F32;
        if direct {
            let aligned_off = abs_offset & !4095u64;
            let delta = (abs_offset - aligned_off) as usize;
            let read_len = if delta + PLE_HEAD_DIM <= 4096 { 4096 } else { 8192 };
            let n = unsafe {
                libc::pread(
                    fd,
                    bounce.ptr.cast(),
                    read_len,
                    aligned_off as libc::off_t,
                )
            };
            if n < (delta + PLE_HEAD_DIM) as isize {
                return Err(std::io::Error::last_os_error());
            }
            let raw = &bounce.as_slice()[delta..delta + PLE_HEAD_DIM];
            for (o, &b) in dst_bf16.iter_mut().zip(raw.iter()) {
                *o = f32_to_bf16_rn(e4m3[b as usize] * scale);
            }
            Ok(())
        } else {
            let mut raw = [0u8; PLE_HEAD_DIM];
            let n = unsafe {
                libc::pread(
                    fd,
                    raw.as_mut_ptr().cast(),
                    PLE_HEAD_DIM,
                    abs_offset as libc::off_t,
                )
            };
            if n != PLE_HEAD_DIM as isize {
                return Err(std::io::Error::last_os_error());
            }
            for (o, &b) in dst_bf16.iter_mut().zip(raw.iter()) {
                *o = f32_to_bf16_rn(e4m3[b as usize] * scale);
            }
            Ok(())
        }
    }

    /// Thread-safe helper reading EXL3 ngram trellis row at `abs_offset` using caller-owned bounce buffer.
    fn read_exl3_head_bf16_with_bounce(
        fd: libc::c_int,
        direct: bool,
        bounce: &mut AlignedBounce,
        abs_offset: u64,
        k_bits: usize,
        head_bias: &[f32],
        dst_bf16: &mut [u16],
    ) -> std::io::Result<()> {
        debug_assert_eq!(dst_bf16.len(), PLE_HEAD_DIM);
        let row_u16s = 1 + (PLE_HEAD_DIM * k_bits) / 16;
        let row_bytes = row_u16s * 2;
        let mut packed = [0u16; 65];
        if direct {
            let aligned_off = abs_offset & !4095u64;
            let delta = (abs_offset - aligned_off) as usize;
            let read_len = if delta + row_bytes <= 4096 { 4096 } else { 8192 };
            let n = unsafe {
                libc::pread(
                    fd,
                    bounce.ptr.cast(),
                    read_len,
                    aligned_off as libc::off_t,
                )
            };
            if n < (delta + row_bytes) as isize {
                return Err(std::io::Error::last_os_error());
            }
            let raw = &bounce.as_slice()[delta..delta + row_bytes];
            for (dst, c) in packed[..row_u16s].iter_mut().zip(raw.chunks_exact(2)) {
                *dst = u16::from_le_bytes([c[0], c[1]]);
            }
        } else {
            let mut raw = [0u8; 130];
            let n = unsafe {
                libc::pread(
                    fd,
                    raw.as_mut_ptr().cast(),
                    row_bytes,
                    abs_offset as libc::off_t,
                )
            };
            if n != row_bytes as isize {
                return Err(std::io::Error::last_os_error());
            }
            for (dst, c) in packed[..row_u16s].iter_mut().zip(raw[..row_bytes].chunks_exact(2)) {
                *dst = u16::from_le_bytes([c[0], c[1]]);
            }
        }
        let decoded = decode_exl3_ngram_row_f32(
            &packed[..row_u16s],
            EXL3_NGRAM_ROW_DIM_QWEN4,
            k_bits,
            Some(head_bias),
        );
        for (o, &v) in dst_bf16.iter_mut().zip(decoded.iter()) {
            *o = f32_to_bf16_rn(v);
        }
        Ok(())
    }

    /// Thread-safe helper reading one Pack-of-Pups ternary lookup row (`128` trits across `26–27` bytes
    /// + `2 B` FP16 scale = `464 B/tok` across all 16 heads!).
    fn read_pups_head_bf16(
        fd: libc::c_int,
        codes_bytes: u64,
        row: usize,
        dst_bf16: &mut [u16],
    ) -> std::io::Result<()> {
        debug_assert_eq!(dst_bf16.len(), PLE_HEAD_DIM);
        let trit_start = (row as u64) * (PLE_HEAD_DIM as u64);
        let trit_end = trit_start + (PLE_HEAD_DIM as u64);
        let byte_start = trit_start / 5;
        let rem = (trit_start % 5) as usize;
        let byte_end = trit_end.div_ceil(5);
        let read_len = (byte_end - byte_start) as usize;
        debug_assert!(read_len <= 28);

        let mut raw = [0u8; 28];
        let n = unsafe {
            libc::pread(
                fd,
                raw.as_mut_ptr().cast(),
                read_len,
                byte_start as libc::off_t,
            )
        };
        if n != read_len as isize {
            return Err(std::io::Error::last_os_error());
        }
        let mut sc_raw = [0u8; 2];
        let scale_off = codes_bytes + (row as u64) * 2;
        let ns = unsafe {
            libc::pread(
                fd,
                sc_raw.as_mut_ptr().cast(),
                2,
                scale_off as libc::off_t,
            )
        };
        if ns != 2 {
            return Err(std::io::Error::last_os_error());
        }
        let scale = f16_bits_to_f32(u16::from_le_bytes(sc_raw)).max(1e-8);
        let mut out_idx = 0usize;
        for (bi, &b) in raw[..read_len].iter().enumerate() {
            let mut v = b;
            for d in 0..5 {
                let digit = (v % 3) as i8 - 1;
                v /= 3;
                let flat_idx = bi * 5 + d;
                if flat_idx >= rem && out_idx < PLE_HEAD_DIM {
                    dst_bf16[out_idx] = f32_to_bf16_rn((digit as f32) * scale);
                    out_idx += 1;
                }
            }
        }
        debug_assert_eq!(out_idx, PLE_HEAD_DIM);
        Ok(())
    }
}

impl Drop for DirectPleFd {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe { libc::close(self.fd) };
            self.fd = -1;
        }
    }
}

struct PleRequest {
    rows: Vec<[(usize, usize); PLE_NUM_HEADS]>,
    reply: Sender<std::io::Result<Vec<u16>>>,
}

/// Precomputed base-3 decode table for 5 packed trits per byte (0..=242 -> {-1,0,+1}^5).
const PUPS_DIGIT5_LUT: [[i8; 5]; 256] = {
    let mut lut = [[0i8; 5]; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut v = if b < 243 { b } else { 0 };
        let mut d = 0usize;
        while d < 5 {
            lut[b][d] = (v % 3) as i8 - 1;
            v /= 3;
            d += 1;
        }
        b += 1;
    }
    lut
};

/// Read-only `mmap` backing for one Pack-of-Pups `.tern` shard (immutable after `open`).
struct MmapShard {
    ptr: *const u8,
    len: usize,
}

unsafe impl Send for MmapShard {}
unsafe impl Sync for MmapShard {}

impl MmapShard {
    fn open_populate(path: &Path) -> std::io::Result<Self> {
        let cpath = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "NUL in lookup path"))?;
        let fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(fd, &mut st) } != 0 {
            let err = std::io::Error::last_os_error();
            unsafe { libc::close(fd) };
            return Err(err);
        }
        let len = st.st_size as usize;
        if len == 0 {
            unsafe { libc::close(fd) };
            return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "empty .tern shard"));
        }
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE | libc::MAP_POPULATE,
                fd,
                0,
            )
        };
        unsafe { libc::close(fd) };
        if ptr == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        unsafe {
            let _ = libc::madvise(ptr, len, libc::MADV_RANDOM);
        }
        Ok(MmapShard {
            ptr: ptr as *const u8,
            len,
        })
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for MmapShard {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                let _ = libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

/// 100% RAM-resident Pack-of-Pups `.tern` lookup table (`4.113 GiB`, ZERO NVMe reads during inference!).
struct PupsRamPle {
    shards: [MmapShard; PLE_NUM_SHARDS],
    codes_bytes: usize,
    total_bytes: usize,
}

impl PupsRamPle {
    #[inline]
    fn decode_head_bf16(&self, shard: usize, row: usize, dst_bf16: &mut [u16]) {
        debug_assert_eq!(dst_bf16.len(), PLE_HEAD_DIM);
        let data = self.shards[shard].as_slice();
        let trit_start = row * PLE_HEAD_DIM;
        let byte_start = trit_start / 5;
        let rem = trit_start % 5;
        let byte_end = (trit_start + PLE_HEAD_DIM).div_ceil(5);
        let sc_off = self.codes_bytes + row * 2;
        let sc_bits = u16::from_le_bytes([data[sc_off], data[sc_off + 1]]);
        let scale = f16_bits_to_f32(sc_bits).max(1e-8);
        let neg_bf = f32_to_bf16_rn(-scale);
        let pos_bf = f32_to_bf16_rn(scale);

        let mut out_idx = 0usize;
        for (bi, &b) in data[byte_start..byte_end].iter().enumerate() {
            let digits = PUPS_DIGIT5_LUT[b as usize];
            let d0 = if bi == 0 { rem } else { 0 };
            for &dg in &digits[d0..] {
                if out_idx < PLE_HEAD_DIM {
                    dst_bf16[out_idx] = match dg {
                        1 => pos_bf,
                        -1 => neg_bf,
                        _ => 0u16,
                    };
                    out_idx += 1;
                }
            }
        }
        debug_assert_eq!(out_idx, PLE_HEAD_DIM);
    }

    fn decode_rows(&self, rows: &[[(usize, usize); PLE_NUM_HEADS]]) -> Vec<u16> {
        let t_len = rows.len();
        let mut out = vec![0u16; t_len * PLE_EMBED_DIM];
        if t_len <= 16 {
            for (t, head_rows) in rows.iter().enumerate() {
                for (h, &(shard, row)) in head_rows.iter().enumerate() {
                    let dst_off = t * PLE_EMBED_DIM + h * PLE_HEAD_DIM;
                    self.decode_head_bf16(shard, row, &mut out[dst_off..dst_off + PLE_HEAD_DIM]);
                }
            }
            return out;
        }
        let n_threads = t_len.div_ceil(256).min(8);
        let chunk_t = t_len.div_ceil(n_threads);
        std::thread::scope(|s| {
            for (rc, oc) in rows.chunks(chunk_t).zip(out.chunks_mut(chunk_t * PLE_EMBED_DIM)) {
                s.spawn(move || {
                    for (t, head_rows) in rc.iter().enumerate() {
                        for (h, &(shard, row)) in head_rows.iter().enumerate() {
                            let dst_off = t * PLE_EMBED_DIM + h * PLE_HEAD_DIM;
                            self.decode_head_bf16(
                                shard,
                                row,
                                &mut oc[dst_off..dst_off + PLE_HEAD_DIM],
                            );
                        }
                    }
                });
            }
        });
        out
    }
}

fn read_mem_available_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

/// Asynchronous background NVMe PLE reader (or 100% RAM-resident `mmap` reader for Pack-of-Pups!).
pub struct AsyncPleReader {
    params: PleHashParams,
    tx: Option<Sender<PleRequest>>,
    worker: Option<JoinHandle<()>>,
    pups_ram: Option<Arc<PupsRamPle>>,
}

/// Handle to an in-flight async PLE lookup (or immediate ready vector when RAM-resident).
pub struct PlePrefetchHandle {
    rx: Option<Receiver<std::io::Result<Vec<u16>>>>,
    ready: Option<Vec<u16>>,
}

impl PlePrefetchHandle {
    /// Wait for the lookup to finish and return `[T, 2048]` BF16 embeddings.
    pub fn wait(self) -> Result<Vec<u16>> {
        if let Some(v) = self.ready {
            return Ok(v);
        }
        let res = self
            .rx
            .ok_or_else(|| ModelError::Invalid("PLE handle missing receiver".into()))?
            .recv()
            .map_err(|_| ModelError::Invalid("PLE worker channel closed".into()))?;
        res.map_err(ModelError::Io)
    }
}

impl AsyncPleReader {
    pub fn open(shard1_path: impl AsRef<Path>, mut params: PleHashParams) -> Result<Self> {
        let layout = Arc::new(PleShardLayout::parse_header(shard1_path)?);
        params.weight_scale = layout.weight_scale;
        let fd = DirectPleFd::open(&layout.file_path)?;
        let scale = params.weight_scale;

        let (tx, rx) = mpsc::channel::<PleRequest>();
        let worker = thread::Builder::new()
            .name("qwen4-ple-nvme".into())
            .spawn(move || {
                // Bounded 32 MiB direct-mapped hot-row cache (131,072 entries x 256 B) + 32-thread parallel O_DIRECT pread!
                const CACHE_SLOTS: usize = 1 << 17;
                const CACHE_MASK: usize = CACHE_SLOTS - 1;
                let mut cache_tags = vec![u64::MAX; CACHE_SLOTS];
                let mut cache_vals = vec![[0u16; PLE_HEAD_DIM]; CACHE_SLOTS];
                let raw_fd = fd.fd;
                let is_direct = fd.direct;

                while let Ok(req) = rx.recv() {
                    let t_len = req.rows.len();
                    let mut out = vec![0u16; t_len * PLE_EMBED_DIM];
                    let mut misses: Vec<(u64, u64, usize)> = Vec::new(); // (key, abs_off, dst_off)
                    let mut uniq_idx: std::collections::HashMap<u64, usize> =
                        std::collections::HashMap::new();
                    let mut uniq_jobs: Vec<(u64, u64)> = Vec::new(); // (key, abs_off)

                    for (t, head_rows) in req.rows.iter().enumerate() {
                        for (h, &(shard, row)) in head_rows.iter().enumerate() {
                            let key = ((shard as u64) << 40) | (row as u64);
                            let slot = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 47) as usize & CACHE_MASK;
                            let dst_off = t * PLE_EMBED_DIM + h * PLE_HEAD_DIM;
                            if cache_tags[slot] == key {
                                out[dst_off..dst_off + PLE_HEAD_DIM]
                                    .copy_from_slice(&cache_vals[slot]);
                            } else {
                                let abs_off = layout.row_byte_offset(shard, row);
                                let uid = *uniq_idx.entry(key).or_insert_with(|| {
                                    let id = uniq_jobs.len();
                                    uniq_jobs.push((key, abs_off));
                                    id
                                });
                                misses.push((key, uid as u64, dst_off));
                            }
                        }
                    }

                    let mut err: Option<std::io::Error> = None;
                    if !uniq_jobs.is_empty() {
                        let mut fetched = vec![[0u16; PLE_HEAD_DIM]; uniq_jobs.len()];
                        let n_threads = uniq_jobs.len().min(32);
                        let chunk = uniq_jobs.len().div_ceil(n_threads);
                        let job_res: Vec<std::io::Result<()>> = std::thread::scope(|s| {
                            let mut handles = Vec::with_capacity(n_threads);
                            for (jchunk, fchunk) in
                                uniq_jobs.chunks(chunk).zip(fetched.chunks_mut(chunk))
                            {
                                handles.push(s.spawn(move || -> std::io::Result<()> {
                                    let mut bounce = AlignedBounce::new(8192);
                                    for (&(_, abs_off), dst) in jchunk.iter().zip(fchunk.iter_mut())
                                    {
                                        DirectPleFd::read_head_bf16_with_bounce(
                                            raw_fd,
                                            is_direct,
                                            &mut bounce,
                                            abs_off,
                                            scale,
                                            dst,
                                        )?;
                                    }
                                    Ok(())
                                }));
                            }
                            handles.into_iter().map(|h| h.join().unwrap()).collect()
                        });
                        for r in job_res {
                            if let Err(e) = r {
                                err = Some(e);
                                break;
                            }
                        }
                        if err.is_none() {
                            for (&(key, _), vals) in uniq_jobs.iter().zip(fetched.iter()) {
                                let slot =
                                    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 47) as usize & CACHE_MASK;
                                cache_tags[slot] = key;
                                cache_vals[slot] = *vals;
                            }
                            for &(_, uid, dst_off) in &misses {
                                out[dst_off..dst_off + PLE_HEAD_DIM]
                                    .copy_from_slice(&fetched[uid as usize]);
                            }
                        }
                    }
                    let _ = match err {
                        Some(e) => req.reply.send(Err(e)),
                        None => req.reply.send(Ok(out)),
                    };
                }
                drop(fd);
            })
            .map_err(ModelError::Io)?;

        Ok(AsyncPleReader {
            params,
            tx: Some(tx),
            worker: Some(worker),
            pups_ram: None,
        })
    }

    /// Open `Qwen4-35B-A3B-EXL3-v3-12GB/ngram_embedding.safetensors` (`exl3_ngram_trellis`,
    /// `row_dim=128, K=4`, `66 B/head = 1,056 B/tok` via async `O_DIRECT`/`pread`!).
    pub fn open_exl3(ngram_path: impl AsRef<Path>, mut params: PleHashParams) -> Result<Self> {
        let path = ngram_path.as_ref().to_path_buf();
        let mut f = File::open(&path)?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        let mut hdr_bytes = vec![0u8; header_len];
        f.read_exact(&mut hdr_bytes)?;
        let data_base = 8u64 + header_len as u64;

        let map: BTreeMap<String, Value> = serde_json::from_slice(&hdr_bytes)?;
        let k_bits: usize = map
            .get("__metadata__")
            .and_then(|m| m.get("K"))
            .and_then(|v| v.as_str())
            .and_then(|s| s.parse().ok())
            .unwrap_or(4);
        let row_bytes = (1 + (PLE_HEAD_DIM * k_bits) / 16) * 2;

        let read_i64_arr = |f: &mut File, key: &str| -> Result<Vec<i64>> {
            let entry = map
                .get(key)
                .ok_or_else(|| ModelError::NotFound(format!("EXL3 PLE tensor {key}")))?;
            let offs = entry
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| ModelError::Invalid(format!("bad offsets for {key}")))?;
            let s = offs[0].as_u64().unwrap();
            let e = offs[1].as_u64().unwrap();
            f.seek(SeekFrom::Start(data_base + s))?;
            let mut buf = vec![0u8; (e - s) as usize];
            f.read_exact(&mut buf)?;
            Ok(buf
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect())
        };
        let pfx = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
        if let Ok(m) = read_i64_arr(&mut f, &format!("{pfx}.layer_multipliers")) {
            if m.len() == 3 {
                params.multipliers.copy_from_slice(&m);
            }
        }
        if let Ok(o) = read_i64_arr(&mut f, &format!("{pfx}.head_offsets")) {
            if o.len() == PLE_NUM_HEADS {
                params.head_offsets.copy_from_slice(&o);
            }
        }
        if let Ok(sz) = read_i64_arr(&mut f, &format!("{pfx}.head_vocab_sizes")) {
            if sz.len() == PLE_NUM_HEADS {
                params.head_vocab_sizes.copy_from_slice(&sz);
            }
        }

        let bias_key = format!("{pfx}.head_bias");
        let bias_entry = map
            .get(&bias_key)
            .ok_or_else(|| ModelError::NotFound(format!("EXL3 PLE {bias_key}")))?;
        let boffs = bias_entry["data_offsets"].as_array().unwrap();
        let bs = boffs[0].as_u64().unwrap();
        let be = boffs[1].as_u64().unwrap();
        f.seek(SeekFrom::Start(data_base + bs))?;
        let mut braw = vec![0u8; (be - bs) as usize];
        f.read_exact(&mut braw)?;
        let head_bias: Vec<f32> = braw
            .chunks_exact(2)
            .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();

        let mut shard_offsets = [0u64; PLE_NUM_SHARDS];
        for (i, slot) in shard_offsets.iter_mut().enumerate() {
            let key = format!("{pfx}.shard_{i}.trellis");
            let entry = map
                .get(&key)
                .ok_or_else(|| ModelError::NotFound(format!("EXL3 PLE {key}")))?;
            let start = entry["data_offsets"][0]
                .as_u64()
                .ok_or_else(|| ModelError::Invalid(format!("bad data_offsets for {key}")))?;
            *slot = data_base + start;
        }

        let fd = DirectPleFd::open(&path)?;
        let (tx, rx) = mpsc::channel::<PleRequest>();
        let worker = thread::Builder::new()
            .name("qwen4-exl3-ple-nvme".into())
            .spawn(move || {
                const CACHE_SLOTS: usize = 1 << 17;
                const CACHE_MASK: usize = CACHE_SLOTS - 1;
                let mut cache_tags = vec![u64::MAX; CACHE_SLOTS];
                let mut cache_vals = vec![[0u16; PLE_HEAD_DIM]; CACHE_SLOTS];
                let raw_fd = fd.fd;
                let is_direct = fd.direct;

                while let Ok(req) = rx.recv() {
                    let t_len = req.rows.len();
                    let mut out = vec![0u16; t_len * PLE_EMBED_DIM];
                    let mut misses: Vec<(usize, usize)> = Vec::new(); // (uid, dst_off)
                    let mut uniq_idx: std::collections::HashMap<u64, usize> =
                        std::collections::HashMap::new();
                    let mut uniq_jobs: Vec<(u64, u64, usize)> = Vec::new(); // (key, abs_off, head_idx)

                    for (t, head_rows) in req.rows.iter().enumerate() {
                        for (h, &(shard, row)) in head_rows.iter().enumerate() {
                            // Include head index h in key because EXL3 adds per-head `head_bias[h]`!
                            let key = ((h as u64) << 48) | ((shard as u64) << 40) | (row as u64);
                            let slot = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 47) as usize & CACHE_MASK;
                            let dst_off = t * PLE_EMBED_DIM + h * PLE_HEAD_DIM;
                            if cache_tags[slot] == key {
                                out[dst_off..dst_off + PLE_HEAD_DIM]
                                    .copy_from_slice(&cache_vals[slot]);
                            } else {
                                let abs_off = shard_offsets[shard] + (row as u64) * (row_bytes as u64);
                                let uid = *uniq_idx.entry(key).or_insert_with(|| {
                                    let id = uniq_jobs.len();
                                    uniq_jobs.push((key, abs_off, h));
                                    id
                                });
                                misses.push((uid, dst_off));
                            }
                        }
                    }

                    let mut err: Option<std::io::Error> = None;
                    if !uniq_jobs.is_empty() {
                        let mut fetched = vec![[0u16; PLE_HEAD_DIM]; uniq_jobs.len()];
                        let n_threads = uniq_jobs.len().min(32);
                        let chunk = uniq_jobs.len().div_ceil(n_threads);
                        let hb_ref = &head_bias;
                        let job_res: Vec<std::io::Result<()>> = std::thread::scope(|s| {
                            let mut handles = Vec::with_capacity(n_threads);
                            for (jchunk, fchunk) in
                                uniq_jobs.chunks(chunk).zip(fetched.chunks_mut(chunk))
                            {
                                handles.push(s.spawn(move || -> std::io::Result<()> {
                                    let mut bounce = AlignedBounce::new(8192);
                                    for (&(_, abs_off, h), dst) in
                                        jchunk.iter().zip(fchunk.iter_mut())
                                    {
                                        let hb = &hb_ref[h * PLE_HEAD_DIM..(h + 1) * PLE_HEAD_DIM];
                                        DirectPleFd::read_exl3_head_bf16_with_bounce(
                                            raw_fd,
                                            is_direct,
                                            &mut bounce,
                                            abs_off,
                                            k_bits,
                                            hb,
                                            dst,
                                        )?;
                                    }
                                    Ok(())
                                }));
                            }
                            handles.into_iter().map(|h| h.join().unwrap()).collect()
                        });
                        for r in job_res {
                            if let Err(e) = r {
                                err = Some(e);
                                break;
                            }
                        }
                        if err.is_none() {
                            for (&(key, _, _), vals) in uniq_jobs.iter().zip(fetched.iter()) {
                                let slot =
                                    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 47) as usize & CACHE_MASK;
                                cache_tags[slot] = key;
                                cache_vals[slot] = *vals;
                            }
                            for &(uid, dst_off) in &misses {
                                out[dst_off..dst_off + PLE_HEAD_DIM]
                                    .copy_from_slice(&fetched[uid]);
                            }
                        }
                    }
                    let _ = match err {
                        Some(e) => req.reply.send(Err(e)),
                        None => req.reply.send(Ok(out)),
                    };
                }
                drop(fd);
            })
            .map_err(ModelError::Io)?;

        Ok(AsyncPleReader {
            params,
            tx: Some(tx),
            worker: Some(worker),
            pups_ram: None,
        })
    }

    /// Open `LoyalAI/Pack-of-Pups/lookup/{000..127}.tern` (`4.113 GiB` ternary Engram).
    /// When `MemAvailable >= total_bytes + 4 GiB`, `mmap`s & pre-populates all 128 shards into RAM
    /// (ZERO NVMe reads during inference!); otherwise transparently falls back to async `pread`.
    pub fn open_pups(model_dir: impl AsRef<Path>, mut params: PleHashParams) -> Result<Self> {
        let dir = model_dir.as_ref();
        let pack_text = std::fs::read_to_string(dir.join("pack.json"))?;
        let pack: Value = serde_json::from_str(&pack_text)?;
        let ls = pack
            .get("lookup_shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| ModelError::Invalid("missing lookup_shape in pack.json".into()))?;
        let rows = ls[0].as_u64().unwrap_or(PLE_SHARD_ROWS as u64) as usize;
        let width = ls[1].as_u64().unwrap_or(PLE_HEAD_DIM as u64) as usize;
        if width != PLE_HEAD_DIM {
            return Err(ModelError::Invalid(format!(
                "Pack-of-Pups lookup width {width} != {PLE_HEAD_DIM}"
            )));
        }
        params.shard_rows = rows;
        let codes_bytes = ((rows as u64) * (width as u64)).div_ceil(5);

        let lookup_map = pack
            .get("lookup")
            .and_then(|v| v.as_object())
            .ok_or_else(|| ModelError::Invalid("missing lookup map in pack.json".into()))?;

        let mut paths = Vec::with_capacity(PLE_NUM_SHARDS);
        let mut total_bytes = 0u64;
        for i in 0..PLE_NUM_SHARDS {
            let key = format!(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
            );
            let rel = lookup_map
                .get(&key)
                .and_then(|v| v.as_str())
                .ok_or_else(|| ModelError::NotFound(format!("pack.json lookup {key}")))?;
            let p = dir.join(rel);
            total_bytes += std::fs::metadata(&p)?.len();
            paths.push(p);
        }

        const RAM_HEADROOM_FLOOR: u64 = 4 * (1u64 << 30);
        let force_ssd = std::env::var("PUPS_PLE_SSD").as_deref() == Ok("1");
        let mem_avail = read_mem_available_bytes().unwrap_or(0);
        if !force_ssd && mem_avail >= total_bytes.saturating_add(RAM_HEADROOM_FLOOR) {
            let mut shards_vec = Vec::with_capacity(PLE_NUM_SHARDS);
            let mut ok = true;
            for p in &paths {
                match MmapShard::open_populate(p) {
                    Ok(m) => shards_vec.push(m),
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                let shards: [MmapShard; PLE_NUM_SHARDS] = shards_vec
                    .try_into()
                    .unwrap_or_else(|_| unreachable!());
                let ram = Arc::new(PupsRamPle {
                    shards,
                    codes_bytes: codes_bytes as usize,
                    total_bytes: total_bytes as usize,
                });
                let ram_worker = Arc::clone(&ram);
                let (tx, rx) = mpsc::channel::<PleRequest>();
                let worker = thread::Builder::new()
                    .name("qwen4-pups-ple-ram".into())
                    .spawn(move || {
                        while let Ok(req) = rx.recv() {
                            let out = ram_worker.decode_rows(&req.rows);
                            let _ = req.reply.send(Ok(out));
                        }
                    })
                    .map_err(ModelError::Io)?;
                return Ok(AsyncPleReader {
                    params,
                    tx: Some(tx),
                    worker: Some(worker),
                    pups_ram: Some(ram),
                });
            }
        }

        struct PupsFds([libc::c_int; PLE_NUM_SHARDS]);
        impl Drop for PupsFds {
            fn drop(&mut self) {
                for &fd in &self.0 {
                    if fd >= 0 {
                        unsafe { libc::close(fd) };
                    }
                }
            }
        }
        let mut fds = [-1 as libc::c_int; PLE_NUM_SHARDS];
        for (i, slot) in fds.iter_mut().enumerate() {
            let cpath = CString::new(paths[i].as_os_str().as_bytes())
                .map_err(|_| ModelError::Invalid("NUL in lookup path".into()))?;
            let fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
            if fd < 0 {
                let _guard = PupsFds(fds);
                return Err(ModelError::Io(std::io::Error::last_os_error()));
            }
            unsafe {
                let _ = libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_RANDOM);
            }
            *slot = fd;
        }
        let pups_fds = PupsFds(fds);

        let (tx, rx) = mpsc::channel::<PleRequest>();
        let worker = thread::Builder::new()
            .name("qwen4-pups-ple-nvme".into())
            .spawn(move || {
                const CACHE_SLOTS: usize = 1 << 17;
                const CACHE_MASK: usize = CACHE_SLOTS - 1;
                let mut cache_tags = vec![u64::MAX; CACHE_SLOTS];
                let mut cache_vals = vec![[0u16; PLE_HEAD_DIM]; CACHE_SLOTS];
                let raw_fds = pups_fds.0;

                while let Ok(req) = rx.recv() {
                    let t_len = req.rows.len();
                    let mut out = vec![0u16; t_len * PLE_EMBED_DIM];
                    let mut misses: Vec<(usize, usize)> = Vec::new();
                    let mut uniq_idx: std::collections::HashMap<u64, usize> =
                        std::collections::HashMap::new();
                    let mut uniq_jobs: Vec<(u64, usize, usize)> = Vec::new(); // (key, shard, row)

                    for (t, head_rows) in req.rows.iter().enumerate() {
                        for (h, &(shard, row)) in head_rows.iter().enumerate() {
                            let key = ((shard as u64) << 40) | (row as u64);
                            let slot = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 47) as usize & CACHE_MASK;
                            let dst_off = t * PLE_EMBED_DIM + h * PLE_HEAD_DIM;
                            if cache_tags[slot] == key {
                                out[dst_off..dst_off + PLE_HEAD_DIM]
                                    .copy_from_slice(&cache_vals[slot]);
                            } else {
                                let uid = *uniq_idx.entry(key).or_insert_with(|| {
                                    let id = uniq_jobs.len();
                                    uniq_jobs.push((key, shard, row));
                                    id
                                });
                                misses.push((uid, dst_off));
                            }
                        }
                    }

                    let mut err: Option<std::io::Error> = None;
                    if !uniq_jobs.is_empty() {
                        let mut fetched = vec![[0u16; PLE_HEAD_DIM]; uniq_jobs.len()];
                        let n_threads = uniq_jobs.len().min(32);
                        let chunk = uniq_jobs.len().div_ceil(n_threads);
                        let job_res: Vec<std::io::Result<()>> = std::thread::scope(|s| {
                            let mut handles = Vec::with_capacity(n_threads);
                            for (jchunk, fchunk) in
                                uniq_jobs.chunks(chunk).zip(fetched.chunks_mut(chunk))
                            {
                                handles.push(s.spawn(move || -> std::io::Result<()> {
                                    for (&(_, shard, row), dst) in jchunk.iter().zip(fchunk.iter_mut()) {
                                        DirectPleFd::read_pups_head_bf16(
                                            raw_fds[shard],
                                            codes_bytes,
                                            row,
                                            dst,
                                        )?;
                                    }
                                    Ok(())
                                }));
                            }
                            handles.into_iter().map(|h| h.join().unwrap()).collect()
                        });
                        for r in job_res {
                            if let Err(e) = r {
                                err = Some(e);
                                break;
                            }
                        }
                        if err.is_none() {
                            for (&(key, _, _), vals) in uniq_jobs.iter().zip(fetched.iter()) {
                                let slot =
                                    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 47) as usize & CACHE_MASK;
                                cache_tags[slot] = key;
                                cache_vals[slot] = *vals;
                            }
                            for &(uid, dst_off) in &misses {
                                out[dst_off..dst_off + PLE_HEAD_DIM]
                                    .copy_from_slice(&fetched[uid]);
                            }
                        }
                    }
                    let _ = match err {
                        Some(e) => req.reply.send(Err(e)),
                        None => req.reply.send(Ok(out)),
                    };
                }
                drop(pups_fds);
            })
            .map_err(ModelError::Io)?;

        Ok(AsyncPleReader {
            params,
            tx: Some(tx),
            worker: Some(worker),
            pups_ram: None,
        })
    }

    pub fn is_ram_resident(&self) -> bool {
        self.pups_ram.is_some()
    }

    pub fn ram_bytes(&self) -> usize {
        self.pups_ram.as_ref().map_or(0, |r| r.total_bytes)
    }

    pub fn params(&self) -> &PleHashParams {
        &self.params
    }

    /// Launch non-blocking lookup for `tokens` (inline/parallel RAM decode when RAM-resident!).
    pub fn prefetch_async(
        &self,
        tokens: &[u32],
        state: &mut PleNgramState,
    ) -> Result<PlePrefetchHandle> {
        let mut rows = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            let (t0, t1, t2) = state.step(tok, self.params.eos_reset_token);
            rows.push(self.params.compute_rows(t0, t1, t2));
        }
        if let Some(ram) = &self.pups_ram {
            if rows.len() <= 16 {
                let decoded = ram.decode_rows(&rows);
                return Ok(PlePrefetchHandle {
                    rx: None,
                    ready: Some(decoded),
                });
            }
        }
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .as_ref()
            .ok_or_else(|| ModelError::Invalid("PLE worker already shut down".into()))?
            .send(PleRequest {
                rows,
                reply: reply_tx,
            })
            .map_err(|_| ModelError::Invalid("PLE worker send failed".into()))?;
        Ok(PlePrefetchHandle {
            rx: Some(reply_rx),
            ready: None,
        })
    }
}

impl Drop for AsyncPleReader {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn ple_ngram_hash_and_eos_reset() {
        let eos = qwen4_token_ids::ENDOFTEXT;
        let params = PleHashParams::default();
        let mut st = PleNgramState::new(eos);
        let (a0, a1, a2) = st.step(100, eos);
        assert_eq!((a0, a1, a2), (100, eos, eos));
        let (b0, b1, b2) = st.step(200, eos);
        assert_eq!((b0, b1, b2), (200, 100, eos));
        let (c0, c1, c2) = st.step(300, eos);
        assert_eq!((c0, c1, c2), (300, 200, 100));

        // EOS itself sees prior segment tokens, then resets history for subsequent tokens!
        let (e0, e1, e2) = st.step(eos, eos);
        assert_eq!((e0, e1, e2), (eos, 300, 200));
        let (d0, d1, d2) = st.step(100, eos);
        assert_eq!((d0, d1, d2), (100, eos, eos));

        let rows = params.compute_rows(c0, c1, c2);
        // Verify exact official formula on head 0 (bigram) and head 8 (trigram)
        let m0 = params.multipliers[0] as u64;
        let m1 = params.multipliers[1] as u64;
        let m2 = params.multipliers[2] as u64;
        let bi = (300u64 * m0) ^ (200u64 * m1);
        let tri = bi ^ (100u64 * m2);
        let exp0 = (bi % params.head_vocab_sizes[0] as u64) as usize;
        let exp8 = (params.head_offsets[8] as u64 + (tri % params.head_vocab_sizes[8] as u64)) as usize;
        assert_eq!(rows[0], (exp0 / PLE_SHARD_ROWS, exp0 % PLE_SHARD_ROWS));
        assert_eq!(rows[8], (exp8 / PLE_SHARD_ROWS, exp8 % PLE_SHARD_ROWS));
        for &(shard, row) in &rows {
            assert!(shard < PLE_NUM_SHARDS);
            assert!(row < PLE_SHARD_ROWS);
        }
    }

    #[test]
    fn real_qwen4_shard1_ple_header_and_direct_pread() {
        let shard1 = Path::new("/home/ilyaas/models/Qwen4-35B-A3B-NVFP4/model-00001-of-00004.safetensors");
        if !shard1.exists() {
            return;
        }
        let layout = PleShardLayout::parse_header(shard1).unwrap();
        assert!((layout.weight_scale - DEFAULT_PLE_WEIGHT_SCALE).abs() < 1e-9);
        assert_eq!(layout.shard_offsets.len(), PLE_NUM_SHARDS);

        let reader = AsyncPleReader::open(shard1, PleHashParams::default()).unwrap();
        let mut st = PleNgramState::default();
        let handle = reader.prefetch_async(&[3838, 374, 220, 16, 22], &mut st).unwrap();
        let bf16 = handle.wait().unwrap();
        assert_eq!(bf16.len(), 5 * PLE_EMBED_DIM);
        assert!(bf16.iter().any(|&v| v != 0), "PLE lookup returned all zeros");
    }

    #[test]
    fn async_ple_reader_reads_synthetic_safetensors_exact() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("qwen4_ple_test_{}.safetensors", std::process::id()));

        // Build tiny 128-shard safetensors (2 rows/shard * 128 B = 256 B/shard) + weight_scale
        let rows_per_shard = 2usize;
        let shard_bytes = rows_per_shard * PLE_HEAD_DIM;
        let mut hdr = serde_json::Map::new();
        let mut off = 0usize;
        for s in 0..PLE_NUM_SHARDS {
            let key = format!(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
            );
            hdr.insert(
                key,
                serde_json::json!({
                    "dtype": "F8_E4M3",
                    "shape": [rows_per_shard, PLE_HEAD_DIM],
                    "data_offsets": [off, off + shard_bytes]
                }),
            );
            off += shard_bytes;
        }
        hdr.insert(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
                .to_string(),
            serde_json::json!({
                "dtype": "F32",
                "shape": [1],
                "data_offsets": [off, off + 4]
            }),
        );
        let hdr_bytes = serde_json::to_vec(&Value::Object(hdr)).unwrap();
        let mut f = File::create(&path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hdr_bytes).unwrap();
        // Fill each shard with FP8 code 0x38 (= 1.0 in E4M3FN)
        let payload = vec![0x38u8; PLE_NUM_SHARDS * shard_bytes];
        f.write_all(&payload).unwrap();
        f.write_all(&0.25f32.to_le_bytes()).unwrap();
        drop(f);

        let mut params = PleHashParams {
            shard_rows: rows_per_shard,
            ..Default::default()
        };
        for i in 0..PLE_NUM_HEADS {
            params.head_offsets[i] = (i * 2) as i64;
            params.head_vocab_sizes[i] = 2;
        }
        let reader = AsyncPleReader::open(&path, params).unwrap();
        let mut st = PleNgramState::default();
        let h = reader.prefetch_async(&[42, 99], &mut st).unwrap();
        let bf16 = h.wait().unwrap();
        assert_eq!(bf16.len(), 2 * PLE_EMBED_DIM);
        let expected_bf16 = f32_to_bf16_rn(1.0 * 0.25);
        assert!(bf16.iter().all(|&v| v == expected_bf16));

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn pups_ternary_lookup_row_decode_matches_unpack_py_exact() {
        // Construct a 7-row x 128-col synthetic `.tern` file covering ALL 5 mod-5 row remainders!
        let rows = 7usize;
        let width = PLE_HEAD_DIM;
        let total_trits = rows * width;
        let codes_bytes = total_trits.div_ceil(5);
        let mut trits = vec![0i8; total_trits];
        for (i, t) in trits.iter_mut().enumerate() {
            *t = ((i * 7 + 3) % 3) as i8 - 1; // deterministic {-1, 0, +1}
        }
        let mut buf = vec![0u8; codes_bytes + rows * 2];
        for (b, slot) in buf.iter_mut().enumerate().take(codes_bytes) {
            let mut val = 0u8;
            let mut mul = 1u8;
            for d in 0..5 {
                let idx = b * 5 + d;
                let digit = if idx < total_trits { (trits[idx] + 1) as u8 } else { 0u8 };
                val += digit * mul;
                mul *= 3;
            }
            *slot = val;
        }
        // Row scales in IEEE FP16: include 0.0 (to test clamp_min(1e-8)), 0.5, 0.25, 1.0, etc.
        let scales_f16: [u16; 7] = [0x0000, 0x3800, 0x3400, 0x3C00, 0x3000, 0x3A00, 0x2C00];
        for (r, &s) in scales_f16.iter().enumerate() {
            buf[codes_bytes + r * 2..codes_bytes + r * 2 + 2].copy_from_slice(&s.to_le_bytes());
        }
        let path = std::env::temp_dir().join(format!("qwen4_pups_ple_test_{}.tern", std::process::id()));
        std::fs::write(&path, &buf).unwrap();
        let cpath = CString::new(path.as_os_str().as_bytes()).unwrap();
        let fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY) };
        assert!(fd >= 0);
        for r in 0..rows {
            let mut dst = [0u16; PLE_HEAD_DIM];
            DirectPleFd::read_pups_head_bf16(fd, codes_bytes as u64, r, &mut dst).unwrap();
            let sc = f16_bits_to_f32(scales_f16[r]).max(1e-8);
            for c in 0..width {
                let exp = f32_to_bf16_rn((trits[r * width + c] as f32) * sc);
                assert_eq!(dst[c], exp, "mismatch at row={r} col={c}");
            }
        }
        unsafe { libc::close(fd) };
        // Also verify MmapShard + PUPS_DIGIT5_LUT RAM decode matches DirectPleFd bit-for-bit!
        let mmap_shard = MmapShard::open_populate(&path).unwrap();
        let mut dst_ram = [0u16; PLE_HEAD_DIM];
        for r in 0..rows {
            let mut dst_fd = [0u16; PLE_HEAD_DIM];
            let fd2 = unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY) };
            DirectPleFd::read_pups_head_bf16(fd2, codes_bytes as u64, r, &mut dst_fd).unwrap();
            unsafe { libc::close(fd2) };

            let data = mmap_shard.as_slice();
            let trit_start = r * PLE_HEAD_DIM;
            let byte_start = trit_start / 5;
            let rem = trit_start % 5;
            let byte_end = (trit_start + PLE_HEAD_DIM).div_ceil(5);
            let sc_off = codes_bytes + r * 2;
            let scale = f16_bits_to_f32(u16::from_le_bytes([data[sc_off], data[sc_off + 1]])).max(1e-8);
            let pos_bf = f32_to_bf16_rn(scale);
            let neg_bf = f32_to_bf16_rn(-scale);
            let mut oi = 0usize;
            for (bi, &b) in data[byte_start..byte_end].iter().enumerate() {
                let d0 = if bi == 0 { rem } else { 0 };
                for &dg in &PUPS_DIGIT5_LUT[b as usize][d0..] {
                    if oi < PLE_HEAD_DIM {
                        dst_ram[oi] = match dg { 1 => pos_bf, -1 => neg_bf, _ => 0u16 };
                        oi += 1;
                    }
                }
            }
            assert_eq!(dst_ram, dst_fd, "RAM vs pread mismatch at row={r}");
        }
        drop(mmap_shard);
        let _ = std::fs::remove_file(&path);
    }
}
