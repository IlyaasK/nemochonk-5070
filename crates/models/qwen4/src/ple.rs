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
    bounce: AlignedBounce,
}

impl DirectPleFd {
    fn open(path: &Path) -> std::io::Result<Self> {
        let cpath = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "NUL in path"))?;
        let mut fd = unsafe {
            libc::open(
                cpath.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECT | libc::O_CLOEXEC,
            )
        };
        let mut direct = true;
        if fd < 0 {
            // Fall back cleanly on tmpfs or filesystems that reject O_DIRECT.
            fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
            direct = false;
        }
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(DirectPleFd {
            fd,
            direct,
            bounce: AlignedBounce::new(8192),
        })
    }

    /// Read 128 FP8 E4M3 bytes at `abs_offset`, dequantize * `scale` into `dst_bf16[..128]`.
    fn read_head_bf16(
        &self,
        abs_offset: u64,
        scale: f32,
        dst_bf16: &mut [u16],
    ) -> std::io::Result<()> {
        debug_assert_eq!(dst_bf16.len(), PLE_HEAD_DIM);
        let e4m3 = &*E4M3_TO_F32;
        if self.direct {
            let aligned_off = abs_offset & !4095u64;
            let delta = (abs_offset - aligned_off) as usize;
            let read_len = if delta + PLE_HEAD_DIM <= 4096 { 4096 } else { 8192 };
            let n = unsafe {
                libc::pread(
                    self.fd,
                    self.bounce.ptr.cast(),
                    read_len,
                    aligned_off as libc::off_t,
                )
            };
            if n < (delta + PLE_HEAD_DIM) as isize {
                return Err(std::io::Error::last_os_error());
            }
            let raw = &self.bounce.as_slice()[delta..delta + PLE_HEAD_DIM];
            for (o, &b) in dst_bf16.iter_mut().zip(raw.iter()) {
                *o = f32_to_bf16_rn(e4m3[b as usize] * scale);
            }
            Ok(())
        } else {
            let mut raw = [0u8; PLE_HEAD_DIM];
            let n = unsafe {
                libc::pread(
                    self.fd,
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

/// Asynchronous background NVMe PLE reader so `2 KiB/tok` `O_DIRECT`/`pread`
/// completes completely overlapped behind Layer 0 GDN + MoE!
pub struct AsyncPleReader {
    params: PleHashParams,
    tx: Option<Sender<PleRequest>>,
    worker: Option<JoinHandle<()>>,
}

/// Handle to an in-flight async PLE lookup launched before Layer 0.
pub struct PlePrefetchHandle {
    rx: Receiver<std::io::Result<Vec<u16>>>,
}

impl PlePrefetchHandle {
    /// Wait for the background NVMe reads to finish and return `[T, 2048]` BF16 embeddings.
    pub fn wait(self) -> Result<Vec<u16>> {
        let res = self
            .rx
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
                while let Ok(req) = rx.recv() {
                    let t_len = req.rows.len();
                    let mut out = vec![0u16; t_len * PLE_EMBED_DIM];
                    let mut err: Option<std::io::Error> = None;
                    'outer: for (t, head_rows) in req.rows.iter().enumerate() {
                        for (h, &(shard, row)) in head_rows.iter().enumerate() {
                            let abs_off = layout.row_byte_offset(shard, row);
                            let dst_off = t * PLE_EMBED_DIM + h * PLE_HEAD_DIM;
                            if let Err(e) = fd.read_head_bf16(
                                abs_off,
                                scale,
                                &mut out[dst_off..dst_off + PLE_HEAD_DIM],
                            ) {
                                err = Some(e);
                                break 'outer;
                            }
                        }
                    }
                    let _ = match err {
                        Some(e) => req.reply.send(Err(e)),
                        None => req.reply.send(Ok(out)),
                    };
                }
            })
            .map_err(ModelError::Io)?;

        Ok(AsyncPleReader {
            params,
            tx: Some(tx),
            worker: Some(worker),
        })
    }

    pub fn params(&self) -> &PleHashParams {
        &self.params
    }

    /// Launch non-blocking NVMe lookup for `tokens`, advancing `state` with EOS reset.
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
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .as_ref()
            .ok_or_else(|| ModelError::Invalid("PLE worker already shut down".into()))?
            .send(PleRequest {
                rows,
                reply: reply_tx,
            })
            .map_err(|_| ModelError::Invalid("PLE worker send failed".into()))?;
        Ok(PlePrefetchHandle { rx: reply_rx })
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
}
