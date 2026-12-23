//! Pure-Rust reader for `Underdog-Bark-3.0-Plus` (`model.bark`, formats `bark-levels-v2` / `v3`).
//!
//! Decodes:
//! - Optional `.xz` side blobs via `dlopen("liblzma.so.5")` (`lzma_stream_buffer_decode`, zero cargo deps)
//! - Exact 24-bit stack rANS bit-identical to `constriction==0.5.0` `AnsCoder` + `Categorical(perfect=False)`
//! - Lossless `levels2` encoder matrices: packed 4-bit code nibbles (`0..2K`) + per-row FP16 levels!
//! - Exact `ansint5` / `ansint6` matrices -> FP32 (or BF16)
//! - Exact `raw` small tensors (`f32` stored as `f16`, `i32`, `i64`)

use memmap2::Mmap;
use serde::Deserialize;
use std::ffi::{c_char, c_int, c_void, CString};
use std::fs::File;
use std::path::Path;
use std::sync::LazyLock;

const RANS_PREC: u32 = 24;
const RANS_TOTAL: u64 = 1u64 << RANS_PREC;
const RANS_MASK: u64 = RANS_TOTAL - 1;
const RANS_NUM_CLASSES: usize = 16;

type FnLzmaDecode = unsafe extern "C" fn(
    memlimit: *mut u64,
    flags: u32,
    allocator: *const c_void,
    in_buf: *const u8,
    in_pos: *mut usize,
    in_size: usize,
    out_buf: *mut u8,
    out_pos: *mut usize,
    out_size: usize,
) -> c_int;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

struct LibLzma {
    _handle: *mut c_void,
    decode: FnLzmaDecode,
}

unsafe impl Send for LibLzma {}
unsafe impl Sync for LibLzma {}

static LIBLZMA: LazyLock<Result<LibLzma, String>> = LazyLock::new(|| {
    let name = CString::new("liblzma.so.5").unwrap();
    let handle = unsafe { dlopen(name.as_ptr(), 2 /* RTLD_NOW */) };
    if handle.is_null() {
        return Err("dlopen(\"liblzma.so.5\") failed (required for bark-levels-v3 xz blobs)".into());
    }
    let sym_name = CString::new("lzma_stream_buffer_decode").unwrap();
    let sym = unsafe { dlsym(handle, sym_name.as_ptr()) };
    if sym.is_null() {
        return Err("missing symbol lzma_stream_buffer_decode in liblzma.so.5".into());
    }
    let decode: FnLzmaDecode = unsafe { std::mem::transmute(sym) };
    Ok(LibLzma {
        _handle: handle,
        decode,
    })
});

fn xz_decompress(src: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let lib = LIBLZMA.as_ref().map_err(|e| e.clone())?;
    let mut out = vec![0u8; expected_len];
    let mut memlimit: u64 = 512 * 1024 * 1024;
    let mut in_pos = 0usize;
    let mut out_pos = 0usize;
    let rc = unsafe {
        (lib.decode)(
            &mut memlimit,
            0,
            std::ptr::null(),
            src.as_ptr(),
            &mut in_pos,
            src.len(),
            out.as_mut_ptr(),
            &mut out_pos,
            out.len(),
        )
    };
    if rc != 0 {
        return Err(format!("lzma_stream_buffer_decode failed rc={rc}"));
    }
    if out_pos != expected_len {
        return Err(format!(
            "xz decoded {out_pos} bytes, expected {expected_len}"
        ));
    }
    Ok(out)
}

#[derive(Debug, Clone, Deserialize)]
pub struct BarkEntry {
    pub n: String,
    pub k: String,
    pub shape: Vec<usize>,
    #[serde(default)]
    pub dtype: Option<String>,
    #[serde(rename = "K", default)]
    pub num_levels: usize,
    #[serde(default)]
    pub lev: usize,
    #[serde(default)]
    pub zl: bool,
    #[serde(default)]
    pub s: usize,
    #[serde(default)]
    pub zs: bool,
    #[serde(default)]
    pub meta: usize,
    #[serde(default)]
    pub b: usize,
    #[serde(default)]
    pub zr: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BarkHeader {
    pub format: String,
    pub config: String,
    pub index: Vec<BarkEntry>,
}

/// Lossless decoded `levels2` matrix: packed 4-bit code nibbles `[rows, cols/2]` + per-row FP16 magnitudes `[rows, K]`.
#[derive(Debug, Clone)]
pub struct DecodedLevels2 {
    pub rows: usize,
    pub cols: usize,
    pub num_levels: usize,
    /// Raw 4-bit-per-element nibble-packed codes (`even = lo nibble, odd = hi nibble`), values `0..=2K`.
    pub packed_codes: Vec<u8>,
    /// Per-row `u16` IEEE-754 half-precision magnitudes `[rows * K]`.
    pub levels_f16: Vec<u16>,
}

impl DecodedLevels2 {
    /// Convert a single `(row, col)` entry to exact `f32` (matching `bark_loader.py`).
    #[inline]
    pub fn get_f32(&self, r: usize, c: usize) -> f32 {
        let byte = self.packed_codes[r * (self.cols / 2) + (c / 2)];
        let code = if (c & 1) == 0 {
            (byte & 0x0F) as usize
        } else {
            (byte >> 4) as usize
        };
        if code == 0 {
            0.0
        } else if code <= self.num_levels {
            f16_to_f32(self.levels_f16[r * self.num_levels + (code - 1)])
        } else {
            -f16_to_f32(self.levels_f16[r * self.num_levels + (code - self.num_levels - 1)])
        }
    }

    /// Expand the entire matrix into row-major `f32`.
    pub fn to_f32_vec(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.rows * self.cols);
        for r in 0..self.rows {
            let lev_row = &self.levels_f16[r * self.num_levels..(r + 1) * self.num_levels];
            let mut lut = [0.0f32; 16];
            for (k, &h) in lev_row.iter().enumerate() {
                let v = f16_to_f32(h);
                lut[k + 1] = v;
                lut[self.num_levels + k + 1] = -v;
            }
            let row_bytes = &self.packed_codes[r * (self.cols / 2)..(r + 1) * (self.cols / 2)];
            for &b in row_bytes {
                out.push(lut[(b & 0x0F) as usize]);
                out.push(lut[(b >> 4) as usize]);
            }
        }
        out
    }

    /// Expand the entire matrix into row-major `bf16` (round-to-nearest-even).
    pub fn to_bf16_vec(&self) -> Vec<u16> {
        let mut out = Vec::with_capacity(self.rows * self.cols);
        for r in 0..self.rows {
            let lev_row = &self.levels_f16[r * self.num_levels..(r + 1) * self.num_levels];
            let mut lut = [0u16; 16];
            for (k, &h) in lev_row.iter().enumerate() {
                let v = f16_to_f32(h);
                lut[k + 1] = f32_to_bf16(v);
                lut[self.num_levels + k + 1] = f32_to_bf16(-v);
            }
            let row_bytes = &self.packed_codes[r * (self.cols / 2)..(r + 1) * (self.cols / 2)];
            for &b in row_bytes {
                out.push(lut[(b & 0x0F) as usize]);
                out.push(lut[(b >> 4) as usize]);
            }
        }
        out
    }

    /// Build padded 8-entry BF16 lookup table per row `[rows * 8]`:
    /// `[0, +l1, +l2, (+l3), -l1, -l2, (-l3), 0]`.
    pub fn build_bf16_lut8(&self) -> Vec<u16> {
        let k = self.num_levels;
        let mut lut8 = vec![0u16; self.rows * 8];
        for r in 0..self.rows {
            let lev_row = &self.levels_f16[r * k..(r + 1) * k];
            let dst = &mut lut8[r * 8..(r + 1) * 8];
            for (i, &h) in lev_row.iter().enumerate() {
                let v = f16_to_f32(h);
                dst[1 + i] = f32_to_bf16(v);
                dst[1 + k + i] = f32_to_bf16(-v);
            }
        }
        lut8
    }

    /// Build padded 8-entry EXACT IEEE-754 FP16 lookup table per row `[rows * 8]`
    /// (zero lossy conversion; unlocks RTX 5070 GB205 full-rate 141.4 TF FP16-F32 HMMA!).
    /// `[0, +l1, +l2, (+l3), -l1, -l2, (-l3), 0]`.
    pub fn build_fp16_lut8(&self) -> Vec<u16> {
        let k = self.num_levels;
        let mut lut8 = vec![0u16; self.rows * 8];
        for r in 0..self.rows {
            let lev_row = &self.levels_f16[r * k..(r + 1) * k];
            let dst = &mut lut8[r * 8..(r + 1) * 8];
            for (i, &h) in lev_row.iter().enumerate() {
                dst[1 + i] = h;
                dst[1 + k + i] = h ^ 0x8000;
            }
        }
        lut8
    }
}

#[derive(Debug, Clone)]
pub enum DecodedTensor {
    Levels2(DecodedLevels2),
    F32(Vec<f32>),
    I32(Vec<i32>),
    I64(Vec<i64>),
}

/// Memory-mapped `.bark` archive with exact offset index.
pub struct BarkArchive {
    pub header: BarkHeader,
    pub offsets: Vec<usize>,
    mmap: Mmap,
}

impl BarkArchive {
    pub fn read_header_only(path: &Path) -> Result<BarkHeader, String> {
        use std::io::Read;
        let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)
            .map_err(|e| format!("read header len: {e}"))?;
        let n = u64::from_le_bytes(len_buf) as usize;
        let mut hdr_buf = vec![0u8; n];
        f.read_exact(&mut hdr_buf)
            .map_err(|e| format!("read header json: {e}"))?;
        let hdr: BarkHeader =
            serde_json::from_slice(&hdr_buf).map_err(|e| format!("parse bark header: {e}"))?;
        if hdr.format != "bark-levels-v2" && hdr.format != "bark-levels-v3" {
            return Err(format!("unsupported .bark format {:?}", hdr.format));
        }
        Ok(hdr)
    }

    pub fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file).map_err(|e| format!("mmap {}: {e}", path.display()))? };
        if mmap.len() < 8 {
            return Err("model.bark shorter than 8 bytes".into());
        }
        let n = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        if 8 + n > mmap.len() {
            return Err("model.bark header overflows file".into());
        }
        let header: BarkHeader = serde_json::from_slice(&mmap[8..8 + n])
            .map_err(|e| format!("parse bark header: {e}"))?;
        if header.format != "bark-levels-v2" && header.format != "bark-levels-v3" {
            return Err(format!("unsupported .bark format {:?}", header.format));
        }
        let mut offsets = Vec::with_capacity(header.index.len());
        let mut p = 8 + n;
        for e in &header.index {
            offsets.push(p);
            p += match e.k.as_str() {
                "levels2" => e.lev + e.meta + e.b,
                "raw" => e.b,
                k if k.starts_with("ansint") => e.s + e.meta + e.b,
                other => return Err(format!("unknown bark entry kind {other:?}")),
            };
        }
        if p > mmap.len() {
            return Err(format!(
                "model.bark payload ({p}) exceeds file size ({})",
                mmap.len()
            ));
        }
        Ok(Self {
            header,
            offsets,
            mmap,
        })
    }

    pub fn find(&self, name: &str) -> Option<(usize, &BarkEntry)> {
        self.header
            .index
            .iter()
            .enumerate()
            .find(|(_, e)| e.n == name)
    }

    pub fn decode_entry(&self, idx: usize) -> Result<DecodedTensor, String> {
        let e = &self.header.index[idx];
        let mut p = self.offsets[idx];
        match e.k.as_str() {
            "levels2" => {
                let rows = e.shape[0];
                let cols: usize = e.shape[1..].iter().product();
                if !cols.is_multiple_of(2) {
                    return Err(format!("levels2 {} has odd cols {cols}", e.n));
                }
                let k_lev = e.num_levels;
                if k_lev == 0 || k_lev > 3 {
                    return Err(format!("levels2 {} unsupported K={k_lev}", e.n));
                }
                let lev_raw = &self.mmap[p..p + e.lev];
                p += e.lev;
                let meta = &self.mmap[p..p + e.meta];
                p += e.meta;
                let words_b = &self.mmap[p..p + e.b];

                let expected_lev_bytes = rows * k_lev * 2;
                let lev_bytes = if e.zl {
                    xz_decompress(lev_raw, expected_lev_bytes)?
                } else {
                    if lev_raw.len() != expected_lev_bytes {
                        return Err(format!("levels2 {} lev len mismatch", e.n));
                    }
                    lev_raw.to_vec()
                };
                let mut levels_f16 = Vec::with_capacity(rows * k_lev);
                for chunk in lev_bytes.chunks_exact(2) {
                    levels_f16.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }

                let nb = (cols * 4).div_ceil(8);
                let n_sym = 2 * k_lev + 1;
                if meta.len() != nb + RANS_NUM_CLASSES * n_sym * 4 {
                    return Err(format!("levels2 {} meta len mismatch", e.n));
                }
                // Column classes packed MSB-first 4 bits per column.
                let mut cls = vec![0u8; cols];
                for (j, slot) in cls.iter_mut().enumerate() {
                    let b = meta[j / 2];
                    *slot = if (j & 1) == 0 { b >> 4 } else { b & 0x0F };
                }

                let counts_raw = &meta[nb..];
                let mut counts = vec![0u32; RANS_NUM_CLASSES * n_sym];
                for (i, ch) in counts_raw.chunks_exact(4).enumerate() {
                    counts[i] = u32::from_le_bytes(ch.try_into().unwrap());
                }

                let mut decoder = RansDecoder::from_le_bytes(words_b)?;
                let mut packed_codes = vec![0u8; rows * (cols / 2)];
                let half_cols = cols / 2;

                let mut class_cols = Vec::with_capacity(cols / 8);
                let mut syms = Vec::new();
                for c in 0..RANS_NUM_CLASSES {
                    class_cols.clear();
                    for (j, &cj) in cls.iter().enumerate() {
                        if cj as usize == c {
                            class_cols.push(j);
                        }
                    }
                    if class_cols.is_empty() {
                        continue;
                    }
                    let model = RansCdf::from_counts(&counts[c * n_sym..(c + 1) * n_sym]);
                    syms.resize(rows * class_cols.len(), 0);
                    decoder.decode_slice(&model, &mut syms);
                    // Layout matches `.reshape(len(idx), rows).T`.
                    for (pos_i, &col_j) in class_cols.iter().enumerate() {
                        let byte_col = col_j / 2;
                        let shift = (col_j & 1) * 4;
                        let base = pos_i * rows;
                        for r in 0..rows {
                            packed_codes[r * half_cols + byte_col] |= syms[base + r] << shift;
                        }
                    }
                }

                Ok(DecodedTensor::Levels2(DecodedLevels2 {
                    rows,
                    cols,
                    num_levels: k_lev,
                    packed_codes,
                    levels_f16,
                }))
            }
            k if k.starts_with("ansint") => {
                let bits: u32 = k[6..]
                    .parse()
                    .map_err(|_| format!("bad ansint kind {k:?}"))?;
                let rows = e.shape[0];
                let total_syms: usize = e.shape.iter().product();
                let s_raw = &self.mmap[p..p + e.s];
                p += e.s;
                let meta = &self.mmap[p..p + e.meta];
                p += e.meta;
                let words_b = &self.mmap[p..p + e.b];

                let expected_s = rows * 2;
                let s_bytes = if e.zs {
                    xz_decompress(s_raw, expected_s)?
                } else {
                    if s_raw.len() != expected_s {
                        return Err(format!("ansint {} scale len mismatch", e.n));
                    }
                    s_raw.to_vec()
                };
                let mut scales = Vec::with_capacity(rows);
                for ch in s_bytes.chunks_exact(2) {
                    scales.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
                }
                let n_sym = meta.len() / 4;
                let mut counts = Vec::with_capacity(n_sym);
                for ch in meta.chunks_exact(4) {
                    counts.push(u32::from_le_bytes(ch.try_into().unwrap()));
                }
                let model = RansCdf::from_counts(&counts);
                let mut decoder = RansDecoder::from_le_bytes(words_b)?;
                let mut syms = vec![0u8; total_syms];
                decoder.decode_slice(&model, &mut syms);

                let bias = (1i32 << (bits - 1)) - 1;
                let cols = total_syms / rows;
                let mut out = Vec::with_capacity(total_syms);
                for r in 0..rows {
                    let s = scales[r];
                    let row_syms = &syms[r * cols..(r + 1) * cols];
                    for &sym in row_syms {
                        out.push((sym as i32 - bias) as f32 * s);
                    }
                }
                Ok(DecodedTensor::F32(out))
            }
            "raw" => {
                let raw_b = &self.mmap[p..p + e.b];
                let numel: usize = if e.shape.is_empty() {
                    1
                } else {
                    e.shape.iter().product()
                };
                let dtype = e.dtype.as_deref().unwrap_or("torch.float32");
                let elem_bytes = match dtype {
                    "torch.int64" => 8,
                    "torch.int32" => 4,
                    _ => 2, // float16 storage for float32/float16 tensors
                };
                let expected = numel * elem_bytes;
                let bytes = if e.zr {
                    xz_decompress(raw_b, expected)?
                } else {
                    if raw_b.len() != expected {
                        return Err(format!("raw {} len {} != {expected}", e.n, raw_b.len()));
                    }
                    raw_b.to_vec()
                };
                match dtype {
                    "torch.int64" => Ok(DecodedTensor::I64(
                        bytes
                            .chunks_exact(8)
                            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                            .collect(),
                    )),
                    "torch.int32" => Ok(DecodedTensor::I32(
                        bytes
                            .chunks_exact(4)
                            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                            .collect(),
                    )),
                    _ => Ok(DecodedTensor::F32(
                        bytes
                            .chunks_exact(2)
                            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                            .collect(),
                    )),
                }
            }
            other => Err(format!("unknown bark entry kind {other:?}")),
        }
    }
}

struct RansCdf {
    cdf: Vec<u32>,
    pmf: Vec<u64>,
    n_sym: usize,
}

impl RansCdf {
    /// Exact match to `constriction==0.5.0` `Categorical(counts/counts.sum(), perfect=False)`.
    fn from_counts(counts: &[u32]) -> Self {
        let n_sym = counts.len();
        let sum: f64 = counts.iter().map(|&c| c as f64).sum();
        let free = (RANS_TOTAL - n_sym as u64) as f64;
        let mut cdf = vec![0u32; n_sym + 1];
        let mut cs = 0.0f64;
        for i in 0..n_sym - 1 {
            cs += (counts[i] as f64) / sum;
            cdf[i + 1] = (cs * free).floor() as u32 + (i as u32) + 1;
        }
        cdf[n_sym] = RANS_TOTAL as u32;
        let mut pmf = Vec::with_capacity(n_sym);
        for i in 0..n_sym {
            pmf.push((cdf[i + 1] - cdf[i]) as u64);
        }
        Self { cdf, pmf, n_sym }
    }

    #[inline(always)]
    fn lookup(&self, q: u32) -> usize {
        if self.n_sym <= 8 {
            let mut s = 0usize;
            while s + 1 < self.n_sym && self.cdf[s + 1] <= q {
                s += 1;
            }
            s
        } else {
            // Binary search largest s such that cdf[s] <= q.
            let mut lo = 0usize;
            let mut hi = self.n_sym;
            while lo + 1 < hi {
                let mid = (lo + hi) >> 1;
                if self.cdf[mid] <= q {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        }
    }
}

struct RansDecoder {
    words: Vec<u32>,
    state: u64,
}

impl RansDecoder {
    fn from_le_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 4 || !bytes.len().is_multiple_of(4) {
            return Err(format!("invalid rANS word buffer len {}", bytes.len()));
        }
        let mut words = Vec::with_capacity(bytes.len() / 4);
        for ch in bytes.chunks_exact(4) {
            words.push(u32::from_le_bytes(ch.try_into().unwrap()));
        }
        let mut state = words.pop().unwrap() as u64;
        if state < (1u64 << 32) {
            if let Some(lo) = words.pop() {
                state = (state << 32) | (lo as u64);
            }
        }
        Ok(Self { words, state })
    }

    #[inline]
    fn decode_slice(&mut self, model: &RansCdf, out: &mut [u8]) {
        let mut state = self.state;
        for dst in out.iter_mut() {
            let q = (state & RANS_MASK) as u32;
            let s = model.lookup(q);
            *dst = s as u8;
            let lcdf = model.cdf[s] as u64;
            let freq = model.pmf[s];
            state = (state >> RANS_PREC) * freq + (q as u64 - lcdf);
            if state < (1u64 << 32) {
                if let Some(w) = self.words.pop() {
                    state = (state << 32) | (w as u64);
                }
            }
        }
        self.state = state;
    }
}

/// Exact IEEE-754 binary16 -> binary32 conversion.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// IEEE-754 binary32 -> bfloat16 (round-to-nearest-even).
#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7F80_0000) == 0x7F80_0000 && (bits & 0x007F_FFFF) != 0 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let round = 0x7FFFu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(round) >> 16) as u16
}

/// IEEE-754 bfloat16 -> binary32.
#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}
