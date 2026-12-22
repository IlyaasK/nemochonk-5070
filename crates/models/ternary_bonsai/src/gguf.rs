//! Pure-Rust zero-copy GGUF v2/v3 parser (`memmap2`-backed).
//!
//! Strictly typed metadata + tensor index supporting standard GGML quantization
//! types as well as PrismML's ternary Bonsai formats (`PTQ1_0`, `PQ2_0`, `Q2_0`).

use memmap2::Mmap;
use nemochonk_model::{ModelError, Result};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: usize = 32;

/// GGML tensor quantization / element type IDs as stored in GGUF headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GgmlType(pub u32);

impl GgmlType {
    pub const F32: Self = Self(0);
    pub const F16: Self = Self(1);
    pub const Q4_0: Self = Self(2);
    pub const Q4_1: Self = Self(3);
    pub const Q5_0: Self = Self(6);
    pub const Q5_1: Self = Self(7);
    pub const Q8_0: Self = Self(8);
    pub const Q8_1: Self = Self(9);
    pub const Q2_K: Self = Self(10);
    pub const Q3_K: Self = Self(11);
    pub const Q4_K: Self = Self(12);
    pub const Q5_K: Self = Self(13);
    pub const Q6_K: Self = Self(14);
    pub const Q8_K: Self = Self(15);
    pub const IQ2_XXS: Self = Self(16);
    pub const IQ2_XS: Self = Self(17);
    pub const IQ3_XXS: Self = Self(18);
    pub const IQ1_S: Self = Self(19);
    pub const IQ4_NL: Self = Self(20);
    pub const IQ3_S: Self = Self(21);
    pub const IQ2_S: Self = Self(22);
    pub const IQ4_XS: Self = Self(23);
    pub const I8: Self = Self(24);
    pub const I16: Self = Self(25);
    pub const I32: Self = Self(26);
    pub const I64: Self = Self(27);
    pub const F64: Self = Self(28);
    pub const IQ1_M: Self = Self(29);
    pub const BF16: Self = Self(30);
    pub const TQ1_0: Self = Self(34);
    pub const TQ2_0: Self = Self(35);
    pub const MXFP4: Self = Self(39);
    // PrismML ternary PTQ1_0 (binary-verified from Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf)
    pub const PTQ1_0: Self = Self(143);

    /// `(elements_per_block, bytes_per_block)` if statically known.
    /// Returns `None` for unrecognized custom type IDs (their byte span is still
    /// resolved from adjacent GGUF tensor offsets).
    pub fn block_layout(self) -> Option<(usize, usize)> {
        match self.0 {
            0 => Some((1, 4)),      // F32
            1 => Some((1, 2)),      // F16
            2 => Some((32, 18)),    // Q4_0
            3 => Some((32, 20)),    // Q4_1
            6 => Some((32, 22)),    // Q5_0
            7 => Some((32, 24)),    // Q5_1
            8 => Some((32, 34)),    // Q8_0
            9 => Some((32, 36)),    // Q8_1
            10 => Some((256, 84)),  // Q2_K
            11 => Some((256, 110)), // Q3_K
            12 => Some((256, 144)), // Q4_K
            13 => Some((256, 176)), // Q5_K
            14 => Some((256, 210)), // Q6_K
            15 => Some((256, 292)), // Q8_K
            24 => Some((1, 1)),     // I8
            25 => Some((1, 2)),     // I16
            26 => Some((1, 4)),     // I32
            27 => Some((1, 8)),     // I64
            28 => Some((1, 8)),     // F64
            30 => Some((1, 2)),     // BF16
            34 => Some((256, 54)),  // TQ1_0
            35 => Some((256, 66)),  // TQ2_0
            39 => Some((32, 17)),   // MXFP4
            143 => Some((128, 28)), // PTQ1_0
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self.0 {
            0 => "F32",
            1 => "F16",
            2 => "Q4_0",
            3 => "Q4_1",
            6 => "Q5_0",
            7 => "Q5_1",
            8 => "Q8_0",
            9 => "Q8_1",
            10 => "Q2_K",
            11 => "Q3_K",
            12 => "Q4_K",
            13 => "Q5_K",
            14 => "Q6_K",
            15 => "Q8_K",
            24 => "I8",
            25 => "I16",
            26 => "I32",
            27 => "I64",
            28 => "F64",
            30 => "BF16",
            34 => "TQ1_0",
            35 => "TQ2_0",
            39 => "MXFP4",
            143 => "PTQ1_0",
            _ => "CUSTOM",
        }
    }
}

/// Typed GGUF metadata value.
#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(Vec<GgufValue>),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            GgufValue::U8(v) => Some(v as u64),
            GgufValue::U16(v) => Some(v as u64),
            GgufValue::U32(v) => Some(v as u64),
            GgufValue::U64(v) => Some(v),
            GgufValue::I8(v) if v >= 0 => Some(v as u64),
            GgufValue::I16(v) if v >= 0 => Some(v as u64),
            GgufValue::I32(v) if v >= 0 => Some(v as u64),
            GgufValue::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            GgufValue::U8(v) => Some(v as i64),
            GgufValue::U16(v) => Some(v as i64),
            GgufValue::U32(v) => Some(v as i64),
            GgufValue::U64(v) => i64::try_from(v).ok(),
            GgufValue::I8(v) => Some(v as i64),
            GgufValue::I16(v) => Some(v as i64),
            GgufValue::I32(v) => Some(v as i64),
            GgufValue::I64(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            GgufValue::F32(v) => Some(v),
            GgufValue::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            GgufValue::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            GgufValue::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

/// Metadata entry for a single tensor inside a GGUF file.
///
/// Dimensions follow GGML order (`dims[0] = ne0` is the innermost contiguous
/// dimension, i.e. `K` for a 2D weight matrix `[N, K]`, and `dims[1] = ne1` is
/// the outer row count `N`).
#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    /// Byte offset relative to `data_offset`.
    pub rel_offset: u64,
    /// Exact byte length of this tensor's payload (from known block layout or
    /// bounded by the next tensor's offset / EOF).
    pub n_bytes: usize,
}

impl GgufTensorInfo {
    #[inline]
    pub fn ne0(&self) -> usize {
        self.dims.first().copied().unwrap_or(1) as usize
    }

    #[inline]
    pub fn ne1(&self) -> usize {
        self.dims.get(1).copied().unwrap_or(1) as usize
    }

    #[inline]
    pub fn ne2(&self) -> usize {
        self.dims.get(2).copied().unwrap_or(1) as usize
    }

    #[inline]
    pub fn numel(&self) -> u64 {
        self.dims.iter().copied().fold(1u64, u64::saturating_mul)
    }
}

/// Zero-copy memory-mapped GGUF v2/v3 file.
pub struct GgufFile {
    mmap: Mmap,
    pub version: u32,
    pub alignment: usize,
    pub data_offset: usize,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: Vec<GgufTensorInfo>,
    tensor_map: HashMap<String, usize>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| ModelError::Invalid("GGUF cursor overflow".into()))?;
        if end > self.buf.len() {
            return Err(ModelError::Invalid(format!(
                "GGUF unexpected EOF at byte {} (need {n}, len {})",
                self.pos,
                self.buf.len()
            )));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.take(1)?[0] as i8)
    }

    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn read_i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn read_string(&mut self) -> Result<String> {
        let len = usize::try_from(self.read_u64()?)
            .map_err(|_| ModelError::Invalid("GGUF string length overflow".into()))?;
        let raw = self.take(len)?;
        String::from_utf8(raw.to_vec())
            .map_err(|e| ModelError::Invalid(format!("GGUF non-UTF8 string: {e}")))
    }

    fn read_value(&mut self, vtype: u32) -> Result<GgufValue> {
        match vtype {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_i8()?)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_i16()?)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_i32()?)),
            6 => Ok(GgufValue::F32(self.read_f32()?)),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::Str(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let len = usize::try_from(self.read_u64()?)
                    .map_err(|_| ModelError::Invalid("GGUF array length overflow".into()))?;
                let mut items = Vec::with_capacity(len.min(1 << 20));
                for _ in 0..len {
                    items.push(self.read_value(elem_type)?);
                }
                Ok(GgufValue::Array(items))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_i64()?)),
            12 => Ok(GgufValue::F64(self.read_f64()?)),
            other => Err(ModelError::Invalid(format!(
                "unsupported GGUF metadata value type {other}"
            ))),
        }
    }
}

#[inline]
const fn align_up(v: usize, a: usize) -> usize {
    let mask = a - 1;
    (v + mask) & !mask
}

impl GgufFile {
    /// Open and memory-map a `.gguf` file, parsing its header, metadata, and tensor table.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path.as_ref())?;
        // SAFETY: Read-only mapping of an immutable model checkpoint file.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::parse_mmap(mmap)
    }

    fn parse_mmap(mmap: Mmap) -> Result<Self> {
        let mut cur = Cursor::new(&mmap);
        let magic = cur.take(4)?;
        if magic != GGUF_MAGIC {
            return Err(ModelError::Invalid(format!(
                "bad GGUF magic {magic:?}, expected b\"GGUF\""
            )));
        }
        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            return Err(ModelError::Invalid(format!(
                "unsupported GGUF version {version} (expected 2 or 3)"
            )));
        }
        let tensor_count = usize::try_from(cur.read_u64()?)
            .map_err(|_| ModelError::Invalid("GGUF tensor_count overflow".into()))?;
        let kv_count = usize::try_from(cur.read_u64()?)
            .map_err(|_| ModelError::Invalid("GGUF kv_count overflow".into()))?;

        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = cur.read_string()?;
            let vtype = cur.read_u32()?;
            let val = cur.read_value(vtype)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_u64)
            .map(|a| a as usize)
            .unwrap_or(DEFAULT_ALIGNMENT);
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(ModelError::Invalid(format!(
                "invalid GGUF general.alignment {alignment}"
            )));
        }

        let mut tensors = Vec::with_capacity(tensor_count);
        let mut tensor_map = HashMap::with_capacity(tensor_count);
        for idx in 0..tensor_count {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()? as usize;
            if n_dims > 8 {
                return Err(ModelError::Invalid(format!(
                    "tensor {name} has excessive n_dims={n_dims}"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.read_u64()?);
            }
            let ggml_type = GgmlType(cur.read_u32()?);
            let rel_offset = cur.read_u64()?;
            tensor_map.insert(name.clone(), idx);
            tensors.push(GgufTensorInfo {
                name,
                dims,
                ggml_type,
                rel_offset,
                n_bytes: 0,
            });
        }

        let data_offset = align_up(cur.pos, alignment);
        if data_offset > mmap.len() {
            return Err(ModelError::Invalid(format!(
                "GGUF data_offset {data_offset} exceeds file size {}",
                mmap.len()
            )));
        }
        let payload_len = (mmap.len() - data_offset) as u64;

        // Sort tensor indices by relative offset to determine exact span bounds
        // even for custom/new GGML quant type IDs.
        let mut order: Vec<usize> = (0..tensors.len()).collect();
        order.sort_by_key(|&i| tensors[i].rel_offset);
        for pos in 0..order.len() {
            let i = order[pos];
            let start = tensors[i].rel_offset;
            let next_off = if pos + 1 < order.len() {
                tensors[order[pos + 1]].rel_offset
            } else {
                payload_len
            };
            if start > payload_len || next_off < start {
                return Err(ModelError::Invalid(format!(
                    "invalid tensor offset for {}: start={start}, next={next_off}, payload={payload_len}",
                    tensors[i].name
                )));
            }
            let span_bytes = (next_off - start) as usize;
            let exact_bytes = if let Some((blk_elems, blk_bytes)) = tensors[i].ggml_type.block_layout() {
                let ne0 = tensors[i].ne0();
                let outer = tensors[i].dims.iter().skip(1).copied().fold(1u64, u64::saturating_mul) as usize;
                let row_bytes = ne0.div_ceil(blk_elems) * blk_bytes;
                let calc = row_bytes * outer;
                if calc > span_bytes {
                    return Err(ModelError::Invalid(format!(
                        "tensor {} calculated size {calc} exceeds GGUF span {span_bytes}",
                        tensors[i].name
                    )));
                }
                calc
            } else {
                span_bytes
            };
            tensors[i].n_bytes = exact_bytes;
        }

        Ok(GgufFile {
            mmap,
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
            tensor_map,
        })
    }

    pub fn file_len(&self) -> usize {
        self.mmap.len()
    }

    pub fn meta(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(GgufValue::as_str)
    }

    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(GgufValue::as_u64)
    }

    pub fn meta_u32(&self, key: &str) -> Option<u32> {
        self.meta_u64(key).and_then(|v| u32::try_from(v).ok())
    }

    pub fn meta_usize(&self, key: &str) -> Option<usize> {
        self.meta_u64(key).and_then(|v| usize::try_from(v).ok())
    }

    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(GgufValue::as_f32)
    }

    pub fn meta_bool(&self, key: &str) -> Option<bool> {
        self.metadata.get(key).and_then(GgufValue::as_bool)
    }

    pub fn meta_str_array(&self, key: &str) -> Option<Vec<&str>> {
        let arr = self.metadata.get(key)?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(v.as_str()?);
        }
        Some(out)
    }

    pub fn meta_i32_array(&self, key: &str) -> Option<Vec<i32>> {
        let arr = self.metadata.get(key)?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(i32::try_from(v.as_i64()?).ok()?);
        }
        Some(out)
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensor_map.contains_key(name)
    }

    pub fn tensor_info(&self, name: &str) -> Result<&GgufTensorInfo> {
        let &idx = self
            .tensor_map
            .get(name)
            .ok_or_else(|| ModelError::NotFound(format!("missing GGUF tensor {name:?}")))?;
        Ok(&self.tensors[idx])
    }

    /// Return the zero-copy byte slice for tensor `name`.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self.tensor_info(name)?;
        self.tensor_bytes_by_info(info)
    }

    /// Return the zero-copy byte slice for a resolved [`GgufTensorInfo`].
    pub fn tensor_bytes_by_info(&self, info: &GgufTensorInfo) -> Result<&[u8]> {
        let start = self
            .data_offset
            .checked_add(info.rel_offset as usize)
            .ok_or_else(|| ModelError::Invalid("GGUF tensor offset overflow".into()))?;
        let end = start
            .checked_add(info.n_bytes)
            .ok_or_else(|| ModelError::Invalid("GGUF tensor end overflow".into()))?;
        if end > self.mmap.len() {
            return Err(ModelError::Invalid(format!(
                "GGUF tensor {} range {start}..{end} exceeds file len {}",
                info.name,
                self.mmap.len()
            )));
        }
        Ok(&self.mmap[start..end])
    }

    /// Return all tensor names matching a prefix.
    pub fn tensor_names_with_prefix<'a>(&'a self, prefix: &'a str) -> impl Iterator<Item = &'a str> {
        self.tensors
            .iter()
            .filter(move |t| t.name.starts_with(prefix))
            .map(|t| t.name.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn parses_synthetic_gguf_v3() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&2u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&3u64.to_le_bytes()); // kv_count

        // KV 1: general.architecture = "qwen35"
        write_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut buf, "qwen35");

        // KV 2: general.alignment = 64
        write_str(&mut buf, "general.alignment");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&64u32.to_le_bytes());

        // KV 3: tokenizer.ggml.tokens = ["a", "b"]
        write_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        buf.extend_from_slice(&2u64.to_le_bytes());
        write_str(&mut buf, "a");
        write_str(&mut buf, "b");

        // Tensor 0: f32 [4] at rel_offset 0
        write_str(&mut buf, "t0");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0u64.to_le_bytes());

        // Tensor 1: PTQ1_0 (type 143) [128, 2] at rel_offset 64 -> 2 * 28 = 56 bytes
        write_str(&mut buf, "t1");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&128u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&143u32.to_le_bytes());
        buf.extend_from_slice(&64u64.to_le_bytes());

        while buf.len() % 64 != 0 {
            buf.push(0);
        }
        // Payload: 64 bytes for t0 (16 bytes used + 48 pad) + 56 bytes for t1
        for x in [1.0f32, 2.0, 3.0, 4.0] {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        buf.resize(buf.len() + 48, 0);
        buf.extend_from_slice(&[0xABu8; 56]);

        let tmp = std::env::temp_dir().join("nemochonk_ternary_bonsai_test.gguf");
        {
            let mut f = File::create(&tmp).unwrap();
            f.write_all(&buf).unwrap();
        }
        let gguf = GgufFile::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(gguf.version, 3);
        assert_eq!(gguf.alignment, 64);
        assert_eq!(gguf.meta_str("general.architecture"), Some("qwen35"));
        assert_eq!(
            gguf.meta_str_array("tokenizer.ggml.tokens"),
            Some(vec!["a", "b"])
        );
        let t0 = gguf.tensor_bytes("t0").unwrap();
        assert_eq!(t0.len(), 16);
        assert_eq!(f32::from_le_bytes(t0[4..8].try_into().unwrap()), 2.0);
        let t1 = gguf.tensor_bytes("t1").unwrap();
        assert_eq!(t1.len(), 56);
        assert!(t1.iter().all(|&b| b == 0xAB));
    }
}
