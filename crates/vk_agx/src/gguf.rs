//! Zero-copy `mmap` GGUF v2/v3 parser supporting standard and PrismML ternary tensor types.

use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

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
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            GgufValue::U8(v) => Some(v as u64),
            GgufValue::U16(v) => Some(v as u64),
            GgufValue::U32(v) => Some(v as u64),
            GgufValue::U64(v) => Some(v),
            GgufValue::I32(v) if v >= 0 => Some(v as u64),
            GgufValue::I64(v) if v >= 0 => Some(v as u64),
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

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>, // GGML order: ne0 (innermost/K), ne1 (outer/N), ...
    pub ggml_type: u32,
    pub offset: u64,    // relative to data_offset
}

pub struct GgufFile {
    mmap: Mmap,
    pub version: u32,
    pub alignment: usize,
    pub data_offset: usize,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
    pub tensor_order: Vec<String>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.buf.len() {
            return Err(format!("GGUF EOF at {} + {}", self.pos, n));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> { Ok(self.read_bytes(1)?[0]) }
    fn i8(&mut self) -> Result<i8, String> { Ok(self.u8()? as i8) }
    fn u16(&mut self) -> Result<u16, String> { Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap())) }
    fn i16(&mut self) -> Result<i16, String> { Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap())) }
    fn u32(&mut self) -> Result<u32, String> { Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap())) }
    fn i32(&mut self) -> Result<i32, String> { Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64, String> { Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap())) }
    fn i64(&mut self) -> Result<i64, String> { Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap())) }
    fn f32(&mut self) -> Result<f32, String> { Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap())) }
    fn f64(&mut self) -> Result<f64, String> { Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap())) }

    fn string(&mut self) -> Result<String, String> {
        let len = self.u64()? as usize;
        let b = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }

    fn value(&mut self, vtype: u32) -> Result<GgufValue, String> {
        Ok(match vtype {
            0 => GgufValue::U8(self.u8()?),
            1 => GgufValue::I8(self.i8()?),
            2 => GgufValue::U16(self.u16()?),
            3 => GgufValue::I16(self.i16()?),
            4 => GgufValue::U32(self.u32()?),
            5 => GgufValue::I32(self.i32()?),
            6 => GgufValue::F32(self.f32()?),
            7 => GgufValue::Bool(self.u8()? != 0),
            8 => GgufValue::String(self.string()?),
            9 => {
                let elem_type = self.u32()?;
                let count = self.u64()? as usize;
                let mut arr = Vec::with_capacity(count.min(4096));
                for _ in 0..count {
                    arr.push(self.value(elem_type)?);
                }
                GgufValue::Array(arr)
            }
            10 => GgufValue::U64(self.u64()?),
            11 => GgufValue::I64(self.i64()?),
            12 => GgufValue::F64(self.f64()?),
            other => return Err(format!("unknown GGUF value type {other}")),
        })
    }
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let f = File::open(path.as_ref())
            .map_err(|e| format!("open {}: {e}", path.as_ref().display()))?;
        let mmap = unsafe { Mmap::map(&f) }
            .map_err(|e| format!("mmap {}: {e}", path.as_ref().display()))?;

        let mut cur = Cursor { buf: &mmap, pos: 0 };
        let magic = cur.read_bytes(4)?;
        if magic != b"GGUF" {
            return Err("Not a GGUF file (bad magic)".into());
        }
        let version = cur.u32()?;
        if !(2..=3).contains(&version) {
            return Err(format!("Unsupported GGUF version {version}"));
        }
        let n_tensors = cur.u64()? as usize;
        let n_kv = cur.u64()? as usize;

        let mut metadata = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = cur.string()?;
            let vtype = cur.u32()?;
            let val = cur.value(vtype)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32) as usize;

        let mut tensors = HashMap::with_capacity(n_tensors);
        let mut tensor_order = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = cur.string()?;
            let n_dims = cur.u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.u64()?);
            }
            let ggml_type = cur.u32()?;
            let offset = cur.u64()?;
            tensor_order.push(name.clone());
            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    dims,
                    ggml_type,
                    offset,
                },
            );
        }

        let data_offset = (cur.pos + alignment - 1) & !(alignment - 1);
        Ok(GgufFile {
            mmap,
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
            tensor_order,
        })
    }

    pub fn tensor_slice(&self, name: &str, byte_len: usize) -> Result<&[u8], String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing GGUF tensor `{name}`"))?;
        let start = self.data_offset + info.offset as usize;
        if start + byte_len > self.mmap.len() {
            return Err(format!(
                "GGUF tensor `{name}` out of bounds ({start} + {byte_len} > {})",
                self.mmap.len()
            ));
        }
        Ok(&self.mmap[start..start + byte_len])
    }

    /// Raw slice starting at tensor offset through next tensor (or EOF).
    pub fn tensor_bytes_raw(&self, name: &str) -> Result<(&GgufTensorInfo, &[u8]), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing GGUF tensor `{name}`"))?;
        let start = self.data_offset + info.offset as usize;
        Ok((info, &self.mmap[start..]))
    }

    pub fn raw_data(&self) -> &[u8] {
        &self.mmap[self.data_offset..]
    }

    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(|v| v.as_u64())
    }

    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(|v| v.as_f32())
    }

    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(|v| v.as_str())
    }
}
