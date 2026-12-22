//! Zero-copy `mmap` multi-shard Safetensors checkpoint loader.

use memmap2::Mmap;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    U8,
    I8,
    I16,
    F8E4M3,
    U32,
    I32,
    I64,
    Other,
}

impl DType {
    fn parse(s: &str) -> Self {
        match s {
            "F32" => DType::F32,
            "F16" => DType::F16,
            "BF16" => DType::BF16,
            "U8" => DType::U8,
            "I8" => DType::I8,
            "I16" => DType::I16,
            "F8_E4M3" => DType::F8E4M3,
            "U32" => DType::U32,
            "I32" => DType::I32,
            "I64" => DType::I64,
            _ => DType::Other,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub shard_idx: usize,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub len: usize,
}

pub struct SafetensorsCheckpoint {
    shards: Vec<Mmap>,
    tensors: HashMap<String, TensorMeta>,
}

impl SafetensorsCheckpoint {
    pub fn open_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mmap = unsafe { Mmap::map(&f) }.map_err(|e| format!("mmap {}: {e}", path.display()))?;
        if mmap.len() < 8 {
            return Err(format!("truncated safetensors {}", path.display()));
        }
        let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_base = 8 + hdr_len;
        if data_base > mmap.len() {
            return Err(format!("invalid header len in {}", path.display()));
        }
        let hdr: Value = serde_json::from_slice(&mmap[8..data_base])
            .map_err(|e| format!("parse header {}: {e}", path.display()))?;
        let mut tensors = HashMap::new();
        if let Some(obj) = hdr.as_object() {
            for (name, info) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = info
                    .get("dtype")
                    .and_then(|v| v.as_str())
                    .map(DType::parse)
                    .unwrap_or(DType::Other);
                let shape: Vec<usize> = info
                    .get("shape")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect())
                    .unwrap_or_default();
                let offs = info
                    .get("data_offsets")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| format!("missing data_offsets for {name}"))?;
                let b0 = offs[0].as_u64().unwrap() as usize;
                let b1 = offs[1].as_u64().unwrap() as usize;
                tensors.insert(
                    name.clone(),
                    TensorMeta {
                        shard_idx: 0,
                        dtype,
                        shape,
                        offset: data_base + b0,
                        len: b1 - b0,
                    },
                );
            }
        }
        Ok(SafetensorsCheckpoint {
            shards: vec![mmap],
            tensors,
        })
    }

    pub fn open(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let index_path = dir.join("model.safetensors.index.json");
        let shard_files: Vec<PathBuf> = if index_path.exists() {
            let txt = std::fs::read_to_string(&index_path)
                .map_err(|e| format!("read {}: {e}", index_path.display()))?;
            let val: Value =
                serde_json::from_str(&txt).map_err(|e| format!("parse index.json: {e}"))?;
            let map = val
                .get("weight_map")
                .and_then(|v| v.as_object())
                .ok_or("missing weight_map in index.json")?;
            let mut names: Vec<String> = map
                .values()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect();
            names.sort();
            names.dedup();
            names
                .into_iter()
                .map(|n| dir.join(n))
                .filter(|p| p.exists())
                .collect()
        } else {
            let single = dir.join("model.safetensors");
            if single.exists() {
                vec![single]
            } else {
                let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
                    .map_err(|e| format!("read_dir {}: {e}", dir.display()))?
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
                    .collect();
                found.sort();
                found
            }
        };

        if shard_files.is_empty() {
            return Err(format!("No .safetensors files found in {}", dir.display()));
        }

        let mut shards = Vec::with_capacity(shard_files.len());
        let mut tensors = HashMap::new();

        for (shard_idx, path) in shard_files.iter().enumerate() {
            let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
            let mmap = unsafe { Mmap::map(&f) }.map_err(|e| format!("mmap {}: {e}", path.display()))?;
            if mmap.len() < 8 {
                return Err(format!("truncated safetensors {}", path.display()));
            }
            let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
            let data_base = 8 + hdr_len;
            if data_base > mmap.len() {
                return Err(format!("invalid header len in {}", path.display()));
            }
            let hdr: Value = serde_json::from_slice(&mmap[8..data_base])
                .map_err(|e| format!("parse header {}: {e}", path.display()))?;
            if let Some(obj) = hdr.as_object() {
                for (name, info) in obj {
                    if name == "__metadata__" {
                        continue;
                    }
                    let dtype = info
                        .get("dtype")
                        .and_then(|v| v.as_str())
                        .map(DType::parse)
                        .unwrap_or(DType::Other);
                    let shape: Vec<usize> = info
                        .get("shape")
                        .and_then(|v| v.as_array())
                        .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect())
                        .unwrap_or_default();
                    let offs = info
                        .get("data_offsets")
                        .and_then(|v| v.as_array())
                        .ok_or_else(|| format!("missing data_offsets for {name}"))?;
                    let b0 = offs[0].as_u64().unwrap() as usize;
                    let b1 = offs[1].as_u64().unwrap() as usize;
                    tensors.insert(
                        name.clone(),
                        TensorMeta {
                            shard_idx,
                            dtype,
                            shape,
                            offset: data_base + b0,
                            len: b1 - b0,
                        },
                    );
                }
            }
            shards.push(mmap);
        }

        Ok(SafetensorsCheckpoint { shards, tensors })
    }

    pub fn tensor(&self, name: &str) -> Result<(&TensorMeta, &[u8]), String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor `{name}`"))?;
        let slice = &self.shards[meta.shard_idx][meta.offset..meta.offset + meta.len];
        Ok((meta, slice))
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn read_f32_scalar(&self, name: &str) -> Result<f32, String> {
        let (_, data) = self.tensor(name)?;
        if data.len() < 4 {
            return Err(format!("scalar `{name}` < 4 bytes"));
        }
        Ok(f32::from_le_bytes(data[0..4].try_into().unwrap()))
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }
}
