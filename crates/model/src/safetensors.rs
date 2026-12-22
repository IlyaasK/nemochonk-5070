//! Zero-copy mmap multi-shard safetensors reader.

use crate::{ModelError, Result};
use memmap2::Mmap;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    Bf16,
    F16,
    F32,
    F64,
    F8E4M3,
    F8E5M2,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    Bool,
}

impl Dtype {
    pub fn from_name(name: &str) -> Result<Dtype> {
        match name {
            "BF16" => Ok(Dtype::Bf16),
            "F16" => Ok(Dtype::F16),
            "F32" => Ok(Dtype::F32),
            "F64" => Ok(Dtype::F64),
            "F8_E4M3" => Ok(Dtype::F8E4M3),
            "F8_E5M2" => Ok(Dtype::F8E5M2),
            "I8" => Ok(Dtype::I8),
            "U8" => Ok(Dtype::U8),
            "I16" => Ok(Dtype::I16),
            "U16" => Ok(Dtype::U16),
            "I32" => Ok(Dtype::I32),
            "U32" => Ok(Dtype::U32),
            "I64" => Ok(Dtype::I64),
            "U64" => Ok(Dtype::U64),
            "BOOL" => Ok(Dtype::Bool),
            other => Err(ModelError::Invalid(format!(
                "unsupported safetensors dtype {other:?}"
            ))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Dtype::Bf16 => "BF16",
            Dtype::F16 => "F16",
            Dtype::F32 => "F32",
            Dtype::F64 => "F64",
            Dtype::F8E4M3 => "F8_E4M3",
            Dtype::F8E5M2 => "F8_E5M2",
            Dtype::I8 => "I8",
            Dtype::U8 => "U8",
            Dtype::I16 => "I16",
            Dtype::U16 => "U16",
            Dtype::I32 => "I32",
            Dtype::U32 => "U32",
            Dtype::I64 => "I64",
            Dtype::U64 => "U64",
            Dtype::Bool => "BOOL",
        }
    }

    pub fn size_bytes(self) -> usize {
        match self {
            Dtype::Bf16 | Dtype::F16 | Dtype::I16 | Dtype::U16 => 2,
            Dtype::F32 | Dtype::I32 | Dtype::U32 => 4,
            Dtype::F64 | Dtype::I64 | Dtype::U64 => 8,
            Dtype::F8E4M3 | Dtype::F8E5M2 | Dtype::I8 | Dtype::U8 | Dtype::Bool => 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub shard: usize,
    /// Absolute byte offset of tensor data inside the shard file.
    pub offset: usize,
    pub len: usize,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
}

pub struct Shard {
    pub file_name: String,
    pub mmap: Mmap,
    pub data_offset: usize,
    pub header_tensors: usize,
}

pub struct TensorView<'a> {
    pub dtype: Dtype,
    pub shape: &'a [usize],
    pub data: &'a [u8],
}

#[derive(Debug, Clone)]
pub struct CheckpointStats {
    pub shard_count: usize,
    pub tensor_count: usize,
    pub total_bytes: u64,
    pub metadata_total_size: u64,
    pub per_shard: Vec<(String, usize, u64)>,
}

pub struct Checkpoint {
    pub root: PathBuf,
    pub metadata_total_size: u64,
    pub shards: Vec<Shard>,
    pub tensors: HashMap<String, TensorInfo>,
}

#[derive(Debug, Deserialize)]
struct IndexFile {
    #[serde(default)]
    metadata: Option<IndexMetadata>,
    weight_map: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
struct IndexMetadata {
    #[serde(default)]
    total_size: Option<u64>,
}

impl Checkpoint {
    /// Open a single `.safetensors` file (e.g. single-shard model or `mtp.safetensors`).
    pub fn open_file(path: impl AsRef<Path>) -> Result<Checkpoint> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|e| {
            ModelError::Io(std::io::Error::new(
                e.kind(),
                format!("open safetensors {}: {e}", path.display()),
            ))
        })?;
        let file_len = file.metadata()?.len() as usize;
        let mmap = unsafe { Mmap::map(&file)? };
        let (data_offset, header_tensors, mut parsed) = parse_shard_header(&mmap, file_len)?;
        let mut tensors = HashMap::with_capacity(header_tensors);
        let mut total_bytes: u64 = 0;
        for (tname, (rel_start, rel_end, dtype, shape)) in parsed.drain(..) {
            let len = rel_end - rel_start;
            total_bytes += len as u64;
            tensors.insert(
                tname,
                TensorInfo {
                    shard: 0,
                    offset: data_offset + rel_start,
                    len,
                    dtype,
                    shape,
                },
            );
        }
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.safetensors")
            .to_string();
        Ok(Checkpoint {
            root: path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf(),
            metadata_total_size: total_bytes,
            shards: vec![Shard {
                file_name,
                mmap,
                data_offset,
                header_tensors,
            }],
            tensors,
        })
    }

    /// Open `model.safetensors.index.json` (or fallback to single-file `model.safetensors`)
    /// and mmap all referenced shards.
    pub fn open(root: impl AsRef<Path>) -> Result<Checkpoint> {
        Self::open_filtered(root, |_| true)
    }

    /// Open a checkpoint directory, only mapping shards that contain at least one
    /// tensor matching `keep_tensor` (useful for skipping vision-only shards on text-only runs).
    pub fn open_filtered<F>(root: impl AsRef<Path>, mut keep_tensor: F) -> Result<Checkpoint>
    where
        F: FnMut(&str) -> bool,
    {
        let root = root.as_ref().to_path_buf();
        let index_path = root.join("model.safetensors.index.json");
        if !index_path.exists() {
            let single = root.join("model.safetensors");
            if single.exists() {
                return Self::open_file(single);
            }
        }
        let index_text = std::fs::read_to_string(&index_path)?;
        let index: IndexFile = serde_json::from_str(&index_text)?;

        let mut kept_map: BTreeMap<&str, &str> = BTreeMap::new();
        let mut shard_set = std::collections::BTreeSet::new();
        for (tname, sname) in &index.weight_map {
            if keep_tensor(tname) {
                kept_map.insert(tname.as_str(), sname.as_str());
                shard_set.insert(sname.clone());
            }
        }
        let filtered = kept_map.len() != index.weight_map.len();
        let shard_names: Vec<String> = shard_set.into_iter().collect();

        let mut shards = Vec::with_capacity(shard_names.len());
        let mut tensors: HashMap<String, TensorInfo> = HashMap::new();
        let mut total_bytes: u64 = 0;

        for name in &shard_names {
            let idx = shards.len();
            let path = root.join(name);
            let file = File::open(&path).map_err(|e| {
                ModelError::Io(std::io::Error::new(
                    e.kind(),
                    format!("open shard {}: {e}", path.display()),
                ))
            })?;
            let file_len = file.metadata()?.len() as usize;
            let mmap = unsafe { Mmap::map(&file)? };
            let (data_offset, header_tensors, parsed) = parse_shard_header(&mmap, file_len)?;
            let mut parsed = parsed;
            for (tname, (rel_start, rel_end, dtype, shape)) in parsed.drain(..) {
                if tensors.contains_key(&tname) {
                    return Err(ModelError::Invalid(format!(
                        "duplicate tensor {tname} across shards (again in {name})"
                    )));
                }
                let expected_shard = index.weight_map.get(&tname).ok_or_else(|| {
                    ModelError::Invalid(format!(
                        "tensor {tname} present in shard {name} but absent from index weight_map"
                    ))
                })?;
                if expected_shard != name {
                    return Err(ModelError::Invalid(format!(
                        "tensor {tname} is in shard {name} but index points to {expected_shard}"
                    )));
                }
                let len = rel_end - rel_start;
                total_bytes += len as u64;
                if !filtered || kept_map.contains_key(tname.as_str()) {
                    tensors.insert(
                        tname,
                        TensorInfo {
                            shard: idx,
                            offset: data_offset + rel_start,
                            len,
                            dtype,
                            shape,
                        },
                    );
                }
            }
            shards.push(Shard {
                file_name: name.clone(),
                mmap,
                data_offset,
                header_tensors,
            });
        }

        // Every kept index entry must have been found in its shard header.
        if tensors.len() != kept_map.len() {
            let missing: Vec<&&str> = kept_map
                .keys()
                .filter(|k| !tensors.contains_key(**k))
                .take(5)
                .collect();
            return Err(ModelError::Invalid(format!(
                "index lists {} kept tensors but shards contain {} (missing e.g. {:?})",
                kept_map.len(),
                tensors.len(),
                missing
            )));
        }
        let meta_total = index.metadata.and_then(|m| m.total_size);
        if !filtered {
            if let Some(expected) = meta_total {
                if total_bytes != expected {
                    return Err(ModelError::Invalid(format!(
                        "sum of tensor bytes {total_bytes} != index metadata.total_size {expected}"
                    )));
                }
            }
        }

        Ok(Checkpoint {
            root,
            metadata_total_size: meta_total.unwrap_or(total_bytes),
            shards,
            tensors,
        })
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| ModelError::NotFound(format!("tensor {name}")))?;
        let shard = &self.shards[info.shard];
        let data = &shard.mmap[info.offset..info.offset + info.len];
        Ok(TensorView {
            dtype: info.dtype,
            shape: &info.shape,
            data,
        })
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| ModelError::NotFound(format!("tensor {name}")))
    }

    pub fn stats(&self) -> CheckpointStats {
        let mut per_shard = Vec::with_capacity(self.shards.len());
        let mut shard_bytes = vec![0u64; self.shards.len()];
        for t in self.tensors.values() {
            shard_bytes[t.shard] += t.len as u64;
        }
        for (i, shard) in self.shards.iter().enumerate() {
            per_shard.push((
                shard.file_name.clone(),
                shard.header_tensors,
                shard_bytes[i],
            ));
        }
        CheckpointStats {
            shard_count: self.shards.len(),
            tensor_count: self.tensors.len(),
            total_bytes: shard_bytes.iter().sum(),
            metadata_total_size: self.metadata_total_size,
            per_shard,
        }
    }
}

type ParsedTensor = (String, (usize, usize, Dtype, Vec<usize>));

fn parse_shard_header(mmap: &[u8], file_len: usize) -> Result<(usize, usize, Vec<ParsedTensor>)> {
    if file_len < 8 {
        return Err(ModelError::Invalid("safetensors shard shorter than 8 bytes".into()));
    }
    let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
    if header_len > file_len - 8 {
        return Err(ModelError::Invalid(format!(
            "safetensors header length {header_len} exceeds file size {file_len}"
        )));
    }
    let data_offset = 8 + header_len;
    let header_bytes = &mmap[8..data_offset];
    let mut map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(header_bytes)?;
    map.remove("__metadata__");
    let header_tensors = map.len();
    let mut parsed = Vec::with_capacity(header_tensors);
    for (name, val) in map {
        let dtype_str = val
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ModelError::Invalid(format!("tensor {name} missing dtype")))?;
        let dtype = Dtype::from_name(dtype_str)?;
        let shape_arr = val
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| ModelError::Invalid(format!("tensor {name} missing shape")))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for dim in shape_arr {
            let d = dim
                .as_u64()
                .ok_or_else(|| ModelError::Invalid(format!("tensor {name} bad shape dim")))?;
            shape.push(d as usize);
        }
        let offsets = val
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| ModelError::Invalid(format!("tensor {name} missing data_offsets")))?;
        if offsets.len() != 2 {
            return Err(ModelError::Invalid(format!(
                "tensor {name} data_offsets != 2 entries"
            )));
        }
        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| ModelError::Invalid(format!("tensor {name} bad start offset")))?
            as usize;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| ModelError::Invalid(format!("tensor {name} bad end offset")))?
            as usize;
        if end < start || end > file_len - data_offset {
            return Err(ModelError::Invalid(format!(
                "tensor {name} offsets [{start},{end}) out of bounds (data_len {})",
                file_len - data_offset
            )));
        }
        let numel = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| ModelError::Invalid(format!("tensor {name} shape overflow")))?;
        let expected_len = numel
            .checked_mul(dtype.size_bytes())
            .ok_or_else(|| ModelError::Invalid(format!("tensor {name} size overflow")))?;
        if end - start != expected_len {
            return Err(ModelError::Invalid(format!(
                "tensor {name} byte length {} != shape*{size} = {expected_len}",
                end - start,
                size = dtype.size_bytes()
            )));
        }
        parsed.push((name, (start, end, dtype, shape)));
    }
    Ok((data_offset, header_tensors, parsed))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checkpoint_dir() -> PathBuf {
        crate::test_checkpoint_dir()
    }

    #[test]
    fn inspect_nemochonk_checkpoint() {
        let dir = checkpoint_dir();
        if !dir.join("model.safetensors.index.json").exists() {
            eprintln!("skipping (checkpoint not at {})", dir.display());
            return;
        }
        let ckpt = Checkpoint::open(&dir).expect("open checkpoint");
        let stats = ckpt.stats();
        assert_eq!(stats.shard_count, 8);
        assert_eq!(stats.tensor_count, 1528);
        assert_eq!(stats.metadata_total_size, 33_229_258_174);
        assert_eq!(stats.total_bytes, 33_229_258_174);
        assert_eq!(stats.per_shard.len(), 8);

        // Actual shard header counts: shard 1 = 1410, shards 2..8 = 14/18/16/18/18/18/16
        // (sum = 1528; SPEC §0's prose listed 16 for shard 7 but its header has 18).
        let counts: Vec<usize> = stats.per_shard.iter().map(|x| x.1).collect();
        assert_eq!(counts, vec![1410, 14, 18, 16, 18, 18, 18, 16]);
        assert_eq!(counts.iter().sum::<usize>(), 1528);

        let cases: [(&str, Dtype, &[usize]); 7] = [
            ("layers.5.experts.w1.weight", Dtype::U8, &[512, 4096, 288]),
            ("layers.5.experts.w1.scale", Dtype::F16, &[512, 4096, 3]),
            ("layers.23.experts.w1.weight", Dtype::U8, &[512, 4096, 384]),
            ("layers.25.experts.w1.scale", Dtype::U8, &[512, 4096, 24]),
            ("layers.12.experts.w2.scale", Dtype::F16, &[512, 768, 16]),
            ("output.weight", Dtype::I8, &[262144, 3072]),
            ("tok_embeddings.weight", Dtype::Bf16, &[262144, 3072]),
        ];
        for (name, dtype, shape) in cases {
            let view = ckpt.tensor(name).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(view.dtype, dtype, "{name} dtype");
            assert_eq!(view.shape, shape, "{name} shape");
            assert_eq!(
                view.data.len(),
                shape.iter().product::<usize>() * dtype.size_bytes(),
                "{name} bytes"
            );
        }

        // MXFP4 blocks really are 384 payload / 24 scale bytes while the 26 AbsVQ
        // blocks use 288 / 3 F16.
        let w1_23 = ckpt
            .tensor("layers.23.experts.w1.weight")
            .unwrap()
            .data
            .len();
        let s1_23 = ckpt.tensor("layers.23.experts.w1.scale").unwrap().data.len();
        assert_eq!(w1_23 / 512, 4096 * 384);
        assert_eq!(s1_23 / 512, 4096 * 24);
        let w1_5 = ckpt.tensor("layers.5.experts.w1.weight").unwrap().data.len();
        let s1_5 = ckpt.tensor("layers.5.experts.w1.scale").unwrap().data.len();
        assert_eq!(w1_5 / 512, 4096 * 288);
        assert_eq!(s1_5 / 512, 4096 * 3 * 2);
    }
}
