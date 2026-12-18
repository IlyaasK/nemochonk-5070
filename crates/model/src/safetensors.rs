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
    I8,
    U8,
}

impl Dtype {
    pub fn from_name(name: &str) -> Result<Dtype> {
        match name {
            "BF16" => Ok(Dtype::Bf16),
            "F16" => Ok(Dtype::F16),
            "F32" => Ok(Dtype::F32),
            "I8" => Ok(Dtype::I8),
            "U8" => Ok(Dtype::U8),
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
            Dtype::I8 => "I8",
            Dtype::U8 => "U8",
        }
    }

    pub fn size_bytes(self) -> usize {
        match self {
            Dtype::Bf16 | Dtype::F16 => 2,
            Dtype::F32 => 4,
            Dtype::I8 | Dtype::U8 => 1,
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
    metadata: IndexMetadata,
    weight_map: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
struct IndexMetadata {
    total_size: u64,
}

impl Checkpoint {
    /// Open `model.safetensors.index.json` and mmap all referenced shards.
    pub fn open(root: impl AsRef<Path>) -> Result<Checkpoint> {
        let root = root.as_ref().to_path_buf();
        let index_path = root.join("model.safetensors.index.json");
        let index_text = std::fs::read_to_string(&index_path)?;
        let index: IndexFile = serde_json::from_str(&index_text)?;

        let mut shard_names: Vec<String> = index
            .weight_map
            .values()
            .cloned()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        shard_names.sort();

        let mut shard_index: HashMap<String, usize> = HashMap::new();
        let mut shards = Vec::with_capacity(shard_names.len());
        let mut tensors: HashMap<String, TensorInfo> = HashMap::new();
        let mut total_bytes: u64 = 0;

        for name in &shard_names {
            let idx = shards.len();
            shard_index.insert(name.clone(), idx);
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
            shards.push(Shard {
                file_name: name.clone(),
                mmap,
                data_offset,
                header_tensors,
            });
        }

        // Every index entry must have been found in its shard header.
        if tensors.len() != index.weight_map.len() {
            let missing: Vec<&String> = index
                .weight_map
                .keys()
                .filter(|k| !tensors.contains_key(*k))
                .take(5)
                .collect();
            return Err(ModelError::Invalid(format!(
                "index lists {} tensors but shards contain {} (missing e.g. {:?})",
                index.weight_map.len(),
                tensors.len(),
                missing
            )));
        }
        if total_bytes != index.metadata.total_size {
            return Err(ModelError::Invalid(format!(
                "sum of tensor bytes {total_bytes} != index metadata.total_size {}",
                index.metadata.total_size
            )));
        }

        Ok(Checkpoint {
            root,
            metadata_total_size: index.metadata.total_size,
            shards,
            tensors,
        })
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
        std::env::var("NEMOCHONK_MODEL_DIR")
            .unwrap_or_else(|_| crate::DEFAULT_CHECKPOINT_DIR.to_string())
            .into()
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
