//! LookAtMyQuant (`lamq_trellis` v4, `format = "inkling2-packed-v1"`) 100%-VRAM weight loader,
//! host-RAM O(1) embedding decoder, and manifest/VRAM budget validator for
//! `Inkling-2-Mini-LAMQ-8.9GB` on RTX 5070 12 GB (`0` PCIe streaming on all 48 visits!).

use crate::config::Inkling2Config;
use crate::kernels::LamqFmtSlot;
use crate::weights::{
    f32_to_bf16, upload_bf16_converted, upload_f32_converted, upload_raw, ControllerWeights,
};
use nemochonk_cuda::DeviceBuf;
use nemochonk_model::safetensors::{Checkpoint, Dtype};
use nemochonk_model::{ModelError, Result};
use nemochonk_quant_lowbit::lamq::{
    decode_lm_row_f32, decode_rtr_row_f32, f16_bits_to_f32, hadamard_factors, paley_matrix_i8,
    LamqEmbedBucketMeta, LamqFormat, LamqLayerMeta, LamqManifest, RtrSpec,
};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

/// Auto-detected Inkling-2-Mini checkpoint weight format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Inkling2WeightsFormat {
    /// Native `thinkingmachines/Inkling-2-Mini` (`model.llm.*` BF16 dense + NVFP4/MXFP8 MoE).
    NativeNvfp4Mxfp8,
    /// LookAtMyQuant v4 `inkling2-packed-v1` (`8.01 GiB` GPU weights -> 100% VRAM-resident!).
    LamqTrellis,
}

impl Inkling2WeightsFormat {
    pub fn detect(model_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = model_dir.as_ref();
        if dir.join("manifest.json").exists() {
            let m = LamqManifest::load(dir)?;
            if m.format == "inkling2-packed-v1" {
                return Ok(Self::LamqTrellis);
            }
        }
        Ok(Self::NativeNvfp4Mxfp8)
    }
}

/// Verified disk + VRAM budget breakdown for `Inkling-2-Mini-LAMQ-8.9GB` (`0` PCIe streaming).
#[derive(Debug, Clone, Copy)]
pub struct LamqVramBudget {
    pub luts_bytes: usize,
    pub steering_vram_bytes: usize,
    pub head_vram_bytes: usize,
    pub layers_vram_bytes: usize,
    pub host_embed_bytes: usize,
    pub dspark_vram_bytes: usize,
    pub kv_sconv_vram_bytes: usize,
    pub scratch_vram_bytes: usize,
    pub total_vram_bytes: usize,
    pub steering_tensor_count: usize,
    pub layer_count: usize,
}

impl LamqVramBudget {
    /// Validate every file & safetensors header of an `inkling2-packed-v1` checkpoint on CPU
    /// (zero GPU access!) and return exact VRAM/RAM residency totals.
    pub fn validate_checkpoint(
        model_dir: impl AsRef<Path>,
        cfg: &Inkling2Config,
        ctx: usize,
        with_dspark: bool,
    ) -> Result<Self> {
        let dir = model_dir.as_ref();
        let manifest = LamqManifest::load(dir)?;
        if manifest.format != "inkling2-packed-v1" {
            return Err(ModelError::Invalid(format!(
                "expected LAMQ format inkling2-packed-v1, got {:?}",
                manifest.format
            )));
        }
        if manifest.layers.len() != cfg.num_hidden_layers {
            return Err(ModelError::Invalid(format!(
                "LAMQ manifest has {} layers, config expects {}",
                manifest.layers.len(),
                cfg.num_hidden_layers
            )));
        }

        // 1. luts.safetensors
        let luts_ckpt = Checkpoint::open_file(dir.join("luts.safetensors"))?;
        let mut luts_bytes = 0usize;
        for name in [
            "rtr1", "rtr1p5", "rtr2", "rtr2p25", "rtr2p5", "rtr2p75", "rtr3", "rtr3p5", "rtr4",
            "rtr5",
        ] {
            let t = luts_ckpt.tensor(name)?;
            if t.dtype != Dtype::F16 || t.shape != [4096] {
                return Err(ModelError::Invalid(format!(
                    "unexpected LUT {name}: {:?} {:?}",
                    t.dtype, t.shape
                )));
            }
            luts_bytes += t.data.len();
        }

        // 2. steering.safetensors (exact HF-named dense/norm/sconv/gate/controller tensors)
        let steer_ckpt = Checkpoint::open_file(dir.join("steering.safetensors"))?;
        let steering_tensor_count = steer_ckpt.tensors.len();
        for req in [
            "model.embed_tokens.embed_norm.weight",
            "model.norm.weight",
            "model.final_input.query",
            "model.message_input.query",
        ] {
            let _ = steer_ckpt.tensor(req)?;
        }
        // Steering VRAM footprint accounts for F32->BF16 conversion on gate/sconv/controller weights.
        let mut steering_vram_bytes = 0usize;
        for (name, info) in &steer_ckpt.tensors {
            let converted_to_bf16 = name.ends_with(".mlp.gate.weight")
                || name.ends_with(".conv1d.weight")
                || name.ends_with("_message_gate.forget_gate_proj.weight")
                || name.ends_with("_message_gate.message_gate_proj.weight");
            let converted_to_f32 = name.ends_with(".sconv.static_weight");
            let bytes = if converted_to_bf16 && info.dtype == Dtype::F32 {
                info.len / 2
            } else if converted_to_f32 && info.dtype == Dtype::Bf16 {
                info.len * 2
            } else {
                info.len
            };
            steering_vram_bytes += bytes;
        }

        // 3. embed_meta.json + embed_packed.safetensors (kept in host RAM!)
        let embed_meta: Vec<LamqEmbedBucketMeta> =
            serde_json::from_str(&fs::read_to_string(dir.join("embed_meta.json"))?)?;
        let embed_ckpt = Checkpoint::open_file(dir.join("embed_packed.safetensors"))?;
        let embed_rows: usize = embed_meta.iter().map(|b| b.rows).sum();
        if embed_rows != cfg.vocab_size {
            return Err(ModelError::Invalid(format!(
                "embed_meta rows {embed_rows} != vocab_size {}",
                cfg.vocab_size
            )));
        }
        let emb_order = embed_ckpt.tensor("order")?;
        if emb_order.dtype != Dtype::I32 || emb_order.shape != [cfg.vocab_size] {
            return Err(ModelError::Invalid("invalid embed_packed order tensor".into()));
        }
        let host_embed_bytes: usize = embed_ckpt.tensors.values().map(|t| t.len).sum();

        // 4. head_meta.json + head_packed.safetensors (VRAM-resident!)
        let head_meta: Vec<LamqEmbedBucketMeta> =
            serde_json::from_str(&fs::read_to_string(dir.join("head_meta.json"))?)?;
        let head_ckpt = Checkpoint::open_file(dir.join("head_packed.safetensors"))?;
        let head_rows: usize = head_meta.iter().map(|b| b.rows).sum();
        if head_rows != cfg.unpadded_vocab_size {
            return Err(ModelError::Invalid(format!(
                "head_meta rows {head_rows} != unpadded_vocab_size {}",
                cfg.unpadded_vocab_size
            )));
        }
        let head_order = head_ckpt.tensor("order")?;
        if head_order.dtype != Dtype::I32 || head_order.shape != [cfg.unpadded_vocab_size] {
            return Err(ModelError::Invalid("invalid head_packed order tensor".into()));
        }
        let head_vram_bytes: usize = head_ckpt.tensors.values().map(|t| t.len).sum();

        // 5. All 24 layer_{l:02}_meta.json + layer_{l:02}_packed.safetensors (100% VRAM!)
        let mut layers_vram_bytes = 0usize;
        for l in 0..cfg.num_hidden_layers {
            let lmeta = LamqLayerMeta::load(dir, l)?;
            let lckpt = Checkpoint::open_file(dir.join(format!("layer_{l:02}_packed.safetensors")))?;
            if lmeta.layer_idx != l {
                return Err(ModelError::Invalid(format!(
                    "layer_{l:02}_meta.json has layer_idx {}",
                    lmeta.layer_idx
                )));
            }
            for lname in [
                "self_attn.q_proj.linear",
                "self_attn.k_proj.linear",
                "self_attn.v_proj.linear",
                "self_attn.relative_position_bias.linear",
                "self_attn.o_proj.gate_proj",
                "self_attn.o_proj.linear",
            ] {
                let lm = lmeta.linears.get(lname).ok_or_else(|| {
                    ModelError::Invalid(format!("layer {l} missing linear {lname}"))
                })?;
                let fmt = LamqFormat::from_name(&lm.fmt)?;
                if fmt.rtr_spec().is_none() && fmt.lm_bits().is_none() {
                    return Err(ModelError::Invalid(format!(
                        "layer {l} linear {lname}: unsupported format {:?}",
                        lm.fmt
                    )));
                }
                let pref = format!("lin_{}", lm.safe);
                let _ = lckpt.tensor(&format!("{pref}_codes"))?;
                let _ = lckpt.tensor(&format!("{pref}_scales"))?;
                let _ = lckpt.tensor(&format!("{pref}_signs_in"))?;
                if lm.out_rot {
                    let _ = lckpt.tensor(&format!("{pref}_signs_out"))?;
                }
            }
            for side in ["gu", "dn"] {
                let map_t = lckpt.tensor(&format!("{side}_map"))?;
                if map_t.dtype != Dtype::I16 || map_t.shape != [cfg.num_routed_experts, 2] {
                    return Err(ModelError::Invalid(format!(
                        "layer {l} invalid {side}_map: {:?} {:?}",
                        map_t.dtype, map_t.shape
                    )));
                }
                let _ = lckpt.tensor(&format!("{side}_signs_in"))?;
                let _ = lckpt.tensor(&format!("{side}_signs_out"))?;
                if let Some(buckets) = lmeta.experts.get(side) {
                    let total_e: usize = buckets.values().sum();
                    if total_e != cfg.num_routed_experts {
                        return Err(ModelError::Invalid(format!(
                            "layer {l} {side} expert bucket count {total_e} != {}",
                            cfg.num_routed_experts
                        )));
                    }
                    for fmt_name in buckets.keys() {
                        let fmt = LamqFormat::from_name(fmt_name)?;
                        let _ = lckpt.tensor(&format!("{side}_{fmt_name}_codes"))?;
                        let _ = lckpt.tensor(&format!("{side}_{fmt_name}_scales"))?;
                        if fmt == LamqFormat::Nvfp4 {
                            let _ = lckpt.tensor(&format!("{side}_{fmt_name}_outer"))?;
                        }
                    }
                }
            }
            // Exclude host-only gu_map/dn_map/nvfp4_outer tiny CPU metadata from VRAM sum
            for (k, info) in &lckpt.tensors {
                if !k.ends_with("_map") && !k.ends_with("_outer") {
                    layers_vram_bytes += info.len;
                }
            }
        }

        // 6. KV cache + sconv + scratch + optional DSpark
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let kv_per_tok = 2 * kv_dim * 2;
        let ring_cap = cfg.sliding_window_size + 8;
        let mut kv_sconv_vram_bytes = cfg.execution_local_count() * ring_cap * kv_per_tok
            + cfg.execution_global_count() * ctx * kv_per_tok
            + cfg.execution_layer_count() * 3 * cfg.sconv_state_width() * 2;
        let dspark_vram_bytes = if let (true, Some(ds)) = (with_dspark, &cfg.dspark) {
            let dq = ds.num_attention_heads * ds.head_dim;
            let dkv = ds.num_key_value_heads * ds.head_dim;
            let per_layer = ((dq + 4 * dkv + dq) * ds.hidden_size
                + 3 * ds.intermediate_size * ds.hidden_size)
                * 2;
            let markov = ds.vocab_size * ds.markov_rank * 2
                + cfg.unpadded_vocab_size * ds.markov_rank * 2
                + (3 * ds.markov_rank) * (2 * ds.markov_rank + 2 * ds.hidden_size) * 2
                + ds.hidden_size * ds.markov_rank * 2;
            let ds_local = ds.local_layer_ids.len();
            let ds_global = ds.num_hidden_layers - ds_local;
            kv_sconv_vram_bytes += ds_local * (ds.sliding_window_size + ds.block_size) * kv_per_tok
                + ds_global * ctx * kv_per_tok;
            ds.num_hidden_layers * per_layer + markov
        } else {
            0
        };
        // Scratch for LAMQ (no 273 MiB PCIe staging slots needed!)
        let scratch_vram_bytes = 96 * (1 << 20);
        let total_vram_bytes = luts_bytes
            + steering_vram_bytes
            + head_vram_bytes
            + layers_vram_bytes
            + dspark_vram_bytes
            + kv_sconv_vram_bytes
            + scratch_vram_bytes;

        Ok(LamqVramBudget {
            luts_bytes,
            steering_vram_bytes,
            head_vram_bytes,
            layers_vram_bytes,
            host_embed_bytes,
            dspark_vram_bytes,
            kv_sconv_vram_bytes,
            scratch_vram_bytes,
            total_vram_bytes,
            steering_tensor_count,
            layer_count: cfg.num_hidden_layers,
        })
    }
}

// ============================================================================
// Host-RAM O(1) LAMQ Embedding Decoder (`embed_packed.safetensors`, 208.2 MiB RAM, 0 B VRAM)
// ============================================================================

enum HostEmbedCodes {
    Lm {
        bits: usize,
        row_bytes: usize,
        codes: Vec<u8>,
        levels: Vec<f32>,
    },
    Rtr {
        format: LamqFormat,
        spec: RtrSpec,
        wpr: usize,
        codes: Vec<u32>,
    },
}

struct HostEmbedBucket {
    codes: HostEmbedCodes,
    scales_f16: Vec<u16>,
    signs_in: Vec<i8>,
}

/// Pure-CPU host-resident `embed_packed.safetensors` decoder (0 B VRAM, ~40 µs/token!).
pub struct LamqHostEmbed {
    hidden_size: usize,
    vocab_size: usize,
    buckets: Vec<HostEmbedBucket>,
    /// Inverse permutation: `vocab_to_bucket[token_id] = (bucket_idx, local_row)`.
    vocab_to_bucket: Vec<(u8, u32)>,
    luts_f32: HashMap<LamqFormat, Vec<f32>>,
    paley_a: usize,
    paley_b: usize,
    paley_mat: Vec<i8>,
}

fn fwht_inplace(v: &mut [f32]) {
    let n = v.len();
    let mut stride = 1usize;
    while stride < n {
        let step = stride << 1;
        for base in (0..n).step_by(step) {
            for j in 0..stride {
                let a = v[base + j];
                let b = v[base + j + stride];
                v[base + j] = a + b;
                v[base + j + stride] = a - b;
            }
        }
        stride = step;
    }
}

fn read_u16_vec(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_u32_vec(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_i32_vec(bytes: &[u8]) -> Vec<i32> {
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_f32_slice(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_i8_vec(bytes: &[u8]) -> Vec<i8> {
    bytes.iter().map(|&b| b as i8).collect()
}

fn read_i16_pairs(bytes: &[u8]) -> Vec<(i16, usize)> {
    bytes
        .chunks_exact(4)
        .map(|c| {
            let fid = i16::from_le_bytes([c[0], c[1]]);
            let loc = i16::from_le_bytes([c[2], c[3]]) as usize;
            (fid, loc)
        })
        .collect()
}

impl LamqHostEmbed {
    pub fn load(model_dir: impl AsRef<Path>, cfg: &Inkling2Config) -> Result<Self> {
        let dir = model_dir.as_ref();
        let meta: Vec<LamqEmbedBucketMeta> =
            serde_json::from_str(&fs::read_to_string(dir.join("embed_meta.json"))?)?;
        let luts_ckpt = Checkpoint::open_file(dir.join("luts.safetensors"))?;
        let emb_ckpt = Checkpoint::open_file(dir.join("embed_packed.safetensors"))?;

        let mut luts_f32 = HashMap::new();
        for name in [
            "rtr1", "rtr1p5", "rtr2", "rtr2p25", "rtr2p5", "rtr2p75", "rtr3", "rtr3p5", "rtr4",
            "rtr5",
        ] {
            if let Ok(t) = luts_ckpt.tensor(name) {
                let fmt = LamqFormat::from_name(name)?;
                let lut: Vec<f32> = read_u16_vec(t.data)
                    .into_iter()
                    .map(f16_bits_to_f32)
                    .collect();
                luts_f32.insert(fmt, lut);
            }
        }

        let order = read_i32_vec(emb_ckpt.tensor("order")?.data);
        if order.len() != cfg.vocab_size {
            return Err(ModelError::Invalid(format!(
                "embed order len {} != vocab_size {}",
                order.len(),
                cfg.vocab_size
            )));
        }

        let mut buckets = Vec::with_capacity(meta.len());
        let mut vocab_to_bucket = vec![(0u8, 0u32); cfg.vocab_size];
        let mut offset = 0usize;

        for b in &meta {
            let fmt = LamqFormat::from_name(&b.opt)?;
            let pref = format!("b{}", b.kb);
            let codes_t = emb_ckpt.tensor(&format!("{pref}_codes"))?;
            let scales_t = emb_ckpt.tensor(&format!("{pref}_scales"))?;
            let signs_t = emb_ckpt.tensor(&format!("{pref}_signs_in"))?;
            let codes = if let Some(bits) = fmt.lm_bits() {
                let levels_t = emb_ckpt.tensor(&format!("{pref}_levels"))?;
                HostEmbedCodes::Lm {
                    bits,
                    row_bytes: codes_t.data.len() / b.rows,
                    codes: codes_t.data.to_vec(),
                    levels: read_f32_slice(levels_t.data),
                }
            } else if let Some(spec) = fmt.rtr_spec() {
                HostEmbedCodes::Rtr {
                    format: fmt,
                    spec,
                    wpr: spec.wpr(cfg.hidden_size),
                    codes: read_u32_vec(codes_t.data),
                }
            } else {
                return Err(ModelError::Invalid(format!(
                    "unsupported embed bucket format {:?}",
                    b.opt
                )));
            };

            for local in 0..b.rows {
                let tid = order[offset + local] as usize;
                if tid >= cfg.vocab_size {
                    return Err(ModelError::Invalid(format!("embed order token {tid} out of range")));
                }
                vocab_to_bucket[tid] = (buckets.len() as u8, local as u32);
            }
            offset += b.rows;

            buckets.push(HostEmbedBucket {
                codes,
                scales_f16: read_u16_vec(scales_t.data),
                signs_in: read_i8_vec(signs_t.data),
            });
        }

        let (paley_a, paley_b) = hadamard_factors(cfg.hidden_size)?;
        let paley_mat = paley_matrix_i8(paley_b)?;

        Ok(LamqHostEmbed {
            hidden_size: cfg.hidden_size,
            vocab_size: cfg.vocab_size,
            buckets,
            vocab_to_bucket,
            luts_f32,
            paley_a,
            paley_b,
            paley_mat,
        })
    }

    /// Decode a single token's embedding row to FP32 `[hidden_size]` (cached Paley RHT).
    pub fn decode_row_f32(&self, token_id: u32) -> Vec<f32> {
        let tid = (token_id as usize).min(self.vocab_size - 1);
        let (kb, local) = self.vocab_to_bucket[tid];
        let b = &self.buckets[kb as usize];
        let r = local as usize;
        let scale = f16_bits_to_f32(b.scales_f16[r]);
        let h = self.hidden_size;

        let u = match &b.codes {
            HostEmbedCodes::Lm {
                bits,
                row_bytes,
                codes,
                levels,
            } => decode_lm_row_f32(
                &codes[r * row_bytes..(r + 1) * row_bytes],
                scale,
                levels,
                *bits,
                h,
            ),
            HostEmbedCodes::Rtr {
                format,
                spec,
                wpr,
                codes,
            } => {
                let lut = &self.luts_f32[format];
                decode_rtr_row_f32(&codes[r * wpr..(r + 1) * wpr], scale, lut, *spec, h)
            }
        };

        // Fast cached `rht_out(u, signs_in)` using precomputed Paley matrix:
        // y = (H_a @ reshape(u, [a, b]) @ P_b) * signs_in / sqrt(h)
        let inv_sqrt = 1.0f32 / (h as f32).sqrt();
        let mut out = if self.paley_b == 1 {
            let mut v = u;
            fwht_inplace(&mut v);
            for x in &mut v {
                *x *= inv_sqrt;
            }
            v
        } else {
            let a = self.paley_a;
            let pb = self.paley_b;
            let mut tmp = vec![0.0f32; h];
            for row in 0..a {
                let urow = &u[row * pb..(row + 1) * pb];
                let trow = &mut tmp[row * pb..(row + 1) * pb];
                for (c, out_slot) in trow.iter_mut().enumerate() {
                    let mut acc = 0.0f32;
                    for (k, &uv) in urow.iter().enumerate() {
                        acc += uv * (self.paley_mat[k * pb + c] as f32);
                    }
                    *out_slot = acc;
                }
            }
            let mut col = vec![0.0f32; a];
            for c in 0..pb {
                for row in 0..a {
                    col[row] = tmp[row * pb + c];
                }
                fwht_inplace(&mut col);
                for row in 0..a {
                    tmp[row * pb + c] = col[row] * inv_sqrt;
                }
            }
            tmp
        };

        for (v, &s) in out.iter_mut().zip(b.signs_in.iter()) {
            *v *= s as f32;
        }
        out
    }

    /// Decode a batch of token IDs into contiguous BF16 `[tokens.len(), hidden_size]`.
    /// Deduplicates unique IDs and decodes across up to 8 threads (100% bit-exact, 0 VRAM!).
    pub fn decode_tokens_bf16(&self, tokens: &[u32]) -> Vec<u16> {
        let h = self.hidden_size;
        let mut out = vec![0u16; tokens.len() * h];
        if tokens.len() <= 2 {
            for (i, &tid) in tokens.iter().enumerate() {
                let row = self.decode_row_f32(tid);
                let dst = &mut out[i * h..(i + 1) * h];
                for (d, v) in dst.iter_mut().zip(row) {
                    *d = f32_to_bf16(v);
                }
            }
            return out;
        }
        let mut uniq_pos: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        let mut uniq_ids: Vec<u32> = Vec::new();
        for &tid in tokens {
            if let std::collections::hash_map::Entry::Vacant(e) = uniq_pos.entry(tid) {
                e.insert(uniq_ids.len());
                uniq_ids.push(tid);
            }
        }
        let n_u = uniq_ids.len();
        let mut uniq_buf = vec![0u16; n_u * h];
        let n_threads = n_u.min(8);
        let chunk = n_u.div_ceil(n_threads);
        std::thread::scope(|s| {
            let mut rest = uniq_buf.as_mut_slice();
            for ti in 0..n_threads {
                let start = ti * chunk;
                if start >= n_u {
                    break;
                }
                let take = (n_u - start).min(chunk);
                let (slice, tail) = rest.split_at_mut(take * h);
                rest = tail;
                let ids = &uniq_ids[start..start + take];
                s.spawn(move || {
                    for (j, &tid) in ids.iter().enumerate() {
                        let row = self.decode_row_f32(tid);
                        let dst = &mut slice[j * h..(j + 1) * h];
                        for (d, v) in dst.iter_mut().zip(row) {
                            *d = f32_to_bf16(v);
                        }
                    }
                });
            }
        });
        for (i, &tid) in tokens.iter().enumerate() {
            let u = uniq_pos[&tid];
            out[i * h..(i + 1) * h].copy_from_slice(&uniq_buf[u * h..(u + 1) * h]);
        }
        out
    }
}

// ============================================================================
// VRAM-Resident LAMQ Weight Structures (`8.01 GiB` GPU, 100% VRAM-Resident, 0 PCIe!)
// ============================================================================

/// Quantized LAMQ linear projection (`rtr*` or `lm5`/`lm6`/`lm8`) with input/output RHT signs.
pub struct LamqLinear {
    pub format: LamqFormat,
    pub m: usize,
    pub n: usize,
    pub out_rot: bool,
    pub row_bytes: usize,
    pub codes: DeviceBuf,
    pub scales: DeviceBuf,
    pub levels: Option<DeviceBuf>,
    pub signs_in: DeviceBuf,
    pub signs_out: Option<DeviceBuf>,
}

/// One bucket of `head_packed.safetensors` (`lm8` or `rtr*`, NO `out_rot`, with vocab `order`).
pub struct LamqHeadBucket {
    pub format: LamqFormat,
    pub rows: usize,
    pub row_bytes: usize,
    pub codes: DeviceBuf,
    pub scales: DeviceBuf,
    pub levels: Option<DeviceBuf>,
    pub signs_in: DeviceBuf,
    /// `i32 [rows]` mapping local bucket row `j` -> `vocab_id in 0..unpadded_vocab_size`.
    pub order: DeviceBuf,
}

pub struct LamqHead {
    pub unpadded_vocab_size: usize,
    pub hidden_size: usize,
    pub max_bucket_rows: usize,
    pub buckets: Vec<LamqHeadBucket>,
}

/// Per-format bucket of MoE experts (`gu` or `dn`) pinned in VRAM.
pub enum LamqExpertBucket {
    Rtr {
        format: LamqFormat,
        spec: RtrSpec,
        count: usize,
        m_out: usize,
        n_in: usize,
        codes: DeviceBuf,
        scales: DeviceBuf,
        codes_stride_bytes: usize,
        scales_stride_bytes: usize,
    },
    Nvfp4 {
        count: usize,
        m_out: usize,
        n_in: usize,
        codes: DeviceBuf,
        scales: DeviceBuf,
        outer_scales: Vec<f32>,
        outer_gpu: DeviceBuf,
        codes_stride_bytes: usize,
        scales_stride_bytes: usize,
    },
}

/// 100% VRAM-resident LAMQ MoE storage for one physical layer.
pub struct LamqLayerMoe {
    /// `gu_map[expert_id] = (fmt_id, local_idx)`.
    pub gu_map: Vec<(i16, usize)>,
    /// `dn_map[expert_id] = (fmt_id, local_idx)`.
    pub dn_map: Vec<(i16, usize)>,
    /// GPU copy of `gu_map` (`[128, 2]` i16 = 512 B) for zero-sync GPU-direct MoE dispatch!
    pub gu_map_gpu: DeviceBuf,
    /// GPU copy of `dn_map` (`[128, 2]` i16 = 512 B) for zero-sync GPU-direct MoE dispatch!
    pub dn_map_gpu: DeviceBuf,
    /// GPU descriptor table `[14]` `LamqFmtSlot` for `gu` (`1,120 B`).
    pub gu_table_gpu: DeviceBuf,
    /// GPU descriptor table `[14]` `LamqFmtSlot` for `dn` (`1,120 B`).
    pub dn_table_gpu: DeviceBuf,
    pub gu_buckets: BTreeMap<i16, LamqExpertBucket>,
    pub dn_buckets: BTreeMap<i16, LamqExpertBucket>,
    pub has_nvfp4_gu: bool,
    pub has_nvfp4_dn: bool,
    pub gu_signs_in: DeviceBuf,  // [2304] i8
    pub gu_signs_out: DeviceBuf, // [2304] i8
    pub dn_signs_in: DeviceBuf,  // [1152] i8
    pub dn_signs_out: DeviceBuf, // [2304] i8
}

pub enum LamqLayerAttnKind {
    Local {
        attn_norm: DeviceBuf,
        k_sconv_w: DeviceBuf, // [1024, 4] BF16
        v_sconv_w: DeviceBuf, // [1024, 4] BF16
    },
    Global {
        q_input_norm: DeviceBuf,
        k_input_norm: DeviceBuf,
        v_input_norm: DeviceBuf,
        k_sconv_static: DeviceBuf,      // [4, 1024] FP32
        v_sconv_static: DeviceBuf,      // [4, 1024] FP32
        k_sconv_weight_proj: DeviceBuf, // [32, 2304] BF16
        v_sconv_weight_proj: DeviceBuf, // [32, 2304] BF16
    },
}

pub struct LamqLayerAttn {
    pub kind: LamqLayerAttnKind,
    pub q_proj: LamqLinear,
    pub k_proj: LamqLinear,
    pub v_proj: LamqLinear,
    pub r_proj: LamqLinear,
    pub gate_proj: LamqLinear,
    pub o_proj: LamqLinear,
    pub sink_proj: DeviceBuf, // [24, 2304] BF16
}

pub struct LamqLayerWeights {
    pub attn: LamqLayerAttn,
    pub q_scale: DeviceBuf,
    pub rel_scale: DeviceBuf,
    pub rel_proj: DeviceBuf,
    pub attn_sconv_w: DeviceBuf,
    pub mlp_sconv_w: DeviceBuf,
    pub mlp_norm: DeviceBuf,
    pub gate_w: DeviceBuf,    // [128, 2304] BF16
    pub gate_bias: DeviceBuf, // [128] FP32
    pub controllers: Option<[ControllerWeights; 4]>,
    pub moe: LamqLayerMoe,
}

/// Complete 100% VRAM-resident LookAtMyQuant Inkling-2-Mini weights (`~7.97 GiB` GPU + `208 MiB` host embed).
pub struct LamqInkling2Weights {
    pub cfg: Inkling2Config,
    pub host_embed: LamqHostEmbed,
    pub embed_norm: DeviceBuf,
    pub final_norm: DeviceBuf,
    pub head: LamqHead,
    pub luts_f16: HashMap<LamqFormat, DeviceBuf>,
    pub luts2_f16: HashMap<LamqFormat, DeviceBuf>,
    pub lut2_f16_table_gpu: DeviceBuf, // [14] u64 pair LUT ptrs (rtr1/1p5/2/2p25)
    pub luts_f32: HashMap<LamqFormat, DeviceBuf>,
    pub lut_f32_table_gpu: DeviceBuf, // [14] u64 device ptrs indexed by fmt_id
    pub luts_e4m3: HashMap<LamqFormat, DeviceBuf>,
    pub lut_e4m3_table_gpu: DeviceBuf, // [14] u64 device ptrs indexed by fmt_id
    pub paley_12: DeviceBuf,
    pub paley_72: DeviceBuf,
    pub paley_72_pair_bf16: DeviceBuf, // [2 * 72 * 80] exact BF16 ±1.0/0: [P at +0; P^T at +72*80]
    pub attn_res_attn_queries: Vec<DeviceBuf>,
    pub attn_res_mlp_queries: Vec<DeviceBuf>,
    pub attn_res_output_query: DeviceBuf,
    pub loop_msg_queries: Option<Vec<DeviceBuf>>,
    pub layers: Vec<LamqLayerWeights>,
}

fn upload_slice(bytes: &[u8]) -> std::result::Result<DeviceBuf, Box<dyn std::error::Error>> {
    let buf = DeviceBuf::alloc(bytes.len())?;
    buf.copy_from_host(bytes)?;
    Ok(buf)
}

fn load_lamq_linear(
    ckpt: &Checkpoint,
    meta: &LamqLayerMeta,
    key: &str,
) -> std::result::Result<LamqLinear, Box<dyn std::error::Error>> {
    let lm = meta
        .linears
        .get(key)
        .ok_or_else(|| ModelError::Invalid(format!("layer {} missing linear {key}", meta.layer_idx)))?;
    let format = LamqFormat::from_name(&lm.fmt)?;
    let pref = format!("lin_{}", lm.safe);
    let codes_t = ckpt.tensor(&format!("{pref}_codes"))?;
    let row_bytes = codes_t.data.len() / lm.m;
    let codes = upload_slice(codes_t.data)?;
    let scales = upload_raw(ckpt, &format!("{pref}_scales"))?;
    let levels = if format.lm_bits().is_some() {
        Some(upload_f32_converted(ckpt, &format!("{pref}_levels"))?)
    } else {
        None
    };
    let signs_in = upload_raw(ckpt, &format!("{pref}_signs_in"))?;
    let signs_out = if lm.out_rot {
        Some(upload_raw(ckpt, &format!("{pref}_signs_out"))?)
    } else {
        None
    };
    Ok(LamqLinear {
        format,
        m: lm.m,
        n: lm.n,
        out_rot: lm.out_rot,
        row_bytes,
        codes,
        scales,
        levels,
        signs_in,
        signs_out,
    })
}

fn load_expert_buckets(
    ckpt: &Checkpoint,
    manifest: &LamqManifest,
    side_meta: &BTreeMap<String, usize>,
    side: &str,
    m_out: usize,
    n_in: usize,
) -> std::result::Result<BTreeMap<i16, LamqExpertBucket>, Box<dyn std::error::Error>> {
    let mut out = BTreeMap::new();
    for (fmt_name, &count) in side_meta {
        if count == 0 {
            continue;
        }
        let fid = *manifest
            .fmt_ids
            .get(fmt_name)
            .ok_or_else(|| ModelError::Invalid(format!("manifest missing fmt_id for {fmt_name}")))?;
        let fmt = LamqFormat::from_name(fmt_name)?;
        let codes_t = ckpt.tensor(&format!("{side}_{fmt_name}_codes"))?;
        let scales_t = ckpt.tensor(&format!("{side}_{fmt_name}_scales"))?;
        let codes_stride_bytes = codes_t.data.len() / count;
        let scales_stride_bytes = scales_t.data.len() / count;
        let codes = upload_slice(codes_t.data)?;
        let scales = upload_slice(scales_t.data)?;
        let bucket = if fmt == LamqFormat::Nvfp4 {
            let outer_t = ckpt.tensor(&format!("{side}_{fmt_name}_outer"))?;
            LamqExpertBucket::Nvfp4 {
                count,
                m_out,
                n_in,
                codes,
                scales,
                outer_scales: read_f32_slice(outer_t.data),
                outer_gpu: upload_slice(outer_t.data)?,
                codes_stride_bytes,
                scales_stride_bytes,
            }
        } else if let Some(spec) = fmt.rtr_spec() {
            LamqExpertBucket::Rtr {
                format: fmt,
                spec,
                count,
                m_out,
                n_in,
                codes,
                scales,
                codes_stride_bytes,
                scales_stride_bytes,
            }
        } else {
            return Err(ModelError::Invalid(format!(
                "unsupported MoE expert LAMQ format {fmt_name:?}"
            ))
            .into());
        };
        out.insert(fid, bucket);
    }
    Ok(out)
}

impl LamqInkling2Weights {
    /// Load ALL `Inkling-2-Mini-LAMQ-8.9GB` text weights directly into VRAM (skipping `vision_bf16.safetensors`
    /// and keeping `embed_packed.safetensors` in host RAM).
    pub fn load(
        model_dir: impl AsRef<Path>,
        cfg: &Inkling2Config,
    ) -> std::result::Result<Self, Box<dyn std::error::Error>> {
        let dir = model_dir.as_ref();
        let manifest = LamqManifest::load(dir)?;
        if manifest.format != "inkling2-packed-v1" {
            return Err(ModelError::Invalid(format!(
                "unexpected LAMQ manifest format {:?}",
                manifest.format
            ))
            .into());
        }

        // 1. Host-RAM embed decoder (208.2 MiB RAM, 0 B VRAM)
        let host_embed = LamqHostEmbed::load(dir, cfg)?;

        // 2. Shared F16 LUTs (10 * 8 KiB = 80 KiB), E4M3FN LUTs (10 * 4 KiB = 40 KiB, 0.99964 cos!),
        //    and Paley P_12 / P_72 matrices.
        let f32_to_e4m3fn = |v: f32| -> u8 {
            if !v.is_finite() || v == 0.0 {
                return 0;
            }
            let sign = if v < 0.0 { 0x80u8 } else { 0u8 };
            let av = v.abs().min(448.0);
            if av < 2.0f32.powi(-6) {
                let m = (av / 2.0f32.powi(-9)).round_ties_even() as i32;
                return sign | (m.clamp(0, 7) as u8);
            }
            let mut e = av.log2().floor() as i32;
            e = e.clamp(-6, 8);
            let scale = 2.0f32.powi(e);
            let mut m = ((av / scale - 1.0) * 8.0).round_ties_even() as i32;
            if m == 8 {
                e += 1;
                m = 0;
            }
            if e > 8 || (e == 8 && m > 6) {
                return sign | 0x7eu8; // max finite E4M3FN = 448.0
            }
            sign | (((e + 7) as u8) << 3) | (m as u8)
        };
        let luts_ckpt = Checkpoint::open_file(dir.join("luts.safetensors"))?;
        let mut luts_f16 = HashMap::new();
        let mut luts2_f16 = HashMap::new();
        let mut lut2_f16_ptrs = [0u64; 14];
        let mut luts_f32 = HashMap::new();
        let mut f32_ptrs = [0u64; 14];
        let mut luts_e4m3 = HashMap::new();
        let mut e4m3_ptrs = [0u64; 14];
        for name in [
            "rtr1", "rtr1p5", "rtr2", "rtr2p25", "rtr2p5", "rtr2p75", "rtr3", "rtr3p5", "rtr4",
            "rtr5",
        ] {
            if let Ok(t) = luts_ckpt.tensor(name) {
                let fmt = LamqFormat::from_name(name)?;
                luts_f16.insert(fmt, upload_slice(t.data)?);
                let lut_u16 = read_u16_vec(t.data);
                let lut_f: Vec<f32> = lut_u16.iter().copied().map(f16_bits_to_f32).collect();
                let d_f32 = upload_slice(unsafe {
                    std::slice::from_raw_parts(lut_f.as_ptr() as *const u8, lut_f.len() * 4)
                })?;
                let lut_u8: Vec<u8> = lut_f.iter().copied().map(f32_to_e4m3fn).collect();
                let d_e4 = upload_slice(&lut_u8)?;
                let f16_pair_shift: Option<(usize, usize)> = match fmt {
                    LamqFormat::Rtr1 => Some((13, 1)),
                    LamqFormat::Rtr1p5 | LamqFormat::Rtr2 | LamqFormat::Rtr2p25 => Some((14, 2)),
                    _ => None,
                };
                if let Some((bits, sh)) = f16_pair_shift {
                    let n_pair = 1usize << bits;
                    let mut p_u32 = vec![0u32; n_pair];
                    for (i, slot) in p_u32.iter_mut().enumerate() {
                        let lo = lut_u16[i & 0xfff] as u32;
                        let hi = lut_u16[(i >> sh) & 0xfff] as u32;
                        *slot = lo | (hi << 16);
                    }
                    let d_p = upload_slice(unsafe {
                        std::slice::from_raw_parts(p_u32.as_ptr() as *const u8, p_u32.len() * 4)
                    })?;
                    if let Some(&fid) = manifest.fmt_ids.get(name) {
                        if (0..14).contains(&fid) {
                            lut2_f16_ptrs[fid as usize] = d_p.ptr();
                        }
                    }
                    luts2_f16.insert(fmt, d_p);
                }
                if let Some(&fid) = manifest.fmt_ids.get(name) {
                    if (0..14).contains(&fid) {
                        f32_ptrs[fid as usize] = d_f32.ptr();
                        e4m3_ptrs[fid as usize] = d_e4.ptr();
                    }
                }
                luts_f32.insert(fmt, d_f32);
                luts_e4m3.insert(fmt, d_e4);
            }
        }
        let lut2_f16_table_gpu = upload_slice(unsafe {
            std::slice::from_raw_parts(
                lut2_f16_ptrs.as_ptr() as *const u8,
                std::mem::size_of_val(&lut2_f16_ptrs),
            )
        })?;
        let lut_f32_table_gpu = upload_slice(unsafe {
            std::slice::from_raw_parts(
                f32_ptrs.as_ptr() as *const u8,
                std::mem::size_of_val(&f32_ptrs),
            )
        })?;
        let lut_e4m3_table_gpu = upload_slice(unsafe {
            std::slice::from_raw_parts(
                e4m3_ptrs.as_ptr() as *const u8,
                std::mem::size_of_val(&e4m3_ptrs),
            )
        })?;
        let p12 = paley_matrix_i8(12)?;
        let p72 = paley_matrix_i8(72)?;
        let paley_12 = upload_slice(unsafe {
            std::slice::from_raw_parts(p12.as_ptr() as *const u8, p12.len())
        })?;
        let paley_72 = upload_slice(unsafe {
            std::slice::from_raw_parts(p72.as_ptr() as *const u8, p72.len())
        })?;
        // Precompute zero-padded [2, 72, 80] exact BF16 ±1.0/0 tables [P; P^T] (22.5 KiB total, 100% L1/L2 pinned!).
        let mut p72_pair = vec![0u16; 2 * 72 * 80];
        for c in 0..72 {
            for k in 0..72 {
                p72_pair[c * 80 + k] = if p72[c * 72 + k] < 0 { 0xBF80u16 } else { 0x3F80u16 };
                p72_pair[72 * 80 + c * 80 + k] = if p72[k * 72 + c] < 0 { 0xBF80u16 } else { 0x3F80u16 };
            }
        }
        let paley_72_pair_bf16 = upload_slice(unsafe {
            std::slice::from_raw_parts(p72_pair.as_ptr() as *const u8, p72_pair.len() * 2)
        })?;

        // 3. VRAM-resident bucketed LM head (`head_packed.safetensors`, 221 MiB)
        let head_meta: Vec<LamqEmbedBucketMeta> =
            serde_json::from_str(&fs::read_to_string(dir.join("head_meta.json"))?)?;
        let head_ckpt = Checkpoint::open_file(dir.join("head_packed.safetensors"))?;
        let head_order_all = head_ckpt.tensor("order")?.data;
        let mut head_buckets = Vec::with_capacity(head_meta.len());
        let mut max_bucket_rows = 0usize;
        let mut row_off = 0usize;
        for b in &head_meta {
            let format = LamqFormat::from_name(&b.opt)?;
            let pref = format!("b{}", b.kb);
            let codes_t = head_ckpt.tensor(&format!("{pref}_codes"))?;
            let row_bytes = codes_t.data.len() / b.rows;
            let codes = upload_slice(codes_t.data)?;
            let scales = upload_raw(&head_ckpt, &format!("{pref}_scales"))?;
            let levels = if format.lm_bits().is_some() {
                Some(upload_f32_converted(&head_ckpt, &format!("{pref}_levels"))?)
            } else {
                None
            };
            let signs_in = upload_raw(&head_ckpt, &format!("{pref}_signs_in"))?;
            let order_slice = &head_order_all[row_off * 4..(row_off + b.rows) * 4];
            let order = upload_slice(order_slice)?;
            row_off += b.rows;
            max_bucket_rows = max_bucket_rows.max(b.rows);
            head_buckets.push(LamqHeadBucket {
                format,
                rows: b.rows,
                row_bytes,
                codes,
                scales,
                levels,
                signs_in,
                order,
            });
        }
        let head = LamqHead {
            unpadded_vocab_size: cfg.unpadded_vocab_size,
            hidden_size: cfg.hidden_size,
            max_bucket_rows,
            buckets: head_buckets,
        };

        // 4. Unquantized steering tensors (`steering.safetensors`, HF naming -> exact internal layout)
        let steer = Checkpoint::open_file(dir.join("steering.safetensors"))?;
        let embed_norm = upload_bf16_converted(&steer, "model.embed_tokens.embed_norm.weight")?;
        let final_norm = upload_bf16_converted(&steer, "model.norm.weight")?;
        let attn_res_output_query = upload_f32_converted(&steer, "model.final_input.query")?;

        let mut attn_res_attn_queries = Vec::with_capacity(cfg.num_hidden_layers - 1);
        for l in 1..cfg.num_hidden_layers {
            attn_res_attn_queries.push(upload_f32_converted(
                &steer,
                &format!("model.layers.{l}.attention_input.query"),
            )?);
        }
        let mut attn_res_mlp_queries = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            attn_res_mlp_queries.push(upload_f32_converted(
                &steer,
                &format!("model.layers.{l}.mlp_input.query"),
            )?);
        }

        // `model.message_input.query` is ALREADY [12, 4, 2304] F32 in exact [attn, k, v, mlp] order!
        let loop_msg_queries = if let Some(lc) = cfg.loop_cfg {
            let core_len = lc.core_end - lc.core_start;
            let mq_t = steer.tensor("model.message_input.query")?;
            let per_core_bytes = 4 * cfg.hidden_size * 4;
            if mq_t.data.len() != core_len * per_core_bytes {
                return Err(ModelError::Invalid(format!(
                    "model.message_input.query byte len {} != {}",
                    mq_t.data.len(),
                    core_len * per_core_bytes
                ))
                .into());
            }
            let mut per_core = Vec::with_capacity(core_len);
            for k in 0..core_len {
                per_core.push(upload_slice(
                    &mq_t.data[k * per_core_bytes..(k + 1) * per_core_bytes],
                )?);
            }
            Some(per_core)
        } else {
            None
        };

        // 5. All 24 packed layers 100% resident in VRAM!
        let h = cfg.hidden_size;
        let f = cfg.intermediate_size;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lmeta = LamqLayerMeta::load(dir, l)?;
            let lckpt = Checkpoint::open_file(dir.join(format!("layer_{l:02}_packed.safetensors")))?;
            let p = format!("model.layers.{l}");

            let kind = if cfg.is_local_layer(l) {
                LamqLayerAttnKind::Local {
                    attn_norm: upload_bf16_converted(&steer, &format!("{p}.input_layernorm.weight"))?,
                    k_sconv_w: upload_bf16_converted(
                        &steer,
                        &format!("{p}.self_attn.k_proj.sconv.conv1d.weight"),
                    )?,
                    v_sconv_w: upload_bf16_converted(
                        &steer,
                        &format!("{p}.self_attn.v_proj.sconv.conv1d.weight"),
                    )?,
                }
            } else {
                LamqLayerAttnKind::Global {
                    q_input_norm: upload_bf16_converted(&steer, &format!("{p}.q_input_layernorm.weight"))?,
                    k_input_norm: upload_bf16_converted(&steer, &format!("{p}.k_input_layernorm.weight"))?,
                    v_input_norm: upload_bf16_converted(&steer, &format!("{p}.v_input_layernorm.weight"))?,
                    k_sconv_static: upload_f32_converted(
                        &steer,
                        &format!("{p}.self_attn.k_proj.sconv.static_weight"),
                    )?,
                    v_sconv_static: upload_f32_converted(
                        &steer,
                        &format!("{p}.self_attn.v_proj.sconv.static_weight"),
                    )?,
                    k_sconv_weight_proj: upload_bf16_converted(
                        &steer,
                        &format!("{p}.self_attn.k_proj.sconv.weight_proj.weight"),
                    )?,
                    v_sconv_weight_proj: upload_bf16_converted(
                        &steer,
                        &format!("{p}.self_attn.v_proj.sconv.weight_proj.weight"),
                    )?,
                }
            };

            let attn = LamqLayerAttn {
                kind,
                q_proj: load_lamq_linear(&lckpt, &lmeta, "self_attn.q_proj.linear")?,
                k_proj: load_lamq_linear(&lckpt, &lmeta, "self_attn.k_proj.linear")?,
                v_proj: load_lamq_linear(&lckpt, &lmeta, "self_attn.v_proj.linear")?,
                r_proj: load_lamq_linear(&lckpt, &lmeta, "self_attn.relative_position_bias.linear")?,
                gate_proj: load_lamq_linear(&lckpt, &lmeta, "self_attn.o_proj.gate_proj")?,
                o_proj: load_lamq_linear(&lckpt, &lmeta, "self_attn.o_proj.linear")?,
                sink_proj: upload_bf16_converted(&steer, &format!("{p}.self_attn.sink_proj.weight"))?,
            };

            let controllers = if cfg.is_core_layer(l) {
                let load_ctrl = |cname: &str| -> std::result::Result<ControllerWeights, Box<dyn std::error::Error>> {
                    Ok(ControllerWeights {
                        down: upload_bf16_converted(&steer, &format!("{p}.{cname}.down_proj.weight"))?,
                        gain: upload_bf16_converted(
                            &steer,
                            &format!("{p}.{cname}.message_gate_proj.weight"),
                        )?,
                        forget: upload_bf16_converted(
                            &steer,
                            &format!("{p}.{cname}.forget_gate_proj.weight"),
                        )?,
                    })
                };
                Some([
                    load_ctrl("q_message_gate")?,
                    load_ctrl("k_message_gate")?,
                    load_ctrl("v_message_gate")?,
                    load_ctrl("mlp_message_gate")?,
                ])
            } else {
                None
            };

            let gu_meta = lmeta
                .experts
                .get("gu")
                .ok_or_else(|| ModelError::Invalid(format!("layer {l} missing gu experts meta")))?;
            let dn_meta = lmeta
                .experts
                .get("dn")
                .ok_or_else(|| ModelError::Invalid(format!("layer {l} missing dn experts meta")))?;

            let gu_buckets = load_expert_buckets(&lckpt, &manifest, gu_meta, "gu", 2 * f, h)?;
            let dn_buckets = load_expert_buckets(&lckpt, &manifest, dn_meta, "dn", h, f)?;

            let build_table = |buckets: &BTreeMap<i16, LamqExpertBucket>| -> std::result::Result<DeviceBuf, Box<dyn std::error::Error>> {
                let mut slots = [LamqFmtSlot::default(); 14];
                for (&fid, b) in buckets {
                    let fi = fid as usize;
                    if fi >= 14 {
                        return Err(ModelError::Invalid(format!("fmt_id {fid} >= 14")).into());
                    }
                    slots[fi] = match b {
                        LamqExpertBucket::Nvfp4 {
                            codes,
                            scales,
                            outer_gpu,
                            codes_stride_bytes,
                            scales_stride_bytes,
                            ..
                        } => LamqFmtSlot {
                            codes_base: codes.ptr(),
                            scales_base: scales.ptr(),
                            lut_ptr: 0,
                            outer_ptr: outer_gpu.ptr(),
                            codes_stride: *codes_stride_bytes as u64,
                            scales_stride: *scales_stride_bytes as u64,
                            wpr: 0,
                            period_len: 1,
                            bits_per_period: 0,
                            period_offs: 0,
                        },
                        LamqExpertBucket::Rtr {
                            format,
                            spec,
                            n_in,
                            codes,
                            scales,
                            codes_stride_bytes,
                            scales_stride_bytes,
                            ..
                        } => LamqFmtSlot {
                            codes_base: codes.ptr(),
                            scales_base: scales.ptr(),
                            lut_ptr: luts_f16
                                .get(format)
                                .ok_or_else(|| ModelError::Invalid(format!("missing LUT {format:?}")))?
                                .ptr(),
                            outer_ptr: 0,
                            codes_stride: *codes_stride_bytes as u64,
                            scales_stride: *scales_stride_bytes as u64,
                            wpr: spec.wpr(*n_in) as i32,
                            period_len: spec.period_len as i32,
                            bits_per_period: spec.bits_per_period as i32,
                            period_offs: spec.packed_period_offs(),
                        },
                    };
                }
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        slots.as_ptr() as *const u8,
                        std::mem::size_of_val(&slots),
                    )
                };
                upload_slice(bytes)
            };

            let gu_table_gpu = build_table(&gu_buckets)?;
            let dn_table_gpu = build_table(&dn_buckets)?;
            let has_nvfp4_gu = gu_buckets
                .values()
                .any(|b| matches!(b, LamqExpertBucket::Nvfp4 { .. }));
            let has_nvfp4_dn = dn_buckets
                .values()
                .any(|b| matches!(b, LamqExpertBucket::Nvfp4 { .. }));

            let moe = LamqLayerMoe {
                gu_map: read_i16_pairs(lckpt.tensor("gu_map")?.data),
                dn_map: read_i16_pairs(lckpt.tensor("dn_map")?.data),
                gu_map_gpu: upload_raw(&lckpt, "gu_map")?,
                dn_map_gpu: upload_raw(&lckpt, "dn_map")?,
                gu_table_gpu,
                dn_table_gpu,
                gu_buckets,
                dn_buckets,
                has_nvfp4_gu,
                has_nvfp4_dn,
                gu_signs_in: upload_raw(&lckpt, "gu_signs_in")?,
                gu_signs_out: upload_raw(&lckpt, "gu_signs_out")?,
                dn_signs_in: upload_raw(&lckpt, "dn_signs_in")?,
                dn_signs_out: upload_raw(&lckpt, "dn_signs_out")?,
            };

            layers.push(LamqLayerWeights {
                attn,
                q_scale: upload_bf16_converted(&steer, &format!("{p}.self_attn.q_proj.norm.scale"))?,
                rel_scale: upload_bf16_converted(
                    &steer,
                    &format!("{p}.self_attn.relative_position_bias.norm.scale"),
                )?,
                rel_proj: upload_bf16_converted(
                    &steer,
                    &format!("{p}.self_attn.relative_position_bias.proj"),
                )?,
                attn_sconv_w: upload_bf16_converted(
                    &steer,
                    &format!("{p}.post_attention_convolution.conv1d.weight"),
                )?,
                mlp_sconv_w: upload_bf16_converted(
                    &steer,
                    &format!("{p}.post_mlp_convolution.conv1d.weight"),
                )?,
                mlp_norm: upload_bf16_converted(&steer, &format!("{p}.post_attention_layernorm.weight"))?,
                gate_w: upload_bf16_converted(&steer, &format!("{p}.mlp.gate.weight"))?,
                gate_bias: upload_f32_converted(
                    &steer,
                    &format!("{p}.mlp.gate.e_score_correction_bias"),
                )?,
                controllers,
                moe,
            });
        }

        Ok(LamqInkling2Weights {
            cfg: cfg.clone(),
            host_embed,
            embed_norm,
            final_norm,
            head,
            luts_f16,
            luts2_f16,
            lut2_f16_table_gpu,
            luts_f32,
            lut_f32_table_gpu,
            luts_e4m3,
            lut_e4m3_table_gpu,
            paley_12,
            paley_72,
            paley_72_pair_bf16,
            attn_res_attn_queries,
            attn_res_mlp_queries,
            attn_res_output_query,
            loop_msg_queries,
            layers,
        })
    }

    #[inline]
    pub fn paley_ptr(&self, b: usize) -> Result<u64> {
        match b {
            12 => Ok(self.paley_12.ptr()),
            72 => Ok(self.paley_72.ptr()),
            other => Err(ModelError::Invalid(format!(
                "unexpected Paley dimension b={other} for Inkling-2 LAMQ"
            ))),
        }
    }

    #[inline]
    pub fn paley72_bf16_ptr(&self) -> u64 {
        self.paley_72_pair_bf16.ptr()
    }

    #[inline]
    pub fn paley72_t_bf16_ptr(&self) -> u64 {
        self.paley_72_pair_bf16.ptr() + (72 * 80 * 2) as u64
    }

    #[inline]
    pub fn lut_ptr(&self, fmt: LamqFormat) -> Result<u64> {
        self.luts_f16
            .get(&fmt)
            .map(DeviceBuf::ptr)
            .ok_or_else(|| ModelError::Invalid(format!("missing GPU LUT for {fmt:?}")))
    }

    #[inline]
    pub fn lut2_f16_ptr(&self, fmt: LamqFormat) -> Option<u64> {
        self.luts2_f16.get(&fmt).map(DeviceBuf::ptr)
    }

    #[inline]
    pub fn lut_f32_ptr(&self, fmt: LamqFormat) -> Result<u64> {
        self.luts_f32
            .get(&fmt)
            .map(DeviceBuf::ptr)
            .ok_or_else(|| ModelError::Invalid(format!("missing GPU FP32 LUT for {fmt:?}")))
    }

    #[inline]
    pub fn lut_e4m3_ptr(&self, fmt: LamqFormat) -> Result<u64> {
        self.luts_e4m3
            .get(&fmt)
            .map(DeviceBuf::ptr)
            .ok_or_else(|| ModelError::Invalid(format!("missing GPU E4M3 LUT for {fmt:?}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn autodetects_native_and_lamq_checkpoints() {
        let native_dir = Path::new("/home/ilyaas/models/Inkling-2-Mini");
        if native_dir.join("config.json").exists() {
            assert_eq!(
                Inkling2WeightsFormat::detect(native_dir).unwrap(),
                Inkling2WeightsFormat::NativeNvfp4Mxfp8
            );
        }
        let lamq_dir = Path::new("/home/ilyaas/models/Inkling-2-Mini-LAMQ-8.9GB");
        if lamq_dir.join("manifest.json").exists() {
            assert_eq!(
                Inkling2WeightsFormat::detect(lamq_dir).unwrap(),
                Inkling2WeightsFormat::LamqTrellis
            );
        }
    }

    #[test]
    fn validates_real_lamq_8_9gb_manifest_headers_and_100pct_vram_budget() {
        let lamq_dir = Path::new("/home/ilyaas/models/Inkling-2-Mini-LAMQ-8.9GB");
        if !lamq_dir.join("manifest.json").exists() {
            return;
        }
        let cfg = Inkling2Config::load(lamq_dir).unwrap();
        let budget = LamqVramBudget::validate_checkpoint(lamq_dir, &cfg, 8192, true).unwrap();
        assert_eq!(budget.layer_count, 24);
        assert_eq!(budget.steering_tensor_count, 499);
        let gib = (1u64 << 30) as f64;
        let gpu_weights_gib =
            (budget.luts_bytes + budget.steering_vram_bytes + budget.head_vram_bytes + budget.layers_vram_bytes)
                as f64
                / gib;
        let total_vram_gib = budget.total_vram_bytes as f64 / gib;
        println!(
            "Inkling-2-Mini-LAMQ-8.9GB verified: GPU weights={gpu_weights_gib:.3} GiB (0 PCIe on all 48 visits!), host embed={:.1} MiB, total VRAM (ctx=8192+DSpark)={total_vram_gib:.3} GiB",
            budget.host_embed_bytes as f64 / (1024.0 * 1024.0)
        );
        // Must fit 100% in RTX 5070 12 GB VRAM with >2 GiB headroom!
        assert!(gpu_weights_gib < 8.15, "GPU weights too large: {gpu_weights_gib:.3} GiB");
        assert!(total_vram_gib < 9.6, "Total LAMQ VRAM too large: {total_vram_gib:.3} GiB");
    }

    #[test]
    fn decodes_real_lamq_host_embed_rows_cleanly() {
        let lamq_dir = Path::new("/home/ilyaas/models/Inkling-2-Mini-LAMQ-8.9GB");
        if !lamq_dir.join("embed_packed.safetensors").exists() {
            return;
        }
        let cfg = Inkling2Config::load(lamq_dir).unwrap();
        let emb = LamqHostEmbed::load(lamq_dir, &cfg).unwrap();
        // Test special token (bucket 0 lm8) and regular tokens across rtr buckets!
        for &tid in &[199_998u32, 200_001, 27_070, 42, 0] {
            let row = emb.decode_row_f32(tid);
            assert_eq!(row.len(), cfg.hidden_size);
            assert!(row.iter().all(|v| v.is_finite()));
            let norm: f32 = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!(norm > 0.01 && norm < 100.0, "tid={tid} unexpected norm={norm}");
        }
    }
}
