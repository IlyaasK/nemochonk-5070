//! EXL3 (`ExLlamaV3 v1.7.1`, `mul1` procedural codebook) weight loader for
//! `Qwen4-35B-A3B-EXL3-v3-12GB` on RTX 5070 12 GB (~92–100% VRAM-resident!).
//!
//! Memory layout on RTX 5070 12 GB:
//! - Dense text weights + EXL3 5-bpw GDN/QSA/shared + EXL3 6-bpw `lm_head`: `~1.91 GiB` VRAM
//! - 10,240 routed 2-bpw EXL3 experts (`801,792 B = 783 KiB` each = `7.647 GiB` total):
//!   auto-sized into VRAM respecting `>= 1.05 GiB` VRAM safety floor (92–100% in VRAM,
//!   any tiny overflow in pinned DDR5 with dynamic Zipfian LRU promotion -> `~99%+` VRAM hit rate!)
//! - `embed_tokens` (`0.947 GiB` BF16): kept in host RAM (`4 KiB/tok` lookup)
//! - `ngram_embedding.safetensors` (`10.56 GB` EXL3 `K=4` Engram): async `O_DIRECT`/`pread` (`1,056 B/tok`!)

use crate::config::{Qwen4Config, Qwen4LayerKind};
use crate::ple::PleHashParams;
use crate::weights::{ExpertLoc, Qwen4HcWeights, Qwen4PleDenseWeights};
use nemochonk_cuda as cuda;
use nemochonk_cuda::{DeviceBuf, PinnedBuf};
use nemochonk_model::safetensors::{Checkpoint, Dtype};
use nemochonk_model::{ModelError, Result};
use nemochonk_quant_lowbit::exl3::{Exl3Codebook, Exl3QuantConfig};
use nemochonk_quant_lowbit::lamq::f16_bits_to_f32;
use std::path::Path;

/// Auto-detected Qwen4 checkpoint quantization format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4WeightsFormat {
    /// Native `nvidia/Qwen4-35B-A3B-NVFP4` (BF16 dense + NVFP4 256E MoE + FP8 PLE).
    NativeNvfp4,
    /// `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-12GB` (EXL3 `mul1` dense + 2-bpw EXL3 MoE + EXL3 PLE).
    Exl3,
    /// `LoyalAI/Pack-of-Pups` (Q8 per-128 dense/head + base-3 ternary 256E MoE w/ 2-bit step-4 + ternary PLE).
    PackOfPups,
}

impl Qwen4WeightsFormat {
    pub fn detect(model_dir: impl AsRef<Path>) -> Self {
        let dir = model_dir.as_ref();
        if dir.join("pack.json").exists() {
            return Self::PackOfPups;
        }
        if dir.join("quantization_config.json").exists() {
            if let Ok(qcfg) = Exl3QuantConfig::load(dir) {
                if qcfg.quant_method == "exl3" {
                    return Self::Exl3;
                }
            }
        }
        Self::NativeNvfp4
    }
}

/// Exact byte offsets inside one packed `801,792 B` (`783 KiB`) 2-bpw EXL3 routed expert record.
/// Matches `exl3_moe_2bpw_gate_up_swiglu_kernel` and `exl3_moe_2bpw_down_accum_kernel` byte-for-byte!
#[derive(Debug, Clone, Copy)]
pub struct Qwen4Exl3ExpertLayout {
    pub gate_trellis: usize,
    pub gate_suh: usize,
    pub gate_svh: usize,
    pub up_trellis: usize,
    pub up_suh: usize,
    pub up_svh: usize,
    pub down_trellis: usize,
    pub down_suh: usize,
    pub down_svh: usize,
    pub total_bytes: usize,
    pub h_dim: usize,
    pub i_dim: usize,
}

impl Qwen4Exl3ExpertLayout {
    pub fn for_config(c: &Qwen4Config) -> Self {
        let h = c.hidden_size;
        let i = c.moe_intermediate_size;
        let gu_t = (h / 16) * (i / 16) * 64; // 2 bpw -> 64 B / 16x16 tile
        let dn_t = (i / 16) * (h / 16) * 64;
        let h_f16 = h * 2;
        let i_f16 = i * 2;

        let gate_trellis = 0;
        let gate_suh = gate_trellis + gu_t;
        let gate_svh = gate_suh + h_f16;
        let up_trellis = gate_svh + i_f16;
        let up_suh = up_trellis + gu_t;
        let up_svh = up_suh + h_f16;
        let down_trellis = up_svh + i_f16;
        let down_suh = down_trellis + dn_t;
        let down_svh = down_suh + i_f16;
        let total_bytes = down_svh + h_f16;

        Qwen4Exl3ExpertLayout {
            gate_trellis,
            gate_suh,
            gate_svh,
            up_trellis,
            up_suh,
            up_svh,
            down_trellis,
            down_suh,
            down_svh,
            total_bytes,
            h_dim: h,
            i_dim: i,
        }
    }
}

/// One EXL3 quantized linear projection (`trellis`, FP16 `suh`, FP16 `svh`, `bits_x2`).
pub struct Exl3Linear {
    pub trellis: DeviceBuf,
    pub suh: DeviceBuf, // [K] FP16
    pub svh: DeviceBuf, // [N] FP16
    pub k_dim: usize,
    pub n_dim: usize,
    pub bits_x2: usize,
    pub codebook: Exl3Codebook,
}

pub struct Qwen4Exl3GdnWeights {
    pub in_proj_qkv: Exl3Linear,
    pub in_proj_z: Exl3Linear,
    pub in_proj_a: DeviceBuf, // [32, 2048] BF16
    pub in_proj_b: DeviceBuf, // [32, 2048] BF16
    pub conv1d: DeviceBuf,    // [8192, 4] BF16
    pub a_log: DeviceBuf,     // [32] BF16
    pub dt_bias: DeviceBuf,   // [32] BF16
    pub norm: DeviceBuf,      // [128] BF16
    pub out_proj: Exl3Linear,
}

pub struct Qwen4Exl3QsaWeights {
    pub q_proj: Exl3Linear,
    pub k_proj: Exl3Linear,
    pub v_proj: Exl3Linear,
    pub o_proj: Exl3Linear,
    pub q_norm: DeviceBuf,
    pub k_norm: DeviceBuf,
    pub index_qk_proj: Exl3Linear,
    pub idx_q_ln: DeviceBuf,
    pub idx_k_ln: DeviceBuf,
}

pub enum Qwen4Exl3AttnWeights {
    Gdn(Qwen4Exl3GdnWeights),
    Qsa(Qwen4Exl3QsaWeights),
}

pub struct Qwen4Exl3MoeDenseWeights {
    pub router_gate: DeviceBuf, // [256, 2048] BF16
    pub shared_gate: DeviceBuf, // [1, 2048] BF16
    pub shared_gate_proj: Exl3Linear,
    pub shared_up_proj: Exl3Linear,
    pub shared_down_proj: Exl3Linear,
}

pub struct Qwen4Exl3LayerWeights {
    pub attn_hc: Qwen4HcWeights,
    pub mlp_hc: Qwen4HcWeights,
    pub attn: Qwen4Exl3AttnWeights,
    pub moe: Qwen4Exl3MoeDenseWeights,
    pub ple: Option<Qwen4PleDenseWeights>,
}

pub struct Qwen4Exl3Weights {
    pub cfg: Qwen4Config,
    pub expert_layout: Qwen4Exl3ExpertLayout,
    pub layers: Vec<Qwen4Exl3LayerWeights>,
    pub final_hc: Qwen4HcWeights,
    /// `BF16 [248320, 2048]` kept in host RAM (saves `0.947 GiB` VRAM!).
    pub embed_tokens_cpu: Vec<u16>,
    /// EXL3 6-bpw `lm_head` (`0.356 GiB` VRAM!).
    pub lm_head: Exl3Linear,
    /// Hot routed 2-bpw EXL3 experts permanently pinned in VRAM (`~92–100%` of all 10,240!).
    pub vram_expert_pool: Option<DeviceBuf>,
    pub vram_hot_count: usize,
    /// Any remaining cold 2-bpw EXL3 experts in pinned DDR5 (`0` NVMe misses!).
    pub ram_expert_pool: Option<PinnedBuf>,
    pub ram_cold_count: usize,
    /// Dynamic residence map per `(layer * 256 + expert)`.
    pub expert_locs: Vec<ExpertLoc>,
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

fn upload_bf16_any(
    ckpt: &Checkpoint,
    name: &str,
) -> std::result::Result<DeviceBuf, Box<dyn std::error::Error>> {
    let t = ckpt.tensor(name)?;
    match t.dtype {
        Dtype::Bf16 => {
            let buf = DeviceBuf::alloc(t.data.len())?;
            buf.copy_from_host(t.data)?;
            Ok(buf)
        }
        Dtype::F16 => {
            let mut bf = Vec::with_capacity(t.data.len());
            for c in t.data.chunks_exact(2) {
                let f = f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]));
                bf.extend_from_slice(&f32_to_bf16_rn(f).to_le_bytes());
            }
            let buf = DeviceBuf::alloc(bf.len())?;
            buf.copy_from_host(&bf)?;
            Ok(buf)
        }
        Dtype::F32 => {
            let mut bf = Vec::with_capacity(t.data.len() / 2);
            for c in t.data.chunks_exact(4) {
                let f = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                bf.extend_from_slice(&f32_to_bf16_rn(f).to_le_bytes());
            }
            let buf = DeviceBuf::alloc(bf.len())?;
            buf.copy_from_host(&bf)?;
            Ok(buf)
        }
        other => Err(ModelError::Invalid(format!("unexpected dtype {other:?} for {name}")).into()),
    }
}

fn upload_raw(
    ckpt: &Checkpoint,
    name: &str,
) -> std::result::Result<DeviceBuf, Box<dyn std::error::Error>> {
    let t = ckpt.tensor(name)?;
    let buf = DeviceBuf::alloc(t.data.len())?;
    buf.copy_from_host(t.data)?;
    Ok(buf)
}

fn load_exl3_linear(
    ckpt: &Checkpoint,
    prefix: &str,
    cb: Exl3Codebook,
) -> std::result::Result<Exl3Linear, Box<dyn std::error::Error>> {
    let tr = ckpt.tensor(&format!("{prefix}.trellis"))?;
    if tr.shape.len() != 3 {
        return Err(ModelError::Invalid(format!(
            "EXL3 trellis {prefix} expected 3D shape, got {:?}",
            tr.shape
        ))
        .into());
    }
    let k_dim = tr.shape[0] * 16;
    let n_dim = tr.shape[1] * 16;
    let bits_x2 = tr.shape[2] / 8;
    let trellis = DeviceBuf::alloc(tr.data.len())?;
    trellis.copy_from_host(tr.data)?;
    let suh = upload_raw(ckpt, &format!("{prefix}.suh"))?;
    let svh = upload_raw(ckpt, &format!("{prefix}.svh"))?;
    Ok(Exl3Linear {
        trellis,
        suh,
        svh,
        k_dim,
        n_dim,
        bits_x2,
        codebook: cb,
    })
}

fn load_exl3_hc(
    ckpt: &Checkpoint,
    prefix: &str,
    has_inject: bool,
) -> std::result::Result<Qwen4HcWeights, Box<dyn std::error::Error>> {
    let block_inject = if has_inject {
        Some(upload_bf16_any(ckpt, &format!("{prefix}.block_inject_weight.weight"))?)
    } else {
        None
    };
    Ok(Qwen4HcWeights {
        hc_norm: upload_bf16_any(ckpt, &format!("{prefix}.hc_norm.weight"))?,
        mix_down: upload_bf16_any(ckpt, &format!("{prefix}.input_mix_weight_down.weight"))?,
        mix_up: upload_bf16_any(ckpt, &format!("{prefix}.input_mix_weight_up.weight"))?,
        block_inject,
    })
}

fn pack_exl3_routed_expert(
    ckpt: &Checkpoint,
    layer: usize,
    expert: usize,
    layout: &Qwen4Exl3ExpertLayout,
    dst: &mut [u8],
) -> Result<()> {
    let p = format!("model.language_model.layers.{layer}.mlp.experts.{expert}");
    let copy = |off: usize, name: &str, out: &mut [u8]| -> Result<()> {
        let t = ckpt.tensor(name)?;
        if off + t.data.len() > out.len() {
            return Err(ModelError::Invalid(format!("EXL3 expert {name} overflow")));
        }
        out[off..off + t.data.len()].copy_from_slice(t.data);
        Ok(())
    };
    copy(layout.gate_trellis, &format!("{p}.gate_proj.trellis"), dst)?;
    copy(layout.gate_suh, &format!("{p}.gate_proj.suh"), dst)?;
    copy(layout.gate_svh, &format!("{p}.gate_proj.svh"), dst)?;
    copy(layout.up_trellis, &format!("{p}.up_proj.trellis"), dst)?;
    copy(layout.up_suh, &format!("{p}.up_proj.suh"), dst)?;
    copy(layout.up_svh, &format!("{p}.up_proj.svh"), dst)?;
    copy(layout.down_trellis, &format!("{p}.down_proj.trellis"), dst)?;
    copy(layout.down_suh, &format!("{p}.down_proj.suh"), dst)?;
    copy(layout.down_svh, &format!("{p}.down_proj.svh"), dst)?;
    Ok(())
}

impl Qwen4Exl3Weights {
    pub fn load(
        model_dir: impl AsRef<Path>,
        cfg: &Qwen4Config,
        vram_hot_override: Option<usize>,
    ) -> std::result::Result<Self, Box<dyn std::error::Error>> {
        let qcfg = Exl3QuantConfig::load(&model_dir)?;
        let cb = Exl3Codebook::from_name(&qcfg.codebook)?;

        let ckpt = Checkpoint::open_filtered(&model_dir, |name| {
            if name.contains("visual.") || name.contains("ngram_embedding.") || name.starts_with("mtp.") {
                return false;
            }
            name.starts_with("model.language_model.") || name.starts_with("lm_head.")
        })?;

        let expert_layout = Qwen4Exl3ExpertLayout::for_config(cfg);

        // 1. Embeddings on CPU (BF16 [248320, 2048])
        let emb_t = ckpt.tensor("model.language_model.embed_tokens.weight")?;
        let embed_tokens_cpu: Vec<u16> = emb_t
            .data
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();

        // 2. EXL3 6-bpw lm_head & final HC mixer in VRAM
        let lm_head = load_exl3_linear(&ckpt, "lm_head", cb)?;
        let final_hc = load_exl3_hc(&ckpt, "model.language_model.hyper_connection_mixer", false)?;

        // 3. All 40 dense + EXL3 attention/shared layers in VRAM (~1.55 GiB)
        let ple_layer = cfg.ple_layer_idx();
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let p = format!("model.language_model.layers.{l}");
            let attn_hc = load_exl3_hc(&ckpt, &format!("{p}.attn_hyper_connection"), true)?;
            let mlp_hc = load_exl3_hc(&ckpt, &format!("{p}.mlp_hyper_connection"), true)?;
            let attn = match cfg.layer_kinds[l] {
                Qwen4LayerKind::Gdn => Qwen4Exl3AttnWeights::Gdn(Qwen4Exl3GdnWeights {
                    in_proj_qkv: load_exl3_linear(&ckpt, &format!("{p}.linear_attn.in_proj_qkv"), cb)?,
                    in_proj_z: load_exl3_linear(&ckpt, &format!("{p}.linear_attn.in_proj_z"), cb)?,
                    in_proj_a: upload_bf16_any(&ckpt, &format!("{p}.linear_attn.in_proj_a.weight"))?,
                    in_proj_b: upload_bf16_any(&ckpt, &format!("{p}.linear_attn.in_proj_b.weight"))?,
                    conv1d: upload_bf16_any(&ckpt, &format!("{p}.linear_attn.conv1d.weight"))?,
                    a_log: upload_bf16_any(&ckpt, &format!("{p}.linear_attn.A_log"))?,
                    dt_bias: upload_bf16_any(&ckpt, &format!("{p}.linear_attn.dt_bias"))?,
                    norm: upload_bf16_any(&ckpt, &format!("{p}.linear_attn.norm.weight"))?,
                    out_proj: load_exl3_linear(&ckpt, &format!("{p}.linear_attn.out_proj"), cb)?,
                }),
                Qwen4LayerKind::Qsa => Qwen4Exl3AttnWeights::Qsa(Qwen4Exl3QsaWeights {
                    q_proj: load_exl3_linear(&ckpt, &format!("{p}.self_attn.q_proj"), cb)?,
                    k_proj: load_exl3_linear(&ckpt, &format!("{p}.self_attn.k_proj"), cb)?,
                    v_proj: load_exl3_linear(&ckpt, &format!("{p}.self_attn.v_proj"), cb)?,
                    o_proj: load_exl3_linear(&ckpt, &format!("{p}.self_attn.o_proj"), cb)?,
                    q_norm: upload_bf16_any(&ckpt, &format!("{p}.self_attn.q_norm.weight"))?,
                    k_norm: upload_bf16_any(&ckpt, &format!("{p}.self_attn.k_norm.weight"))?,
                    index_qk_proj: load_exl3_linear(
                        &ckpt,
                        &format!("{p}.self_attn.indexer.index_qk_proj"),
                        cb,
                    )?,
                    idx_q_ln: upload_bf16_any(
                        &ckpt,
                        &format!("{p}.self_attn.indexer.q_layernorm.weight"),
                    )?,
                    idx_k_ln: upload_bf16_any(
                        &ckpt,
                        &format!("{p}.self_attn.indexer.k_layernorm.weight"),
                    )?,
                }),
            };
            let moe = Qwen4Exl3MoeDenseWeights {
                router_gate: upload_bf16_any(&ckpt, &format!("{p}.mlp.gate.weight"))?,
                shared_gate: upload_bf16_any(&ckpt, &format!("{p}.mlp.shared_expert_gate.weight"))?,
                shared_gate_proj: load_exl3_linear(&ckpt, &format!("{p}.mlp.shared_expert.gate_proj"), cb)?,
                shared_up_proj: load_exl3_linear(&ckpt, &format!("{p}.mlp.shared_expert.up_proj"), cb)?,
                shared_down_proj: load_exl3_linear(&ckpt, &format!("{p}.mlp.shared_expert.down_proj"), cb)?,
            };
            let ple = if ple_layer == Some(l) && ckpt.has_tensor(&format!("{p}.ple.key_proj.weight")) {
                let hash_params = PleHashParams {
                    eos_reset_token: cfg.eos_token_id,
                    ..PleHashParams::default()
                };
                Some(Qwen4PleDenseWeights {
                    key_proj: upload_bf16_any(&ckpt, &format!("{p}.ple.key_proj.weight"))?,
                    value_proj: upload_bf16_any(&ckpt, &format!("{p}.ple.value_proj.weight"))?,
                    conv1d: upload_bf16_any(&ckpt, &format!("{p}.ple.conv1d.weight"))?,
                    norm_query: upload_bf16_any(&ckpt, &format!("{p}.ple.norm_query.weight"))?,
                    norm_key: upload_bf16_any(&ckpt, &format!("{p}.ple.norm_key.weight"))?,
                    norm_conv: upload_bf16_any(&ckpt, &format!("{p}.ple.norm_conv.weight"))?,
                    hash_params,
                })
            } else {
                None
            };
            layers.push(Qwen4Exl3LayerWeights {
                attn_hc,
                mlp_hc,
                attn,
                moe,
                ple,
            });
        }

        // 4. Auto-size 2-bpw EXL3 routed experts into VRAM (92–100% VRAM!) respecting >= 1.05 GiB floor!
        let total_experts = cfg.num_layers * cfg.num_experts;
        let rec_bytes = expert_layout.total_bytes;
        let vram_hot_count = if let Some(ov) = vram_hot_override {
            ov.min(total_experts)
        } else {
            let (free, _) = cuda::mem_get_info()?;
            // Reserve 1.0 GiB desktop safety floor + 768 MiB for KV/GDN/2048-tok aliased-scratch/staging
            let reserve = cuda::MIN_FREE_VRAM + 768 * (1 << 20);
            let avail = free.saturating_sub(reserve);
            (avail / rec_bytes).min(total_experts)
        };
        let ram_cold_count = total_experts - vram_hot_count;

        let vram_expert_pool = if vram_hot_count > 0 {
            Some(DeviceBuf::alloc(vram_hot_count * rec_bytes)?)
        } else {
            None
        };
        let mut ram_expert_pool = if ram_cold_count > 0 {
            Some(PinnedBuf::alloc(ram_cold_count * rec_bytes)?)
        } else {
            None
        };

        // Distribute initial VRAM slots EVENLY across all 40 layers (so every layer starts ~92%+ hot!)
        let per_layer_vram = vram_hot_count / cfg.num_layers;
        let extra_vram = vram_hot_count % cfg.num_layers;

        let mut expert_locs = vec![ExpertLoc::Vram(0); total_experts];
        let mut scratch = vec![0u8; rec_bytes];
        let load_stream = cuda::Stream::new(cuda::CU_STREAM_NON_BLOCKING)?;
        let mut vram_cursor = 0usize;
        let mut ram_cursor = 0usize;

        for l in 0..cfg.num_layers {
            let layer_vram_quota = per_layer_vram + usize::from(l < extra_vram);
            for e in 0..cfg.num_experts {
                let global_e = l * cfg.num_experts + e;
                if e < layer_vram_quota && vram_cursor < vram_hot_count {
                    pack_exl3_routed_expert(&ckpt, l, e, &expert_layout, &mut scratch)?;
                    let base = vram_expert_pool.as_ref().unwrap().ptr()
                        + (vram_cursor * rec_bytes) as u64;
                    cuda::memcpy_h2d_async(base, scratch.as_ptr(), rec_bytes, Some(&load_stream))?;
                    load_stream.synchronize()?;
                    expert_locs[global_e] = ExpertLoc::Vram(vram_cursor as u32);
                    vram_cursor += 1;
                } else {
                    let pool = ram_expert_pool.as_mut().unwrap().as_mut_slice();
                    let dst = &mut pool[ram_cursor * rec_bytes..(ram_cursor + 1) * rec_bytes];
                    pack_exl3_routed_expert(&ckpt, l, e, &expert_layout, dst)?;
                    expert_locs[global_e] = ExpertLoc::Ram(ram_cursor as u32);
                    ram_cursor += 1;
                }
            }
        }

        Ok(Qwen4Exl3Weights {
            cfg: cfg.clone(),
            expert_layout,
            layers,
            final_hc,
            embed_tokens_cpu,
            lm_head,
            vram_expert_pool,
            vram_hot_count,
            ram_expert_pool,
            ram_cold_count,
            expert_locs,
        })
    }

    #[inline]
    pub fn vram_expert_ptr(&self, vram_slot: u32) -> u64 {
        let rb = self.expert_layout.total_bytes;
        self.vram_expert_pool.as_ref().expect("vram_expert_pool").ptr()
            + ((vram_slot as usize) * rb) as u64
    }

    #[inline]
    pub fn ram_expert_slice(&self, ram_slot: u32) -> &[u8] {
        let rb = self.expert_layout.total_bytes;
        let pool = self.ram_expert_pool.as_ref().expect("ram_expert_pool").as_slice();
        let start = (ram_slot as usize) * rb;
        &pool[start..start + rb]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_exl3_expert_layout_matches_783kib() {
        let cfg_path = Path::new("/home/ilyaas/models/Qwen4-35B-A3B-EXL3-v3-12GB/config.json");
        if !cfg_path.exists() {
            return;
        }
        assert_eq!(
            Qwen4WeightsFormat::detect("/home/ilyaas/models/Qwen4-35B-A3B-EXL3-v3-12GB"),
            Qwen4WeightsFormat::Exl3
        );
        let cfg = Qwen4Config::load("/home/ilyaas/models/Qwen4-35B-A3B-EXL3-v3-12GB").unwrap();
        let lay = Qwen4Exl3ExpertLayout::for_config(&cfg);
        assert_eq!(lay.total_bytes, 801_792); // exact 783 KiB!
        // Total 40 * 256 experts = 8,210,350,080 B = 7.6465 GiB!
        assert_eq!(40usize * 256 * lay.total_bytes, 8_210_350_080);
    }
}
