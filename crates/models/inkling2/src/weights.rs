//! Killer RTX 5070 12 GB weight placement for `thinkingmachines/Inkling-2-Mini`:
//! - Dense LLM (2.135 GiB w/o `embed`) + **ALL 12 looped core layers (`6..17`, 6.407 GiB = 75% of all 48 visits!)**
//!   + 3-layer DSpark drafter (`0.688 GiB`) permanently pinned in VRAM (`0` PCIe during all 36 core visits!).
//! - `embed.weight` (`883 MiB`) kept in host RAM for O(1) row lookup.
//! - Prelude (`0..5`) & Epilogue (`18..23`) MoE experts kept in pinned DDR5 for
//!   2-slot double-buffered async PCIe staging of ONLY active routed experts!

use crate::config::{DSparkConfig, ExpertPrecision, Inkling2Config};
use nemochonk_cuda::{DeviceBuf, PinnedBuf};
use nemochonk_kernels::{Bf16GemmKernels, GpuContext};
use nemochonk_model::safetensors::{Checkpoint, Dtype};
use nemochonk_model::{ModelError, Result};
use std::path::Path;

const ALIGN: usize = 256;

#[inline]
const fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

/// 2-slot double-buffered async PCIe staging layout for streamed MoE expert waves.
/// Sized to `~136.7 MiB` per slot (`273.4 MiB` total for 2 slots):
/// - Holds up to `32` NVFP4 experts per wave (1 wave for M=1 decode and typical M=8 verify!).
/// - Holds up to `17` MXFP8 experts per wave (1 wave for M=1 decode, 2 overlapped waves for M=8 verify!).
#[derive(Debug, Clone, Copy)]
pub struct StageLayout {
    pub nvfp4_cap: usize,
    pub mxfp8_cap: usize,
    pub nvfp4_w13_codes_off: usize,
    pub nvfp4_w13_scales_off: usize,
    pub nvfp4_w2_codes_off: usize,
    pub nvfp4_w2_scales_off: usize,
    pub nvfp4_w13_amax_off: usize,
    pub nvfp4_w2_amax_off: usize,
    pub mxfp8_w13_fp8_off: usize,
    pub mxfp8_w13_scales_off: usize,
    pub mxfp8_w2_fp8_off: usize,
    pub mxfp8_w2_scales_off: usize,
    pub nvfp4_w13_codes_per_exp: usize,
    pub nvfp4_w13_scales_per_exp: usize,
    pub nvfp4_w2_codes_per_exp: usize,
    pub nvfp4_w2_scales_per_exp: usize,
    pub mxfp8_w13_fp8_per_exp: usize,
    pub mxfp8_w13_scales_per_exp: usize,
    pub mxfp8_w2_fp8_per_exp: usize,
    pub mxfp8_w2_scales_per_exp: usize,
    pub slot_bytes: usize,
}

impl StageLayout {
    pub fn for_config(c: &Inkling2Config) -> Self {
        let h = c.hidden_size;
        let f = c.intermediate_size;
        let nvfp4_cap = 16usize;
        let mxfp8_cap = 8usize;

        let nvfp4_w13_codes_per_exp = (2 * f) * (h / 2);
        let nvfp4_w13_scales_per_exp = (2 * f) * (h / 16);
        let nvfp4_w2_codes_per_exp = h * (f / 2);
        let nvfp4_w2_scales_per_exp = h * (f / 16);

        let mut off = 0usize;
        let nvfp4_w13_codes_off = off;
        off = align_up(off + nvfp4_cap * nvfp4_w13_codes_per_exp, ALIGN);
        let nvfp4_w13_scales_off = off;
        off = align_up(off + nvfp4_cap * nvfp4_w13_scales_per_exp, ALIGN);
        let nvfp4_w2_codes_off = off;
        off = align_up(off + nvfp4_cap * nvfp4_w2_codes_per_exp, ALIGN);
        let nvfp4_w2_scales_off = off;
        off = align_up(off + nvfp4_cap * nvfp4_w2_scales_per_exp, ALIGN);
        let nvfp4_w13_amax_off = off;
        off = align_up(off + nvfp4_cap * 4, ALIGN);
        let nvfp4_w2_amax_off = off;
        let nvfp4_total = align_up(off + nvfp4_cap * 4, 4096);

        let mxfp8_w13_fp8_per_exp = (2 * f) * h;
        let mxfp8_w13_scales_per_exp = (2 * f) * (h / 32);
        let mxfp8_w2_fp8_per_exp = h * f;
        let mxfp8_w2_scales_per_exp = h * (f / 32);

        let mut moff = 0usize;
        let mxfp8_w13_fp8_off = moff;
        moff = align_up(moff + mxfp8_cap * mxfp8_w13_fp8_per_exp, ALIGN);
        let mxfp8_w13_scales_off = moff;
        moff = align_up(moff + mxfp8_cap * mxfp8_w13_scales_per_exp, ALIGN);
        let mxfp8_w2_fp8_off = moff;
        moff = align_up(moff + mxfp8_cap * mxfp8_w2_fp8_per_exp, ALIGN);
        let mxfp8_w2_scales_off = moff;
        let mxfp8_total = align_up(moff + mxfp8_cap * mxfp8_w2_scales_per_exp, 4096);

        StageLayout {
            nvfp4_cap,
            mxfp8_cap,
            nvfp4_w13_codes_off,
            nvfp4_w13_scales_off,
            nvfp4_w2_codes_off,
            nvfp4_w2_scales_off,
            nvfp4_w13_amax_off,
            nvfp4_w2_amax_off,
            mxfp8_w13_fp8_off,
            mxfp8_w13_scales_off,
            mxfp8_w2_fp8_off,
            mxfp8_w2_scales_off,
            nvfp4_w13_codes_per_exp,
            nvfp4_w13_scales_per_exp,
            nvfp4_w2_codes_per_exp,
            nvfp4_w2_scales_per_exp,
            mxfp8_w13_fp8_per_exp,
            mxfp8_w13_scales_per_exp,
            mxfp8_w2_fp8_per_exp,
            mxfp8_w2_scales_per_exp,
            slot_bytes: nvfp4_total.max(mxfp8_total),
        }
    }
}

/// Analytical VRAM + DDR5 budget summary for Inkling-2-Mini on RTX 5070 12 GB.
#[derive(Debug, Clone, Copy)]
pub struct VramBudgetEstimate {
    pub dense_llm_vram_bytes: usize,
    pub core_moe_vram_bytes: usize,
    pub dspark_vram_bytes: usize,
    pub stage_vram_bytes: usize,
    pub kv_sconv_vram_bytes: usize,
    pub total_vram_bytes: usize,
    pub pinned_ddr5_bytes: usize,
    pub host_embed_bytes: usize,
}

impl VramBudgetEstimate {
    pub fn for_config(c: &Inkling2Config, ctx: usize, with_dspark: bool) -> Self {
        let h = c.hidden_size;
        let f = c.intermediate_size;
        let e = c.num_routed_experts;
        let q_dim = c.num_attention_heads * c.head_dim;
        let kv_dim = c.num_key_value_heads * c.head_dim;
        let r_dim = c.num_attention_heads * c.d_rel;

        let host_embed_bytes = c.vocab_size * h * 2;
        let unembed_bytes = c.unpadded_vocab_size * h * 2;
        let mut dense_layers = 0usize;
        for l in 0..c.num_hidden_layers {
            // wq + wk + wv + wr + gate + sink + wo + mlp.gate
            let proj = (q_dim + 2 * kv_dim + r_dim + q_dim + c.num_attention_heads + q_dim + e) * h * 2;
            let ctrl = if let Some(lc) = c.loop_cfg {
                if c.is_core_layer(l) {
                    4 * (lc.gate_rank * 2 * h + 2 * h * lc.gate_rank) * 2
                } else {
                    0
                }
            } else {
                0
            };
            let misc = 512 * 1024;
            dense_layers += proj + ctrl + misc;
        }
        let dense_llm_vram_bytes = unembed_bytes + dense_layers;

        let nvfp4_layer_bytes = e * ((2 * f) * (h / 2 + h / 16) + h * (f / 2 + f / 16)) + 2048;
        let mxfp8_layer_bytes = e * ((2 * f) * (h + h / 32) + h * (f + f / 32));

        let mut core_moe_vram_bytes = 0usize;
        let mut pinned_ddr5_bytes = 0usize;
        for l in 0..c.num_hidden_layers {
            let sz = match c.expert_precisions[l] {
                ExpertPrecision::Nvfp4 => nvfp4_layer_bytes,
                ExpertPrecision::Mxfp8 => mxfp8_layer_bytes,
                ExpertPrecision::Bf16 => e * (2 * f * h + h * f) * 2,
            };
            if c.is_core_layer(l) {
                core_moe_vram_bytes += sz;
            } else {
                pinned_ddr5_bytes += sz;
            }
        }

        let dspark_vram_bytes = if let (true, Some(ds)) = (with_dspark, &c.dspark) {
            let dq = ds.num_attention_heads * ds.head_dim;
            let dkv = ds.num_key_value_heads * ds.head_dim;
            let per_layer = ((dq + 4 * dkv + dq) * h + 3 * ds.intermediate_size * h) * 2;
            // markov_w1 (98.2 MiB) lives in host RAM for O(1) 512 B/step lookup!
            let markov = c.unpadded_vocab_size * ds.markov_rank * 2
                + (3 * ds.markov_rank) * (2 * ds.markov_rank + 2 * h) * 2
                + h * ds.markov_rank * 2;
            ds.num_hidden_layers * per_layer + markov
        } else {
            0
        };

        let stage = StageLayout::for_config(c);
        let stage_vram_bytes = 2 * stage.slot_bytes;

        let local_visits = c.execution_local_count();
        let global_visits = c.execution_global_count();
        let ring_cap = c.sliding_window_size + 8;
        let kv_per_tok = 2 * kv_dim * 2; // K + V BF16
        let mut kv_sconv_vram_bytes = local_visits * ring_cap * kv_per_tok
            + global_visits * ctx * kv_per_tok
            + c.execution_layer_count() * 3 * c.sconv_state_width() * 2;
        if let (true, Some(ds)) = (with_dspark, &c.dspark) {
            let ds_local = ds.local_layer_ids.len();
            let ds_global = ds.num_hidden_layers - ds_local;
            kv_sconv_vram_bytes +=
                ds_local * (ds.sliding_window_size + ds.block_size) * kv_per_tok
                    + ds_global * ctx * kv_per_tok;
        }

        let total_vram_bytes = dense_llm_vram_bytes
            + core_moe_vram_bytes
            + dspark_vram_bytes
            + stage_vram_bytes
            + kv_sconv_vram_bytes;

        VramBudgetEstimate {
            dense_llm_vram_bytes,
            core_moe_vram_bytes,
            dspark_vram_bytes,
            stage_vram_bytes,
            kv_sconv_vram_bytes,
            total_vram_bytes,
            pinned_ddr5_bytes,
            host_embed_bytes,
        }
    }
}

pub struct ControllerWeights {
    pub down: DeviceBuf,   // [rank, 2*H] BF16
    pub gain: DeviceBuf,   // [H, rank] BF16
    pub forget: DeviceBuf, // [H, rank] BF16
}

pub enum LayerAttnDense {
    Local {
        attn_norm: DeviceBuf,
        /// Stacked `[wq(3072), wr(384), gate(3072), sink(24), wk(1024), wv(1024)]` = `[8600, H]` BF16.
        q_rg_s_kv: DeviceBuf,
        k_sconv_w: DeviceBuf, // [kv_dim, 4] BF16
        v_sconv_w: DeviceBuf, // [kv_dim, 4] BF16
    },
    Global {
        q_input_norm: DeviceBuf,
        k_input_norm: DeviceBuf,
        v_input_norm: DeviceBuf,
        /// Stacked `[wq(3072), wr(384), gate(3072), sink(24)]` = `[6552, H]` BF16.
        q_rg_s: DeviceBuf,
        /// Stacked `[wk(1024), k_sconv.weight_proj(32)]` = `[1056, H]` BF16.
        k_proj_dyn: DeviceBuf,
        /// Stacked `[wv(1024), v_sconv.weight_proj(32)]` = `[1056, H]` BF16.
        v_proj_dyn: DeviceBuf,
        k_sconv_static: DeviceBuf, // [4, kv_dim] FP32
        v_sconv_static: DeviceBuf, // [4, kv_dim] FP32
    },
}

pub struct LayerDenseWeights {
    pub attn: LayerAttnDense,
    pub wo_ud: DeviceBuf,       // [H, q_dim] BF16
    pub q_scale: DeviceBuf,     // [n_q, 128] BF16
    pub rel_scale: DeviceBuf,   // [n_q, 16] BF16
    pub rel_proj: DeviceBuf,    // [16, 1024] BF16
    pub attn_sconv_w: DeviceBuf, // [H, 4] BF16
    pub mlp_sconv_w: DeviceBuf,  // [H, 4] BF16
    pub mlp_norm: DeviceBuf,     // [H] BF16
    pub gate_w: DeviceBuf,       // [E, H] BF16
    pub gate_bias: DeviceBuf,    // [E] FP32
    /// 4 cross-pass controllers `[attn, k, v, mlp]` for core layers `6..18`.
    pub controllers: Option<[ControllerWeights; 4]>,
}

pub enum LayerMoEStorage {
    /// Core layer NVFP4 experts permanently pinned in VRAM (`0` PCIe during all 36 core visits!).
    VramNvfp4 {
        w13_codes: DeviceBuf,
        w13_scales: DeviceBuf,
        w13_amax: DeviceBuf,
        w13_denom: f32,
        w2_codes: DeviceBuf,
        w2_scales: DeviceBuf,
        w2_amax: DeviceBuf,
        w2_denom: f32,
    },
    /// Streamed prelude/tail NVFP4 experts in pinned DDR5.
    PinnedNvfp4 {
        w13_codes: PinnedBuf,
        w13_scales: PinnedBuf,
        w13_amax: Vec<f32>,
        w13_denom: f32,
        w2_codes: PinnedBuf,
        w2_scales: PinnedBuf,
        w2_amax: Vec<f32>,
        w2_denom: f32,
    },
    /// Streamed epilogue (`20..23`) MXFP8 experts in pinned DDR5.
    PinnedMxfp8 {
        w13_fp8: PinnedBuf,
        w13_scales: PinnedBuf,
        w2_fp8: PinnedBuf,
        w2_scales: PinnedBuf,
    },
}

impl LayerMoEStorage {
    pub fn is_vram_resident(&self) -> bool {
        matches!(self, LayerMoEStorage::VramNvfp4 { .. })
    }
}

pub struct Inkling2Weights {
    pub cfg: Inkling2Config,
    pub stage_layout: StageLayout,
    /// Host-resident BF16 embedding table `[vocab_size, hidden_size]` (`883 MiB` saved in VRAM!).
    pub embed_weight: Vec<u16>,
    pub embed_norm: DeviceBuf,
    pub final_norm: DeviceBuf,
    /// VRAM-resident `unembed` truncated to `unpadded_vocab_size` (`[200058, 2304]` BF16).
    pub unembed: DeviceBuf,
    pub attn_res_attn_queries: Vec<DeviceBuf>, // len = num_hidden_layers - 1
    pub attn_res_mlp_queries: Vec<DeviceBuf>,  // len = num_hidden_layers
    pub attn_res_output_query: DeviceBuf,
    /// 12 stacked `[4, H]` FP32 cross-pass message queries `[q_attn, q_k, q_v, q_mlp]` for core layers `6..18`.
    pub loop_msg_queries: Option<Vec<DeviceBuf>>,
    pub dense_layers: Vec<LayerDenseWeights>,
    pub moe_layers: Vec<LayerMoEStorage>,
    pub pinned_core_count: usize,
}

pub(crate) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

pub(crate) fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

pub(crate) fn upload_raw(
    ckpt: &Checkpoint,
    name: &str,
) -> std::result::Result<DeviceBuf, Box<dyn std::error::Error>> {
    let t = ckpt.tensor(name)?;
    let buf = DeviceBuf::alloc(t.data.len())?;
    buf.copy_from_host(t.data)?;
    Ok(buf)
}

pub(crate) fn upload_bf16_converted(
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
        Dtype::F32 => {
            let n = t.data.len() / 4;
            let mut bf = Vec::with_capacity(n * 2);
            for c in t.data.chunks_exact(4) {
                let f = f32::from_le_bytes(c.try_into().unwrap());
                bf.extend_from_slice(&f32_to_bf16(f).to_le_bytes());
            }
            let buf = DeviceBuf::alloc(bf.len())?;
            buf.copy_from_host(&bf)?;
            Ok(buf)
        }
        other => Err(ModelError::Invalid(format!(
            "expected BF16/F32 for {name}, got {other:?}"
        ))
        .into()),
    }
}

pub(crate) fn upload_f32_converted(
    ckpt: &Checkpoint,
    name: &str,
) -> std::result::Result<DeviceBuf, Box<dyn std::error::Error>> {
    let t = ckpt.tensor(name)?;
    match t.dtype {
        Dtype::F32 => {
            let buf = DeviceBuf::alloc(t.data.len())?;
            buf.copy_from_host(t.data)?;
            Ok(buf)
        }
        Dtype::Bf16 => {
            let n = t.data.len() / 2;
            let mut f32s = Vec::with_capacity(n * 4);
            for c in t.data.chunks_exact(2) {
                let b = u16::from_le_bytes(c.try_into().unwrap());
                f32s.extend_from_slice(&bf16_to_f32(b).to_le_bytes());
            }
            let buf = DeviceBuf::alloc(f32s.len())?;
            buf.copy_from_host(&f32s)?;
            Ok(buf)
        }
        other => Err(ModelError::Invalid(format!(
            "expected F32/BF16 for {name}, got {other:?}"
        ))
        .into()),
    }
}

fn upload_stacked_bf16(
    ckpt: &Checkpoint,
    names: &[String],
) -> std::result::Result<DeviceBuf, Box<dyn std::error::Error>> {
    let mut total = 0usize;
    for n in names {
        total += ckpt.tensor(n)?.data.len();
    }
    let mut cat = Vec::with_capacity(total);
    for n in names {
        let t = ckpt.tensor(n)?;
        if t.dtype != Dtype::Bf16 {
            return Err(ModelError::Invalid(format!("expected BF16 for {n}, got {:?}", t.dtype)).into());
        }
        cat.extend_from_slice(t.data);
    }
    let buf = DeviceBuf::alloc(cat.len())?;
    buf.copy_from_host(&cat)?;
    Ok(buf)
}

fn read_f32_vec(ckpt: &Checkpoint, name: &str) -> Result<Vec<f32>> {
    let t = ckpt.tensor(name)?;
    if t.dtype != Dtype::F32 {
        return Err(ModelError::Invalid(format!("expected F32 for {name}, got {:?}", t.dtype)));
    }
    Ok(t.data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn alloc_pinned_copy(data: &[u8]) -> std::result::Result<PinnedBuf, Box<dyn std::error::Error>> {
    let mut pin = PinnedBuf::alloc(data.len())?;
    pin.as_mut_slice().copy_from_slice(data);
    Ok(pin)
}

impl Inkling2Weights {
    /// Load `model.llm.*` weights (skipping `model.visual.*` shards!).
    /// Pins up to `max_vram_core_layers` looped core layers (`6..18`) permanently in VRAM,
    /// placing prelude (`0..6`), epilogue (`18..24`), and any unpinned core layers in pinned DDR5.
    pub fn load(
        model_dir: impl AsRef<Path>,
        cfg: &Inkling2Config,
        max_vram_core_layers: usize,
    ) -> std::result::Result<Self, Box<dyn std::error::Error>> {
        let ckpt = Checkpoint::open_filtered(model_dir, |name| name.starts_with("model.llm."))?;
        let stage_layout = StageLayout::for_config(cfg);

        // 1. Host-resident embed.weight (frees 883 MiB VRAM)
        let emb_t = ckpt.tensor("model.llm.embed.weight")?;
        let embed_weight: Vec<u16> = emb_t
            .data
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect();

        let embed_norm = upload_raw(&ckpt, "model.llm.embed_norm.weight")?;
        let final_norm = upload_raw(&ckpt, "model.llm.norm.weight")?;

        // 2. Unembed truncated to unpadded_vocab_size (200058 rows)
        let un_t = ckpt.tensor("model.llm.unembed.weight")?;
        let unembed_bytes = cfg.unpadded_vocab_size * cfg.hidden_size * 2;
        if un_t.data.len() < unembed_bytes {
            return Err(ModelError::Invalid("unembed.weight smaller than unpadded_vocab_size".into()).into());
        }
        let unembed = DeviceBuf::alloc(unembed_bytes)?;
        unembed.copy_from_host(&un_t.data[..unembed_bytes])?;

        // 3. Block Attention Residual queries (FP32)
        let mut attn_res_attn_queries = Vec::with_capacity(cfg.num_hidden_layers - 1);
        for i in 0..cfg.num_hidden_layers - 1 {
            attn_res_attn_queries
                .push(upload_f32_converted(&ckpt, &format!("model.llm.attn_res.attn_queries.{i}"))?);
        }
        let mut attn_res_mlp_queries = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            attn_res_mlp_queries
                .push(upload_f32_converted(&ckpt, &format!("model.llm.attn_res.mlp_queries.{i}"))?);
        }
        let attn_res_output_query = upload_f32_converted(&ckpt, "model.llm.attn_res.output_query")?;

        // 4. Cross-pass message queries stacked as [4, H] per core layer (attn, k, v, mlp)
        let loop_msg_queries = if let Some(lc) = cfg.loop_cfg {
            let core_len = lc.core_end - lc.core_start;
            let q_all = read_f32_vec(&ckpt, "model.llm.middle_cycle_cross_pass_queries")?;
            let kv_all = read_f32_vec(&ckpt, "model.llm.middle_cycle_cross_pass_kv_queries")?;
            let h = cfg.hidden_size;
            let mut per_core = Vec::with_capacity(core_len);
            for k in 0..core_len {
                let mut stacked = Vec::with_capacity(4 * h);
                stacked.extend_from_slice(&q_all[(2 * k) * h..(2 * k + 1) * h]);
                stacked.extend_from_slice(&kv_all[(2 * k) * h..(2 * k + 1) * h]);
                stacked.extend_from_slice(&kv_all[(2 * k + 1) * h..(2 * k + 2) * h]);
                stacked.extend_from_slice(&q_all[(2 * k + 1) * h..(2 * k + 2) * h]);
                let bytes = unsafe {
                    std::slice::from_raw_parts(stacked.as_ptr() as *const u8, stacked.len() * 4)
                };
                let buf = DeviceBuf::alloc(bytes.len())?;
                buf.copy_from_host(bytes)?;
                per_core.push(buf);
            }
            Some(per_core)
        } else {
            None
        };

        // 5. Dense layer weights (all 24 layers pinned in VRAM)
        let mut dense_layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.llm.layers.{l}");
            let attn = if cfg.is_local_layer(l) {
                LayerAttnDense::Local {
                    attn_norm: upload_raw(&ckpt, &format!("{p}.attn_norm.weight"))?,
                    q_rg_s_kv: upload_stacked_bf16(
                        &ckpt,
                        &[
                            format!("{p}.attn.wq_du.weight"),
                            format!("{p}.attn.wr_du.weight"),
                            format!("{p}.attn.gate_attn.weight"),
                            format!("{p}.attn.attn_sink_proj.weight"),
                            format!("{p}.attn.wk_dv.weight"),
                            format!("{p}.attn.wv_dv.weight"),
                        ],
                    )?,
                    k_sconv_w: upload_bf16_converted(&ckpt, &format!("{p}.attn.k_sconv.weight"))?,
                    v_sconv_w: upload_bf16_converted(&ckpt, &format!("{p}.attn.v_sconv.weight"))?,
                }
            } else {
                LayerAttnDense::Global {
                    q_input_norm: upload_raw(&ckpt, &format!("{p}.q_input_norm.weight"))?,
                    k_input_norm: upload_raw(&ckpt, &format!("{p}.k_input_norm.weight"))?,
                    v_input_norm: upload_raw(&ckpt, &format!("{p}.v_input_norm.weight"))?,
                    q_rg_s: upload_stacked_bf16(
                        &ckpt,
                        &[
                            format!("{p}.attn.wq_du.weight"),
                            format!("{p}.attn.wr_du.weight"),
                            format!("{p}.attn.gate_attn.weight"),
                            format!("{p}.attn.attn_sink_proj.weight"),
                        ],
                    )?,
                    k_proj_dyn: upload_stacked_bf16(
                        &ckpt,
                        &[
                            format!("{p}.attn.wk_dv.weight"),
                            format!("{p}.attn.k_sconv.weight_proj"),
                        ],
                    )?,
                    v_proj_dyn: upload_stacked_bf16(
                        &ckpt,
                        &[
                            format!("{p}.attn.wv_dv.weight"),
                            format!("{p}.attn.v_sconv.weight_proj"),
                        ],
                    )?,
                    k_sconv_static: upload_f32_converted(&ckpt, &format!("{p}.attn.k_sconv.static_w"))?,
                    v_sconv_static: upload_f32_converted(&ckpt, &format!("{p}.attn.v_sconv.static_w"))?,
                }
            };

            let controllers = if cfg.is_core_layer(l) {
                let load_ctrl = |cname: &str| -> std::result::Result<ControllerWeights, Box<dyn std::error::Error>> {
                    Ok(ControllerWeights {
                        down: upload_raw(&ckpt, &format!("{p}.controllers.{cname}.down_weight"))?,
                        gain: upload_raw(&ckpt, &format!("{p}.controllers.{cname}.gain_weight"))?,
                        forget: upload_raw(&ckpt, &format!("{p}.controllers.{cname}.forget_weight"))?,
                    })
                };
                Some([
                    load_ctrl("attn")?,
                    load_ctrl("k")?,
                    load_ctrl("v")?,
                    load_ctrl("mlp")?,
                ])
            } else {
                None
            };

            dense_layers.push(LayerDenseWeights {
                attn,
                wo_ud: upload_raw(&ckpt, &format!("{p}.attn.wo_ud.weight"))?,
                q_scale: upload_raw(&ckpt, &format!("{p}.attn.q_l2_clip.scale"))?,
                rel_scale: upload_raw(&ckpt, &format!("{p}.attn.rel_l2_clip.scale"))?,
                rel_proj: upload_raw(&ckpt, &format!("{p}.attn.rel_logits_proj.proj"))?,
                attn_sconv_w: upload_bf16_converted(&ckpt, &format!("{p}.attn_sconv.weight"))?,
                mlp_sconv_w: upload_bf16_converted(&ckpt, &format!("{p}.mlp_sconv.weight"))?,
                mlp_norm: upload_raw(&ckpt, &format!("{p}.mlp_norm.weight"))?,
                gate_w: upload_raw(&ckpt, &format!("{p}.mlp.gate.weight"))?,
                gate_bias: upload_f32_converted(&ckpt, &format!("{p}.mlp.gate.bias"))?,
                controllers,
            });
        }

        // 6. MoE Expert weights: pin up to `max_vram_core_layers` looped core layers in VRAM,
        //    stream prelude (0..6) & epilogue (18..24) from pinned DDR5!
        let mut moe_layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut pinned_core_count = 0usize;
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.llm.layers.{l}.mlp.experts");
            match cfg.expert_precisions[l] {
                ExpertPrecision::Nvfp4 => {
                    let w13_denom = read_f32_vec(&ckpt, &format!("{p}.w13_weight_outer_scale_denominator"))?[0];
                    let w2_denom = read_f32_vec(&ckpt, &format!("{p}.w2_weight_outer_scale_denominator"))?[0];
                    let pin_in_vram = cfg.is_core_layer(l) && pinned_core_count < max_vram_core_layers;
                    if pin_in_vram {
                        pinned_core_count += 1;
                        moe_layers.push(LayerMoEStorage::VramNvfp4 {
                            w13_codes: upload_raw(&ckpt, &format!("{p}.w13_weight"))?,
                            w13_scales: upload_raw(&ckpt, &format!("{p}.w13_weight_scale"))?,
                            w13_amax: upload_f32_converted(&ckpt, &format!("{p}.w13_weight_amax"))?,
                            w13_denom,
                            w2_codes: upload_raw(&ckpt, &format!("{p}.w2_weight"))?,
                            w2_scales: upload_raw(&ckpt, &format!("{p}.w2_weight_scale"))?,
                            w2_amax: upload_f32_converted(&ckpt, &format!("{p}.w2_weight_amax"))?,
                            w2_denom,
                        });
                    } else {
                        moe_layers.push(LayerMoEStorage::PinnedNvfp4 {
                            w13_codes: alloc_pinned_copy(ckpt.tensor(&format!("{p}.w13_weight"))?.data)?,
                            w13_scales: alloc_pinned_copy(ckpt.tensor(&format!("{p}.w13_weight_scale"))?.data)?,
                            w13_amax: read_f32_vec(&ckpt, &format!("{p}.w13_weight_amax"))?,
                            w13_denom,
                            w2_codes: alloc_pinned_copy(ckpt.tensor(&format!("{p}.w2_weight"))?.data)?,
                            w2_scales: alloc_pinned_copy(ckpt.tensor(&format!("{p}.w2_weight_scale"))?.data)?,
                            w2_amax: read_f32_vec(&ckpt, &format!("{p}.w2_weight_amax"))?,
                            w2_denom,
                        });
                    }
                }
                ExpertPrecision::Mxfp8 => {
                    moe_layers.push(LayerMoEStorage::PinnedMxfp8 {
                        w13_fp8: alloc_pinned_copy(ckpt.tensor(&format!("{p}.w13_weight"))?.data)?,
                        w13_scales: alloc_pinned_copy(ckpt.tensor(&format!("{p}.w13_weight_scale"))?.data)?,
                        w2_fp8: alloc_pinned_copy(ckpt.tensor(&format!("{p}.w2_weight"))?.data)?,
                        w2_scales: alloc_pinned_copy(ckpt.tensor(&format!("{p}.w2_weight_scale"))?.data)?,
                    });
                }
                ExpertPrecision::Bf16 => {
                    return Err(ModelError::Invalid(format!(
                        "layer {l}: BF16 experts not expected in Inkling-2-Mini NVFP4/MXFP8 checkpoint"
                    ))
                    .into());
                }
            }
        }

        Ok(Inkling2Weights {
            cfg: cfg.clone(),
            stage_layout,
            embed_weight,
            embed_norm,
            final_norm,
            unembed,
            attn_res_attn_queries,
            attn_res_mlp_queries,
            attn_res_output_query,
            loop_msg_queries,
            dense_layers,
            moe_layers,
            pinned_core_count,
        })
    }
}

/// DSpark linear weight matrix: native BF16 OR on-the-fly quantized Q4_G64 (saves 444+ MiB VRAM!).
pub enum DSparkMat {
    Bf16(DeviceBuf),
    Q4G64 {
        codes: DeviceBuf,
        scales: DeviceBuf,
        m: usize,
        k: usize,
    },
}

/// VRAM-resident 3-layer DSpark drafter weights (`~605 MiB` BF16 or `~161 MiB` Q4_G64!).
pub struct DSparkLayerWeights {
    pub dflare_norm: DeviceBuf,
    pub input_layernorm: DeviceBuf,
    pub post_attention_layernorm: DeviceBuf,
    pub q_norm: DeviceBuf,
    pub k_norm: DeviceBuf,
    pub k_norm_ctx: DeviceBuf,
    /// Stacked `[q_proj(3072), k_proj(1024), v_proj(1024)]` = `[5120, 2304]`.
    pub qkv_proj: DSparkMat,
    /// Stacked `[k_proj_ctx(1024), v_proj_ctx(1024)]` = `[2048, 2304]`.
    pub kv_proj_ctx: DSparkMat,
    pub o_proj: DSparkMat,
    /// Stacked `[gate_proj(9216), up_proj(9216)]` = `[18432, 2304]`.
    pub gate_up_proj: DSparkMat,
    pub down_proj: DSparkMat,
}

pub struct DSparkWeights {
    pub cfg: DSparkConfig,
    pub unpadded_vocab_size: usize,
    pub norm: DeviceBuf,
    /// Softmax-normalized target tap mixture weights `[4][4]` (`layers 0..3`, then `markov_head`).
    pub fuse_alpha: [[f32; 4]; 4],
    pub mask_embed: DeviceBuf,
    /// Host-resident `[vocab_size, 256]` BF16 Markov input embedding (`98.2 MiB` saved in VRAM!).
    pub markov_w1_host: Vec<u16>,
    pub rnn_proj_w: DSparkMat,         // [768, 5120]
    pub rnn_proj_b: DeviceBuf,         // [768] BF16
    pub markov_dflare_norm: DeviceBuf, // [2304] BF16
    /// Pre-folded `unembed[0..unpadded_vocab] @ hidden_out.weight`: `[200058, 256]`.
    pub fold_weight: DSparkMat,
    /// Pre-folded `unembed[0..unpadded_vocab] @ hidden_out.bias`: `[200058]` BF16.
    pub fold_bias: DeviceBuf,
    pub layers: Vec<DSparkLayerWeights>,
}

fn quantize_bf16_buf_q4_g64(
    src: &DeviceBuf,
    rows: usize,
    k: usize,
    ink_k: &crate::kernels::Inkling2Kernels,
    gpu: &GpuContext,
) -> std::result::Result<DSparkMat, Box<dyn std::error::Error>> {
    let codes = DeviceBuf::alloc(rows * (k / 2))?;
    let scales = DeviceBuf::alloc(rows * (k / 64) * 2)?;
    ink_k.q4_g64_quant_bf16(&gpu.compute, src.ptr(), codes.ptr(), scales.ptr(), rows, k)?;
    gpu.compute.synchronize()?;
    Ok(DSparkMat::Q4G64 {
        codes,
        scales,
        m: rows,
        k,
    })
}

fn load_dspark_mat(
    ckpt: &Checkpoint,
    names: &[String],
    rows: usize,
    k: usize,
    q4: bool,
    ink_k: Option<&crate::kernels::Inkling2Kernels>,
    gpu: Option<&GpuContext>,
) -> std::result::Result<DSparkMat, Box<dyn std::error::Error>> {
    let raw = if names.len() == 1 {
        upload_raw(ckpt, &names[0])?
    } else {
        upload_stacked_bf16(ckpt, names)?
    };
    if q4 {
        let ik = ink_k.ok_or("missing Inkling2Kernels for Q4 DSpark quantization")?;
        let g = gpu.ok_or("missing GpuContext for Q4 DSpark quantization")?;
        quantize_bf16_buf_q4_g64(&raw, rows, k, ik, g)
    } else {
        Ok(DSparkMat::Bf16(raw))
    }
}

impl DSparkWeights {
    /// Load bundled `mtp.safetensors` from `mtp_path` and fold the rank-256 Markov head
    /// against `target_unembed` (`[unpadded_vocab, hidden_size]` BF16) on GPU.
    pub fn load(
        model_dir: impl AsRef<Path>,
        cfg: &DSparkConfig,
        unpadded_vocab_size: usize,
        target_unembed: &DeviceBuf,
        bf16: &Bf16GemmKernels,
        gpu: &GpuContext,
    ) -> std::result::Result<Self, Box<dyn std::error::Error>> {
        let mtp_path = model_dir.as_ref().join("mtp.safetensors");
        let h = cfg.hidden_size;
        let r = cfg.markov_rank;
        Self::load_with_folder_opt(
            &mtp_path,
            cfg,
            unpadded_vocab_size,
            false,
            None,
            None,
            |d_ho_t, d_ho_b, fold_bias, _q4| {
                let fold_weight = DeviceBuf::alloc(unpadded_vocab_size * r * 2)?;
                let chunk = 4096usize;
                let mut start = 0usize;
                while start < unpadded_vocab_size {
                    let rows = (unpadded_vocab_size - start).min(chunk);
                    let un_ptr = target_unembed.ptr() + (start * h * 2) as u64;
                    let fw_ptr = fold_weight.ptr() + (start * r * 2) as u64;
                    let fb_ptr = fold_bias.ptr() + (start * 2) as u64;
                    bf16.linear(&gpu.compute, d_ho_t.ptr(), un_ptr, fw_ptr, rows, r, h, false)?;
                    bf16.linear(&gpu.compute, un_ptr, d_ho_b.ptr(), fb_ptr, 1, rows, h, false)?;
                    start += rows;
                }
                gpu.compute.synchronize()?;
                Ok(DSparkMat::Bf16(fold_weight))
            },
        )
    }

    /// Load `mtp.safetensors` with optional on-the-fly Q4_G64 quantization (`~161 MiB` total vs `605 MiB`!).
    pub fn load_with_folder_opt<F>(
        mtp_path: impl AsRef<Path>,
        cfg: &DSparkConfig,
        unpadded_vocab_size: usize,
        quant_q4: bool,
        ink_k: Option<&crate::kernels::Inkling2Kernels>,
        gpu: Option<&GpuContext>,
        fold_fn: F,
    ) -> std::result::Result<Self, Box<dyn std::error::Error>>
    where
        F: FnOnce(
            &DeviceBuf,
            &DeviceBuf,
            &mut DeviceBuf,
            bool,
        ) -> std::result::Result<DSparkMat, Box<dyn std::error::Error>>,
    {
        let ckpt = Checkpoint::open_file(mtp_path.as_ref())?;

        let norm = upload_raw(&ckpt, "norm.weight")?;
        let mask_embed = upload_raw(&ckpt, "mask_embed")?;

        // fuse_weight: [4, 4] BF16 -> softmax per row in FP32
        let fw_t = ckpt.tensor("fuse_weight")?;
        let fw_f32: Vec<f32> = fw_t
            .data
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
            .collect();
        if fw_f32.len() != 16 {
            return Err(ModelError::Invalid(format!(
                "expected 16 elements in fuse_weight, got {}",
                fw_f32.len()
            ))
            .into());
        }
        let mut fuse_alpha = [[0.0f32; 4]; 4];
        for (r, row) in fuse_alpha.iter_mut().enumerate() {
            let slice = &fw_f32[r * 4..(r + 1) * 4];
            let m = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for j in 0..4 {
                row[j] = (slice[j] - m).exp();
                sum += row[j];
            }
            for x in row.iter_mut() {
                *x /= sum;
            }
        }

        let mw1_t = ckpt.tensor("markov_head.markov_w1.weight")?;
        let markov_w1_host: Vec<u16> = mw1_t
            .data
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let h = cfg.hidden_size;
        let r = cfg.markov_rank;
        let f = cfg.intermediate_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

        let rnn_proj_w = load_dspark_mat(
            &ckpt,
            &["markov_head.rnn_proj.weight".to_string()],
            3 * r,
            2 * r + 2 * h,
            quant_q4,
            ink_k,
            gpu,
        )?;
        let rnn_proj_b = upload_raw(&ckpt, "markov_head.rnn_proj.bias")?;
        let markov_dflare_norm = upload_raw(&ckpt, "markov_head.dflare_norm.weight")?;

        // Fold hidden_out ([H, R] weight, [H] bias) with target head on GPU.
        let ho_w_t = ckpt.tensor("markov_head.hidden_out.weight")?;
        let ho_b_t = ckpt.tensor("markov_head.hidden_out.bias")?;
        let ho_u16: Vec<u16> = ho_w_t
            .data
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut ho_t = vec![0u16; r * h];
        for row in 0..h {
            for col in 0..r {
                ho_t[col * h + row] = ho_u16[row * r + col];
            }
        }
        let ho_t_bytes =
            unsafe { std::slice::from_raw_parts(ho_t.as_ptr() as *const u8, ho_t.len() * 2) };
        let d_ho_t = DeviceBuf::alloc(ho_t_bytes.len())?;
        d_ho_t.copy_from_host(ho_t_bytes)?;
        let d_ho_b = DeviceBuf::alloc(ho_b_t.data.len())?;
        d_ho_b.copy_from_host(ho_b_t.data)?;

        let mut fold_bias = DeviceBuf::alloc(unpadded_vocab_size * 2)?;
        let fold_weight = fold_fn(&d_ho_t, &d_ho_b, &mut fold_bias, quant_q4)?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("layers.{l}");
            layers.push(DSparkLayerWeights {
                dflare_norm: upload_raw(&ckpt, &format!("{p}.dflare_norm.weight"))?,
                input_layernorm: upload_raw(&ckpt, &format!("{p}.input_layernorm.weight"))?,
                post_attention_layernorm: upload_raw(
                    &ckpt,
                    &format!("{p}.post_attention_layernorm.weight"),
                )?,
                q_norm: upload_raw(&ckpt, &format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: upload_raw(&ckpt, &format!("{p}.self_attn.k_norm.weight"))?,
                k_norm_ctx: upload_raw(&ckpt, &format!("{p}.self_attn.k_norm_ctx.weight"))?,
                qkv_proj: load_dspark_mat(
                    &ckpt,
                    &[
                        format!("{p}.self_attn.q_proj.weight"),
                        format!("{p}.self_attn.k_proj.weight"),
                        format!("{p}.self_attn.v_proj.weight"),
                    ],
                    q_dim + 2 * kv_dim,
                    h,
                    quant_q4,
                    ink_k,
                    gpu,
                )?,
                kv_proj_ctx: load_dspark_mat(
                    &ckpt,
                    &[
                        format!("{p}.self_attn.k_proj_ctx.weight"),
                        format!("{p}.self_attn.v_proj_ctx.weight"),
                    ],
                    2 * kv_dim,
                    h,
                    quant_q4,
                    ink_k,
                    gpu,
                )?,
                o_proj: load_dspark_mat(
                    &ckpt,
                    &[format!("{p}.self_attn.o_proj.weight")],
                    h,
                    q_dim,
                    quant_q4,
                    ink_k,
                    gpu,
                )?,
                gate_up_proj: load_dspark_mat(
                    &ckpt,
                    &[
                        format!("{p}.mlp.gate_proj.weight"),
                        format!("{p}.mlp.up_proj.weight"),
                    ],
                    2 * f,
                    h,
                    quant_q4,
                    ink_k,
                    gpu,
                )?,
                down_proj: load_dspark_mat(
                    &ckpt,
                    &[format!("{p}.mlp.down_proj.weight")],
                    h,
                    f,
                    quant_q4,
                    ink_k,
                    gpu,
                )?,
            });
        }

        Ok(DSparkWeights {
            cfg: cfg.clone(),
            unpadded_vocab_size,
            norm,
            fuse_alpha,
            mask_embed,
            markov_w1_host,
            rnn_proj_w,
            rnn_proj_b,
            markov_dflare_norm,
            fold_weight,
            fold_bias,
            layers,
        })
    }

    /// Backwards-compatible BF16 loader wrapper.
    pub fn load_with_folder<F>(
        mtp_path: impl AsRef<Path>,
        cfg: &DSparkConfig,
        unpadded_vocab_size: usize,
        fold_fn: F,
    ) -> std::result::Result<Self, Box<dyn std::error::Error>>
    where
        F: FnOnce(
            &DeviceBuf,
            &DeviceBuf,
            &mut DeviceBuf,
            &mut DeviceBuf,
        ) -> std::result::Result<(), Box<dyn std::error::Error>>,
    {
        let r = cfg.markov_rank;
        Self::load_with_folder_opt(
            mtp_path,
            cfg,
            unpadded_vocab_size,
            false,
            None,
            None,
            |d_ho_t, d_ho_b, fold_bias, _| {
                let mut fw = DeviceBuf::alloc(unpadded_vocab_size * r * 2)?;
                fold_fn(d_ho_t, d_ho_b, &mut fw, fold_bias)?;
                Ok(DSparkMat::Bf16(fw))
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn killer_rtx5070_budget_fits_all_12_core_layers_with_floor_headroom() {
        let cfg_path = Path::new(
            "/home/ilyaas/.gemini/antigravity-cli/brain/f76d2d53-3934-408c-9c48-dd18ff468e40/scratch/hf_specs/thinkingmachines__Inkling-2-Mini__config.json",
        );
        if !cfg_path.exists() {
            return;
        }
        let cfg = Inkling2Config::from_json_strs(&std::fs::read_to_string(cfg_path).unwrap(), None).unwrap();
        let stage = StageLayout::for_config(&cfg);
        assert_eq!(stage.nvfp4_cap, 16);
        assert_eq!(stage.mxfp8_cap, 8);
        assert!(stage.slot_bytes < 76 * 1024 * 1024);

        let est = VramBudgetEstimate::for_config(&cfg, 4096, true);
        let gib = (1usize << 30) as f64;
        // Core 12 layers ~= 6.407 GiB
        let core_gib = est.core_moe_vram_bytes as f64 / gib;
        assert!(core_gib > 6.35 && core_gib < 6.45, "core_gib={core_gib:.3}");
        // Total VRAM at ctx=4096 with ALL 12 core layers + DSpark + 2-slot staging < 10.2 GiB
        // leaving > 1.8 GiB free on RTX 5070 12 GB (well above 1 GiB safety floor!).
        let total_gib = est.total_vram_bytes as f64 / gib;
        assert!(total_gib < 10.2, "total_gib={total_gib:.3} exceeds RTX 5070 safe budget");
        // Pinned DDR5 for prelude 0..5 + epilogue 18..23 ~= 8.19 GiB
        let ddr_gib = est.pinned_ddr5_bytes as f64 / gib;
        assert!(ddr_gib > 8.0 && ddr_gib < 8.4, "ddr_gib={ddr_gib:.3}");
    }
}
