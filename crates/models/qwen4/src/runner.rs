//! Qwen4-35B-A3B-NVFP4 RTX 5070 (`sm_120a`) inference runner.
//!
//! Features:
//! - 30 Gated DeltaNet (GDN) layers with **sigmoid** output gate (`RecurrentSm120Kernels`)
//! - 10 Qwen Sparse Attention (QSA) layers with native **FP4-E4M3-blk16 KV cache**
//!   (`5,760 B/tok` = `0.703 GiB` @ 128K) + 4:1 compressed ReLU indexer (top-512 blocks)
//! - 4-stream Hyper-Connections (`hc_count=4, hc_lowrank=256`, grouped `1+w` RMSNorm)
//! - Layer-1 async `O_DIRECT`/`pread` NVMe PLE (`2 KiB/tok` launched BEFORE Layer 0!)
//! - 256E NVFP4 MoE top-8 with 2-tier VRAM hot + pinned DDR5 cold placement (`0` NVMe misses)
//!   + optional multi-core VEX-AVX2 CPU F-split (`nemochonk_store::nvfp4_cpu`)
//! - 1-layer BF16 MTP (`IndexShare`) speculative decoding with exact Shared-Gumbel coupling

use crate::config::{qwen4_token_ids, Qwen4Config, Qwen4LayerKind};
use crate::kernels::Qwen4Sm120Kernels;
use crate::ple::{AsyncPleReader, PleNgramState, PlePrefetchHandle};
use crate::weights::{ExpertLoc, Qwen4AttnWeights, Qwen4ExpertLayout, Qwen4HcWeights, Qwen4MoeDenseWeights, Qwen4QsaWeights, Qwen4Weights};
use nemochonk_cuda::{DeviceBuf, PinnedBuf};
use nemochonk_kernels::{
    AttnSm120Kernels, Bf16GemmKernels, GpuContext, RecurrentSm120Kernels, SampleKernels,
};
use nemochonk_runtime::{
    gumbel::{sample_shared_gumbel, SampleConfig},
    EResult, GenFinish, GenOptions, GeneratedToken, GenerationSummary, InferenceAffinity,
    ModelRunner,
};
use nemochonk_store::nvfp4_cpu::nvfp4_matmul_f32;
use nemochonk_tokenizer::{HfBpe, HfChatDialect, Tokenizer};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const PREFILL_CHUNK: usize = 128;
const QSA_DECODE_SPLITS: usize = 8;
const STAGE_EXPERT_SLOTS: usize = 32; // 32 * 1.6875 MiB = 54 MiB double-buffered PCIe staging
const MAX_VERIFY_ROWS: usize = 4;

/// Resolve Qwen4 `tokenizer.json`, checking root first and falling back to `tokenizer-compat/tokenizer.json`
/// (where `nvidia/Qwen4-35B-A3B-NVFP4` stores the HuggingFace BPE tokenizer alongside `tiktoken.model`).
pub fn resolve_qwen4_tokenizer_path(model_dir: &Path) -> PathBuf {
    let direct = model_dir.join("tokenizer.json");
    if direct.exists() {
        direct
    } else {
        model_dir.join("tokenizer-compat").join("tokenizer.json")
    }
}

#[derive(Debug, Clone)]
pub struct Qwen4RunnerConfig {
    pub model_dir: PathBuf,
    pub ctx: usize,
    pub use_mtp: bool,
    /// Offload a fraction of cold DDR5 routed experts directly onto VEX-AVX2 CPU cores in parallel with GPU.
    pub use_cpu_f_split: bool,
    pub cpu_f_split_threads: usize,
    pub vram_hot_experts_override: Option<usize>,
}

impl Qwen4RunnerConfig {
    pub fn from_dir(model_dir: impl AsRef<Path>, ctx: usize, use_mtp: bool) -> Self {
        Qwen4RunnerConfig {
            model_dir: model_dir.as_ref().to_path_buf(),
            ctx,
            use_mtp,
            use_cpu_f_split: false,
            cpu_f_split_threads: 8,
            vram_hot_experts_override: None,
        }
    }
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Execute one routed NVFP4 SwiGLU expert on CPU using strictly VEX-encoded AVX2+FMA
/// (`nemochonk_store::nvfp4_cpu::nvfp4_matmul_f32`), accumulating `route_weight * down(silu(gate(x)) * up(x))`
/// into `out_f32 [H]`.
pub fn eval_cpu_nvfp4_expert_f32(
    x_f32: &[f32],
    record: &[u8],
    layout: &Qwen4ExpertLayout,
    gate_s2: f32,
    up_s2: f32,
    down_s2: f32,
    route_weight: f32,
    out_f32: &mut [f32],
) {
    let h = layout.h_dim;
    let i = layout.i_dim;
    let gu_c = i * (h / 2);
    let gu_s = i * (h / 16);
    let dn_c = h * (i / 2);
    let dn_s = h * (i / 16);

    let mut gate = vec![0.0f32; i];
    let mut up = vec![0.0f32; i];
    nvfp4_matmul_f32(
        x_f32,
        &record[layout.gate_codes..layout.gate_codes + gu_c],
        &record[layout.gate_scales..layout.gate_scales + gu_s],
        gate_s2,
        1,
        i,
        h,
        &mut gate,
    );
    nvfp4_matmul_f32(
        x_f32,
        &record[layout.up_codes..layout.up_codes + gu_c],
        &record[layout.up_scales..layout.up_scales + gu_s],
        up_s2,
        1,
        i,
        h,
        &mut up,
    );
    for idx in 0..i {
        gate[idx] = silu_f32(gate[idx]) * up[idx];
    }
    let mut down = vec![0.0f32; h];
    nvfp4_matmul_f32(
        &gate,
        &record[layout.down_codes..layout.down_codes + dn_c],
        &record[layout.down_scales..layout.down_scales + dn_s],
        down_s2,
        1,
        h,
        i,
        &mut down,
    );
    for idx in 0..h {
        out_f32[idx] += route_weight * down[idx];
    }
}

struct GdnLayerState {
    /// `[3, 8192]` BF16 causal depthwise Conv1d state.
    conv_state: DeviceBuf,
    /// `[32, 128, 128]` FP32 recurrent delta state (`2 MiB/layer`).
    ssm_state: DeviceBuf,
}

struct QsaLayerKv {
    /// `[max_ctx, 2, 128]` U8 FP4-E2M1 packed keys.
    k_codes: DeviceBuf,
    /// `[max_ctx, 2, 16]` U8 FP8-E4M3 per-16 scales.
    k_scales: DeviceBuf,
    /// `[max_ctx, 2, 128]` U8 FP4-E2M1 packed values.
    v_codes: DeviceBuf,
    /// `[max_ctx, 2, 16]` U8 FP8-E4M3 per-16 scales.
    v_scales: DeviceBuf,
    /// `[4, 128]` BF16 rolling raw indexer keys for current incomplete 4-token block.
    idx_k_tail: DeviceBuf,
    /// `[max_blocks, 128]` BF16 compressed 4:1 indexer keys.
    idx_k_blocks: DeviceBuf,
}

impl QsaLayerKv {
    fn alloc(max_ctx: usize) -> EResult<Self> {
        let max_blocks = max_ctx.div_ceil(4).max(1);
        Ok(QsaLayerKv {
            k_codes: DeviceBuf::alloc(max_ctx * 2 * 128)?,
            k_scales: DeviceBuf::alloc(max_ctx * 2 * 16)?,
            v_codes: DeviceBuf::alloc(max_ctx * 2 * 128)?,
            v_scales: DeviceBuf::alloc(max_ctx * 2 * 16)?,
            idx_k_tail: DeviceBuf::alloc(4 * 128 * 2)?,
            idx_k_blocks: DeviceBuf::alloc(max_blocks * 128 * 2)?,
        })
    }
}

struct Qwen4State {
    gdn: Vec<GdnLayerState>,
    qsa: Vec<QsaLayerKv>,
    /// Map layer index `0..40` -> index inside `gdn` or `qsa`.
    slot_idx: Vec<usize>,
    /// Layer-1 PLE dilated causal Conv1d state `[9, 8192]` BF16 (`(K-1)*dilation = 3*3 = 9`).
    ple_conv_state: DeviceBuf,
    ple_ngram: PleNgramState,
    /// Optional MTP layer-0 QSA FP4 KV cache (`IndexShare`).
    mtp_qsa_kv: Option<QsaLayerKv>,
}

impl Qwen4State {
    fn alloc(cfg: &Qwen4Config, max_ctx: usize, has_mtp: bool) -> EResult<Self> {
        let mut gdn = Vec::new();
        let mut qsa = Vec::new();
        let mut slot_idx = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            match cfg.layer_kinds[l] {
                Qwen4LayerKind::Gdn => {
                    slot_idx.push(gdn.len());
                    let conv_state = DeviceBuf::alloc(3 * 8192 * 2)?;
                    let ssm_state = DeviceBuf::alloc(32 * 128 * 128 * 4)?;
                    gdn.push(GdnLayerState {
                        conv_state,
                        ssm_state,
                    });
                }
                Qwen4LayerKind::Qsa => {
                    slot_idx.push(qsa.len());
                    qsa.push(QsaLayerKv::alloc(max_ctx)?);
                }
            }
        }
        let ple_state_len = (cfg.ple_conv_kernel.saturating_sub(1)) * cfg.ngram_size; // 9
        let ple_conv_state = DeviceBuf::alloc(ple_state_len * cfg.hc_dim() * 2)?;
        let mtp_qsa_kv = if has_mtp {
            Some(QsaLayerKv::alloc(max_ctx)?)
        } else {
            None
        };
        Ok(Qwen4State {
            gdn,
            qsa,
            slot_idx,
            ple_conv_state,
            ple_ngram: PleNgramState::new(cfg.eos_token_id),
            mtp_qsa_kv,
        })
    }

    fn zero_all(&mut self, cfg: &Qwen4Config) -> EResult<()> {
        let z_conv = vec![0u8; 3 * 8192 * 2];
        let z_ssm = vec![0u8; 32 * 128 * 128 * 4];
        for g in &self.gdn {
            g.conv_state.copy_from_host(&z_conv)?;
            g.ssm_state.copy_from_host(&z_ssm)?;
        }
        let ple_state_len = (cfg.ple_conv_kernel.saturating_sub(1)) * cfg.ngram_size;
        let z_ple = vec![0u8; ple_state_len * cfg.hc_dim() * 2];
        self.ple_conv_state.copy_from_host(&z_ple)?;
        self.ple_ngram = PleNgramState::new(cfg.eos_token_id);
        Ok(())
    }
}

struct Scratch {
    emb_bf16: DeviceBuf,       // [M, H]
    streams: DeviceBuf,        // [M, 4*H]
    streams_norm: DeviceBuf,   // [M, 4*H]
    hc_lowrank: DeviceBuf,     // [M, 256]
    hc_mix_delta: DeviceBuf,   // [M, 4*H]
    hc_inject_raw: DeviceBuf,  // [M, 4] BF16
    hc_inject_gates: DeviceBuf,// [M, 4] F32
    sub_in: DeviceBuf,         // [M, H]
    sub_out: DeviceBuf,        // [M, H]
    // GDN scratch
    gdn_qkv: DeviceBuf,        // [M, 8192]
    gdn_qkv_conv: DeviceBuf,   // [M, 8192]
    gdn_z: DeviceBuf,          // [M, 4096]
    gdn_a: DeviceBuf,          // [M, 32]
    gdn_b: DeviceBuf,          // [M, 32]
    gdn_o: DeviceBuf,          // [M, 4096]
    // PLE scratch
    ple_emb: DeviceBuf,        // [M, 2048]
    ple_q_norm: DeviceBuf,     // [M, 8192]
    ple_k_raw: DeviceBuf,      // [M, 8192]
    ple_k_norm: DeviceBuf,     // [M, 8192]
    ple_v: DeviceBuf,          // [M, 2048]
    ple_gated: DeviceBuf,      // [M, 8192]
    ple_conv_out: DeviceBuf,   // [M, 8192]
    // QSA scratch
    qsa_q_raw: DeviceBuf,      // [M, 8192]
    qsa_k_raw: DeviceBuf,      // [M, 512]
    qsa_v_raw: DeviceBuf,      // [M, 512]
    qsa_q: DeviceBuf,          // [M, 16, 256]
    qsa_gate: DeviceBuf,       // [M, 16, 256]
    qsa_attn_out: DeviceBuf,   // [M, 16, 256]
    qsa_part_out: DeviceBuf,   // [M, 16, SPLITS, 256] F32
    qsa_part_m: DeviceBuf,     // [M, 16, SPLITS] F32
    qsa_part_l: DeviceBuf,     // [M, 16, SPLITS] F32
    qsa_idx_qk: DeviceBuf,     // [M, 640] BF16
    qsa_idx_q: DeviceBuf,      // [M, 4, 128] BF16
    qsa_idx_scores: DeviceBuf, // [M, max_blocks] F32
    /// Selected top-512 block IDs for last QSA layer (also reused by MTP `IndexShare`!).
    qsa_sel_blocks: DeviceBuf, // [M, 512] I32
    qsa_sel_counts: DeviceBuf, // [M] I32
    // MoE scratch
    router_logits: DeviceBuf,  // [M, 256] F32
    top_ids: DeviceBuf,        // [M, 8] I32
    top_weights: DeviceBuf,    // [M, 8] F32
    shared_gate_raw: DeviceBuf,// [M] BF16
    shared_gu: DeviceBuf,      // [M, 1024] BF16
    shared_mid: DeviceBuf,     // [M, 512] BF16
    shared_out: DeviceBuf,     // [M, 2048] BF16
    routed_f32: DeviceBuf,     // [M, 2048] F32
    zero_routed_dev: DeviceBuf,// [M, 2048] F32 pre-zeroed device template for instant async d2d zeroing
    router_pin: PinnedBuf,     // pinned host staging for [top_ids (M*8*4), top_weights (M*8*4)]
    router_done: nemochonk_cuda::Event,
    emb_pin: PinnedBuf,        // pinned host staging for [M, H] BF16 embed + PLE
    moe_mid: DeviceBuf,        // [M*8, 512] BF16
    /// Double-buffered device + pinned host metadata banks (zero DMA/compute or host-lifetime race!).
    slot_rec_ptrs: [DeviceBuf; 2], // [M*8] U64
    slot_gate_s2: [DeviceBuf; 2],  // [M*8] F32
    slot_up_s2: [DeviceBuf; 2],    // [M*8] F32
    slot_down_s2: [DeviceBuf; 2],  // [M*8] F32
    slot_weights: [DeviceBuf; 2],  // [M*8] F32
    slot_tok_ids: [DeviceBuf; 2],  // [M*8] I32
    slot_meta_pin: [PinnedBuf; 2], // packed host pinned staging [ptrs(8), gs2(4), us2(4), ds2(4), wts(4), tids(4)] * max_slots
    /// Double-buffered PCIe staging pool for cold DDR5/disk NVFP4 experts (`16 * 1.6875 MiB`).
    stage_experts: DeviceBuf,
    /// Double-buffered pinned host bounce buffer for `ExpertLoc::Disk` `pread` experts (`8 * 1.6875 MiB` each).
    disk_stage_pin: [PinnedBuf; 2],
    // MTP scratch
    mtp_last_streams: DeviceBuf, // [MAX_VERIFY_ROWS, 8192] BF16
    mtp_emb_norm: DeviceBuf,     // [MAX_VERIFY_ROWS, 2048] BF16
    mtp_emb_proj: DeviceBuf,     // [MAX_VERIFY_ROWS, 2048] BF16
    mtp_hid_proj: DeviceBuf,     // [MAX_VERIFY_ROWS, 8192] BF16
    mtp_exp_gu_stage: DeviceBuf, // [1024, 2048] BF16 (4 MiB for 1 MTP BF16 expert)
    mtp_exp_dn_stage: DeviceBuf, // [2048, 512]  BF16 (2 MiB for 1 MTP BF16 expert)
    // Output logits
    final_hidden: DeviceBuf,   // [M, 2048] BF16
    logits_f32: DeviceBuf,     // [MAX_VERIFY_ROWS, vocab_size] F32
}

impl Scratch {
    fn alloc(cfg: &Qwen4Config, max_chunk: usize, max_ctx: usize) -> EResult<Self> {
        let h = cfg.hidden_size;
        let hc = cfg.hc_dim();
        let i = cfg.moe_intermediate_size;
        let max_blocks = max_ctx.div_ceil(4).max(1);
        let max_slots = max_chunk * cfg.num_experts_per_tok;
        let rec_bytes = cfg.routed_expert_record_bytes();
        Ok(Scratch {
            emb_bf16: DeviceBuf::alloc(max_chunk * h * 2)?,
            streams: DeviceBuf::alloc(max_chunk * hc * 2)?,
            streams_norm: DeviceBuf::alloc(max_chunk * hc * 2)?,
            hc_lowrank: DeviceBuf::alloc(max_chunk * cfg.hc_lowrank * 2)?,
            hc_mix_delta: DeviceBuf::alloc(max_chunk * hc * 2)?,
            hc_inject_raw: DeviceBuf::alloc(max_chunk * cfg.hc_count * 2)?,
            hc_inject_gates: DeviceBuf::alloc(max_chunk * cfg.hc_count * 4)?,
            sub_in: DeviceBuf::alloc(max_chunk * h * 2)?,
            sub_out: DeviceBuf::alloc(max_chunk * h * 2)?,
            gdn_qkv: DeviceBuf::alloc(max_chunk * 8192 * 2)?,
            gdn_qkv_conv: DeviceBuf::alloc(max_chunk * 8192 * 2)?,
            gdn_z: DeviceBuf::alloc(max_chunk * 4096 * 2)?,
            gdn_a: DeviceBuf::alloc(max_chunk * 32 * 2)?,
            gdn_b: DeviceBuf::alloc(max_chunk * 32 * 2)?,
            gdn_o: DeviceBuf::alloc(max_chunk * 4096 * 2)?,
            ple_emb: DeviceBuf::alloc(max_chunk * h * 2)?,
            ple_q_norm: DeviceBuf::alloc(max_chunk * hc * 2)?,
            ple_k_raw: DeviceBuf::alloc(max_chunk * hc * 2)?,
            ple_k_norm: DeviceBuf::alloc(max_chunk * hc * 2)?,
            ple_v: DeviceBuf::alloc(max_chunk * h * 2)?,
            ple_gated: DeviceBuf::alloc(max_chunk * hc * 2)?,
            ple_conv_out: DeviceBuf::alloc(max_chunk * hc * 2)?,
            qsa_q_raw: DeviceBuf::alloc(max_chunk * 8192 * 2)?,
            qsa_k_raw: DeviceBuf::alloc(max_chunk * 512 * 2)?,
            qsa_v_raw: DeviceBuf::alloc(max_chunk * 512 * 2)?,
            qsa_q: DeviceBuf::alloc(max_chunk * 4096 * 2)?,
            qsa_gate: DeviceBuf::alloc(max_chunk * 4096 * 2)?,
            qsa_attn_out: DeviceBuf::alloc(max_chunk * 4096 * 2)?,
            qsa_part_out: DeviceBuf::alloc(max_chunk * 16 * QSA_DECODE_SPLITS * 256 * 4)?,
            qsa_part_m: DeviceBuf::alloc(max_chunk * 16 * QSA_DECODE_SPLITS * 4)?,
            qsa_part_l: DeviceBuf::alloc(max_chunk * 16 * QSA_DECODE_SPLITS * 4)?,
            qsa_idx_qk: DeviceBuf::alloc(max_chunk * 640 * 2)?,
            qsa_idx_q: DeviceBuf::alloc(max_chunk * 512 * 2)?,
            qsa_idx_scores: DeviceBuf::alloc(max_chunk * max_blocks * 4)?,
            qsa_sel_blocks: DeviceBuf::alloc(max_chunk * cfg.indexer_top_blocks().max(1) * 4)?,
            qsa_sel_counts: DeviceBuf::alloc(max_chunk * 4)?,
            router_logits: DeviceBuf::alloc(max_chunk * cfg.num_experts * 4)?,
            top_ids: DeviceBuf::alloc(max_slots * 4)?,
            top_weights: DeviceBuf::alloc(max_slots * 4)?,
            shared_gate_raw: DeviceBuf::alloc(max_chunk * 2)?,
            shared_gu: DeviceBuf::alloc(max_chunk * 2 * cfg.shared_expert_intermediate_size * 2)?,
            shared_mid: DeviceBuf::alloc(max_chunk * cfg.shared_expert_intermediate_size * 2)?,
            shared_out: DeviceBuf::alloc(max_chunk * h * 2)?,
            routed_f32: DeviceBuf::alloc(max_chunk * h * 4)?,
            zero_routed_dev: {
                let z = DeviceBuf::alloc(max_chunk * h * 4)?;
                z.copy_from_host(&vec![0u8; max_chunk * h * 4])?;
                z
            },
            router_pin: PinnedBuf::alloc((max_slots * 8).next_multiple_of(4096))?,
            router_done: nemochonk_cuda::Event::new()?,
            emb_pin: PinnedBuf::alloc((max_chunk * h * 2).next_multiple_of(4096))?,
            moe_mid: DeviceBuf::alloc(max_slots * i * 2)?,
            slot_rec_ptrs: [DeviceBuf::alloc(max_slots * 8)?, DeviceBuf::alloc(max_slots * 8)?],
            slot_gate_s2: [DeviceBuf::alloc(max_slots * 4)?, DeviceBuf::alloc(max_slots * 4)?],
            slot_up_s2: [DeviceBuf::alloc(max_slots * 4)?, DeviceBuf::alloc(max_slots * 4)?],
            slot_down_s2: [DeviceBuf::alloc(max_slots * 4)?, DeviceBuf::alloc(max_slots * 4)?],
            slot_weights: [DeviceBuf::alloc(max_slots * 4)?, DeviceBuf::alloc(max_slots * 4)?],
            slot_tok_ids: [DeviceBuf::alloc(max_slots * 4)?, DeviceBuf::alloc(max_slots * 4)?],
            slot_meta_pin: [
                PinnedBuf::alloc((max_slots * 28).next_multiple_of(4096))?,
                PinnedBuf::alloc((max_slots * 28).next_multiple_of(4096))?,
            ],
            stage_experts: DeviceBuf::alloc(STAGE_EXPERT_SLOTS * rec_bytes)?,
            disk_stage_pin: [
                PinnedBuf::alloc((STAGE_EXPERT_SLOTS / 2) * rec_bytes)?,
                PinnedBuf::alloc((STAGE_EXPERT_SLOTS / 2) * rec_bytes)?,
            ],
            mtp_last_streams: DeviceBuf::alloc(MAX_VERIFY_ROWS * hc * 2)?,
            mtp_emb_norm: DeviceBuf::alloc(max_chunk * h * 2)?,
            mtp_emb_proj: DeviceBuf::alloc(max_chunk * h * 2)?,
            mtp_hid_proj: DeviceBuf::alloc(max_chunk * hc * 2)?,
            mtp_exp_gu_stage: DeviceBuf::alloc(2 * i * h * 2)?,
            mtp_exp_dn_stage: DeviceBuf::alloc(h * i * 2)?,
            final_hidden: DeviceBuf::alloc(max_chunk * h * 2)?,
            logits_f32: DeviceBuf::alloc(MAX_VERIFY_ROWS * cfg.vocab_size * 4)?,
        })
    }
}

pub struct Qwen4Runner {
    pub cfg: Qwen4Config,
    pub runner_cfg: Qwen4RunnerConfig,
    pub tokenizer: Arc<HfBpe>,
    pub weights: Qwen4Weights,
    ple_reader: Option<AsyncPleReader>,
    state: Qwen4State,
    scratch: Scratch,
    qwen4_k: Qwen4Sm120Kernels,
    recurrent: RecurrentSm120Kernels,
    attn: AttnSm120Kernels,
    bf16: Bf16GemmKernels,
    _sample: SampleKernels,
    gpu: GpuContext,
    model_id: String,
    pos: usize,
    mtp_last_row: usize,
    pub total_drafts: u64,
    pub total_accepted: u64,
}

unsafe impl Send for Qwen4Runner {}

struct RecurrentSnapshot {
    gdn: Vec<(Vec<u8>, Vec<u8>)>,
    ple_conv: Vec<u8>,
    ple_ngram: PleNgramState,
}

impl Qwen4Runner {
    pub fn new(runner_cfg: Qwen4RunnerConfig) -> EResult<Self> {
        let gpu = GpuContext::new()?;
        let cfg = Qwen4Config::load(&runner_cfg.model_dir)?;
        let tok = Arc::new(HfBpe::from_file(
            resolve_qwen4_tokenizer_path(&runner_cfg.model_dir),
            HfChatDialect::ChatMlThink,
            vec![qwen4_token_ids::IM_END, qwen4_token_ids::ENDOFTEXT],
        )?);

        let qwen4_k = Qwen4Sm120Kernels::load()?;
        let recurrent = RecurrentSm120Kernels::load()?;
        let attn = AttnSm120Kernels::load()?;
        let bf16 = Bf16GemmKernels::load()?;
        let sample = SampleKernels::new(cfg.vocab_size, MAX_VERIFY_ROWS)?;

        let weights = Qwen4Weights::load(
            &runner_cfg.model_dir,
            &cfg,
            runner_cfg.use_mtp,
            runner_cfg.vram_hot_experts_override,
        )?;

        let shard1 = runner_cfg.model_dir.join("model-00001-of-00004.safetensors");
        let ple_reader = if shard1.exists() {
            let params = cfg
                .ple_layer_idx()
                .and_then(|l| weights.layers.get(l))
                .and_then(|lw| lw.ple.as_ref())
                .map(|p| p.hash_params.clone())
                .unwrap_or_default();
            Some(AsyncPleReader::open(&shard1, params)?)
        } else {
            None
        };

        let mut state = Qwen4State::alloc(&cfg, runner_cfg.ctx, weights.mtp.is_some())?;
        state.zero_all(&cfg)?;
        let scratch = Scratch::alloc(&cfg, PREFILL_CHUNK, runner_cfg.ctx)?;

        let model_id = runner_cfg
            .model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Qwen4-35B-A3B-NVFP4")
            .to_string();

        Ok(Qwen4Runner {
            cfg,
            runner_cfg,
            tokenizer: tok,
            weights,
            ple_reader,
            state,
            scratch,
            qwen4_k,
            recurrent,
            attn,
            bf16,
            _sample: sample,
            gpu,
            model_id,
            pos: 0,
            mtp_last_row: 0,
            total_drafts: 0,
            total_accepted: 0,
        })
    }

    pub fn vram_hot_experts(&self) -> usize {
        self.weights.vram_hot_count
    }

    pub fn ram_cold_experts(&self) -> usize {
        self.weights.ram_cold_count
    }

    pub fn disk_cold_experts(&self) -> usize {
        self.weights.disk_cold_count
    }

    pub fn reset_stats(&mut self) {
        self.total_drafts = 0;
        self.total_accepted = 0;
    }

    /// Reference token-by-token (`m=1`) prefill logits for `verify-prefill` comparison.
    pub fn prefill_logits_sequential(&mut self, prompt_ids: &[u32]) -> EResult<Vec<f32>> {
        if prompt_ids.is_empty() {
            return Err("empty prompt".into());
        }
        self.reset_sequence()?;
        for (pos, &tok) in prompt_ids.iter().enumerate() {
            self.forward_target(&[tok], pos, false)?;
        }
        self.pos = prompt_ids.len();
        self.download_logits(1)
    }

    /// Compute MTP step-0 logits `[vocab_size]` conditioned on `next_tok` right after `prefill_tokens`.
    pub fn mtp_step0_logits(&self, next_tok: u32) -> EResult<Option<Vec<f32>>> {
        let Some(mtp) = &self.weights.mtp else {
            return Ok(None);
        };
        let Some(mtp_kv) = &self.state.mtp_qsa_kv else {
            return Ok(None);
        };
        self.run_mtp_forward_logits(mtp, mtp_kv, self.mtp_last_row, next_tok, self.pos - 1)
            .map(Some)
    }

    fn reset_sequence(&mut self) -> EResult<()> {
        self.state.zero_all(&self.cfg)?;
        self.pos = 0;
        Ok(())
    }

    /// Execute official `Qwen4MoeTextGatedResidual`:
    ///   norm_x = hc_norm(streams)
    ///   mix_logits = mix_up(silu(mix_down(norm_x) / hc_count))
    ///   sub_in = mean_s(sigmoid(mix_logits) * norm_x)
    ///   inject_gates = 2 * sigmoid(block_inject(norm_x) / hc_count)  (when block_inject is Some)
    fn run_hc_pre(&self, hc: &Qwen4HcWeights, m: usize, out_buf: u64) -> EResult<()> {
        let h = self.cfg.hidden_size;
        let hc_dim = self.cfg.hc_dim();
        let hc_cnt = self.cfg.hc_count;
        let lr = self.cfg.hc_lowrank;

        self.qwen4_k.hc_grouped_norm(
            &self.gpu.compute,
            self.scratch.streams.ptr(),
            hc.hc_norm.ptr(),
            self.scratch.streams_norm.ptr(),
            m,
            h,
            hc_cnt,
            self.cfg.rms_norm_eps,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            hc.mix_down.ptr(),
            self.scratch.streams_norm.ptr(),
            self.scratch.hc_lowrank.ptr(),
            m,
            lr,
            hc_dim,
            false,
        )?;
        self.qwen4_k.silu_scaled_inplace(
            &self.gpu.compute,
            self.scratch.hc_lowrank.ptr(),
            m * lr,
            1.0 / (hc_cnt as f32),
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            hc.mix_up.ptr(),
            self.scratch.hc_lowrank.ptr(),
            self.scratch.hc_mix_delta.ptr(),
            m,
            hc_dim,
            lr,
            false,
        )?;
        let (inj_raw, inj_gates) = if let Some(inj_w) = &hc.block_inject {
            self.bf16.linear(
                &self.gpu.compute,
                inj_w.ptr(),
                self.scratch.streams_norm.ptr(),
                self.scratch.hc_inject_raw.ptr(),
                m,
                hc_cnt,
                hc_dim,
                false,
            )?;
            (self.scratch.hc_inject_raw.ptr(), self.scratch.hc_inject_gates.ptr())
        } else {
            (0, 0)
        };
        self.qwen4_k.hc_mix_split(
            &self.gpu.compute,
            self.scratch.hc_mix_delta.ptr(),
            self.scratch.streams_norm.ptr(),
            inj_raw,
            out_buf,
            inj_gates,
            m,
            h,
            hc_cnt,
        )
    }

    fn run_qsa(
        &self,
        qsa_w: &Qwen4QsaWeights,
        kv: &QsaLayerKv,
        m: usize,
        start_pos: usize,
        reuse_existing_index: bool,
    ) -> EResult<()> {
        let h = self.cfg.hidden_size;
        let q_out_n = self.cfg.num_q_heads * self.cfg.head_dim * 2; // 8192 interleaved [Q, G]
        let kv_n = self.cfg.num_kv_heads * self.cfg.head_dim; // 512

        // 1. Q(interleaved with Gate), K, V projections
        self.bf16.linear(
            &self.gpu.compute,
            qsa_w.q_proj.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.qsa_q_raw.ptr(),
            m,
            q_out_n,
            h,
            false,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            qsa_w.k_proj.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.qsa_k_raw.ptr(),
            m,
            kv_n,
            h,
            false,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            qsa_w.v_proj.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.qsa_v_raw.ptr(),
            m,
            kv_n,
            h,
            false,
        )?;

        // 2. Q/Gate de-interleave + 1+w QK-Norm + partial RoPE(64) + native FP4-E4M3-blk16 KV store
        self.qwen4_k.qsa_qkv_prep_fp4_store(
            &self.gpu.compute,
            self.scratch.qsa_q_raw.ptr(),
            self.scratch.qsa_k_raw.ptr(),
            self.scratch.qsa_v_raw.ptr(),
            qsa_w.q_norm.ptr(),
            qsa_w.k_norm.ptr(),
            self.scratch.qsa_q.ptr(),
            self.scratch.qsa_gate.ptr(),
            kv.k_codes.ptr(),
            kv.k_scales.ptr(),
            kv.v_codes.ptr(),
            kv.v_scales.ptr(),
            m,
            start_pos,
            self.cfg.rms_norm_eps,
            self.cfg.rope_theta,
        )?;

        // 3. 4:1 Indexer update & top-512 block selection when seq_len > indexer_budget (2048)
        let end_pos = start_pos + m;
        let num_full_blocks = end_pos / self.cfg.indexer_compress_ratio;
        let top_k_blocks = self.cfg.indexer_top_blocks();
        let use_sparse = end_pos > self.cfg.indexer_budget && num_full_blocks > top_k_blocks;

        if !reuse_existing_index {
            let idx_n = (self.cfg.indexer_n_heads + self.cfg.indexer_kv_heads) * self.cfg.indexer_head_dim; // 640
            self.bf16.linear(
                &self.gpu.compute,
                qsa_w.index_qk_proj.ptr(),
                self.scratch.sub_in.ptr(),
                self.scratch.qsa_idx_qk.ptr(),
                m,
                idx_n,
                h,
                false,
            )?;
            self.qwen4_k.qsa_indexer_prep(
                &self.gpu.compute,
                self.scratch.qsa_idx_qk.ptr(),
                qsa_w.idx_q_ln.ptr(),
                qsa_w.idx_k_ln.ptr(),
                self.scratch.qsa_idx_q.ptr(),
                kv.idx_k_tail.ptr(),
                kv.idx_k_blocks.ptr(),
                m,
                start_pos,
                self.cfg.rms_norm_eps,
                self.cfg.rope_theta,
            )?;
            if use_sparse {
                self.qwen4_k.qsa_indexer_scores(
                    &self.gpu.compute,
                    self.scratch.qsa_idx_q.ptr(),
                    kv.idx_k_blocks.ptr(),
                    self.scratch.qsa_idx_scores.ptr(),
                    m,
                    start_pos,
                    num_full_blocks,
                )?;
                self.qwen4_k.qsa_select_top_blocks(
                    &self.gpu.compute,
                    self.scratch.qsa_idx_scores.ptr(),
                    self.scratch.qsa_sel_blocks.ptr(),
                    self.scratch.qsa_sel_counts.ptr(),
                    m,
                    num_full_blocks,
                    top_k_blocks,
                )?;
            }
        }

        // 4. Native FP4-KV FlashDecoding + fused sigmoid output gate
        let (sel_blks, sel_cnts) = if use_sparse {
            (self.scratch.qsa_sel_blocks.ptr(), self.scratch.qsa_sel_counts.ptr())
        } else {
            (0, 0)
        };
        let splits = if end_pos <= 128 { 1 } else if end_pos <= 512 { 4 } else { QSA_DECODE_SPLITS };
        self.qwen4_k.qsa_fp4_decode_and_gate(
            &self.gpu.compute,
            self.scratch.qsa_q.ptr(),
            kv.k_codes.ptr(),
            kv.k_scales.ptr(),
            kv.v_codes.ptr(),
            kv.v_scales.ptr(),
            sel_blks,
            sel_cnts,
            self.scratch.qsa_gate.ptr(),
            self.scratch.qsa_part_out.ptr(),
            self.scratch.qsa_part_m.ptr(),
            self.scratch.qsa_part_l.ptr(),
            self.scratch.qsa_attn_out.ptr(),
            m,
            start_pos,
            num_full_blocks,
            top_k_blocks,
            splits,
        )?;

        // 5. o_proj -> sub_out [M, 2048]
        self.bf16.linear(
            &self.gpu.compute,
            qsa_w.o_proj.ptr(),
            self.scratch.qsa_attn_out.ptr(),
            self.scratch.sub_out.ptr(),
            m,
            h,
            self.cfg.num_q_heads * self.cfg.head_dim,
            false,
        )
    }

    /// Execute 256E NVFP4 MoE (hot VRAM + pinned DDR5 cold via double-buffered PCIe / VEX-AVX2 CPU F-split)
    /// + sigmoid-gated BF16 shared expert.
    fn run_moe(&mut self, layer: usize, moe_w: &Qwen4MoeDenseWeights, m: usize) -> EResult<()> {
        let h = self.cfg.hidden_size;
        let i = self.cfg.moe_intermediate_size;
        let k_top = self.cfg.num_experts_per_tok;
        let total_slots = m * k_top;

        // 1. Router BF16 -> FP32 logits -> FP32 softmax -> top-8 -> renorm
        self.bf16.linear(
            &self.gpu.compute,
            moe_w.router_gate.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.router_logits.ptr(),
            m,
            self.cfg.num_experts,
            h,
            true,
        )?;
        self.qwen4_k.moe_router_topk8(
            &self.gpu.compute,
            self.scratch.router_logits.ptr(),
            self.scratch.top_ids.ptr(),
            self.scratch.top_weights.ptr(),
            m,
        )?;

        // 2. Async pinned D2H of top-8 routing decisions overlapped behind the BF16 shared expert!
        let ids_bytes = total_slots * 4;
        let wts_bytes = total_slots * 4;
        {
            let pin = self.scratch.router_pin.as_mut_slice();
            self.gpu.d2h(
                &mut pin[0..ids_bytes],
                self.scratch.top_ids.ptr(),
                &self.gpu.compute,
            )?;
            self.gpu.d2h(
                &mut pin[ids_bytes..ids_bytes + wts_bytes],
                self.scratch.top_weights.ptr(),
                &self.gpu.compute,
            )?;
        }
        self.scratch.router_done.record(&self.gpu.compute)?;

        // Async zero routed_f32 [M, H] via device-to-device copy (2 us, zero host stall!)
        self.gpu.d2d(
            self.scratch.routed_f32.ptr(),
            self.scratch.zero_routed_dev.ptr(),
            m * h * 4,
            &self.gpu.compute,
        )?;

        // Shared expert (BF16 in VRAM): gate_proj, up_proj -> SwiGLU -> down_proj + shared_gate scalar
        let sf = self.cfg.shared_expert_intermediate_size;
        self.bf16.linear(
            &self.gpu.compute,
            moe_w.shared_gate.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.shared_gate_raw.ptr(),
            m,
            1,
            h,
            false,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            moe_w.shared_gate_proj.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.shared_gu.ptr(),
            m,
            sf,
            h,
            false,
        )?;
        // Stack shared up_proj into second half of shared_gu (row-interleaved for M=1 or strided per row)
        if m == 1 {
            self.bf16.linear(
                &self.gpu.compute,
                moe_w.shared_up_proj.ptr(),
                self.scratch.sub_in.ptr(),
                self.scratch.shared_gu.ptr() + (sf * 2) as u64,
                1,
                sf,
                h,
                false,
            )?;
        } else {
            // For M > 1, compute up_proj into sub_out temporarily and pack into [M, 2*sf]
            self.bf16.linear(
                &self.gpu.compute,
                moe_w.shared_up_proj.ptr(),
                self.scratch.sub_in.ptr(),
                self.scratch.sub_out.ptr(),
                m,
                sf,
                h,
                false,
            )?;
            for t in (0..m).rev() {
                self.gpu.d2d(
                    self.scratch.shared_gu.ptr() + ((t * 2 * sf) * 2) as u64,
                    self.scratch.shared_gu.ptr() + ((t * sf) * 2) as u64,
                    sf * 2,
                    &self.gpu.compute,
                )?;
                self.gpu.d2d(
                    self.scratch.shared_gu.ptr() + ((t * 2 * sf + sf) * 2) as u64,
                    self.scratch.sub_out.ptr() + ((t * sf) * 2) as u64,
                    sf * 2,
                    &self.gpu.compute,
                )?;
            }
        }
        self.attn.swiglu_bf16(
            &self.gpu.compute,
            self.scratch.shared_gu.ptr(),
            self.scratch.shared_mid.ptr(),
            m,
            sf,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            moe_w.shared_down_proj.ptr(),
            self.scratch.shared_mid.ptr(),
            self.scratch.shared_out.ptr(),
            m,
            h,
            sf,
            false,
        )?;

        // Wait ONLY for router D2H (shared expert runs concurrently on GPU while CPU partitions slots!)
        self.scratch.router_done.synchronize()?;

        // Partition slots into hot-VRAM, cold-DDR5 (RAM), and disk-overflow (`pread`)
        #[derive(Clone, Copy)]
        enum ColdSrc {
            Ram(u32),
            Disk(u32),
        }
        let mut vram_slots: Vec<(usize, usize, f32, u32)> = Vec::new();
        let mut ram_slots: Vec<(usize, usize, f32, u32)> = Vec::new();
        let mut disk_slots: Vec<(usize, usize, f32, u32)> = Vec::new();
        {
            let pin = self.scratch.router_pin.as_slice();
            let h_ids = unsafe {
                std::slice::from_raw_parts(pin.as_ptr() as *const i32, total_slots)
            };
            let h_wts = unsafe {
                std::slice::from_raw_parts(pin[ids_bytes..].as_ptr() as *const f32, total_slots)
            };
            for tok in 0..m {
                for r in 0..k_top {
                    let idx = tok * k_top + r;
                    let eid = h_ids[idx] as usize;
                    let wt = h_wts[idx];
                    let global_e = layer * self.cfg.num_experts + eid;
                    match self.weights.expert_locs[global_e] {
                        ExpertLoc::Vram(slot) => vram_slots.push((tok, eid, wt, slot)),
                        ExpertLoc::Ram(slot) => ram_slots.push((tok, eid, wt, slot)),
                        ExpertLoc::Disk(slot) => disk_slots.push((tok, eid, wt, slot)),
                    }
                }
            }
        }

        // Optional VEX-AVX2 CPU F-split for cold DDR5 experts (overlapped with GPU hot experts!)
        let use_cpu = self.runner_cfg.use_cpu_f_split && !ram_slots.is_empty() && m <= MAX_VERIFY_ROWS;
        let cpu_count = if use_cpu {
            (ram_slots.len() / 4).max(if ram_slots.len() >= 2 { 1 } else { 0 })
        } else {
            0
        };
        let cpu_cold = &ram_slots[..cpu_count];

        // Deduplicate cold GPU experts by `eid` so each unique 1.6875 MiB expert is transferred
        // over PCIe (or read from Disk) ONCE per chunk across all routed tokens!
        type UniqueColdEntry = (usize, ColdSrc, Vec<(usize, f32)>);
        let mut unique_cold: Vec<UniqueColdEntry> = Vec::new();
        let mut cold_idx_by_eid = [u16::MAX; 256];
        let mut push_cold = |tok: usize, eid: usize, wt: f32, src: ColdSrc| {
            let ci = cold_idx_by_eid[eid];
            if ci == u16::MAX {
                cold_idx_by_eid[eid] = unique_cold.len() as u16;
                unique_cold.push((eid, src, vec![(tok, wt)]));
            } else {
                unique_cold[ci as usize].2.push((tok, wt));
            }
        };
        for &(tok, eid, wt, rslot) in &ram_slots[cpu_count..] {
            push_cold(tok, eid, wt, ColdSrc::Ram(rslot));
        }
        for &(tok, eid, wt, dslot) in &disk_slots {
            push_cold(tok, eid, wt, ColdSrc::Disk(dslot));
        }

        // Copy sub_in to host only if CPU F-split has work
        let mut cpu_x_f32 = if !cpu_cold.is_empty() {
            let mut x_bf16 = vec![0u16; m * h];
            let xb = unsafe {
                std::slice::from_raw_parts_mut(x_bf16.as_mut_ptr() as *mut u8, m * h * 2)
            };
            self.gpu.d2h(xb, self.scratch.sub_in.ptr(), &self.gpu.compute)?;
            self.gpu.compute.synchronize()?;
            x_bf16.iter().map(|&b| bf16_to_f32(b)).collect::<Vec<f32>>()
        } else {
            Vec::new()
        };

        // Double-buffered safe metadata upload + routed NVFP4 expert launch on `bank in {0, 1}`.
        // Host pinned memory lives in `self.scratch.slot_meta_pin[bank]` (never dangling stack Vecs!),
        // and we sync `compute_done[bank]` before reusing either `stage_experts[bank]` or `slot_meta_pin[bank]`.
        let mut bank_in_flight = [false, false];
        let launch_gpu_batch = |bank: usize,
                                bank_in_flight: &mut [bool; 2],
                                scratch: &mut Scratch,
                                gpu: &GpuContext,
                                qwen4_k: &Qwen4Sm120Kernels,
                                scales_ref: &[crate::weights::ExpertScales],
                                num_e: usize,
                                batch: &[(usize, usize, f32, u64)]|
         -> EResult<()> {
            if batch.is_empty() {
                return Ok(());
            }
            if bank_in_flight[bank] {
                gpu.compute_done[bank].synchronize()?;
            }
            let n = batch.len();
            let pin = scratch.slot_meta_pin[bank].as_mut_slice();
            let off_gs2 = n * 8;
            let off_us2 = off_gs2 + n * 4;
            let off_ds2 = off_us2 + n * 4;
            let off_wts = off_ds2 + n * 4;
            let off_tids = off_wts + n * 4;
            for (idx, &(tok, eid, wt, dev_ptr)) in batch.iter().enumerate() {
                let sc = scales_ref[layer * num_e + eid];
                pin[idx * 8..(idx + 1) * 8].copy_from_slice(&dev_ptr.to_le_bytes());
                pin[off_gs2 + idx * 4..off_gs2 + (idx + 1) * 4]
                    .copy_from_slice(&sc.gate_s2.to_le_bytes());
                pin[off_us2 + idx * 4..off_us2 + (idx + 1) * 4]
                    .copy_from_slice(&sc.up_s2.to_le_bytes());
                pin[off_ds2 + idx * 4..off_ds2 + (idx + 1) * 4]
                    .copy_from_slice(&sc.down_s2.to_le_bytes());
                pin[off_wts + idx * 4..off_wts + (idx + 1) * 4]
                    .copy_from_slice(&wt.to_le_bytes());
                pin[off_tids + idx * 4..off_tids + (idx + 1) * 4]
                    .copy_from_slice(&(tok as i32).to_le_bytes());
            }
            gpu.h2d(scratch.slot_rec_ptrs[bank].ptr(), &pin[0..off_gs2], &gpu.compute)?;
            gpu.h2d(scratch.slot_gate_s2[bank].ptr(), &pin[off_gs2..off_us2], &gpu.compute)?;
            gpu.h2d(scratch.slot_up_s2[bank].ptr(), &pin[off_us2..off_ds2], &gpu.compute)?;
            gpu.h2d(scratch.slot_down_s2[bank].ptr(), &pin[off_ds2..off_wts], &gpu.compute)?;
            gpu.h2d(scratch.slot_weights[bank].ptr(), &pin[off_wts..off_tids], &gpu.compute)?;
            gpu.h2d(scratch.slot_tok_ids[bank].ptr(), &pin[off_tids..off_tids + n * 4], &gpu.compute)?;

            qwen4_k.moe_nvfp4_gate_up_swiglu(
                &gpu.compute,
                scratch.sub_in.ptr(),
                scratch.slot_rec_ptrs[bank].ptr(),
                scratch.slot_gate_s2[bank].ptr(),
                scratch.slot_up_s2[bank].ptr(),
                scratch.slot_tok_ids[bank].ptr(),
                scratch.moe_mid.ptr(),
                n,
                h,
                i,
            )?;
            qwen4_k.moe_nvfp4_down_accum(
                &gpu.compute,
                scratch.moe_mid.ptr(),
                scratch.slot_rec_ptrs[bank].ptr(),
                scratch.slot_down_s2[bank].ptr(),
                scratch.slot_weights[bank].ptr(),
                scratch.slot_tok_ids[bank].ptr(),
                scratch.routed_f32.ptr(),
                n,
                h,
                i,
            )?;
            gpu.compute_done[bank].record(&gpu.compute)?;
            bank_in_flight[bank] = true;
            Ok(())
        };

        // Launch VRAM hot slots immediately on GPU (bank 0)
        if !vram_slots.is_empty() {
            let batch: Vec<_> = vram_slots
                .iter()
                .map(|&(tok, eid, wt, vslot)| (tok, eid, wt, self.weights.vram_expert_ptr(vslot)))
                .collect();
            launch_gpu_batch(
                0,
                &mut bank_in_flight,
                &mut self.scratch,
                &self.gpu,
                &self.qwen4_k,
                &self.weights.expert_scales,
                self.cfg.num_experts,
                &batch,
            )?;
        }

        // Stream remaining cold DDR5 slots through double-buffered PCIe staging (chunks of STAGE_EXPERT_SLOTS/2 = 8)
        let half_stage = STAGE_EXPERT_SLOTS / 2;
        let rec_bytes = self.weights.expert_layout.total_bytes;
        let mut cpu_accum = vec![0.0f32; m * h];
        let ram_slice_opt: Option<&[u8]> = self
            .weights
            .ram_expert_pool
            .as_ref()
            .map(|p| p.as_slice());
        let scales_ref: &[crate::weights::ExpertScales] = &self.weights.expert_scales;
        let lay = self.weights.expert_layout;
        let num_e = self.cfg.num_experts;
        let cpu_threads = self.runner_cfg.cpu_f_split_threads;
        let weights_ref = &self.weights;
        let scratch_ref = &mut self.scratch;
        let gpu_ref = &self.gpu;
        let qwen4_k_ref = &self.qwen4_k;

        std::thread::scope(|scope| -> EResult<()> {
            // Spawn multi-core CPU VEX-AVX2 F-split workers concurrently with PCIe + GPU execution!
            let mut cpu_handles = Vec::new();
            if !cpu_cold.is_empty() {
                if let Some(ram_pool) = ram_slice_opt {
                    let x_ref = &cpu_x_f32;
                    let n_workers = cpu_threads.max(1).min(cpu_cold.len());
                    let chunk_sz = cpu_cold.len().div_ceil(n_workers);
                    for part in cpu_cold.chunks(chunk_sz) {
                        cpu_handles.push(scope.spawn(move || {
                            let mut local = vec![0.0f32; m * h];
                            for &(tok, eid, wt, rslot) in part {
                                let sc = scales_ref[layer * num_e + eid];
                                let off = (rslot as usize) * lay.total_bytes;
                                eval_cpu_nvfp4_expert_f32(
                                    &x_ref[tok * h..(tok + 1) * h],
                                    &ram_pool[off..off + lay.total_bytes],
                                    &lay,
                                    sc.gate_s2,
                                    sc.up_s2,
                                    sc.down_s2,
                                    wt,
                                    &mut local[tok * h..(tok + 1) * h],
                                );
                            }
                            local
                        }));
                    }
                }
            }

            // Double-buffered PCIe Gen5 streaming on GPU for unique cold experts (RAM + parallel Disk pread)!
            for (wave_idx, chunk) in unique_cold.chunks(half_stage).enumerate() {
                let bank = (wave_idx + 1) & 1; // start on bank 1 so bank 0 hot-slot meta stays untouched
                let has_disk = chunk.iter().any(|x| matches!(x.1, ColdSrc::Disk(_)));
                if bank_in_flight[bank] {
                    if has_disk {
                        // Sync host before overwriting `disk_stage_pin[bank]`!
                        gpu_ref.compute_done[bank].synchronize()?;
                    } else {
                        gpu_ref.dma.wait_event(&gpu_ref.compute_done[bank])?;
                    }
                }
                // Parallel `pread` for any Disk experts in this wave before queuing DMA H2D!
                if has_disk {
                    let pin = scratch_ref.disk_stage_pin[bank].as_mut_slice();
                    let mut disk_tasks: Vec<(u32, &mut [u8])> = Vec::new();
                    let mut rest = pin;
                    for (_, src, _) in chunk.iter() {
                        let (slot_buf, tail) = rest.split_at_mut(rec_bytes);
                        rest = tail;
                        if let ColdSrc::Disk(dslot) = *src {
                            disk_tasks.push((dslot, slot_buf));
                        }
                    }
                    if disk_tasks.len() == 1 {
                        let (dslot, buf) = disk_tasks.pop().unwrap();
                        weights_ref.read_disk_expert(dslot, buf)?;
                    } else {
                        let dfiles = &weights_ref.disk_shard_files;
                        let drefs = &weights_ref.disk_expert_refs;
                        let lay_ref = &weights_ref.expert_layout;
                        std::thread::scope(|io_scope| -> EResult<()> {
                            let mut handles = Vec::with_capacity(disk_tasks.len());
                            for (dslot, buf) in disk_tasks {
                                handles.push(io_scope.spawn(move || {
                                    Qwen4Weights::read_disk_expert_parts(
                                        lay_ref, dfiles, drefs, dslot, buf,
                                    )
                                }));
                            }
                            for h in handles {
                                h.join().expect("disk pread thread panicked")?;
                            }
                            Ok(())
                        })?;
                    }
                }
                let bank_base = scratch_ref.stage_experts.ptr()
                    + (bank * half_stage * rec_bytes) as u64;
                let mut batch = Vec::new();
                for (j, (eid, src, hits)) in chunk.iter().enumerate() {
                    let dst = bank_base + (j * rec_bytes) as u64;
                    match *src {
                        ColdSrc::Ram(rslot) => {
                            let ram_pool = ram_slice_opt.expect("ram_expert_pool present for RAM slots");
                            let off = (rslot as usize) * rec_bytes;
                            gpu_ref.h2d(dst, &ram_pool[off..off + rec_bytes], &gpu_ref.dma)?;
                        }
                        ColdSrc::Disk(_) => {
                            let pin = scratch_ref.disk_stage_pin[bank].as_slice();
                            let slice = &pin[j * rec_bytes..(j + 1) * rec_bytes];
                            gpu_ref.h2d(dst, slice, &gpu_ref.dma)?;
                        }
                    }
                    for &(tok, wt) in hits {
                        batch.push((tok, *eid, wt, dst));
                    }
                }
                gpu_ref.stage_done[bank].record(&gpu_ref.dma)?;
                gpu_ref.compute.wait_event(&gpu_ref.stage_done[bank])?;
                launch_gpu_batch(
                    bank,
                    &mut bank_in_flight,
                    scratch_ref,
                    gpu_ref,
                    qwen4_k_ref,
                    scales_ref,
                    num_e,
                    &batch,
                )?;
            }

            for handle in cpu_handles {
                let part_acc = handle.join().expect("cpu F-split worker panicked");
                for idx in 0..m * h {
                    cpu_accum[idx] += part_acc[idx];
                }
            }
            Ok(())
        })?;
        cpu_x_f32.clear();

        // Merge CPU VEX-AVX2 F-split FP32 accumulators into GPU routed_f32 if active
        if !cpu_cold.is_empty() {
            self.gpu.compute.synchronize()?;
            let mut gpu_routed = vec![0.0f32; m * h];
            let gr_bytes = unsafe {
                std::slice::from_raw_parts_mut(gpu_routed.as_mut_ptr() as *mut u8, m * h * 4)
            };
            self.gpu
                .d2h(gr_bytes, self.scratch.routed_f32.ptr(), &self.gpu.compute)?;
            self.gpu.compute.synchronize()?;
            for idx in 0..m * h {
                gpu_routed[idx] += cpu_accum[idx];
            }
            let gr_src = unsafe {
                std::slice::from_raw_parts(gpu_routed.as_ptr() as *const u8, m * h * 4)
            };
            self.gpu
                .h2d(self.scratch.routed_f32.ptr(), gr_src, &self.gpu.compute)?;
        }

        // 3. Combine routed + sigmoid(shared_gate) * shared_out -> sub_out [M, H] BF16
        self.qwen4_k.moe_combine_shared(
            &self.gpu.compute,
            self.scratch.routed_f32.ptr(),
            self.scratch.shared_out.ptr(),
            self.scratch.shared_gate_raw.ptr(),
            self.scratch.sub_out.ptr(),
            m,
            h,
        )
    }

    /// Run one target forward pass over `tokens` (`1..=PREFILL_CHUNK`) starting at `start_pos`.
    /// Launches Layer-1 async `O_DIRECT`/`pread` NVMe PLE BEFORE Layer 0 so latency is hidden!
    fn forward_target(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        capture_all_logits: bool,
    ) -> EResult<()> {
        let m = tokens.len();
        assert!((1..=PREFILL_CHUNK).contains(&m));
        let h = self.cfg.hidden_size;
        let hc_dim = self.cfg.hc_dim();
        let hc_cnt = self.cfg.hc_count;

        // 0. Launch Layer-1 async NVMe PLE prefetch IMMEDIATELY (overlapped behind Layer 0!)
        let mut ple_handle: Option<PlePrefetchHandle> = if let Some(reader) = &self.ple_reader {
            Some(reader.prefetch_async(tokens, &mut self.state.ple_ngram)?)
        } else {
            None
        };

        // 1. CPU embed_tokens BF16 lookup into pinned host buffer -> async H2D -> broadcast to 4-stream HC [M, 4, 2048]
        {
            let pin = self.scratch.emb_pin.as_mut_slice();
            let dst_u16 = unsafe {
                std::slice::from_raw_parts_mut(pin.as_mut_ptr() as *mut u16, m * h)
            };
            for (row, &tid) in tokens.iter().enumerate() {
                let src = &self.weights.embed_tokens_cpu[(tid as usize) * h..(tid as usize + 1) * h];
                dst_u16[row * h..(row + 1) * h].copy_from_slice(src);
            }
            self.gpu.h2d(
                self.scratch.emb_bf16.ptr(),
                &pin[..m * h * 2],
                &self.gpu.compute,
            )?;
        }
        self.qwen4_k.hc_broadcast_embed(
            &self.gpu.compute,
            self.scratch.emb_bf16.ptr(),
            self.scratch.streams.ptr(),
            m,
            h,
        )?;

        // 2. 40 Layers (30 GDN + 10 QSA, with Layer-1 PLE injection before Layer-1 attention)
        for l in 0..self.cfg.num_layers {
            // Layer-1 PLE: harvest async NVMe result (already finished during Layer 0!)
            if let Some(ple_w) = &self.weights.layers[l].ple {
                if let Some(handle) = ple_handle.take() {
                    let ple_bf16 = handle.wait()?;
                    let ple_bytes = unsafe {
                        std::slice::from_raw_parts(ple_bf16.as_ptr() as *const u8, ple_bf16.len() * 2)
                    };
                    self.gpu
                        .h2d(self.scratch.ple_emb.ptr(), ple_bytes, &self.gpu.compute)?;
                    // q_norm = grouped_norm(streams, norm_query), k_norm = grouped_norm(key_proj(ple), norm_key), v = value_proj(ple)
                    self.qwen4_k.hc_grouped_norm(
                        &self.gpu.compute,
                        self.scratch.streams.ptr(),
                        ple_w.norm_query.ptr(),
                        self.scratch.ple_q_norm.ptr(),
                        m,
                        h,
                        hc_cnt,
                        self.cfg.rms_norm_eps,
                    )?;
                    self.bf16.linear(
                        &self.gpu.compute,
                        ple_w.key_proj.ptr(),
                        self.scratch.ple_emb.ptr(),
                        self.scratch.ple_k_raw.ptr(),
                        m,
                        hc_dim,
                        h,
                        false,
                    )?;
                    self.qwen4_k.hc_grouped_norm(
                        &self.gpu.compute,
                        self.scratch.ple_k_raw.ptr(),
                        ple_w.norm_key.ptr(),
                        self.scratch.ple_k_norm.ptr(),
                        m,
                        h,
                        hc_cnt,
                        self.cfg.rms_norm_eps,
                    )?;
                    self.bf16.linear(
                        &self.gpu.compute,
                        ple_w.value_proj.ptr(),
                        self.scratch.ple_emb.ptr(),
                        self.scratch.ple_v.ptr(),
                        m,
                        h,
                        h,
                        false,
                    )?;
                    self.qwen4_k.ple_gate_expand(
                        &self.gpu.compute,
                        self.scratch.ple_q_norm.ptr(),
                        self.scratch.ple_k_norm.ptr(),
                        self.scratch.ple_v.ptr(),
                        self.scratch.ple_gated.ptr(),
                        m,
                        h,
                    )?;
                    // Official Qwen4MoeTextPLELayer: norm_conv BEFORE dilated conv1d(K=4, d=3) + SiLU!
                    self.qwen4_k.hc_grouped_norm(
                        &self.gpu.compute,
                        self.scratch.ple_gated.ptr(),
                        ple_w.norm_conv.ptr(),
                        self.scratch.ple_k_norm.ptr(),
                        m,
                        h,
                        hc_cnt,
                        self.cfg.rms_norm_eps,
                    )?;
                    self.qwen4_k.ple_conv1d(
                        &self.gpu.compute,
                        self.scratch.ple_k_norm.ptr(),
                        ple_w.conv1d.ptr(),
                        self.state.ple_conv_state.ptr(),
                        self.scratch.ple_conv_out.ptr(),
                        m,
                        hc_dim,
                    )?;
                    self.qwen4_k.ple_residual_add(
                        &self.gpu.compute,
                        self.scratch.streams.ptr(),
                        self.scratch.ple_gated.ptr(),
                        self.scratch.ple_conv_out.ptr(),
                        m * hc_dim,
                    )?;
                }
            }

            let lw = &self.weights.layers[l];

            // 2a. Attn / GDN Hyper-Connection pre-mix & split
            self.run_hc_pre(&lw.attn_hc, m, self.scratch.sub_in.ptr())?;

            // 2b. GDN (sigmoid gate!) or QSA (native FP4-KV + 4:1 indexer)
            let s_idx = self.state.slot_idx[l];
            match &lw.attn {
                Qwen4AttnWeights::Gdn(gdn_w) => {
                    let gst = &self.state.gdn[s_idx];
                    self.bf16.linear(
                        &self.gpu.compute,
                        gdn_w.in_proj_qkv.ptr(),
                        self.scratch.sub_in.ptr(),
                        self.scratch.gdn_qkv.ptr(),
                        m,
                        8192,
                        h,
                        false,
                    )?;
                    self.bf16.linear(
                        &self.gpu.compute,
                        gdn_w.in_proj_z.ptr(),
                        self.scratch.sub_in.ptr(),
                        self.scratch.gdn_z.ptr(),
                        m,
                        4096,
                        h,
                        false,
                    )?;
                    self.bf16.linear(
                        &self.gpu.compute,
                        gdn_w.in_proj_a.ptr(),
                        self.scratch.sub_in.ptr(),
                        self.scratch.gdn_a.ptr(),
                        m,
                        32,
                        h,
                        false,
                    )?;
                    self.bf16.linear(
                        &self.gpu.compute,
                        gdn_w.in_proj_b.ptr(),
                        self.scratch.sub_in.ptr(),
                        self.scratch.gdn_b.ptr(),
                        m,
                        32,
                        h,
                        false,
                    )?;
                    self.recurrent.qwen4_gdn_conv1d_silu(
                        &self.gpu.compute,
                        self.scratch.gdn_qkv.ptr(),
                        gdn_w.conv1d.ptr(),
                        gst.conv_state.ptr(),
                        self.scratch.gdn_qkv_conv.ptr(),
                        m,
                        8192,
                    )?;
                    self.recurrent.qwen4_gdn_recurrence(
                        &self.gpu.compute,
                        self.scratch.gdn_qkv_conv.ptr(),
                        self.scratch.gdn_a.ptr(),
                        self.scratch.gdn_b.ptr(),
                        gdn_w.a_log.ptr(),
                        gdn_w.dt_bias.ptr(),
                        gst.ssm_state.ptr(),
                        self.scratch.gdn_o.ptr(),
                        m,
                    )?;
                    // CRITICAL GOTCHA: Qwen4 GDN output gate is SIGMOID with direct norm weight w!
                    self.recurrent.qwen4_gdn_sigmoid_norm(
                        &self.gpu.compute,
                        self.scratch.gdn_o.ptr(),
                        self.scratch.gdn_z.ptr(),
                        gdn_w.norm.ptr(),
                        self.scratch.gdn_o.ptr(),
                        m,
                        self.cfg.rms_norm_eps,
                    )?;
                    self.bf16.linear(
                        &self.gpu.compute,
                        gdn_w.out_proj.ptr(),
                        self.scratch.gdn_o.ptr(),
                        self.scratch.sub_out.ptr(),
                        m,
                        h,
                        4096,
                        false,
                    )?;
                }
                Qwen4AttnWeights::Qsa(qsa_w) => {
                    self.run_qsa(qsa_w, &self.state.qsa[s_idx], m, start_pos, false)?;
                }
            }

            // 2c. Attn / GDN Hyper-Connection merge
            self.qwen4_k.hc_merge(
                &self.gpu.compute,
                self.scratch.streams.ptr(),
                self.scratch.sub_out.ptr(),
                self.scratch.hc_inject_gates.ptr(),
                m,
                h,
                hc_cnt,
            )?;

            // 2d. MoE Hyper-Connection pre-mix & split
            self.run_hc_pre(&lw.mlp_hc, m, self.scratch.sub_in.ptr())?;

            // 2e. 256E NVFP4 MoE + Sigmoid-gated BF16 Shared Expert
            let moe_ptr = &self.weights.layers[l].moe as *const Qwen4MoeDenseWeights;
            // SAFETY: `self.weights` is immutable throughout forward_target; only `self.scratch` is mutated in `run_moe`.
            self.run_moe(l, unsafe { &*moe_ptr }, m)?;

            // 2f. MoE Hyper-Connection merge
            self.qwen4_k.hc_merge(
                &self.gpu.compute,
                self.scratch.streams.ptr(),
                self.scratch.sub_out.ptr(),
                self.scratch.hc_inject_gates.ptr(),
                m,
                h,
                hc_cnt,
            )?;
        }

        // Capture last hidden streams for 1-layer MTP (`row 0 = streams[m-take]`, ..., `row take-1 = streams[m-1]`)
        if self.weights.mtp.is_some() {
            let take = m.min(MAX_VERIFY_ROWS);
            let src_off = ((m - take) * hc_dim * 2) as u64;
            self.gpu.d2d(
                self.scratch.mtp_last_streams.ptr(),
                self.scratch.streams.ptr() + src_off,
                take * hc_dim * 2,
                &self.gpu.compute,
            )?;
            self.mtp_last_row = take - 1;
        }

        // 3. Final hyper_connection_mixer (Qwen4MoeTextGatedResidual with use_combine=False) -> lm_head
        self.run_hc_pre(&self.weights.final_hc, m, self.scratch.final_hidden.ptr())?;

        if capture_all_logits {
            let rows = m.min(MAX_VERIFY_ROWS);
            self.bf16.linear(
                &self.gpu.compute,
                self.weights.lm_head.ptr(),
                self.scratch.final_hidden.ptr(),
                self.scratch.logits_f32.ptr(),
                rows,
                self.cfg.vocab_size,
                h,
                true,
            )?;
        } else {
            let last_x = self.scratch.final_hidden.ptr() + ((m - 1) * h * 2) as u64;
            self.bf16.linear(
                &self.gpu.compute,
                self.weights.lm_head.ptr(),
                last_x,
                self.scratch.logits_f32.ptr(),
                1,
                self.cfg.vocab_size,
                h,
                true,
            )?;
        }

        Ok(())
    }

    /// Populate MTP layer-0 QSA FP4 KV + 4:1 indexer cache for `next_toks.len()` positions starting at `start_pos`
    /// using the already-computed target `streams_ptr [M, 4*H]` (zero attention matmul or MoE cost!).
    fn mtp_populate_kv(&self, streams_ptr: u64, next_toks: &[u32], start_pos: usize) -> EResult<()> {
        let m = next_toks.len();
        if m == 0 {
            return Ok(());
        }
        let Some(mtp) = &self.weights.mtp else {
            return Ok(());
        };
        let Some(mtp_kv) = &self.state.mtp_qsa_kv else {
            return Ok(());
        };
        let h = self.cfg.hidden_size;
        let hc_cnt = self.cfg.hc_count;

        let mut emb_cpu = vec![0u16; m * h];
        for (row, &tid) in next_toks.iter().enumerate() {
            let src = &self.weights.embed_tokens_cpu[(tid as usize) * h..(tid as usize + 1) * h];
            emb_cpu[row * h..(row + 1) * h].copy_from_slice(src);
        }
        let emb_bytes = unsafe {
            std::slice::from_raw_parts(emb_cpu.as_ptr() as *const u8, emb_cpu.len() * 2)
        };
        self.gpu
            .h2d(self.scratch.emb_bf16.ptr(), emb_bytes, &self.gpu.compute)?;
        self.attn.rms_norm(
            &self.gpu.compute,
            self.scratch.emb_bf16.ptr(),
            mtp.pre_fc_norm_emb.ptr(),
            self.scratch.mtp_emb_norm.ptr(),
            m,
            h,
            self.cfg.rms_norm_eps,
            true,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.fc_emb.ptr(),
            self.scratch.mtp_emb_norm.ptr(),
            self.scratch.mtp_emb_proj.ptr(),
            m,
            h,
            h,
            false,
        )?;
        self.qwen4_k.hc_grouped_norm(
            &self.gpu.compute,
            streams_ptr,
            mtp.pre_fc_norm_hid.ptr(),
            self.scratch.streams_norm.ptr(),
            m,
            h,
            hc_cnt,
            self.cfg.rms_norm_eps,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.fc_hid.ptr(),
            self.scratch.streams_norm.ptr(),
            self.scratch.mtp_hid_proj.ptr(),
            m * hc_cnt,
            h,
            h,
            false,
        )?;
        self.qwen4_k.mtp_fuse_streams(
            &self.gpu.compute,
            self.scratch.mtp_emb_proj.ptr(),
            self.scratch.mtp_hid_proj.ptr(),
            self.scratch.streams.ptr(),
            m,
            h,
        )?;

        self.run_hc_pre(&mtp.attn_hc, m, self.scratch.sub_in.ptr())?;
        let q_out_n = self.cfg.num_q_heads * self.cfg.head_dim * 2;
        let kv_n = self.cfg.num_kv_heads * self.cfg.head_dim;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.qsa.q_proj.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.qsa_q_raw.ptr(),
            m,
            q_out_n,
            h,
            false,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.qsa.k_proj.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.qsa_k_raw.ptr(),
            m,
            kv_n,
            h,
            false,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.qsa.v_proj.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.qsa_v_raw.ptr(),
            m,
            kv_n,
            h,
            false,
        )?;
        self.qwen4_k.qsa_qkv_prep_fp4_store(
            &self.gpu.compute,
            self.scratch.qsa_q_raw.ptr(),
            self.scratch.qsa_k_raw.ptr(),
            self.scratch.qsa_v_raw.ptr(),
            mtp.qsa.q_norm.ptr(),
            mtp.qsa.k_norm.ptr(),
            self.scratch.qsa_q.ptr(),
            self.scratch.qsa_gate.ptr(),
            mtp_kv.k_codes.ptr(),
            mtp_kv.k_scales.ptr(),
            mtp_kv.v_codes.ptr(),
            mtp_kv.v_scales.ptr(),
            m,
            start_pos,
            self.cfg.rms_norm_eps,
            self.cfg.rope_theta,
        )?;
        let idx_n = (self.cfg.indexer_n_heads + self.cfg.indexer_kv_heads) * self.cfg.indexer_head_dim;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.qsa.index_qk_proj.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.qsa_idx_qk.ptr(),
            m,
            idx_n,
            h,
            false,
        )?;
        self.qwen4_k.qsa_indexer_prep(
            &self.gpu.compute,
            self.scratch.qsa_idx_qk.ptr(),
            mtp.qsa.idx_q_ln.ptr(),
            mtp.qsa.idx_k_ln.ptr(),
            self.scratch.qsa_idx_q.ptr(),
            mtp_kv.idx_k_tail.ptr(),
            mtp_kv.idx_k_blocks.ptr(),
            m,
            start_pos,
            self.cfg.rms_norm_eps,
            self.cfg.rope_theta,
        )
    }

    /// Draft 1 speculative token via 1-layer BF16 MTP using row `stream_row` of `mtp_last_streams`
    /// at KV position `kv_pos` (`= self.pos - 1`), predicting the token at `kv_pos + 2` (`= self.pos + 1`).
    fn draft_mtp_token(
        &self,
        stream_row: usize,
        next_tok: u32,
        kv_pos: usize,
        sample_step: u64,
        scfg: SampleConfig,
    ) -> EResult<Option<u32>> {
        let Some(mtp) = &self.weights.mtp else {
            return Ok(None);
        };
        let Some(mtp_kv) = &self.state.mtp_qsa_kv else {
            return Ok(None);
        };
        let logits = self.run_mtp_forward_logits(mtp, mtp_kv, stream_row, next_tok, kv_pos)?;
        Ok(Some(sample_shared_gumbel(&logits, sample_step, scfg)))
    }

    fn run_mtp_forward_logits(
        &self,
        mtp: &crate::weights::Qwen4MtpWeights,
        mtp_kv: &QsaLayerKv,
        stream_row: usize,
        next_tok: u32,
        kv_pos: usize,
    ) -> EResult<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let hc_cnt = self.cfg.hc_count;
        let hc_dim = self.cfg.hc_dim();
        let i = self.cfg.moe_intermediate_size;

        // 1. Embed next_tok + 1+w RMSNorm -> fc_emb; grouped 1+w RMSNorm(last_streams[stream_row]) -> fc_hid -> fuse
        let src_emb = &self.weights.embed_tokens_cpu[(next_tok as usize) * h..(next_tok as usize + 1) * h];
        let emb_bytes = unsafe { std::slice::from_raw_parts(src_emb.as_ptr() as *const u8, h * 2) };
        self.gpu
            .h2d(self.scratch.emb_bf16.ptr(), emb_bytes, &self.gpu.compute)?;
        self.attn.rms_norm(
            &self.gpu.compute,
            self.scratch.emb_bf16.ptr(),
            mtp.pre_fc_norm_emb.ptr(),
            self.scratch.mtp_emb_norm.ptr(),
            1,
            h,
            self.cfg.rms_norm_eps,
            true,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.fc_emb.ptr(),
            self.scratch.mtp_emb_norm.ptr(),
            self.scratch.mtp_emb_proj.ptr(),
            1,
            h,
            h,
            false,
        )?;
        let hid_ptr = self.scratch.mtp_last_streams.ptr() + (stream_row * hc_dim * 2) as u64;
        self.qwen4_k.hc_grouped_norm(
            &self.gpu.compute,
            hid_ptr,
            mtp.pre_fc_norm_hid.ptr(),
            self.scratch.streams_norm.ptr(),
            1,
            h,
            hc_cnt,
            self.cfg.rms_norm_eps,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.fc_hid.ptr(),
            self.scratch.streams_norm.ptr(),
            self.scratch.mtp_hid_proj.ptr(),
            hc_cnt,
            h,
            h,
            false,
        )?;
        self.qwen4_k.mtp_fuse_streams(
            &self.gpu.compute,
            self.scratch.mtp_emb_proj.ptr(),
            self.scratch.mtp_hid_proj.ptr(),
            self.scratch.streams.ptr(),
            1,
            h,
        )?;

        // 2. MTP QSA using MTP's own trained indexer & populated FP4 KV cache
        self.run_hc_pre(&mtp.attn_hc, 1, self.scratch.sub_in.ptr())?;
        self.run_qsa(&mtp.qsa, mtp_kv, 1, kv_pos, false)?;
        self.qwen4_k.hc_merge(
            &self.gpu.compute,
            self.scratch.streams.ptr(),
            self.scratch.sub_out.ptr(),
            self.scratch.hc_inject_gates.ptr(),
            1,
            h,
            hc_cnt,
        )?;

        // 3. MTP BF16 MoE (top-8 experts streamed from pinned DDR5 + shared expert)
        self.run_hc_pre(&mtp.mlp_hc, 1, self.scratch.sub_in.ptr())?;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.moe.router_gate.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.router_logits.ptr(),
            1,
            self.cfg.num_experts,
            h,
            true,
        )?;
        self.qwen4_k.moe_router_topk8(
            &self.gpu.compute,
            self.scratch.router_logits.ptr(),
            self.scratch.top_ids.ptr(),
            self.scratch.top_weights.ptr(),
            1,
        )?;
        let mut h_ids = [0i32; 8];
        let mut h_wts = [0.0f32; 8];
        unsafe {
            self.gpu.d2h(
                std::slice::from_raw_parts_mut(h_ids.as_mut_ptr() as *mut u8, 32),
                self.scratch.top_ids.ptr(),
                &self.gpu.compute,
            )?;
            self.gpu.d2h(
                std::slice::from_raw_parts_mut(h_wts.as_mut_ptr() as *mut u8, 32),
                self.scratch.top_weights.ptr(),
                &self.gpu.compute,
            )?;
        }
        // Shared expert
        let sf = self.cfg.shared_expert_intermediate_size;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.moe.shared_gate.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.shared_gate_raw.ptr(),
            1,
            1,
            h,
            false,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.moe.shared_gate_proj.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.shared_gu.ptr(),
            1,
            sf,
            h,
            false,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.moe.shared_up_proj.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.shared_gu.ptr() + (sf * 2) as u64,
            1,
            sf,
            h,
            false,
        )?;
        self.attn.swiglu_bf16(
            &self.gpu.compute,
            self.scratch.shared_gu.ptr(),
            self.scratch.shared_mid.ptr(),
            1,
            sf,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.moe.shared_down_proj.ptr(),
            self.scratch.shared_mid.ptr(),
            self.scratch.shared_out.ptr(),
            1,
            h,
            sf,
            false,
        )?;
        self.gpu.compute.synchronize()?;

        // Stream each of the 8 active BF16 MTP experts from pinned DDR5 (`6 MiB/expert = 48 MiB total`)
        let gu_bytes_per_exp = 2 * i * h * 2;
        let dn_bytes_per_exp = h * i * 2;
        let mut accum_f32 = vec![0.0f32; h];
        let mut exp_out_f32 = vec![0.0f32; h];
        let gu_slice = mtp.experts_gate_up_ram.as_slice();
        let dn_slice = mtp.experts_down_ram.as_slice();

        for r in 0..8 {
            let eid = h_ids[r] as usize;
            let wt = h_wts[r];
            self.gpu.h2d(
                self.scratch.mtp_exp_gu_stage.ptr(),
                &gu_slice[eid * gu_bytes_per_exp..(eid + 1) * gu_bytes_per_exp],
                &self.gpu.compute,
            )?;
            self.gpu.h2d(
                self.scratch.mtp_exp_dn_stage.ptr(),
                &dn_slice[eid * dn_bytes_per_exp..(eid + 1) * dn_bytes_per_exp],
                &self.gpu.compute,
            )?;
            self.bf16.linear(
                &self.gpu.compute,
                self.scratch.mtp_exp_gu_stage.ptr(),
                self.scratch.sub_in.ptr(),
                self.scratch.shared_gu.ptr(),
                1,
                2 * i,
                h,
                false,
            )?;
            self.attn.swiglu_bf16(
                &self.gpu.compute,
                self.scratch.shared_gu.ptr(),
                self.scratch.shared_mid.ptr(),
                1,
                i,
            )?;
            self.bf16.linear(
                &self.gpu.compute,
                self.scratch.mtp_exp_dn_stage.ptr(),
                self.scratch.shared_mid.ptr(),
                self.scratch.routed_f32.ptr(),
                1,
                h,
                i,
                true,
            )?;
            unsafe {
                self.gpu.d2h(
                    std::slice::from_raw_parts_mut(exp_out_f32.as_mut_ptr() as *mut u8, h * 4),
                    self.scratch.routed_f32.ptr(),
                    &self.gpu.compute,
                )?;
            }
            self.gpu.compute.synchronize()?;
            for d in 0..h {
                accum_f32[d] += wt * exp_out_f32[d];
            }
        }
        unsafe {
            self.gpu.h2d(
                self.scratch.routed_f32.ptr(),
                std::slice::from_raw_parts(accum_f32.as_ptr() as *const u8, h * 4),
                &self.gpu.compute,
            )?;
        }
        self.qwen4_k.moe_combine_shared(
            &self.gpu.compute,
            self.scratch.routed_f32.ptr(),
            self.scratch.shared_out.ptr(),
            self.scratch.shared_gate_raw.ptr(),
            self.scratch.sub_out.ptr(),
            1,
            h,
        )?;
        self.qwen4_k.hc_merge(
            &self.gpu.compute,
            self.scratch.streams.ptr(),
            self.scratch.sub_out.ptr(),
            self.scratch.hc_inject_gates.ptr(),
            1,
            h,
            hc_cnt,
        )?;

        // 4. MTP final HC mixer -> shared lm_head -> sample draft token
        self.run_hc_pre(&mtp.final_hc, 1, self.scratch.final_hidden.ptr())?;
        self.bf16.linear(
            &self.gpu.compute,
            self.weights.lm_head.ptr(),
            self.scratch.final_hidden.ptr(),
            self.scratch.logits_f32.ptr(),
            1,
            self.cfg.vocab_size,
            h,
            true,
        )?;
        self.download_logits(1)
    }

    fn download_logits(&self, rows: usize) -> EResult<Vec<f32>> {
        let n = rows * self.cfg.vocab_size;
        let mut out = vec![0.0f32; n];
        let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
        self.gpu
            .d2h(dst, self.scratch.logits_f32.ptr(), &self.gpu.compute)?;
        self.gpu.compute.synchronize()?;
        Ok(out)
    }

    /// Snapshot GDN + PLE recurrent state before speculative 2-token verify so rejection restores exact state!
    fn snapshot_recurrent_state(&self) -> EResult<RecurrentSnapshot> {
        self.gpu.compute.synchronize()?;
        let mut gdn_snaps = Vec::with_capacity(self.state.gdn.len());
        for g in &self.state.gdn {
            let mut cs = vec![0u8; g.conv_state.len()];
            let mut ss = vec![0u8; g.ssm_state.len()];
            g.conv_state.copy_to_host(&mut cs)?;
            g.ssm_state.copy_to_host(&mut ss)?;
            gdn_snaps.push((cs, ss));
        }
        let mut ple_c = vec![0u8; self.state.ple_conv_state.len()];
        self.state.ple_conv_state.copy_to_host(&mut ple_c)?;
        Ok(RecurrentSnapshot {
            gdn: gdn_snaps,
            ple_conv: ple_c,
            ple_ngram: self.state.ple_ngram,
        })
    }

    fn restore_recurrent_state(&mut self, snap: &RecurrentSnapshot) -> EResult<()> {
        for (g, (cs, ss)) in self.state.gdn.iter().zip(snap.gdn.iter()) {
            g.conv_state.copy_from_host(cs)?;
            g.ssm_state.copy_from_host(ss)?;
        }
        self.state.ple_conv_state.copy_from_host(&snap.ple_conv)?;
        self.state.ple_ngram = snap.ple_ngram;
        Ok(())
    }
}

impl ModelRunner for Qwen4Runner {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn max_context(&self) -> usize {
        self.runner_cfg.ctx
    }

    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        self.tokenizer.clone()
    }

    fn prefill_tokens(&mut self, prompt_ids: &[u32]) -> EResult<usize> {
        if prompt_ids.is_empty() {
            return Err("empty prompt".into());
        }
        if prompt_ids.len() > self.runner_cfg.ctx {
            return Err(format!(
                "prompt len {} exceeds ctx {}",
                prompt_ids.len(),
                self.runner_cfg.ctx
            )
            .into());
        }
        self.reset_sequence()?;
        let mut pos = 0usize;
        while pos < prompt_ids.len() {
            let end = (pos + PREFILL_CHUNK).min(prompt_ids.len());
            self.forward_target(&prompt_ids[pos..end], pos, false)?;
            // Populate MTP FP4 KV cache for all positions in this chunk whose next token is already known!
            if self.weights.mtp.is_some() && pos + 1 < prompt_ids.len() {
                let next_end = (end + 1).min(prompt_ids.len());
                let next_slice = &prompt_ids[pos + 1..next_end];
                if !next_slice.is_empty() {
                    self.mtp_populate_kv(self.scratch.streams.ptr(), next_slice, pos)?;
                }
            }
            pos = end;
        }
        self.pos = pos;
        Ok(pos)
    }

    fn prefill_logits(&mut self, prompt_ids: &[u32]) -> EResult<Vec<f32>> {
        self.prefill_tokens(prompt_ids)?;
        self.download_logits(1)
    }

    fn generate_stream_summary(
        &mut self,
        prompt_ids: &[u32],
        opts: &GenOptions,
        on_token: &mut dyn FnMut(&GeneratedToken) -> bool,
    ) -> EResult<GenerationSummary> {
        let _affinity = InferenceAffinity::enter();
        let t_prefill = Instant::now();
        self.prefill_tokens(prompt_ids)?;
        let prefill_logits = self.download_logits(1)?;
        let prefill_secs = t_prefill.elapsed().as_secs_f64();

        let scfg = SampleConfig {
            temperature: opts.temperature,
            top_k: 0,
            top_p: opts.top_p,
            min_p: 0.0,
            seed: opts.seed,
        };
        let eos_ids = self.tokenizer.eos_token_ids().to_vec();
        let use_mtp = opts.use_mtp.unwrap_or(self.runner_cfg.use_mtp) && self.weights.mtp.is_some();

        let mut emitted: Vec<u32> = Vec::with_capacity(opts.max_tokens);
        let mut out_text = String::new();
        let mut finish = GenFinish::Length;

        let t_decode = Instant::now();
        let mut next_tok = sample_shared_gumbel(&prefill_logits, self.pos as u64, scfg);

        let tok_ref = Arc::clone(&self.tokenizer);
        let push_token = |tok: u32,
                          emitted: &mut Vec<u32>,
                          out_text: &mut String,
                          finish: &mut GenFinish,
                          on_token: &mut dyn FnMut(&GeneratedToken) -> bool|
         -> EResult<bool> {
            emitted.push(tok);
            let piece = tok_ref.decode(&[tok], true)?;
            out_text.push_str(&piece);
            if eos_ids.contains(&tok) {
                *finish = GenFinish::Stop;
                return Ok(false);
            }
            let keep = on_token(&GeneratedToken { id: tok, text: piece });
            if !keep {
                *finish = GenFinish::Cancelled;
                return Ok(false);
            }
            Ok(emitted.len() < opts.max_tokens)
        };

        if opts.max_tokens > 0
            && !push_token(next_tok, &mut emitted, &mut out_text, &mut finish, on_token)?
        {
            return Ok(GenerationSummary {
                tokens: emitted,
                text: out_text,
                prompt_tokens: prompt_ids.len(),
                cached_tokens: 0,
                decode_tokens: 1,
                prefill_secs,
                decode_secs: t_decode.elapsed().as_secs_f64(),
                used_spec: use_mtp,
                finish,
            });
        }

        while emitted.len() < opts.max_tokens && self.pos + 2 <= self.runner_cfg.ctx {
            if use_mtp {
                // Draft 1 token with 1-layer MTP at kv_pos = self.pos - 1, predicting step self.pos + 1!
                if let Some(draft_tok) = self.draft_mtp_token(
                    self.mtp_last_row,
                    next_tok,
                    self.pos - 1,
                    (self.pos + 1) as u64,
                    scfg,
                )? {
                    self.total_drafts += 1;
                    let snap = self.snapshot_recurrent_state()?;
                    self.forward_target(&[next_tok, draft_tok], self.pos, true)?;
                    let logits2 = self.download_logits(2)?;
                    let v = self.cfg.vocab_size;
                    let t1 = sample_shared_gumbel(&logits2[0..v], (self.pos + 1) as u64, scfg);
                    if t1 == draft_tok {
                        // Accepted! Populate MTP KV for pos (streams[pos] + draft_tok), emit draft_tok + bonus t2!
                        self.total_accepted += 1;
                        self.mtp_populate_kv(
                            self.scratch.mtp_last_streams.ptr(),
                            &[draft_tok],
                            self.pos,
                        )?;
                        self.pos += 2;
                        if !push_token(draft_tok, &mut emitted, &mut out_text, &mut finish, on_token)? {
                            break;
                        }
                        let t2 = sample_shared_gumbel(&logits2[v..2 * v], self.pos as u64, scfg);
                        next_tok = t2;
                        if !push_token(next_tok, &mut emitted, &mut out_text, &mut finish, on_token)? {
                            break;
                        }
                        continue;
                    } else {
                        // Rejected: restore recurrent state and advance cleanly by 1 token (`next_tok`)
                        self.restore_recurrent_state(&snap)?;
                        self.forward_target(&[next_tok], self.pos, false)?;
                        self.pos += 1;
                        next_tok = t1;
                        if !push_token(next_tok, &mut emitted, &mut out_text, &mut finish, on_token)? {
                            break;
                        }
                        continue;
                    }
                }
            }

            // Standard 1-token decode step
            self.forward_target(&[next_tok], self.pos, false)?;
            self.pos += 1;
            let logits = self.download_logits(1)?;
            next_tok = sample_shared_gumbel(&logits, self.pos as u64, scfg);
            if !push_token(next_tok, &mut emitted, &mut out_text, &mut finish, on_token)? {
                break;
            }
        }

        let decode_secs = t_decode.elapsed().as_secs_f64();
        let decode_tokens = emitted.len();
        Ok(GenerationSummary {
            tokens: emitted,
            text: out_text,
            prompt_tokens: prompt_ids.len(),
            cached_tokens: 0,
            decode_tokens,
            prefill_secs,
            decode_secs,
            used_spec: use_mtp,
            finish,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nemochonk_store::nvfp4_cpu::nvfp4_matmul_f32_scalar;

    #[test]
    fn cpu_nvfp4_routed_expert_swiglu_matches_scalar_reference() {
        let lay = Qwen4ExpertLayout {
            gate_codes: 0,
            gate_scales: 32 * 32,
            up_codes: 32 * 32 + 32 * 4,
            up_scales: 2 * (32 * 32) + 32 * 4,
            down_codes: 2 * (32 * 32 + 32 * 4),
            down_scales: 2 * (32 * 32 + 32 * 4) + 64 * 16,
            total_bytes: 2 * (32 * 32 + 32 * 4) + 64 * 16 + 64 * 2,
            h_dim: 64,
            i_dim: 32,
        };
        let mut rec = vec![0u8; lay.total_bytes];
        for (idx, b) in rec.iter_mut().enumerate() {
            *b = ((idx * 37 + 13) % 0x60 + 0x10) as u8;
        }
        let x: Vec<f32> = (0..64i32).map(|k| ((k % 11) - 5) as f32 * 0.25).collect();
        let mut fast = vec![0.0f32; 64];
        eval_cpu_nvfp4_expert_f32(&x, &rec, &lay, 0.125, 0.25, 0.5, 0.35, &mut fast);

        // Scalar reference
        let mut g = vec![0.0f32; 32];
        let mut u = vec![0.0f32; 32];
        nvfp4_matmul_f32_scalar(
            &x,
            &rec[lay.gate_codes..lay.gate_scales],
            &rec[lay.gate_scales..lay.up_codes],
            0.125,
            1,
            32,
            64,
            &mut g,
        );
        nvfp4_matmul_f32_scalar(
            &x,
            &rec[lay.up_codes..lay.up_scales],
            &rec[lay.up_scales..lay.down_codes],
            0.25,
            1,
            32,
            64,
            &mut u,
        );
        for idx in 0..32 {
            g[idx] = silu_f32(g[idx]) * u[idx];
        }
        let mut d = vec![0.0f32; 64];
        nvfp4_matmul_f32_scalar(
            &g,
            &rec[lay.down_codes..lay.down_scales],
            &rec[lay.down_scales..lay.total_bytes],
            0.5,
            1,
            64,
            32,
            &mut d,
        );
        for idx in 0..64 {
            let expected = 0.35 * d[idx];
            assert!((fast[idx] - expected).abs() <= 1e-4 * expected.abs().max(1.0));
        }
    }

    #[test]
    fn qwen4_router_softmax_topk8_renorm_reference() {
        let mut logits = vec![0.0f32; 256];
        for (i, v) in logits.iter_mut().enumerate() {
            *v = ((i as f32) * 0.17).sin();
        }
        // Tie at indices 5 and 9 -> lower ID 5 must rank ahead
        logits[5] = 4.0;
        logits[9] = 4.0;

        let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&v| (v - max_v).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let mut probs: Vec<(usize, f32)> = exps.iter().enumerate().map(|(i, &e)| (i, e / sum)).collect();
        probs.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        probs.truncate(8);
        assert_eq!(probs[0].0, 5);
        assert_eq!(probs[1].0, 9);
        let wsum: f32 = probs.iter().map(|p| p.1).sum();
        let renorm: Vec<f32> = probs.iter().map(|p| p.1 / wsum).collect();
        assert!((renorm.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn real_qwen4_config_and_tokenizer_compat_load() {
        let model_dir = Path::new("/home/ilyaas/models/Qwen4-35B-A3B-NVFP4");
        if !model_dir.join("config.json").exists() {
            return;
        }
        let cfg = Qwen4Config::load(model_dir).unwrap();
        assert_eq!(cfg.num_layers, 40);
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.hc_count, 4);
        assert_eq!(cfg.hc_lowrank, 256);
        assert_eq!(cfg.ple_layer_idx(), Some(1));
        assert_eq!(cfg.vocab_size, 248_320);

        let tok_path = resolve_qwen4_tokenizer_path(model_dir);
        assert!(tok_path.exists(), "missing resolved tokenizer at {tok_path:?}");
        let tok = HfBpe::from_file(
            &tok_path,
            HfChatDialect::ChatMlThink,
            vec![qwen4_token_ids::IM_END, qwen4_token_ids::ENDOFTEXT],
        )
        .unwrap();
        let ids = tok.encode("What is 17 * 29?");
        assert!(!ids.is_empty());
        let decoded = tok.decode(&ids, true).unwrap();
        assert_eq!(decoded, "What is 17 * 29?");
    }
}
