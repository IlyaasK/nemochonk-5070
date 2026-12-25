//! Ternary-Bonsai-2.5-27B (`PTQ1_0` + `FWHT_1024` + `Q4_0` MTP) RTX 5070 runner.
//!
//! Hillclimb Round 2 Architecture:
//! - 100% VRAM-resident weights (`5.80 GiB` on RTX 5070 12 GB, 0 PCIe traffic during decode!)
//! - Unified Blackwell 572.4 TF `OMMA.SF` (`m16n8k64` FP4 Tensor Core) for ALL `M = 1..512`:
//!   - `M = 1..8`: Split-K 4-warp `bonsai_ptq1_0_decode_ommasf_kernel` (ZERO `dp4a` bottleneck ->
//!     `M = 1..6` all run at full GDDR7 memory bandwidth!)
//!   - `M > 8`: High-intensity double-buffered `64 N x 128 M` `bonsai_ptq1_0_prefill_ommasf_kernel`
//! - Fused 1-pass `FWHT_1024 -> NVFP4` and fused `SwiGLU + FWHT_1024 -> NVFP4`
//! - `N_K = 32` bank-conflict-free BF16 MMA FlashAttention-2 (`D = 256`) + 4x ILP GDN recurrence
//! - Vectorized `Q4_0` `dp4a` decode + `64 N x 64 M` BF16 MMA prefill for `blk.64.*` MTP
//! - Contiguous 2-call GDN snapshot rollback + Zero-Sync Single-Graph Chained MTP + Verify!

use crate::config::BonsaiConfig;
use crate::gguf::GgufFile;
use crate::kernels::{
    BonsaiLayerDesc, BonsaiMegaWork, TernarySm120Kernels, ARGMAX_PROB_PARTS,
    ARGMAX_PROB_PART_BYTES, GDN_RING_SLOTS, GQA_IMMA_TILE_BYTES, Q8_BLOCK_BYTES, Q8_BLOCK_ELEMS,
};
use crate::tokenizer::BonsaiTokenizer;
use crate::weights::{BonsaiWeights, FullAttnLayerWeights, GdnLayerWeights, TrunkLayerWeights};
use nemochonk_cuda as cuda;
use nemochonk_cuda::{CaptureMode, DeviceBuf};
use nemochonk_kernels::attn::{KvCodecState, KvcTab, KVC_DEFAULT_STRIDE};
use nemochonk_kernels::{AttnSm120Kernels, GpuContext};
use nemochonk_runtime::{
    gumbel::{sample_shared_gumbel, SampleConfig},
    DecodeGraphs, EResult, GenFinish, GenOptions, GeneratedToken, GenerationSummary,
    InferenceAffinity, ModelRunner,
};
use nemochonk_tokenizer::Tokenizer;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const PREFILL_CHUNK: usize = 1024;
const MAX_VERIFY_M: usize = 6; // 1 anchor + up to 5 MTP drafts (all fit in 1 N=8 OMMA.SF tile!)
const MAX_MTP_DRAFTS: usize = MAX_VERIFY_M - 1;
const GQA_DECODE_SPLITS: usize = 32;
const GQA_IMMA_MAX_TILES: usize = 512; // 512 * 64 = 32,768 tokens -> 65.50 MiB workspace (keeps FA4 2D-TMA active up to 32K!)

// DecodeGraphs segment IDs
const GRAPH_TRUNK: u8 = 1;
const GRAPH_TRUNK_GREEDY_M1: u8 = 2;
const GRAPH_MTP_STEP0: u8 = 3;
const GRAPH_MTP_CHAIN: u8 = 4;
const GRAPH_MTP_ROUND_GREEDY: u8 = 5;
const GRAPH_MTP_REFRESH: u8 = 6;

// Exact M=1 DRAM traffic for Ternary-Bonsai-2.5-27B (verified against GGUF tensor sizes).
pub const BONSAI_M1_EXACT_DRAM_BYTES: f64 = 6_006_590_000.0; // 5,704.60 MB weights + 301.99 MB GDN S R+W
pub const BONSAI_GDN_PIN_SAVED_BYTES: f64 = 56_623_104.0; // 9 layers x 3.00 MiB R+W pinned in 30 MiB L2
pub const BONSAI_PEAK_OMMA_TF: f64 = 557.0;
pub const BONSAI_PEAK_QMMA_TF: f64 = 281.2;
pub const BONSAI_PEAK_HMMA_TF: f64 = 144.0;
pub const BONSAI_PEAK_DRAM_GBS: f64 = 642.7;

fn env_flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) => matches!(v.as_str(), "1" | "true" | "TRUE" | "yes" | "on"),
        Err(_) => default,
    }
}

fn env_u8(name: &str, default: u8) -> u8 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<u8>().ok())
        .unwrap_or(default)
}

fn env_kv_codec() -> u8 {
    match std::env::var("NEMOCHONK_KV_CODEC")
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "off" | "bf16" | "0" => 0,
        "eg" | "exp-golomb" | "expgolomb" | "2" => 2,
        _ => 1, // Default: lossless 12-bit e4m7 (-24.8% KV VRAM, +33% ctx, +7.5..+9.8% @ 15K!)
    }
}

/// Runtime A/B toggles for Ternary-Bonsai R2 kernels (env-configurable, defaults = R2 best).
#[derive(Debug, Clone, Copy)]
pub struct BonsaiR2Flags {
    pub tma_v3: bool,
    pub tma_v4: bool,
    /// `0` = off, `1` = `v5_exact`, `2` = `v5_ue4m3`, `3` = `v3_ue4m3` (default), `4` = `v3_ue4m3_lut`.
    pub tma_v5: u8,
    /// `0` = off, `1` = `v1_fp8`, `2` = `v3_bf16`, `3` = `v5_exact_fp8`, `4` = `v5_ue4m3_fp8`, `5` = `v3_ue4m3_fp8` (default), `6` = `v3_ue4m3_lut_fp8`.
    pub tma_swiglu_mode: u8,
    /// `0` = IMMA, `1` = old `fp8_fa2`, `2` = `fa4_w16_tma_d256` (3-stage 2D-TMA, 0 spills, default).
    pub fp8_fa2: u8,
    pub efl2_decode: bool,
    pub ld16_decode: bool,
    pub splitk2_ffn_down: bool,
    pub splitk3: bool,
    pub nt8_decode: bool,
    /// `0` = default, `1` = `nt8`, `2` = `nt8_u2` (7 CTAs/SM), `3` = `nt8_st4`, `4` = `ld16_p2`, `5` = `lowb`, `6` = `ld16_p2_lowb`.
    pub k48_mode: u8,
    /// `0` = default, `1` = `nt8`, `2` = `nt8_st4`, `3` = `ld16_p2`, `4` = `smem16`, `5` = `smem16_lowb`, `6` = `ld16_p2_lowb`.
    pub k136_mode: u8,
    pub par5_norm: bool,
    /// `0` = `gdn_fused`, `1` = `gdn_mega`, `2` = `gdn_mega_v2` (512t exact, race-free `save_snaps`, default), `3` = `gdn_fused_v2`.
    pub gdn_mode: u8,
    pub gqa_single: bool,
    pub triple_qkv: bool,
    pub triple_lowb: bool,
    pub bf16tc_ab: bool,
    pub gdn_prep_fast: bool,
    pub q4_st3: bool,
    pub q4_v2: bool,
    pub q4_v3: bool,
    pub q4_v4: bool,
    pub q4_mxfp8: bool,
    pub persisting_l2: bool,
    pub rep_4x: bool,
    pub megakernel: bool,
    /// `0` = BF16 KV (default), `1` = lossless 12-bit `e4m7` (-24.8% KV VRAM/BW),
    /// `2` = `e4m7` + bidirectional Exp-Golomb (`NEMOCHONK_KV_CODEC=off|e4m7|eg`).
    pub kv_codec: u8,
    /// `0` = raw `blockIdx.x`, `1` = GPC0-harvested-first + latency, `2` = pure `fast_sm_order()`.
    pub topo_mode: u8,
}

impl BonsaiR2Flags {
    pub fn from_env() -> Self {
        let gdn_mode = match std::env::var("BONSAI_R2_GDN_MODE").ok().and_then(|v| v.parse::<u8>().ok()) {
            Some(m) => m.min(3),
            None => {
                if std::env::var("BONSAI_R2_GDN_MEGA").is_ok() {
                    u8::from(env_flag("BONSAI_R2_GDN_MEGA", false))
                } else {
                    2
                }
            }
        };
        BonsaiR2Flags {
            tma_v3: env_flag("BONSAI_R2_TMA_V3", false),
            tma_v4: env_flag("BONSAI_R2_TMA_V4", false),
            tma_v5: env_u8("BONSAI_R2_TMA_V5", 3).min(4),
            tma_swiglu_mode: env_u8("BONSAI_R2_SWIGLU", 5).min(6),
            fp8_fa2: env_u8("BONSAI_R2_FP8_FA2", 2).min(2),
            efl2_decode: env_flag("BONSAI_R2_EFL2", false),
            ld16_decode: env_flag("BONSAI_R2_LD16", false),
            splitk2_ffn_down: env_flag("BONSAI_R2_SPLITK2", false),
            splitk3: env_flag("BONSAI_R2_SPLITK3", false),
            nt8_decode: env_flag("BONSAI_R2_NT8", false),
            k48_mode: env_u8("BONSAI_R2_K48_MODE", 0).min(6),
            k136_mode: env_u8("BONSAI_R2_K136_MODE", 0).min(6),
            par5_norm: env_flag("BONSAI_R2_PAR5_NORM", true),
            gdn_mode,
            gqa_single: env_flag("BONSAI_R2_GQA_SINGLE", false),
            triple_qkv: env_flag("BONSAI_R2_TRIPLE_QKV", true),
            triple_lowb: env_flag("BONSAI_R2_TRIPLE_LOWB", false),
            bf16tc_ab: env_flag("BONSAI_R2_BF16TC_AB", false),
            gdn_prep_fast: env_flag("BONSAI_R2_GDN_PREP_FAST", true),
            q4_st3: env_flag("BONSAI_R2_Q4_ST3", false),
            q4_v2: env_flag("BONSAI_R2_Q4_V2", false),
            q4_v3: env_flag("BONSAI_R2_Q4_V3", false),
            q4_v4: env_flag("BONSAI_R2_Q4_V4", false),
            q4_mxfp8: env_flag("BONSAI_R2_Q4_MXFP8", true),
            persisting_l2: env_flag("BONSAI_R2_L2_PIN", false),
            rep_4x: env_flag("BONSAI_R2_REP4X", false),
            megakernel: env_flag("BONSAI_R2_MEGAKERNEL", false),
            kv_codec: env_kv_codec(),
            topo_mode: env_u8("BONSAI_R2_TOPO", 2).min(2), // Default: GpuTopology::fast_sm_order() (+0.95% on megakernel)
        }
    }

    pub fn r1_baseline() -> Self {
        BonsaiR2Flags {
            tma_v3: false,
            tma_v4: false,
            tma_v5: 0,
            tma_swiglu_mode: 0,
            fp8_fa2: 0,
            efl2_decode: false,
            ld16_decode: false,
            splitk2_ffn_down: false,
            splitk3: false,
            nt8_decode: false,
            k48_mode: 0,
            k136_mode: 0,
            par5_norm: false,
            gdn_mode: 0,
            gqa_single: false,
            triple_qkv: false,
            triple_lowb: false,
            bf16tc_ab: false,
            gdn_prep_fast: false,
            q4_st3: false,
            q4_v2: false,
            q4_v3: false,
            q4_v4: false,
            q4_mxfp8: false,
            persisting_l2: false,
            rep_4x: false,
            megakernel: false,
            kv_codec: 0,
            topo_mode: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BonsaiRunnerConfig {
    pub gguf_path: PathBuf,
    pub ctx: usize,
    pub use_mtp: bool,
    pub mtp_draft_n_max: usize,
    pub mtp_draft_p_min: f32,
    pub use_ommasf_prefill: bool,
    pub r2: BonsaiR2Flags,
}

impl BonsaiRunnerConfig {
    pub fn from_path(path: impl AsRef<Path>, ctx: usize, use_mtp: bool) -> EResult<Self> {
        let gguf_path = BonsaiConfig::resolve_gguf_path(path)?;
        Ok(BonsaiRunnerConfig {
            gguf_path,
            ctx,
            use_mtp,
            mtp_draft_n_max: 4,
            mtp_draft_p_min: 0.0,
            use_ommasf_prefill: true,
            r2: BonsaiR2Flags::from_env(),
        })
    }
}

/// Zero-copy 6-slot contiguous recurrent GDN state ring for all 48 GDN layers.
/// MTP speculative rollback is a pure host index advance (`0` bytes copied, `0.000 ms`!).
struct GdnStates {
    num_layers: usize,
    ring_slots: usize,
    conv_layer_bytes: usize,
    ssm_layer_bytes: usize,
    conv_ring: DeviceBuf, // [ring_slots, 48, conv_layer_bytes]
    ssm_ring: DeviceBuf,  // [ring_slots, 48, ssm_layer_bytes]
    slot_idx: Vec<usize>,
}

impl GdnStates {
    fn alloc(cfg: &BonsaiConfig, alloc_snaps: bool) -> EResult<Self> {
        let conv_layer_bytes = (cfg.ssm_conv_kernel - 1) * cfg.ssm_conv_dim * 2;
        let ssm_layer_bytes = cfg.ssm_num_v_heads * cfg.ssm_head_dim * cfg.ssm_head_dim * 4;
        let mut slot_idx = Vec::with_capacity(cfg.num_trunk_layers);
        let mut count = 0usize;
        for il in 0..cfg.num_trunk_layers {
            if cfg.is_full_attention_layer(il) {
                slot_idx.push(usize::MAX);
            } else {
                slot_idx.push(count);
                count += 1;
            }
        }
        let ring_slots = if alloc_snaps { GDN_RING_SLOTS } else { 1 };
        let conv_ring = DeviceBuf::alloc(ring_slots * count * conv_layer_bytes)?;
        let ssm_ring = DeviceBuf::alloc(ring_slots * count * ssm_layer_bytes)?;
        Ok(GdnStates {
            num_layers: count,
            ring_slots,
            conv_layer_bytes,
            ssm_layer_bytes,
            conv_ring,
            ssm_ring,
            slot_idx,
        })
    }

    #[inline]
    fn conv_ring_ptr(&self, gslot: usize) -> u64 {
        self.conv_ring.ptr() + (gslot * self.conv_layer_bytes) as u64
    }

    #[inline]
    fn ssm_ring_ptr(&self, gslot: usize) -> u64 {
        self.ssm_ring.ptr() + (gslot * self.ssm_layer_bytes) as u64
    }

    #[inline]
    fn conv_ring_stride_elems(&self) -> u64 {
        ((self.num_layers * self.conv_layer_bytes) / 2) as u64
    }

    #[inline]
    fn ssm_ring_stride_elems(&self) -> u64 {
        ((self.num_layers * self.ssm_layer_bytes) / 4) as u64
    }

    fn clear_slot0(&self, stream: &cuda::Stream) -> EResult<()> {
        let slot_conv_bytes = self.num_layers * self.conv_layer_bytes;
        let slot_ssm_bytes = self.num_layers * self.ssm_layer_bytes;
        let zero_conv = vec![0u8; slot_conv_bytes];
        let zero_ssm = vec![0u8; slot_ssm_bytes];
        cuda::memcpy_h2d_async(
            self.conv_ring.ptr(),
            zero_conv.as_ptr(),
            slot_conv_bytes,
            Some(stream),
        )?;
        cuda::memcpy_h2d_async(
            self.ssm_ring.ptr(),
            zero_ssm.as_ptr(),
            slot_ssm_bytes,
            Some(stream),
        )?;
        stream.synchronize()?;
        Ok(())
    }
}

/// Full-Attention KV cache for the 16 trunk full-attn layers + optional 1 MTP layer.
/// Supports BF16 (`kv_codec=0`), lossless 12-bit `e4m7` (`kv_codec=1`, -24.8% KV VRAM),
/// and `e4m7` + bidirectional Exp-Golomb tiles (`kv_codec=2`, with `KvCodecState::on_rewind`).
struct FullAttnKvCache {
    kv_codec: u8,
    k: Vec<DeviceBuf>,
    v: Vec<DeviceBuf>,
    k_exp: Vec<DeviceBuf>,
    v_exp: Vec<DeviceBuf>,
    eg_coded: Vec<DeviceBuf>,
    eg_state: Vec<KvCodecState>,
    slot_idx: Vec<usize>,
    mtp_k: Option<DeviceBuf>,
    mtp_v: Option<DeviceBuf>,
    mtp_k_exp: Option<DeviceBuf>,
    mtp_v_exp: Option<DeviceBuf>,
    mtp_eg_coded: Option<DeviceBuf>,
    mtp_eg_state: Option<KvCodecState>,
    eg_raw_tiles: Option<DeviceBuf>,
    kvc_tab: Option<DeviceBuf>,
}

impl FullAttnKvCache {
    fn bytes_per_tok(cfg: &BonsaiConfig, kv_codec: u8) -> usize {
        if kv_codec == 0 {
            2 * cfg.num_kv_heads * cfg.head_dim * 2
        } else {
            let e4m7 = 2 * cfg.num_kv_heads * 96 * 4 + 2 * cfg.num_kv_heads;
            if kv_codec == 2 {
                // e4m7 fallback + coded Exp-Golomb tiles (16 tiles x 5568 B per 32 tokens)
                e4m7 + (16 * KVC_DEFAULT_STRIDE as usize) / 32
            } else {
                e4m7
            }
        }
    }

    fn alloc(
        cfg: &BonsaiConfig,
        max_ctx: usize,
        has_mtp: bool,
        kv_codec: u8,
        stream: &cuda::Stream,
    ) -> EResult<Self> {
        let ctx_alloc = if kv_codec == 0 {
            max_ctx
        } else {
            max_ctx.next_multiple_of(4)
        };
        let half_bytes = if kv_codec == 0 {
            ctx_alloc * cfg.num_kv_heads * cfg.head_dim * 2
        } else {
            ctx_alloc * cfg.num_kv_heads * 96 * 4
        };
        let exp_bytes = if kv_codec == 0 {
            0
        } else {
            ctx_alloc * cfg.num_kv_heads
        };
        let eg_blocks = if kv_codec == 2 {
            max_ctx.div_ceil(32)
        } else {
            0
        };
        let eg_layer_bytes = eg_blocks * 16 * (KVC_DEFAULT_STRIDE as usize);
        let mut k = Vec::new();
        let mut v = Vec::new();
        let mut k_exp = Vec::new();
        let mut v_exp = Vec::new();
        let mut eg_coded = Vec::new();
        let mut eg_state = Vec::new();
        let mut slot_idx = Vec::with_capacity(cfg.num_trunk_layers);
        for il in 0..cfg.num_trunk_layers {
            if cfg.is_full_attention_layer(il) {
                slot_idx.push(k.len());
                k.push(DeviceBuf::alloc(half_bytes)?);
                v.push(DeviceBuf::alloc(half_bytes)?);
                if kv_codec != 0 {
                    k_exp.push(DeviceBuf::alloc(exp_bytes)?);
                    v_exp.push(DeviceBuf::alloc(exp_bytes)?);
                }
                if kv_codec == 2 {
                    eg_coded.push(DeviceBuf::alloc(eg_layer_bytes)?);
                    eg_state.push(KvCodecState::default());
                }
            } else {
                slot_idx.push(usize::MAX);
            }
        }
        let (mtp_k, mtp_v, mtp_k_exp, mtp_v_exp, mtp_eg_coded, mtp_eg_state) = if has_mtp {
            (
                Some(DeviceBuf::alloc(half_bytes)?),
                Some(DeviceBuf::alloc(half_bytes)?),
                (kv_codec != 0).then(|| DeviceBuf::alloc(exp_bytes)).transpose()?,
                (kv_codec != 0).then(|| DeviceBuf::alloc(exp_bytes)).transpose()?,
                (kv_codec == 2)
                    .then(|| DeviceBuf::alloc(eg_layer_bytes))
                    .transpose()?,
                (kv_codec == 2).then(KvCodecState::default),
            )
        } else {
            (None, None, None, None, None, None)
        };
        let (eg_raw_tiles, kvc_tab) = if kv_codec == 2 {
            // Reusable staging for up to 1024 tokens (32 blocks x 16 tiles x 6144 B = 3 MiB).
            let raw = DeviceBuf::alloc(32 * 16 * 1536 * 4)?;
            let tab = KvcTab::default_normal(KVC_DEFAULT_STRIDE);
            let tab_buf = DeviceBuf::alloc(std::mem::size_of::<KvcTab>())?;
            let tab_bytes = unsafe {
                std::slice::from_raw_parts(
                    (&tab as *const KvcTab).cast::<u8>(),
                    std::mem::size_of::<KvcTab>(),
                )
            };
            cuda::memcpy_h2d_async(tab_buf.ptr(), tab_bytes.as_ptr(), tab_bytes.len(), Some(stream))?;
            stream.synchronize()?;
            (Some(raw), Some(tab_buf))
        } else {
            (None, None)
        };
        Ok(FullAttnKvCache {
            kv_codec,
            k,
            v,
            k_exp,
            v_exp,
            eg_coded,
            eg_state,
            slot_idx,
            mtp_k,
            mtp_v,
            mtp_k_exp,
            mtp_v_exp,
            mtp_eg_coded,
            mtp_eg_state,
            eg_raw_tiles,
            kvc_tab,
        })
    }

    fn rewind_all(&mut self, pos: usize) {
        for st in &mut self.eg_state {
            st.on_rewind(pos);
        }
        if let Some(st) = &mut self.mtp_eg_state {
            st.on_rewind(pos);
        }
    }

    #[inline]
    fn k_exp_ptr(&self, kslot: usize) -> u64 {
        self.k_exp.get(kslot).map_or(0, DeviceBuf::ptr)
    }

    #[inline]
    fn v_exp_ptr(&self, kslot: usize) -> u64 {
        self.v_exp.get(kslot).map_or(0, DeviceBuf::ptr)
    }

    #[inline]
    fn mtp_k_exp_ptr(&self) -> u64 {
        self.mtp_k_exp.as_ref().map_or(0, DeviceBuf::ptr)
    }

    #[inline]
    fn mtp_v_exp_ptr(&self) -> u64 {
        self.mtp_v_exp.as_ref().map_or(0, DeviceBuf::ptr)
    }

    #[inline]
    fn mtp_eg_coded_ptr(&self) -> u64 {
        self.mtp_eg_coded.as_ref().map_or(0, DeviceBuf::ptr)
    }
}

/// Pre-allocated activation scratch arena (zero allocations inside token loops).
struct ScratchArena {
    tok_ids: DeviceBuf,      // [PREFILL_CHUNK] u32
    d_pos: DeviceBuf,        // [1] i32
    d_mtp_pos: DeviceBuf,    // [1] i32
    d_gdn_slot: DeviceBuf,   // [1] i32
    h: DeviceBuf,            // [PREFILL_CHUNK, 5120] BF16
    x_norm: DeviceBuf,       // [PREFILL_CHUNK, 5120] BF16
    x_q8: DeviceBuf,         // [MAX_VERIFY_M, 17408/32] BonsaiQ8Block
    x_fp4_codes: DeviceBuf,  // [PREFILL_CHUNK, 17408/2] u8
    x_fp4_scales: DeviceBuf, // [PREFILL_CHUNK, 17408/16] u8
    // GDN buffers
    gdn_qkv: DeviceBuf,       // [PREFILL_CHUNK, 10240] BF16
    gdn_qkv_conv: DeviceBuf,  // [PREFILL_CHUNK, 10240] BF16
    gdn_qk_norm: DeviceBuf,   // [PREFILL_CHUNK, 32, 128] F32
    gdn_log_decay: DeviceBuf, // [PREFILL_CHUNK, 48] F32
    gdn_decay: DeviceBuf,     // [PREFILL_CHUNK, 48] F32
    gdn_beta_act: DeviceBuf,  // [PREFILL_CHUNK, 48] F32
    gdn_z: DeviceBuf,         // [PREFILL_CHUNK, 6144] BF16
    gdn_alpha: DeviceBuf,     // [PREFILL_CHUNK, 48] F32
    gdn_beta: DeviceBuf,      // [PREFILL_CHUNK, 48] F32
    gdn_o: DeviceBuf,         // [PREFILL_CHUNK, 6144] BF16
    gdn_o_gated: DeviceBuf,   // [MAX_VERIFY_M, 6144] BF16 (only Q8_1 probe uses this!)
    // Full-Attn buffers
    attn_qg: DeviceBuf,      // [PREFILL_CHUNK, 12288] BF16
    attn_k: DeviceBuf,       // [PREFILL_CHUNK, 1024] BF16
    attn_v: DeviceBuf,       // [PREFILL_CHUNK, 1024] BF16
    attn_q: DeviceBuf,       // [PREFILL_CHUNK, 6144] BF16
    attn_out: DeviceBuf,     // [PREFILL_CHUNK, 6144] BF16
    gqa_kv_ws: DeviceBuf,    // [4, GQA_IMMA_MAX_TILES, GQA_IMMA_TILE_BYTES] (~32.75 MiB)
    part_out: DeviceBuf,     // [MAX_VERIFY_M, 24, GQA_DECODE_SPLITS, 256] F32
    part_m: DeviceBuf,       // [MAX_VERIFY_M, 24, GQA_DECODE_SPLITS] F32
    part_l: DeviceBuf,       // [MAX_VERIFY_M, 24, GQA_DECODE_SPLITS] F32
    // FFN + residual delta
    sub_out: DeviceBuf,      // [PREFILL_CHUNK, 5120] BF16
    ffn_gate: DeviceBuf,     // [PREFILL_CHUNK, 17408] BF16
    ffn_up: DeviceBuf,       // [PREFILL_CHUNK, 17408] BF16
    ffn_mid: DeviceBuf,      // [PREFILL_CHUNK, 17408] BF16 (used by MTP Q4_0 FFN)
    // MTP buffers
    mtp_e: DeviceBuf,        // [PREFILL_CHUNK, 5120] BF16
    mtp_concat: DeviceBuf,   // [PREFILL_CHUNK, 10240] BF16
    mtp_h: DeviceBuf,        // [PREFILL_CHUNK, 5120] BF16
    mtp_h_norm: DeviceBuf,   // [PREFILL_CHUNK, 5120] BF16
    last_h_nextn: DeviceBuf, // [1, 5120] BF16
    ver_h_nextn: DeviceBuf,  // [MAX_VERIFY_M, 5120] BF16
    // Logits & sampling
    logits_f32: DeviceBuf,   // [MAX_VERIFY_M, vocab] F32
    out_ids: DeviceBuf,      // [MAX_VERIFY_M] u32
    argmax_parts: DeviceBuf, // [ARGMAX_PROB_PARTS] ArgmaxProbPart
    argmax_id: DeviceBuf,    // [1] u32
    argmax_prob: DeviceBuf,  // [1] f32
    // R2 Opus 5.6 scratch buffers (all tiny, zero alloc inside token loop!)
    gqa_done_cnt: DeviceBuf, // [MAX_VERIFY_M * 4] u32 (zero-init once; self-resetting!)
    splitk2_part: DeviceBuf, // [3 * MAX_VERIFY_M * 5120] F32 (supports Split-K=2 & Split-K=3!)
    mega_layers: DeviceBuf,  // [64] BonsaiLayerDesc
    mega_work: DeviceBuf,    // [1] BonsaiMegaWork
    mega_bar_cnt: DeviceBuf, // [4 * 256] u32 (zero-init once; rolling L2 atomic barrier!)
    w_mxfp8_e4m3: DeviceBuf, // [max(f*h, 2*h*h)] u8 (85 MiB scratch for blk.64 Q4_0->MXFP8 prefill)
    w_mxfp8_sc: DeviceBuf,   // [max(f*h, 2*h*h)/32] u8 (2.66 MiB UE8M0 scales)
}

impl ScratchArena {
    fn alloc(cfg: &BonsaiConfig) -> EResult<Self> {
        let m_max = PREFILL_CHUNK;
        let h = cfg.hidden_size;
        let f = cfg.intermediate_size;
        let max_k = f.max(cfg.ssm_inner_size).max(2 * h);
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;

        Ok(ScratchArena {
            tok_ids: DeviceBuf::alloc(m_max * 4)?,
            d_pos: DeviceBuf::alloc(4)?,
            d_mtp_pos: DeviceBuf::alloc(4)?,
            d_gdn_slot: DeviceBuf::alloc(4)?,
            h: DeviceBuf::alloc(m_max * h * 2)?,
            x_norm: DeviceBuf::alloc(m_max * h * 2)?,
            x_q8: DeviceBuf::alloc(MAX_VERIFY_M * (max_k / Q8_BLOCK_ELEMS) * Q8_BLOCK_BYTES)?,
            x_fp4_codes: DeviceBuf::alloc(m_max * (max_k / 2))?,
            x_fp4_scales: DeviceBuf::alloc(m_max * (max_k / 16))?,
            gdn_qkv: DeviceBuf::alloc(m_max * cfg.ssm_conv_dim * 2)?,
            gdn_qkv_conv: DeviceBuf::alloc(m_max * cfg.ssm_conv_dim * 2)?,
            gdn_qk_norm: DeviceBuf::alloc(m_max * 32 * 128 * 4)?,
            gdn_log_decay: DeviceBuf::alloc(m_max * cfg.ssm_num_v_heads * 4)?,
            gdn_decay: DeviceBuf::alloc(m_max * cfg.ssm_num_v_heads * 4)?,
            gdn_beta_act: DeviceBuf::alloc(m_max * cfg.ssm_num_v_heads * 4)?,
            gdn_z: DeviceBuf::alloc(m_max * cfg.ssm_inner_size * 2)?,
            gdn_alpha: DeviceBuf::alloc(m_max * cfg.ssm_num_v_heads * 4)?,
            gdn_beta: DeviceBuf::alloc(m_max * cfg.ssm_num_v_heads * 4)?,
            gdn_o: DeviceBuf::alloc(m_max * cfg.ssm_inner_size * 2)?,
            gdn_o_gated: DeviceBuf::alloc(MAX_VERIFY_M * cfg.ssm_inner_size * 2)?,
            attn_qg: DeviceBuf::alloc(m_max * q_dim * 2 * 2)?,
            attn_k: DeviceBuf::alloc(m_max * kv_dim * 2)?,
            attn_v: DeviceBuf::alloc(m_max * kv_dim * 2)?,
            attn_q: DeviceBuf::alloc(m_max * q_dim * 2)?,
            attn_out: DeviceBuf::alloc(m_max * q_dim * 2)?,
            gqa_kv_ws: DeviceBuf::alloc(4 * GQA_IMMA_MAX_TILES * GQA_IMMA_TILE_BYTES)?,
            part_out: DeviceBuf::alloc(
                MAX_VERIFY_M * cfg.num_q_heads * GQA_DECODE_SPLITS * cfg.head_dim * 4,
            )?,
            part_m: DeviceBuf::alloc(MAX_VERIFY_M * cfg.num_q_heads * GQA_DECODE_SPLITS * 4)?,
            part_l: DeviceBuf::alloc(MAX_VERIFY_M * cfg.num_q_heads * GQA_DECODE_SPLITS * 4)?,
            sub_out: DeviceBuf::alloc(m_max * h * 2)?,
            ffn_gate: DeviceBuf::alloc(m_max * f * 2)?,
            ffn_up: DeviceBuf::alloc(m_max * f * 2)?,
            ffn_mid: DeviceBuf::alloc(m_max * f * 2)?,
            mtp_e: DeviceBuf::alloc(m_max * h * 2)?,
            mtp_concat: DeviceBuf::alloc(m_max * 2 * h * 2)?,
            mtp_h: DeviceBuf::alloc(m_max * h * 2)?,
            mtp_h_norm: DeviceBuf::alloc(m_max * h * 2)?,
            last_h_nextn: DeviceBuf::alloc(h * 2)?,
            ver_h_nextn: DeviceBuf::alloc(MAX_VERIFY_M * h * 2)?,
            logits_f32: DeviceBuf::alloc(MAX_VERIFY_M * cfg.vocab_size * 4)?,
            out_ids: DeviceBuf::alloc(MAX_VERIFY_M * 4)?,
            argmax_parts: DeviceBuf::alloc(ARGMAX_PROB_PARTS * ARGMAX_PROB_PART_BYTES)?,
            argmax_id: DeviceBuf::alloc(4)?,
            argmax_prob: DeviceBuf::alloc(4)?,
            gqa_done_cnt: DeviceBuf::alloc(MAX_VERIFY_M * 4 * 4)?,
            splitk2_part: DeviceBuf::alloc(3 * MAX_VERIFY_M * h * 4)?,
            mega_layers: DeviceBuf::alloc(cfg.num_trunk_layers * std::mem::size_of::<BonsaiLayerDesc>())?,
            mega_work: DeviceBuf::alloc(std::mem::size_of::<BonsaiMegaWork>())?,
            mega_bar_cnt: DeviceBuf::alloc(4 * 256 * 4)?,
            w_mxfp8_e4m3: DeviceBuf::alloc((f * h).max(2 * h * h))?,
            w_mxfp8_sc: DeviceBuf::alloc((f * h).max(2 * h * h) / 32)?,
        })
    }

    /// Alias fused SwiGLU FP8 output directly inside unused `ffn_gate` buffer (`0` extra VRAM!).
    #[inline]
    fn ffn_mid_fp8_ptr(&self) -> u64 {
        self.ffn_gate.ptr()
    }

    #[inline]
    fn ffn_mid_sc16_ptr(&self, f: usize) -> u64 {
        self.ffn_gate.ptr() + (PREFILL_CHUNK * f) as u64
    }
}

pub struct TernaryBonsaiRunner {
    cfg: BonsaiConfig,
    runner_cfg: BonsaiRunnerConfig,
    // Drop order: graphs -> buffers -> kernels -> GpuContext (MUST be dropped LAST!).
    graphs: DecodeGraphs,
    scratch: ScratchArena,
    kv: FullAttnKvCache,
    gdn: GdnStates,
    weights: BonsaiWeights,
    kern: TernarySm120Kernels,
    attn_kvc: Option<AttnSm120Kernels>,
    gpu: GpuContext,
    tokenizer: Arc<dyn Tokenizer>,
    pos: usize,
    gdn_slot: usize,
    sm_count: i32,
    l2_persisting_active: bool,
    mega_bar_base: [u32; 4],
    mega_bar_inc: [u32; 4],
    topo_rank_of_bx: [u8; 48],
    topo_active: bool,
    pub total_mtp_rounds: u64,
    pub total_mtp_drafts: u64,
    pub total_mtp_accepted: u64,
}

impl Drop for TernaryBonsaiRunner {
    fn drop(&mut self) {
        if self.l2_persisting_active && self.gpu.make_current().is_ok() {
            let _ = cuda::reset_persisting_l2_cache();
        }
    }
}

// SAFETY: Every public entry point calls `self.gpu.make_current()?` to bind the
// CUDA context to the calling thread before touching streams or device handles.
unsafe impl Send for TernaryBonsaiRunner {}

impl TernaryBonsaiRunner {
    pub fn load(runner_cfg: BonsaiRunnerConfig) -> EResult<Self> {
        let gguf = GgufFile::open(&runner_cfg.gguf_path)?;
        let cfg = BonsaiConfig::from_gguf(&gguf)?;
        let tokenizer = BonsaiTokenizer::from_gguf(&gguf)?.into_arc();

        let gpu = GpuContext::new()?;
        gpu.make_current()?;
        let sm_count = cuda::Device::get(0)
            .and_then(|d| d.attribute(cuda::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT))
            .unwrap_or(0);
        let l2_persisting_active = if runner_cfg.r2.persisting_l2 {
            cuda::set_persisting_l2_cache_size(30 << 20).is_ok()
        } else {
            false
        };
        let kern = TernarySm120Kernels::load()?;
        let attn_kvc = if runner_cfg.r2.kv_codec == 2 {
            Some(AttnSm120Kernels::load()?)
        } else {
            None
        };
        let mut topo_rank_of_bx = [0u8; 48];
        let mut topo_active = false;
        if runner_cfg.r2.topo_mode > 0 && sm_count == 48 {
            if let Ok(topo) = gpu.gpu_topology(0) {
                if topo.num_blocks == 48 {
                    let mut order: Vec<usize> = (0..48).collect();
                    if runner_cfg.r2.topo_mode == 1 {
                        let full_gpc = topo.gpc_sm_counts.iter().copied().max().unwrap_or(10);
                        order.sort_by_key(|&b| {
                            let gsz = topo.gpc_sm_counts[topo.gpc_of_block[b] as usize];
                            let harvested_rank = u8::from(gsz >= full_gpc);
                            (harvested_rank, topo.latency_clk_of_block[b], b)
                        });
                    } else {
                        order = topo.fast_sm_order();
                    }
                    for (rank, &bx) in order.iter().enumerate() {
                        topo_rank_of_bx[bx] = rank as u8;
                    }
                    topo_active = true;
                }
            }
        }
        let weights = BonsaiWeights::load_from_gguf(&gguf, &cfg, runner_cfg.use_mtp)?;
        let has_mtp = weights.mtp.is_some();
        let gdn = GdnStates::alloc(&cfg, has_mtp)?;
        let scratch = ScratchArena::alloc(&cfg)?;
        let mut runner_cfg = runner_cfg;
        let (vfree, _) = cuda::mem_get_info().unwrap_or((0, 0));
        let kv_layers = cfg.num_full_attn_trunk_layers() + usize::from(has_mtp);
        let bytes_per_tok = kv_layers * FullAttnKvCache::bytes_per_tok(&cfg, runner_cfg.r2.kv_codec);
        let safety_margin = 1_300_000_000usize;
        if vfree > safety_margin && bytes_per_tok > 0 {
            let max_fit = (vfree - safety_margin) / bytes_per_tok;
            if runner_cfg.ctx > max_fit {
                runner_cfg.ctx = max_fit.max(1024);
            }
        }
        let kv = FullAttnKvCache::alloc(
            &cfg,
            runner_cfg.ctx,
            has_mtp,
            runner_cfg.r2.kv_codec,
            &gpu.compute,
        )?;

        // Zero-init self-resetting atomic counters ONCE at load (0 memsets inside decode!).
        let z_done = [0u8; MAX_VERIFY_M * 4 * 4];
        let z_bar = [0u8; 4 * 256 * 4];
        cuda::memcpy_h2d_async(scratch.gqa_done_cnt.ptr(), z_done.as_ptr(), z_done.len(), Some(&gpu.compute))?;
        cuda::memcpy_h2d_async(scratch.mega_bar_cnt.ptr(), z_bar.as_ptr(), z_bar.len(), Some(&gpu.compute))?;

        // Build 64-layer descriptor table for `bonsai_decode_megakernel`.
        let mut descs = Vec::with_capacity(cfg.num_trunk_layers);
        let mut n_gdn = 0u32;
        let mut n_attn = 0u32;
        for (il, layer) in weights.layers.iter().enumerate() {
            let mut d = BonsaiLayerDesc::default();
            match layer {
                TrunkLayerWeights::Gdn(lw) => {
                    n_gdn += 1;
                    let gslot = gdn.slot_idx[il];
                    d.is_full_attn = 0;
                    d.pin_l2 = i32::from(l2_persisting_active && gslot < 9);
                    d.attn_norm = lw.attn_norm.ptr();
                    d.post_attn_norm = lw.post_attn_norm.ptr();
                    d.gdn_qkv = lw.attn_qkv.ptr();
                    d.gdn_gate = lw.attn_gate.ptr();
                    d.gdn_out = lw.ssm_out.ptr();
                    d.ssm_alpha = lw.ssm_alpha.ptr();
                    d.ssm_beta = lw.ssm_beta.ptr();
                    d.ssm_conv1d = lw.ssm_conv1d.ptr();
                    d.ssm_a = lw.ssm_a.ptr();
                    d.ssm_dt_bias = lw.ssm_dt_bias.ptr();
                    d.ssm_norm = lw.ssm_norm.ptr();
                    d.conv_ring = gdn.conv_ring_ptr(gslot);
                    d.ssm_ring = gdn.ssm_ring_ptr(gslot);
                    d.ffn_gate = lw.ffn_gate.ptr();
                    d.ffn_up = lw.ffn_up.ptr();
                    d.ffn_down = lw.ffn_down.ptr();
                }
                TrunkLayerWeights::FullAttn(lw) => {
                    n_attn += 1;
                    let kslot = kv.slot_idx[il];
                    d.is_full_attn = 1;
                    d.pin_l2 = 0;
                    d.attn_norm = lw.attn_norm.ptr();
                    d.post_attn_norm = lw.post_attn_norm.ptr();
                    d.attn_q = lw.attn_q.ptr();
                    d.attn_k = lw.attn_k.ptr();
                    d.attn_v = lw.attn_v.ptr();
                    d.attn_output = lw.attn_output.ptr();
                    d.attn_q_norm = lw.attn_q_norm.ptr();
                    d.attn_k_norm = lw.attn_k_norm.ptr();
                    d.k_cache = kv.k[kslot].ptr();
                    d.v_cache = kv.v[kslot].ptr();
                    d.k_exp = kv.k_exp_ptr(kslot);
                    d.v_exp = kv.v_exp_ptr(kslot);
                    d.ffn_gate = lw.ffn_gate.ptr();
                    d.ffn_up = lw.ffn_up.ptr();
                    d.ffn_down = lw.ffn_down.ptr();
                }
            }
            descs.push(d);
        }
        let desc_bytes = unsafe {
            std::slice::from_raw_parts(
                descs.as_ptr().cast::<u8>(),
                descs.len() * std::mem::size_of::<BonsaiLayerDesc>(),
            )
        };
        cuda::memcpy_h2d_async(
            scratch.mega_layers.ptr(),
            desc_bytes.as_ptr(),
            desc_bytes.len(),
            Some(&gpu.compute),
        )?;
        gpu.compute.synchronize()?;

        // Exact barrier count per megakernel invocation: 1 (embed) + 9*n_gdn + 11*n_attn + 2 (out_norm+lm_head).
        let total_bars = 1u32 + 9 * n_gdn + 11 * n_attn + 2;
        let mega_bar_inc = [
            total_bars.div_ceil(4) * 48,
            ((total_bars + 2) / 4) * 48,
            ((total_bars + 1) / 4) * 48,
            (total_bars / 4) * 48,
        ];

        Ok(TernaryBonsaiRunner {
            cfg,
            runner_cfg,
            graphs: DecodeGraphs::new(),
            scratch,
            kv,
            gdn,
            weights,
            kern,
            attn_kvc,
            gpu,
            tokenizer,
            pos: 0,
            gdn_slot: 0,
            sm_count,
            l2_persisting_active,
            mega_bar_base: [0; 4],
            mega_bar_inc,
            topo_rank_of_bx,
            topo_active,
            total_mtp_rounds: 0,
            total_mtp_drafts: 0,
            total_mtp_accepted: 0,
        })
    }

    pub fn config(&self) -> &BonsaiConfig {
        &self.cfg
    }

    pub fn weights_vram_bytes(&self) -> usize {
        self.weights.total_vram_bytes
    }

    pub fn has_mtp(&self) -> bool {
        self.weights.mtp.is_some()
    }

    pub fn runner_config(&self) -> &BonsaiRunnerConfig {
        &self.runner_cfg
    }

    pub fn set_use_ommasf_prefill(&mut self, enable: bool) {
        self.runner_cfg.use_ommasf_prefill = enable;
    }

    pub fn set_r2_flags(&mut self, r2: BonsaiR2Flags) {
        self.runner_cfg.r2 = r2;
        self.graphs = DecodeGraphs::new();
    }

    pub fn r2_flags(&self) -> BonsaiR2Flags {
        self.runner_cfg.r2
    }

    pub fn l2_persisting_active(&self) -> bool {
        self.l2_persisting_active
    }

    #[inline]
    fn gdn_pin_l2(&self, gslot: usize) -> bool {
        self.l2_persisting_active && self.runner_cfg.r2.persisting_l2 && gslot < 9
    }

    #[inline]
    fn rep_strides_u32(&self, m: usize, k: usize) -> (i32, i32) {
        if !self.runner_cfg.r2.rep_4x || m > MAX_VERIFY_M {
            return (0, 0);
        }
        let rc = ((m * (k / 8) + 1023) & !1023) as i32;
        let rs = ((m * (k / 64) + 1023) & !1023) as i32;
        (rc, rs)
    }

    #[inline]
    fn rep_strides_bytes(&self, m: usize, k: usize) -> (i32, i32) {
        let (rc, rs) = self.rep_strides_u32(m, k);
        (rc * 4, rs * 4)
    }

    #[inline]
    fn use_gdn_mega(&self, m: usize) -> bool {
        m <= MAX_VERIFY_M
            && (self.runner_cfg.r2.gdn_mode == 1 || self.runner_cfg.r2.gdn_mode == 2)
            && (self.runner_cfg.use_ommasf_prefill || m > 1)
            && self.gdn.ring_slots > m
    }

    #[inline]
    fn can_use_megakernel(&self) -> bool {
        self.runner_cfg.r2.megakernel && self.sm_count == 48 && self.runner_cfg.use_ommasf_prefill
    }

    pub fn set_mtp_params(&mut self, n_max: usize, p_min: f32) {
        self.runner_cfg.mtp_draft_n_max = n_max;
        self.runner_cfg.mtp_draft_p_min = p_min;
    }

    pub fn reset_stats(&mut self) {
        self.total_mtp_rounds = 0;
        self.total_mtp_drafts = 0;
        self.total_mtp_accepted = 0;
    }

    /// Measure exact CUDA-event millisecond breakdown across `M = 1, 4, 512`.
    pub fn profile_ops(&mut self, ctx_pos: usize) -> EResult<()> {
        self.gpu.make_current()?;
        let s = &self.gpu.compute;
        let ev0 = cuda::Event::new()?;
        let ev1 = cuda::Event::new()?;
        let time_fn = |f: &mut dyn FnMut() -> EResult<()>| -> EResult<f64> {
            ev0.record(s)?;
            f()?;
            ev1.record(s)?;
            ev1.synchronize()?;
            Ok(cuda::Event::elapsed_ms(&ev0, &ev1)? as f64)
        };

        let h = self.cfg.hidden_size;
        let f = self.cfg.intermediate_size;
        let conv_dim = self.cfg.ssm_conv_dim;
        let v_dim = self.cfg.ssm_inner_size;
        let q_dim = self.cfg.num_q_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;

        let gdn0 = match &self.weights.layers[0] {
            TrunkLayerWeights::Gdn(lw) => lw,
            _ => unreachable!(),
        };
        let attn3 = match &self.weights.layers[3] {
            TrunkLayerWeights::FullAttn(lw) => lw,
            _ => unreachable!(),
        };

        for &m in &[1usize, 4, 512, 1024] {
            let (rep_cb, rep_sb) = self.rep_strides_bytes(m, h);
            let (rep_fcb, rep_fsb) = self.rep_strides_bytes(m, f);
            let (rep_vcb, rep_vsb) = self.rep_strides_bytes(m, v_dim);
            let use_swiglu =
                m >= 64 && self.runner_cfg.r2.tma_swiglu_mode != 0 && self.runner_cfg.use_ommasf_prefill;
            let swiglu_mode = self.runner_cfg.r2.tma_swiglu_mode;
            self.prep_rotated_input(self.scratch.x_norm.ptr(), m, h, false, false)?;
            self.ptq1_0_linear_prepared(gdn0.ffn_gate.ptr(), self.scratch.ffn_gate.ptr(), m, f, h)?;
            s.synchronize()?;

            let t_norm = time_fn(&mut || {
                self.kern.rmsnorm_f32w(
                    s,
                    self.scratch.h.ptr(),
                    0,
                    gdn0.attn_norm.ptr(),
                    self.scratch.x_norm.ptr(),
                    m,
                    h,
                    self.cfg.rms_norm_eps,
                )
            })?;
            let t_rot_h = time_fn(&mut || {
                self.prep_rotated_input(self.scratch.x_norm.ptr(), m, h, false, false)
            })?;
            let t_rot_f = time_fn(&mut || {
                if use_swiglu && swiglu_mode == 1 {
                    self.kern.fwht1024_nvfp4_fp8(
                        s,
                        self.scratch.ffn_mid_fp8_ptr(),
                        self.scratch.ffn_mid_sc16_ptr(f),
                        self.weights.signs_17408.ptr(),
                        self.scratch.x_fp4_codes.ptr(),
                        self.scratch.x_fp4_scales.ptr(),
                        m,
                        f,
                        m >= 64,
                    )
                } else {
                    self.kern.swiglu_fwht1024_nvfp4(
                        s,
                        self.scratch.ffn_gate.ptr(),
                        self.scratch.ffn_up.ptr(),
                        self.weights.signs_17408.ptr(),
                        self.scratch.x_fp4_codes.ptr(),
                        self.scratch.x_fp4_scales.ptr(),
                        m,
                        f,
                        rep_fcb,
                        rep_fsb,
                        m >= 64,
                    )
                }
            })?;
            let t_ffn_gu = time_fn(&mut || {
                if use_swiglu && (swiglu_mode == 5 || swiglu_mode == 6) {
                    self.kern.ptq1_0_prefill_tma_swiglu_v3_ue4m3_fp8(
                        s,
                        gdn0.ffn_gate.ptr(),
                        gdn0.ffn_up.ptr(),
                        self.scratch.x_fp4_codes.ptr(),
                        self.scratch.x_fp4_scales.ptr(),
                        self.scratch.ffn_mid_fp8_ptr(),
                        self.scratch.ffn_mid_sc16_ptr(f),
                        m,
                        f,
                        h,
                        self.runner_cfg.r2.persisting_l2 && m <= 512,
                        swiglu_mode == 6,
                    )
                } else if use_swiglu && (swiglu_mode == 3 || swiglu_mode == 4) {
                    self.kern.ptq1_0_prefill_tma_swiglu_v5_fp8(
                        s,
                        gdn0.ffn_gate.ptr(),
                        gdn0.ffn_up.ptr(),
                        self.scratch.x_fp4_codes.ptr(),
                        self.scratch.x_fp4_scales.ptr(),
                        self.scratch.ffn_mid_fp8_ptr(),
                        self.scratch.ffn_mid_sc16_ptr(f),
                        m,
                        f,
                        h,
                        self.runner_cfg.r2.persisting_l2 && m <= 512,
                        swiglu_mode == 4,
                    )
                } else if use_swiglu && swiglu_mode == 1 {
                    self.kern.ptq1_0_prefill_tma_swiglu_fp8(
                        s,
                        gdn0.ffn_gate.ptr(),
                        gdn0.ffn_up.ptr(),
                        self.scratch.x_fp4_codes.ptr(),
                        self.scratch.x_fp4_scales.ptr(),
                        self.scratch.ffn_mid_fp8_ptr(),
                        self.scratch.ffn_mid_sc16_ptr(f),
                        m,
                        f,
                        h,
                        self.runner_cfg.r2.persisting_l2 && m <= 512,
                        self.runner_cfg.r2.tma_v4,
                    )
                } else if use_swiglu && swiglu_mode == 2 {
                    self.kern.ptq1_0_prefill_tma_swiglu_bf16(
                        s,
                        gdn0.ffn_gate.ptr(),
                        gdn0.ffn_up.ptr(),
                        self.scratch.x_fp4_codes.ptr(),
                        self.scratch.x_fp4_scales.ptr(),
                        self.scratch.ffn_mid.ptr(),
                        m,
                        f,
                        h,
                        self.runner_cfg.r2.persisting_l2 && m <= 512,
                        self.runner_cfg.r2.tma_v4,
                    )
                } else {
                    self.ptq1_0_linear_prepared(
                        gdn0.ffn_gate.ptr(),
                        self.scratch.ffn_gate.ptr(),
                        m,
                        f,
                        h,
                    )?;
                    self.ptq1_0_linear_prepared(
                        gdn0.ffn_up.ptr(),
                        self.scratch.ffn_up.ptr(),
                        m,
                        f,
                        h,
                    )
                }
            })?;
            let t_ffn_down = time_fn(&mut || {
                if use_swiglu && (swiglu_mode == 1 || swiglu_mode == 3 || swiglu_mode == 4) {
                    self.kern.fwht1024_nvfp4_fp8(
                        s,
                        self.scratch.ffn_mid_fp8_ptr(),
                        self.scratch.ffn_mid_sc16_ptr(f),
                        self.weights.signs_17408.ptr(),
                        self.scratch.x_fp4_codes.ptr(),
                        self.scratch.x_fp4_scales.ptr(),
                        m,
                        f,
                        m >= 64,
                    )?;
                } else if use_swiglu && swiglu_mode == 2 {
                    self.prep_rotated_input(self.scratch.ffn_mid.ptr(), m, f, false, m >= 64)?;
                } else {
                    self.kern.swiglu_fwht1024_nvfp4(
                        s,
                        self.scratch.ffn_gate.ptr(),
                        self.scratch.ffn_up.ptr(),
                        self.weights.signs_17408.ptr(),
                        self.scratch.x_fp4_codes.ptr(),
                        self.scratch.x_fp4_scales.ptr(),
                        m,
                        f,
                        rep_fcb,
                        rep_fsb,
                        m >= 64,
                    )?;
                }
                self.ptq1_0_linear_prepared(gdn0.ffn_down.ptr(), self.scratch.sub_out.ptr(), m, h, f)
            })?;
            let t_gdn_qkvg = time_fn(&mut || {
                self.prep_rotated_input(self.scratch.x_norm.ptr(), m, h, false, false)?;
                self.ptq1_0_linear_dual_prepared(
                    gdn0.attn_qkv.ptr(),
                    gdn0.attn_gate.ptr(),
                    self.scratch.gdn_qkv.ptr(),
                    self.scratch.gdn_z.ptr(),
                    m,
                    conv_dim,
                    v_dim,
                    h,
                )
            })?;
            let t_gdn_ab = time_fn(&mut || {
                self.kern.f32_linear_dual(
                    s,
                    gdn0.ssm_alpha.ptr(),
                    gdn0.ssm_beta.ptr(),
                    self.scratch.x_norm.ptr(),
                    self.scratch.gdn_alpha.ptr(),
                    self.scratch.gdn_beta.ptr(),
                    m,
                    48,
                    h,
                    self.runner_cfg.r2.bf16tc_ab,
                )
            })?;
            let t_gdn_rec = time_fn(&mut || {
                if self.use_gdn_mega(m) {
                    if self.runner_cfg.r2.gdn_mode == 2 {
                        self.kern.gdn_mega_v2_decode(
                            s,
                            self.scratch.x_norm.ptr(),
                            gdn0.ssm_alpha.ptr(),
                            gdn0.ssm_beta.ptr(),
                            self.scratch.gdn_qkv.ptr(),
                            gdn0.ssm_conv1d.ptr(),
                            self.gdn.conv_ring_ptr(0),
                            gdn0.ssm_a.ptr(),
                            gdn0.ssm_dt_bias.ptr(),
                            gdn0.ssm_norm.ptr(),
                            self.scratch.gdn_z.ptr(),
                            self.gdn.ssm_ring_ptr(0),
                            0,
                            self.scratch.gdn_o_gated.ptr(),
                            m,
                            true,
                            self.gdn.ring_slots,
                            self.gdn.conv_ring_stride_elems(),
                            self.gdn.ssm_ring_stride_elems(),
                            self.gdn_pin_l2(0),
                            self.cfg.rms_norm_eps,
                        )
                    } else {
                        self.kern.gdn_mega_decode(
                            s,
                            self.scratch.x_norm.ptr(),
                            gdn0.ssm_alpha.ptr(),
                            gdn0.ssm_beta.ptr(),
                            self.scratch.gdn_qkv.ptr(),
                            gdn0.ssm_conv1d.ptr(),
                            self.gdn.conv_ring_ptr(0),
                            gdn0.ssm_a.ptr(),
                            gdn0.ssm_dt_bias.ptr(),
                            gdn0.ssm_norm.ptr(),
                            self.scratch.gdn_z.ptr(),
                            self.gdn.ssm_ring_ptr(0),
                            0,
                            self.scratch.gdn_o_gated.ptr(),
                            m,
                            true,
                            self.gdn.ring_slots,
                            self.gdn.conv_ring_stride_elems(),
                            self.gdn.ssm_ring_stride_elems(),
                            self.gdn_pin_l2(0),
                        )
                    }
                } else {
                    self.kern.gdn_conv1d_silu(
                        s,
                        self.scratch.gdn_qkv.ptr(),
                        gdn0.ssm_conv1d.ptr(),
                        self.gdn.conv_ring_ptr(0),
                        0,
                        self.scratch.gdn_qkv_conv.ptr(),
                        m,
                        conv_dim,
                        false,
                        self.gdn.ring_slots,
                        self.gdn.conv_ring_stride_elems(),
                    )?;
                    if m <= 8 && self.runner_cfg.r2.gdn_mode == 3 {
                        self.kern.gdn_fused_v2_decode(
                            s,
                            self.scratch.gdn_qkv_conv.ptr(),
                            self.scratch.gdn_alpha.ptr(),
                            self.scratch.gdn_beta.ptr(),
                            gdn0.ssm_a.ptr(),
                            gdn0.ssm_dt_bias.ptr(),
                            self.gdn.ssm_ring_ptr(0),
                            0,
                            self.scratch.gdn_o.ptr(),
                            m,
                            false,
                            self.gdn.ring_slots,
                            self.gdn.ssm_ring_stride_elems(),
                            self.gdn_pin_l2(0),
                        )
                    } else {
                        self.kern.gdn_prep_qkd(
                            s,
                            self.scratch.gdn_qkv_conv.ptr(),
                            self.scratch.gdn_alpha.ptr(),
                            self.scratch.gdn_beta.ptr(),
                            gdn0.ssm_a.ptr(),
                            gdn0.ssm_dt_bias.ptr(),
                            self.scratch.gdn_qk_norm.ptr(),
                            self.scratch.gdn_log_decay.ptr(),
                            self.scratch.gdn_decay.ptr(),
                            self.scratch.gdn_beta_act.ptr(),
                            m,
                            self.runner_cfg.r2.gdn_prep_fast,
                            true,
                        )?;
                        self.kern.gdn_wy_prefill(
                            s,
                            self.scratch.gdn_qkv_conv.ptr(),
                            self.scratch.gdn_qk_norm.ptr(),
                            self.scratch.gdn_log_decay.ptr(),
                            self.scratch.gdn_beta_act.ptr(),
                            self.gdn.ssm_ring_ptr(0),
                            0,
                            self.scratch.gdn_o.ptr(),
                            m,
                            self.gdn.ssm_ring_stride_elems(),
                            self.gdn_pin_l2(0),
                        )
                    }
                }
            })?;
            let t_gdn_out = time_fn(&mut || {
                if self.use_gdn_mega(m) {
                    self.prep_rotated_input(
                        self.scratch.gdn_o_gated.ptr(),
                        m,
                        v_dim,
                        self.cfg.hadamard.gdn_v_grouped,
                        false,
                    )?;
                } else {
                    self.kern.gdn_silu_norm_fwht1024_nvfp4(
                        s,
                        self.scratch.gdn_o.ptr(),
                        self.scratch.gdn_z.ptr(),
                        gdn0.ssm_norm.ptr(),
                        self.weights.signs_6144.ptr(),
                        self.scratch.x_fp4_codes.ptr(),
                        self.scratch.x_fp4_scales.ptr(),
                        m,
                        self.cfg.hadamard.gdn_v_grouped,
                        self.cfg.rms_norm_eps,
                        rep_vcb,
                        rep_vsb,
                        m >= 64,
                    )?;
                }
                self.ptq1_0_linear_prepared(
                    gdn0.ssm_out.ptr(),
                    self.scratch.sub_out.ptr(),
                    m,
                    h,
                    v_dim,
                )
            })?;
            let t_attn_qkv = time_fn(&mut || {
                self.prep_rotated_input(self.scratch.x_norm.ptr(), m, h, false, false)?;
                if m <= MAX_VERIFY_M && self.runner_cfg.r2.triple_qkv {
                    let (rc, rs) = self.rep_strides_u32(m, h);
                    self.kern.ptq1_0_decode_triple_k40(
                        s,
                        attn3.attn_q.ptr(),
                        attn3.attn_k.ptr(),
                        attn3.attn_v.ptr(),
                        self.scratch.x_fp4_codes.ptr(),
                        self.scratch.x_fp4_scales.ptr(),
                        self.scratch.attn_qg.ptr(),
                        self.scratch.attn_k.ptr(),
                        self.scratch.attn_v.ptr(),
                        m,
                        q_dim * 2,
                        kv_dim,
                        kv_dim,
                        rc,
                        rs,
                        self.runner_cfg.r2.efl2_decode,
                        self.runner_cfg.r2.ld16_decode,
                        self.runner_cfg.r2.nt8_decode,
                        self.runner_cfg.r2.triple_lowb,
                    )
                } else {
                    self.ptq1_0_linear_prepared(
                        attn3.attn_q.ptr(),
                        self.scratch.attn_qg.ptr(),
                        m,
                        q_dim * 2,
                        h,
                    )?;
                    self.ptq1_0_linear_dual_prepared(
                        attn3.attn_k.ptr(),
                        attn3.attn_v.ptr(),
                        self.scratch.attn_k.ptr(),
                        self.scratch.attn_v.ptr(),
                        m,
                        kv_dim,
                        kv_dim,
                        h,
                    )
                }
            })?;
            let t_attn_core = time_fn(&mut || {
                if self.kv.kv_codec != 0 {
                    self.kern.qk_prep_kv_store_e4m7_d256(
                        s,
                        self.scratch.attn_qg.ptr(),
                        self.scratch.attn_k.ptr(),
                        self.scratch.attn_v.ptr(),
                        attn3.attn_q_norm.ptr(),
                        attn3.attn_k_norm.ptr(),
                        self.scratch.attn_q.ptr(),
                        self.kv.k[0].ptr(),
                        self.kv.v[0].ptr(),
                        self.kv.k_exp_ptr(0),
                        self.kv.v_exp_ptr(0),
                        m,
                        0,
                        ctx_pos,
                        self.cfg.rms_norm_eps,
                        self.cfg.rope_freq_base,
                    )?;
                    if m <= MAX_VERIFY_M {
                        if self.runner_cfg.r2.gqa_single {
                            self.kern.gqa_decode_single_e4m7_d256(
                                s,
                                self.scratch.attn_q.ptr(),
                                self.kv.k[0].ptr(),
                                self.kv.v[0].ptr(),
                                self.kv.k_exp_ptr(0),
                                self.kv.v_exp_ptr(0),
                                self.scratch.attn_qg.ptr(),
                                self.scratch.part_out.ptr(),
                                self.scratch.part_m.ptr(),
                                self.scratch.part_l.ptr(),
                                self.scratch.gqa_done_cnt.ptr(),
                                self.scratch.attn_out.ptr(),
                                m,
                                0,
                                ctx_pos,
                                GQA_DECODE_SPLITS,
                            )
                        } else {
                            self.kern.gqa_decode_split_merge_e4m7_d256(
                                s,
                                self.scratch.attn_q.ptr(),
                                self.kv.k[0].ptr(),
                                self.kv.v[0].ptr(),
                                self.kv.k_exp_ptr(0),
                                self.kv.v_exp_ptr(0),
                                self.scratch.attn_qg.ptr(),
                                self.scratch.part_out.ptr(),
                                self.scratch.part_m.ptr(),
                                self.scratch.part_l.ptr(),
                                self.scratch.attn_out.ptr(),
                                m,
                                0,
                                ctx_pos,
                                GQA_DECODE_SPLITS,
                            )
                        }
                    } else {
                        self.kern.gqa_prefill_e4m7_d256(
                            s,
                            self.scratch.attn_q.ptr(),
                            self.kv.k[0].ptr(),
                            self.kv.v[0].ptr(),
                            self.kv.k_exp_ptr(0),
                            self.kv.v_exp_ptr(0),
                            self.scratch.attn_qg.ptr(),
                            self.scratch.gqa_kv_ws.ptr(),
                            self.scratch.attn_out.ptr(),
                            m,
                            ctx_pos,
                            GQA_IMMA_MAX_TILES,
                            self.runner_cfg.r2.fp8_fa2,
                        )
                    }
                } else {
                    self.kern.qk_prep_kv_store_d256(
                        s,
                        self.scratch.attn_qg.ptr(),
                        self.scratch.attn_k.ptr(),
                        self.scratch.attn_v.ptr(),
                        attn3.attn_q_norm.ptr(),
                        attn3.attn_k_norm.ptr(),
                        self.scratch.attn_q.ptr(),
                        self.kv.k[0].ptr(),
                        self.kv.v[0].ptr(),
                        m,
                        0,
                        ctx_pos,
                        self.cfg.rms_norm_eps,
                        self.cfg.rope_freq_base,
                    )?;
                    if m <= MAX_VERIFY_M {
                        if self.runner_cfg.r2.gqa_single {
                            self.kern.gqa_decode_single_d256(
                                s,
                                self.scratch.attn_q.ptr(),
                                self.kv.k[0].ptr(),
                                self.kv.v[0].ptr(),
                                self.scratch.attn_qg.ptr(),
                                self.scratch.part_out.ptr(),
                                self.scratch.part_m.ptr(),
                                self.scratch.part_l.ptr(),
                                self.scratch.gqa_done_cnt.ptr(),
                                self.scratch.attn_out.ptr(),
                                m,
                                0,
                                ctx_pos,
                                GQA_DECODE_SPLITS,
                            )
                        } else {
                            self.kern.gqa_decode_split_merge_d256(
                                s,
                                self.scratch.attn_q.ptr(),
                                self.kv.k[0].ptr(),
                                self.kv.v[0].ptr(),
                                self.scratch.attn_qg.ptr(),
                                self.scratch.part_out.ptr(),
                                self.scratch.part_m.ptr(),
                                self.scratch.part_l.ptr(),
                                self.scratch.attn_out.ptr(),
                                m,
                                0,
                                ctx_pos,
                                GQA_DECODE_SPLITS,
                            )
                        }
                    } else {
                        self.kern.gqa_prefill_d256(
                            s,
                            self.scratch.attn_q.ptr(),
                            self.kv.k[0].ptr(),
                            self.kv.v[0].ptr(),
                            self.scratch.attn_qg.ptr(),
                            self.scratch.gqa_kv_ws.ptr(),
                            self.scratch.attn_out.ptr(),
                            m,
                            ctx_pos,
                            GQA_IMMA_MAX_TILES,
                            self.runner_cfg.r2.fp8_fa2,
                        )
                    }
                }
            })?;
            let t_lm = if m <= MAX_VERIFY_M {
                time_fn(&mut || self.ptq1_0_lm_head(self.scratch.x_norm.ptr(), m))?
            } else {
                0.0
            };
            let t_mtp = if self.weights.mtp.is_some() {
                let toks = vec![1000u32; m];
                time_fn(&mut || {
                    self.forward_mtp_direct(&toks, self.scratch.h.ptr(), ctx_pos, m <= MAX_VERIFY_M)
                })?
            } else {
                0.0
            };
            let _ = (rep_cb, rep_sb);
            let ab_extra = if self.use_gdn_mega(m) {
                0.0
            } else {
                t_gdn_ab
            };
            let est_64 = 64.0 * (t_ffn_gu + t_ffn_down + 2.0 * t_norm)
                + 48.0 * (t_gdn_qkvg + ab_extra + t_gdn_rec + t_gdn_out)
                + 16.0 * (t_attn_qkv + t_attn_core + t_gdn_out)
                + t_lm;
            if m >= 64 {
                let fl_gu = 64.0 * 4.0 * (m as f64) * (f as f64) * (h as f64) / 1e12;
                let fl_dn = 64.0 * 2.0 * (m as f64) * (h as f64) * (f as f64) / 1e12;
                let fl_gqkvg = 48.0 * 2.0 * (m as f64) * ((conv_dim + v_dim) as f64) * (h as f64) / 1e12;
                let fl_gout = 48.0 * 2.0 * (m as f64) * (h as f64) * (v_dim as f64) / 1e12;
                let fl_aqkv = 16.0 * 2.0 * (m as f64) * ((q_dim * 2 + kv_dim * 2) as f64) * (h as f64) / 1e12;
                let fl_gab = 48.0 * 4.0 * (m as f64) * 48.0 * (h as f64) / 1e12;
                let fl_attn = 16.0
                    * 24.0
                    * 256.0
                    * 4.0
                    * ((m * ctx_pos + m * (m + 1) / 2) as f64)
                    / 1e12;
                let tf_gu = fl_gu / (64.0 * t_ffn_gu / 1e3);
                let tf_dn = fl_dn / (64.0 * t_ffn_down / 1e3);
                let tf_gqkvg = fl_gqkvg / (48.0 * t_gdn_qkvg / 1e3);
                let tf_gout = fl_gout / (48.0 * t_gdn_out / 1e3);
                let tf_aqkv = fl_aqkv / (16.0 * t_attn_qkv / 1e3);
                let tf_gab = fl_gab / (48.0 * t_gdn_ab / 1e3);
                let tf_attn = fl_attn / (16.0 * t_attn_core / 1e3);
                let fl_tot = fl_gu + fl_dn + fl_gqkvg + fl_gout + fl_aqkv + fl_gab + fl_attn;
                let tf_tot = fl_tot / (est_64 / 1e3);
                let attn_peak = if self.runner_cfg.r2.fp8_fa2 != 0 {
                    BONSAI_PEAK_QMMA_TF
                } else {
                    BONSAI_PEAK_OMMA_TF * 0.509
                };
                println!(
                    "[profile M={m:<4} pos={ctx_pos}] est={est_64:6.2}ms ({tf_tot:5.1} TF = {:4.1}% OMMA557) | gu={:5.2}ms ({tf_gu:5.1}TF {:4.1}%) dn={:5.2}ms ({tf_dn:5.1}TF {:4.1}%) gqkvg={:5.2}ms ({tf_gqkvg:5.1}TF {:4.1}%) gout={:5.2}ms ({tf_gout:5.1}TF {:4.1}%) aqkv={:4.2}ms ({tf_aqkv:5.1}TF {:4.1}%) gab={:4.2}ms ({tf_gab:4.1}TF {:4.1}% H) rec={:5.2}ms attn={:5.2}ms ({tf_attn:5.1}TF {:4.1}% Q) mtp={:4.2}ms",
                    100.0 * tf_tot / BONSAI_PEAK_OMMA_TF,
                    64.0 * t_ffn_gu, 100.0 * tf_gu / BONSAI_PEAK_OMMA_TF,
                    64.0 * t_ffn_down, 100.0 * tf_dn / BONSAI_PEAK_OMMA_TF,
                    48.0 * t_gdn_qkvg, 100.0 * tf_gqkvg / BONSAI_PEAK_OMMA_TF,
                    48.0 * t_gdn_out, 100.0 * tf_gout / BONSAI_PEAK_OMMA_TF,
                    16.0 * t_attn_qkv, 100.0 * tf_aqkv / BONSAI_PEAK_OMMA_TF,
                    48.0 * t_gdn_ab, 100.0 * tf_gab / BONSAI_PEAK_HMMA_TF,
                    48.0 * t_gdn_rec,
                    16.0 * t_attn_core, 100.0 * tf_attn / attn_peak,
                    t_mtp
                );
            } else {
                let lm_gbs = 278.12 / t_lm.max(1e-6);
                let dram_mb = if m == 1 {
                    let saved = if self.l2_persisting_active {
                        BONSAI_GDN_PIN_SAVED_BYTES
                    } else {
                        0.0
                    };
                    (BONSAI_M1_EXACT_DRAM_BYTES - saved) / 1e6
                } else {
                    BONSAI_M1_EXACT_DRAM_BYTES / 1e6
                };
                let est_gbs = dram_mb / est_64.max(1e-6);
                println!(
                    "[profile M={m:<4} pos={ctx_pos}] est={est_64:5.2}ms ({:5.1} GB/s = {:4.1}% MBU) | gu={:4.2} dn={:4.2} gqkvg={:4.2} ab={:4.2} rec={:4.2} gout={:4.2} aqkv={:4.2} attn={:4.2} lm={:4.2} ({lm_gbs:5.1} GB/s = {:4.1}%) mtp={:4.2} | rot_h={:.3} rot_f={:.3}",
                    est_gbs,
                    100.0 * est_gbs / BONSAI_PEAK_DRAM_GBS,
                    64.0 * t_ffn_gu, 64.0 * t_ffn_down, 48.0 * t_gdn_qkvg, 48.0 * ab_extra,
                    48.0 * t_gdn_rec, 48.0 * t_gdn_out, 16.0 * t_attn_qkv, 16.0 * t_attn_core,
                    t_lm, 100.0 * lm_gbs / BONSAI_PEAK_DRAM_GBS, t_mtp, t_rot_h, t_rot_f
                );
            }
        }
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    pub fn probe_oracle(
        &mut self,
        prompt_ids: &[u32],
    ) -> EResult<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Option<Vec<f32>>)> {
        self.gpu.make_current()?;
        self.reset_state()?;
        let m = prompt_ids.len();
        assert!((1..=PREFILL_CHUNK).contains(&m));
        let s = &self.gpu.compute;
        let h = self.cfg.hidden_size;

        let read_bf16_row = |buf_ptr: u64, row: usize| -> EResult<Vec<f32>> {
            let mut raw = vec![0u16; h];
            let dst = unsafe {
                std::slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<u8>(), h * 2)
            };
            self.gpu.d2h(dst, buf_ptr + (row * h * 2) as u64, s)?;
            s.synchronize()?;
            Ok(raw
                .into_iter()
                .map(|b| f32::from_bits((b as u32) << 16))
                .collect())
        };

        let id_bytes =
            unsafe { std::slice::from_raw_parts(prompt_ids.as_ptr().cast::<u8>(), m * 4) };
        self.gpu.h2d(self.scratch.tok_ids.ptr(), id_bytes, s)?;
        self.kern.embed_ptq1_0(
            s,
            self.scratch.tok_ids.ptr(),
            self.weights.token_embd.ptr(),
            self.weights.signs_5120.ptr(),
            self.scratch.h.ptr(),
            m,
            h,
        )?;
        let embd_last = read_bf16_row(self.scratch.h.ptr(), m - 1)?;

        let mut layer0_last = Vec::new();
        let mut layer3_last = Vec::new();
        for (il, layer) in self.weights.layers.iter().enumerate() {
            match layer {
                TrunkLayerWeights::Gdn(lw) => {
                    self.forward_gdn_layer(il, lw, m, false, 0, false, false)?;
                }
                TrunkLayerWeights::FullAttn(lw) => {
                    self.forward_full_attn_layer(il, lw, m, 0, 0, false, false)?;
                }
            }
            if il == 0 {
                layer0_last = read_bf16_row(self.scratch.h.ptr(), m - 1)?;
            } else if il == 3 {
                layer3_last = read_bf16_row(self.scratch.h.ptr(), m - 1)?;
            }
        }

        self.kern.rmsnorm_f32w(
            s,
            self.scratch.h.ptr(),
            0,
            self.weights.output_norm.ptr(),
            self.scratch.x_norm.ptr(),
            m,
            h,
            self.cfg.rms_norm_eps,
        )?;
        let final_norm_last = read_bf16_row(self.scratch.x_norm.ptr(), m - 1)?;

        let row_off = ((m - 1) * h * 2) as u64;
        self.ptq1_0_lm_head(self.scratch.x_norm.ptr() + row_off, 1)?;
        let trunk_logits = self.read_logits_rows(1)?;

        let mtp_logits = if self.weights.mtp.is_some() {
            let mut top1_id = 0u32;
            let mut top1_val = f32::NEG_INFINITY;
            for (i, &v) in trunk_logits.iter().enumerate() {
                if v > top1_val {
                    top1_val = v;
                    top1_id = i as u32;
                }
            }
            let mut mtp_toks = Vec::with_capacity(m);
            mtp_toks.extend_from_slice(&prompt_ids[1..]);
            mtp_toks.push(top1_id);
            self.gpu.d2d(
                self.scratch.h.ptr(),
                self.scratch.x_norm.ptr(),
                m * h * 2,
                s,
            )?;
            self.forward_mtp_direct(&mtp_toks, self.scratch.h.ptr(), 0, true)?;
            Some(self.read_logits_rows(1)?)
        } else {
            None
        };

        Ok((
            embd_last,
            layer0_last,
            layer3_last,
            final_norm_last,
            trunk_logits,
            mtp_logits,
        ))
    }

    pub fn reset_state(&mut self) -> EResult<()> {
        self.gdn.clear_slot0(&self.gpu.compute)?;
        self.kv.rewind_all(0);
        self.pos = 0;
        self.gdn_slot = 0;
        let zero_i32 = 0i32;
        self.gpu
            .h2d(self.scratch.d_gdn_slot.ptr(), &zero_i32.to_le_bytes(), &self.gpu.compute)?;
        Ok(())
    }

    /// Encode completed 32-token blocks for one layer into bidirectional Exp-Golomb
    /// tiles when `NEMOCHONK_KV_CODEC=eg` and sequence length crosses `eg_crossover_tokens`.
    fn maybe_sync_eg_encode(
        &self,
        k_e4m7: u64,
        v_e4m7: u64,
        eg_coded: u64,
        state: KvCodecState,
        new_len: usize,
    ) -> EResult<usize> {
        let Some(attn) = &self.attn_kvc else {
            return Ok(state.coded);
        };
        let Some(raw) = &self.kv.eg_raw_tiles else {
            return Ok(state.coded);
        };
        let Some(tab) = &self.kv.kvc_tab else {
            return Ok(state.coded);
        };
        if !state.should_use_eg(new_len) {
            return Ok(state.coded);
        }
        let s = &self.gpu.compute;
        let start_blk = state.coded >> 1;
        let end_blk = new_len >> 5;
        let mut cur = start_blk;
        while cur < end_blk {
            let nb = (end_blk - cur).min(32);
            self.kern
                .e4m7_to_kvc_tiles(s, k_e4m7, v_e4m7, raw.ptr(), cur, nb)?;
            let coded_off = (cur * 16 * KVC_DEFAULT_STRIDE as usize) as u64;
            attn.kvc_encode_eg(s, raw.ptr(), eg_coded + coded_off, tab.ptr(), nb * 16)?;
            cur += nb;
        }
        Ok((end_blk << 1).max(state.coded))
    }

    /// Run a verified `kvc_encode_eg -> kvc_decode_eg` round-trip check on completed
    /// 32-token blocks of layer 0 (used by `NEMOCHONK_KV_CODEC=eg` diagnostics).
    pub fn eg_roundtrip_check_layer0(&mut self, max_pos: usize) -> EResult<(usize, usize)> {
        if self.kv.kv_codec != 2 {
            return Ok((0, 0));
        }
        let k_ptr = self.kv.k[0].ptr();
        let v_ptr = self.kv.v[0].ptr();
        let eg_ptr = self.kv.eg_coded[0].ptr();
        let mut prev = self.kv.eg_state[0];
        let next_coded = self.maybe_sync_eg_encode(k_ptr, v_ptr, eg_ptr, prev, max_pos)?;
        prev.coded = next_coded;
        self.kv.eg_state[0] = prev;
        if let (Some(mk), Some(mv), Some(ms)) = (
            self.kv.mtp_k.as_ref(),
            self.kv.mtp_v.as_ref(),
            self.kv.mtp_eg_state,
        ) {
            let mp = self.kv.mtp_eg_coded_ptr();
            if mp != 0 {
                let mc = self.maybe_sync_eg_encode(mk.ptr(), mv.ptr(), mp, ms, max_pos)?;
                if let Some(st) = &mut self.kv.mtp_eg_state {
                    st.coded = mc;
                }
            }
        }
        let n_blks = next_coded >> 1;
        if n_blks == 0 {
            return Ok((0, 0));
        }
        let attn = self.attn_kvc.as_ref().unwrap();
        let raw = self.kv.eg_raw_tiles.as_ref().unwrap();
        let tab = self.kv.kvc_tab.as_ref().unwrap();
        let s = &self.gpu.compute;
        let mut cur = 0usize;
        let mut fallback_tiles = 0usize;
        let stride = KVC_DEFAULT_STRIDE as usize;
        let mut hdr = vec![0u8; 32 * 16];
        while cur < n_blks {
            let nb = (n_blks - cur).min(32);
            let coded_off = (cur * 16 * stride) as u64;
            for (t, slot) in hdr.iter_mut().enumerate().take(nb * 16) {
                let mut f = [0u8; 1];
                self.gpu.d2h(&mut f, eg_ptr + coded_off + (t * stride + 4096) as u64, s)?;
                *slot = f[0];
            }
            s.synchronize()?;
            for &f in &hdr[..nb * 16] {
                if f == 255 {
                    fallback_tiles += 1;
                }
            }
            self.kern.e4m7_to_kvc_tiles(s, k_ptr, v_ptr, raw.ptr(), cur, nb)?;
            attn.kvc_decode_eg(s, eg_ptr + coded_off, raw.ptr(), tab.ptr(), raw.ptr(), nb * 16)?;
            self.kern.kvc_tiles_to_e4m7(s, raw.ptr(), k_ptr, v_ptr, cur, nb)?;
            cur += nb;
        }
        s.synchronize()?;
        Ok((n_blks * 16, fallback_tiles))
    }

    #[inline]
    fn signs_ptr(&self, k: usize) -> EResult<u64> {
        if k == self.cfg.hidden_size {
            Ok(self.weights.signs_5120.ptr())
        } else if k == self.cfg.ssm_inner_size {
            Ok(self.weights.signs_6144.ptr())
        } else if k == self.cfg.intermediate_size {
            Ok(self.weights.signs_17408.ptr())
        } else {
            Err(format!("unsupported Hadamard input width {k}").into())
        }
    }

    /// 1-pass `FWHT_1024 -> NVFP4` (or `Q8_1` if `m == 1 && !use_ommasf_prefill` for Q8 probe).
    fn prep_rotated_input(
        &self,
        x_bf16: u64,
        m: usize,
        k: usize,
        gdn_v_perm: bool,
        discard_in: bool,
    ) -> EResult<()> {
        let s = &self.gpu.compute;
        let signs = self.signs_ptr(k)?;
        if !self.runner_cfg.use_ommasf_prefill && m == 1 {
            self.kern
                .fwht1024_q8_1(s, x_bf16, signs, self.scratch.x_q8.ptr(), 1, k, gdn_v_perm)
        } else {
            let (rc, rs) = self.rep_strides_bytes(m, k);
            self.kern.fwht1024_nvfp4(
                s,
                x_bf16,
                signs,
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                m,
                k,
                gdn_v_perm,
                rc,
                rs,
                discard_in,
            )
        }
    }

    fn ptq1_0_linear_prepared(
        &self,
        w_ptq: u64,
        y_bf16: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let s = &self.gpu.compute;
        if !self.runner_cfg.use_ommasf_prefill && m == 1 {
            self.kern
                .ptq1_0_gemv_m1_q8(s, w_ptq, self.scratch.x_q8.ptr(), y_bf16, n, k)
        } else if m <= 8 {
            let (rc, rs) = self.rep_strides_u32(m, k);
            if k == 17408
                && n == 5120
                && self.runner_cfg.r2.splitk2_ffn_down
                && self.runner_cfg.r2.efl2_decode
            {
                self.kern.ptq1_0_decode_efl2_k136_splitk2(
                    s,
                    w_ptq,
                    self.scratch.x_fp4_codes.ptr(),
                    self.scratch.x_fp4_scales.ptr(),
                    self.scratch.splitk2_part.ptr(),
                    y_bf16,
                    m,
                    n,
                    rc,
                    rs,
                    self.runner_cfg.r2.ld16_decode,
                )
            } else {
                self.kern.ptq1_0_decode_ommasf(
                    s,
                    w_ptq,
                    self.scratch.x_fp4_codes.ptr(),
                    self.scratch.x_fp4_scales.ptr(),
                    y_bf16,
                    m,
                    n,
                    k,
                    false,
                    rc,
                    rs,
                    self.runner_cfg.r2.efl2_decode,
                    self.runner_cfg.r2.ld16_decode,
                    self.runner_cfg.r2.nt8_decode,
                    self.runner_cfg.r2.k48_mode,
                    self.runner_cfg.r2.k136_mode,
                )
            }
        } else if (self.runner_cfg.r2.tma_v5 == 1 || self.runner_cfg.r2.tma_v5 == 2)
            && m >= 16
            && n.is_multiple_of(128)
            && k.is_multiple_of(512)
            && (w_ptq | self.scratch.x_fp4_codes.ptr() | self.scratch.x_fp4_scales.ptr())
                .is_multiple_of(16)
        {
            self.kern.ptq1_0_prefill_tma_v5(
                s,
                w_ptq,
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                y_bf16,
                m,
                n,
                k,
                false,
                self.runner_cfg.r2.tma_v5 == 2,
            )
        } else {
            let tma_mode = if self.runner_cfg.r2.tma_v5 == 3 || self.runner_cfg.r2.tma_v5 == 4 {
                self.runner_cfg.r2.tma_v5
            } else if self.runner_cfg.r2.tma_v4 {
                2
            } else if self.runner_cfg.r2.tma_v3 {
                1
            } else {
                0
            };
            self.kern.ptq1_0_prefill_ommasf(
                s,
                w_ptq,
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                y_bf16,
                m,
                n,
                k,
                false,
                tma_mode,
            )
        }
    }

    fn ptq1_0_lm_head(&self, x_norm_ptr: u64, m: usize) -> EResult<()> {
        let s = &self.gpu.compute;
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        if !self.runner_cfg.use_ommasf_prefill && m == 1 {
            self.kern.fwht1024_q8_1(
                s,
                x_norm_ptr,
                self.weights.signs_5120.ptr(),
                self.scratch.x_q8.ptr(),
                1,
                h,
                false,
            )?;
            self.kern.ptq1_0_lm_head_m1_q8(
                s,
                self.weights.output.ptr(),
                self.scratch.x_q8.ptr(),
                self.scratch.logits_f32.ptr(),
                v,
                h,
            )
        } else {
            let (rc_b, rs_b) = self.rep_strides_bytes(m, h);
            let (rc_u, rs_u) = self.rep_strides_u32(m, h);
            self.kern.fwht1024_nvfp4(
                s,
                x_norm_ptr,
                self.weights.signs_5120.ptr(),
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                m,
                h,
                false,
                rc_b,
                rs_b,
                false, // DO NOT discard x_norm (reused as MTP last_h_nextn / ver_h_nextn!)
            )?;
            self.kern.ptq1_0_decode_ommasf(
                s,
                self.weights.output.ptr(),
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                self.scratch.logits_f32.ptr(),
                m,
                v,
                h,
                true,
                rc_u,
                rs_u,
                self.runner_cfg.r2.efl2_decode,
                self.runner_cfg.r2.ld16_decode,
                false,
                0,
                0,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ptq1_0_linear_dual_prepared(
        &self,
        w_a: u64,
        w_b: u64,
        y_a: u64,
        y_b: u64,
        m: usize,
        n_a: usize,
        n_b: usize,
        k: usize,
    ) -> EResult<()> {
        let s = &self.gpu.compute;
        if m <= MAX_VERIFY_M
            && (self.runner_cfg.use_ommasf_prefill || m > 1)
            && k == 5120
            && n_a.is_multiple_of(16)
            && n_b.is_multiple_of(16)
        {
            let (rc, rs) = self.rep_strides_u32(m, k);
            self.kern.ptq1_0_decode_dual_k40(
                s,
                w_a,
                w_b,
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                y_a,
                y_b,
                m,
                n_a,
                n_b,
                rc,
                rs,
                self.runner_cfg.r2.efl2_decode,
                self.runner_cfg.r2.ld16_decode,
                self.runner_cfg.r2.nt8_decode,
            )
        } else {
            self.ptq1_0_linear_prepared(w_a, y_a, m, n_a, k)?;
            self.ptq1_0_linear_prepared(w_b, y_b, m, n_b, k)
        }
    }

    fn q4_0_linear(
        &self,
        w_q4: u64,
        x_bf16: u64,
        y_bf16: u64,
        m: usize,
        n: usize,
        k: usize,
        already_q8: bool,
    ) -> EResult<()> {
        let s = &self.gpu.compute;
        if m <= MAX_VERIFY_M {
            if !already_q8 {
                self.kern
                    .quantize_bf16_to_q8_1(s, x_bf16, self.scratch.x_q8.ptr(), m, k)?;
            }
            self.kern
                .q4_0_gemv_q8(s, w_q4, self.scratch.x_q8.ptr(), y_bf16, m, n, k, self.runner_cfg.r2.q4_st3)
        } else if m >= 32 && k.is_multiple_of(128) {
            // Alias into gdn_qkv (PREFILL_CHUNK * 10240 * 2 = 20.97 MB, 100% unused during MTP blk.64!)
            let x_e4m3 = self.scratch.gdn_qkv.ptr();
            let x_ue8m0 = x_e4m3 + ((m * k + 255) & !255) as u64;
            if !already_q8 {
                self.kern
                    .quantize_bf16_to_mxfp8(s, x_bf16, x_e4m3, x_ue8m0, m, k)?;
            }
            if self.runner_cfg.r2.q4_mxfp8 && m >= 128 && k.is_multiple_of(1024) {
                self.kern.q4_0_prefill_mxfp8(
                    s,
                    w_q4,
                    self.scratch.w_mxfp8_e4m3.ptr(),
                    self.scratch.w_mxfp8_sc.ptr(),
                    x_e4m3,
                    x_ue8m0,
                    y_bf16,
                    m,
                    n,
                    k,
                )
            } else {
                self.kern.q4_0_prefill_qmmasf(
                    s,
                    w_q4,
                    x_e4m3,
                    x_ue8m0,
                    y_bf16,
                    m,
                    n,
                    k,
                    self.runner_cfg.r2.q4_v2,
                    self.runner_cfg.r2.q4_v3,
                    self.runner_cfg.r2.q4_v4,
                )
            }
        } else {
            self.kern
                .q4_0_prefill_mma_bf16(s, w_q4, x_bf16, y_bf16, m, n, k)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_gdn_layer(
        &self,
        il: usize,
        lw: &GdnLayerWeights,
        m: usize,
        save_snaps: bool,
        gdn_slot_ptr: u64,
        has_pending_sub: bool,
        defer_final_add: bool,
    ) -> EResult<()> {
        let s = &self.gpu.compute;
        let h = self.cfg.hidden_size;
        let f = self.cfg.intermediate_size;
        let conv_dim = self.cfg.ssm_conv_dim;
        let v_dim = self.cfg.ssm_inner_size;
        let gslot = self.gdn.slot_idx[il];
        let sub_in = if has_pending_sub {
            self.scratch.sub_out.ptr()
        } else {
            0
        };

        let use_splitk3 = m <= MAX_VERIFY_M
            && (self.runner_cfg.use_ommasf_prefill || m > 1)
            && self.runner_cfg.r2.splitk3
            && self.runner_cfg.r2.par5_norm
            && h == 5120;
        if !self.runner_cfg.use_ommasf_prefill && m == 1 {
            self.kern.rmsnorm_f32w(
                s,
                self.scratch.h.ptr(),
                sub_in,
                lw.attn_norm.ptr(),
                self.scratch.x_norm.ptr(),
                m,
                h,
                self.cfg.rms_norm_eps,
            )?;
            self.prep_rotated_input(self.scratch.x_norm.ptr(), m, h, false, false)?;
        } else {
            let (rc_b, rs_b) = self.rep_strides_bytes(m, h);
            let (in_bf16, sp_ptr, sk) = if has_pending_sub && use_splitk3 {
                (0, self.scratch.splitk2_part.ptr(), 3)
            } else {
                (sub_in, 0, 0)
            };
            self.kern.add_rmsnorm_fwht1024_nvfp4(
                s,
                self.scratch.h.ptr(),
                in_bf16,
                lw.attn_norm.ptr(),
                self.weights.signs_5120.ptr(),
                self.scratch.x_norm.ptr(),
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                m,
                h,
                self.cfg.rms_norm_eps,
                rc_b,
                rs_b,
                has_pending_sub && m >= 64,
                self.runner_cfg.r2.par5_norm,
                sp_ptr,
                sk,
            )?;
        }

        self.ptq1_0_linear_dual_prepared(
            lw.attn_qkv.ptr(),
            lw.attn_gate.ptr(),
            self.scratch.gdn_qkv.ptr(),
            self.scratch.gdn_z.ptr(),
            m,
            conv_dim,
            v_dim,
            h,
        )?;

        if self.use_gdn_mega(m) {
            if self.runner_cfg.r2.gdn_mode == 2 {
                self.kern.gdn_mega_v2_decode(
                    s,
                    self.scratch.x_norm.ptr(),
                    lw.ssm_alpha.ptr(),
                    lw.ssm_beta.ptr(),
                    self.scratch.gdn_qkv.ptr(),
                    lw.ssm_conv1d.ptr(),
                    self.gdn.conv_ring_ptr(gslot),
                    lw.ssm_a.ptr(),
                    lw.ssm_dt_bias.ptr(),
                    lw.ssm_norm.ptr(),
                    self.scratch.gdn_z.ptr(),
                    self.gdn.ssm_ring_ptr(gslot),
                    gdn_slot_ptr,
                    self.scratch.gdn_o_gated.ptr(),
                    m,
                    save_snaps,
                    self.gdn.ring_slots,
                    self.gdn.conv_ring_stride_elems(),
                    self.gdn.ssm_ring_stride_elems(),
                    self.gdn_pin_l2(gslot),
                    self.cfg.rms_norm_eps,
                )?;
            } else {
                self.kern.gdn_mega_decode(
                    s,
                    self.scratch.x_norm.ptr(),
                    lw.ssm_alpha.ptr(),
                    lw.ssm_beta.ptr(),
                    self.scratch.gdn_qkv.ptr(),
                    lw.ssm_conv1d.ptr(),
                    self.gdn.conv_ring_ptr(gslot),
                    lw.ssm_a.ptr(),
                    lw.ssm_dt_bias.ptr(),
                    lw.ssm_norm.ptr(),
                    self.scratch.gdn_z.ptr(),
                    self.gdn.ssm_ring_ptr(gslot),
                    gdn_slot_ptr,
                    self.scratch.gdn_o_gated.ptr(),
                    m,
                    save_snaps,
                    self.gdn.ring_slots,
                    self.gdn.conv_ring_stride_elems(),
                    self.gdn.ssm_ring_stride_elems(),
                    self.gdn_pin_l2(gslot),
                )?;
            }
            self.prep_rotated_input(
                self.scratch.gdn_o_gated.ptr(),
                m,
                v_dim,
                self.cfg.hadamard.gdn_v_grouped,
                false,
            )?;
        } else {
            self.kern.f32_linear_dual(
                s,
                lw.ssm_alpha.ptr(),
                lw.ssm_beta.ptr(),
                self.scratch.x_norm.ptr(),
                self.scratch.gdn_alpha.ptr(),
                self.scratch.gdn_beta.ptr(),
                m,
                self.cfg.ssm_num_v_heads,
                h,
                self.runner_cfg.r2.bf16tc_ab,
            )?;

            self.kern.gdn_conv1d_silu(
                s,
                self.scratch.gdn_qkv.ptr(),
                lw.ssm_conv1d.ptr(),
                self.gdn.conv_ring_ptr(gslot),
                gdn_slot_ptr,
                self.scratch.gdn_qkv_conv.ptr(),
                m,
                conv_dim,
                save_snaps,
                self.gdn.ring_slots,
                self.gdn.conv_ring_stride_elems(),
            )?;

            if m <= 8 {
                if self.runner_cfg.r2.gdn_mode == 3 {
                    self.kern.gdn_fused_v2_decode(
                        s,
                        self.scratch.gdn_qkv_conv.ptr(),
                        self.scratch.gdn_alpha.ptr(),
                        self.scratch.gdn_beta.ptr(),
                        lw.ssm_a.ptr(),
                        lw.ssm_dt_bias.ptr(),
                        self.gdn.ssm_ring_ptr(gslot),
                        gdn_slot_ptr,
                        self.scratch.gdn_o.ptr(),
                        m,
                        save_snaps,
                        self.gdn.ring_slots,
                        self.gdn.ssm_ring_stride_elems(),
                        self.gdn_pin_l2(gslot),
                    )?;
                } else {
                    self.kern.gdn_fused_decode(
                        s,
                        self.scratch.gdn_qkv_conv.ptr(),
                        self.scratch.gdn_alpha.ptr(),
                        self.scratch.gdn_beta.ptr(),
                        lw.ssm_a.ptr(),
                        lw.ssm_dt_bias.ptr(),
                        self.gdn.ssm_ring_ptr(gslot),
                        gdn_slot_ptr,
                        self.scratch.gdn_o.ptr(),
                        m,
                        save_snaps,
                        self.gdn.ring_slots,
                        self.gdn.ssm_ring_stride_elems(),
                        self.gdn_pin_l2(gslot),
                    )?;
                }
            } else {
                let use_wy = m >= 32 && !save_snaps;
                self.kern.gdn_prep_qkd(
                    s,
                    self.scratch.gdn_qkv_conv.ptr(),
                    self.scratch.gdn_alpha.ptr(),
                    self.scratch.gdn_beta.ptr(),
                    lw.ssm_a.ptr(),
                    lw.ssm_dt_bias.ptr(),
                    self.scratch.gdn_qk_norm.ptr(),
                    self.scratch.gdn_log_decay.ptr(),
                    self.scratch.gdn_decay.ptr(),
                    self.scratch.gdn_beta_act.ptr(),
                    m,
                    self.runner_cfg.r2.gdn_prep_fast,
                    use_wy,
                )?;
                if use_wy {
                    self.kern.gdn_wy_prefill(
                        s,
                        self.scratch.gdn_qkv_conv.ptr(),
                        self.scratch.gdn_qk_norm.ptr(),
                        self.scratch.gdn_log_decay.ptr(),
                        self.scratch.gdn_beta_act.ptr(),
                        self.gdn.ssm_ring_ptr(gslot),
                        gdn_slot_ptr,
                        self.scratch.gdn_o.ptr(),
                        m,
                        self.gdn.ssm_ring_stride_elems(),
                        self.gdn_pin_l2(gslot),
                    )?;
                } else {
                    self.kern.gdn_recurrence(
                        s,
                        self.scratch.gdn_qkv_conv.ptr(),
                        self.scratch.gdn_qk_norm.ptr(),
                        self.scratch.gdn_decay.ptr(),
                        self.scratch.gdn_beta_act.ptr(),
                        self.gdn.ssm_ring_ptr(gslot),
                        gdn_slot_ptr,
                        self.scratch.gdn_o.ptr(),
                        m,
                        save_snaps,
                        self.gdn.ring_slots,
                        self.gdn.ssm_ring_stride_elems(),
                    )?;
                }
            }

            if !self.runner_cfg.use_ommasf_prefill && m == 1 {
                self.kern.gdn_silu_norm(
                    s,
                    self.scratch.gdn_o.ptr(),
                    self.scratch.gdn_z.ptr(),
                    lw.ssm_norm.ptr(),
                    self.scratch.gdn_o_gated.ptr(),
                    m,
                    self.cfg.rms_norm_eps,
                )?;
                self.prep_rotated_input(
                    self.scratch.gdn_o_gated.ptr(),
                    m,
                    v_dim,
                    self.cfg.hadamard.gdn_v_grouped,
                    false,
                )?;
            } else {
                let (rc_b, rs_b) = self.rep_strides_bytes(m, v_dim);
                self.kern.gdn_silu_norm_fwht1024_nvfp4(
                    s,
                    self.scratch.gdn_o.ptr(),
                    self.scratch.gdn_z.ptr(),
                    lw.ssm_norm.ptr(),
                    self.weights.signs_6144.ptr(),
                    self.scratch.x_fp4_codes.ptr(),
                    self.scratch.x_fp4_scales.ptr(),
                    m,
                    self.cfg.hadamard.gdn_v_grouped,
                    self.cfg.rms_norm_eps,
                    rc_b,
                    rs_b,
                    m >= 64,
                )?;
            }
        }
        if use_splitk3 && v_dim == 6144 {
            let (rc, rs) = self.rep_strides_u32(m, v_dim);
            self.kern.ptq1_0_decode_splitk3(
                s,
                lw.ssm_out.ptr(),
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                self.scratch.splitk2_part.ptr(),
                m,
                h,
                v_dim,
                rc,
                rs,
            )?;
        } else {
            self.ptq1_0_linear_prepared(lw.ssm_out.ptr(), self.scratch.sub_out.ptr(), m, h, v_dim)?;
        }

        self.forward_trunk_ffn_after_sub(
            &lw.post_attn_norm,
            &lw.ffn_gate,
            &lw.ffn_up,
            &lw.ffn_down,
            m,
            h,
            f,
            defer_final_add,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_full_attn_layer(
        &self,
        il: usize,
        lw: &FullAttnLayerWeights,
        m: usize,
        pos_ptr: u64,
        pos_offset: usize,
        has_pending_sub: bool,
        defer_final_add: bool,
    ) -> EResult<()> {
        let s = &self.gpu.compute;
        let h = self.cfg.hidden_size;
        let f = self.cfg.intermediate_size;
        let q_dim = self.cfg.num_q_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
        let kslot = self.kv.slot_idx[il];
        let sub_in = if has_pending_sub {
            self.scratch.sub_out.ptr()
        } else {
            0
        };

        let use_splitk3 = m <= MAX_VERIFY_M
            && (self.runner_cfg.use_ommasf_prefill || m > 1)
            && self.runner_cfg.r2.splitk3
            && self.runner_cfg.r2.par5_norm
            && h == 5120;
        if !self.runner_cfg.use_ommasf_prefill && m == 1 {
            self.kern.rmsnorm_f32w(
                s,
                self.scratch.h.ptr(),
                sub_in,
                lw.attn_norm.ptr(),
                self.scratch.x_norm.ptr(),
                m,
                h,
                self.cfg.rms_norm_eps,
            )?;
            self.prep_rotated_input(self.scratch.x_norm.ptr(), m, h, false, false)?;
        } else {
            let (rc_b, rs_b) = self.rep_strides_bytes(m, h);
            let (in_bf16, sp_ptr, sk) = if has_pending_sub && use_splitk3 {
                (0, self.scratch.splitk2_part.ptr(), 3)
            } else {
                (sub_in, 0, 0)
            };
            self.kern.add_rmsnorm_fwht1024_nvfp4(
                s,
                self.scratch.h.ptr(),
                in_bf16,
                lw.attn_norm.ptr(),
                self.weights.signs_5120.ptr(),
                0,
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                m,
                h,
                self.cfg.rms_norm_eps,
                rc_b,
                rs_b,
                has_pending_sub && m >= 64,
                self.runner_cfg.r2.par5_norm,
                sp_ptr,
                sk,
            )?;
        }
        if m <= MAX_VERIFY_M
            && (self.runner_cfg.use_ommasf_prefill || m > 1)
            && self.runner_cfg.r2.triple_qkv
            && h == 5120
        {
            let (rc, rs) = self.rep_strides_u32(m, h);
            self.kern.ptq1_0_decode_triple_k40(
                s,
                lw.attn_q.ptr(),
                lw.attn_k.ptr(),
                lw.attn_v.ptr(),
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                self.scratch.attn_qg.ptr(),
                self.scratch.attn_k.ptr(),
                self.scratch.attn_v.ptr(),
                m,
                q_dim * 2,
                kv_dim,
                kv_dim,
                rc,
                rs,
                self.runner_cfg.r2.efl2_decode,
                self.runner_cfg.r2.ld16_decode,
                self.runner_cfg.r2.nt8_decode,
                self.runner_cfg.r2.triple_lowb,
            )?;
        } else {
            self.ptq1_0_linear_prepared(
                lw.attn_q.ptr(),
                self.scratch.attn_qg.ptr(),
                m,
                q_dim * 2,
                h,
            )?;
            self.ptq1_0_linear_dual_prepared(
                lw.attn_k.ptr(),
                lw.attn_v.ptr(),
                self.scratch.attn_k.ptr(),
                self.scratch.attn_v.ptr(),
                m,
                kv_dim,
                kv_dim,
                h,
            )?;
        }

        if self.kv.kv_codec != 0 {
            self.kern.qk_prep_kv_store_e4m7_d256(
                s,
                self.scratch.attn_qg.ptr(),
                self.scratch.attn_k.ptr(),
                self.scratch.attn_v.ptr(),
                lw.attn_q_norm.ptr(),
                lw.attn_k_norm.ptr(),
                self.scratch.attn_q.ptr(),
                self.kv.k[kslot].ptr(),
                self.kv.v[kslot].ptr(),
                self.kv.k_exp_ptr(kslot),
                self.kv.v_exp_ptr(kslot),
                m,
                pos_ptr,
                pos_offset,
                self.cfg.rms_norm_eps,
                self.cfg.rope_freq_base,
            )?;

            if m <= MAX_VERIFY_M {
                if self.runner_cfg.r2.gqa_single {
                    self.kern.gqa_decode_single_e4m7_d256(
                        s,
                        self.scratch.attn_q.ptr(),
                        self.kv.k[kslot].ptr(),
                        self.kv.v[kslot].ptr(),
                        self.kv.k_exp_ptr(kslot),
                        self.kv.v_exp_ptr(kslot),
                        self.scratch.attn_qg.ptr(),
                        self.scratch.part_out.ptr(),
                        self.scratch.part_m.ptr(),
                        self.scratch.part_l.ptr(),
                        self.scratch.gqa_done_cnt.ptr(),
                        self.scratch.attn_out.ptr(),
                        m,
                        pos_ptr,
                        pos_offset,
                        GQA_DECODE_SPLITS,
                    )?;
                } else {
                    self.kern.gqa_decode_split_merge_e4m7_d256(
                        s,
                        self.scratch.attn_q.ptr(),
                        self.kv.k[kslot].ptr(),
                        self.kv.v[kslot].ptr(),
                        self.kv.k_exp_ptr(kslot),
                        self.kv.v_exp_ptr(kslot),
                        self.scratch.attn_qg.ptr(),
                        self.scratch.part_out.ptr(),
                        self.scratch.part_m.ptr(),
                        self.scratch.part_l.ptr(),
                        self.scratch.attn_out.ptr(),
                        m,
                        pos_ptr,
                        pos_offset,
                        GQA_DECODE_SPLITS,
                    )?;
                }
            } else {
                self.kern.gqa_prefill_e4m7_d256(
                    s,
                    self.scratch.attn_q.ptr(),
                    self.kv.k[kslot].ptr(),
                    self.kv.v[kslot].ptr(),
                    self.kv.k_exp_ptr(kslot),
                    self.kv.v_exp_ptr(kslot),
                    self.scratch.attn_qg.ptr(),
                    self.scratch.gqa_kv_ws.ptr(),
                    self.scratch.attn_out.ptr(),
                    m,
                    pos_offset,
                    GQA_IMMA_MAX_TILES,
                    self.runner_cfg.r2.fp8_fa2,
                )?;
            }
        } else {
            self.kern.qk_prep_kv_store_d256(
                s,
                self.scratch.attn_qg.ptr(),
                self.scratch.attn_k.ptr(),
                self.scratch.attn_v.ptr(),
                lw.attn_q_norm.ptr(),
                lw.attn_k_norm.ptr(),
                self.scratch.attn_q.ptr(),
                self.kv.k[kslot].ptr(),
                self.kv.v[kslot].ptr(),
                m,
                pos_ptr,
                pos_offset,
                self.cfg.rms_norm_eps,
                self.cfg.rope_freq_base,
            )?;

            if m <= MAX_VERIFY_M {
                if self.runner_cfg.r2.gqa_single {
                    self.kern.gqa_decode_single_d256(
                        s,
                        self.scratch.attn_q.ptr(),
                        self.kv.k[kslot].ptr(),
                        self.kv.v[kslot].ptr(),
                        self.scratch.attn_qg.ptr(),
                        self.scratch.part_out.ptr(),
                        self.scratch.part_m.ptr(),
                        self.scratch.part_l.ptr(),
                        self.scratch.gqa_done_cnt.ptr(),
                        self.scratch.attn_out.ptr(),
                        m,
                        pos_ptr,
                        pos_offset,
                        GQA_DECODE_SPLITS,
                    )?;
                } else {
                    self.kern.gqa_decode_split_merge_d256(
                        s,
                        self.scratch.attn_q.ptr(),
                        self.kv.k[kslot].ptr(),
                        self.kv.v[kslot].ptr(),
                        self.scratch.attn_qg.ptr(),
                        self.scratch.part_out.ptr(),
                        self.scratch.part_m.ptr(),
                        self.scratch.part_l.ptr(),
                        self.scratch.attn_out.ptr(),
                        m,
                        pos_ptr,
                        pos_offset,
                        GQA_DECODE_SPLITS,
                    )?;
                }
            } else {
                self.kern.gqa_prefill_d256(
                    s,
                    self.scratch.attn_q.ptr(),
                    self.kv.k[kslot].ptr(),
                    self.kv.v[kslot].ptr(),
                    self.scratch.attn_qg.ptr(),
                    self.scratch.gqa_kv_ws.ptr(),
                    self.scratch.attn_out.ptr(),
                    m,
                    pos_offset,
                    GQA_IMMA_MAX_TILES,
                    self.runner_cfg.r2.fp8_fa2,
                )?;
            }
        }

        self.prep_rotated_input(self.scratch.attn_out.ptr(), m, q_dim, false, m >= 64)?;
        if use_splitk3 && q_dim == 6144 {
            let (rc, rs) = self.rep_strides_u32(m, q_dim);
            self.kern.ptq1_0_decode_splitk3(
                s,
                lw.attn_output.ptr(),
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                self.scratch.splitk2_part.ptr(),
                m,
                h,
                q_dim,
                rc,
                rs,
            )?;
        } else {
            self.ptq1_0_linear_prepared(lw.attn_output.ptr(), self.scratch.sub_out.ptr(), m, h, q_dim)?;
        }

        self.forward_trunk_ffn_after_sub(
            &lw.post_attn_norm,
            &lw.ffn_gate,
            &lw.ffn_up,
            &lw.ffn_down,
            m,
            h,
            f,
            defer_final_add,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_trunk_ffn_after_sub(
        &self,
        post_attn_norm: &DeviceBuf,
        ffn_gate: &DeviceBuf,
        ffn_up: &DeviceBuf,
        ffn_down: &DeviceBuf,
        m: usize,
        h: usize,
        f: usize,
        defer_final_add: bool,
    ) -> EResult<()> {
        let s = &self.gpu.compute;
        let use_splitk3 = m <= MAX_VERIFY_M
            && (self.runner_cfg.use_ommasf_prefill || m > 1)
            && self.runner_cfg.r2.splitk3
            && self.runner_cfg.r2.par5_norm
            && h == 5120;
        if !self.runner_cfg.use_ommasf_prefill && m == 1 {
            self.kern.rmsnorm_f32w(
                s,
                self.scratch.h.ptr(),
                self.scratch.sub_out.ptr(),
                post_attn_norm.ptr(),
                self.scratch.x_norm.ptr(),
                m,
                h,
                self.cfg.rms_norm_eps,
            )?;
            self.prep_rotated_input(self.scratch.x_norm.ptr(), m, h, false, false)?;
        } else {
            let (rc_b, rs_b) = self.rep_strides_bytes(m, h);
            let (in_bf16, sp_ptr, sk) = if use_splitk3 {
                (0, self.scratch.splitk2_part.ptr(), 3)
            } else {
                (self.scratch.sub_out.ptr(), 0, 0)
            };
            self.kern.add_rmsnorm_fwht1024_nvfp4(
                s,
                self.scratch.h.ptr(),
                in_bf16,
                post_attn_norm.ptr(),
                self.weights.signs_5120.ptr(),
                0,
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                m,
                h,
                self.cfg.rms_norm_eps,
                rc_b,
                rs_b,
                m >= 64,
                self.runner_cfg.r2.par5_norm,
                sp_ptr,
                sk,
            )?;
        }

        let use_tma_swiglu = m >= 16
            && self.runner_cfg.use_ommasf_prefill
            && self.runner_cfg.r2.tma_swiglu_mode != 0
            && f.is_multiple_of(64)
            && h.is_multiple_of(512)
            && (ffn_gate.ptr() | ffn_up.ptr() | self.scratch.x_fp4_codes.ptr() | self.scratch.x_fp4_scales.ptr())
                .is_multiple_of(16);

        if use_tma_swiglu && (self.runner_cfg.r2.tma_swiglu_mode == 5 || self.runner_cfg.r2.tma_swiglu_mode == 6) {
            let fp8_ptr = self.scratch.ffn_mid_fp8_ptr();
            let sc_ptr = self.scratch.ffn_mid_sc16_ptr(f);
            self.kern.ptq1_0_prefill_tma_swiglu_v3_ue4m3_fp8(
                s,
                ffn_gate.ptr(),
                ffn_up.ptr(),
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                fp8_ptr,
                sc_ptr,
                m,
                f,
                h,
                self.runner_cfg.r2.persisting_l2 && m <= 512,
                self.runner_cfg.r2.tma_swiglu_mode == 6,
            )?;
            self.kern.fwht1024_nvfp4_fp8(
                s,
                fp8_ptr,
                sc_ptr,
                self.weights.signs_17408.ptr(),
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                m,
                f,
                true,
            )?;
        } else if use_tma_swiglu && (self.runner_cfg.r2.tma_swiglu_mode == 3 || self.runner_cfg.r2.tma_swiglu_mode == 4) {
            let fp8_ptr = self.scratch.ffn_mid_fp8_ptr();
            let sc_ptr = self.scratch.ffn_mid_sc16_ptr(f);
            self.kern.ptq1_0_prefill_tma_swiglu_v5_fp8(
                s,
                ffn_gate.ptr(),
                ffn_up.ptr(),
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                fp8_ptr,
                sc_ptr,
                m,
                f,
                h,
                self.runner_cfg.r2.persisting_l2 && m <= 512,
                self.runner_cfg.r2.tma_swiglu_mode == 4,
            )?;
            self.kern.fwht1024_nvfp4_fp8(
                s,
                fp8_ptr,
                sc_ptr,
                self.weights.signs_17408.ptr(),
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                m,
                f,
                true,
            )?;
        } else if use_tma_swiglu && self.runner_cfg.r2.tma_swiglu_mode == 1 {
            let fp8_ptr = self.scratch.ffn_mid_fp8_ptr();
            let sc_ptr = self.scratch.ffn_mid_sc16_ptr(f);
            self.kern.ptq1_0_prefill_tma_swiglu_fp8(
                s,
                ffn_gate.ptr(),
                ffn_up.ptr(),
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                fp8_ptr,
                sc_ptr,
                m,
                f,
                h,
                self.runner_cfg.r2.persisting_l2 && m <= 512,
                self.runner_cfg.r2.tma_v4,
            )?;
            self.kern.fwht1024_nvfp4_fp8(
                s,
                fp8_ptr,
                sc_ptr,
                self.weights.signs_17408.ptr(),
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                m,
                f,
                true,
            )?;
        } else if use_tma_swiglu && self.runner_cfg.r2.tma_swiglu_mode == 2 {
            self.kern.ptq1_0_prefill_tma_swiglu_bf16(
                s,
                ffn_gate.ptr(),
                ffn_up.ptr(),
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                self.scratch.ffn_mid.ptr(),
                m,
                f,
                h,
                self.runner_cfg.r2.persisting_l2 && m <= 512,
                self.runner_cfg.r2.tma_v4,
            )?;
            self.prep_rotated_input(self.scratch.ffn_mid.ptr(), m, f, false, true)?;
        } else {
            self.ptq1_0_linear_dual_prepared(
                ffn_gate.ptr(),
                ffn_up.ptr(),
                self.scratch.ffn_gate.ptr(),
                self.scratch.ffn_up.ptr(),
                m,
                f,
                f,
                h,
            )?;

            if !self.runner_cfg.use_ommasf_prefill && m == 1 {
                self.kern.swiglu_sep_bf16(
                    s,
                    self.scratch.ffn_gate.ptr(),
                    self.scratch.ffn_up.ptr(),
                    self.scratch.ffn_mid.ptr(),
                    m * f,
                )?;
                self.prep_rotated_input(self.scratch.ffn_mid.ptr(), m, f, false, false)?;
            } else {
                let (rc_b, rs_b) = self.rep_strides_bytes(m, f);
                self.kern.swiglu_fwht1024_nvfp4(
                    s,
                    self.scratch.ffn_gate.ptr(),
                    self.scratch.ffn_up.ptr(),
                    self.weights.signs_17408.ptr(),
                    self.scratch.x_fp4_codes.ptr(),
                    self.scratch.x_fp4_scales.ptr(),
                    m,
                    f,
                    rc_b,
                    rs_b,
                    m >= 64,
                )?;
            }
        }
        if use_splitk3 && defer_final_add && f == 17408 {
            let (rc, rs) = self.rep_strides_u32(m, f);
            self.kern.ptq1_0_decode_splitk3(
                s,
                ffn_down.ptr(),
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                self.scratch.splitk2_part.ptr(),
                m,
                h,
                f,
                rc,
                rs,
            )?;
        } else {
            self.ptq1_0_linear_prepared(ffn_down.ptr(), self.scratch.sub_out.ptr(), m, h, f)?;
            if !defer_final_add {
                self.kern
                    .add_inplace_bf16(s, self.scratch.h.ptr(), self.scratch.sub_out.ptr(), m * h)?;
            }
        }
        Ok(())
    }

    fn enqueue_trunk_body(
        &self,
        m: usize,
        pos_ptr: u64,
        pos_offset: usize,
        gdn_slot_ptr: u64,
        compute_logits_rows: usize,
        save_gdn_snaps: bool,
    ) -> EResult<()> {
        let s = &self.gpu.compute;
        let h = self.cfg.hidden_size;

        self.kern.embed_ptq1_0(
            s,
            self.scratch.tok_ids.ptr(),
            self.weights.token_embd.ptr(),
            self.weights.signs_5120.ptr(),
            self.scratch.h.ptr(),
            m,
            h,
        )?;

        let mut pending_sub = false;
        let n_layers = self.weights.layers.len();
        for (il, layer) in self.weights.layers.iter().enumerate() {
            let defer = il + 1 < n_layers;
            match layer {
                TrunkLayerWeights::Gdn(lw) => {
                    self.forward_gdn_layer(il, lw, m, save_gdn_snaps, gdn_slot_ptr, pending_sub, defer)?;
                }
                TrunkLayerWeights::FullAttn(lw) => {
                    self.forward_full_attn_layer(il, lw, m, pos_ptr, pos_offset, pending_sub, defer)?;
                }
            }
            pending_sub = defer;
        }

        self.kern.rmsnorm_f32w(
            s,
            self.scratch.h.ptr(),
            if pending_sub { self.scratch.sub_out.ptr() } else { 0 },
            self.weights.output_norm.ptr(),
            self.scratch.x_norm.ptr(),
            m,
            h,
            self.cfg.rms_norm_eps,
        )?;

        if compute_logits_rows > 0 {
            let row_off = ((m - compute_logits_rows) * h * 2) as u64;
            self.ptq1_0_lm_head(self.scratch.x_norm.ptr() + row_off, compute_logits_rows)?;
        }
        Ok(())
    }

    fn forward_trunk(
        &mut self,
        token_ids: &[u32],
        start_pos: usize,
        compute_logits_rows: usize,
        save_gdn_snaps: bool,
    ) -> EResult<()> {
        let m = token_ids.len();
        assert!((1..=PREFILL_CHUNK).contains(&m));
        let s = &self.gpu.compute;

        let id_bytes =
            unsafe { std::slice::from_raw_parts(token_ids.as_ptr().cast::<u8>(), m * 4) };
        self.gpu.h2d(self.scratch.tok_ids.ptr(), id_bytes, s)?;
        let slot_i32 = self.gdn_slot as i32;
        self.gpu
            .h2d(self.scratch.d_gdn_slot.ptr(), &slot_i32.to_le_bytes(), s)?;

        let effective_snaps = save_gdn_snaps || self.use_gdn_mega(m);
        let use_graph = self.graphs.enabled()
            && self.runner_cfg.use_ommasf_prefill
            && m <= MAX_VERIFY_M
            && compute_logits_rows == m;
        if use_graph {
            let pos_i32 = start_pos as i32;
            self.gpu
                .h2d(self.scratch.d_pos.ptr(), &pos_i32.to_le_bytes(), s)?;
            let key = (GRAPH_TRUNK, m as u8, effective_snaps, false);
            if let Some(exec) = self.graphs.get(&key) {
                exec.launch(s)?;
                if !save_gdn_snaps && effective_snaps {
                    self.gdn_slot = (self.gdn_slot + m) % self.gdn.ring_slots;
                }
                return Ok(());
            }
            if self.graphs.can_insert() {
                s.begin_capture(CaptureMode::ThreadLocal)?;
                let cap_res = self.enqueue_trunk_body(
                    m,
                    self.scratch.d_pos.ptr(),
                    0,
                    self.scratch.d_gdn_slot.ptr(),
                    compute_logits_rows,
                    effective_snaps,
                );
                let graph = s.end_capture()?;
                cap_res?;
                let exec = graph.instantiate()?;
                exec.upload(s)?;
                exec.launch(s)?;
                self.graphs.insert(key, exec);
                if !save_gdn_snaps && effective_snaps {
                    self.gdn_slot = (self.gdn_slot + m) % self.gdn.ring_slots;
                }
                return Ok(());
            }
        }

        self.enqueue_trunk_body(
            m,
            0,
            start_pos,
            self.scratch.d_gdn_slot.ptr(),
            compute_logits_rows,
            effective_snaps,
        )?;
        if !save_gdn_snaps && effective_snaps {
            self.gdn_slot = (self.gdn_slot + m) % self.gdn.ring_slots;
        }
        Ok(())
    }

    /// Pure-GPU MTP `blk.64.*` body — supports custom `tok_ids_ptr`, `pos_offset`, and `argmax_out_id_ptr`!
    #[allow(clippy::too_many_arguments)]
    fn enqueue_mtp_body(
        &self,
        m: usize,
        tok_ids_ptr: u64,
        h_in_ptr: u64,
        pos_ptr: u64,
        pos_offset: usize,
        compute_last_logits: bool,
        argmax_out_id_ptr: u64,
    ) -> EResult<()> {
        let Some(mw) = self.weights.mtp.as_ref() else {
            return Err("MTP weights not loaded".into());
        };
        let s = &self.gpu.compute;
        let h = self.cfg.hidden_size;
        let f = self.cfg.intermediate_size;
        let q_dim = self.cfg.num_q_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
        let mtp_k = self.kv.mtp_k.as_ref().unwrap().ptr();
        let mtp_v = self.kv.mtp_v.as_ref().unwrap().ptr();

        self.kern.embed_ptq1_0(
            s,
            tok_ids_ptr,
            self.weights.token_embd.ptr(),
            self.weights.signs_5120.ptr(),
            self.scratch.mtp_e.ptr(),
            m,
            h,
        )?;

        self.kern.mtp_concat_norm(
            s,
            self.scratch.mtp_e.ptr(),
            h_in_ptr,
            mw.enorm.ptr(),
            mw.hnorm.ptr(),
            self.scratch.mtp_concat.ptr(),
            m,
            h,
            self.cfg.rms_norm_eps,
        )?;
        self.q4_0_linear(
            mw.eh_proj.ptr(),
            self.scratch.mtp_concat.ptr(),
            self.scratch.mtp_h.ptr(),
            m,
            h,
            2 * h,
            false,
        )?;

        self.kern.rmsnorm_f32w(
            s,
            self.scratch.mtp_h.ptr(),
            0,
            mw.attn_norm.ptr(),
            self.scratch.x_norm.ptr(),
            m,
            h,
            self.cfg.rms_norm_eps,
        )?;
        self.q4_0_linear(
            mw.attn_q.ptr(),
            self.scratch.x_norm.ptr(),
            self.scratch.attn_qg.ptr(),
            m,
            q_dim * 2,
            h,
            false,
        )?;
        self.q4_0_linear(
            mw.attn_k.ptr(),
            self.scratch.x_norm.ptr(),
            self.scratch.attn_k.ptr(),
            m,
            kv_dim,
            h,
            true,
        )?;
        self.q4_0_linear(
            mw.attn_v.ptr(),
            self.scratch.x_norm.ptr(),
            self.scratch.attn_v.ptr(),
            m,
            kv_dim,
            h,
            true,
        )?;

        if self.kv.kv_codec != 0 {
            let mtp_ke = self.kv.mtp_k_exp_ptr();
            let mtp_ve = self.kv.mtp_v_exp_ptr();
            self.kern.qk_prep_kv_store_e4m7_d256(
                s,
                self.scratch.attn_qg.ptr(),
                self.scratch.attn_k.ptr(),
                self.scratch.attn_v.ptr(),
                mw.attn_q_norm.ptr(),
                mw.attn_k_norm.ptr(),
                self.scratch.attn_q.ptr(),
                mtp_k,
                mtp_v,
                mtp_ke,
                mtp_ve,
                m,
                pos_ptr,
                pos_offset,
                self.cfg.rms_norm_eps,
                self.cfg.rope_freq_base,
            )?;
            if m <= MAX_VERIFY_M {
                if self.runner_cfg.r2.gqa_single {
                    self.kern.gqa_decode_single_e4m7_d256(
                        s,
                        self.scratch.attn_q.ptr(),
                        mtp_k,
                        mtp_v,
                        mtp_ke,
                        mtp_ve,
                        self.scratch.attn_qg.ptr(),
                        self.scratch.part_out.ptr(),
                        self.scratch.part_m.ptr(),
                        self.scratch.part_l.ptr(),
                        self.scratch.gqa_done_cnt.ptr(),
                        self.scratch.attn_out.ptr(),
                        m,
                        pos_ptr,
                        pos_offset,
                        GQA_DECODE_SPLITS,
                    )?;
                } else {
                    self.kern.gqa_decode_split_merge_e4m7_d256(
                        s,
                        self.scratch.attn_q.ptr(),
                        mtp_k,
                        mtp_v,
                        mtp_ke,
                        mtp_ve,
                        self.scratch.attn_qg.ptr(),
                        self.scratch.part_out.ptr(),
                        self.scratch.part_m.ptr(),
                        self.scratch.part_l.ptr(),
                        self.scratch.attn_out.ptr(),
                        m,
                        pos_ptr,
                        pos_offset,
                        GQA_DECODE_SPLITS,
                    )?;
                }
            } else {
                self.kern.gqa_prefill_e4m7_d256(
                    s,
                    self.scratch.attn_q.ptr(),
                    mtp_k,
                    mtp_v,
                    mtp_ke,
                    mtp_ve,
                    self.scratch.attn_qg.ptr(),
                    self.scratch.gqa_kv_ws.ptr(),
                    self.scratch.attn_out.ptr(),
                    m,
                    pos_offset,
                    GQA_IMMA_MAX_TILES,
                    self.runner_cfg.r2.fp8_fa2,
                )?;
            }
        } else {
            self.kern.qk_prep_kv_store_d256(
                s,
                self.scratch.attn_qg.ptr(),
                self.scratch.attn_k.ptr(),
                self.scratch.attn_v.ptr(),
                mw.attn_q_norm.ptr(),
                mw.attn_k_norm.ptr(),
                self.scratch.attn_q.ptr(),
                mtp_k,
                mtp_v,
                m,
                pos_ptr,
                pos_offset,
                self.cfg.rms_norm_eps,
                self.cfg.rope_freq_base,
            )?;
            if m <= MAX_VERIFY_M {
                if self.runner_cfg.r2.gqa_single {
                    self.kern.gqa_decode_single_d256(
                        s,
                        self.scratch.attn_q.ptr(),
                        mtp_k,
                        mtp_v,
                        self.scratch.attn_qg.ptr(),
                        self.scratch.part_out.ptr(),
                        self.scratch.part_m.ptr(),
                        self.scratch.part_l.ptr(),
                        self.scratch.gqa_done_cnt.ptr(),
                        self.scratch.attn_out.ptr(),
                        m,
                        pos_ptr,
                        pos_offset,
                        GQA_DECODE_SPLITS,
                    )?;
                } else {
                    self.kern.gqa_decode_split_merge_d256(
                        s,
                        self.scratch.attn_q.ptr(),
                        mtp_k,
                        mtp_v,
                        self.scratch.attn_qg.ptr(),
                        self.scratch.part_out.ptr(),
                        self.scratch.part_m.ptr(),
                        self.scratch.part_l.ptr(),
                        self.scratch.attn_out.ptr(),
                        m,
                        pos_ptr,
                        pos_offset,
                        GQA_DECODE_SPLITS,
                    )?;
                }
            } else {
                self.kern.gqa_prefill_d256(
                    s,
                    self.scratch.attn_q.ptr(),
                    mtp_k,
                    mtp_v,
                    self.scratch.attn_qg.ptr(),
                    self.scratch.gqa_kv_ws.ptr(),
                    self.scratch.attn_out.ptr(),
                    m,
                    pos_offset,
                    GQA_IMMA_MAX_TILES,
                    self.runner_cfg.r2.fp8_fa2,
                )?;
            }
        }
        self.q4_0_linear(
            mw.attn_output.ptr(),
            self.scratch.attn_out.ptr(),
            self.scratch.sub_out.ptr(),
            m,
            h,
            q_dim,
            false,
        )?;

        self.kern.rmsnorm_f32w(
            s,
            self.scratch.mtp_h.ptr(),
            self.scratch.sub_out.ptr(),
            mw.post_attn_norm.ptr(),
            self.scratch.x_norm.ptr(),
            m,
            h,
            self.cfg.rms_norm_eps,
        )?;
        self.q4_0_linear(
            mw.ffn_gate.ptr(),
            self.scratch.x_norm.ptr(),
            self.scratch.ffn_gate.ptr(),
            m,
            f,
            h,
            false,
        )?;
        self.q4_0_linear(
            mw.ffn_up.ptr(),
            self.scratch.x_norm.ptr(),
            self.scratch.ffn_up.ptr(),
            m,
            f,
            h,
            true,
        )?;
        self.kern.swiglu_sep_bf16(
            s,
            self.scratch.ffn_gate.ptr(),
            self.scratch.ffn_up.ptr(),
            self.scratch.ffn_mid.ptr(),
            m * f,
        )?;
        self.q4_0_linear(
            mw.ffn_down.ptr(),
            self.scratch.ffn_mid.ptr(),
            self.scratch.sub_out.ptr(),
            m,
            h,
            f,
            false,
        )?;

        self.kern.rmsnorm_f32w(
            s,
            self.scratch.mtp_h.ptr(),
            self.scratch.sub_out.ptr(),
            mw.shared_head_norm.ptr(),
            self.scratch.mtp_h_norm.ptr(),
            m,
            h,
            self.cfg.rms_norm_eps,
        )?;

        if compute_last_logits {
            let row_off = ((m - 1) * h * 2) as u64;
            self.ptq1_0_lm_head(self.scratch.mtp_h_norm.ptr() + row_off, 1)?;
            if argmax_out_id_ptr != 0 {
                self.kern.argmax_prob_f32(
                    s,
                    self.scratch.logits_f32.ptr(),
                    self.scratch.argmax_parts.ptr(),
                    argmax_out_id_ptr,
                    self.scratch.argmax_prob.ptr(),
                    self.cfg.vocab_size,
                )?;
            }
        }
        Ok(())
    }

    fn forward_mtp_direct(
        &self,
        token_ids: &[u32],
        h_in_ptr: u64,
        mtp_pos: usize,
        compute_last_logits: bool,
    ) -> EResult<()> {
        let m = token_ids.len();
        let id_bytes =
            unsafe { std::slice::from_raw_parts(token_ids.as_ptr().cast::<u8>(), m * 4) };
        self.gpu
            .h2d(self.scratch.tok_ids.ptr(), id_bytes, &self.gpu.compute)?;
        self.enqueue_mtp_body(
            m,
            self.scratch.tok_ids.ptr(),
            h_in_ptr,
            0,
            mtp_pos,
            compute_last_logits,
            0,
        )
    }

    /// Graph-captured MTP KV refresh for `acc in 1..=MAX_MTP_DRAFTS` tokens using exact `ver_h_nextn`.
    fn forward_mtp_refresh_graphed(&mut self, drafts: &[u32], mtp_pos: usize) -> EResult<()> {
        let acc = drafts.len();
        let s = &self.gpu.compute;
        let id_bytes =
            unsafe { std::slice::from_raw_parts(drafts.as_ptr().cast::<u8>(), acc * 4) };
        self.gpu.h2d(self.scratch.tok_ids.ptr(), id_bytes, s)?;
        let pos_i32 = mtp_pos as i32;
        self.gpu
            .h2d(self.scratch.d_mtp_pos.ptr(), &pos_i32.to_le_bytes(), s)?;

        let key = (GRAPH_MTP_REFRESH, acc as u8, false, false);
        if self.graphs.enabled() {
            if let Some(exec) = self.graphs.get(&key) {
                exec.launch(s)?;
                return Ok(());
            }
            if self.graphs.can_insert() {
                s.begin_capture(CaptureMode::ThreadLocal)?;
                let cap_res = self.enqueue_mtp_body(
                    acc,
                    self.scratch.tok_ids.ptr(),
                    self.scratch.ver_h_nextn.ptr(),
                    self.scratch.d_mtp_pos.ptr(),
                    0,
                    false,
                    0,
                );
                let graph = s.end_capture()?;
                cap_res?;
                let exec = graph.instantiate()?;
                exec.upload(s)?;
                exec.launch(s)?;
                self.graphs.insert(key, exec);
                return Ok(());
            }
        }
        self.enqueue_mtp_body(
            acc,
            self.scratch.tok_ids.ptr(),
            self.scratch.ver_h_nextn.ptr(),
            0,
            mtp_pos,
            false,
            0,
        )
    }

    /// Write `BonsaiMegaWork` and launch 1-shot persistent `bonsai_decode_megakernel` (`M in 1..=6`).
    fn enqueue_decode_megakernel(&mut self, m: usize) -> EResult<()> {
        let s = &self.gpu.compute;
        let work = BonsaiMegaWork {
            layers: self.scratch.mega_layers.ptr(),
            tok_ids: self.scratch.tok_ids.ptr(),
            d_pos: self.scratch.d_pos.ptr(),
            d_gdn_slot: self.scratch.d_gdn_slot.ptr(),
            out_ids: self.scratch.out_ids.ptr(),
            token_embd: self.weights.token_embd.ptr(),
            output_w: self.weights.output.ptr(),
            output_norm: self.weights.output_norm.ptr(),
            signs_5120: self.weights.signs_5120.ptr(),
            signs_6144: self.weights.signs_6144.ptr(),
            signs_17408: self.weights.signs_17408.ptr(),
            h: self.scratch.h.ptr(),
            x_norm: self.scratch.x_norm.ptr(),
            sub_out: self.scratch.sub_out.ptr(),
            x_fp4_codes: self.scratch.x_fp4_codes.ptr(),
            x_fp4_scales: self.scratch.x_fp4_scales.ptr(),
            gdn_qkv: self.scratch.gdn_qkv.ptr(),
            gdn_z: self.scratch.gdn_z.ptr(),
            gdn_o_gated: self.scratch.gdn_o_gated.ptr(),
            attn_qg: self.scratch.attn_qg.ptr(),
            attn_k: self.scratch.attn_k.ptr(),
            attn_v: self.scratch.attn_v.ptr(),
            attn_q: self.scratch.attn_q.ptr(),
            attn_out: self.scratch.attn_out.ptr(),
            ffn_gate: self.scratch.ffn_gate.ptr(),
            ffn_up: self.scratch.ffn_up.ptr(),
            part_out: self.scratch.part_out.ptr(),
            part_m: self.scratch.part_m.ptr(),
            part_l: self.scratch.part_l.ptr(),
            logits_f32: self.scratch.logits_f32.ptr(),
            bar_cnt: self.scratch.mega_bar_cnt.ptr(),
            bar_base: self.mega_bar_base,
            zero_arg: 0,
            pad_align: 0,
            conv_stride_elems: self.gdn.conv_ring_stride_elems(),
            ssm_stride_elems: self.gdn.ssm_ring_stride_elems(),
            m: m as i32,
            vocab: self.cfg.vocab_size as i32,
            ring_slots: self.gdn.ring_slots as i32,
            num_splits: GQA_DECODE_SPLITS as i32,
            num_layers: self.cfg.num_trunk_layers as i32,
            pad0: 0,
            rms_eps: self.cfg.rms_norm_eps,
            rope_theta: self.cfg.rope_freq_base,
            kv_codec: u32::from(self.kv.kv_codec != 0),
            topo_on: u32::from(self.topo_active),
            rank_of_bx: self.topo_rank_of_bx,
        };
        for i in 0..4 {
            self.mega_bar_base[i] = self.mega_bar_base[i].wrapping_add(self.mega_bar_inc[i]);
        }
        let w_bytes = unsafe {
            std::slice::from_raw_parts(
                (&work as *const BonsaiMegaWork).cast::<u8>(),
                std::mem::size_of::<BonsaiMegaWork>(),
            )
        };
        self.gpu.h2d(self.scratch.mega_work.ptr(), w_bytes, s)?;
        self.kern.decode_megakernel(s, self.scratch.mega_work.ptr())
    }

    /// ZERO-SYNC Single-Graph Greedy MTP Round (`p_min == 0.0`):
    /// Executes `K` chained MTP draft steps -> `M = K+1` trunk verify -> `ver_h_nextn` copy ->
    /// `K+1` argmaxes in **ONE SINGLE CUDA GRAPH LAUNCH** + ONE `D2H` + ONE `sync`!
    fn mtp_round_greedy_graphed(
        &mut self,
        cur_tok: u32,
        cur_pos: usize,
        k: usize,
    ) -> EResult<(Vec<u32>, Vec<u32>)> {
        let w = k + 1;
        let h_bytes = self.cfg.hidden_size * 2;
        let v_bytes = (self.cfg.vocab_size * 4) as u64;
        self.gpu
            .h2d(self.scratch.tok_ids.ptr(), &cur_tok.to_le_bytes(), &self.gpu.compute)?;
        let pos_i32 = cur_pos as i32;
        let mtp_pos_i32 = (cur_pos - 1) as i32;
        let slot_i32 = self.gdn_slot as i32;
        self.gpu
            .h2d(self.scratch.d_pos.ptr(), &pos_i32.to_le_bytes(), &self.gpu.compute)?;
        self.gpu
            .h2d(self.scratch.d_mtp_pos.ptr(), &mtp_pos_i32.to_le_bytes(), &self.gpu.compute)?;
        self.gpu
            .h2d(self.scratch.d_gdn_slot.ptr(), &slot_i32.to_le_bytes(), &self.gpu.compute)?;

        if self.can_use_megakernel() {
            for step in 0..k {
                let h_in = if step == 0 {
                    self.scratch.last_h_nextn.ptr()
                } else {
                    self.scratch.mtp_h_norm.ptr()
                };
                self.enqueue_mtp_body(
                    1,
                    self.scratch.tok_ids.ptr() + (step * 4) as u64,
                    h_in,
                    self.scratch.d_mtp_pos.ptr(),
                    step,
                    true,
                    self.scratch.tok_ids.ptr() + ((step + 1) * 4) as u64,
                )?;
            }
            self.enqueue_decode_megakernel(w)?;
            self.gpu.d2d(
                self.scratch.ver_h_nextn.ptr(),
                self.scratch.x_norm.ptr(),
                w * h_bytes,
                &self.gpu.compute,
            )?;
        } else {
            let s = &self.gpu.compute;
            let key = (GRAPH_MTP_ROUND_GREEDY, k as u8, false, false);
            let run_body = |this: &Self| -> EResult<()> {
                let st = &this.gpu.compute;
                for step in 0..k {
                    let h_in = if step == 0 {
                        this.scratch.last_h_nextn.ptr()
                    } else {
                        this.scratch.mtp_h_norm.ptr()
                    };
                    this.enqueue_mtp_body(
                        1,
                        this.scratch.tok_ids.ptr() + (step * 4) as u64,
                        h_in,
                        this.scratch.d_mtp_pos.ptr(),
                        step,
                        true,
                        this.scratch.tok_ids.ptr() + ((step + 1) * 4) as u64,
                    )?;
                }
                this.enqueue_trunk_body(
                    w,
                    this.scratch.d_pos.ptr(),
                    0,
                    this.scratch.d_gdn_slot.ptr(),
                    w,
                    true,
                )?;
                this.gpu.d2d(
                    this.scratch.ver_h_nextn.ptr(),
                    this.scratch.x_norm.ptr(),
                    w * h_bytes,
                    st,
                )?;
                for r in 0..w {
                    this.kern.argmax_prob_f32(
                        st,
                        this.scratch.logits_f32.ptr() + (r as u64) * v_bytes,
                        this.scratch.argmax_parts.ptr(),
                        this.scratch.out_ids.ptr() + (r as u64) * 4,
                        this.scratch.argmax_prob.ptr(),
                        this.cfg.vocab_size,
                    )?;
                }
                Ok(())
            };

            if self.graphs.enabled() {
                if let Some(exec) = self.graphs.get(&key) {
                    exec.launch(s)?;
                } else if self.graphs.can_insert() {
                    s.begin_capture(CaptureMode::ThreadLocal)?;
                    let cap_res = run_body(self);
                    let graph = s.end_capture()?;
                    cap_res?;
                    let exec = graph.instantiate()?;
                    exec.upload(s)?;
                    exec.launch(s)?;
                    self.graphs.insert(key, exec);
                } else {
                    run_body(self)?;
                }
            } else {
                run_body(self)?;
            }
        }

        let s = &self.gpu.compute;
        let mut drafts = vec![0u32; k];
        let mut target = vec![0u32; w];
        let d_dst =
            unsafe { std::slice::from_raw_parts_mut(drafts.as_mut_ptr().cast::<u8>(), k * 4) };
        let t_dst =
            unsafe { std::slice::from_raw_parts_mut(target.as_mut_ptr().cast::<u8>(), w * 4) };
        self.gpu
            .d2h(d_dst, self.scratch.tok_ids.ptr() + 4, s)?;
        self.gpu.d2h(t_dst, self.scratch.out_ids.ptr(), s)?;
        s.synchronize()?;
        Ok((drafts, target))
    }

    /// Graph-captured single-token greedy decode (`no-mtp`) or 1-launch persistent megakernel!
    fn decode_m1_greedy_graphed(&mut self, cur_tok: u32, cur_pos: usize, save_h: bool) -> EResult<u32> {
        let h_bytes = self.cfg.hidden_size * 2;
        self.gpu
            .h2d(self.scratch.tok_ids.ptr(), &cur_tok.to_le_bytes(), &self.gpu.compute)?;
        let pos_i32 = cur_pos as i32;
        let slot_i32 = self.gdn_slot as i32;
        self.gpu
            .h2d(self.scratch.d_pos.ptr(), &pos_i32.to_le_bytes(), &self.gpu.compute)?;
        self.gpu
            .h2d(self.scratch.d_gdn_slot.ptr(), &slot_i32.to_le_bytes(), &self.gpu.compute)?;

        if self.can_use_megakernel() {
            self.enqueue_decode_megakernel(1)?;
            if save_h {
                self.gpu.d2d(
                    self.scratch.last_h_nextn.ptr(),
                    self.scratch.x_norm.ptr(),
                    h_bytes,
                    &self.gpu.compute,
                )?;
            }
        } else {
            let s = &self.gpu.compute;
            let effective_snaps = self.use_gdn_mega(1);
            let key = (GRAPH_TRUNK_GREEDY_M1, 1, save_h, effective_snaps);
            let run_body = |this: &Self| -> EResult<()> {
                let st = &this.gpu.compute;
                this.enqueue_trunk_body(
                    1,
                    this.scratch.d_pos.ptr(),
                    0,
                    this.scratch.d_gdn_slot.ptr(),
                    1,
                    effective_snaps,
                )?;
                if save_h {
                    this.gpu.d2d(
                        this.scratch.last_h_nextn.ptr(),
                        this.scratch.x_norm.ptr(),
                        h_bytes,
                        st,
                    )?;
                }
                this.kern.argmax_prob_f32(
                    st,
                    this.scratch.logits_f32.ptr(),
                    this.scratch.argmax_parts.ptr(),
                    this.scratch.out_ids.ptr(),
                    this.scratch.argmax_prob.ptr(),
                    this.cfg.vocab_size,
                )
            };

            if self.graphs.enabled() && self.runner_cfg.use_ommasf_prefill {
                if let Some(exec) = self.graphs.get(&key) {
                    exec.launch(s)?;
                } else if self.graphs.can_insert() {
                    s.begin_capture(CaptureMode::ThreadLocal)?;
                    let cap_res = run_body(self);
                    let graph = s.end_capture()?;
                    cap_res?;
                    let exec = graph.instantiate()?;
                    exec.upload(s)?;
                    exec.launch(s)?;
                    self.graphs.insert(key, exec);
                } else {
                    run_body(self)?;
                }
            } else {
                run_body(self)?;
            }
            if effective_snaps {
                self.gdn_slot = (self.gdn_slot + 1) % self.gdn.ring_slots;
            }
        }

        let s = &self.gpu.compute;
        let mut id_bytes = [0u8; 4];
        self.gpu.d2h(&mut id_bytes, self.scratch.out_ids.ptr(), s)?;
        s.synchronize()?;
        Ok(u32::from_le_bytes(id_bytes))
    }

    /// Run 1 graph-captured MTP draft step with probability cutoff (for `p_min > 0.0` or sampling).
    fn mtp_draft_step_graphed(&mut self, tok: u32, mtp_pos: usize, is_step0: bool) -> EResult<(u32, f32)> {
        let s = &self.gpu.compute;
        self.gpu
            .h2d(self.scratch.tok_ids.ptr(), &tok.to_le_bytes(), s)?;
        let pos_i32 = mtp_pos as i32;
        self.gpu
            .h2d(self.scratch.d_mtp_pos.ptr(), &pos_i32.to_le_bytes(), s)?;

        let seg = if is_step0 { GRAPH_MTP_STEP0 } else { GRAPH_MTP_CHAIN };
        let h_in = if is_step0 {
            self.scratch.last_h_nextn.ptr()
        } else {
            self.scratch.mtp_h_norm.ptr()
        };
        let key = (seg, 1, false, false);

        if self.graphs.enabled() {
            if let Some(exec) = self.graphs.get(&key) {
                exec.launch(s)?;
            } else if self.graphs.can_insert() {
                s.begin_capture(CaptureMode::ThreadLocal)?;
                let cap_res = self.enqueue_mtp_body(
                    1,
                    self.scratch.tok_ids.ptr(),
                    h_in,
                    self.scratch.d_mtp_pos.ptr(),
                    0,
                    true,
                    self.scratch.argmax_id.ptr(),
                );
                let graph = s.end_capture()?;
                cap_res?;
                let exec = graph.instantiate()?;
                exec.upload(s)?;
                exec.launch(s)?;
                self.graphs.insert(key, exec);
            } else {
                self.enqueue_mtp_body(
                    1,
                    self.scratch.tok_ids.ptr(),
                    h_in,
                    self.scratch.d_mtp_pos.ptr(),
                    0,
                    true,
                    self.scratch.argmax_id.ptr(),
                )?;
            }
        } else {
            self.enqueue_mtp_body(
                1,
                self.scratch.tok_ids.ptr(),
                h_in,
                0,
                mtp_pos,
                true,
                self.scratch.argmax_id.ptr(),
            )?;
        }

        let s = &self.gpu.compute;
        let mut id_bytes = [0u8; 4];
        let mut prob_bytes = [0u8; 4];
        self.gpu.d2h(&mut id_bytes, self.scratch.argmax_id.ptr(), s)?;
        self.gpu
            .d2h(&mut prob_bytes, self.scratch.argmax_prob.ptr(), s)?;
        s.synchronize()?;
        Ok((u32::from_le_bytes(id_bytes), f32::from_le_bytes(prob_bytes)))
    }

    fn draft_mtp(
        &mut self,
        cur_tok: u32,
        cur_pos: usize,
        max_k: usize,
        p_min: f32,
    ) -> EResult<Vec<u32>> {
        let mut drafts = Vec::with_capacity(max_k);
        let mut tok = cur_tok;
        for step in 0..max_k {
            let mtp_pos = cur_pos - 1 + step;
            let (next_id, next_prob) = self.mtp_draft_step_graphed(tok, mtp_pos, step == 0)?;
            if step > 0 && p_min > 0.0 && next_prob < p_min {
                break;
            }
            drafts.push(next_id);
            if p_min > 0.0 && next_prob < p_min {
                break;
            }
            tok = next_id;
        }
        Ok(drafts)
    }

    fn greedy_argmax_rows(&self, rows: usize) -> EResult<Vec<u32>> {
        let s = &self.gpu.compute;
        let row_bytes = (self.cfg.vocab_size * 4) as u64;
        for r in 0..rows {
            self.kern.argmax_prob_f32(
                s,
                self.scratch.logits_f32.ptr() + (r as u64) * row_bytes,
                self.scratch.argmax_parts.ptr(),
                self.scratch.out_ids.ptr() + (r as u64) * 4,
                self.scratch.argmax_prob.ptr(),
                self.cfg.vocab_size,
            )?;
        }
        let mut out = vec![0u32; rows];
        let dst =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), rows * 4) };
        self.gpu.d2h(dst, self.scratch.out_ids.ptr(), s)?;
        s.synchronize()?;
        Ok(out)
    }

    fn read_logits_rows(&self, rows: usize) -> EResult<Vec<f32>> {
        let s = &self.gpu.compute;
        let n = rows * self.cfg.vocab_size;
        let mut out = vec![0.0f32; n];
        let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
        self.gpu.d2h(dst, self.scratch.logits_f32.ptr(), s)?;
        s.synchronize()?;
        Ok(out)
    }
}

impl ModelRunner for TernaryBonsaiRunner {
    fn model_id(&self) -> &str {
        &self.cfg.model_name
    }

    fn max_context(&self) -> usize {
        self.runner_cfg.ctx
    }

    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        self.tokenizer.clone()
    }

    fn prefill_tokens(&mut self, prompt_ids: &[u32]) -> EResult<usize> {
        self.gpu.make_current()?;
        let _aff = InferenceAffinity::enter();
        let n = prompt_ids.len();
        if n == 0 {
            return Ok(0);
        }
        if n >= self.runner_cfg.ctx {
            return Err(format!(
                "prompt length {n} >= runner context {}",
                self.runner_cfg.ctx
            )
            .into());
        }
        self.reset_state()?;
        let h_bytes = self.cfg.hidden_size * 2;
        let has_mtp = self.weights.mtp.is_some();

        let step_chunk = if self.runner_cfg.use_ommasf_prefill {
            PREFILL_CHUNK
        } else {
            1
        };
        let mut off = 0usize;
        while off < n {
            let chunk = (n - off).min(step_chunk);
            let is_last = off + chunk == n;
            self.forward_trunk(
                &prompt_ids[off..off + chunk],
                off,
                usize::from(is_last),
                false,
            )?;

            if has_mtp {
                let mtp_rows = if is_last { chunk - 1 } else { chunk };
                if is_last {
                    let last_off = ((chunk - 1) * h_bytes) as u64;
                    self.gpu.d2d(
                        self.scratch.last_h_nextn.ptr(),
                        self.scratch.x_norm.ptr() + last_off,
                        h_bytes,
                        &self.gpu.compute,
                    )?;
                }
                if mtp_rows > 0 {
                    // Pass x_norm directly (read only in mtp_concat_norm before x_norm is reused) -> 0 D2D copy!
                    self.forward_mtp_direct(
                        &prompt_ids[off + 1..off + 1 + mtp_rows],
                        self.scratch.x_norm.ptr(),
                        off,
                        false,
                    )?;
                }
            }
            off += chunk;
        }
        if self.kv.kv_codec == 2 {
            for kslot in 0..self.kv.k.len() {
                let prev_st = self.kv.eg_state[kslot];
                let next_coded = self.maybe_sync_eg_encode(
                    self.kv.k[kslot].ptr(),
                    self.kv.v[kslot].ptr(),
                    self.kv.eg_coded[kslot].ptr(),
                    prev_st,
                    n,
                )?;
                self.kv.eg_state[kslot].coded = next_coded;
            }
            if let (Some(mk), Some(mv), Some(ms)) = (
                self.kv.mtp_k.as_ref(),
                self.kv.mtp_v.as_ref(),
                self.kv.mtp_eg_state,
            ) {
                let mp = self.kv.mtp_eg_coded_ptr();
                if mp != 0 {
                    let mc = self.maybe_sync_eg_encode(mk.ptr(), mv.ptr(), mp, ms, n.saturating_sub(1))?;
                    if let Some(st) = &mut self.kv.mtp_eg_state {
                        st.coded = mc;
                    }
                }
            }
        }
        self.gpu.compute.synchronize()?;
        self.pos = n;
        Ok(n)
    }

    fn prefill_logits(&mut self, prompt_ids: &[u32]) -> EResult<Vec<f32>> {
        self.prefill_tokens(prompt_ids)?;
        self.read_logits_rows(1)
    }

    fn generate_stream_summary(
        &mut self,
        prompt_ids: &[u32],
        opts: &GenOptions,
        on_token: &mut dyn FnMut(&GeneratedToken) -> bool,
    ) -> EResult<GenerationSummary> {
        self.gpu.make_current()?;
        let _aff = InferenceAffinity::enter();
        if prompt_ids.is_empty() {
            return Err("empty prompt".into());
        }

        let t_pre = Instant::now();
        self.prefill_tokens(prompt_ids)?;

        let sample_cfg = SampleConfig {
            temperature: opts.temperature,
            top_k: if opts.temperature > 0.0 { 20 } else { 0 },
            top_p: opts.top_p,
            min_p: 0.0,
            seed: opts.seed,
        };

        let first_tok = if opts.temperature <= 0.0 {
            self.greedy_argmax_rows(1)?[0]
        } else {
            let logits = self.read_logits_rows(1)?;
            sample_shared_gumbel(&logits, self.pos as u64, sample_cfg)
        };
        let prefill_secs = t_pre.elapsed().as_secs_f64();

        let tok_ref = self.tokenizer.clone();
        let mut emitted = Vec::new();
        let mut full_text = String::new();
        let mut finish = GenFinish::Length;

        #[allow(clippy::too_many_arguments)]
        fn emit_one(
            id: u32,
            tok: &dyn Tokenizer,
            max_tokens: usize,
            emitted: &mut Vec<u32>,
            full_text: &mut String,
            finish: &mut GenFinish,
            on_token: &mut dyn FnMut(&GeneratedToken) -> bool,
        ) -> bool {
            let delta = tok.decode(&[id], false).unwrap_or_default();
            emitted.push(id);
            full_text.push_str(&delta);
            let keep = on_token(&GeneratedToken { id, text: delta });
            if tok.is_eos(id) {
                *finish = GenFinish::Stop;
                return false;
            }
            if !keep {
                *finish = GenFinish::Cancelled;
                return false;
            }
            if emitted.len() >= max_tokens {
                *finish = GenFinish::Length;
                return false;
            }
            true
        }

        if !emit_one(
            first_tok,
            tok_ref.as_ref(),
            opts.max_tokens,
            &mut emitted,
            &mut full_text,
            &mut finish,
            on_token,
        ) {
            return Ok(GenerationSummary {
                tokens: emitted,
                text: full_text,
                prompt_tokens: prompt_ids.len(),
                cached_tokens: 0,
                decode_tokens: 0,
                prefill_secs,
                decode_secs: 0.0,
                used_spec: false,
                finish,
            });
        }

        let use_spec = self.weights.mtp.is_some()
            && opts.use_mtp.unwrap_or(self.runner_cfg.use_mtp)
            && self.runner_cfg.mtp_draft_n_max > 0;
        let max_k = self.runner_cfg.mtp_draft_n_max.clamp(1, MAX_MTP_DRAFTS);
        let p_min = self.runner_cfg.mtp_draft_p_min;
        let h_bytes = self.cfg.hidden_size * 2;

        let mut cur_tok = first_tok;
        let t_dec = Instant::now();
        let mut decode_tokens = 0usize;

        while emitted.len() < opts.max_tokens && self.pos + 1 < self.runner_cfg.ctx {
            if use_spec {
                let rem_budget = opts.max_tokens - emitted.len();
                let rem_ctx = self.runner_cfg.ctx - self.pos - 1;
                let k_cap = max_k.min(rem_budget).min(rem_ctx);
                if k_cap >= 1 {
                    let (drafts, target_toks) = if opts.temperature <= 0.0 && p_min <= 0.0 {
                        // Fast zero-sync single-graph path!
                        self.mtp_round_greedy_graphed(cur_tok, self.pos, k_cap)?
                    } else {
                        let drafts = self.draft_mtp(cur_tok, self.pos, k_cap, p_min)?;
                        let k = drafts.len();
                        let mut verify_ids = Vec::with_capacity(k + 1);
                        verify_ids.push(cur_tok);
                        verify_ids.extend_from_slice(&drafts);
                        let w = verify_ids.len();

                        self.forward_trunk(&verify_ids, self.pos, w, true)?;
                        self.gpu.d2d(
                            self.scratch.ver_h_nextn.ptr(),
                            self.scratch.x_norm.ptr(),
                            w * h_bytes,
                            &self.gpu.compute,
                        )?;

                        let target_toks = if opts.temperature <= 0.0 {
                            self.greedy_argmax_rows(w)?
                        } else {
                            let logits = self.read_logits_rows(w)?;
                            let v = self.cfg.vocab_size;
                            (0..w)
                                .map(|j| {
                                    sample_shared_gumbel(
                                        &logits[j * v..(j + 1) * v],
                                        (self.pos + j) as u64,
                                        sample_cfg,
                                    )
                                })
                                .collect()
                        };
                        (drafts, target_toks)
                    };

                    let k = drafts.len();
                    let mut acc = 0usize;
                    while acc < k && target_toks[acc] == drafts[acc] {
                        acc += 1;
                    }
                    let committed = acc + 1;

                    // Zero-copy GDN ring rollback: O(1) host pointer advance (0 bytes copied!)
                    self.gdn_slot = (self.gdn_slot + committed) % self.gdn.ring_slots;

                    self.gpu.d2d(
                        self.scratch.last_h_nextn.ptr(),
                        self.scratch.ver_h_nextn.ptr() + (acc * h_bytes) as u64,
                        h_bytes,
                        &self.gpu.compute,
                    )?;

                    if acc > 0 {
                        self.forward_mtp_refresh_graphed(&drafts[0..acc], self.pos)?;
                    }

                    self.total_mtp_rounds += 1;
                    self.total_mtp_drafts += k as u64;
                    self.total_mtp_accepted += acc as u64;
                    self.pos += committed;

                    let mut keep_going = true;
                    for &d_tok in &drafts[..acc] {
                        decode_tokens += 1;
                        if !emit_one(
                            d_tok,
                            tok_ref.as_ref(),
                            opts.max_tokens,
                            &mut emitted,
                            &mut full_text,
                            &mut finish,
                            on_token,
                        ) {
                            keep_going = false;
                            break;
                        }
                    }
                    if !keep_going {
                        break;
                    }
                    let bonus = target_toks[acc];
                    decode_tokens += 1;
                    if !emit_one(
                        bonus,
                        tok_ref.as_ref(),
                        opts.max_tokens,
                        &mut emitted,
                        &mut full_text,
                        &mut finish,
                        on_token,
                    ) {
                        break;
                    }
                    cur_tok = bonus;
                    continue;
                }
            }

            // Plain 1-token decode path (CUDA-graphed!)
            let next_tok = if opts.temperature <= 0.0 {
                self.decode_m1_greedy_graphed(cur_tok, self.pos, use_spec)?
            } else {
                self.forward_trunk(&[cur_tok], self.pos, 1, false)?;
                if use_spec {
                    self.gpu.d2d(
                        self.scratch.last_h_nextn.ptr(),
                        self.scratch.x_norm.ptr(),
                        h_bytes,
                        &self.gpu.compute,
                    )?;
                }
                let logits = self.read_logits_rows(1)?;
                sample_shared_gumbel(&logits, self.pos as u64, sample_cfg)
            };
            self.pos += 1;
            decode_tokens += 1;
            if !emit_one(
                next_tok,
                tok_ref.as_ref(),
                opts.max_tokens,
                &mut emitted,
                &mut full_text,
                &mut finish,
                on_token,
            ) {
                break;
            }
            cur_tok = next_tok;
        }

        let decode_secs = t_dec.elapsed().as_secs_f64();
        Ok(GenerationSummary {
            tokens: emitted,
            text: full_text,
            prompt_tokens: prompt_ids.len(),
            cached_tokens: 0,
            decode_tokens,
            prefill_secs,
            decode_secs,
            used_spec: use_spec,
            finish,
        })
    }
}
