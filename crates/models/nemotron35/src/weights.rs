//! VRAM-resident dense backbone, built-in recursive MTP, and LiLiCorr DFlash weight loaders.
//!
//! Verified exact dense VRAM footprint (excluding 1.00 GiB CPU-resident BF16 embeddings):
//! - 40 Mamba-2 FP8 layers: `4.087 GiB`
//! - 8 NoPE GQA FP8 layers (losslessly fused `qkv_proj [4608, 4096]`): `0.266 GiB`
//! - 40 LatentMoE dense (`fc1`, `fc2`, `gate`, NVFP4 `shared_experts`): `1.705 GiB`
//! - FP8 `lm_head`: `0.500 GiB`
//! - Total dense VRAM-hot: `6.557 GiB`!

use crate::config::{LayerKind, LiLiCorrConfig, Nemotron35Config};
use nemochonk_cuda::DeviceBuf;
use nemochonk_model::pack_v2::swizzle_nvfp4_scales_128x4;
use nemochonk_model::safetensors::Checkpoint;
use nemochonk_model::{ModelError, Result};
use std::path::Path;

fn read_f32_scalar(ckpt: &Checkpoint, name: &str) -> Result<f32> {
    let t = ckpt.tensor(name)?;
    if t.data.len() < 4 {
        return Err(ModelError::Invalid(format!(
            "scalar {name} shorter than 4 bytes"
        )));
    }
    Ok(f32::from_le_bytes(t.data[0..4].try_into().unwrap()))
}

fn read_f32_scalar_opt(ckpt: &Checkpoint, name: &str, default: f32) -> f32 {
    read_f32_scalar(ckpt, name).unwrap_or(default)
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

fn upload_nvfp4_swizzled(
    ckpt: &Checkpoint,
    prefix: &str,
    rows: usize,
    k: usize,
) -> std::result::Result<(DeviceBuf, DeviceBuf, f32, f32), Box<dyn std::error::Error>> {
    let w = ckpt.tensor(&format!("{prefix}.weight"))?;
    let s = ckpt.tensor(&format!("{prefix}.weight_scale"))?;
    let s2 = read_f32_scalar(ckpt, &format!("{prefix}.weight_scale_2"))?;
    let in_scale = read_f32_scalar_opt(ckpt, &format!("{prefix}.input_scale"), 1.0);
    let mut swiz = vec![0u8; rows * (k / 16)];
    swizzle_nvfp4_scales_128x4(s.data, rows, rows, k, &mut swiz);
    let d_c = DeviceBuf::alloc(w.data.len())?;
    d_c.copy_from_host(w.data)?;
    let d_s = DeviceBuf::alloc(swiz.len())?;
    d_s.copy_from_host(&swiz)?;
    Ok((d_c, d_s, s2, in_scale))
}

fn upload_bf16_stacked(
    ckpt: &Checkpoint,
    names: &[String],
) -> std::result::Result<DeviceBuf, Box<dyn std::error::Error>> {
    let mut total = 0usize;
    for n in names {
        total += ckpt.tensor(n)?.data.len();
    }
    let mut buf = Vec::with_capacity(total);
    for n in names {
        buf.extend_from_slice(ckpt.tensor(n)?.data);
    }
    let dev = DeviceBuf::alloc(buf.len())?;
    dev.copy_from_host(&buf)?;
    Ok(dev)
}

/// VRAM-resident Mamba-2 layer weights (40 layers).
pub struct Mamba2LayerWeights {
    pub norm: DeviceBuf,          // BF16 [4096]
    pub in_proj_w: DeviceBuf,     // FP8 [18560, 4096]
    pub in_proj_scale: f32,
    pub out_proj_w: DeviceBuf,    // FP8 [4096, 8192]
    pub out_proj_scale: f32,
    pub conv1d_w: DeviceBuf,      // BF16 [10240, 4]
    pub conv1d_b: DeviceBuf,      // BF16 [10240]
    pub a_log: DeviceBuf,         // BF16 [128]
    pub d_skip: DeviceBuf,        // BF16 [128]
    pub dt_bias: DeviceBuf,       // BF16 [128]
    pub mixer_norm: DeviceBuf,    // BF16 [8192]
}

/// VRAM-resident NoPE GQA Attention layer weights (8 layers).
pub struct AttnLayerWeights {
    pub norm: DeviceBuf,          // BF16 [4096]
    /// Losslessly fused FP8 `[q_proj(4096); k_proj(256); v_proj(256)]` = `[4608, 4096]`.
    pub qkv_w: DeviceBuf,
    pub q_scale: f32,
    pub k_scale: f32,
    pub v_scale: f32,
    pub o_proj_w: DeviceBuf,      // FP8 [4096, 4096]
    pub o_proj_scale: f32,
    /// FP8 KV cache scales (`1.0` on backbone layers).
    pub kv_k_scale: f32,
    pub kv_v_scale: f32,
}

/// VRAM-resident dense LatentMoE components (40 backbone + 1 MTP L1).
pub struct LatentMoEDenseWeights {
    pub norm: DeviceBuf,              // BF16 [4096]
    pub fc1_latent_proj: DeviceBuf,   // BF16 [1024, 4096]
    pub fc2_latent_proj: DeviceBuf,   // BF16 [4096, 1024]
    pub gate_weight: DeviceBuf,       // BF16 [512, 4096]
    pub gate_bias: DeviceBuf,         // F32  [512]
    pub shared_up_codes: DeviceBuf,   // NVFP4 U8 [5376, 2048]
    pub shared_up_scales: DeviceBuf,  // swizzled 128x4 F8 [5376, 256]
    pub shared_up_s2: f32,
    pub shared_up_in_scale: f32,
    pub shared_down_codes: DeviceBuf, // NVFP4 U8 [4096, 2688]
    pub shared_down_scales: DeviceBuf,// swizzled 128x4 F8 [4096, 336]
    pub shared_down_s2: f32,
    pub shared_down_in_scale: f32,
}

/// Built-in 2-layer recursive MTP weights (`language_model.mtp.layers.{0,1}`).
pub struct MtpWeights {
    // Layer 0: embed+h concat -> eh_proj -> BF16 NoPE GQA Attention
    pub l0_enorm: DeviceBuf,      // BF16 [4096]
    pub l0_hnorm: DeviceBuf,      // BF16 [4096]
    pub l0_eh_proj: DeviceBuf,    // BF16 [4096, 8192]
    pub l0_norm: DeviceBuf,       // BF16 [4096]
    pub l0_qkv_proj: DeviceBuf,   // fused BF16 [4608, 4096]
    pub l0_o_proj: DeviceBuf,     // BF16 [4096, 4096]
    pub l0_kv_k_scale: f32,       // calibrated ~0.061384
    pub l0_kv_v_scale: f32,       // calibrated ~0.051339
    // Layer 1: LatentMoE + final_layernorm
    pub l1_moe_dense: LatentMoEDenseWeights,
    pub l1_final_layernorm: DeviceBuf, // BF16 [4096]
}

/// Complete dense VRAM-hot weights (+ CPU-resident BF16 embeddings) for Nemotron-3.5.
pub struct Nemotron35DenseWeights {
    pub cfg: Nemotron35Config,
    /// Host RAM BF16 embeddings `[131072, 4096]` (`1.00 GiB`, zero VRAM).
    pub embeddings_bf16: Vec<u16>,
    pub norm_f: DeviceBuf,        // BF16 [4096]
    pub lm_head_w: DeviceBuf,     // FP8 [131072, 4096]
    pub lm_head_scale: f32,
    pub mamba_layers: Vec<Mamba2LayerWeights>,
    pub attn_layers: Vec<AttnLayerWeights>,
    pub moe_layers: Vec<LatentMoEDenseWeights>,
    /// Map backbone layer `0..88` -> index within its kind (`mamba_layers` / `attn_layers` / `moe_layers`).
    pub kind_slot: Vec<usize>,
    pub mtp: Option<MtpWeights>,
}

fn load_latent_moe_dense(
    ckpt: &Checkpoint,
    prefix: &str,
    cfg: &Nemotron35Config,
) -> std::result::Result<LatentMoEDenseWeights, Box<dyn std::error::Error>> {
    let h = cfg.hidden_size;
    let s_inter = cfg.moe_shared_expert_intermediate_size;
    let (shared_up_codes, shared_up_scales, shared_up_s2, shared_up_in_scale) =
        upload_nvfp4_swizzled(ckpt, &format!("{prefix}.mixer.shared_experts.up_proj"), s_inter, h)?;
    let (shared_down_codes, shared_down_scales, shared_down_s2, shared_down_in_scale) =
        upload_nvfp4_swizzled(
            ckpt,
            &format!("{prefix}.mixer.shared_experts.down_proj"),
            h,
            s_inter,
        )?;
    Ok(LatentMoEDenseWeights {
        norm: upload_raw(ckpt, &format!("{prefix}.norm.weight"))?,
        fc1_latent_proj: upload_raw(ckpt, &format!("{prefix}.mixer.fc1_latent_proj.weight"))?,
        fc2_latent_proj: upload_raw(ckpt, &format!("{prefix}.mixer.fc2_latent_proj.weight"))?,
        gate_weight: upload_raw(ckpt, &format!("{prefix}.mixer.gate.weight"))?,
        gate_bias: upload_raw(ckpt, &format!("{prefix}.mixer.gate.e_score_correction_bias"))?,
        shared_up_codes,
        shared_up_scales,
        shared_up_s2,
        shared_up_in_scale,
        shared_down_codes,
        shared_down_scales,
        shared_down_s2,
        shared_down_in_scale,
    })
}

impl Nemotron35DenseWeights {
    /// Load text-only dense backbone (+ optional built-in MTP) weights from `model_dir`.
    /// Skips vision encoder and all routed `.mixer.experts.` tensors (served by `LatentMoeStore`).
    pub fn load(
        model_dir: impl AsRef<Path>,
        cfg: &Nemotron35Config,
        load_mtp: bool,
    ) -> std::result::Result<Self, Box<dyn std::error::Error>> {
        let ckpt = Checkpoint::open_filtered(model_dir, |name| {
            name.starts_with("language_model.") && !name.contains(".mixer.experts.")
        })?;

        // 1. CPU-resident BF16 embeddings (`1.00 GiB`)
        let emb_t = ckpt.tensor("language_model.backbone.embeddings.weight")?;
        let mut embeddings_bf16 = vec![0u16; emb_t.data.len() / 2];
        for (dst, chunk) in embeddings_bf16.iter_mut().zip(emb_t.data.chunks_exact(2)) {
            *dst = u16::from_le_bytes([chunk[0], chunk[1]]);
        }

        // 2. Final norm + FP8 lm_head
        let norm_f = upload_raw(&ckpt, "language_model.backbone.norm_f.weight")?;
        let lm_head_w = upload_raw(&ckpt, "language_model.lm_head.weight")?;
        let lm_head_scale = read_f32_scalar(&ckpt, "language_model.lm_head.weight_scale")?;

        // 3. 88 backbone layers
        let mut mamba_layers = Vec::with_capacity(40);
        let mut attn_layers = Vec::with_capacity(8);
        let mut moe_layers = Vec::with_capacity(40);
        let mut kind_slot = Vec::with_capacity(cfg.num_layers());

        for (l, &kind) in cfg.layers.iter().enumerate() {
            let p = format!("language_model.backbone.layers.{l}");
            match kind {
                LayerKind::Mamba => {
                    kind_slot.push(mamba_layers.len());
                    mamba_layers.push(Mamba2LayerWeights {
                        norm: upload_raw(&ckpt, &format!("{p}.norm.weight"))?,
                        in_proj_w: upload_raw(&ckpt, &format!("{p}.mixer.in_proj.weight"))?,
                        in_proj_scale: read_f32_scalar(
                            &ckpt,
                            &format!("{p}.mixer.in_proj.weight_scale"),
                        )?,
                        out_proj_w: upload_raw(&ckpt, &format!("{p}.mixer.out_proj.weight"))?,
                        out_proj_scale: read_f32_scalar(
                            &ckpt,
                            &format!("{p}.mixer.out_proj.weight_scale"),
                        )?,
                        conv1d_w: upload_raw(&ckpt, &format!("{p}.mixer.conv1d.weight"))?,
                        conv1d_b: upload_raw(&ckpt, &format!("{p}.mixer.conv1d.bias"))?,
                        a_log: upload_raw(&ckpt, &format!("{p}.mixer.A_log"))?,
                        d_skip: upload_raw(&ckpt, &format!("{p}.mixer.D"))?,
                        dt_bias: upload_raw(&ckpt, &format!("{p}.mixer.dt_bias"))?,
                        mixer_norm: upload_raw(&ckpt, &format!("{p}.mixer.norm.weight"))?,
                    });
                }
                LayerKind::Attention => {
                    kind_slot.push(attn_layers.len());
                    // Fuse q_proj [4096,4096], k_proj [256,4096], v_proj [256,4096] -> [4608,4096] FP8
                    let qw = ckpt.tensor(&format!("{p}.mixer.q_proj.weight"))?;
                    let kw = ckpt.tensor(&format!("{p}.mixer.k_proj.weight"))?;
                    let vw = ckpt.tensor(&format!("{p}.mixer.v_proj.weight"))?;
                    let mut qkv_host = Vec::with_capacity(qw.data.len() + kw.data.len() + vw.data.len());
                    qkv_host.extend_from_slice(qw.data);
                    qkv_host.extend_from_slice(kw.data);
                    qkv_host.extend_from_slice(vw.data);
                    let qkv_w = DeviceBuf::alloc(qkv_host.len())?;
                    qkv_w.copy_from_host(&qkv_host)?;

                    attn_layers.push(AttnLayerWeights {
                        norm: upload_raw(&ckpt, &format!("{p}.norm.weight"))?,
                        qkv_w,
                        q_scale: read_f32_scalar(&ckpt, &format!("{p}.mixer.q_proj.weight_scale"))?,
                        k_scale: read_f32_scalar(&ckpt, &format!("{p}.mixer.k_proj.weight_scale"))?,
                        v_scale: read_f32_scalar(&ckpt, &format!("{p}.mixer.v_proj.weight_scale"))?,
                        o_proj_w: upload_raw(&ckpt, &format!("{p}.mixer.o_proj.weight"))?,
                        o_proj_scale: read_f32_scalar(
                            &ckpt,
                            &format!("{p}.mixer.o_proj.weight_scale"),
                        )?,
                        kv_k_scale: read_f32_scalar_opt(
                            &ckpt,
                            &format!("{p}.mixer.k_proj.k_scale"),
                            1.0,
                        ),
                        kv_v_scale: read_f32_scalar_opt(
                            &ckpt,
                            &format!("{p}.mixer.v_proj.v_scale"),
                            1.0,
                        ),
                    });
                }
                LayerKind::Moe => {
                    kind_slot.push(moe_layers.len());
                    moe_layers.push(load_latent_moe_dense(&ckpt, &p, cfg)?);
                }
            }
        }

        // 4. Optional built-in 2-layer recursive MTP
        let mtp = if load_mtp
            && ckpt
                .tensors
                .contains_key("language_model.mtp.layers.0.eh_proj.weight")
        {
            let p0 = "language_model.mtp.layers.0";
            let p1 = "language_model.mtp.layers.1";
            let l0_qkv_proj = upload_bf16_stacked(
                &ckpt,
                &[
                    format!("{p0}.mixer.q_proj.weight"),
                    format!("{p0}.mixer.k_proj.weight"),
                    format!("{p0}.mixer.v_proj.weight"),
                ],
            )?;
            Some(MtpWeights {
                l0_enorm: upload_raw(&ckpt, &format!("{p0}.enorm.weight"))?,
                l0_hnorm: upload_raw(&ckpt, &format!("{p0}.hnorm.weight"))?,
                l0_eh_proj: upload_raw(&ckpt, &format!("{p0}.eh_proj.weight"))?,
                l0_norm: upload_raw(&ckpt, &format!("{p0}.norm.weight"))?,
                l0_qkv_proj,
                l0_o_proj: upload_raw(&ckpt, &format!("{p0}.mixer.o_proj.weight"))?,
                l0_kv_k_scale: read_f32_scalar_opt(
                    &ckpt,
                    &format!("{p0}.mixer.k_proj.k_scale"),
                    0.061384,
                ),
                l0_kv_v_scale: read_f32_scalar_opt(
                    &ckpt,
                    &format!("{p0}.mixer.v_proj.v_scale"),
                    0.051339,
                ),
                l1_moe_dense: load_latent_moe_dense(&ckpt, p1, cfg)?,
                l1_final_layernorm: upload_raw(&ckpt, &format!("{p1}.final_layernorm.weight"))?,
            })
        } else {
            None
        };

        Ok(Nemotron35DenseWeights {
            cfg: cfg.clone(),
            embeddings_bf16,
            norm_f,
            lm_head_w,
            lm_head_scale,
            mamba_layers,
            attn_layers,
            moe_layers,
            kind_slot,
            mtp,
        })
    }
}

/// VRAM-resident LiLiCorr DFlash layer weights (`layers.{0..4}`).
pub struct LiLiCorrLayerWeights {
    pub in_norm: DeviceBuf,
    pub post_norm: DeviceBuf,
    pub q_norm: DeviceBuf,
    pub k_norm: DeviceBuf,
    pub attn_conv_base: DeviceBuf,
    pub attn_conv_proj: DeviceBuf,
    pub mlp_conv_base: DeviceBuf,
    pub mlp_conv_proj: DeviceBuf,
    /// Fused BF16 `[q_proj(4096); k_proj(1024); v_proj(1024)]` = `[6144, 4096]`.
    pub qkv_proj: DeviceBuf,
    /// BF16 `o_proj [4096, 4096]`.
    pub o_proj: DeviceBuf,
    /// Independent NVFP4 `mlp.gate_proj` & `mlp.up_proj` (`[12288, 4096]` each) with exact separate `weight_scale_2`.
    pub mlp_gate_codes: DeviceBuf,
    pub mlp_gate_scales: DeviceBuf,
    pub mlp_gate_s2: f32,
    pub mlp_up_codes: DeviceBuf,
    pub mlp_up_scales: DeviceBuf,
    pub mlp_up_s2: f32,
    /// NVFP4 `mlp.down_proj [4096, 12288]`.
    pub mlp_down_codes: DeviceBuf,
    pub mlp_down_scales: DeviceBuf,
    pub mlp_down_s2: f32,
}

/// Optional 2-layer candidate-lattice correlation head (`lilicorr.*`, `hidden=1024, heads=8`).
pub struct LiLiCorrHeadLayer {
    pub in_norm: DeviceBuf,
    pub qkv_proj: DeviceBuf, // BF16 [3072, 1024]
    pub o_proj: DeviceBuf,   // BF16 [1024, 1024]
    pub post_norm: DeviceBuf,
    pub mlp_gu: DeviceBuf,   // BF16 [2*inter, 1024]
    pub mlp_down: DeviceBuf, // BF16 [1024, inter]
    pub mlp_inter: usize,
}

pub struct LiLiCorrHeadWeights {
    pub hidden_proj: DeviceBuf,           // BF16 [1024, 4096]
    pub tok_embed: Option<DeviceBuf>,     // Optional BF16 [V, 1024]
    pub layers: Vec<LiLiCorrHeadLayer>,   // 2 layers
    pub norm: DeviceBuf,                  // BF16 [1024]
    pub out_proj: DeviceBuf,              // BF16 [1, 1024]
}

/// Complete VRAM-resident `LiLiCorr` DFlash drafter (`1.32 GB`).
pub struct LiLiCorrWeights {
    pub cfg: LiLiCorrConfig,
    pub fc_codes: DeviceBuf,      // NVFP4 [4096, 20480]
    pub fc_scales: DeviceBuf,
    pub fc_s2: f32,
    pub hidden_norm: DeviceBuf,   // BF16 [4096]
    pub layers: Vec<LiLiCorrLayerWeights>,
    pub norm: DeviceBuf,          // BF16 [4096]
    pub lm_head_codes: DeviceBuf, // NVFP4 [131072, 4096]
    pub lm_head_scales: DeviceBuf,
    pub lm_head_s2: f32,
    pub corr_head: Option<LiLiCorrHeadWeights>,
}

fn try_load_lilicorr_head(
    ckpt: &Checkpoint,
    cfg: &LiLiCorrConfig,
) -> std::result::Result<Option<LiLiCorrHeadWeights>, Box<dyn std::error::Error>> {
    let h_proj_name = [
        "lilicorr.hidden_proj.weight",
        "lilicorr.hidden_projection.weight",
        "lilicorr.input_proj.weight",
    ]
    .into_iter()
    .find(|n| ckpt.tensors.contains_key(*n));

    let Some(h_proj_name) = h_proj_name else {
        return Ok(None);
    };
    let hidden_proj = upload_raw(ckpt, h_proj_name)?;
    let tok_embed = [
        "lilicorr.tok_embed.weight",
        "lilicorr.token_embedding.weight",
        "lilicorr.embed_tokens.weight",
    ]
    .into_iter()
    .find(|n| ckpt.tensors.contains_key(*n))
    .map(|n| upload_raw(ckpt, n))
    .transpose()?;

    let mut layers = Vec::with_capacity(cfg.lilicorr_num_layers);
    for l in 0..cfg.lilicorr_num_layers {
        let p = format!("lilicorr.layers.{l}");
        if !ckpt.tensors.contains_key(&format!("{p}.input_layernorm.weight")) {
            return Ok(None);
        }
        let qkv_proj = upload_bf16_stacked(
            ckpt,
            &[
                format!("{p}.self_attn.q_proj.weight"),
                format!("{p}.self_attn.k_proj.weight"),
                format!("{p}.self_attn.v_proj.weight"),
            ],
        )?;
        let gate_t = ckpt.tensor(&format!("{p}.mlp.gate_proj.weight"))?;
        let mlp_inter = gate_t.shape[0];
        let mlp_gu = upload_bf16_stacked(
            ckpt,
            &[
                format!("{p}.mlp.gate_proj.weight"),
                format!("{p}.mlp.up_proj.weight"),
            ],
        )?;
        layers.push(LiLiCorrHeadLayer {
            in_norm: upload_raw(ckpt, &format!("{p}.input_layernorm.weight"))?,
            qkv_proj,
            o_proj: upload_raw(ckpt, &format!("{p}.self_attn.o_proj.weight"))?,
            post_norm: upload_raw(ckpt, &format!("{p}.post_attention_layernorm.weight"))?,
            mlp_gu,
            mlp_down: upload_raw(ckpt, &format!("{p}.mlp.down_proj.weight"))?,
            mlp_inter,
        });
    }

    let norm_name = ["lilicorr.norm.weight", "lilicorr.final_norm.weight"]
        .into_iter()
        .find(|n| ckpt.tensors.contains_key(*n));
    let out_name = [
        "lilicorr.out_proj.weight",
        "lilicorr.head.weight",
        "lilicorr.score_proj.weight",
    ]
    .into_iter()
    .find(|n| ckpt.tensors.contains_key(*n));
    let (Some(norm_name), Some(out_name)) = (norm_name, out_name) else {
        return Ok(None);
    };

    Ok(Some(LiLiCorrHeadWeights {
        hidden_proj,
        tok_embed,
        layers,
        norm: upload_raw(ckpt, norm_name)?,
        out_proj: upload_raw(ckpt, out_name)?,
    }))
}

impl LiLiCorrWeights {
    pub fn load(
        draft_dir: impl AsRef<Path>,
        cfg: &LiLiCorrConfig,
    ) -> std::result::Result<Self, Box<dyn std::error::Error>> {
        let single = draft_dir.as_ref().join("model.safetensors");
        let ckpt = if single.exists() {
            Checkpoint::open_file(&single)?
        } else {
            Checkpoint::open(&draft_dir)?
        };

        let h = cfg.hidden_size;
        let f = cfg.intermediate_size;
        let fc_k = cfg.target_layer_ids.len() * h; // 5 * 4096 = 20480

        let (fc_codes, fc_scales, fc_s2, _) = upload_nvfp4_swizzled(&ckpt, "fc", h, fc_k)?;
        let hidden_norm = upload_raw(&ckpt, "hidden_norm.weight")?;
        let norm = upload_raw(&ckpt, "norm.weight")?;
        let (lm_head_codes, lm_head_scales, lm_head_s2, _) =
            upload_nvfp4_swizzled(&ckpt, "lm_head", cfg.vocab_size, h)?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let p = format!("layers.{l}");
            let qkv_proj = upload_bf16_stacked(
                &ckpt,
                &[
                    format!("{p}.self_attn.q_proj.weight"),
                    format!("{p}.self_attn.k_proj.weight"),
                    format!("{p}.self_attn.v_proj.weight"),
                ],
            )?;
            let o_proj = upload_raw(&ckpt, &format!("{p}.self_attn.o_proj.weight"))?;
            let (mlp_gate_codes, mlp_gate_scales, mlp_gate_s2, _) =
                upload_nvfp4_swizzled(&ckpt, &format!("{p}.mlp.gate_proj"), f, h)?;
            let (mlp_up_codes, mlp_up_scales, mlp_up_s2, _) =
                upload_nvfp4_swizzled(&ckpt, &format!("{p}.mlp.up_proj"), f, h)?;
            let (mlp_down_codes, mlp_down_scales, mlp_down_s2, _) =
                upload_nvfp4_swizzled(&ckpt, &format!("{p}.mlp.down_proj"), h, f)?;

            layers.push(LiLiCorrLayerWeights {
                in_norm: upload_raw(&ckpt, &format!("{p}.input_layernorm.weight"))?,
                post_norm: upload_raw(&ckpt, &format!("{p}.post_attention_layernorm.weight"))?,
                q_norm: upload_raw(&ckpt, &format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: upload_raw(&ckpt, &format!("{p}.self_attn.k_norm.weight"))?,
                attn_conv_base: upload_raw(&ckpt, &format!("{p}.attention_conv.base_kernel"))?,
                attn_conv_proj: upload_raw(
                    &ckpt,
                    &format!("{p}.attention_conv.kernel_projection.weight"),
                )?,
                mlp_conv_base: upload_raw(&ckpt, &format!("{p}.mlp_conv.base_kernel"))?,
                mlp_conv_proj: upload_raw(
                    &ckpt,
                    &format!("{p}.mlp_conv.kernel_projection.weight"),
                )?,
                qkv_proj,
                o_proj,
                mlp_gate_codes,
                mlp_gate_scales,
                mlp_gate_s2,
                mlp_up_codes,
                mlp_up_scales,
                mlp_up_s2,
                mlp_down_codes,
                mlp_down_scales,
                mlp_down_s2,
            });
        }

        let corr_head = try_load_lilicorr_head(&ckpt, cfg)?;

        Ok(LiLiCorrWeights {
            cfg: cfg.clone(),
            fc_codes,
            fc_scales,
            fc_s2,
            hidden_norm,
            layers,
            norm,
            lm_head_codes,
            lm_head_scales,
            lm_head_s2,
            corr_head,
        })
    }
}
