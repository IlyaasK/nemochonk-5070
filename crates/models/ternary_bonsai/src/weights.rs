//! 100% VRAM-resident GGUF weight loader for Ternary-Bonsai-2.5-27B (`5.80 GiB`).
//!
//! Uploads all 64 trunk layers (`PTQ1_0` + `F32`), `token_embd.weight` (`PTQ1_0`),
//! `output.weight` (`PTQ1_0`), `output_norm.weight` (`F32`), Hadamard sign tables,
//! and optional MTP layer `blk.64.*` (`Q4_0` + `F32`) directly from the memory-mapped
//! GGUF file into RTX 5070 GDDR7 with zero PCIe streaming during inference.

use crate::config::BonsaiConfig;
use crate::gguf::{GgmlType, GgufFile};
use nemochonk_cuda::DeviceBuf;
use nemochonk_model::ModelError;

fn upload_typed(
    gguf: &GgufFile,
    name: &str,
    expected_type: GgmlType,
    expected_ne0: usize,
    expected_ne1: usize,
) -> std::result::Result<DeviceBuf, Box<dyn std::error::Error>> {
    let info = gguf.tensor_info(name)?;
    if info.ggml_type != expected_type {
        return Err(ModelError::Invalid(format!(
            "tensor {name}: got type {} ({}), expected {} ({})",
            info.ggml_type.name(),
            info.ggml_type.0,
            expected_type.name(),
            expected_type.0
        ))
        .into());
    }
    if info.ne0() != expected_ne0 || info.ne1() != expected_ne1 {
        return Err(ModelError::Invalid(format!(
            "tensor {name}: got dims [{}, {}], expected [{expected_ne0}, {expected_ne1}]",
            info.ne0(),
            info.ne1()
        ))
        .into());
    }
    let bytes = gguf.tensor_bytes_by_info(info)?;
    let buf = DeviceBuf::alloc(bytes.len())?;
    buf.copy_from_host(bytes)?;
    Ok(buf)
}

fn upload_i8_slice(vals: &[i8]) -> std::result::Result<DeviceBuf, Box<dyn std::error::Error>> {
    // SAFETY: `i8` and `u8` have identical size and alignment (1).
    let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), vals.len()) };
    let buf = DeviceBuf::alloc(bytes.len())?;
    buf.copy_from_host(bytes)?;
    Ok(buf)
}

/// Weights for one GDN linear-attention trunk layer (`il in 0..63, (il+1)%4 != 0`).
pub struct GdnLayerWeights {
    pub attn_norm: DeviceBuf,           // F32 [5120]
    pub post_attn_norm: DeviceBuf,      // F32 [5120]
    pub attn_qkv: DeviceBuf,            // PTQ1_0 [5120, 10240]
    pub attn_gate: DeviceBuf,           // PTQ1_0 [5120, 6144]
    pub ssm_alpha: DeviceBuf,           // F32 [5120, 48] (primal!)
    pub ssm_beta: DeviceBuf,            // F32 [5120, 48] (primal!)
    pub ssm_conv1d: DeviceBuf,          // F32 [4, 10240]
    pub ssm_a: DeviceBuf,               // F32 [48] (already -exp(A_log) < 0)
    pub ssm_dt_bias: DeviceBuf,         // F32 [48]
    pub ssm_norm: DeviceBuf,            // F32 [128]
    pub ssm_out: DeviceBuf,             // PTQ1_0 [6144, 5120] (gdn_v_perm + D_6144 + H_1024)
    pub ffn_gate: DeviceBuf,            // PTQ1_0 [5120, 17408]
    pub ffn_up: DeviceBuf,              // PTQ1_0 [5120, 17408]
    pub ffn_down: DeviceBuf,            // PTQ1_0 [17408, 5120]
}

/// Weights for one Full-Attention trunk layer (`il in {3, 7, ..., 63}`).
pub struct FullAttnLayerWeights {
    pub attn_norm: DeviceBuf,      // F32 [5120]
    pub post_attn_norm: DeviceBuf, // F32 [5120]
    pub attn_q: DeviceBuf,         // PTQ1_0 [5120, 12288] (fused Q + Gate)
    pub attn_k: DeviceBuf,         // PTQ1_0 [5120, 1024]
    pub attn_v: DeviceBuf,         // PTQ1_0 [5120, 1024]
    pub attn_q_norm: DeviceBuf,    // F32 [256]
    pub attn_k_norm: DeviceBuf,    // F32 [256]
    pub attn_output: DeviceBuf,    // PTQ1_0 [6144, 5120]
    pub ffn_gate: DeviceBuf,       // PTQ1_0 [5120, 17408]
    pub ffn_up: DeviceBuf,         // PTQ1_0 [5120, 17408]
    pub ffn_down: DeviceBuf,       // PTQ1_0 [17408, 5120]
}

pub enum TrunkLayerWeights {
    Gdn(GdnLayerWeights),
    FullAttn(FullAttnLayerWeights),
}

/// Weights for the `blk.64.*` MTP draft layer (`Q4_0` + `F32`, NOT Hadamard-rotated!).
pub struct MtpLayerWeights {
    pub enorm: DeviceBuf,            // F32 [5120]
    pub hnorm: DeviceBuf,            // F32 [5120]
    pub eh_proj: DeviceBuf,          // Q4_0 [10240, 5120]
    pub attn_norm: DeviceBuf,        // F32 [5120]
    pub attn_q: DeviceBuf,           // Q4_0 [5120, 12288]
    pub attn_k: DeviceBuf,           // Q4_0 [5120, 1024]
    pub attn_v: DeviceBuf,           // Q4_0 [5120, 1024]
    pub attn_q_norm: DeviceBuf,      // F32 [256]
    pub attn_k_norm: DeviceBuf,      // F32 [256]
    pub attn_output: DeviceBuf,      // Q4_0 [6144, 5120]
    pub post_attn_norm: DeviceBuf,   // F32 [5120]
    pub ffn_gate: DeviceBuf,         // Q4_0 [5120, 17408]
    pub ffn_up: DeviceBuf,           // Q4_0 [5120, 17408]
    pub ffn_down: DeviceBuf,         // Q4_0 [17408, 5120]
    pub shared_head_norm: DeviceBuf, // F32 [5120]
}

/// All VRAM-resident weights for Ternary-Bonsai-2.5-27B (+ optional MTP draft head).
pub struct BonsaiWeights {
    pub cfg: BonsaiConfig,
    pub token_embd: DeviceBuf,  // PTQ1_0 [5120, 248320] (inverse Hadamard)
    pub output: DeviceBuf,      // PTQ1_0 [5120, 248320] (forward Hadamard)
    pub output_norm: DeviceBuf, // F32 [5120]
    pub signs_5120: DeviceBuf,  // i8 [5120]
    pub signs_6144: DeviceBuf,  // i8 [6144]
    pub signs_17408: DeviceBuf, // i8 [17408]
    pub layers: Vec<TrunkLayerWeights>,
    pub mtp: Option<MtpLayerWeights>,
    pub total_vram_bytes: usize,
}

impl BonsaiWeights {
    /// Load all weights from `gguf` directly into VRAM (100% resident on RTX 5070 12 GB).
    pub fn load_from_gguf(
        gguf: &GgufFile,
        cfg: &BonsaiConfig,
        load_mtp: bool,
    ) -> std::result::Result<Self, Box<dyn std::error::Error>> {
        let h = cfg.hidden_size; // 5120
        let f = cfg.intermediate_size; // 17408
        let v = cfg.vocab_size; // 248320
        let q_dim = cfg.num_q_heads * cfg.head_dim; // 6144
        let kv_dim = cfg.num_kv_heads * cfg.head_dim; // 1024
        let conv_dim = cfg.ssm_conv_dim; // 10240
        let ssm_v_dim = cfg.ssm_inner_size; // 6144
        let ssm_nv = cfg.ssm_num_v_heads; // 48

        let token_embd = upload_typed(gguf, "token_embd.weight", GgmlType::PTQ1_0, h, v)?;
        let output = upload_typed(gguf, "output.weight", GgmlType::PTQ1_0, h, v)?;
        let output_norm = upload_typed(gguf, "output_norm.weight", GgmlType::F32, h, 1)?;

        let signs_5120 = upload_i8_slice(cfg.hadamard.signs(h)?)?;
        let signs_6144 = upload_i8_slice(cfg.hadamard.signs(q_dim)?)?;
        let signs_17408 = upload_i8_slice(cfg.hadamard.signs(f)?)?;

        let mut total_vram_bytes = token_embd.len()
            + output.len()
            + output_norm.len()
            + signs_5120.len()
            + signs_6144.len()
            + signs_17408.len();

        let mut layers = Vec::with_capacity(cfg.num_trunk_layers);
        for il in 0..cfg.num_trunk_layers {
            let p = format!("blk.{il}");
            if cfg.is_full_attention_layer(il) {
                let lw = FullAttnLayerWeights {
                    attn_norm: upload_typed(gguf, &format!("{p}.attn_norm.weight"), GgmlType::F32, h, 1)?,
                    post_attn_norm: upload_typed(gguf, &format!("{p}.post_attention_norm.weight"), GgmlType::F32, h, 1)?,
                    attn_q: upload_typed(gguf, &format!("{p}.attn_q.weight"), GgmlType::PTQ1_0, h, q_dim * 2)?,
                    attn_k: upload_typed(gguf, &format!("{p}.attn_k.weight"), GgmlType::PTQ1_0, h, kv_dim)?,
                    attn_v: upload_typed(gguf, &format!("{p}.attn_v.weight"), GgmlType::PTQ1_0, h, kv_dim)?,
                    attn_q_norm: upload_typed(gguf, &format!("{p}.attn_q_norm.weight"), GgmlType::F32, cfg.head_dim, 1)?,
                    attn_k_norm: upload_typed(gguf, &format!("{p}.attn_k_norm.weight"), GgmlType::F32, cfg.head_dim, 1)?,
                    attn_output: upload_typed(gguf, &format!("{p}.attn_output.weight"), GgmlType::PTQ1_0, q_dim, h)?,
                    ffn_gate: upload_typed(gguf, &format!("{p}.ffn_gate.weight"), GgmlType::PTQ1_0, h, f)?,
                    ffn_up: upload_typed(gguf, &format!("{p}.ffn_up.weight"), GgmlType::PTQ1_0, h, f)?,
                    ffn_down: upload_typed(gguf, &format!("{p}.ffn_down.weight"), GgmlType::PTQ1_0, f, h)?,
                };
                total_vram_bytes += lw.attn_norm.len()
                    + lw.post_attn_norm.len()
                    + lw.attn_q.len()
                    + lw.attn_k.len()
                    + lw.attn_v.len()
                    + lw.attn_q_norm.len()
                    + lw.attn_k_norm.len()
                    + lw.attn_output.len()
                    + lw.ffn_gate.len()
                    + lw.ffn_up.len()
                    + lw.ffn_down.len();
                layers.push(TrunkLayerWeights::FullAttn(lw));
            } else {
                let lw = GdnLayerWeights {
                    attn_norm: upload_typed(gguf, &format!("{p}.attn_norm.weight"), GgmlType::F32, h, 1)?,
                    post_attn_norm: upload_typed(gguf, &format!("{p}.post_attention_norm.weight"), GgmlType::F32, h, 1)?,
                    attn_qkv: upload_typed(gguf, &format!("{p}.attn_qkv.weight"), GgmlType::PTQ1_0, h, conv_dim)?,
                    attn_gate: upload_typed(gguf, &format!("{p}.attn_gate.weight"), GgmlType::PTQ1_0, h, ssm_v_dim)?,
                    ssm_alpha: upload_typed(gguf, &format!("{p}.ssm_alpha.weight"), GgmlType::F32, h, ssm_nv)?,
                    ssm_beta: upload_typed(gguf, &format!("{p}.ssm_beta.weight"), GgmlType::F32, h, ssm_nv)?,
                    ssm_conv1d: upload_typed(gguf, &format!("{p}.ssm_conv1d.weight"), GgmlType::F32, cfg.ssm_conv_kernel, conv_dim)?,
                    ssm_a: upload_typed(gguf, &format!("{p}.ssm_a"), GgmlType::F32, ssm_nv, 1)?,
                    ssm_dt_bias: upload_typed(gguf, &format!("{p}.ssm_dt.bias"), GgmlType::F32, ssm_nv, 1)?,
                    ssm_norm: upload_typed(gguf, &format!("{p}.ssm_norm.weight"), GgmlType::F32, cfg.ssm_head_dim, 1)?,
                    ssm_out: upload_typed(gguf, &format!("{p}.ssm_out.weight"), GgmlType::PTQ1_0, ssm_v_dim, h)?,
                    ffn_gate: upload_typed(gguf, &format!("{p}.ffn_gate.weight"), GgmlType::PTQ1_0, h, f)?,
                    ffn_up: upload_typed(gguf, &format!("{p}.ffn_up.weight"), GgmlType::PTQ1_0, h, f)?,
                    ffn_down: upload_typed(gguf, &format!("{p}.ffn_down.weight"), GgmlType::PTQ1_0, f, h)?,
                };
                total_vram_bytes += lw.attn_norm.len()
                    + lw.post_attn_norm.len()
                    + lw.attn_qkv.len()
                    + lw.attn_gate.len()
                    + lw.ssm_alpha.len()
                    + lw.ssm_beta.len()
                    + lw.ssm_conv1d.len()
                    + lw.ssm_a.len()
                    + lw.ssm_dt_bias.len()
                    + lw.ssm_norm.len()
                    + lw.ssm_out.len()
                    + lw.ffn_gate.len()
                    + lw.ffn_up.len()
                    + lw.ffn_down.len();
                layers.push(TrunkLayerWeights::Gdn(lw));
            }
        }

        let mtp = if load_mtp && cfg.num_mtp_layers > 0 {
            let il = cfg.num_trunk_layers;
            let p = format!("blk.{il}");
            if gguf.has_tensor(&format!("{p}.nextn.eh_proj.weight")) {
                let mw = MtpLayerWeights {
                    enorm: upload_typed(gguf, &format!("{p}.nextn.enorm.weight"), GgmlType::F32, h, 1)?,
                    hnorm: upload_typed(gguf, &format!("{p}.nextn.hnorm.weight"), GgmlType::F32, h, 1)?,
                    eh_proj: upload_typed(gguf, &format!("{p}.nextn.eh_proj.weight"), GgmlType::Q4_0, 2 * h, h)?,
                    attn_norm: upload_typed(gguf, &format!("{p}.attn_norm.weight"), GgmlType::F32, h, 1)?,
                    attn_q: upload_typed(gguf, &format!("{p}.attn_q.weight"), GgmlType::Q4_0, h, q_dim * 2)?,
                    attn_k: upload_typed(gguf, &format!("{p}.attn_k.weight"), GgmlType::Q4_0, h, kv_dim)?,
                    attn_v: upload_typed(gguf, &format!("{p}.attn_v.weight"), GgmlType::Q4_0, h, kv_dim)?,
                    attn_q_norm: upload_typed(gguf, &format!("{p}.attn_q_norm.weight"), GgmlType::F32, cfg.head_dim, 1)?,
                    attn_k_norm: upload_typed(gguf, &format!("{p}.attn_k_norm.weight"), GgmlType::F32, cfg.head_dim, 1)?,
                    attn_output: upload_typed(gguf, &format!("{p}.attn_output.weight"), GgmlType::Q4_0, q_dim, h)?,
                    post_attn_norm: upload_typed(gguf, &format!("{p}.post_attention_norm.weight"), GgmlType::F32, h, 1)?,
                    ffn_gate: upload_typed(gguf, &format!("{p}.ffn_gate.weight"), GgmlType::Q4_0, h, f)?,
                    ffn_up: upload_typed(gguf, &format!("{p}.ffn_up.weight"), GgmlType::Q4_0, h, f)?,
                    ffn_down: upload_typed(gguf, &format!("{p}.ffn_down.weight"), GgmlType::Q4_0, f, h)?,
                    shared_head_norm: upload_typed(gguf, &format!("{p}.nextn.shared_head_norm.weight"), GgmlType::F32, h, 1)?,
                };
                total_vram_bytes += mw.enorm.len()
                    + mw.hnorm.len()
                    + mw.eh_proj.len()
                    + mw.attn_norm.len()
                    + mw.attn_q.len()
                    + mw.attn_k.len()
                    + mw.attn_v.len()
                    + mw.attn_q_norm.len()
                    + mw.attn_k_norm.len()
                    + mw.attn_output.len()
                    + mw.post_attn_norm.len()
                    + mw.ffn_gate.len()
                    + mw.ffn_up.len()
                    + mw.ffn_down.len()
                    + mw.shared_head_norm.len();
                Some(mw)
            } else {
                None
            }
        } else {
            None
        };

        Ok(BonsaiWeights {
            cfg: cfg.clone(),
            token_embd,
            output,
            output_norm,
            signs_5120,
            signs_6144,
            signs_17408,
            layers,
            mtp,
            total_vram_bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn validates_all_866_tensors_in_real_gguf_without_gpu() {
        let dir = Path::new("/home/ilyaas/models/Ternary-Bonsai-2.5-27B-GGUF");
        let Ok(path) = BonsaiConfig::resolve_gguf_path(dir) else {
            return;
        };
        let gguf = GgufFile::open(&path).unwrap();
        let cfg = BonsaiConfig::from_gguf(&gguf).unwrap();
        let h = cfg.hidden_size;
        let f = cfg.intermediate_size;
        let v = cfg.vocab_size;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;

        let mut checked = 0usize;
        let mut total_bytes = 0usize;
        let mut check = |name: &str, ty: GgmlType, ne0: usize, ne1: usize| {
            let info = gguf.tensor_info(name).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(info.ggml_type, ty, "{name} type mismatch");
            assert_eq!(info.ne0(), ne0, "{name} ne0 mismatch");
            assert_eq!(info.ne1(), ne1, "{name} ne1 mismatch");
            total_bytes += info.n_bytes;
            checked += 1;
        };

        check("token_embd.weight", GgmlType::PTQ1_0, h, v);
        check("output.weight", GgmlType::PTQ1_0, h, v);
        check("output_norm.weight", GgmlType::F32, h, 1);

        for il in 0..cfg.num_trunk_layers {
            let p = format!("blk.{il}");
            check(&format!("{p}.attn_norm.weight"), GgmlType::F32, h, 1);
            check(&format!("{p}.post_attention_norm.weight"), GgmlType::F32, h, 1);
            if cfg.is_full_attention_layer(il) {
                check(&format!("{p}.attn_q.weight"), GgmlType::PTQ1_0, h, q_dim * 2);
                check(&format!("{p}.attn_k.weight"), GgmlType::PTQ1_0, h, kv_dim);
                check(&format!("{p}.attn_v.weight"), GgmlType::PTQ1_0, h, kv_dim);
                check(&format!("{p}.attn_q_norm.weight"), GgmlType::F32, cfg.head_dim, 1);
                check(&format!("{p}.attn_k_norm.weight"), GgmlType::F32, cfg.head_dim, 1);
                check(&format!("{p}.attn_output.weight"), GgmlType::PTQ1_0, q_dim, h);
            } else {
                check(&format!("{p}.attn_qkv.weight"), GgmlType::PTQ1_0, h, cfg.ssm_conv_dim);
                check(&format!("{p}.attn_gate.weight"), GgmlType::PTQ1_0, h, cfg.ssm_inner_size);
                check(&format!("{p}.ssm_alpha.weight"), GgmlType::F32, h, cfg.ssm_num_v_heads);
                check(&format!("{p}.ssm_beta.weight"), GgmlType::F32, h, cfg.ssm_num_v_heads);
                check(&format!("{p}.ssm_conv1d.weight"), GgmlType::F32, cfg.ssm_conv_kernel, cfg.ssm_conv_dim);
                check(&format!("{p}.ssm_a"), GgmlType::F32, cfg.ssm_num_v_heads, 1);
                check(&format!("{p}.ssm_dt.bias"), GgmlType::F32, cfg.ssm_num_v_heads, 1);
                check(&format!("{p}.ssm_norm.weight"), GgmlType::F32, cfg.ssm_head_dim, 1);
                check(&format!("{p}.ssm_out.weight"), GgmlType::PTQ1_0, cfg.ssm_inner_size, h);
            }
            check(&format!("{p}.ffn_gate.weight"), GgmlType::PTQ1_0, h, f);
            check(&format!("{p}.ffn_up.weight"), GgmlType::PTQ1_0, h, f);
            check(&format!("{p}.ffn_down.weight"), GgmlType::PTQ1_0, f, h);
        }

        // MTP layer blk.64.* (15 tensors, Q4_0 + F32)
        let p = "blk.64";
        check(&format!("{p}.nextn.enorm.weight"), GgmlType::F32, h, 1);
        check(&format!("{p}.nextn.hnorm.weight"), GgmlType::F32, h, 1);
        check(&format!("{p}.nextn.eh_proj.weight"), GgmlType::Q4_0, 2 * h, h);
        check(&format!("{p}.attn_norm.weight"), GgmlType::F32, h, 1);
        check(&format!("{p}.attn_q.weight"), GgmlType::Q4_0, h, q_dim * 2);
        check(&format!("{p}.attn_k.weight"), GgmlType::Q4_0, h, kv_dim);
        check(&format!("{p}.attn_v.weight"), GgmlType::Q4_0, h, kv_dim);
        check(&format!("{p}.attn_q_norm.weight"), GgmlType::F32, cfg.head_dim, 1);
        check(&format!("{p}.attn_k_norm.weight"), GgmlType::F32, cfg.head_dim, 1);
        check(&format!("{p}.attn_output.weight"), GgmlType::Q4_0, q_dim, h);
        check(&format!("{p}.post_attention_norm.weight"), GgmlType::F32, h, 1);
        check(&format!("{p}.ffn_gate.weight"), GgmlType::Q4_0, h, f);
        check(&format!("{p}.ffn_up.weight"), GgmlType::Q4_0, h, f);
        check(&format!("{p}.ffn_down.weight"), GgmlType::Q4_0, f, h);
        check(&format!("{p}.nextn.shared_head_norm.weight"), GgmlType::F32, h, 1);

        assert_eq!(checked, 866, "must account for every single tensor in GGUF");
        assert_eq!(total_bytes, 6_221_697_024, "exact total tensor byte count");
    }
}
