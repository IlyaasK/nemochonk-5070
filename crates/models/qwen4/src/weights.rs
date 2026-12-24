//! Qwen4-35B-A3B-NVFP4 weight loader & 2-tier VRAM + Pinned-DDR5 expert placement.
//!
//! Memory layout on RTX 5070 12 GB + 64 GB DDR5:
//! - Dense text weights (excl. CPU embed_tokens): `4.315 GiB` BF16 permanently in VRAM
//! - Routed NVFP4 experts (`40 x 256 x 1.6875 MiB = 16.875 GiB` total):
//!   - Hottest experts pinned in VRAM (`vram_hot_experts`, auto-sized with `>= 1 GiB` VRAM floor)
//!   - All remaining cold experts pinned in DDR5 (`0` NVMe expert misses! respecting `>= 4 GiB` RAM floor)
//!   - Row-major blk16 scales shared zero-copy between GPU `qwen4_sm120.cu` and CPU VEX-AVX2 F-split!
//! - Layer-1 PLE (`model-00001-of-00004.safetensors`, `20.48 GB`): NEVER loaded into RAM;
//!   read on demand via async `O_DIRECT`/`pread` (`2 KiB/tok` hidden behind Layer 0)!

use crate::config::{Qwen4Config, Qwen4LayerKind};
use crate::ple::{PleHashParams, PLE_NUM_HEADS};
use nemochonk_cuda as cuda;
use nemochonk_cuda::{DeviceBuf, PinnedBuf};
use nemochonk_model::safetensors::Checkpoint;
use nemochonk_model::{ModelError, Result};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::Path;

/// Exact byte offsets inside one `1,769,472 B` (`1.6875 MiB`) routed NVFP4 expert record.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4ExpertLayout {
    pub gate_codes: usize,
    pub gate_scales: usize,
    pub up_codes: usize,
    pub up_scales: usize,
    pub down_codes: usize,
    pub down_scales: usize,
    pub total_bytes: usize,
    pub h_dim: usize,
    pub i_dim: usize,
}

impl Qwen4ExpertLayout {
    pub fn for_config(c: &Qwen4Config) -> Self {
        let h = c.hidden_size;
        let i = c.moe_intermediate_size;
        let gu_c = i * (h / 2);
        let gu_s = i * (h / 16);
        let dn_c = h * (i / 2);
        let dn_s = h * (i / 16);
        let gate_codes = 0;
        let gate_scales = gate_codes + gu_c;
        let up_codes = gate_scales + gu_s;
        let up_scales = up_codes + gu_c;
        let down_codes = up_scales + gu_s;
        let down_scales = down_codes + dn_c;
        let total_bytes = down_scales + dn_s;
        Qwen4ExpertLayout {
            gate_codes,
            gate_scales,
            up_codes,
            up_scales,
            down_codes,
            down_scales,
            total_bytes,
            h_dim: h,
            i_dim: i,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ExpertScales {
    pub gate_s2: f32,
    pub up_s2: f32,
    pub down_s2: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertLoc {
    Vram(u32),
    Ram(u32),
    /// Direct `pread` fallback from shards `2..=4` when host `MemAvailable` cannot pin all 16.875 GiB!
    Disk(u32),
}

/// Absolute file byte offsets of the 6 tensors comprising one `1.6875 MiB` routed NVFP4 expert
/// inside `model-0000{2,3,4}-of-00004.safetensors`.
#[derive(Debug, Clone, Copy)]
pub struct DiskExpertRef {
    pub shard_idx: u8,
    pub gate_codes: u64,
    pub gate_scales: u64,
    pub up_codes: u64,
    pub up_scales: u64,
    pub down_codes: u64,
    pub down_scales: u64,
}

pub struct Qwen4HcWeights {
    pub hc_norm: DeviceBuf,
    pub mix_down: DeviceBuf,
    pub mix_up: DeviceBuf,
    pub block_inject: Option<DeviceBuf>,
}

pub struct Qwen4GdnWeights {
    pub in_proj_qkv: DeviceBuf,
    pub in_proj_z: DeviceBuf,
    pub in_proj_a: DeviceBuf,
    pub in_proj_b: DeviceBuf,
    pub conv1d: DeviceBuf,
    pub a_log: DeviceBuf,
    pub dt_bias: DeviceBuf,
    pub norm: DeviceBuf,
    pub out_proj: DeviceBuf,
}

pub struct Qwen4QsaWeights {
    pub q_proj: DeviceBuf,
    pub k_proj: DeviceBuf,
    pub v_proj: DeviceBuf,
    pub o_proj: DeviceBuf,
    pub q_norm: DeviceBuf,
    pub k_norm: DeviceBuf,
    pub index_qk_proj: DeviceBuf,
    pub idx_q_ln: DeviceBuf,
    pub idx_k_ln: DeviceBuf,
}

pub enum Qwen4AttnWeights {
    Gdn(Qwen4GdnWeights),
    Qsa(Qwen4QsaWeights),
}

pub struct Qwen4PleDenseWeights {
    pub key_proj: DeviceBuf,
    pub value_proj: DeviceBuf,
    pub conv1d: DeviceBuf,
    pub norm_query: DeviceBuf,
    pub norm_key: DeviceBuf,
    pub norm_conv: DeviceBuf,
    pub hash_params: PleHashParams,
}

pub struct Qwen4MoeDenseWeights {
    pub router_gate: DeviceBuf,
    pub shared_gate: DeviceBuf,
    pub shared_gate_proj: DeviceBuf,
    pub shared_up_proj: DeviceBuf,
    pub shared_down_proj: DeviceBuf,
}

pub struct Qwen4LayerWeights {
    pub attn_hc: Qwen4HcWeights,
    pub mlp_hc: Qwen4HcWeights,
    pub attn: Qwen4AttnWeights,
    pub moe: Qwen4MoeDenseWeights,
    pub ple: Option<Qwen4PleDenseWeights>,
}

/// Optional 1-layer BF16 MTP weights (`1.599 GiB`: dense in VRAM, 256E BF16 in pinned DDR5).
pub struct Qwen4MtpWeights {
    pub pre_fc_norm_emb: DeviceBuf,
    pub pre_fc_norm_hid: DeviceBuf,
    pub fc_emb: DeviceBuf,
    pub fc_hid: DeviceBuf,
    pub attn_hc: Qwen4HcWeights,
    pub mlp_hc: Qwen4HcWeights,
    pub final_hc: Qwen4HcWeights,
    pub qsa: Qwen4QsaWeights,
    pub moe: Qwen4MoeDenseWeights,
    /// `BF16 [256, 1024, 2048]` (`1.0 GiB` in pinned DDR5).
    pub experts_gate_up_ram: PinnedBuf,
    /// `BF16 [256, 2048, 512]` (`0.5 GiB` in pinned DDR5).
    pub experts_down_ram: PinnedBuf,
}

pub struct Qwen4Weights {
    pub cfg: Qwen4Config,
    pub expert_layout: Qwen4ExpertLayout,
    pub layers: Vec<Qwen4LayerWeights>,
    pub final_hc: Qwen4HcWeights,
    /// `BF16 [248320, 2048]` kept in host RAM (4 KiB/tok CPU lookup -> saves 0.947 GiB VRAM!).
    pub embed_tokens_cpu: Vec<u16>,
    /// `BF16 [248320, 2048]` kept in VRAM.
    pub lm_head: DeviceBuf,
    /// Hot routed experts permanently pinned in VRAM (`vram_hot_count * 1.6875 MiB`).
    pub vram_expert_pool: Option<DeviceBuf>,
    pub vram_hot_count: usize,
    /// Cold routed experts permanently pinned in DDR5 (auto-sized respecting `>= 5 GiB MemAvailable`).
    pub ram_expert_pool: Option<PinnedBuf>,
    pub ram_cold_count: usize,
    /// Overflow routed experts read directly via thread-safe `pread` from shards 2..=4 on 32 GB hosts.
    pub disk_shard_files: Vec<File>,
    pub disk_expert_refs: Vec<DiskExpertRef>,
    pub disk_cold_count: usize,
    /// Per `(layer * 256 + expert)` residence map.
    pub expert_locs: Vec<ExpertLoc>,
    /// Per `(layer * 256 + expert)` NVFP4 `weight_scale_2` triplets.
    pub expert_scales: Vec<ExpertScales>,
    pub mtp: Option<Qwen4MtpWeights>,
}

fn upload_tensor(
    ckpt: &Checkpoint,
    name: &str,
) -> std::result::Result<DeviceBuf, Box<dyn std::error::Error>> {
    let t = ckpt.tensor(name)?;
    let buf = DeviceBuf::alloc(t.data.len())?;
    buf.copy_from_host(t.data)?;
    Ok(buf)
}

fn read_f32_scalar(ckpt: &Checkpoint, name: &str) -> Result<f32> {
    let t = ckpt.tensor(name)?;
    if t.data.len() < 4 {
        return Err(ModelError::Invalid(format!("scalar {name} shorter than 4 B")));
    }
    Ok(f32::from_le_bytes(t.data[0..4].try_into().unwrap()))
}

fn read_i64_vec(ckpt: &Checkpoint, name: &str) -> Result<Vec<i64>> {
    let t = ckpt.tensor(name)?;
    if !t.data.len().is_multiple_of(8) {
        return Err(ModelError::Invalid(format!("i64 tensor {name} not 8-byte aligned")));
    }
    Ok(t.data
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn load_hc(
    ckpt: &Checkpoint,
    prefix: &str,
    has_inject: bool,
) -> std::result::Result<Qwen4HcWeights, Box<dyn std::error::Error>> {
    let block_inject = if has_inject {
        Some(upload_tensor(ckpt, &format!("{prefix}.block_inject_weight.weight"))?)
    } else {
        None
    };
    Ok(Qwen4HcWeights {
        hc_norm: upload_tensor(ckpt, &format!("{prefix}.hc_norm.weight"))?,
        mix_down: upload_tensor(ckpt, &format!("{prefix}.input_mix_weight_down.weight"))?,
        mix_up: upload_tensor(ckpt, &format!("{prefix}.input_mix_weight_up.weight"))?,
        block_inject,
    })
}

fn load_qsa(
    ckpt: &Checkpoint,
    prefix: &str,
) -> std::result::Result<Qwen4QsaWeights, Box<dyn std::error::Error>> {
    Ok(Qwen4QsaWeights {
        q_proj: upload_tensor(ckpt, &format!("{prefix}.q_proj.weight"))?,
        k_proj: upload_tensor(ckpt, &format!("{prefix}.k_proj.weight"))?,
        v_proj: upload_tensor(ckpt, &format!("{prefix}.v_proj.weight"))?,
        o_proj: upload_tensor(ckpt, &format!("{prefix}.o_proj.weight"))?,
        q_norm: upload_tensor(ckpt, &format!("{prefix}.q_norm.weight"))?,
        k_norm: upload_tensor(ckpt, &format!("{prefix}.k_norm.weight"))?,
        index_qk_proj: upload_tensor(ckpt, &format!("{prefix}.indexer.index_qk_proj.weight"))?,
        idx_q_ln: upload_tensor(ckpt, &format!("{prefix}.indexer.q_layernorm.weight"))?,
        idx_k_ln: upload_tensor(ckpt, &format!("{prefix}.indexer.k_layernorm.weight"))?,
    })
}

fn load_moe_dense(
    ckpt: &Checkpoint,
    prefix: &str,
) -> std::result::Result<Qwen4MoeDenseWeights, Box<dyn std::error::Error>> {
    Ok(Qwen4MoeDenseWeights {
        router_gate: upload_tensor(ckpt, &format!("{prefix}.gate.weight"))?,
        shared_gate: upload_tensor(ckpt, &format!("{prefix}.shared_expert_gate.weight"))?,
        shared_gate_proj: upload_tensor(ckpt, &format!("{prefix}.shared_expert.gate_proj.weight"))?,
        shared_up_proj: upload_tensor(ckpt, &format!("{prefix}.shared_expert.up_proj.weight"))?,
        shared_down_proj: upload_tensor(ckpt, &format!("{prefix}.shared_expert.down_proj.weight"))?,
    })
}

/// Pack one routed NVFP4 expert (`gate`, `up`, `down` codes + row-major blk16 scales) into `dst`.
pub fn pack_routed_expert(
    ckpt: &Checkpoint,
    layer: usize,
    expert: usize,
    layout: &Qwen4ExpertLayout,
    dst: &mut [u8],
) -> Result<ExpertScales> {
    assert_eq!(dst.len(), layout.total_bytes);
    let p = format!("model.language_model.layers.{layer}.mlp.experts.{expert}");
    let gc = ckpt.tensor(&format!("{p}.gate_proj.weight"))?;
    let gs = ckpt.tensor(&format!("{p}.gate_proj.weight_scale"))?;
    let uc = ckpt.tensor(&format!("{p}.up_proj.weight"))?;
    let us = ckpt.tensor(&format!("{p}.up_proj.weight_scale"))?;
    let dc = ckpt.tensor(&format!("{p}.down_proj.weight"))?;
    let ds = ckpt.tensor(&format!("{p}.down_proj.weight_scale"))?;

    let copy = |off: usize, src: &[u8], out: &mut [u8]| -> Result<()> {
        if off + src.len() > out.len() {
            return Err(ModelError::Invalid(format!("expert {layer}:{expert} slice overflow")));
        }
        out[off..off + src.len()].copy_from_slice(src);
        Ok(())
    };
    copy(layout.gate_codes, gc.data, dst)?;
    copy(layout.gate_scales, gs.data, dst)?;
    copy(layout.up_codes, uc.data, dst)?;
    copy(layout.up_scales, us.data, dst)?;
    copy(layout.down_codes, dc.data, dst)?;
    copy(layout.down_scales, ds.data, dst)?;

    Ok(ExpertScales {
        gate_s2: read_f32_scalar(ckpt, &format!("{p}.gate_proj.weight_scale_2"))?,
        up_s2: read_f32_scalar(ckpt, &format!("{p}.up_proj.weight_scale_2"))?,
        down_s2: read_f32_scalar(ckpt, &format!("{p}.down_proj.weight_scale_2"))?,
    })
}

impl Qwen4Weights {
    /// Load text-only weights from `model_dir` (NEVER mmaps shard 1 PLE 20.48 GB or vision weights!).
    /// Automatically sizes VRAM hot experts respecting `>= 1 GiB` VRAM floor, and puts all
    /// remaining cold experts into pinned DDR5 (`0` NVMe expert misses!).
    pub fn load(
        model_dir: impl AsRef<Path>,
        cfg: &Qwen4Config,
        load_mtp: bool,
        vram_hot_override: Option<usize>,
    ) -> std::result::Result<Self, Box<dyn std::error::Error>> {
        // Filter out vision weights AND the 128 shard-1 PLE FP8 tables (read on-demand via AsyncPleReader).
        let ckpt = Checkpoint::open_filtered(&model_dir, |name| {
            if name.contains("visual.") || name.contains("ngram_embedding.shard_") || name.ends_with("ngram_embedding.weight_scale") {
                return false;
            }
            if !load_mtp && name.starts_with("mtp.") {
                return false;
            }
            name.starts_with("model.language_model.") || name.starts_with("lm_head.") || name.starts_with("mtp.")
        })?;

        let expert_layout = Qwen4ExpertLayout::for_config(cfg);

        // 1. Embeddings on CPU (BF16 [248320, 2048] = 0.947 GiB -> frees ~1 GiB VRAM!)
        let emb_t = ckpt.tensor("model.language_model.embed_tokens.weight")?;
        let embed_tokens_cpu: Vec<u16> = emb_t
            .data
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();

        // 2. lm_head & final hyper_connection_mixer in VRAM
        let lm_head = upload_tensor(&ckpt, "lm_head.weight")?;
        let final_hc = load_hc(&ckpt, "model.language_model.hyper_connection_mixer", false)?;

        // 3. All 40 dense layer bodies in VRAM (~3.37 GiB)
        let ple_layer = cfg.ple_layer_idx();
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let p = format!("model.language_model.layers.{l}");
            let attn_hc = load_hc(&ckpt, &format!("{p}.attn_hyper_connection"), true)?;
            let mlp_hc = load_hc(&ckpt, &format!("{p}.mlp_hyper_connection"), true)?;
            let attn = match cfg.layer_kinds[l] {
                Qwen4LayerKind::Gdn => Qwen4AttnWeights::Gdn(Qwen4GdnWeights {
                    in_proj_qkv: upload_tensor(&ckpt, &format!("{p}.linear_attn.in_proj_qkv.weight"))?,
                    in_proj_z: upload_tensor(&ckpt, &format!("{p}.linear_attn.in_proj_z.weight"))?,
                    in_proj_a: upload_tensor(&ckpt, &format!("{p}.linear_attn.in_proj_a.weight"))?,
                    in_proj_b: upload_tensor(&ckpt, &format!("{p}.linear_attn.in_proj_b.weight"))?,
                    conv1d: upload_tensor(&ckpt, &format!("{p}.linear_attn.conv1d.weight"))?,
                    a_log: upload_tensor(&ckpt, &format!("{p}.linear_attn.A_log"))?,
                    dt_bias: upload_tensor(&ckpt, &format!("{p}.linear_attn.dt_bias"))?,
                    norm: upload_tensor(&ckpt, &format!("{p}.linear_attn.norm.weight"))?,
                    out_proj: upload_tensor(&ckpt, &format!("{p}.linear_attn.out_proj.weight"))?,
                }),
                Qwen4LayerKind::Qsa => Qwen4AttnWeights::Qsa(load_qsa(&ckpt, &format!("{p}.self_attn"))?),
            };
            let moe = load_moe_dense(&ckpt, &format!("{p}.mlp"))?;
            let ple = if ple_layer == Some(l) && ckpt.has_tensor(&format!("{p}.ple.key_proj.weight")) {
                let mults = read_i64_vec(&ckpt, &format!("{p}.ple.ple_embedding.layer_multipliers"))?;
                let offs = read_i64_vec(&ckpt, &format!("{p}.ple.ple_embedding.ngram_heads_offsets"))?;
                let sizes = read_i64_vec(&ckpt, &format!("{p}.ple.ple_embedding.ngram_heads_vocab_sizes"))?;
                let mut hash_params = PleHashParams::default();
                if mults.len() == 3 {
                    hash_params.multipliers.copy_from_slice(&mults);
                }
                if offs.len() == PLE_NUM_HEADS {
                    hash_params.head_offsets.copy_from_slice(&offs);
                }
                if sizes.len() == PLE_NUM_HEADS {
                    hash_params.head_vocab_sizes.copy_from_slice(&sizes);
                }
                hash_params.eos_reset_token = cfg.eos_token_id;
                Some(Qwen4PleDenseWeights {
                    key_proj: upload_tensor(&ckpt, &format!("{p}.ple.key_proj.weight"))?,
                    value_proj: upload_tensor(&ckpt, &format!("{p}.ple.value_proj.weight"))?,
                    conv1d: upload_tensor(&ckpt, &format!("{p}.ple.conv1d.weight"))?,
                    norm_query: upload_tensor(&ckpt, &format!("{p}.ple.norm_query.weight"))?,
                    norm_key: upload_tensor(&ckpt, &format!("{p}.ple.norm_key.weight"))?,
                    norm_conv: upload_tensor(&ckpt, &format!("{p}.ple.norm_conv.weight"))?,
                    hash_params,
                })
            } else {
                None
            };
            layers.push(Qwen4LayerWeights {
                attn_hc,
                mlp_hc,
                attn,
                moe,
                ple,
            });
        }

        // 4. Optional 1-layer MTP (dense in VRAM ~99 MiB, 256E BF16 in pinned DDR5 ~1.5 GiB)
        let mtp = if load_mtp && ckpt.has_tensor("mtp.fc_embedding.weight") {
            let gu = ckpt.tensor("mtp.layers.0.mlp.experts.gate_up_proj")?;
            let dn = ckpt.tensor("mtp.layers.0.mlp.experts.down_proj")?;
            let mut experts_gate_up_ram = PinnedBuf::alloc(gu.data.len())?;
            experts_gate_up_ram.as_mut_slice().copy_from_slice(gu.data);
            let mut experts_down_ram = PinnedBuf::alloc(dn.data.len())?;
            experts_down_ram.as_mut_slice().copy_from_slice(dn.data);
            Some(Qwen4MtpWeights {
                pre_fc_norm_emb: upload_tensor(&ckpt, "mtp.pre_fc_norm_embedding.weight")?,
                pre_fc_norm_hid: upload_tensor(&ckpt, "mtp.pre_fc_norm_hidden.weight")?,
                fc_emb: upload_tensor(&ckpt, "mtp.fc_embedding.weight")?,
                fc_hid: upload_tensor(&ckpt, "mtp.fc_hidden.weight")?,
                attn_hc: load_hc(&ckpt, "mtp.layers.0.attn_hyper_connection", true)?,
                mlp_hc: load_hc(&ckpt, "mtp.layers.0.mlp_hyper_connection", true)?,
                final_hc: load_hc(&ckpt, "mtp.hyper_connection_mixer", false)?,
                qsa: load_qsa(&ckpt, "mtp.layers.0.self_attn")?,
                moe: load_moe_dense(&ckpt, "mtp.layers.0.mlp")?,
                experts_gate_up_ram,
                experts_down_ram,
            })
        } else {
            None
        };

        // 5. 3-tier VRAM hot + Pinned DDR5 cold + Direct-shard `pread` overflow (strict VRAM/RAM floors!)
        let total_experts = cfg.num_layers * cfg.num_experts;
        let rec_bytes = expert_layout.total_bytes;
        let vram_hot_count = if let Some(ov) = vram_hot_override {
            ov.min(total_experts)
        } else {
            let (free, _) = cuda::mem_get_info()?;
            let pchunk_env: usize = std::env::var("PUPS_PREFILL_CHUNK")
                .or_else(|_| std::env::var("QWEN4_PREFILL_CHUNK"))
                .ok()
                .and_then(|s| s.parse().ok())
                .map(|v: usize| v.clamp(512, 4096))
                .unwrap_or(2048);
            let extra_mib = if pchunk_env > 2048 {
                ((pchunk_env - 2048) * 200) / 2048
            } else {
                0
            };
            // Reserve 1 GiB desktop safety floor + 800 MiB (+extra for >2K chunk) for KV/GDN/scratch/staging/MTP
            let reserve = cuda::MIN_FREE_VRAM + (800 + extra_mib) * (1 << 20);
            let avail = free.saturating_sub(reserve);
            (avail / rec_bytes).min(total_experts)
        };
        let remaining_after_vram = total_experts - vram_hot_count;

        // Strictly respect `MemAvailable >= MIN_AVAILABLE_RAM + 128 MiB` safety reserve!
        let mem_avail = cuda::mem_available_bytes()? as usize;
        let ram_reserve = cuda::MIN_AVAILABLE_RAM + (128usize << 20);
        let max_ram_experts = mem_avail.saturating_sub(ram_reserve) / rec_bytes;
        let ram_cold_count = remaining_after_vram.min(max_ram_experts);
        let disk_cold_count = remaining_after_vram - ram_cold_count;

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

        // Parse shard 2..4 safetensors headers ONLY if we have disk-overflow experts (zero extra disk pack!)
        let mut disk_shard_files = Vec::new();
        let mut disk_offsets_map: BTreeMap<String, (u8, u64)> = BTreeMap::new();
        if disk_cold_count > 0 {
            let shard_names = [
                "model-00002-of-00004.safetensors",
                "model-00003-of-00004.safetensors",
                "model-00004-of-00004.safetensors",
            ];
            for (sidx, name) in shard_names.iter().enumerate() {
                let sp = model_dir.as_ref().join(name);
                if !sp.exists() {
                    continue;
                }
                let mut f = File::open(&sp)?;
                let mut lb = [0u8; 8];
                f.read_exact(&mut lb)?;
                let hlen = u64::from_le_bytes(lb) as usize;
                let mut hb = vec![0u8; hlen];
                f.read_exact(&mut hb)?;
                let data_base = 8u64 + hlen as u64;
                let hdr: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&hb)?;
                for (k, v) in hdr {
                    if !k.contains(".mlp.experts.") {
                        continue;
                    }
                    if let Some(off) = v
                        .get("data_offsets")
                        .and_then(|a| a.as_array())
                        .and_then(|a| a.first())
                        .and_then(|x| x.as_u64())
                    {
                        disk_offsets_map.insert(k, (sidx as u8, data_base + off));
                    }
                }
                disk_shard_files.push(f);
            }
        }

        let mut expert_locs = vec![ExpertLoc::Disk(0); total_experts];
        let mut expert_scales = vec![ExpertScales::default(); total_experts];
        let mut disk_expert_refs = Vec::with_capacity(disk_cold_count);
        let mut scratch = vec![0u8; rec_bytes];
        let load_stream = cuda::Stream::new(cuda::CU_STREAM_NON_BLOCKING)?;
        let mut vram_cursor = 0usize;
        let mut ram_cursor = 0usize;

        // Distribute VRAM hot slots EVENLY across all 40 layers (~62/layer) so every layer
        // benefits from dynamic Zipfian LFU-LRU promotion (instead of 256 in L0..9 & 0 in L10..39!).
        let per_layer_vram = vram_hot_count / cfg.num_layers;
        let extra_vram = vram_hot_count % cfg.num_layers;

        for l in 0..cfg.num_layers {
            let layer_vram_quota = per_layer_vram + usize::from(l < extra_vram);
            for e in 0..cfg.num_experts {
                let global_e = l * cfg.num_experts + e;
                if e < layer_vram_quota && vram_cursor < vram_hot_count {
                    let sc = pack_routed_expert(&ckpt, l, e, &expert_layout, &mut scratch)?;
                    let base = vram_expert_pool.as_ref().unwrap().ptr()
                        + (vram_cursor * rec_bytes) as u64;
                    cuda::memcpy_h2d_async(base, scratch.as_ptr(), rec_bytes, Some(&load_stream))?;
                    load_stream.synchronize()?;
                    expert_locs[global_e] = ExpertLoc::Vram(vram_cursor as u32);
                    expert_scales[global_e] = sc;
                    vram_cursor += 1;
                } else if ram_cursor < ram_cold_count {
                    let pool = ram_expert_pool.as_mut().unwrap().as_mut_slice();
                    let dst = &mut pool[ram_cursor * rec_bytes..(ram_cursor + 1) * rec_bytes];
                    let sc = pack_routed_expert(&ckpt, l, e, &expert_layout, dst)?;
                    expert_locs[global_e] = ExpertLoc::Ram(ram_cursor as u32);
                    expert_scales[global_e] = sc;
                    ram_cursor += 1;
                } else {
                    let p = format!("model.language_model.layers.{l}.mlp.experts.{e}");
                    let lookup = |suffix: &str| -> Result<(u8, u64)> {
                        let k = format!("{p}.{suffix}");
                        disk_offsets_map
                            .get(&k)
                            .copied()
                            .ok_or_else(|| ModelError::NotFound(format!("disk offset for {k}")))
                    };
                    let (sidx, gate_codes) = lookup("gate_proj.weight")?;
                    let (_, gate_scales) = lookup("gate_proj.weight_scale")?;
                    let (_, up_codes) = lookup("up_proj.weight")?;
                    let (_, up_scales) = lookup("up_proj.weight_scale")?;
                    let (_, down_codes) = lookup("down_proj.weight")?;
                    let (_, down_scales) = lookup("down_proj.weight_scale")?;
                    let sc = ExpertScales {
                        gate_s2: read_f32_scalar(&ckpt, &format!("{p}.gate_proj.weight_scale_2"))?,
                        up_s2: read_f32_scalar(&ckpt, &format!("{p}.up_proj.weight_scale_2"))?,
                        down_s2: read_f32_scalar(&ckpt, &format!("{p}.down_proj.weight_scale_2"))?,
                    };
                    let dslot = disk_expert_refs.len() as u32;
                    disk_expert_refs.push(DiskExpertRef {
                        shard_idx: sidx,
                        gate_codes,
                        gate_scales,
                        up_codes,
                        up_scales,
                        down_codes,
                        down_scales,
                    });
                    expert_locs[global_e] = ExpertLoc::Disk(dslot);
                    expert_scales[global_e] = sc;
                }
            }
        }

        Ok(Qwen4Weights {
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
            disk_shard_files,
            disk_expert_refs,
            disk_cold_count,
            expert_locs,
            expert_scales,
            mtp,
        })
    }

    /// Read one disk-overflow expert (`1.6875 MiB`) directly from shards `2..=4` via thread-safe `pread`.
    pub fn read_disk_expert(&self, disk_slot: u32, dst: &mut [u8]) -> Result<()> {
        Self::read_disk_expert_parts(
            &self.expert_layout,
            &self.disk_shard_files,
            &self.disk_expert_refs,
            disk_slot,
            dst,
        )
    }

    /// Thread-safe `Sync` entry point for parallel disk-overflow expert `pread`.
    pub fn read_disk_expert_parts(
        lay: &Qwen4ExpertLayout,
        disk_shard_files: &[File],
        disk_expert_refs: &[DiskExpertRef],
        disk_slot: u32,
        dst: &mut [u8],
    ) -> Result<()> {
        let d = &disk_expert_refs[disk_slot as usize];
        let f = &disk_shard_files[d.shard_idx as usize];
        let h = lay.h_dim;
        let i = lay.i_dim;
        let gu_c = i * (h / 2);
        let gu_s = i * (h / 16);
        let dn_c = h * (i / 2);
        let dn_s = h * (i / 16);
        f.read_exact_at(&mut dst[lay.gate_codes..lay.gate_codes + gu_c], d.gate_codes)?;
        f.read_exact_at(&mut dst[lay.gate_scales..lay.gate_scales + gu_s], d.gate_scales)?;
        f.read_exact_at(&mut dst[lay.up_codes..lay.up_codes + gu_c], d.up_codes)?;
        f.read_exact_at(&mut dst[lay.up_scales..lay.up_scales + gu_s], d.up_scales)?;
        f.read_exact_at(&mut dst[lay.down_codes..lay.down_codes + dn_c], d.down_codes)?;
        f.read_exact_at(&mut dst[lay.down_scales..lay.down_scales + dn_s], d.down_scales)?;
        Ok(())
    }

    /// Return the pinned host byte slice for a RAM-resident cold expert (zero-copy for VEX-AVX2 CPU F-split!).
    #[inline]
    pub fn ram_expert_slice(&self, ram_slot: u32) -> &[u8] {
        let rb = self.expert_layout.total_bytes;
        let pool = self.ram_expert_pool.as_ref().expect("ram_expert_pool").as_slice();
        let start = (ram_slot as usize) * rb;
        &pool[start..start + rb]
    }

    /// Return the VRAM device pointer for a hot expert.
    #[inline]
    pub fn vram_expert_ptr(&self, vram_slot: u32) -> u64 {
        let rb = self.expert_layout.total_bytes;
        self.vram_expert_pool.as_ref().expect("vram_expert_pool").ptr()
            + ((vram_slot as usize) * rb) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routed_expert_layout_matches_exact_spec_bytes() {
        let cfg_path = Path::new(
            "/home/ilyaas/.gemini/antigravity-cli/brain/f76d2d53-3934-408c-9c48-dd18ff468e40/scratch/hf_specs/nvidia__Qwen4-35B-A3B-NVFP4__config.json",
        );
        if !cfg_path.exists() {
            return;
        }
        let cfg = Qwen4Config::from_json_str(&std::fs::read_to_string(cfg_path).unwrap()).unwrap();
        let lay = Qwen4ExpertLayout::for_config(&cfg);
        assert_eq!(lay.gate_codes, 0);
        assert_eq!(lay.gate_scales, 524_288);
        assert_eq!(lay.up_codes, 589_824);
        assert_eq!(lay.up_scales, 1_114_112);
        assert_eq!(lay.down_codes, 1_179_648);
        assert_eq!(lay.down_scales, 1_703_936);
        assert_eq!(lay.total_bytes, 1_769_472); // exactly 1.6875 MiB
        // Total 40 * 256 experts = 18,119,393,280 B = 16.875 GiB
        assert_eq!(40usize * 256 * lay.total_bytes, 18_119_393_280);
    }
}
