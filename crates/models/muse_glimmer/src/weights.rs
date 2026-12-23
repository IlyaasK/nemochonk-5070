//! Single-slab NVFP4 layer packing & 2-tier VRAM + Pinned-DDR5 loader for Muse-Glimmer-1.5.
//!
//! Each target layer is packed into ONE contiguous 256B-aligned slab (~272.2 MB)
//! containing fused `[q, k, v, gate]`, `o_proj`, fused `[mlp.gate, mlp.up]`,
//! `mlp.down_proj` (with Blackwell `128x4` pre-swizzled FP8 scales), and its
//! 4 BF16 layernorm vectors. That makes streaming any RAM-resident layer across
//! PCIe Gen5 x16 a single `cuMemcpyHtoDAsync` transfer at ~53.8 GB/s.
//!
//! For RAM-resident layers, ALL 4 matrices (`qkvg` gate rows, `o_proj` output rows,
//! `mlp.gate_up`, and `mlp.down_proj`) can be split simultaneously between the GPU
//! PCIe slab and a host-DDR5 CPU slab (in the exact same `128x4` swizzled format!),
//! saturating both PCIe Gen5 (`53.8 GB/s`) and 22-core Arrow Lake VEX-AVX2 (`22.7–92 GB/s`).

use crate::config::{DFlash2Config, MuseConfig};
use nemochonk_cuda::{DeviceBuf, PinnedBuf};
use nemochonk_model::pack_v2::swizzle_nvfp4_scales_128x4;
use nemochonk_model::safetensors::Checkpoint;
use nemochonk_model::{ModelError, Result};
use std::path::Path;

const ALIGN: usize = 256;

#[inline]
const fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

/// Byte offsets of every matrix and norm inside one packed target layer slab.
#[derive(Debug, Clone, Copy)]
pub struct LayerSlabLayout {
    pub qkvg_codes: usize,
    pub qkvg_scales: usize,
    pub o_codes: usize,
    pub o_scales: usize,
    pub gu_codes: usize,
    pub gu_scales: usize,
    pub down_codes: usize,
    pub down_scales: usize,
    pub in_norm: usize,
    pub post_attn_norm: usize,
    pub pre_ffn_norm: usize,
    pub post_ffn_norm: usize,
    pub total_bytes: usize,
    /// Stacked `[q(4096), k(256), v(256), gate_gpu(gate_gpu_n)]` rows on GPU (`4608 + gate_gpu_n`).
    pub qkvg_n: usize,
    /// Number of attention gate rows kept on GPU (`<= 4096`, multiple of 128).
    pub gate_gpu_n: usize,
    /// Number of `o_proj` output rows kept on GPU (`<= H = 6656`, multiple of 128).
    pub o_n: usize,
    pub o_k: usize,
    pub f_dim: usize,
    pub gu_n: usize,
}

impl LayerSlabLayout {
    pub fn for_config(c: &MuseConfig) -> Self {
        Self::for_config_split(c, 0, 0, 0)
    }

    pub fn for_config_f(c: &MuseConfig, f: usize) -> Self {
        Self::for_config_split(c, 0, 0, c.intermediate_size - f)
    }

    pub fn for_config_split(
        c: &MuseConfig,
        gate_cpu: usize,
        o_cpu: usize,
        f_cpu: usize,
    ) -> Self {
        let h = c.hidden_size;
        let q_dim = c.num_q_heads * c.head_dim; // 4096
        let kv_dim = c.num_kv_heads * c.head_dim; // 256
        let gate_gpu_n = q_dim - gate_cpu;
        let o_n = h - o_cpu;
        let f = c.intermediate_size - f_cpu;
        assert!(gate_cpu <= q_dim && gate_cpu.is_multiple_of(128));
        assert!(o_cpu < h && o_cpu.is_multiple_of(128));
        assert!(f > 0 && f <= c.intermediate_size && f.is_multiple_of(128));

        let qkvg_n = q_dim + 2 * kv_dim + gate_gpu_n; // 4608..=8704 (always multiple of 128!)
        let o_k = q_dim; // 4096
        let gu_n = 2 * f;

        let mut off = 0usize;
        let mut alloc = |bytes: usize| -> usize {
            let p = off;
            off = align_up(off + bytes, ALIGN);
            p
        };

        let qkvg_codes = alloc(qkvg_n * (h / 2));
        let qkvg_scales = alloc(qkvg_n * (h / 16));
        let o_codes = alloc(o_n * (o_k / 2));
        let o_scales = alloc(o_n * (o_k / 16));
        let gu_codes = alloc(gu_n * (h / 2));
        let gu_scales = alloc(gu_n * (h / 16));
        let down_codes = alloc(h * (f / 2));
        let down_scales = alloc(h * (f / 16));
        let in_norm = alloc(h * 2);
        let post_attn_norm = alloc(h * 2);
        let pre_ffn_norm = alloc(h * 2);
        let post_ffn_norm = alloc(h * 2);
        let total_bytes = align_up(off, 4096);

        LayerSlabLayout {
            qkvg_codes,
            qkvg_scales,
            o_codes,
            o_scales,
            gu_codes,
            gu_scales,
            down_codes,
            down_scales,
            in_norm,
            post_attn_norm,
            pre_ffn_norm,
            post_ffn_norm,
            total_bytes,
            qkvg_n,
            gate_gpu_n,
            o_n,
            o_k,
            f_dim: f,
            gu_n,
        }
    }
}

/// Byte offsets of the CPU-resident split slice across ALL 4 RAM-layer matrices
/// (`gate_cpu` rows of `self_attn.gate_proj`, `o_cpu` rows of `o_proj`, and `f_cpu`
/// intermediate channels of SwiGLU MLP), stored in the exact same `128x4` swizzled
/// layout used by both VEX-AVX2 CPU decode and GPU W4A4 TMA prefill!
#[derive(Debug, Clone, Copy)]
pub struct CpuFSplitLayout {
    pub gate_cpu: usize,
    pub gate_codes: usize,
    pub gate_scales: usize,
    pub o_cpu: usize,
    pub o_codes: usize,
    pub o_scales: usize,
    pub f_cpu: usize,
    pub gu_n: usize,
    pub gu_codes: usize,
    pub gu_scales: usize,
    pub down_codes: usize,
    pub down_scales: usize,
    pub total_bytes: usize,
}

impl CpuFSplitLayout {
    pub fn for_config(c: &MuseConfig, f_cpu: usize) -> Self {
        Self::for_config_split(c, 0, 0, f_cpu)
    }

    pub fn for_config_split(
        c: &MuseConfig,
        gate_cpu: usize,
        o_cpu: usize,
        f_cpu: usize,
    ) -> Self {
        let h = c.hidden_size;
        let q_dim = c.num_q_heads * c.head_dim;
        assert!(gate_cpu <= q_dim && gate_cpu.is_multiple_of(128));
        assert!(o_cpu < h && o_cpu.is_multiple_of(128));
        assert!(f_cpu < c.intermediate_size && f_cpu.is_multiple_of(128));
        assert!(gate_cpu > 0 || o_cpu > 0 || f_cpu > 0);

        let gu_n = 2 * f_cpu;
        let mut off = 0usize;
        let mut alloc = |bytes: usize| -> usize {
            let p = off;
            off = align_up(off + bytes, ALIGN);
            p
        };

        let gate_codes = alloc(gate_cpu * (h / 2));
        let gate_scales = alloc(gate_cpu * (h / 16));
        let o_codes = alloc(o_cpu * (q_dim / 2));
        let o_scales = alloc(o_cpu * (q_dim / 16));
        let gu_codes = alloc(gu_n * (h / 2));
        let gu_scales = alloc(gu_n * (h / 16));
        let down_codes = alloc(h * (f_cpu / 2));
        let down_scales = alloc(h * (f_cpu / 16));
        let total_bytes = align_up(off, 4096);

        CpuFSplitLayout {
            gate_cpu,
            gate_codes,
            gate_scales,
            o_cpu,
            o_codes,
            o_scales,
            f_cpu,
            gu_n,
            gu_codes,
            gu_scales,
            down_codes,
            down_scales,
            total_bytes,
        }
    }
}

/// Per-layer FP32 quantization scalars (`weight_scale_2` & FFN `input_scale`).
#[derive(Debug, Clone, Copy)]
pub struct LayerScales {
    pub qkvg_s2: f32,
    pub o_s2: f32,
    pub gu_s2: f32,
    pub gu_in_scale: f32,
    pub down_s2: f32,
    pub down_in_scale: f32,
}

fn read_f32_scalar(ckpt: &Checkpoint, name: &str) -> Result<f32> {
    let t = ckpt.tensor(name)?;
    if t.data.len() < 4 {
        return Err(ModelError::Invalid(format!("scalar {name} shorter than 4 bytes")));
    }
    Ok(f32::from_le_bytes(t.data[0..4].try_into().unwrap()))
}

fn pack_stacked_nvfp4(
    ckpt: &Checkpoint,
    names: &[String],
    rows_total: usize,
    k: usize,
    dst_codes: &mut [u8],
    dst_scales: &mut [u8],
) -> Result<()> {
    let row_code_bytes = k / 2;
    let row_scale_bytes = k / 16;
    let mut raw_scales = vec![0u8; rows_total * row_scale_bytes];
    let mut r_off = 0usize;
    for prefix in names {
        let w = ckpt.tensor(&format!("{prefix}.weight"))?;
        let s = ckpt.tensor(&format!("{prefix}.weight_scale"))?;
        let rows = w.shape[0];
        let w_len = rows * row_code_bytes;
        let s_len = rows * row_scale_bytes;
        if w.data.len() != w_len || s.data.len() != s_len {
            return Err(ModelError::Invalid(format!(
                "unexpected NVFP4 tensor size for {prefix}"
            )));
        }
        dst_codes[r_off * row_code_bytes..(r_off + rows) * row_code_bytes]
            .copy_from_slice(w.data);
        raw_scales[r_off * row_scale_bytes..(r_off + rows) * row_scale_bytes]
            .copy_from_slice(s.data);
        r_off += rows;
    }
    if r_off != rows_total {
        return Err(ModelError::Invalid(format!(
            "stacked row count {r_off} != expected {rows_total}"
        )));
    }
    swizzle_nvfp4_scales_128x4(&raw_scales, rows_total, rows_total, k, dst_scales);
    Ok(())
}

fn pack_stacked_nvfp4_at(
    ckpt: &Checkpoint,
    names: &[String],
    rows_total: usize,
    k: usize,
    dst: &mut [u8],
    codes_off: usize,
    scales_off: usize,
) -> Result<()> {
    let codes_len = rows_total * (k / 2);
    let scales_len = rows_total * (k / 16);
    assert!(codes_off + codes_len <= scales_off);
    let (left, right) = dst.split_at_mut(scales_off);
    pack_stacked_nvfp4(
        ckpt,
        names,
        rows_total,
        k,
        &mut left[codes_off..codes_off + codes_len],
        &mut right[..scales_len],
    )
}

/// Pack `[q, k, v, gate[0..gate_gpu_n]]` into `dst` (for GPU slab when `gate_proj` is row-split).
fn pack_qkvg_prefix_at(
    ckpt: &Checkpoint,
    p: &str,
    gate_gpu_n: usize,
    qkvg_n: usize,
    k: usize,
    dst: &mut [u8],
    codes_off: usize,
    scales_off: usize,
) -> Result<()> {
    let row_code_bytes = k / 2;
    let row_scale_bytes = k / 16;
    let codes_len = qkvg_n * row_code_bytes;
    let scales_len = qkvg_n * row_scale_bytes;
    assert!(codes_off + codes_len <= scales_off);
    let mut raw_scales = vec![0u8; scales_len];
    let (left, right) = dst.split_at_mut(scales_off);
    let dst_codes = &mut left[codes_off..codes_off + codes_len];
    let dst_scales = &mut right[..scales_len];

    let mut r_off = 0usize;
    for suffix in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"] {
        let prefix = format!("{p}.{suffix}");
        let w = ckpt.tensor(&format!("{prefix}.weight"))?;
        let s = ckpt.tensor(&format!("{prefix}.weight_scale"))?;
        let rows = w.shape[0];
        dst_codes[r_off * row_code_bytes..(r_off + rows) * row_code_bytes]
            .copy_from_slice(w.data);
        raw_scales[r_off * row_scale_bytes..(r_off + rows) * row_scale_bytes]
            .copy_from_slice(s.data);
        r_off += rows;
    }
    if gate_gpu_n > 0 {
        let prefix = format!("{p}.self_attn.gate_proj");
        let w = ckpt.tensor(&format!("{prefix}.weight"))?;
        let s = ckpt.tensor(&format!("{prefix}.weight_scale"))?;
        dst_codes[r_off * row_code_bytes..(r_off + gate_gpu_n) * row_code_bytes]
            .copy_from_slice(&w.data[..gate_gpu_n * row_code_bytes]);
        raw_scales[r_off * row_scale_bytes..(r_off + gate_gpu_n) * row_scale_bytes]
            .copy_from_slice(&s.data[..gate_gpu_n * row_scale_bytes]);
        r_off += gate_gpu_n;
    }
    if r_off != qkvg_n {
        return Err(ModelError::Invalid(format!(
            "qkvg prefix row count {r_off} != expected {qkvg_n}"
        )));
    }
    swizzle_nvfp4_scales_128x4(&raw_scales, qkvg_n, qkvg_n, k, dst_scales);
    Ok(())
}

fn pack_row_slice_stacked_nvfp4_at(
    ckpt: &Checkpoint,
    names: &[String],
    row_start: usize,
    row_count_each: usize,
    k: usize,
    dst: &mut [u8],
    codes_off: usize,
    scales_off: usize,
) -> Result<()> {
    let rows_total = names.len() * row_count_each;
    let row_code_bytes = k / 2;
    let row_scale_bytes = k / 16;
    let codes_len = rows_total * row_code_bytes;
    let scales_len = rows_total * row_scale_bytes;
    assert!(codes_off + codes_len <= scales_off);
    let mut raw_scales = vec![0u8; scales_len];
    let (left, right) = dst.split_at_mut(scales_off);
    let dst_codes = &mut left[codes_off..codes_off + codes_len];
    let dst_scales = &mut right[..scales_len];

    for (idx, prefix) in names.iter().enumerate() {
        let w = ckpt.tensor(&format!("{prefix}.weight"))?;
        let s = ckpt.tensor(&format!("{prefix}.weight_scale"))?;
        let src_c0 = row_start * row_code_bytes;
        let src_c1 = (row_start + row_count_each) * row_code_bytes;
        let src_s0 = row_start * row_scale_bytes;
        let src_s1 = (row_start + row_count_each) * row_scale_bytes;
        let dst_r0 = idx * row_count_each;
        dst_codes[dst_r0 * row_code_bytes..(dst_r0 + row_count_each) * row_code_bytes]
            .copy_from_slice(&w.data[src_c0..src_c1]);
        raw_scales[dst_r0 * row_scale_bytes..(dst_r0 + row_count_each) * row_scale_bytes]
            .copy_from_slice(&s.data[src_s0..src_s1]);
    }
    swizzle_nvfp4_scales_128x4(&raw_scales, rows_total, rows_total, k, dst_scales);
    Ok(())
}

fn pack_col_slice_nvfp4_at(
    ckpt: &Checkpoint,
    prefix: &str,
    rows: usize,
    k_full: usize,
    col_start: usize,
    col_count: usize,
    dst: &mut [u8],
    codes_off: usize,
    scales_off: usize,
) -> Result<()> {
    let w = ckpt.tensor(&format!("{prefix}.weight"))?;
    let s = ckpt.tensor(&format!("{prefix}.weight_scale"))?;
    let full_c = k_full / 2;
    let full_s = k_full / 16;
    let sub_c = col_count / 2;
    let sub_s = col_count / 16;
    let c0 = col_start / 2;
    let s0 = col_start / 16;

    let codes_len = rows * sub_c;
    let scales_len = rows * sub_s;
    assert!(codes_off + codes_len <= scales_off);
    let mut raw_scales = vec![0u8; scales_len];
    let (left, right) = dst.split_at_mut(scales_off);
    let dst_codes = &mut left[codes_off..codes_off + codes_len];
    let dst_scales = &mut right[..scales_len];

    for r in 0..rows {
        dst_codes[r * sub_c..(r + 1) * sub_c]
            .copy_from_slice(&w.data[r * full_c + c0..r * full_c + c0 + sub_c]);
        raw_scales[r * sub_s..(r + 1) * sub_s]
            .copy_from_slice(&s.data[r * full_s + s0..r * full_s + s0 + sub_s]);
    }
    swizzle_nvfp4_scales_128x4(&raw_scales, rows, rows, col_count, dst_scales);
    Ok(())
}

/// Pack one Muse-Glimmer target layer into `dst_gpu` (size `gpu_layout.total_bytes`)
/// and optional CPU split slice `dst_cpu` (size `cpu_layout.total_bytes`).
pub fn pack_target_layer_split(
    ckpt: &Checkpoint,
    cfg: &MuseConfig,
    gpu_layout: &LayerSlabLayout,
    cpu_layout: Option<&CpuFSplitLayout>,
    layer: usize,
    dst_gpu: &mut [u8],
    mut dst_cpu: Option<&mut [u8]>,
) -> Result<LayerScales> {
    let p = format!("model.language_model.layers.{layer}");
    let h = cfg.hidden_size;
    let q_dim = cfg.num_q_heads * cfg.head_dim;
    let f_full = cfg.intermediate_size;
    let f_gpu = gpu_layout.f_dim;

    // 1. Stacked [q, k, v, gate_gpu] + optional CPU [gate_cpu]
    if gpu_layout.gate_gpu_n == q_dim {
        let qkvg_names = vec![
            format!("{p}.self_attn.q_proj"),
            format!("{p}.self_attn.k_proj"),
            format!("{p}.self_attn.v_proj"),
            format!("{p}.self_attn.gate_proj"),
        ];
        pack_stacked_nvfp4_at(
            ckpt,
            &qkvg_names,
            gpu_layout.qkvg_n,
            h,
            dst_gpu,
            gpu_layout.qkvg_codes,
            gpu_layout.qkvg_scales,
        )?;
    } else {
        let cl = cpu_layout.expect("cpu_layout required when gate_proj is split");
        let dc = dst_cpu
            .as_deref_mut()
            .expect("dst_cpu required when gate_proj is split");
        assert_eq!(gpu_layout.gate_gpu_n + cl.gate_cpu, q_dim);
        pack_qkvg_prefix_at(
            ckpt,
            &p,
            gpu_layout.gate_gpu_n,
            gpu_layout.qkvg_n,
            h,
            dst_gpu,
            gpu_layout.qkvg_codes,
            gpu_layout.qkvg_scales,
        )?;
        pack_row_slice_stacked_nvfp4_at(
            ckpt,
            &[format!("{p}.self_attn.gate_proj")],
            gpu_layout.gate_gpu_n,
            cl.gate_cpu,
            h,
            dc,
            cl.gate_codes,
            cl.gate_scales,
        )?;
    }

    // 2. o_proj -> GPU rows [0..o_n] + optional CPU rows [o_n..H]
    if gpu_layout.o_n == h {
        pack_stacked_nvfp4_at(
            ckpt,
            &[format!("{p}.self_attn.o_proj")],
            h,
            gpu_layout.o_k,
            dst_gpu,
            gpu_layout.o_codes,
            gpu_layout.o_scales,
        )?;
    } else {
        let cl = cpu_layout.expect("cpu_layout required when o_proj is split");
        let dc = dst_cpu
            .as_deref_mut()
            .expect("dst_cpu required when o_proj is split");
        assert_eq!(gpu_layout.o_n + cl.o_cpu, h);
        pack_row_slice_stacked_nvfp4_at(
            ckpt,
            &[format!("{p}.self_attn.o_proj")],
            0,
            gpu_layout.o_n,
            gpu_layout.o_k,
            dst_gpu,
            gpu_layout.o_codes,
            gpu_layout.o_scales,
        )?;
        pack_row_slice_stacked_nvfp4_at(
            ckpt,
            &[format!("{p}.self_attn.o_proj")],
            gpu_layout.o_n,
            cl.o_cpu,
            gpu_layout.o_k,
            dc,
            cl.o_codes,
            cl.o_scales,
        )?;
    }

    // 3. Stacked [mlp.gate_proj, mlp.up_proj] + down_proj split into GPU [0..f_gpu] + optional CPU [f_gpu..f_full]
    let gu_names = vec![
        format!("{p}.mlp.gate_proj"),
        format!("{p}.mlp.up_proj"),
    ];
    if f_gpu == f_full {
        pack_stacked_nvfp4_at(
            ckpt,
            &gu_names,
            gpu_layout.gu_n,
            h,
            dst_gpu,
            gpu_layout.gu_codes,
            gpu_layout.gu_scales,
        )?;
        pack_stacked_nvfp4_at(
            ckpt,
            &[format!("{p}.mlp.down_proj")],
            h,
            f_full,
            dst_gpu,
            gpu_layout.down_codes,
            gpu_layout.down_scales,
        )?;
    } else {
        let cl = cpu_layout.expect("cpu_layout required when f_gpu < f_full");
        let dc = dst_cpu.expect("dst_cpu required when f_gpu < f_full");
        assert_eq!(f_gpu + cl.f_cpu, f_full);

        pack_row_slice_stacked_nvfp4_at(
            ckpt,
            &gu_names,
            0,
            f_gpu,
            h,
            dst_gpu,
            gpu_layout.gu_codes,
            gpu_layout.gu_scales,
        )?;
        pack_col_slice_nvfp4_at(
            ckpt,
            &format!("{p}.mlp.down_proj"),
            h,
            f_full,
            0,
            f_gpu,
            dst_gpu,
            gpu_layout.down_codes,
            gpu_layout.down_scales,
        )?;

        pack_row_slice_stacked_nvfp4_at(
            ckpt,
            &gu_names,
            f_gpu,
            cl.f_cpu,
            h,
            dc,
            cl.gu_codes,
            cl.gu_scales,
        )?;
        pack_col_slice_nvfp4_at(
            ckpt,
            &format!("{p}.mlp.down_proj"),
            h,
            f_full,
            f_gpu,
            cl.f_cpu,
            dc,
            cl.down_codes,
            cl.down_scales,
        )?;
    }

    // 5. 4 BF16 layernorm vectors
    for (suffix, off) in [
        ("input_layernorm.weight", gpu_layout.in_norm),
        ("post_attention_layernorm.weight", gpu_layout.post_attn_norm),
        ("pre_feedforward_layernorm.weight", gpu_layout.pre_ffn_norm),
        ("post_feedforward_layernorm.weight", gpu_layout.post_ffn_norm),
    ] {
        let t = ckpt.tensor(&format!("{p}.{suffix}"))?;
        dst_gpu[off..off + h * 2].copy_from_slice(t.data);
    }

    Ok(LayerScales {
        qkvg_s2: read_f32_scalar(ckpt, &format!("{p}.self_attn.q_proj.weight_scale_2"))?,
        o_s2: read_f32_scalar(ckpt, &format!("{p}.self_attn.o_proj.weight_scale_2"))?,
        gu_s2: read_f32_scalar(ckpt, &format!("{p}.mlp.gate_proj.weight_scale_2"))?,
        gu_in_scale: read_f32_scalar(ckpt, &format!("{p}.mlp.gate_proj.input_scale"))?,
        down_s2: read_f32_scalar(ckpt, &format!("{p}.mlp.down_proj.weight_scale_2"))?,
        down_in_scale: read_f32_scalar(ckpt, &format!("{p}.mlp.down_proj.input_scale"))?,
    })
}

/// Pack one Muse-Glimmer target layer into `dst` (size `layout.total_bytes`).
pub fn pack_target_layer(
    ckpt: &Checkpoint,
    cfg: &MuseConfig,
    layout: &LayerSlabLayout,
    layer: usize,
    dst: &mut [u8],
) -> Result<LayerScales> {
    pack_target_layer_split(ckpt, cfg, layout, None, layer, dst, None)
}

/// Loaded target weights split cleanly between VRAM-resident layers and pinned-DDR5 layers
/// (with optional in-layer 4-matrix CPU split on RAM layers).
pub struct MuseWeights {
    pub cfg: MuseConfig,
    /// Layout for VRAM-resident layers (always full `qkvg`, `o`, `F`).
    pub layout: LayerSlabLayout,
    /// Layout for RAM-resident GPU slabs (shrunk by `gate_cpu`, `o_cpu`, `f_cpu`).
    pub ram_layout: LayerSlabLayout,
    /// Optional layout for RAM-resident CPU split slabs.
    pub cpu_layout: Option<CpuFSplitLayout>,
    pub layer_scales: Vec<LayerScales>,
    /// Number of layers kept permanently in VRAM (`0..vram_layers`).
    pub vram_layers: usize,
    pub vram_layer_bufs: Vec<DeviceBuf>,
    /// Remaining layers (`vram_layers..num_layers`) GPU slabs in pinned DDR5 for single-DMA PCIe streaming.
    pub ram_layer_bufs: Vec<PinnedBuf>,
    /// Optional CPU split slabs (`vram_layers..num_layers`) in pinned DDR5 (zero PCIe during decode!).
    pub ram_cpu_bufs: Vec<PinnedBuf>,
    /// `embed_tokens` kept in host RAM (1 row = 3,744 B lookup -> frees 756 MB VRAM!).
    pub embed_codes: Vec<u8>,
    pub embed_scales: Vec<u8>,
    pub embed_s2: f32,
    /// `lm_head` kept in VRAM (padded to `vocab_padded`, 128-row aligned for NVFP4 MMA).
    pub lm_head_codes: DeviceBuf,
    pub lm_head_scales: DeviceBuf,
    pub lm_head_s2: f32,
    pub final_norm: DeviceBuf,
}

impl MuseWeights {
    pub fn load(
        model_dir: impl AsRef<Path>,
        cfg: &MuseConfig,
        vram_layers: usize,
        cpu_f_split: usize,
    ) -> std::result::Result<Self, Box<dyn std::error::Error>> {
        Self::load_split(model_dir, cfg, vram_layers, 0, 0, cpu_f_split)
    }

    /// Load text-only weights from `model_dir`, placing `vram_layers` in VRAM
    /// and splitting the remaining RAM layers across PCIe GPU + host DDR5 CPU across ALL 4 matrices!
    pub fn load_split(
        model_dir: impl AsRef<Path>,
        cfg: &MuseConfig,
        vram_layers: usize,
        cpu_gate_split: usize,
        cpu_o_split: usize,
        cpu_f_split: usize,
    ) -> std::result::Result<Self, Box<dyn std::error::Error>> {
        let ckpt = Checkpoint::open_filtered(model_dir, |name| {
            name.starts_with("model.language_model.") || name.starts_with("lm_head.")
        })?;
        let layout = LayerSlabLayout::for_config(cfg);
        let vram_layers = vram_layers.min(cfg.num_layers);
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let (gate_cpu, o_cpu, f_cpu) = if vram_layers == cfg.num_layers {
            (0, 0, 0)
        } else {
            (
                ((cpu_gate_split / 128) * 128).min(q_dim),
                ((cpu_o_split / 128) * 128).min(cfg.hidden_size - 128),
                ((cpu_f_split / 128) * 128).min(cfg.intermediate_size - 128),
            )
        };
        let ram_layout = LayerSlabLayout::for_config_split(cfg, gate_cpu, o_cpu, f_cpu);
        let cpu_layout = (gate_cpu > 0 || o_cpu > 0 || f_cpu > 0)
            .then(|| CpuFSplitLayout::for_config_split(cfg, gate_cpu, o_cpu, f_cpu));

        // 1. Embeddings in host RAM (unswizzled row-major for O(1) CPU row lookup)
        let emb_w = ckpt.tensor("model.language_model.embed_tokens.weight")?;
        let emb_s = ckpt.tensor("model.language_model.embed_tokens.weight_scale")?;
        let embed_s2 = read_f32_scalar(&ckpt, "model.language_model.embed_tokens.weight_scale_2")?;
        let embed_codes = emb_w.data.to_vec();
        let embed_scales = emb_s.data.to_vec();

        // 2. Final norm + padded swizzled lm_head in VRAM
        let fn_t = ckpt.tensor("model.language_model.norm.weight")?;
        let final_norm = DeviceBuf::alloc(fn_t.data.len())?;
        final_norm.copy_from_host(fn_t.data)?;

        let lm_w = ckpt.tensor("lm_head.weight")?;
        let lm_s = ckpt.tensor("lm_head.weight_scale")?;
        let lm_head_s2 = read_f32_scalar(&ckpt, "lm_head.weight_scale_2")?;
        let k = cfg.hidden_size;
        let mut lm_codes_pad = vec![0u8; cfg.vocab_padded * (k / 2)];
        lm_codes_pad[..lm_w.data.len()].copy_from_slice(lm_w.data);
        let mut lm_scales_swiz = vec![0u8; cfg.vocab_padded * (k / 16)];
        swizzle_nvfp4_scales_128x4(lm_s.data, cfg.vocab_size, cfg.vocab_padded, k, &mut lm_scales_swiz);
        let lm_head_codes = DeviceBuf::alloc(lm_codes_pad.len())?;
        lm_head_codes.copy_from_host(&lm_codes_pad)?;
        let lm_head_scales = DeviceBuf::alloc(lm_scales_swiz.len())?;
        lm_head_scales.copy_from_host(&lm_scales_swiz)?;
        drop(lm_codes_pad);
        drop(lm_scales_swiz);

        // 3. Pack layers: first `vram_layers` -> VRAM (full), remaining -> pinned DDR5 (4-matrix split).
        let mut layer_scales = Vec::with_capacity(cfg.num_layers);
        let mut vram_layer_bufs = Vec::with_capacity(vram_layers);
        let mut ram_layer_bufs = Vec::with_capacity(cfg.num_layers - vram_layers);
        let mut ram_cpu_bufs = Vec::with_capacity(if cpu_layout.is_some() {
            cfg.num_layers - vram_layers
        } else {
            0
        });
        let mut scratch = vec![0u8; layout.total_bytes];

        for l in 0..cfg.num_layers {
            if l < vram_layers {
                let sc = pack_target_layer(&ckpt, cfg, &layout, l, &mut scratch)?;
                let dev = DeviceBuf::alloc(layout.total_bytes)?;
                dev.copy_from_host(&scratch)?;
                vram_layer_bufs.push(dev);
                layer_scales.push(sc);
            } else {
                let mut pin_gpu = PinnedBuf::alloc(ram_layout.total_bytes)?;
                if let Some(cl) = &cpu_layout {
                    let mut pin_cpu = PinnedBuf::alloc(cl.total_bytes)?;
                    let sc = pack_target_layer_split(
                        &ckpt,
                        cfg,
                        &ram_layout,
                        Some(cl),
                        l,
                        pin_gpu.as_mut_slice(),
                        Some(pin_cpu.as_mut_slice()),
                    )?;
                    ram_layer_bufs.push(pin_gpu);
                    ram_cpu_bufs.push(pin_cpu);
                    layer_scales.push(sc);
                } else {
                    let sc = pack_target_layer(&ckpt, cfg, &ram_layout, l, pin_gpu.as_mut_slice())?;
                    ram_layer_bufs.push(pin_gpu);
                    layer_scales.push(sc);
                }
            }
        }

        Ok(MuseWeights {
            cfg: cfg.clone(),
            layout,
            ram_layout,
            cpu_layout,
            layer_scales,
            vram_layers,
            vram_layer_bufs,
            ram_layer_bufs,
            ram_cpu_bufs,
            embed_codes,
            embed_scales,
            embed_s2,
            lm_head_codes,
            lm_head_scales,
            lm_head_s2,
            final_norm,
        })
    }
}

/// Optional VRAM-resident DFlash2 assistant weights (`1.87 GB`).
pub struct DFlash2LayerWeights {
    pub in_norm: DeviceBuf,
    pub post_norm: DeviceBuf,
    pub q_norm: DeviceBuf,
    pub k_norm: DeviceBuf,
    pub attn_conv_base: DeviceBuf,
    pub attn_conv_proj: DeviceBuf,
    pub mlp_conv_base: DeviceBuf,
    pub mlp_conv_proj: DeviceBuf,
    pub qkv_codes: DeviceBuf,
    pub qkv_scales: DeviceBuf,
    pub qkv_s2: f32,
    pub o_codes: DeviceBuf,
    pub o_scales: DeviceBuf,
    pub o_s2: f32,
    pub gu_codes: DeviceBuf,
    pub gu_scales: DeviceBuf,
    pub gu_s2: f32,
    pub down_codes: DeviceBuf,
    pub down_scales: DeviceBuf,
    pub down_s2: f32,
}

pub struct DFlash2Weights {
    pub cfg: DFlash2Config,
    pub fc_codes: DeviceBuf,
    pub fc_scales: DeviceBuf,
    pub fc_s2: f32,
    pub hidden_norm: DeviceBuf,
    pub final_norm: DeviceBuf,
    pub sel_hidden_proj: DeviceBuf,
    pub sel_pred_cb: DeviceBuf,
    pub sel_succ_cb: DeviceBuf,
    pub layers: Vec<DFlash2LayerWeights>,
}

fn upload_nvfp4_stacked(
    ckpt: &Checkpoint,
    names: &[String],
    rows: usize,
    k: usize,
) -> std::result::Result<(DeviceBuf, DeviceBuf, f32), Box<dyn std::error::Error>> {
    let mut codes = vec![0u8; rows * (k / 2)];
    let mut scales = vec![0u8; rows * (k / 16)];
    pack_stacked_nvfp4(ckpt, names, rows, k, &mut codes, &mut scales)?;
    let s2 = read_f32_scalar(ckpt, &format!("{}.weight_scale_2", names[0]))?;
    let d_c = DeviceBuf::alloc(codes.len())?;
    d_c.copy_from_host(&codes)?;
    let d_s = DeviceBuf::alloc(scales.len())?;
    d_s.copy_from_host(&scales)?;
    Ok((d_c, d_s, s2))
}

fn upload_raw(ckpt: &Checkpoint, name: &str) -> std::result::Result<DeviceBuf, Box<dyn std::error::Error>> {
    let t = ckpt.tensor(name)?;
    let buf = DeviceBuf::alloc(t.data.len())?;
    buf.copy_from_host(t.data)?;
    Ok(buf)
}

impl DFlash2Weights {
    pub fn load(
        draft_dir: impl AsRef<Path>,
        cfg: &DFlash2Config,
    ) -> std::result::Result<Self, Box<dyn std::error::Error>> {
        let ckpt = Checkpoint::open(draft_dir)?;
        let h = cfg.hidden_size;
        let f = cfg.intermediate_size;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let fc_k = cfg.target_layer_ids.len() * h;

        let (fc_codes, fc_scales, fc_s2) =
            upload_nvfp4_stacked(&ckpt, &["fc".to_string()], h, fc_k)?;
        let hidden_norm = upload_raw(&ckpt, "hidden_norm.weight")?;
        let final_norm = upload_raw(&ckpt, "norm.weight")?;
        let sel_hidden_proj = upload_raw(&ckpt, "candidate_selector.hidden_projection.weight")?;
        let sel_pred_cb = upload_raw(&ckpt, "candidate_selector.predecessor_codebook")?;
        let sel_succ_cb = upload_raw(&ckpt, "candidate_selector.successor_codebook")?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let p = format!("layers.{l}");
            let (qkv_codes, qkv_scales, qkv_s2) = upload_nvfp4_stacked(
                &ckpt,
                &[
                    format!("{p}.self_attn.q_proj"),
                    format!("{p}.self_attn.k_proj"),
                    format!("{p}.self_attn.v_proj"),
                ],
                q_dim + 2 * kv_dim,
                h,
            )?;
            let (o_codes, o_scales, o_s2) =
                upload_nvfp4_stacked(&ckpt, &[format!("{p}.self_attn.o_proj")], h, q_dim)?;
            let (gu_codes, gu_scales, gu_s2) = upload_nvfp4_stacked(
                &ckpt,
                &[format!("{p}.mlp.gate_proj"), format!("{p}.mlp.up_proj")],
                2 * f,
                h,
            )?;
            let (down_codes, down_scales, down_s2) =
                upload_nvfp4_stacked(&ckpt, &[format!("{p}.mlp.down_proj")], h, f)?;
            layers.push(DFlash2LayerWeights {
                in_norm: upload_raw(&ckpt, &format!("{p}.input_layernorm.weight"))?,
                post_norm: upload_raw(&ckpt, &format!("{p}.post_attention_layernorm.weight"))?,
                q_norm: upload_raw(&ckpt, &format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: upload_raw(&ckpt, &format!("{p}.self_attn.k_norm.weight"))?,
                attn_conv_base: upload_raw(&ckpt, &format!("{p}.attention_conv.base_kernel"))?,
                attn_conv_proj: upload_raw(&ckpt, &format!("{p}.attention_conv.kernel_projection.weight"))?,
                mlp_conv_base: upload_raw(&ckpt, &format!("{p}.mlp_conv.base_kernel"))?,
                mlp_conv_proj: upload_raw(&ckpt, &format!("{p}.mlp_conv.kernel_projection.weight"))?,
                qkv_codes,
                qkv_scales,
                qkv_s2,
                o_codes,
                o_scales,
                o_s2,
                gu_codes,
                gu_scales,
                gu_s2,
                down_codes,
                down_scales,
                down_s2,
            });
        }

        Ok(DFlash2Weights {
            cfg: cfg.clone(),
            fc_codes,
            fc_scales,
            fc_s2,
            hidden_norm,
            final_norm,
            sel_hidden_proj,
            sel_pred_cb,
            sel_succ_cb,
            layers,
        })
    }
}
