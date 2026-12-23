//! GPU-vs-CPU parity & 0-NVMe throughput benchmark for `Mistral-5-Nano-LAMQ-24GB`
//! SM120 kernels (`crates/engine/csrc/nano_mfu_sm120.cu`).
//!
//! Usage (only run when holding GPU Lock!):
//!   cargo run --release -p nemochonk-engine --example lamq_nano_bench -- [model_dir]

use nemochonk_cuda::{Context, Device, DeviceBuf, Stream};
use nemochonk_engine::lamq_nano::{
    execute_lamq_rtr_expert_cpu_f32, LamqCodebooks, LamqExpertRateLayout, LamqMoeTile,
    LamqNanoManifest, NanoMfuKernels, LAMQ_MOE_INTER, LAMQ_MOE_LATENT,
};
use nemochonk_quant_lowbit::lamq::f16_bits_to_f32;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::time::Instant;

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
}

fn pack_period_offs(offs: &[u8]) -> u32 {
    let mut packed = 0u32;
    for (i, &o) in offs.iter().take(4).enumerate() {
        packed |= (o as u32) << (8 * i);
    }
    packed
}

fn cosine(a: &[f32], b: &[f32]) -> (f64, f32) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
        max_abs = max_abs.max((x - y).abs());
    }
    (dot / (na.sqrt() * nb.sqrt() + 1e-30), max_abs)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model_dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/home/ilyaas/models/Mistral-5-Nano-LAMQ-24GB"));

    nemochonk_cuda::init()?;
    let dev = Device::get(0)?;
    let _ctx = Context::new(&dev)?;
    let stream = Stream::new(0)?;
    let kernels = NanoMfuKernels::load()?;
    let manifest = LamqNanoManifest::load(&model_dir)?;
    let codebooks = LamqCodebooks::load(&model_dir)?;
    let fmts = manifest.rate_formats()?;
    let layouts: Vec<LamqExpertRateLayout> = fmts
        .iter()
        .enumerate()
        .map(|(i, &f)| LamqExpertRateLayout::for_format(i, f))
        .collect::<Result<_, _>>()?;

    println!(
        "Loaded Mistral-5-Nano-LAMQ-24GB: {} layers, {} rates, {:.2} GB experts",
        manifest.layers.len(),
        layouts.len(),
        manifest.expert_bytes as f64 / 1e9
    );

    // Upload 7 x 4096 FP16 RTR LUTs to VRAM.
    let mut flat_luts = Vec::with_capacity(layouts.len() * 4096);
    for lut in &codebooks.rtr_luts_f16 {
        flat_luts.extend_from_slice(lut);
    }
    let d_luts = DeviceBuf::alloc(flat_luts.len() * 2)?;
    d_luts.copy_from_host(unsafe {
        std::slice::from_raw_parts(flat_luts.as_ptr().cast(), flat_luts.len() * 2)
    })?;

    // 1. Real-weight GPU vs CPU parity test across layer 05 experts (testing multiple rates).
    let layer5 = &manifest.layers["5"];
    let mut f = File::open(model_dir.join("experts_layer_05.bin"))?;
    let m_rows = 4usize;
    let mut x_f32 = vec![0.0f32; m_rows * LAMQ_MOE_LATENT];
    let mut x_bf16 = vec![0u16; m_rows * LAMQ_MOE_LATENT];
    for (i, v) in x_f32.iter_mut().enumerate() {
        let raw = (((i * 131 + 17) % 97) as f32 - 48.0) * 0.015;
        let b = f32_to_bf16(raw);
        x_bf16[i] = b;
        *v = f32::from_bits((b as u32) << 16);
    }
    let d_x = DeviceBuf::alloc(x_bf16.len() * 2)?;
    d_x.copy_from_host(unsafe {
        std::slice::from_raw_parts(x_bf16.as_ptr().cast(), x_bf16.len() * 2)
    })?;

    let route_weights = [0.42f32, 0.31, 0.27, 0.19];
    let flat_tok: [i32; 4] = [0, 1, 2, 3];
    let d_flat_tok = DeviceBuf::alloc(flat_tok.len() * 4)?;
    d_flat_tok.copy_from_host(unsafe {
        std::slice::from_raw_parts(flat_tok.as_ptr().cast(), flat_tok.len() * 4)
    })?;
    let d_flat_w = DeviceBuf::alloc(route_weights.len() * 4)?;
    d_flat_w.copy_from_host(unsafe {
        std::slice::from_raw_parts(route_weights.as_ptr().cast(), route_weights.len() * 4)
    })?;

    // Pick first expert of each distinct rate present across all 28 layers.
    let mut tested_rates = [false; 7];
    let mut sample_experts = Vec::new();
    for lid in manifest.sorted_layer_ids()? {
        let lidx = &manifest.layers[&lid.to_string()];
        for (e, &rid) in lidx.expert_rate_ids.iter().enumerate() {
            let r = rid as usize;
            if r < 7 && !tested_rates[r] {
                tested_rates[r] = true;
                sample_experts.push((lid, e, r));
            }
        }
    }

    let d_inter = DeviceBuf::alloc(m_rows * LAMQ_MOE_INTER * 2)?;
    let d_accum = DeviceBuf::alloc(m_rows * LAMQ_MOE_LATENT * 4)?;
    let d_tile = DeviceBuf::alloc(std::mem::size_of::<LamqMoeTile>())?;
    let zero_accum = vec![0u8; m_rows * LAMQ_MOE_LATENT * 4];
    let mut gpu_out = vec![0.0f32; m_rows * LAMQ_MOE_LATENT];

    for &(lid, e, r) in &sample_experts {
        let lidx = &manifest.layers[&lid.to_string()];
        let mut fl = File::open(model_dir.join(format!("experts_layer_{lid:02}.bin")))?;
        let lay = layouts[r];
        let off = lidx.expert_offsets[e] as u64;
        let mut rec = vec![0u8; lay.record_bytes];
        fl.seek(SeekFrom::Start(off))?;
        fl.read_exact(&mut rec)?;

        // CPU reference (exact FP32).
        let mut cpu_out = vec![0.0f32; m_rows * LAMQ_MOE_LATENT];
        execute_lamq_rtr_expert_cpu_f32(
            &x_f32,
            &rec,
            &lay,
            &codebooks.rtr_luts_f32[r],
            &route_weights,
            m_rows,
            &mut cpu_out,
        );

        // GPU kernel execution.
        let d_rec = DeviceBuf::alloc(rec.len())?;
        d_rec.copy_from_host(&rec)?;
        let tile = LamqMoeTile {
            record_ptr: d_rec.ptr(),
            tok_off: 0,
            tok_cnt: m_rows as i32,
            rate_id: r as i32,
            w1_wpr: lay.w1_wpr as i32,
            w2_wpr: lay.w2_wpr as i32,
            period_len: lay.spec.period_len as i32,
            bits_per_period: lay.spec.bits_per_period as i32,
            period_offs: pack_period_offs(&lay.spec.period_offs),
            w1_scales_off: lay.w1_scales_off as i32,
            w2_codes_off: lay.w2_codes_off as i32,
            w2_scales_off: lay.w2_scales_off as i32,
            _pad: 0,
        };
        d_tile.copy_from_host(unsafe {
            std::slice::from_raw_parts(
                (&tile as *const LamqMoeTile).cast(),
                std::mem::size_of::<LamqMoeTile>(),
            )
        })?;
        d_accum.copy_from_host(&zero_accum)?;
        kernels.rtr_moe_w1_relu2(
            &stream,
            d_x.ptr(),
            d_luts.ptr(),
            d_tile.ptr(),
            d_flat_tok.ptr(),
            d_inter.ptr(),
            1,
        )?;
        kernels.fwht4096_bf16(&stream, d_inter.ptr(), m_rows)?;
        kernels.rtr_moe_w2_accum(
            &stream,
            d_inter.ptr(),
            d_luts.ptr(),
            d_tile.ptr(),
            d_flat_tok.ptr(),
            d_flat_w.ptr(),
            d_accum.ptr(),
            1,
        )?;
        stream.synchronize()?;
        d_accum.copy_to_host(unsafe {
            std::slice::from_raw_parts_mut(gpu_out.as_mut_ptr().cast(), gpu_out.len() * 4)
        })?;

        let (cos, max_err) = cosine(&cpu_out, &gpu_out);
        println!(
            "  L{lid:02} rate {} ({:7}) expert {:3}: rec={} B | GPU vs CPU cosine={:.6} max_abs={:.5}",
            r, manifest.expert_rate_table[r], e, lay.record_bytes, cos, max_err
        );
        assert!(cos > 0.9995, "rate {r} cosine too low: {cos}");
    }

    // 2. VRAM-resident 10-expert decode microbenchmark (1 layer, M=1 and M=4).
    let topk = 10usize;
    let mut layer5_bytes = Vec::new();
    f.seek(SeekFrom::Start(0))?;
    f.read_to_end(&mut layer5_bytes)?;
    let d_layer5 = DeviceBuf::alloc(layer5_bytes.len())?;
    d_layer5.copy_from_host(&layer5_bytes)?;

    for m_bench in [1usize, 4usize] {
        let mut tiles = Vec::with_capacity(topk);
        let mut flat_t = Vec::with_capacity(topk * m_bench);
        let mut flat_w = Vec::with_capacity(topk * m_bench);
        let mut total_bytes = 0usize;
        for e in 0..topk {
            let r = layer5.expert_rate_ids[e] as usize;
            let lay = layouts[r];
            total_bytes += lay.record_bytes;
            tiles.push(LamqMoeTile {
                record_ptr: d_layer5.ptr() + layer5.expert_offsets[e] as u64,
                tok_off: flat_t.len() as i32,
                tok_cnt: m_bench as i32,
                rate_id: r as i32,
                w1_wpr: lay.w1_wpr as i32,
                w2_wpr: lay.w2_wpr as i32,
                period_len: lay.spec.period_len as i32,
                bits_per_period: lay.spec.bits_per_period as i32,
                period_offs: pack_period_offs(&lay.spec.period_offs),
                w1_scales_off: lay.w1_scales_off as i32,
                w2_codes_off: lay.w2_codes_off as i32,
                w2_scales_off: lay.w2_scales_off as i32,
                _pad: 0,
            });
            for t in 0..m_bench {
                flat_t.push(t as i32);
                flat_w.push(0.1);
            }
        }
        let d_tiles = DeviceBuf::alloc(tiles.len() * std::mem::size_of::<LamqMoeTile>())?;
        d_tiles.copy_from_host(unsafe {
            std::slice::from_raw_parts(
                tiles.as_ptr().cast(),
                tiles.len() * std::mem::size_of::<LamqMoeTile>(),
            )
        })?;
        let d_ft = DeviceBuf::alloc(flat_t.len() * 4)?;
        d_ft.copy_from_host(unsafe {
            std::slice::from_raw_parts(flat_t.as_ptr().cast(), flat_t.len() * 4)
        })?;
        let d_fw = DeviceBuf::alloc(flat_w.len() * 4)?;
        d_fw.copy_from_host(unsafe {
            std::slice::from_raw_parts(flat_w.as_ptr().cast(), flat_w.len() * 4)
        })?;
        let d_inter_b = DeviceBuf::alloc(flat_t.len() * LAMQ_MOE_INTER * 2)?;

        for _ in 0..10 {
            kernels.rtr_moe_w1_relu2(
                &stream,
                d_x.ptr(),
                d_luts.ptr(),
                d_tiles.ptr(),
                d_ft.ptr(),
                d_inter_b.ptr(),
                topk,
            )?;
            kernels.fwht4096_bf16(&stream, d_inter_b.ptr(), flat_t.len())?;
            kernels.rtr_moe_w2_accum(
                &stream,
                d_inter_b.ptr(),
                d_luts.ptr(),
                d_tiles.ptr(),
                d_ft.ptr(),
                d_fw.ptr(),
                d_accum.ptr(),
                topk,
            )?;
        }
        stream.synchronize()?;
        let iters = 200;
        let t0 = Instant::now();
        for _ in 0..iters {
            kernels.rtr_moe_w1_relu2(
                &stream,
                d_x.ptr(),
                d_luts.ptr(),
                d_tiles.ptr(),
                d_ft.ptr(),
                d_inter_b.ptr(),
                topk,
            )?;
            kernels.fwht4096_bf16(&stream, d_inter_b.ptr(), flat_t.len())?;
            kernels.rtr_moe_w2_accum(
                &stream,
                d_inter_b.ptr(),
                d_luts.ptr(),
                d_tiles.ptr(),
                d_ft.ptr(),
                d_fw.ptr(),
                d_accum.ptr(),
                topk,
            )?;
        }
        stream.synchronize()?;
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let bw_gbs = (total_bytes as f64) / (us * 1e3);
        println!(
            "  VRAM 10-expert MoE M={}: {:.1} us/layer ({:.2} ms for 28 layers, {:.1} GB/s eff)",
            m_bench,
            us,
            us * 28.0 / 1000.0,
            bw_gbs
        );
    }

    // 3. Quick LM6 codebook sanity print (unused warning guard).
    println!(
        "  LM6 codebook[0..4] = [{:.4}, {:.4}, {:.4}, {:.4}]",
        f16_bits_to_f32(codebooks.lm6_f16[0]),
        f16_bits_to_f32(codebooks.lm6_f16[1]),
        f16_bits_to_f32(codebooks.lm6_f16[2]),
        f16_bits_to_f32(codebooks.lm6_f16[3]),
    );
    Ok(())
}
