use crate::staging::HostGroup;
use super::*;
use crate::ops::EngineOps;
use crate::scratch::DSA_BATCH;
use nemochonk_model::codebooks::{
    bf16_to_f32, e2m1_decode_nibble, f16_to_f32, f32_to_bf16_bits, f32_to_f16_bits, round_bf16,
};

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_ne_bytes(b.try_into().unwrap()))
        .collect()
}

fn bfloats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|b| bf16_to_f32(u16::from_ne_bytes(b.try_into().unwrap())))
        .collect()
}

fn dist(a: &[f32], b: &[f32]) -> f64 {
    let mut n = 0.;
    let mut d = 0.;
    for (&x, &y) in a.iter().zip(b) {
        d += f64::from(x - y).powi(2);
        n += f64::from(x).powi(2);
    }
    (d / n).sqrt()
}

fn samples(seed: u32) -> impl Iterator<Item = f32> {
    let mut x = seed;
    std::iter::repeat_with(move || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x as i32 as f32 / 2147483648.
    })
}

#[test]
fn gdp_delta_h3_wy_fast_state_drift() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let m = 512;
    let tensor = |n, seed| {
        upload(
            &samples(seed)
                .take(m * n)
                .map(f32_to_bf16_bits)
                .collect::<Vec<_>>(),
        )
    };
    let q = tensor(3072, 13)?;
    let k = tensor(9216, 157)?;
    let v = tensor(4608, 891)?;
    let gate = tensor(1536, 563)?;
    let decay = upload(&samples(281).take(m * 24).collect::<Vec<_>>())?;
    let beta = upload(&samples(199).take(m * 72).collect::<Vec<_>>())?;
    let log = upload(&[f32_to_bf16_bits(-2.); 24])?;
    let bias = upload(&[f32_to_bf16_bits(-3.); 24])?;
    let norm = upload(&[f32_to_bf16_bits(1.); 1536])?;
    let initial: Vec<_> = samples(453).take(state::S_ELEMS).map(|x| 0.05 * x).collect();
    let reference = upload(&initial)?;
    let candidate = upload(&initial)?;
    let launch = |s: &cuda::DeviceBuf, rows: usize, fast| -> EResult<_> {
        let out = cuda::DeviceBuf::alloc(rows * 1536 * 2)?;
        gpu.gdp_recurrent(
            q.ptr(), k.ptr(), v.ptr(), gate.ptr(), decay.ptr(), beta.ptr(), log.ptr(),
            bias.ptr(), norm.ptr(), s.ptr(), 0, out.ptr(), rows, false, fast,
        )?;
        Ok((floats(&download(&gpu, s)?), bfloats(&download(&gpu, &out)?)))
    };
    // Each 512-row call carries state across 32 triangular systems, the
    // second also depends on the entire first call. End on an incomplete tile.
    for n in [512, 512, 273] {
        let (s, y) = launch(&reference, n, false)?;
        let (t, z) = launch(&candidate, n, true)?;
        let (sc, yc, drift) = (cosine(&s, &t), cosine(&y, &z), dist(&s, &t));
        assert!(sc > 0.9999 && yc > 0.9999 && drift < 0.01, "n={n}: {sc} {yc} {drift}");
    }
    // Also exercise the extreme-decay fallback (`log_g[15] <= -60`, where
    // `-log_g` would overflow FP32 if split into `exp(a) * exp(-b)`).
    let steep_log = upload(&[f32_to_bf16_bits(1.5); 24])?;
    let steep_bias = upload(&[f32_to_bf16_bits(3.0); 24])?;
    let ref_steep = upload(&initial)?;
    let cand_steep = upload(&initial)?;
    let launch_steep = |s: &cuda::DeviceBuf, fast| -> EResult<_> {
        let out = cuda::DeviceBuf::alloc(128 * 1536 * 2)?;
        gpu.gdp_recurrent(
            q.ptr(), k.ptr(), v.ptr(), gate.ptr(), decay.ptr(), beta.ptr(),
            steep_log.ptr(), steep_bias.ptr(), norm.ptr(), s.ptr(), 0, out.ptr(),
            128, false, fast,
        )?;
        Ok((floats(&download(&gpu, s)?), bfloats(&download(&gpu, &out)?)))
    };
    let (s, y) = launch_steep(&ref_steep, false)?;
    let (t, z) = launch_steep(&cand_steep, true)?;
    assert!(s.iter().chain(&y).chain(&t).chain(&z).all(|v| v.is_finite()));
    let (sc, yc) = (cosine(&s, &t), cosine(&y, &z));
    assert!(sc > 0.999 && yc > 0.999, "steep decay: {sc} {yc}");
    Ok(())
}

#[test]
fn dsa_mqa_top2048_qmma_all_heads() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let rows = DSA_BATCH;
    let q: Vec<_> = samples(713).take(rows * 4096).map(f32_to_bf16_bits).collect();
    let kv: Vec<_> = samples(173).take(4096 * 128).map(|x| (x * 128.) as i8 as u8).collect();
    let scales: Vec<_> = samples(991)
        .take(4096 * 16)
        .enumerate()
        .map(|(i, x)| if i / 16 % 59 == 0 { 0 } else { f32_to_f16_bits(0.2 + 0.18 * x) })
        .collect();
    let query = upload(&q)?;
    let packed = upload(&kv)?;
    let sc = upload(&scales)?;
    let ids = upload(
        &(0..rows * 2048)
            .map(|i| ((i * 139 + i / 2048) % 2048) as i32)
            .collect::<Vec<_>>(),
    )?;
    let tmp = cuda::DeviceBuf::alloc(rows * 16 * 12 * 260 * 4)?;
    let run = |fast| -> EResult<_> {
        let out = cuda::DeviceBuf::alloc(rows * 4096 * 2)?;
        gpu.dsa_mqa_top2048(
            query.ptr(), packed.ptr(), sc.ptr(), packed.ptr() + 2048 * 128,
            sc.ptr() + 2048 * 32, ids.ptr(), rows, out.ptr(), tmp.ptr(), fast,
        )?;
        Ok(bfloats(&download(&gpu, &out)?))
    };
    let reference = run(false)?;
    let got = run(true)?;
    for (a, b) in reference.chunks_exact(256).zip(got.chunks_exact(256)) {
        let c = cosine(a, b);
        assert!(c > 0.995 && dist(a, b) < 0.09, "cos={c}, rel_l2={}", dist(a, b));
    }
    // Independently decode the E2M1 cache and compute a double-precision
    // softmax on all 2,048 keys for the first query.
    let values: Vec<_> = (0..4096 * 256)
        .map(|i| {
            f64::from(e2m1_decode_nibble(kv[i / 2] >> ((i & 1) * 4)))
                * f64::from(f16_to_f32(scales[i / 16]))
        })
        .collect();
    let (keys, vals) = values.split_at(2048 * 256);
    for h in 0..16 {
        let query = &q[h * 256..][..256];
        let mut num = [0.; 256];
        let mut den = 0.;
        for (k, v) in keys.chunks_exact(256).zip(vals.chunks_exact(256)) {
            let score: f64 = k
                .iter()
                .zip(query)
                .map(|(&x, &y)| x * f64::from(bf16_to_f32(y)))
                .sum();
            let weight = (score / 16.).exp();
            den += weight;
            for (s, &x) in num.iter_mut().zip(v) {
                *s += x * weight;
            }
        }
        let y = num.map(|x| (x / den) as f32);
        let z = &got[h * 256..][..256];
        let c = cosine(&y, z);
        assert!(c > 0.995 && dist(&y, z) < 0.09, "head {h} cos={c}, rel_l2={}", dist(&y, z));
    }
    Ok(())
}

#[test]
fn host_group_compressed_roundtrip() -> EResult<()> {
    use crate::weights::{WideConn, WideNorm};
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let (m, chunks) = (16, 10);
    let scratch = Scratch::alloc(m, 4096, chunks)?;
    let (cap, host) = HostGroup::plan(&scratch, chunks, m * chunks - 7, true)?;
    assert_eq!(cap, chunks);
    let mut host = host.unwrap();
    assert!(host.compressed);
    let size = DIM * 8;
    let logits = fixture_bf16(12)?;
    let w = fixture_bf16(DIM)?;
    let conn = WideConn { read: logits.ptr(), write: logits.ptr() + 6, retention: logits.ptr() + 12 };
    let norm = WideNorm { conn, norm_w: w.ptr() };
    let r = fixture_bf16(m * DIM)?;
    let x = cuda::DeviceBuf::alloc(m * DIM * 2)?;
    let y = cuda::DeviceBuf::alloc(x.len())?;
    let x2 = cuda::DeviceBuf::alloc(x.len())?;
    let y2 = cuda::DeviceBuf::alloc(x.len())?;
    let rows = |i: usize| if i + 1 == chunks { m - 7 } else { m };
    let shared: Vec<_> = (0..chunks)
        .map(|i| {
            upload(
                &samples(21 + i as u32)
                    .take(rows(i) * DIM)
                    .map(f32_to_bf16_bits)
                    .collect::<Vec<_>>(),
            )
        })
        .collect::<EResult<_>>()?;
    let init: Vec<_> = samples(107)
        .take(m * DIM * 3)
        .enumerate()
        .map(|(i, x)| if i < 128 { 0. } else { x })
        .collect();
    let mut states: Vec<_> = (0..chunks)
        .map(|i| upload(&init[..rows(i) * DIM * 3]))
        .collect::<EResult<_>>()?;
    for layer in 0..4 {
        for i in 0..chunks {
            let n = rows(i);
            let (s, sh, p) = host.acquire(&gpu, i, n, false)?;
            gpu.d2d(s, states[i].ptr(), states[i].len(), &gpu.compute)?;
            gpu.d2d(sh, shared[i].ptr(), shared[i].len(), &gpu.compute)?;
            gpu.host_pack_from(s, conn, r.ptr(), norm, x.ptr(), p, n)?;
            gpu.wide_update(states[i].ptr(), conn, r.ptr(), 0, n, norm, y.ptr(), None)?;
            assert!(download(&gpu, &x)?[..n * DIM * 2] == download(&gpu, &y)?[..n * DIM * 2]);
            assert_eq!(host.save(&gpu, i, n)?, n * size);
        }
        host.borrow_banks(&gpu)?;
        let lay = scratch.layout;
        gpu.zero_f32(
            scratch.p(lay.group_moe_x_rot),
            (lay.moe_cpu_out - lay.group_moe_x_rot) as usize / 4,
        )?;
        host.return_banks(&gpu)?;
        for i in 0..chunks {
            let n = rows(i);
            let (s, sh, p) = host.acquire(&gpu, i, n, true)?;
            let mut shared_got = vec![0; shared[i].len()];
            gpu.d2h(&mut shared_got, sh, &gpu.compute)?;
            let mut state = floats(&download(&gpu, &states[i])?);
            let original = download(&gpu, &shared[i])?;
            assert!(original == shared_got);
            state.iter_mut().for_each(|x| *x = round_bf16(*x));
            states[i] = upload(&state)?;
            if layer % 2 == 0 {
                gpu.host_unpack_residual(
                    p, s, conn, r.ptr(), sh, n,
                    Some((norm, x.ptr(), logits.ptr() + 18, w.ptr(), x2.ptr())),
                )?;
                gpu.wide_update(
                    states[i].ptr(), conn, r.ptr(), shared[i].ptr(), n, norm, y.ptr(),
                    Some((logits.ptr() + 18, w.ptr(), y2.ptr())),
                )?;
                assert!(download(&gpu, &x)?[..n * DIM * 2] == download(&gpu, &y)?[..n * DIM * 2]);
                assert!(download(&gpu, &x2)?[..n * DIM * 2] == download(&gpu, &y2)?[..n * DIM * 2]);
            } else {
                gpu.host_unpack_residual(p, s, conn, r.ptr(), sh, n, None)?;
                gpu.wide_write_f32(
                    states[i].ptr(), conn.write, conn.retention, r.ptr(), shared[i].ptr(),
                    states[i].ptr(), n, DIM, 0.1,
                )?;
            }
            state = floats(&download(&gpu, &states[i])?);
            let mut got = vec![0; states[i].len()];
            gpu.d2h(&mut got, s, &gpu.compute)?;
            host.finish_readout(&gpu, i)?;
            gpu.compute.synchronize()?;
            assert!(state == floats(&got), "layer={layer} chunk={i}");
        }
    }
    Ok(())
}

#[test]
fn tma_row_gemm_and_qkv_bit_parity() -> EResult<()> {
    use crate::weights::Int8Linear;
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let (m, k) = (256usize, 3072usize);
    let x_q: Vec<u8> = samples(311).take(m * k).map(|v| (v * 127.) as i8 as u8).collect();
    let sx: Vec<f32> = samples(313).take(m).map(|v| 1e-4 + v.abs() * 1e-3).collect();
    let d_xq = upload(&x_q)?;
    let d_sx = upload(&sx)?;

    for relu in [false, true] {
        let n = 1536usize;
        let w: Vec<u8> = samples(317 + relu as u32).take(n * k).map(|v| (v * 127.) as i8 as u8).collect();
        let sw: Vec<f32> = samples(319 + relu as u32).take(n).map(|v| 1e-4 + v.abs() * 1e-3).collect();
        let d_w = upload(&w)?;
        let d_sw = upload(&sw)?;
        let out_tma = cuda::DeviceBuf::alloc(m * n * 2)?;
        let out_leg = cuda::DeviceBuf::alloc(m * n * 2)?;
        let lin = Int8Linear { w: d_w.ptr(), scale: d_sw.ptr(), n, k };
        gpu.row_gemm(lin, d_xq.ptr(), d_sx.ptr(), out_tma.ptr(), m, relu)?;
        gpu.row_gemm_legacy(lin, d_xq.ptr(), d_sx.ptr(), out_leg.ptr(), m, relu)?;
        assert_eq!(download(&gpu, &out_tma)?, download(&gpu, &out_leg)?, "row_gemm relu={relu}");
    }

    let (nq, nk, nv) = (1536usize, 512usize, 512usize);
    let n_tot = nq + nk + nv;
    let w: Vec<u8> = samples(331).take(n_tot * k).map(|v| (v * 127.) as i8 as u8).collect();
    let sw: Vec<f32> = samples(337).take(n_tot).map(|v| 1e-4 + v.abs() * 1e-3).collect();
    let d_w = upload(&w)?;
    let d_sw = upload(&sw)?;
    let wq = Int8Linear { w: d_w.ptr(), scale: d_sw.ptr(), n: nq, k };
    let wk = Int8Linear { w: d_w.ptr() + (nq * k) as u64, scale: d_sw.ptr() + (nq * 4) as u64, n: nk, k };
    let wv = Int8Linear { w: d_w.ptr() + ((nq + nk) * k) as u64, scale: d_sw.ptr() + ((nq + nk) * 4) as u64, n: nv, k };
    let (qt, kt, vt) = (cuda::DeviceBuf::alloc(m * nq * 2)?, cuda::DeviceBuf::alloc(m * nk * 2)?, cuda::DeviceBuf::alloc(m * nv * 2)?);
    let (ql, kl, vl) = (cuda::DeviceBuf::alloc(m * nq * 2)?, cuda::DeviceBuf::alloc(m * nk * 2)?, cuda::DeviceBuf::alloc(m * nv * 2)?);
    gpu.qkv_imma(&[(wq, qt.ptr()), (wk, kt.ptr()), (wv, vt.ptr())], d_xq.ptr(), d_sx.ptr(), m, true)?;
    gpu.qkv_imma_row_legacy(&[(wq, ql.ptr()), (wk, kl.ptr()), (wv, vl.ptr())], d_xq.ptr(), d_sx.ptr(), m)?;
    assert_eq!(download(&gpu, &qt)?, download(&gpu, &ql)?, "qkv Q");
    assert_eq!(download(&gpu, &kt)?, download(&gpu, &kl)?, "qkv K");
    assert_eq!(download(&gpu, &vt)?, download(&gpu, &vl)?, "qkv V");
    Ok(())
}

#[test]
fn dsa_stream_topk_matches_exact_qmma_bitwise() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let (n_keys, queries, pos0, n_splits, cap) = (135_168usize, 64usize, 135_000usize, 6usize, 6016usize);
    let q_idx: Vec<u16> = samples(401).take(queries * 512).map(f32_to_bf16_bits).collect();
    let w_h: Vec<u16> = samples(409).take(queries * 4).map(f32_to_bf16_bits).collect();
    let mut k_cache = vec![0u8; n_keys * 132];
    let mut rng = 0x12345678u32;
    for i in 0..n_keys {
        let row = &mut k_cache[i * 132..(i + 1) * 132];
        for b in &mut row[..128] {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            *b = ((rng & 1) as u8 * 0x80) | ((rng >> 8) as u8 % 0x48);
        }
        let sc = 0.1f32 + ((rng >> 16) % 100) as f32 * 0.005;
        row[128..132].copy_from_slice(&sc.to_ne_bytes());
    }
    // Plant 2 strong needles at start and mid-context.
    for ni in [0usize, n_keys / 2] {
        let row = &mut k_cache[ni * 132..(ni + 1) * 132];
        row[..128].fill(0x7e);
        row[128..132].copy_from_slice(&50.0f32.to_ne_bytes());
    }
    let d_q = upload(&q_idx)?;
    let d_w = upload(&w_h)?;
    let d_k = upload(&k_cache)?;
    let tmp = cuda::DeviceBuf::alloc(queries * 1024)?;
    let stride = pos0 + queries;
    let scores = cuda::DeviceBuf::alloc(queries * stride * 4)?;
    let out_ref = cuda::DeviceBuf::alloc(queries * 2048 * 4)?;
    let out_new = cuda::DeviceBuf::alloc(queries * 2048 * 4)?;
    let split_buf = cuda::DeviceBuf::alloc(queries * n_splits * cap * 8)?;
    let split_cnt = cuda::DeviceBuf::alloc(queries * n_splits * 4)?;

    gpu.indexer_qmma(d_q.ptr(), d_w.ptr(), d_k.ptr(), n_keys, pos0, queries, stride, scores.ptr(), tmp.ptr())?;
    gpu.dsa_indexer_topk2048_batched(scores.ptr(), stride, pos0, queries, 2048, out_ref.ptr())?;
    gpu.indexer_qmma_stream_topk(
        d_q.ptr(), d_w.ptr(), d_k.ptr(), n_keys, pos0, queries,
        n_splits, cap, split_buf.ptr(), split_cnt.ptr(), tmp.ptr(), out_new.ptr(),
    )?;
    assert_eq!(download(&gpu, &out_ref)?, download(&gpu, &out_new)?, "stream topk mismatch");
    Ok(())
}

#[test]
fn hybrid_routed_w2_null_skip_matches_gpu_only() -> EResult<()> {
    let _guard = crate::tests::ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let rows = 4usize;
    let rec_len = nemochonk_store::RECORD_SIZE_ABSVQ;
    let w1w = 4096usize * 288;
    let w1s = 4096usize * 6;
    let w2w = 768usize * 768;
    let w2s = 768usize * 32;
    let wo = w1w + w1s;
    let so = wo + w2w;
    let layout = nemochonk_store::ExpertLayout {
        format_w1: nemochonk_model::config::ExpertFormat::AbsVq4d256,
        format_w2: nemochonk_model::config::ExpertFormat::AbsVq8d16,
        group_shift: 8,
        w1_weight_bytes: w1w,
        w1_scale_bytes: w1s,
        w2_weight_bytes: w2w,
        w2_scale_bytes: w2s,
        record_size: rec_len,
    };
    let n_exp = 10usize;
    let mut host_recs = vec![0u8; n_exp * rec_len];
    let mut st = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u64 = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    for ei in 0..n_exp {
        let rec = &mut host_recs[ei * rec_len..(ei + 1) * rec_len];
        for b in &mut rec[..w1w] {
            *b = next_u64() as u8;
        }
        for (i, c) in rec[w1w..wo].chunks_exact_mut(2).enumerate() {
            let v = 0.004 + ((i % 11) as f32) * 0.0004;
            c.copy_from_slice(&nemochonk_model::codebooks::f32_to_f16_bits(v).to_le_bytes());
        }
        for b in &mut rec[wo..so] {
            *b = next_u64() as u8;
        }
        for (i, c) in rec[so..so + w2s].chunks_exact_mut(2).enumerate() {
            let v = 0.003 + ((i % 9) as f32) * 0.0003;
            c.copy_from_slice(&nemochonk_model::codebooks::f32_to_f16_bits(v).to_le_bytes());
        }
    }
    let d_recs = upload(&host_recs)?;
    let z_bf16: Vec<u16> = samples(719).take(rows * 768).map(|v| f32_to_bf16_bits(v * 0.05)).collect();
    let d_z = upload(&z_bf16)?;
    let d_z_rot = cuda::DeviceBuf::alloc(rows * 768 * 4)?;
    gpu.fwht_256_vec(d_z.ptr(), d_z_rot.ptr(), rows, 768)?;
    let z_rot_bytes = download(&gpu, &d_z_rot)?;
    let z_rot_f32: Vec<f32> = z_rot_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let mut weights = vec![0f32; rows * 10];
    for (i, w) in weights.iter_mut().enumerate() {
        *w = 0.05 + ((i % 7) as f32) * 0.02;
    }
    let mut routes_full = crate::ops::DecodeRoutes::new(&weights);
    for m in 0..rows {
        for k in 0..10 {
            let idx = m * 10 + k;
            let e = (m * 3 + k) % n_exp;
            routes_full.records[idx] = d_recs.ptr() + (e * rec_len) as u64;
            routes_full.order[idx] = idx as u8;
        }
    }
    let d_h_full = cuda::DeviceBuf::alloc(rows * 10 * 4096 * 2)?;
    let d_out_full = cuda::DeviceBuf::alloc(rows * 768 * 4)?;
    gpu.routed_w1(&routes_full, nemochonk_model::config::ExpertFormat::AbsVq4d256, d_z_rot.ptr(), d_h_full.ptr(), 0..rows * 10)?;
    gpu.routed_w2(&routes_full, nemochonk_model::config::ExpertFormat::AbsVq8d16, d_h_full.ptr(), wo, so, d_out_full.ptr(), rows)?;
    let ref_bytes = download(&gpu, &d_out_full)?;
    let ref_out: Vec<f32> = ref_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    // Split: experts 0..4 run on CPU (null record on GPU!), experts 4..10 on GPU.
    let mut routes_split = crate::ops::DecodeRoutes::new(&weights);
    let mut gpu_n = 0usize;
    let mut cpu_tasks = Vec::new();
    for e in 0..4usize {
        let mut tokens = [(0u8, 0f32); nemochonk_store::MAX_CPU_EXPERT_TOKENS];
        let mut count = 0usize;
        for m in 0..rows {
            for k in 0..10 {
                if (m * 3 + k) % n_exp == e {
                    tokens[count] = (m as u8, weights[m * 10 + k]);
                    count += 1;
                }
            }
        }
        if count > 0 {
            cpu_tasks.push(nemochonk_store::CpuExpertTask {
                record: &host_recs[e * rec_len..(e + 1) * rec_len],
                tokens,
                count,
            });
        }
    }
    for m in 0..rows {
        for k in 0..10 {
            let idx = m * 10 + k;
            let e = (m * 3 + k) % n_exp;
            if e < 4 {
                routes_split.records[idx] = 0;
                routes_split.weights[idx] = 0.0;
            } else {
                routes_split.records[idx] = d_recs.ptr() + (e * rec_len) as u64;
                routes_split.order[gpu_n] = idx as u8;
                gpu_n += 1;
            }
        }
    }
    let d_h_split = cuda::DeviceBuf::alloc(rows * 10 * 4096 * 2)?;
    let d_out_split = cuda::DeviceBuf::alloc(rows * 768 * 4)?;
    gpu.routed_w1(&routes_split, nemochonk_model::config::ExpertFormat::AbsVq4d256, d_z_rot.ptr(), d_h_split.ptr(), 0..gpu_n)?;
    gpu.routed_w2(&routes_split, nemochonk_model::config::ExpertFormat::AbsVq8d16, d_h_split.ptr(), wo, so, d_out_split.ptr(), rows)?;
    let mut cpu_out = vec![0f32; rows * 768];
    nemochonk_store::start_cpu_experts_async(&layout, &cpu_tasks, &z_rot_f32, true, rows)?
        .finish(&mut cpu_out)?;
    let d_cpu = upload(&cpu_out)?;
    gpu.add_f32(d_out_split.ptr(), d_cpu.ptr(), d_out_split.ptr(), rows * 768)?;
    let got_bytes = download(&gpu, &d_out_split)?;
    let got_out: Vec<f32> = got_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let (mut dot, mut na, mut nb, mut max_err) = (0f64, 0f64, 0f64, 0f32);
    for (&a, &b) in ref_out.iter().zip(&got_out) {
        dot += (a as f64) * (b as f64);
        na += (a as f64) * (a as f64);
        nb += (b as f64) * (b as f64);
        max_err = max_err.max((a - b).abs());
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    assert!(cos > 0.99999 && max_err < 2e-3, "hybrid split mismatch: cos={cos} max_err={max_err}");
    Ok(())
}
