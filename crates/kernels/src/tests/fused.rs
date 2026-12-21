use super::*;
use RawArg::{Ptr, F32, I32};

#[test]
fn residual_update_matches_separate_kernels_in_place() -> KResult<()> {
    let (_guard, k) = with_gpu();
    let dim = 3072;
    let rows = 7;
    let logits = k.upload(&rand_bf16_vec(161, 32, 2.0))?;
    let weights = k.upload(&rand_bf16_vec(162, 2 * dim, 1.0))?;
    let w = Ptr(logits.ptr());
    let r = Ptr(logits.ptr() + 16);
    let l0 = Ptr(logits.ptr() + 32);
    let l1 = Ptr(logits.ptr() + 48);
    let n0 = Ptr(weights.ptr());
    let n1 = Ptr(weights.ptr() + (dim * 2) as u64);
    let grid = (rows as u32, 1, 1);
    let block = (384, 1, 1);
    for dual in [false, true] {
        let run = |fused: bool| -> KResult<Vec<u8>> {
            let stream = k.upload(&rand_f32_vec(171, rows * dim * 3, 0.7))?;
            let routed = k.upload(&rand_bf16_vec(172, rows * dim, 1.2))?;
            let shared = k.upload(&rand_bf16_vec(173, rows * dim, 1.3))?;
            let s = Ptr(stream.ptr());
            let d = Ptr(routed.ptr());
            let o = Ptr(shared.ptr());
            let extra = if dual { o } else { Ptr(0) };
            if fused {
                let mut args = vec![s, w, r, d, extra, l0, n0, o];
                let name = if dual {
                    args.extend([l1, n1, d]);
                    "wide_residual_write_dual_read_norm_f32_kernel"
                } else {
                    "wide_residual_write_read_norm_f32_kernel"
                };
                k.raw_launch(RawModule::Norm, name, &args, grid, block)?;
            } else {
                let m = I32(rows as i32);
                let n = I32(dim as i32);
                k.raw_launch(
                    RawModule::Norm,
                    "wide_residual_write_f32_kernel",
                    &[s, w, r, d, extra, s, m, n, F32(0.1)],
                    grid,
                    block,
                )?;
                if dual {
                    k.raw_launch(
                        RawModule::Norm,
                        "wide_residual_dual_read_norm_f32_kernel",
                        &[s, l0, n0, l1, n1, o, d, m, n, F32(1e-5)],
                        grid,
                        block,
                    )?;
                } else {
                    k.raw_launch(
                        RawModule::Norm,
                        "wide_residual_read_norm_f32_kernel",
                        &[s, l0, n0, o, m, n, F32(1e-5)],
                        grid,
                        block,
                    )?;
                }
            }
            k.sync_stream()?;
            let mut result = Vec::new();
            for buf in [&stream, &routed, &shared] {
                result.extend(k.read_raw_u8(buf, buf.len())?);
            }
            Ok(result)
        };
        assert!(run(false)? == run(true)?, "dual={dual}");
    }
    Ok(())
}

#[test]
fn qkv_time_tiles_and_snapshots_match_serial_channels() -> KResult<()> {
    let (_guard, k) = with_gpu();
    let channels = [3072usize, 9216, 4608];
    for rows in [1usize, 4, 15, 16, 17, 33, 512] {
        let save = rows <= 4;
        let mut buffers = Vec::new();
        let mut args = Vec::new();
        for &c in &channels {
            let input = k.upload(&rand_bf16_vec(c as u64, rows * c, 1.2))?;
            let weights = k.upload(&rand_bf16_vec(180, c * 4, 0.7))?;
            let state = k.upload(&rand_f32_vec(181, c * 3, 0.5))?;
            let out = DeviceBuf::alloc(rows * c * 2)?;
            let snap = DeviceBuf::alloc(if save { rows * c * 12 } else { 4 })?;
            args.extend([
                Ptr(input.ptr()),
                Ptr(weights.ptr()),
                Ptr(out.ptr()),
                Ptr(state.ptr()),
                Ptr(if save { snap.ptr() } else { 0 }),
            ]);
            buffers.push((input, weights, out, state, snap));
        }
        args.push(I32(rows as i32));
        k.raw_launch(
            RawModule::Gdp,
            "gdp_conv1d_silu_qkv_kernel",
            &args,
            (66, if save { 1 } else { ceil_div(rows, 16) }, 1),
            (256, 1, 1),
        )?;
        k.sync_stream()?;
        for ((input, weights, out, state, snap), c) in buffers.iter().zip(channels) {
            let expected = k.read::<u16>(out, rows * c)?;
            let final_state = k.read::<u32>(state, c * 3)?;
            let mut history = rand_f32_vec(181, c * 3, 0.5);
            let mut snapshots = vec![0f32; rows * c * 3];
            // A non-null history selects the untiled, sequential path.
            let serial = k.gdp_conv1d_silu(
                &k.read(input, rows * c)?,
                &k.read(weights, c * 4)?,
                &mut history,
                Some(&mut snapshots),
                rows,
                c,
            )?;
            assert!(expected == serial, "M={rows} C={c}");
            assert!(history.iter().map(|f| f.to_bits()).eq(final_state));
            if rows > 16 {
                let mut tiled_history = rand_f32_vec(181, c * 3, 0.5);
                let tiled = k.gdp_conv1d_silu(
                    &k.read(input, rows * c)?,
                    &k.read(weights, c * 4)?,
                    &mut tiled_history,
                    None,
                    rows,
                    c,
                )?;
                assert!(tiled == serial, "standalone M={rows} C={c}");
                assert!(history
                    .iter()
                    .zip(tiled_history)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
            if save {
                assert!(snapshots
                    .iter()
                    .map(|f| f.to_bits())
                    .eq(k.read::<u32>(snap, rows * c * 3)?));
            }
        }
    }
    Ok(())
}

#[test]
fn packed_index_keys_match_padded_cache_bytes() -> KResult<()> {
    let (_guard, k) = with_gpu();
    let rows = 513;
    let padded = rand_bf16_vec(190, rows * 132, 0.9);
    let packed: Vec<_> = padded
        .chunks_exact(132)
        .flat_map(|r| r[..128].iter().copied())
        .collect();
    let w = rand_bf16_vec(191, 128, 1.0);
    let b = rand_bf16_vec(192, 128, 0.25);
    let mut reference = vec![0xabu8; (rows + 2) * 132];
    let out = k.upload(&reference)?;
    k.dsa_indexer_k_append_fp8(&padded, &w, &b, &mut reference, 1, rows)?;
    let x = k.upload(&packed)?;
    let w = k.upload(&w)?;
    let b = k.upload(&b)?;
    k.raw_launch(
        RawModule::Dsa,
        "dsa_indexer_k_append_128_fp8_kernel",
        &[
            Ptr(x.ptr()),
            Ptr(w.ptr()),
            Ptr(b.ptr()),
            Ptr(out.ptr()),
            I32(1),
            I32(rows as i32),
        ],
        (rows as u32, 1, 1),
        (32, 1, 1),
    )?;
    k.sync_stream()?;
    assert!(reference == k.read_raw_u8(&out, out.len())?);
    Ok(())
}

#[test]
fn aligned_norm_and_activation_match_scalar_fallbacks() -> KResult<()> {
    let (_guard, k) = with_gpu();
    let mut values: Vec<u16> = (0..=u16::MAX).collect();
    values.extend([0, 1, 0x3f80]);
    let mut padded = vec![0x1234];
    padded.extend_from_slice(&values);
    let buf = k.upload(&padded)?;
    k.raw_launch(
        RawModule::Norm,
        "clamped_relu2_inplace_kernel",
        &[Ptr(buf.ptr() + 2), I32(values.len() as i32)],
        (32, 1, 1),
        (256, 1, 1),
    )?;
    k.clamped_relu2_inplace(&mut values)?;
    assert!(values == k.read::<u16>(&buf, padded.len())?[1..]);
    for dim in [768, 3072] {
        let n = 3 * dim;
        let x = rand_f32_vec(200, n, 1.0);
        let e = rand_bf16_vec(201, n, 1.0);
        let h = rand_bf16_vec(202, n, 1.0);
        let w = rand_bf16_vec(203, dim + 1, 1.0);
        let wd = k.upload(&w)?;
        let xd = k.upload(&x)?;
        let ed = k.upload(&e)?;
        let hd = k.upload(&h)?;
        let out = DeviceBuf::alloc(n * 4)?;
        let norm = Ptr(wd.ptr() + 2);
        let d = I32(dim as i32);
        k.raw_launch(
            RawModule::Norm,
            "rms_norm_f32_to_bf16_kernel",
            &[Ptr(xd.ptr()), norm, Ptr(out.ptr()), I32(3), d, F32(1e-5)],
            (3, 1, 1),
            (32, 1, 1),
        )?;
        let aligned = k.rms_norm_f32_to_bf16(&x, &w[1..], 3, dim, 1e-5)?;
        assert!(aligned == k.read::<u16>(&out, n)?);
        k.raw_launch(
            RawModule::Norm,
            "mtp_embed_concat_norm_kernel",
            &[
                Ptr(ed.ptr()),
                Ptr(hd.ptr()),
                norm,
                norm,
                Ptr(out.ptr()),
                I32(3),
                d,
                F32(1e-5),
            ],
            (3, 1, 1),
            (32, 1, 1),
        )?;
        let aligned = k.mtp_embed_concat_norm(&e, &h, &w[1..], &w[1..], 3, dim, 1e-5)?;
        assert!(aligned == k.read::<u16>(&out, 2 * n)?);
    }
    Ok(())
}

#[test]
fn decay_beta_and_gate_match_separate_launches() -> KResult<()> {
    let (_guard, k) = with_gpu();
    let weights = k.upload(&rand_bf16_vec(212, 96 * 3072, 0.2))?;
    let wd = Ptr(weights.ptr());
    let wb = Ptr(weights.ptr() + 24 * 3072 * 2);
    for rows in [1usize, 2, 3, 4, 7, 9, 17, 64, 512] {
        let x = k.upload(&rand_bf16_vec(211, rows * 3072, 0.7))?;
        let m = I32(rows as i32);
        let gy = ceil_div(rows, 16);
        let name = if rows <= 8 {
            "bf16_gemv_f32_kernel"
        } else {
            "bf16_gemm_narrow_f32_kernel"
        };
        let output = k.alloc_device(rows * 96 * 4)?;
        let a = Ptr(output.ptr());
        let b = Ptr(output.ptr() + (rows * 24 * 4) as u64);
        for (w, out, n) in [(wd, a, 24), (wb, b, 72)] {
            k.raw_launch(
                RawModule::Dense,
                name,
                &[w, Ptr(x.ptr()), out, m, I32(n), I32(3072)],
                (n as u32 / 8, gy, 1),
                (256, 1, 1),
            )?;
        }
        k.sync_stream()?;
        let want = k.read::<u32>(&output, rows * 96)?;
        let result = k.alloc_device(rows * 96 * 4)?;
        k.raw_launch(
            RawModule::Dense,
            "gdp_decay_beta_kernel",
            &[
                Ptr(x.ptr()),
                wd,
                wb,
                Ptr(result.ptr()),
                Ptr(result.ptr() + (rows * 24 * 4) as u64),
                m,
            ],
            (12, gy, 1),
            (256, 1, 1),
        )?;
        k.sync_stream()?;
        assert!(want == k.read::<u32>(&result, rows * 96)?, "M={rows}");
        let gated = k.upload(&rand_f32_vec(213, rows * 1536, 1.25))?;
        let run = |warps| -> KResult<Vec<u16>> {
            let dst = k.alloc_device(rows * 3072)?;
            k.raw_launch(
                RawModule::Gdp,
                "gdp_gate_norm_kernel",
                &[Ptr(gated.ptr()), wd, Ptr(dst.ptr())],
                (rows as u32 * 24 / warps, 1, 1),
                (warps * 32, 1, 1),
            )?;
            k.sync_stream()?;
            k.read(&dst, rows * 1536)
        };
        assert!(run(1)? == run(4)?, "gate M={rows}");
    }
    Ok(())
}

#[test]
fn tiled_decay_beta_preserves_split_k_bits() -> KResult<()> {
    let (_guard, k) = with_gpu();
    let weights = k.upload(&rand_bf16_vec(214, 96 * 3072, 0.2))?;
    for rows in [256, 273, 511, 512] {
        let x = k.upload(&rand_bf16_vec(215, rows * 3072, 0.7))?;
        let run = |name, nx, tile| -> KResult<Vec<u32>> {
            let out = k.alloc_device(rows * 96 * 4)?;
            k.raw_launch(
                RawModule::Dense, name,
                &[
                    Ptr(x.ptr()), Ptr(weights.ptr()), Ptr(weights.ptr() + 24 * 3072 * 2),
                    Ptr(out.ptr()), Ptr(out.ptr() + (rows * 24 * 4) as u64), I32(rows as i32),
                ],
                (nx, ceil_div(rows, tile), 1), (256, 1, 1),
            )?;
            k.sync_stream()?;
            k.read(&out, rows * 96)
        };
        let expected = run("gdp_decay_beta_kernel", 12, 16)?;
        assert!(expected == run("gdp_decay_beta_tiled_kernel", 3, 32)?, "M={rows}");
    }
    Ok(())
}

#[test]
fn megatoken_topk_matches_ordered_cpu_cutoff_and_ties() -> KResult<()> {
    let (_guard, k) = with_gpu();
    for n in [262_144usize, 524_288, 1_048_575, 1_048_576] {
        // At 1M every CTA sees 65536 entries in a single interior bin.
        // Also force an unbounded tie, a clamped radix and compact winners.
        for pattern in 0..3 {
            let scores: Vec<_> = (0..n).map(|i| match pattern {
                0 => 1.0,
                1 if i == n - 1 => f32::MAX,
                1 => -((i * 31 % 37) as f32) * 1e-30,
                _ => ((i * 7103) % n) as f32 / n as f32,
            }).collect();
            let mut ranked = scores.clone();
            let (_, cutoff, _) = ranked.select_nth_unstable_by(2047, |a,b| b.total_cmp(a));
            let cutoff = *cutoff;
            let select = |strict| scores.iter().enumerate().filter_map(move |(i, s)| {
                let ord = s.total_cmp(&cutoff);
                (if strict { ord.is_gt() } else { ord.is_eq() }).then_some(i as i32)
            });
            let want: Vec<_> = select(true).chain(select(false)).take(2048).collect();
            assert_eq!(k.dsa_indexer_topk2048(&scores, 2048)?, want);
            assert_eq!(k.dsa_indexer_topk2048_batched(&scores, n, n-1, 1, 2048)?, want);
            let input = k.upload(&scores)?;
            let out = k.alloc_device(2048 * 4)?;
            k.raw_launch(
                RawModule::Dsa, "dsa_indexer_topk2048_medium_kernel",
                &[Ptr(input.ptr()), I32(n as i32), I32(n as i32-1), I32(1), I32(2048), Ptr(out.ptr())],
                (1, 1, 1), (512, 1, 1),
            )?;
            k.sync_stream()?;
            assert_eq!(k.read::<i32>(&out, 2048)?, want);
        }
    }
    Ok(())
}

#[test]
fn medium_topk_preserves_dense_rows_compaction_and_cutoff_order() -> KResult<()> {
    let (_guard, k) = with_gpu();
    let mut rng = Rng::new(812);
    for (pos, stride) in [(2045, 2063), (8189, 8208), (65520, 65536)] {
        let mut scores = vec![f32::MAX; 16 * stride];
        for (i, row) in scores.chunks_exact_mut(stride).enumerate() {
            for v in &mut row[..pos + i] {
                *v = match i % 4 {
                    0 => 0.,
                    1 => rng.range(-10, 10) as f32,
                    2 => rng.f32(),
                    _ => if rng.u8() & 1 == 0 { 0. } else { -0. },
                };
            }
        }
        let expected = k.dsa_indexer_topk2048_batched(&scores, stride, pos, 16, 2048)?;
        let x = k.upload(&scores)?;
        let out = k.upload(&vec![-1i32; expected.len()])?;
        k.raw_launch(
            RawModule::Dsa, "dsa_indexer_topk2048_medium_kernel",
            &[Ptr(x.ptr()), I32(stride as i32), I32(pos as i32), I32(16), I32(2048), Ptr(out.ptr())],
            (16, 1, 1), (512, 1, 1),
        )?;
        k.sync_stream()?;
        assert!(expected == k.read::<i32>(&out, expected.len())?, "position={pos}");
    }
    Ok(())
}

#[test]
fn streaming_attention_reads_complete_gdp_weights() -> KResult<()> {
    // One logical 54 MiB projection, backed by four disjoint matrices.
    let (_guard, k) = with_gpu();
    let mut rng = Rng::new(813);
    let n = 18432;
    let w: Vec<_> = (0..n * 3072).map(|_| rng.u8() as i8).collect();
    let scales = rand_f32_vec(814, n, 0.02);
    let wd = k.upload(&w)?;
    let sw = k.upload(&scales)?;
    for m in [1, 2, 3] {
        let x = rand_bf16_vec(815, m * 3072, 0.25);
        let xd = k.upload(&x)?;
        let dst = k.alloc_device(m * n * 2)?;
        let mut args = vec![Ptr(xd.ptr()), I32(m as i32), I32(0)];
        let mut offset = 0usize;
        for width in [3072, 9216, 4608, 1536] {
            args.extend([
                Ptr(wd.ptr() + (offset * 3072) as u64),
                Ptr(sw.ptr() + (offset * 4) as u64),
                Ptr(dst.ptr() + (offset * m * 2) as u64), I32(width as i32),
            ]);
            offset += width;
        }
        k.raw_launch(RawModule::Dense, "int8_attention_bf16_kernel",
                     &args, (n as u32 / 8, 1, 1), (256, 1, 1))?;
        k.sync_stream()?;
        let got = k.read::<u16>(&dst, m * n)?;
        let reference = k.int8_gemv_bf16(&w, &scales, &x, m, n, 3072)?;
        let mut offset = 0;
        for width in [3072, 9216, 4608, 1536] {
            for row in 0..m {
                let a = offset * m + row * width;
                let b = row * n + offset;
                assert!(got[a..a + width] == reference[b..b + width], "M={m} row={row} offset={offset}");
            }
            offset += width;
        }
    }
    Ok(())
}

#[test]
fn indexer_causal_pairs_match_unaligned_tail() -> KResult<()> {
    let (_guard, k) = with_gpu();
    let rows = 49;
    let n = 2048 + rows;
    let q = k.upload(&rand_bf16_vec(221, rows * 512, 0.8))?;
    let w = k.upload(&rand_bf16_vec(222, rows * 4, 0.8))?;
    let mut rng = Rng::new(223);
    let mut cache = vec![0u8; n * 132];
    for row in cache.chunks_exact_mut(132) {
        for v in &mut row[..128] {
            *v = f32_to_fp8_e4m3(rng.f32() * 200.0);
        }
        row[128..].copy_from_slice(&(0.01 + rng.f32() * 0.004).to_le_bytes());
    }
    let keys = k.upload(&cache)?;
    let run = |stride: usize| -> KResult<Vec<f32>> {
        let out = k.alloc_device(rows * stride * 4)?;
        k.raw_launch(
            RawModule::Dsa,
            "dsa_indexer_scores_fp8_batched_kernel",
            &[
                Ptr(q.ptr()),
                Ptr(w.ptr()),
                Ptr(keys.ptr()),
                I32(n as i32),
                I32(2048),
                I32(rows as i32),
                I32(stride as i32),
                Ptr(out.ptr()),
            ],
            (ceil_div(stride, 32), 1, 1),
            (256, 1, 1),
        )?;
        k.sync_stream()?;
        k.read(&out, rows * stride)
    };
    let odd = run(n)?;
    let even = run(n + 1)?;
    for (t, (a, b)) in odd
        .chunks_exact(n)
        .zip(even.chunks_exact(n + 1))
        .enumerate()
    {
        assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
        assert_eq!(b[2048 + t], f32::MAX);
        assert!(b[2049 + t..].iter().all(|v| *v == -f32::MAX));
    }
    Ok(())
}
