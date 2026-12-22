//! Raw production launches on synthetic inputs, without loading model weights.
use super::*;
use crate::scratch::{Scratch, ScratchLayout, DSA_BATCH};
use crate::tests::ENGINE_TEST_LOCK;
use nemochonk_cuda::{CaptureMode, Event};

fn upload(data: &[u8]) -> EResult<DeviceBuf> {
    let buf = DeviceBuf::alloc(data.len())?;
    buf.copy_from_host(data)?;
    Ok(buf)
}

fn read(gpu: &Gpu, p: u64, n: usize) -> EResult<Vec<u8>> {
    let mut v = vec![0; n];
    gpu.d2h(&mut v, p, &gpu.compute)?;
    gpu.compute.synchronize()?;
    Ok(v)
}

fn words(bytes: &[u8]) -> Vec<usize> {
    bytes
        .chunks_exact(4)
        .map(|x| u32::from_ne_bytes(x.try_into().unwrap()) as usize)
        .collect()
}

fn indices(positions: &[usize]) -> EResult<DeviceBuf> {
    upload(
        &positions
            .iter()
            .flat_map(|&i| (i as u32).to_ne_bytes())
            .collect::<Vec<_>>(),
    )
}

fn bf16(n: usize, seed: usize) -> EResult<DeviceBuf> {
    upload(
        &(0..n)
            .flat_map(|i| {
                let v = (((i * 31 + i / 17 + seed) % 213) as f32 - 106.) / 128.;
                ((v.to_bits() >> 16) as u16).to_ne_bytes()
            })
            .collect::<Vec<_>>(),
    )
}

#[test]
fn active_memory_plan_and_short_chunk_scores() -> EResult<()> {
    assert!(!crate::EngineConfig::default().kv_ram_active);
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _gpu = Gpu::new()?;
    for ctx in [131072, 262144, 524288, 1048576] {
        let plan = KvPlan::new(ctx, true, true);
        assert_eq!(plan.host, ctx * 9 * 320);
        let coarse_expect = if ctx > COARSE_THRESHOLD { 8 * align256(ctx.div_ceil(COARSE_BLOCK) * 132) } else { 0 };
        assert!(plan.device - ctx * 9 * 132 - coarse_expect < 35 << 20);
        // Saved 100 KiB vs A33 (472_646_656) by removing dead lookahead/cpu-lane scratch.
        assert_eq!(ScratchLayout::new(512, ctx, 64).total, 472_544_256);
        for m in [8, 16, 32, 128, 256, 512] {
            let s = Scratch::alloc(m, ctx, 1)?;
            for n in [131072, 131073, 262145, 524289, ctx]
                .into_iter()
                .filter(|&n| n <= ctx)
            {
                let batch = s.indexer_batch(m, n);
                let (scores, count) = s.score_tile(batch, n);
                let size = if scores == s.p(s.layout.dense_h) {
                    s.layout.indexer_bytes
                } else {
                    DSA_BATCH * 131072 * 4
                };
                assert!(count > 0 && count * n * 4 <= size);
                assert!(s.layout.dsa_scores + (n * 4) as u64 <= s.layout.dsa_topk);
                assert!(batch <= DSA_BATCH || count == batch);
            }
        }
    }
    Ok(())
}

#[test]
fn active_deep_append_scores_union_and_attention() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let x = bf16(2048 * 256, 3)?;
    let y = bf16(2048 * 256, 17)?;
    let ones = upload(&0x3f80u16.to_ne_bytes().repeat(512 * 33))?;
    let zeros = upload(&[0; 256])?;
    let q = bf16(4096 * STAGE_ROWS, 11)?;
    let out = DeviceBuf::alloc(4096 * STAGE_ROWS * 2)?;
    let partials = DeviceBuf::alloc(STAGE_ROWS * 16 * 12 * 260 * 4)?;
    let tmp = DeviceBuf::alloc(33 * 528)?;
    for n in [262_144, 524_288, MAX_CONTEXT] {
        let state = StateManager::allocate(&gpu, n, true, true, None)?;
        let layer = DSA_MTP_LAYER;
        let cp = state.kv_ptr(layer);
        let stage = state.stage.as_ref().unwrap();
        let tail = n - 2048;
        // Reference encoder at position zero versus the last legal row of
        // the very last mapped layer. All four planes have different starts.
        let reference = DeviceBuf::alloc(2048 * KV_PAYLOAD)?;
        let dev = CachePtrs::planes(reference.ptr(), 2048, 0, 0);
        for (p, start) in [(dev, 0), (cp, tail)] {
            gpu.dsa_kv_append(x.ptr(), y.ptr(), p.k_q, p.k_s, p.v_q, p.v_s, start, 2048)?;
        }
        gpu.zero_f32(cp.idx, n * 33)?;
        gpu.dsa_indexer_k_append_128(x.ptr(), zeros.ptr(), ones.ptr(), cp.idx, tail, 2048)?;
        let scores = DeviceBuf::alloc(33 * n * 4)?;
        let top = DeviceBuf::alloc(33 * 2048 * 4)?;
        // Zero background, exactly 2047 positive predecessors, +MAX self.
        for mode in 0..4 {
            let rows = [1, 3, 33, 33][mode];
            let base = n - rows;
            match mode {
                0 => {
                    gpu.dsa_indexer_scores(ones.ptr(), ones.ptr(), cp.idx, n, base, scores.ptr())?
                }
                3 => gpu.indexer_qmma(
                    ones.ptr(),
                    ones.ptr(),
                    cp.idx,
                    n,
                    base,
                    rows,
                    n,
                    scores.ptr(),
                    tmp.ptr(),
                )?,
                _ => gpu.dsa_indexer_scores_batched(
                    ones.ptr(),
                    ones.ptr(),
                    cp.idx,
                    n,
                    base,
                    rows,
                    n,
                    scores.ptr(),
                )?,
            }
            if mode == 0 {
                gpu.dsa_indexer_topk(scores.ptr(), n, 2048, top.ptr())?;
            } else {
                gpu.dsa_indexer_topk2048_batched(scores.ptr(), n, base, rows, 2048, top.ptr())?;
            }
            let row = scores.ptr() + ((rows - 1) * n * 4) as u64;
            let values = read(&gpu, row + ((tail - 1) * 4) as u64, 2049 * 4)?;
            let values: Vec<_> = values
                .chunks_exact(4)
                .map(|v| f32::from_ne_bytes(v.try_into().unwrap()))
                .collect();
            assert_eq!(values[0], 0.);
            assert!(values[1..2048].iter().all(|&v| v > 0. && v == values[1]));
            assert_eq!(values[2048], f32::MAX);
            let ids = words(&read(&gpu, top.ptr(), rows * 2048 * 4)?);
            for (t, actual) in ids.chunks_exact(2048).enumerate() {
                let last = base + t;
                let expected: Vec<_> = if last == n - 1 {
                    std::iter::once(last).chain(tail..last).collect()
                } else {
                    (tail..=last).chain(0..n - 1 - last).collect()
                };
                assert_eq!(actual, expected, "n={n}, mode={mode}, t={t}");
            }
        }
        // Within-wave duplicates collapse to one physical slot, preserving
        // each query's original order. Compare against the device encoder.
        let orig: Vec<_> = (0..STAGE_ROWS * 2048)
            .map(|i| (i * 701 + i / 2048) % 2048)
            .collect();
        let device_ids = indices(&orig)?;
        let host_ids = indices(&orig.iter().map(|i| i + tail).collect::<Vec<_>>())?;
        stage.prepare(&gpu, cp, layer, tail, n, STAGE_ROWS)?;
        let dst = stage.selected(&gpu, cp, layer, host_ids.ptr(), STAGE_ROWS, n, false)?;
        let rewritten = words(&read(&gpu, host_ids.ptr(), orig.len() * 4)?);
        let mut mapping = vec![None; 2048];
        for (&id, slot) in orig.iter().zip(rewritten) {
            assert!(slot < STAGE_TOKENS);
            assert_eq!(*mapping[id].get_or_insert(slot), slot);
        }
        let attend = |p: CachePtrs, ids: u64| -> EResult<Vec<u8>> {
            gpu.dsa_mqa_top2048(
                q.ptr(),
                p.k_q,
                p.k_s,
                p.v_q,
                p.v_s,
                ids,
                STAGE_ROWS,
                out.ptr(),
                partials.ptr(),
                false,
            )?;
            read(&gpu, out.ptr(), out.len())
        };
        let reference = attend(dev, device_ids.ptr())?;
        assert!(reference.iter().any(|&x| x != 0));
        assert!(reference == attend(dst, host_ids.ptr())?);
        // Worst case: every selected key is distinct, including ctx-1.
        let disjoint = indices(&(n - STAGE_TOKENS..n).collect::<Vec<_>>())?;
        stage.selected(&gpu, cp, layer, disjoint.ptr(), STAGE_ROWS, n, false)?;
        let slots = words(&read(&gpu, disjoint.ptr(), disjoint.len())?);
        assert!(slots.into_iter().eq(0..STAGE_TOKENS));
    }
    Ok(())
}

#[test]
fn active_cache_rewrite_overflow_and_graph_replay() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    const N: usize = 131072;
    let state = StateManager::allocate(&gpu, N, true, true, None)?;
    let stage = state.stage.as_ref().unwrap();
    let layer = DSA_MTP_LAYER;
    let cp = state.kv_ptr(layer);
    let base = layer * stage.slots;
    let host = state.kv_host.as_ref().unwrap();
    let planes = [cp.k_q, cp.k_s, cp.v_q, cp.v_s];
    let origin = state.kv_ptr(0).k_q;
    // All four ways, many same-set conflicts, duplicates between queries,
    // and both ends of the mapping. Force actual use of the spill region.
    let positions: Vec<_> = (0..4 * 2048)
        .map(|i| match i % 2048 {
            0 => N - 1,
            j => (j % 32) * (stage.slots / 4) + j / 32,
        })
        .collect();
    let input = indices(&positions)?;
    let ids = DeviceBuf::alloc(input.len())?;
    for (plane, width) in planes.into_iter().zip(KV_WIDTHS) {
        let data: Vec<_> = (0..N * width).map(|i| (i * 37 + i / 127) as u8).collect();
        host.write_bytes((plane - origin) as usize, &data)?;
    }
    let check = |p: CachePtrs| -> EResult<()> {
        let slots = words(&read(&gpu, ids.ptr(), ids.len())?);
        assert!(slots.iter().any(|&s| s >= stage.slots));
        for ((src, dst), width) in planes
            .into_iter()
            .zip([p.k_q, p.k_s, p.v_q, p.v_s])
            .zip(KV_WIDTHS)
        {
            let buf = read(&gpu, dst, (stage.capacity - base) * width)?;
            for (&pos, &slot) in positions.iter().zip(&slots) {
                let off = (src - origin) as usize + pos * width;
                assert_eq!(
                    &buf[slot * width..(slot + 1) * width],
                    &host.as_slice()[off..off + width]
                );
            }
        }
        Ok(())
    };
    let select = || -> EResult<CachePtrs> {
        gpu.d2d(ids.ptr(), input.ptr(), ids.len(), &gpu.compute)?;
        stage.selected(&gpu, cp, layer, ids.ptr(), 4, N, true)
    };
    stage.prepare(&gpu, cp, layer, N - 4, N, 4)?;
    check(select()?)?;
    let tags = stage.tags + (base * 4) as u64;
    let old = words(&read(&gpu, tags, stage.slots * 4)?);
    let pos = (old.iter().copied().find(|&t| t != 0).unwrap() & 0x7fff_ffff) - 1;
    let x = bf16(256, 47)?;
    let y = bf16(256, 73)?;
    let append = || -> EResult<()> {
        gpu.dsa_kv_append(x.ptr(), y.ptr(), cp.k_q, cp.k_s, cp.v_q, cp.v_s, pos, 1)?;
        stage.prepare(&gpu, cp, layer, pos, pos + 1, 0)?;
        Ok(())
    };
    append()?;
    let after = words(&read(&gpu, tags, stage.slots * 4)?);
    for (a, b) in old.into_iter().zip(after) {
        let key = a & 0x7fff_ffff;
        assert_eq!(b, if key == pos + 1 { 0 } else { key });
    }
    // Repeated rollback to the same start has no wraparound epoch. Replay
    // with a changed source and the exact same captured pointer arguments.
    gpu.compute.begin_capture(CaptureMode::ThreadLocal)?;
    append()?;
    let dst = select()?;
    let graph = gpu.compute.end_capture()?.instantiate()?;
    for fill in [0u8, 0x37, 0x40] {
        x.copy_from_host(&[fill; 512])?;
        graph.launch(&gpu.compute)?;
        check(dst)?;
    }
    // The visible prefill copy aliases the entire decode cache.
    let visible = stage.prepare(&gpu, cp, layer, 0, 8193, 512)?.unwrap();
    assert!(read(&gpu, stage.tags, stage.lines * 4)?
        .iter()
        .all(|&b| b == 0));
    for ((src, dst), width) in planes
        .into_iter()
        .zip([visible.k_q, visible.k_s, visible.v_q, visible.v_s])
        .zip(KV_WIDTHS)
    {
        let off = (src - origin) as usize;
        assert!(read(&gpu, dst, 8193 * width)? == host.as_slice()[off..off + 8193 * width]);
    }
    Ok(())
}

#[test]
fn active_decode_direct_and_staged_mqa() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    const N: usize = 131072;
    let state = StateManager::allocate(&gpu, N, true, true, None)?;
    let stage = state.stage.as_ref().unwrap();
    let host = state.kv_host.as_ref().unwrap();
    let cp = state.kv_ptr(0);
    for (src, width) in [cp.k_q, cp.k_s, cp.v_q, cp.v_s].into_iter().zip(KV_WIDTHS) {
        let data: Vec<_> = (0..N * width)
            .map(|i| {
                if width == 32 {
                    0x34
                } else {
                    (i * 37 + i / 127) as u8
                }
            })
            .collect();
        host.write_bytes((src - cp.k_q) as usize, &data)?;
    }
    let q = bf16(4 * 4096, 17)?;
    let partials = DeviceBuf::alloc(4 * 16 * 48 * 260 * 4)?;
    let out = DeviceBuf::alloc(4 * 4096 * 2)?;
    for n in 1..=4 {
        // Half shared across rows, half disjoint. Warm repeats measure
        // steady reuse, cold repeats clear the line tags each iteration.
        let positions: Vec<_> = (0..n * 2048)
            .map(|i| {
                let j = if i % 2048 < 1024 { i % 2048 } else { i };
                (j * 3571) % (N - 4)
            })
            .collect();
        let input = indices(&positions)?;
        let ids = DeviceBuf::alloc(input.len())?;
        let run = |mode: usize| -> EResult<()> {
            gpu.d2d(ids.ptr(), input.ptr(), ids.len(), &gpu.compute)?;
            let p = if mode == 0 {
                cp
            } else {
                if mode == 1 {
                    stage.invalidate(&gpu)?;
                }
                stage.prepare(&gpu, cp, 0, N - n, N, n)?;
                stage.selected(&gpu, cp, 0, ids.ptr(), n, N, true)?
            };
            if n == 1 {
                gpu.dsa_mqa_attn(
                    q.ptr(),
                    p.k_q,
                    p.k_s,
                    p.v_q,
                    p.v_s,
                    ids.ptr(),
                    2048,
                    out.ptr(),
                    partials.ptr(),
                )
            } else {
                gpu.dsa_mqa_attn_nvfp4_batched(
                    q.ptr(),
                    p.k_q,
                    p.k_s,
                    p.v_q,
                    p.v_s,
                    ids.ptr(),
                    N - n,
                    n,
                    48,
                    out.ptr(),
                    partials.ptr(),
                )
            }
        };
        run(0)?;
        let expected = read(&gpu, out.ptr(), n * 4096 * 2)?;
        for mode in [1, 2] {
            run(mode)?;
            assert!(expected == read(&gpu, out.ptr(), n * 4096 * 2)?);
        }
        if std::env::var_os("NEMOCHONK_KV_BENCH").is_some() {
            let start = Event::new()?;
            let end = Event::new()?;
            let mut samples = [Vec::new(), Vec::new(), Vec::new()];
            for i in 0..13 {
                for j in 0..3 {
                    let mode = (i + j) % 3;
                    start.record(&gpu.compute)?;
                    for _ in 0..100 {
                        run(mode)?;
                    }
                    end.record(&gpu.compute)?;
                    end.synchronize()?;
                    if i > 0 {
                        samples[mode].push(Event::elapsed_ms(&start, &end)? * 10.);
                    }
                }
            }
            for (label, mut times) in ["direct", "cold", "warm"].into_iter().zip(samples) {
                times.sort_by(f32::total_cmp);
                println!(
                    "KV rows={n} {label} median_us={:.3} samples={times:?}",
                    (times[5] + times[6]) * 0.5
                );
            }
        }
    }
    Ok(())
}

#[test]
fn tree_dsa_and_gdp_kernels_sanitizer_check() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let scratch = Scratch::alloc(16, 4096, 1)?;
    let states = StateManager::allocate(&gpu, 4096, true, false, None)?;
    let lay = scratch.layout;
    let rows = 6usize;
    // Tree: 0 -> 1 -> 2 -> 3 and 0 -> 4 -> 5
    let parent_packed: u32 = (0xF | (1 << 8) | (2 << 12)) | (4 << 20);
    let mask_packed: u64 = 0x01
        | (0x03u64 << 8)
        | (0x07u64 << 16)
        | (0x0Fu64 << 24)
        | (0x11u64 << 32)
        | (0x31u64 << 40);

    // 1) GDP tree conv + delta + snapshot restore
    let q_conv_w = bf16(3072 * 4, 1)?;
    let k_conv_w = bf16(9216 * 4, 2)?;
    let v_conv_w = bf16(4608 * 4, 3)?;
    let a_log = bf16(24, 4)?;
    let dt_bias = bf16(24, 5)?;
    let o_norm = bf16(24 * 64, 6)?;
    let dummy_lin = crate::weights::Int8Linear { w: 0, scale: 0, n: 0, k: 0 };
    let dummy_bf16 = crate::weights::Bf16Mat { w: 0, n: 0, k: 0 };
    let gdp = crate::weights::GdpWeights {
        wq: dummy_lin, wk: dummy_lin, wv: dummy_lin, wo: dummy_lin, wo_gate: dummy_lin,
        w_decay: dummy_bf16, w_beta: dummy_bf16,
        q_conv: q_conv_w.ptr(), k_conv: k_conv_w.ptr(), v_conv: v_conv_w.ptr(),
        a_log: a_log.ptr(), dt_bias: dt_bias.ptr(), o_norm: o_norm.ptr(),
    };
    gpu.zero_f32(scratch.p(lay.gdp_q), rows * 3072 / 2)?;
    gpu.zero_f32(scratch.p(lay.gdp_k), rows * 9216 / 2)?;
    gpu.zero_f32(scratch.p(lay.gdp_v), rows * 4608 / 2)?;
    gpu.zero_f32(scratch.p(lay.gdp_gate), rows * 1536 / 2)?;
    gpu.zero_f32(scratch.p(lay.gdp_decay), rows * 24)?;
    gpu.zero_f32(scratch.p(lay.gdp_beta), rows * 72)?;
    let gs = states.gdp_ptr(0);
    let sp = states.snap_ptr(0).unwrap();
    gpu.gdp_conv_qkv_tree(&scratch, &gdp, gs, sp, rows, parent_packed)?;
    gpu.gdp_delta_tree(
        scratch.p(lay.gdp_q_conv), scratch.p(lay.gdp_k_conv), scratch.p(lay.gdp_v_conv),
        scratch.p(lay.gdp_gate), scratch.p(lay.gdp_decay), scratch.p(lay.gdp_beta),
        gdp.a_log, gdp.dt_bias, gdp.o_norm, gs.s, sp.s, scratch.p(lay.gdp_z),
        rows, parent_packed,
    )?;
    states.restore_gdp_snapshot(&gpu, 4)?;

    // 2) DSA tree MQA (both count <= 128 and 128 < count < 2048), tree indexer, and KV compaction.
    let cp = states.kv_ptr(0);
    gpu.zero_f32(scratch.p(lay.dsa_q), rows * 4096 / 2)?;
    gpu.zero_f32(scratch.p(lay.dsa_qidx), rows * 512 / 2)?;
    gpu.zero_f32(scratch.p(lay.dsa_idx_wp), rows * 4 / 2)?;
    for pos0 in [16usize, 200usize] {
        gpu.dsa_mqa_tree_batched(
            scratch.p(lay.dsa_q), cp.k_q, cp.k_s, cp.v_q, cp.v_s,
            pos0, rows, mask_packed, 12, scratch.p(lay.dsa_attn), scratch.p(lay.dsa_partials_b),
        )?;
    }
    let pos0 = 2056usize;
    let total_keys = pos0 + rows;
    gpu.dsa_indexer_scores_tree(
        scratch.p(lay.dsa_qidx), scratch.p(lay.dsa_idx_wp), cp.idx,
        total_keys, pos0, rows, total_keys, mask_packed, scratch.p(lay.dsa_scores_b),
    )?;
    gpu.dsa_indexer_topk2048_batched(
        scratch.p(lay.dsa_scores_b), total_keys, pos0, rows, 2048, scratch.p(lay.dsa_topk_b),
    )?;
    let nodes_packed: u32 = (4 << 4) | (5 << 8);
    gpu.dsa_kv_compact_tree(cp, pos0, 3, nodes_packed)?;
    gpu.compute.synchronize()?;
    Ok(())
}
