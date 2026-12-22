use super::*;
use crate::forward::LogitsMode;
use crate::ops::EngineOps;
use crate::scratch::{DIM, HIDDEN, LATENT, TOPK, VOCAB};
use crate::spec::{spec_rollback_plan, stochastic_draft_gate, SpecTree, DRAFT_TAG};
use std::path::PathBuf;
use std::sync::Mutex;

pub(crate) static ENGINE_TEST_LOCK: Mutex<()> = Mutex::new(());

mod prefill;

#[test]
fn prewarm_preserves_streaming_reserve_before_mirroring() {
    assert_eq!(prewarm_capacity(9984, 1329, 9984, 8), (8655, 1329));
    assert_eq!(prewarm_capacity(9984, 1329, 9778, 8), (8655, 1123));
    assert_eq!(prewarm_capacity(768, 384, 753, 8), (384, 369));
    assert_eq!(prewarm_capacity(768, 384, 463, 8), (383, 0));
    assert_eq!(prewarm_capacity(1024, 384, 312, 8), (232, 0));
    assert_eq!(prewarm_capacity(1024, 384, 312, 16), (152, 0));
}

#[test]
fn mirrored_hot_eviction_requires_no_nvme_read() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let path = nemochonk_model::test_checkpoint_dir().join("experts.nchk");
    let mut store = ExpertStore::open(
        StoreConfig::new(path).with_slots([12, 1], [0, 0]).with_budgets(32 * MIB, 0),
    )?;
    let classes = std::array::from_fn(|l| store.ledger().class_of_layer(l) as u8);
    let layer = classes.iter().position(|&c| c == 0).unwrap();
    let mut hot = HotCache::new(&gpu, 10 * cache::RECORD_SIZES.iter().sum::<usize>(), &classes, cache::RECORD_SIZES, 1, false)?;
    let ranked: Vec<_> = (0..12).map(|e| (layer, e)).collect();
    assert_eq!(prewarm_class(&gpu, &mut store, &mut hot, None, &ranked, 8)?, (12, 10));
    hot.begin_decode_block();
    hot.seed_lfu(layer, 10, 12);
    let slot = hot.try_admit(layer, 10, true).expect("must replace a hot expert");
    assert_eq!(hot.get(layer, 10), Some(slot));
    let victim = (0..10).find(|&e| hot.get(layer, e).is_none()).unwrap();
    assert!(matches!(store.state(layer, victim), ExpertState::Ram(_)));
    let rep = store.submit_prefetch(layer, &[victim as u32])?;
    assert_eq!((rep.skipped_resident, rep.nvme_submitted, store.pending_nvme()), (1, 0, 0));
    Ok(())
}

#[test]
fn partial_mirrors_protect_only_the_sole_copies() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let path = nemochonk_model::test_checkpoint_dir().join("experts.nchk");
    let mut store = ExpertStore::open(
        StoreConfig::new(path).with_slots([12, 1], [0, 0]).with_budgets(32 * MIB, 0),
    )?;
    let classes = std::array::from_fn(|l| store.ledger().class_of_layer(l) as u8);
    let layer = classes.iter().position(|&c| c == 0).unwrap();
    let budget = 14 * cache::RECORD_SIZE_ABSVQ + 10 * cache::RECORD_SIZE_MXFP4;
    let mut hot = HotCache::new(&gpu, budget, &classes, cache::RECORD_SIZES, 1, false)?;
    // Two prewarm batches, two non-hot records and ten mirrored records.
    let ranked: Vec<_> = (0..16).map(|e| (layer, e)).collect();
    let profile = HotProfile {
        scores: vec![100.0; hot_profile::PROFILE_N],
        path: PathBuf::new(),
    };
    let counts = prewarm_class(&gpu, &mut store, &mut hot, Some(&profile), &ranked, 1)?;
    assert_eq!(counts, (12, 14));
    for e in 0..16 {
        assert_eq!(hot.is_protected(layer, e), e < 4);
        assert_eq!(matches!(store.state(layer, e), ExpertState::Ram(_)), e >= 4);
    }
    hot.begin_decode_block();
    for _ in 0..2 {
        hot.bump_lfu(layer, 14);
        assert!(hot.try_admit(layer, 14, true).is_none());
        hot.begin_decode_block();
    }
    hot.bump_lfu(layer, 14);
    assert!(hot.try_admit(layer, 14, true).is_some());
    for e in 0..16 {
        assert!(hot.get(layer, e).is_some() || matches!(store.state(layer, e), ExpertState::Ram(_)));
    }
    Ok(())
}

#[test]
fn greedy_verify_matches_sequential_argmax() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let n = 32768;
    let mut host = vec![0u8; 4 * n * 4];
    let logits = cuda::DeviceBuf::alloc(host.len())?;
    let out = cuda::DeviceBuf::alloc(8)?;
    for (row, id) in [10, 45, 222, 1025].into_iter().enumerate() {
        for col in [id, n - 1] {
            let i = 4 * (row * n + col);
            host[i..i+4].copy_from_slice(&3.0f32.to_ne_bytes());
        }
    }
    logits.copy_from_host(&host)?;
    let mut best = [0; 4];
    let mut result = [0; 8];
    for (row, token) in best.iter_mut().enumerate() {
        gpu.argmax_f32(logits.ptr() + (row * n * 4) as u64, n, out.ptr(), 0)?;
        gpu.compute.synchronize()?;
        out.copy_to_host(&mut result)?;
        *token = u32::from_ne_bytes(result[..4].try_into()?);
    }
    assert_eq!(best, [10, 45, 222, 1025]);
    for k in 0..=3 {
        for accepted in 0..=k {
            let mut drafts = best;
            drafts[accepted] += 1;
            gpu.greedy_verify(logits.ptr(), n, &drafts[..k], out.ptr())?;
            gpu.compute.synchronize()?;
            out.copy_to_host(&mut result)?;
            assert_eq!(&result[..4], &(accepted as i32).to_ne_bytes());
            assert_eq!(&result[4..], &best[accepted].to_ne_bytes());
        }
    }
    Ok(())
}

#[test]
fn large_indexer_tiles_select_each_causal_self_and_bound_mqa_scratch() {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new().unwrap();
    let scratch = Scratch::alloc(512, 87244, 1).unwrap();
    let lay = scratch.layout;
    let cache = cuda::DeviceBuf::alloc(87244 * 132).unwrap();
    gpu.zero_f32(cache.ptr(), cache.len() / 4).unwrap();
    for (off, width) in [(lay.dsa_qidx, 512), (lay.dsa_idx_wp, 4), (lay.dsa_q, 4096)] {
        gpu.zero_f32(scratch.p(off), 512 * width / 2).unwrap();
    }
    assert_eq!(scratch.indexer_batch(16, 32768), 16);
    assert_eq!(scratch.indexer_batch(512, 600_000), 16);
    for (keys, expected) in [(32768, 512), (87244, 208)] {
        let n = scratch.indexer_batch(512, keys);
        assert_eq!(n, expected);
        let base = keys - n;
        let scores = scratch.p(lay.pf_stage);
        let topk = scratch.p(lay.moe_h_rot);
        gpu.dsa_indexer_scores_batched(
            scratch.p(lay.dsa_qidx), scratch.p(lay.dsa_idx_wp), cache.ptr(),
            keys, base, n, keys, scores,
        ).unwrap();
        gpu.dsa_indexer_topk2048_batched(scores, keys, base, n, 2048, topk).unwrap();
        let mut indices = vec![0u8; n * 2048 * 4];
        gpu.d2h(&mut indices, topk, &gpu.compute).unwrap();
        // All cache bytes are zero. Reuse the same backing for K, V and
        // scales, and check the last wave against a poisoned output.
        let q = scratch.p(lay.dsa_q);
        let out = scratch.p(lay.dsa_attn);
        let mut result = vec![0xff; 16 * 4096 * 2];
        gpu.h2d(out, &result, &gpu.compute).unwrap();
        let p = cache.ptr();
        gpu.dsa_mqa_attn_nvfp4_batched(
            q, p, p, p, p, topk + ((n - 16) * 2048 * 4) as u64, keys - 16,
            16, 12, out, scratch.p(lay.dsa_partials_b),
        ).unwrap();
        gpu.d2h(&mut result, out, &gpu.compute).unwrap();
        gpu.compute.synchronize().unwrap();
        assert!(result.iter().all(|&b| b == 0));
        for (i, row) in indices.chunks_exact(2048 * 4).enumerate() {
            let max = row.chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize).max();
            assert_eq!(max, Some(base + i));
        }
    }
}

#[test]
fn router_select_from_logits_matches_rank_order_and_weights() {
    let gpu = Gpu::new().unwrap();
    let upload = |v: &[f32]| {
        let d = cuda::DeviceBuf::alloc(v.len() * 4).unwrap();
        d.copy_from_host(unsafe {
            std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v))
        }).unwrap();
        d
    };
    let read = |d: &cuda::DeviceBuf| {
        let mut data = vec![0; d.len()];
        d.copy_to_host(&mut data).unwrap();
        data.chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).collect::<Vec<_>>()
    };
    let bias: Vec<_> = (0..512).map(|i| (i % 11) as f32 * 0.125 - 1.0).collect();
    let bd = upload(&bias);
    let full_mask_bytes = vec![0xffu8; 28 * 16 * 4];
    let masks_d = cuda::DeviceBuf::alloc(full_mask_bytes.len()).unwrap();
    masks_d.copy_from_host(&full_mask_bytes).unwrap();
    for m in [1, 4, 256, 512] {
        let logits: Vec<_> = (0..m * 512).map(|i| match i / 512 {
            0 => 0.0,
            1 => -1000.0,
            2 => if i % 32 == 27 { 8.0 } else { -8.0 },
            _ => ((i * 37 + i / 512) % 53) as f32 * 0.25 - 6.5,
        }).collect();
        let ld = upload(&logits);
        let ids = cuda::DeviceBuf::alloc(m * 10 * 4).unwrap();
        let weights = cuda::DeviceBuf::alloc(m * 10 * 4).unwrap();
        for biased in [false, true] {
            let counts = upload(&[0.0; 1024]);
            gpu.router_select_from_logits(
                ld.ptr(), if biased { bd.ptr() } else { 0 }, masks_d.ptr(),
                ids.ptr(), weights.ptr(), counts.ptr(), m, 1, 3.16,
            ).unwrap();
            gpu.compute.synchronize().unwrap();
            let (ids, weights) = (read(&ids), read(&weights));
            let mut expected_counts = vec![0; 1024];
            for (r, row) in logits.chunks_exact(512).enumerate() {
                let sig: Vec<_> = row.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
                let key = |i: usize| sig[i] + if biased { bias[i] } else { 0.0 };
                let mut order: Vec<usize> = (0..512).collect();
                order.sort_by(|&i, &j| key(j).total_cmp(&key(i)).then(i.cmp(&j)));
                let sum: f32 = order[..10].iter().map(|&i| sig[i]).sum();
                for (rank, &i) in order[..10].iter().enumerate() {
                    let j = r * 10 + rank;
                    assert_eq!(ids[j], i as u32, "row={r} rank={rank} biased={biased}");
                    let w = if sum == 0.0 { 0.0 } else { 3.16 * sig[i] / sum };
                    assert!((f32::from_bits(weights[j]) - w).abs() < 1e-6);
                    expected_counts[512 + i] += 1;
                }
            }
            assert_eq!(read(&counts), expected_counts);
        }
    }
}

#[test]
fn router_select_mask_pruned_experts_and_renormalizes_weights() {
    let gpu = Gpu::new().unwrap();
    let upload = |v: &[f32]| {
        let d = cuda::DeviceBuf::alloc(v.len() * 4).unwrap();
        d.copy_from_host(unsafe {
            std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v))
        }).unwrap();
        d
    };
    let read = |d: &cuda::DeviceBuf| {
        let mut data = vec![0; d.len()];
        d.copy_to_host(&mut data).unwrap();
        data.chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).collect::<Vec<_>>()
    };
    let read_f32 = |d: &cuda::DeviceBuf| {
        let mut data = vec![0; d.len()];
        d.copy_to_host(&mut data).unwrap();
        data.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect::<Vec<_>>()
    };
    let kept = [0usize, 5, 51, 63, 64, 100, 200, 255, 300, 400, 500, 511];
    let layer = 3usize;
    let mut words = vec![0xffff_ffffu32; 28 * 16];
    for j in 0..16 {
        words[layer * 16 + j] = 0;
    }
    for &e in &kept {
        words[layer * 16 + (e >> 5)] |= 1u32 << (e & 31);
    }
    let mut mask_bytes = Vec::with_capacity(words.len() * 4);
    for w in &words {
        mask_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let masks = cuda::DeviceBuf::alloc(mask_bytes.len()).unwrap();
    masks.copy_from_host(&mask_bytes).unwrap();

    let bias: Vec<f32> = (0..512).map(|i| (i % 9) as f32 * 0.1 - 0.4).collect();
    let bd = upload(&bias);
    let m = 2usize;
    // Pruned experts get huge logits; they must never be selected.
    let logits: Vec<f32> = (0..m * 512)
        .map(|i| {
            let e = i % 512;
            let r = i / 512;
            if kept.contains(&e) {
                ((e * 7 + r * 13) % 17) as f32 * 0.5 - 4.0
            } else {
                20.0 + e as f32 * 0.001
            }
        })
        .collect();
    let ld = upload(&logits);
    let ids = cuda::DeviceBuf::alloc(m * 10 * 4).unwrap();
    let weights = cuda::DeviceBuf::alloc(m * 10 * 4).unwrap();
    gpu.router_select_from_logits(
        ld.ptr(),
        bd.ptr(),
        masks.ptr(),
        ids.ptr(),
        weights.ptr(),
        0,
        m,
        layer as i32,
        3.16,
    )
    .unwrap();
    gpu.compute.synchronize().unwrap();
    let (got_ids, got_w) = (read(&ids), read_f32(&weights));
    for r in 0..m {
        let sig: Vec<f32> = logits[r * 512..(r + 1) * 512]
            .iter()
            .map(|&x| 1.0 / (1.0 + (-x).exp()))
            .collect();
        let key = |i: usize| sig[i] + bias[i];
        let mut order: Vec<usize> = kept.to_vec();
        order.sort_by(|&i, &j| key(j).total_cmp(&key(i)).then(i.cmp(&j)));
        let sum: f32 = order[..10].iter().map(|&i| sig[i]).sum();
        let mut wsum = 0f32;
        for (rank, &i) in order[..10].iter().enumerate() {
            let j = r * 10 + rank;
            assert_eq!(got_ids[j], i as u32, "row={r} rank={rank}");
            assert!(kept.contains(&(got_ids[j] as usize)), "pruned expert selected");
            let w = 3.16 * sig[i] / sum;
            assert!((got_w[j] - w).abs() < 1e-6);
            wsum += got_w[j];
        }
        assert!((wsum - 3.16).abs() < 1e-4, "weights must renormalize to 3.16, got {wsum}");
    }
    // MTP (layer < 0) ignores the mask: pruned huge-logit experts are selectable.
    gpu.router_select_from_logits(
        ld.ptr(), bd.ptr(), masks.ptr(), ids.ptr(), weights.ptr(), 0, m, -1, 3.16,
    )
    .unwrap();
    gpu.compute.synchronize().unwrap();
    let mtp_ids = read(&ids);
    for r in 0..m {
        let sig: Vec<f32> = logits[r * 512..(r + 1) * 512]
            .iter()
            .map(|&x| 1.0 / (1.0 + (-x).exp()))
            .collect();
        let key = |i: usize| sig[i] + bias[i];
        let mut order: Vec<usize> = (0..512).collect();
        order.sort_by(|&i, &j| key(j).total_cmp(&key(i)).then(i.cmp(&j)));
        for rank in 0..10 {
            assert_eq!(mtp_ids[r * 10 + rank], order[rank] as u32, "MTP row={r} rank={rank}");
        }
        assert!(order[..10].iter().any(|e| !kept.contains(e)));
    }
}

#[test]
fn reap_saliency_accum_matches_cpu_l2_sum() {
    let gpu = Gpu::new().unwrap();
    let num_slots = 24usize;
    let dim = 64usize;
    let layer = 5usize;
    let z: Vec<f32> = (0..num_slots * dim)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.03)
        .collect();
    let ids: Vec<i32> = (0..num_slots)
        .map(|s| [7i32, 7, 13, 511, 0, 100, 7, 255][s % 8])
        .collect();
    let zd = cuda::DeviceBuf::alloc(z.len() * 4).unwrap();
    zd.copy_from_host(unsafe {
        std::slice::from_raw_parts(z.as_ptr().cast::<u8>(), z.len() * 4)
    })
    .unwrap();
    let idd = cuda::DeviceBuf::alloc(ids.len() * 4).unwrap();
    idd.copy_from_host(unsafe {
        std::slice::from_raw_parts(ids.as_ptr().cast::<u8>(), ids.len() * 4)
    })
    .unwrap();
    let zero = vec![0u8; 28 * 512 * 4];
    let sal = cuda::DeviceBuf::alloc(zero.len()).unwrap();
    sal.copy_from_host(&zero).unwrap();
    gpu.reap_saliency_accum(
        zd.ptr(),
        idd.ptr(),
        num_slots,
        layer as i32,
        sal.ptr(),
        dim,
    )
    .unwrap();
    gpu.compute.synchronize().unwrap();
    let mut got_bytes = vec![0u8; 28 * 512 * 4];
    sal.copy_to_host(&mut got_bytes).unwrap();
    let got: Vec<f32> = got_bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let mut expected = vec![0f32; 28 * 512];
    for s in 0..num_slots {
        let norm = z[s * dim..(s + 1) * dim]
            .iter()
            .map(|&v| v * v)
            .sum::<f32>()
            .sqrt();
        expected[layer * 512 + ids[s] as usize] += norm;
    }
    for i in 0..28 * 512 {
        let tol = 1e-4 * (1.0 + expected[i].abs());
        assert!(
            (got[i] - expected[i]).abs() <= tol,
            "saliency[{i}] got {} expected {}",
            got[i],
            expected[i]
        );
    }
}

#[test]
fn combine_slots_kernel_matches_fixed_rank_cpu() {
    let gpu = Gpu::new().expect("gpu");
    let rows = 3usize;
    let dim = 64usize;
    let topk = TOPK;
    let mut slots = vec![0f32; rows * topk * dim];
    for r in 0..rows {
        for k in 0..topk {
            for d in 0..dim {
                slots[(r * topk + k) * dim + d] =
                    (r as f32 + 1.0) * (k as f32 + 0.5) - (d as f32) * 0.01;
            }
        }
    }
    let slots_dev = cuda::DeviceBuf::alloc(slots.len() * 4).unwrap();
    slots_dev.copy_from_host(unsafe {
        std::slice::from_raw_parts(slots.as_ptr() as *const u8, slots.len() * 4)
    }).unwrap();
    let out_dev = cuda::DeviceBuf::alloc(rows * dim * 4).unwrap();
    gpu.combine_slots(
        slots_dev.ptr() as u64,
        out_dev.ptr(),
        rows,
        dim,
        topk,
    )
    .unwrap();
    gpu.compute.synchronize().unwrap();
    let mut out_bytes = vec![0u8; rows * dim * 4];
    out_dev.copy_to_host(&mut out_bytes).unwrap();
    let got: Vec<f32> = out_bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    for r in 0..rows {
        for d in 0..dim {
            let mut acc = 0f32;
            for rank in 0..topk {
                acc += slots[(r * topk + rank) * dim + d];
            }
            assert!((got[r * dim + d] - acc).abs() < 1e-6);
        }
    }
    // Multi-chunk prefill Q39.24 combine must match the exact int64 sum.
    let q39_dev = cuda::DeviceBuf::alloc(rows * dim * 4).unwrap();
    gpu.combine_slots_q39(
        slots_dev.ptr() as u64,
        q39_dev.ptr(),
        rows,
        dim,
        topk,
    )
    .unwrap();
    gpu.compute.synchronize().unwrap();
    let mut q39_bytes = vec![0u8; rows * dim * 4];
    q39_dev.copy_to_host(&mut q39_bytes).unwrap();
    let q39: Vec<f32> = q39_bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    for r in 0..rows {
        for d in 0..dim {
            let mut acc = 0i64;
            for rank in 0..topk {
                let v = slots[(r * topk + rank) * dim + d];
                acc += (v * 16777216.0f32).round() as i64;
            }
            let expect = (acc as f32) * (1.0f32 / 16777216.0f32);
            assert_eq!(
                q39[r * dim + d].to_bits(),
                expect.to_bits(),
                "combine_slots_q39 mismatch r={r} d={d}"
            );
        }
    }
}

#[test]
fn stochastic_adaptive_mtp_preserves_binary_target() {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new().unwrap();
    let alloc = |bytes| cuda::DeviceBuf::alloc(bytes).unwrap();
    let logits = alloc(8);
    let target = alloc(16);
    target.copy_from_host(&[0; 16]).unwrap();
    let probs = alloc(8);
    let workspace = alloc(8);
    let result = alloc(8);
    let read = || {
        gpu.compute.synchronize().unwrap();
        let mut bytes = [0; 8];
        result.copy_to_host(&mut bytes).unwrap();
        (u32::from_le_bytes(bytes[..4].try_into().unwrap()),
         u32::from_le_bytes(bytes[4..].try_into().unwrap()))
    };

    // q=(0.8, 0.2), p=(0.5, 0.5). Dropping only the less likely
    // draw and switching to p would make token zero occur 60% of the time.
    let run = |counter| {
        gpu.sample_draft_with_peak(
            logits.ptr(), probs.ptr(), 2, 1.0, 0.95, 42 ^ DRAFT_TAG, counter, result.ptr(),
        ).unwrap();
        let (draft, bits) = read();
        let peak = f32::from_bits(bits);
        assert!((peak - 0.8).abs() < 1e-5);
        assert_eq!(stochastic_draft_gate(peak, 8 * GIB), (true, false));
        gpu.spec_verify(target.ptr(), probs.ptr(), draft, 0, 0, 1, 2, 2, 0, 1.0, 0.95,
                        42, counter, workspace.ptr(), result.ptr()).unwrap();
        let (accepted, correction) = read();
        (draft, if accepted == 1 { draft } else { correction })
    };
    assert_eq!(stochastic_draft_gate(0.5, 8 * GIB), (false, false));
    assert_eq!(stochastic_draft_gate(1.0, 8 * GIB), (true, true));
    let mut weights = [0; 8];
    weights[..4].copy_from_slice(&4.0f32.ln().to_le_bytes());
    logits.copy_from_host(&weights).unwrap();
    let draws: Vec<_> = (1..=2048).map(run).collect();
    assert!(draws.iter().take(16).copied().eq((1..=16).map(run)));
    let draft_zeros = draws.iter().filter(|d| d.0 == 0).count();
    let output_zeros = draws.iter().filter(|d| d.1 == 0).count();
    assert!((1540..1740).contains(&draft_zeros), "{draft_zeros}");
    assert!((924..1124).contains(&output_zeros), "{output_zeros}");
}

#[test]
fn indexed_head_matches_noncontiguous_full_rows() {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new().unwrap();
    let upload = |data: &[u8]| {
        let buf = cuda::DeviceBuf::alloc(data.len()).unwrap();
        buf.copy_from_host(data).unwrap();
        buf
    };
    let w = upload(&(0..17 * DIM).map(|i| ((i * 13) % 251) as u8).collect::<Vec<_>>());
    let scales = upload(&(1..=17).flat_map(|i| (i as f32).to_le_bytes()).collect::<Vec<_>>());
    let x = upload(&[0u8, 0x3f].repeat(DIM));
    let ids = [0u32, 3, 4, 6, 9, 10, 12, 13, 16];
    let map = upload(&ids.map(u32::to_le_bytes).concat());
    let full = cuda::DeviceBuf::alloc(17 * 4).unwrap();
    let short = cuda::DeviceBuf::alloc(ids.len() * 4).unwrap();
    gpu.int8_linear(w.ptr(), scales.ptr(), x.ptr(), full.ptr(), 1, 17, DIM, true).unwrap();
    gpu.indexed_head(w.ptr(), scales.ptr(), x.ptr(), short.ptr(), ids.len(), map.ptr()).unwrap();
    gpu.compute.synchronize().unwrap();
    let mut expected = [0; 17 * 4];
    let mut actual = [0; 9 * 4];
    full.copy_to_host(&mut expected).unwrap();
    short.copy_to_host(&mut actual).unwrap();
    for (value, id) in actual.chunks_exact(4).zip(ids) {
        let offset = id as usize * 4;
        assert_eq!(value, &expected[offset..offset + 4]);
    }
}

#[test]
fn shortlisted_mtp_preserves_target_inside_and_outside_support() {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new().unwrap();
    let alloc = |bytes| cuda::DeviceBuf::alloc(bytes).unwrap();
    // The first proposal is certain. The second uses compact row one,
    // q=(0, .8, 0, .2), against a uniform four-token target.
    let target = alloc(48);
    let mut rows = [0u8; 48];
    rows[4..8].copy_from_slice(&100f32.to_le_bytes());
    target.copy_from_host(&rows).unwrap();
    let reverse = alloc(16);
    reverse.copy_from_host(&[-1i32, 0, -1, 1].map(i32::to_le_bytes).concat()).unwrap();
    let logits = alloc(8);
    logits.copy_from_host(&[4f32.ln(), 0.].map(f32::to_le_bytes).concat()).unwrap();
    let probs = alloc(16);
    probs.copy_from_host(&[1f32, 0., 0., 0.].map(f32::to_le_bytes).concat()).unwrap();
    let workspace = alloc(16);
    let result = alloc(8);
    let read = || {
        gpu.compute.synchronize().unwrap();
        let mut bytes = [0; 8];
        result.copy_to_host(&mut bytes).unwrap();
        (u32::from_le_bytes(bytes[..4].try_into().unwrap()),
         u32::from_le_bytes(bytes[4..].try_into().unwrap()))
    };
    let mut counts = [0; 4];
    for counter in 1..=2048 {
        gpu.sample_draft_with_peak(logits.ptr(), probs.ptr() + 8, 2, 1., 1.,
            42 ^ DRAFT_TAG, counter, result.ptr()).unwrap();
        let draft = [1, 3][read().0 as usize];
        gpu.spec_verify(target.ptr(), probs.ptr(), 1, draft, 0, 2, 4, 2, reverse.ptr(),
            1., 1., 42, counter, workspace.ptr(), result.ptr()).unwrap();
        let (accepted, correction) = read();
        assert!(accepted == 1 || accepted == 2);
        let token = if accepted == 2 { draft } else { correction };
        counts[token as usize] += 1;
    }
    for count in counts {
        assert!((425..600).contains(&count), "{counts:?}");
    }
}

#[test]
fn stochastic_mtp_rollback_plan_r0_to_r3() {
    let drafts = [101u32, 202, 303];
    for r in 0..=3usize {
        let (next_pos, catch) = spec_rollback_plan(500, r, &drafts, 999);
        assert_eq!(next_pos, 500 + r + 1);
        assert_eq!(catch.len(), r + 1);
        assert_eq!(&catch[..r], &drafts[..r]);
        assert_eq!(*catch.last().unwrap(), 999);
    }
}

#[test]
fn moe_scatter_add_slots_kernel_matches_cpu() {
    let gpu = Gpu::new().expect("gpu");
    let num_slots = 37usize;
    let tokens = 5usize;
    let dim = 768usize;
    let z: Vec<f32> = (0..num_slots * dim)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013)
        .collect();
    let tok_ids: Vec<i32> = (0..num_slots)
        .map(|s| ((s * 7 + s / 3) % tokens) as i32)
        .collect();
    let init: Vec<f32> = (0..tokens * dim)
        .map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.01)
        .collect();
    let zd = cuda::DeviceBuf::alloc(z.len() * 4).unwrap();
    zd.copy_from_host(unsafe {
        std::slice::from_raw_parts(z.as_ptr().cast::<u8>(), z.len() * 4)
    })
    .unwrap();
    let td = cuda::DeviceBuf::alloc(tok_ids.len() * 4).unwrap();
    td.copy_from_host(unsafe {
        std::slice::from_raw_parts(tok_ids.as_ptr().cast::<u8>(), tok_ids.len() * 4)
    })
    .unwrap();
    let acc = cuda::DeviceBuf::alloc(init.len() * 4).unwrap();
    acc.copy_from_host(unsafe {
        std::slice::from_raw_parts(init.as_ptr().cast::<u8>(), init.len() * 4)
    })
    .unwrap();
    gpu.scatter_add_slots(zd.ptr(), td.ptr(), num_slots, acc.ptr(), dim)
        .unwrap();
    gpu.compute.synchronize().unwrap();
    let mut got_bytes = vec![0u8; init.len() * 4];
    acc.copy_to_host(&mut got_bytes).unwrap();
    let got: Vec<f32> = got_bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let mut expected = init.clone();
    for s in 0..num_slots {
        let t = tok_ids[s] as usize;
        for j in 0..dim {
            expected[t * dim + j] += z[s * dim + j];
        }
    }
    let mut max_err = 0f32;
    for i in 0..expected.len() {
        max_err = max_err.max((got[i] - expected[i]).abs());
    }
    assert!(max_err < 2e-5, "scatter-add max abs error {max_err}");
}

fn upload<T: Copy>(data: &[T]) -> EResult<cuda::DeviceBuf> {
    let bytes = std::mem::size_of_val(data);
    let d = cuda::DeviceBuf::alloc(bytes)?;
    d.copy_from_host(unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), bytes) })?;
    Ok(d)
}

#[test]
fn bulk_router_matches_single_warps_in_mapped_memory() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let m = 79;
    let logits = upload(&(0..m * 512).map(|i| {
        if i / 512 == 0 { -1000. } else { (i % 37) as f32 * 0.25 - 6.5 }
    }).collect::<Vec<_>>())?;
    let bias = upload(&(0..512).map(|i| -((i % 7) as f32) / 8.).collect::<Vec<_>>())?;
    let masks = upload(&[0x3faaa555u32; 16])?;
    let run = |bulk: bool| -> EResult<(Vec<u8>, Vec<u8>)> {
        let out = cuda::PinnedBuf::alloc(m * 80)?;
        let ptr = out.device_mapped_ptr().unwrap().ptr;
        let counts = upload(&[0u32; 512])?;
        let batch = if bulk { m } else { 1 };
        for row in (0..m).step_by(batch) {
            let ids = ptr + (row * 40) as u64;
            gpu.router_select_from_logits(
                logits.ptr() + (row * 512 * 4) as u64, bias.ptr(), masks.ptr(),
                ids, ids + (m * 40) as u64, counts.ptr(), batch, 0, 3.16,
            )?;
        }
        gpu.compute.synchronize()?;
        let mut hits = vec![0; counts.len()];
        counts.copy_to_host(&mut hits)?;
        Ok((out.as_slice().to_vec(), hits))
    };
    assert!(run(true)? == run(false)?);
    Ok(())
}

#[test]
fn bulk_mqa_matches_causal_waves_bitwise() -> EResult<()> {
    use nemochonk_model::codebooks::{f32_to_bf16_bits, f32_to_f16_bits};
    use crate::scratch::{DSA_BATCH, MQA_BATCH};
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let m = MQA_BATCH;
    let scratch = Scratch::alloc(512, 4096, 1)?;
    let lay = scratch.layout;
    assert_eq!(scratch.mqa_batch(), m);
    assert!(m * 16 * 12 * 260 * 4 <= lay.indexer_bytes);
    let q = upload(&(0..m * 4096).map(|j| {
        f32_to_bf16_bits(((j * 811 % 997) as f32 - 498.) / 450.)
    }).collect::<Vec<_>>())?;
    let kv = upload(&(0..4096 * 128 * 2).map(|j| ((j * 31 + j / 7) % 256) as u8).collect::<Vec<_>>())?;
    let scales = upload(&(0..4096 * 16 * 2).map(|j| {
        f32_to_f16_bits(0.1 + (j % 19) as f32 * 0.01)
    }).collect::<Vec<_>>())?;
    let (kq, vq) = (kv.ptr(), kv.ptr() + 4096 * 128);
    let (ks, vs) = (scales.ptr(), scales.ptr() + 4096 * 16 * 2);
    let partials = scratch.p(lay.dense_h);
    let out = scratch.p(lay.dsa_attn);
    for pos in [0, 2019, 2048, 4000] {
        let ids = upload(&(0..m * 2048).map(|i| {
            let t = pos + i / 2048;
            if t < 2048 { -1 } else { (t - i % 2048 * t / 2048) as i32 }
        }).collect::<Vec<_>>())?;
        let run = |bulk: bool| -> EResult<Vec<u8>> {
            if bulk && pos >= 2048 {
                gpu.dsa_mqa_top2048(q.ptr(), kq, ks, vq, vs, ids.ptr(), m, out, partials, false)?;
            } else {
                let n = if bulk { m } else { DSA_BATCH };
                for i in (0..m).step_by(n) {
                    let off = (i * 4096 * 2) as u64;
                    gpu.dsa_mqa_attn_nvfp4_batched(
                        q.ptr() + off, kq, ks, vq, vs, ids.ptr() + off,
                        pos + i, n, 12, out + off, partials,
                    )?;
                }
            }
            let mut bytes = vec![0; m * 4096 * 2];
            gpu.d2h(&mut bytes, out, &gpu.compute)?;
            gpu.compute.synchronize()?;
            Ok(bytes)
        };
        let reference = run(false)?;
        assert!(reference.iter().any(|&v| v != 0));
        gpu.zero_f32(out, reference.len() / 4)?;
        assert!(run(true)? == reference, "position={pos}");
    }
    Ok(())
}

#[test]
fn ffn_relu2_matches_separate_bf16_rounding() -> EResult<()> {
    use crate::weights::Int8Linear;
    use nemochonk_model::codebooks::f32_to_bf16_bits;

    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let x = upload(&(0..128 * DIM).map(|i| {
        f32_to_bf16_bits(((i * 1337 + i / 37) % 509) as f32 / 119. - 2.)
    }).collect::<Vec<_>>())?;
    let q = cuda::DeviceBuf::alloc(128 * DIM)?;
    let scale = cuda::DeviceBuf::alloc(DIM * 4)?;
    gpu.quantize_bf16_to_int8_g128(x.ptr(), q.ptr(), scale.ptr(), 128, DIM)?;
    for n in [4096, 12288] {
        let weights = upload(&(0..n * DIM).map(|i| (((i * 101) ^ (i >> 9)) >> 3) as i8).collect::<Vec<_>>())?;
        let sw = upload(&(0..n).map(|i| match i % 11 {
            0 => 0., 1 => 0.5, 2 => 1e-8,
            _ => (i % 239 + 1) as f32 / 65536.,
        }).collect::<Vec<_>>())?;
        let w = Int8Linear { w: weights.ptr(), scale: sw.ptr(), n, k: DIM };
        for (m, verify) in [(1, false), (2, false), (3, false),
                            (1, true), (2, true), (3, true), (4, true), (128, false)] {
            let expected = cuda::DeviceBuf::alloc(m * n * 2)?;
            let actual = cuda::DeviceBuf::alloc(expected.len())?;
            if m > 4 {
                gpu.int8_gemm_imma_g128(w.w, w.scale, q.ptr(), scale.ptr(), expected.ptr(), m, n, DIM, false)?;
                gpu.ffn_imma(w, q.ptr(), scale.ptr(), actual.ptr(), m)?;
            } else {
                if verify {
                    gpu.verify_linear(w.w, w.scale, x.ptr(), expected.ptr(), m, n)?;
                } else {
                    gpu.int8_linear(w.w, w.scale, x.ptr(), expected.ptr(), m, n, DIM, false)?;
                }
                gpu.ffn_decode(w, x.ptr(), actual.ptr(), m, verify)?;
            }
            gpu.clamped_relu2_inplace(expected.ptr(), m * n)?;
            gpu.compute.synchronize()?;
            let mut a = vec![0; expected.len()];
            let mut b = vec![0; actual.len()];
            expected.copy_to_host(&mut a)?;
            actual.copy_to_host(&mut b)?;
            assert!(a.iter().any(|&v| v != 0));
            let first = a.iter().zip(&b).position(|(a, b)| a != b);
            assert_eq!(first, None, "first differing byte: M={m}, N={n}, split_k={verify}");
        }
    }
    Ok(())
}

#[test]
fn moe_routed_and_mtp_match_cpu_reference() -> EResult<()> {
    use crate::ops::{DecodeRoutes, DECODE_ROWS};
    use nemochonk_model::codebooks::{
        bf16_to_f32, clamped_relu2, dequant_absvq4d256, dequant_absvq8d16, dequant_absvq8d256,
        dequant_mxfp4, f32_to_bf16_bits,
    };
    use nemochonk_model::config::ExpertFormat;
    use nemochonk_model::safetensors::Checkpoint;

    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let ckpt = Checkpoint::open(nemochonk_model::test_checkpoint_dir())?;
    let inputs: Vec<_> = (0..DECODE_ROWS * LATENT)
        .map(|i| f32_to_bf16_bits(((31 * i % 151) as f32 - 75.) / 128.))
        .collect();
    let inputs_f32: Vec<f32> = inputs.iter().map(|&b| bf16_to_f32(b)).collect();
    let z = upload(&inputs)?;
    let rotated = cuda::DeviceBuf::alloc(inputs.len() * 4)?;
    gpu.fwht_256_vec(z.ptr(), rotated.ptr(), DECODE_ROWS, LATENT)?;

    for (prefix, w1_fmt, mtp) in [
        ("layers.5.experts", ExpertFormat::AbsVq4d256, false),
        ("layers.23.experts", ExpertFormat::Mxfp4, false),
        ("mtp_layers.0.experts", ExpertFormat::AbsVq8d256, true),
    ] {
        let mx = w1_fmt == ExpertFormat::Mxfp4;
        let parts = ["w1.weight", "w1.scale", "w2.weight", "w2.scale"]
            .map(|name| ckpt.tensor(&format!("{prefix}.{name}")).unwrap().data);
        let sizes = parts.map(|p| p.len() / 512);
        let wo = sizes[0] + sizes[1];
        let so = wo + sizes[2];
        let stride = so + sizes[3];
        if mtp {
            assert_eq!(stride, weights::MTP_RECORD_SIZE);
        }
        let mut records = Vec::with_capacity(stride * 11);
        for expert in 0..11 {
            for (part, len) in parts.iter().zip(sizes) {
                records.extend_from_slice(&part[expert * len..(expert + 1) * len]);
            }
        }
        // Precompute CPU reference outputs for the 11 experts on rows 0..DECODE_ROWS.
        let mut ref_y = vec![0f32; 11 * DECODE_ROWS * LATENT];
        let w1_row_w = sizes[0] / HIDDEN;
        let w1_row_s = sizes[1] / HIDDEN;
        let w2_row_w = sizes[2] / LATENT;
        let w2_row_s = sizes[3] / LATENT;
        let mut row_w1 = vec![0f32; LATENT];
        let mut row_w2 = vec![0f32; HIDDEN];
        let mut h_buf = vec![0f32; DECODE_ROWS * HIDDEN];
        for e in 0..11 {
            let rec = &records[e * stride..(e + 1) * stride];
            let w1_w = &rec[..sizes[0]];
            let w1_s = &rec[sizes[0]..wo];
            let w2_w = &rec[wo..so];
            let w2_s = &rec[so..stride];
            for r in 0..HIDDEN {
                let p = &w1_w[r * w1_row_w..(r + 1) * w1_row_w];
                let s = &w1_s[r * w1_row_s..(r + 1) * w1_row_s];
                match w1_fmt {
                    ExpertFormat::AbsVq4d256 => dequant_absvq4d256(p, s, 8, &mut row_w1)?,
                    ExpertFormat::Mxfp4 => dequant_mxfp4(p, s, &mut row_w1)?,
                    ExpertFormat::AbsVq8d256 => dequant_absvq8d256(p, s, 8, &mut row_w1)?,
                    other => unreachable!("{other:?}"),
                }
                for t in 0..DECODE_ROWS {
                    let x = &inputs_f32[t * LATENT..(t + 1) * LATENT];
                    let dot: f32 = row_w1.iter().zip(x).map(|(&a, &b)| a * b).sum();
                    h_buf[t * HIDDEN + r] = clamped_relu2(dot);
                }
            }
            for r in 0..LATENT {
                let p = &w2_w[r * w2_row_w..(r + 1) * w2_row_w];
                let s = &w2_s[r * w2_row_s..(r + 1) * w2_row_s];
                dequant_absvq8d16(p, s, 8, &mut row_w2)?;
                for t in 0..DECODE_ROWS {
                    let h = &h_buf[t * HIDDEN..(t + 1) * HIDDEN];
                    let dot: f32 = row_w2.iter().zip(h).map(|(&a, &b)| a * b).sum();
                    ref_y[(e * DECODE_ROWS + t) * LATENT + r] = dot;
                }
            }
        }

        let base = upload(&records)?;
        for rows in [1, 4, DECODE_ROWS] {
            let n = rows * TOPK;
            let ids: Vec<_> = (0..n).map(|i| ((i * 3 + i / TOPK * 2) % 11) as i32).collect();
            let weights: Vec<_> = (0..n).map(|i| (1 + (7 * i) % 19) as f32 / 64.).collect();
            let mut routes = DecodeRoutes::new(&weights);
            for (i, &id) in ids.iter().enumerate() {
                routes.records[i] = base.ptr() + (id as usize * stride) as u64;
                routes.order[i] = ((i * 3 + 1) % n) as u8;
            }
            let actual = cuda::DeviceBuf::alloc(rows * LATENT * 4)?;
            let packed = cuda::DeviceBuf::alloc(n * HIDDEN * 2)?;
            let x = if mx { z.ptr() } else { rotated.ptr() };
            if mtp {
                let ids_dev = upload(&ids)?;
                let w_dev = upload(&weights)?;
                let addrs = cuda::DeviceBuf::alloc(n * 8)?;
                gpu.mtp_experts(
                    x,
                    ids_dev.ptr(),
                    w_dev.ptr(),
                    base.ptr(),
                    addrs.ptr(),
                    packed.ptr(),
                    actual.ptr(),
                    rows,
                    weights::MtpLayout::from_formats(w1_fmt, ExpertFormat::AbsVq8d16)?.to_kernel(),
                )?;
            } else {
                // Ragged hot, RAM and NVMe splits cross token boundaries.
                for range in [0..3, 3..n - 2, n - 2..n] {
                    gpu.routed_w1(&routes, w1_fmt, x, packed.ptr(), range)?;
                }
                gpu.routed_w2(&routes, ExpertFormat::AbsVq8d16, packed.ptr(), wo, so, actual.ptr(), rows)?;
            }
            gpu.compute.synchronize()?;
            let mut got_bytes = vec![0u8; rows * LATENT * 4];
            actual.copy_to_host(&mut got_bytes)?;
            let got: Vec<f32> = got_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let mut expected = vec![0f32; rows * LATENT];
            for t in 0..rows {
                for r in 0..TOPK {
                    let e = ids[t * TOPK + r] as usize;
                    let w = weights[t * TOPK + r];
                    let y = &ref_y[(e * DECODE_ROWS + t) * LATENT..(e * DECODE_ROWS + t + 1) * LATENT];
                    for (dst, &v) in expected[t * LATENT..(t + 1) * LATENT].iter_mut().zip(y) {
                        *dst += w * v;
                    }
                }
            }
            let cos = cosine(&expected, &got);
            assert!(
                cos > 0.9999,
                "{prefix} M={rows} GPU routed vs CPU reference cosine={cos}"
            );
        }
    }
    Ok(())
}

#[test]
fn packed_w1_matches_inline_quantization_bitwise() -> EResult<()> {
    use crate::scratch::{HIDDEN, LATENT};
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let lengths = [1i32, 8, 9, 16, 17, 32, 65, 256];
    let mut n = 0;
    let offsets = lengths.map(|len| { let off = n; n += len; off });
    let slots = upload(&(0..n).rev().collect::<Vec<_>>())?;
    let rows = 67;
    let ids = upload(&(0..n).map(|i| (i * 17) % rows).collect::<Vec<_>>())?;
    let x_bf16: Vec<u16> = (0..rows as usize * LATENT)
        .map(|i| {
            if i < 256 {
                0
            } else {
                nemochonk_model::codebooks::f32_to_bf16_bits(
                    (i.wrapping_mul(371) % 503) as f32 / 256.0 - 1.0,
                )
            }
        })
        .collect();
    let x_bf16 = upload(&x_bf16)?;
    let x_rot = cuda::DeviceBuf::alloc(rows as usize * LATENT * 4)?;
    let scale_off = HIDDEN * 3 * 96;
    let mut record = vec![0u8; scale_off + HIDDEN * 3 * 2];
    for (i, b) in record[..scale_off].iter_mut().enumerate() {
        *b = (i * 67 + i / 13) as u8;
    }
    for scale in record[scale_off..].chunks_exact_mut(2) {
        scale.copy_from_slice(&0x2400u16.to_le_bytes());
    }
    let rec = upload(&record)?;
    let records = upload(&lengths.map(|_| rec.ptr()))?;
    let offsets = upload(&offsets)?;
    let lens = upload(&lengths)?;
    let batch = ops::MoeBatch {
        rec_ptrs: records.ptr(), group_offs: offsets.ptr(), group_lens: lens.ptr(),
        slot_ids: slots.ptr(), num_groups: lengths.len(),
    };
    let packed = cuda::DeviceBuf::alloc(rows as usize * 1568)?;
    let reference = cuda::DeviceBuf::alloc(n as usize * HIDDEN * 2)?;
    let actual = cuda::DeviceBuf::alloc(reference.len())?;
    gpu.fwht_256_vec(x_bf16.ptr(), x_rot.ptr(), rows as usize, LATENT)?;
    gpu.w1_batched_absvq4d_bf16(x_rot.ptr(), ids.ptr(), &batch, scale_off as u64, reference.ptr())?;
    gpu.rotate_pack_w1(x_bf16.ptr(), packed.ptr(), rows as usize)?;
    gpu.w1_packed(nemochonk_model::config::ExpertFormat::AbsVq4d256, packed.ptr(), ids.ptr(), &batch, scale_off as u64, actual.ptr())?;
    gpu.compute.synchronize()?;
    let mut a = vec![0; reference.len()];
    let mut b = vec![0; actual.len()];
    reference.copy_to_host(&mut a)?;
    actual.copy_to_host(&mut b)?;
    assert!(a.iter().any(|&v| v != 0));
    assert!(a == b, "packed W1 changed BF16 results");
    Ok(())
}

#[test]
fn v3_absvq8d256_and_mtp_8d16_match_cpu_reference() -> EResult<()> {
    use crate::ops::{DecodeRoutes, DECODE_ROWS};
    use nemochonk_model::codebooks::{
        bf16_to_f32, clamped_relu2, dequant_absvq8d16, dequant_absvq8d256, f32_to_bf16_bits,
        f32_to_f16_bits,
    };
    use nemochonk_model::config::ExpertFormat;

    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let rows = DECODE_ROWS;
    let inputs: Vec<u16> = (0..rows * LATENT)
        .map(|i| f32_to_bf16_bits(((37 * i % 173) as f32 - 86.) / 128.))
        .collect();
    let inputs_f32: Vec<f32> = inputs.iter().map(|&b| bf16_to_f32(b)).collect();
    let z = upload(&inputs)?;
    let rotated = cuda::DeviceBuf::alloc(inputs.len() * 4)?;
    gpu.fwht_256_vec(z.ptr(), rotated.ptr(), rows, LATENT)?;

    // Test both V3 main (AbsVq8d256 W1 + AbsVq8d256 W2) and V3 MTP (AbsVq8d16 W1 + AbsVq8d16 W2).
    for (w1_fmt, w2_fmt, mtp) in [
        (ExpertFormat::AbsVq8d256, ExpertFormat::AbsVq8d256, false),
        (ExpertFormat::AbsVq8d16, ExpertFormat::AbsVq8d16, true),
    ] {
        let (w1w_b, w1s_b) = w1_fmt.main_w1_layout()?;
        let (w2w_b, w2s_b) = w2_fmt.main_w2_layout()?;
        let wo = w1w_b + w1s_b;
        let so = wo + w2w_b;
        let stride = so + w2s_b;
        let n_exp = 10usize;
        let mut seed = if mtp { 991u32 } else { 577u32 };
        let mut next_u8 = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        let mut records = vec![0u8; n_exp * stride];
        for e in 0..n_exp {
            let rec = &mut records[e * stride..(e + 1) * stride];
            for b in &mut rec[..w1w_b] {
                *b = next_u8();
            }
            for (i, c) in rec[w1w_b..wo].chunks_exact_mut(2).enumerate() {
                c.copy_from_slice(&f32_to_f16_bits(0.004 + (i % 7) as f32 * 0.0005).to_le_bytes());
            }
            for b in &mut rec[wo..so] {
                *b = next_u8();
            }
            for (i, c) in rec[so..stride].chunks_exact_mut(2).enumerate() {
                c.copy_from_slice(&f32_to_f16_bits(0.003 + (i % 9) as f32 * 0.0004).to_le_bytes());
            }
        }
        // Compute exact CPU reference via model::codebooks.
        let mut ref_y = vec![0f32; n_exp * rows * LATENT];
        let (w1_rw, w1_rs) = (w1w_b / HIDDEN, w1s_b / HIDDEN);
        let (w2_rw, w2_rs) = (w2w_b / LATENT, w2s_b / LATENT);
        let mut row_w1 = vec![0f32; LATENT];
        let mut row_w2 = vec![0f32; HIDDEN];
        let mut h_buf = vec![0f32; rows * HIDDEN];
        for e in 0..n_exp {
            let rec = &records[e * stride..(e + 1) * stride];
            for r in 0..HIDDEN {
                let p = &rec[r * w1_rw..(r + 1) * w1_rw];
                let s = &rec[w1w_b + r * w1_rs..w1w_b + (r + 1) * w1_rs];
                match w1_fmt {
                    ExpertFormat::AbsVq8d256 => dequant_absvq8d256(p, s, 8, &mut row_w1)?,
                    ExpertFormat::AbsVq8d16 => dequant_absvq8d16(p, s, 8, &mut row_w1)?,
                    other => unreachable!("{other:?}"),
                }
                for t in 0..rows {
                    let x = &inputs_f32[t * LATENT..(t + 1) * LATENT];
                    let dot: f32 = row_w1.iter().zip(x).map(|(&a, &b)| a * b).sum();
                    h_buf[t * HIDDEN + r] = clamped_relu2(dot);
                }
            }
            for r in 0..LATENT {
                let p = &rec[wo + r * w2_rw..wo + (r + 1) * w2_rw];
                let s = &rec[so + r * w2_rs..so + (r + 1) * w2_rs];
                match w2_fmt {
                    ExpertFormat::AbsVq8d256 => dequant_absvq8d256(p, s, 8, &mut row_w2)?,
                    ExpertFormat::AbsVq8d16 => dequant_absvq8d16(p, s, 8, &mut row_w2)?,
                    other => unreachable!("{other:?}"),
                }
                for t in 0..rows {
                    let h = &h_buf[t * HIDDEN..(t + 1) * HIDDEN];
                    let dot: f32 = row_w2.iter().zip(h).map(|(&a, &b)| a * b).sum();
                    ref_y[(e * rows + t) * LATENT + r] = dot;
                }
            }
        }
        let base = upload(&records)?;
        let n = rows * TOPK;
        let ids: Vec<i32> = (0..n).map(|i| ((i * 3 + i / TOPK) % n_exp) as i32).collect();
        let weights: Vec<f32> = (0..n).map(|i| (2 + (5 * i) % 17) as f32 / 64.).collect();
        let mut expected = vec![0f32; rows * LATENT];
        for t in 0..rows {
            for r in 0..TOPK {
                let e = ids[t * TOPK + r] as usize;
                let w = weights[t * TOPK + r];
                let y = &ref_y[(e * rows + t) * LATENT..(e * rows + t + 1) * LATENT];
                for (dst, &v) in expected[t * LATENT..(t + 1) * LATENT].iter_mut().zip(y) {
                    *dst += w * v;
                }
            }
        }
        let actual = cuda::DeviceBuf::alloc(rows * LATENT * 4)?;
        let h_dev = cuda::DeviceBuf::alloc(n * HIDDEN * 2)?;
        if mtp {
            let ids_dev = upload(&ids)?;
            let w_dev = upload(&weights)?;
            let addrs = cuda::DeviceBuf::alloc(n * 8)?;
            gpu.mtp_experts(
                rotated.ptr(), ids_dev.ptr(), w_dev.ptr(), base.ptr(),
                addrs.ptr(), h_dev.ptr(), actual.ptr(), rows,
                weights::MtpLayout::from_formats(w1_fmt, w2_fmt)?.to_kernel(),
            )?;
        } else {
            let mut routes = DecodeRoutes::new(&weights);
            for (i, &id) in ids.iter().enumerate() {
                routes.records[i] = base.ptr() + (id as usize * stride) as u64;
                routes.order[i] = ((i * 7 + 3) % n) as u8;
            }
            for range in [0..5, 5..n - 7, n - 7..n] {
                gpu.routed_w1(&routes, w1_fmt, rotated.ptr(), h_dev.ptr(), range)?;
            }
            gpu.routed_w2(&routes, w2_fmt, h_dev.ptr(), wo, so, actual.ptr(), rows)?;
        }
        let got: Vec<f32> = download(&gpu, &actual)?
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let cos = cosine(&expected, &got);
        assert!(cos > 0.9999, "V3 decode w1={w1_fmt:?} w2={w2_fmt:?} mtp={mtp} cos={cos}");

        // For V3 main (8D-256 W1 + 8D-256 W2), also check batched prefill (unpacked + packed + slots + q39).
        if !mtp {
            let mut buckets: Vec<Vec<(i32, i32, f32)>> = (0..n_exp).map(|_| Vec::new()).collect();
            for t in 0..rows {
                for r in 0..TOPK {
                    let slot = t * TOPK + r;
                    buckets[ids[slot] as usize].push((t as i32, slot as i32, weights[slot]));
                }
            }
            let (mut f_toks, mut f_slots, mut f_w, mut recs, mut offs, mut lens) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for (e, list) in buckets.iter().enumerate() {
                if list.is_empty() { continue; }
                offs.push(f_toks.len() as i32);
                lens.push(list.len() as i32);
                recs.push(base.ptr() + (e * stride) as u64);
                for &(t, s, w) in list {
                    f_toks.push(t);
                    f_slots.push(s);
                    f_w.push(w);
                }
            }
            let d_toks = upload(&f_toks)?;
            let d_slots = upload(&f_slots)?;
            let d_w = upload(&f_w)?;
            let d_recs = upload(&recs)?;
            let d_offs = upload(&offs)?;
            let d_lens = upload(&lens)?;
            let batch = ops::MoeBatch {
                rec_ptrs: d_recs.ptr(), group_offs: d_offs.ptr(), group_lens: d_lens.ptr(),
                slot_ids: d_slots.ptr(), num_groups: recs.len(),
            };
            let h_pf = cuda::DeviceBuf::alloc(n * HIDDEN * 2)?;
            let z_slots = cuda::DeviceBuf::alloc(n * LATENT * 4)?;
            let z_out = cuda::DeviceBuf::alloc(rows * LATENT * 4)?;
            let z_i64 = cuda::DeviceBuf::alloc(rows * LATENT * 8)?;
            gpu.w1_batched_absvq8d256_bf16(rotated.ptr(), d_toks.ptr(), &batch, w1w_b as u64, h_pf.ptr())?;
            gpu.w2_batched_slots_bf16(w2_fmt, h_pf.ptr(), d_w.ptr(), &batch, wo as u64, so as u64, z_slots.ptr())?;
            gpu.combine_slots(z_slots.ptr(), z_out.ptr(), rows, LATENT, TOPK)?;
            let got_slots: Vec<f32> = download(&gpu, &z_out)?
                .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let cos_slots = cosine(&expected, &got_slots);
            assert!(cos_slots > 0.9999, "V3 prefill batched slots cos={cos_slots}");

            let packed = cuda::DeviceBuf::alloc(rows * 1568)?;
            let d_toks_by_slot = upload(&(0..n).map(|s| (s / TOPK) as i32).collect::<Vec<_>>())?;
            gpu.rotate_pack_w1(z.ptr(), packed.ptr(), rows)?;
            gpu.w1_packed(w1_fmt, packed.ptr(), d_toks.ptr(), &batch, w1w_b as u64, h_pf.ptr())?;
            gpu.zero_i64(z_i64.ptr(), rows * LATENT)?;
            gpu.w2_batched_q39_bf16(w2_fmt, h_pf.ptr(), d_w.ptr(), &batch, wo as u64, so as u64, d_toks_by_slot.ptr(), z_i64.ptr())?;
            let got_q39: Vec<f32> = download(&gpu, &z_i64)?
                .chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f32 / 16777216.).collect();
            let cos_q39 = cosine(&expected, &got_q39);
            assert!(cos_q39 > 0.9999, "V3 prefill packed+Q39 cos={cos_q39}");
        }
    }
    Ok(())
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut aa, mut ab, mut bb) = (0., 0., 0.);
    for (&a, &b) in a.iter().zip(b) {
        assert!(a.is_finite() && b.is_finite());
        let (x, y) = (a as f64, b as f64);
        aa += x * x;
        ab += x * y;
        bb += y * y;
    }
    ab / (aa * bb).sqrt()
}

fn download(gpu: &Gpu, buf: &cuda::DeviceBuf) -> EResult<Vec<u8>> {
    gpu.compute.synchronize()?;
    let mut bytes = vec![0; buf.len()];
    buf.copy_to_host(&mut bytes)?;
    Ok(bytes)
}

fn fixture_bf16(n: usize) -> EResult<cuda::DeviceBuf> {
    use nemochonk_model::codebooks::f32_to_bf16_bits;
    upload(
        &(0..n)
            .map(|i| {
                let x = (((i * 811) ^ (i / 3)) % 997) as f32 / 512. - 0.9;
                f32_to_bf16_bits(x)
            })
            .collect::<Vec<_>>(),
    )
}

#[test]
fn prefill_s8_moe_matches_bf16_and_is_order_independent() -> EResult<()> {
    use crate::scratch::{HIDDEN, LATENT};
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let alloc = cuda::DeviceBuf::alloc;
    let lengths = [0i32, 1, 9, 17, 33, 129];
    let mut n = 0;
    let offsets = lengths.map(|len| {
        let off = n;
        n += len;
        off
    });
    let offsets = upload(&offsets)?;
    let lens = upload(&lengths)?;
    let slots = upload(&(0..n).rev().collect::<Vec<_>>())?;
    let n = n as usize;
    let ids = upload(&(0..n).map(|i| (i * 7 % 23) as i32).collect::<Vec<_>>())?;
    let weights = upload(&(0..n).map(|i| 0.3 + (i % 9) as f32 * 0.025).collect::<Vec<_>>())?;
    let x = fixture_bf16(23 * LATENT)?;
    let packed = alloc(23 * 1568)?;
    let a8 = alloc(23 * 780)?;
    gpu.rotate_pack_w1(x.ptr(), packed.ptr(), 23)?;
    gpu.rotate_pack_w1_a8(x.ptr(), a8.ptr(), 23)?;
    let reference = alloc(n * HIDDEN * 2)?;
    let h8 = alloc(n * 4160)?;
    let count = 23 * LATENT;
    let z = alloc(count * 8)?;
    let read = || -> EResult<Vec<f32>> {
        Ok(download(&gpu, &z)?
            .chunks_exact(8)
            .map(|v| i64::from_le_bytes(v.try_into().unwrap()) as f32 / 16777216.)
            .collect())
    };
    use nemochonk_model::config::ExpertFormat;
    for (w1_fmt, w2_fmt) in [
        (ExpertFormat::AbsVq4d256, ExpertFormat::AbsVq8d16),
        (ExpertFormat::Mxfp4, ExpertFormat::AbsVq8d16),
        (ExpertFormat::AbsVq4d256, ExpertFormat::AbsVq8d256),
        (ExpertFormat::AbsVq8d256, ExpertFormat::AbsVq8d256),
    ] {
        let mx = w1_fmt == ExpertFormat::Mxfp4;
        let (w1w_b, w1s_b) = w1_fmt.main_w1_layout()?;
        let (w2w_b, w2s_b) = w2_fmt.main_w2_layout()?;
        let so = w1w_b;
        let wo = so + w1s_b;
        let ws = wo + w2w_b;
        let mut seed = 117u32;
        let mut data = (0..ws + w2s_b)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 24) as u8
            })
            .collect::<Vec<_>>();
        if mx {
            data[so..wo].fill(120); // E8M0, 2^-7
        } else {
            for s in data[so..wo].chunks_exact_mut(2) {
                s.copy_from_slice(&0x2000u16.to_le_bytes());
            }
        }
        for s in data[ws..].chunks_exact_mut(2) {
            s.copy_from_slice(&0x2000u16.to_le_bytes());
        }
        let record = upload(&data)?;
        let ptrs = upload(&lengths.map(|_| record.ptr()))?;
        let batch = ops::MoeBatch {
            rec_ptrs: ptrs.ptr(),
            group_offs: offsets.ptr(),
            group_lens: lens.ptr(),
            slot_ids: slots.ptr(),
            num_groups: lengths.len(),
        };
        let (so, wo, ws) = (so as u64, wo as u64, ws as u64);
        if mx {
            gpu.w1_batched_mxfp4_bf16(x.ptr(), ids.ptr(), &batch, so, reference.ptr())?;
        } else {
            gpu.w1_packed(w1_fmt, packed.ptr(), ids.ptr(), &batch, so, reference.ptr())?;
        }
        gpu.zero_i64(z.ptr(), count)?;
        gpu.w2_batched_q39_bf16(
            w2_fmt,
            reference.ptr(),
            weights.ptr(),
            &batch,
            wo,
            ws,
            ids.ptr(),
            z.ptr(),
        )?;
        let expected = read()?;
        let input = if mx { x.ptr() } else { a8.ptr() };
        gpu.w1_s8(w1_fmt, input, ids.ptr(), &batch, so, h8.ptr())?;
        gpu.zero_i64(z.ptr(), count)?;
        gpu.w2_s8(w2_fmt, h8.ptr(), weights.ptr(), &batch, wo, ws, ids.ptr(), z.ptr())?;
        let actual = download(&gpu, &z)?;
        let cos = cosine(&expected, &read()?);
        assert!(cos > 0.998, "S8 w1={w1_fmt:?} w2={w2_fmt:?} cosine={cos}");
        // Reorder groups without changing the slot or token mapping.
        let mut lens_rev = lengths;
        lens_rev.reverse();
        let mut start = n as i32;
        let reverse = upload(&lens_rev.map(|len| {
            start -= len;
            start
        }))?;
        let lens_rev = upload(&lens_rev)?;
        let batch = ops::MoeBatch { group_offs: reverse.ptr(), group_lens: lens_rev.ptr(), ..batch };
        gpu.zero_i64(z.ptr(), count)?;
        gpu.w2_s8(w2_fmt, h8.ptr(), weights.ptr(), &batch, wo, ws, ids.ptr(), z.ptr())?;
        assert!(actual == download(&gpu, &z)?, "order-dependent Q39.24 result");
    }
    Ok(())
}

#[test]
fn prefill_imma_row_qkv_matches_separate_projections() -> EResult<()> {
    use nemochonk_model::codebooks::bf16_to_f32;
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let alloc = cuda::DeviceBuf::alloc;
    let m = 128;
    let widths = [256, 128, 128];
    let n = widths.iter().sum::<usize>();
    let x = fixture_bf16(m * DIM)?;
    let w = upload(&(0..n * DIM).map(|i| (i ^ (i / 7) ^ (i / 127)) as i8).collect::<Vec<_>>())?;
    let sw = upload(&(0..n).map(|i| 0.0001f32 * (i % 7 + 1) as f32).collect::<Vec<_>>())?;
    let q = alloc(m * DIM)?;
    let s = alloc(m * (DIM / 128) * 4)?;
    let a = alloc(m * n * 2)?;
    let b = alloc(m * n * 2)?;
    let mat = weights::Int8Linear { w: w.ptr(), scale: sw.ptr(), n, k: DIM };
    let read = |buf| -> EResult<Vec<_>> {
        Ok(download(&gpu, buf)?
            .chunks_exact(2)
            .map(|v| bf16_to_f32(u16::from_le_bytes(v.try_into().unwrap())))
            .collect())
    };
    gpu.quantize_row(x.ptr(), q.ptr(), s.ptr(), m, DIM)?;
    gpu.int8_linear(mat.w, mat.scale, x.ptr(), a.ptr(), m, n, DIM, false)?;
    for relu in [false, true] {
        if relu {
            gpu.clamped_relu2_inplace(a.ptr(), m * n)?;
        }
        gpu.row_gemm(mat, q.ptr(), s.ptr(), b.ptr(), m, relu)?;
        let c = cosine(&read(&a)?, &read(&b)?);
        assert!(c > 0.999, "row relu={relu} cosine={c}");
    }
    for row in [true, false] {
        if !row {
            gpu.quantize_bf16_to_int8_g128(x.ptr(), q.ptr(), s.ptr(), m, DIM)?;
        }
        let mut first = 0usize;
        let p = widths.map(|n| {
            let w = weights::Int8Linear {
                w: mat.w + (first * DIM) as u64,
                scale: mat.scale + (first * 4) as u64,
                n,
                k: DIM,
            };
            let dst = b.ptr() + (first * m * 2) as u64;
            first += n;
            (w, dst)
        });
        for &(w, dst) in &p {
            let out = a.ptr() + (dst - b.ptr());
            if row {
                gpu.row_gemm(w, q.ptr(), s.ptr(), out, m, false)?;
            } else {
                gpu.int8_gemm_imma_g128(w.w, w.scale, q.ptr(), s.ptr(), out, m, w.n, DIM, false)?;
            }
        }
        gpu.qkv_imma(&p, q.ptr(), s.ptr(), m, row)?;
        assert!(download(&gpu, &a)? == download(&gpu, &b)?, "Q/K/V subviews row={row}");
    }
    Ok(())
}

#[test]
fn prefill_qmma_scores_preserve_causal_mask() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let rows = 33;
    let query = fixture_bf16(rows * 512)?;
    let w = fixture_bf16(rows * 4)?;
    let tmp = cuda::DeviceBuf::alloc(rows * 528)?;
    for keys in [128, 133] {
        let mut bytes = vec![0u8; keys * 132];
        for (i, row) in bytes.chunks_exact_mut(132).enumerate() {
            for (j, x) in row[..128].iter_mut().enumerate() {
                *x = ((i * 37 + j * 23) % 96) as u8;
            }
            row[128..].copy_from_slice(&0.5f32.to_le_bytes());
        }
        let cache = upload(&bytes)?;
        let a = cuda::DeviceBuf::alloc(keys * rows * 4)?;
        let b = cuda::DeviceBuf::alloc(a.len())?;
        let base = keys - rows;
        gpu.dsa_indexer_scores_batched(
            query.ptr(),
            w.ptr(),
            cache.ptr(),
            keys,
            base,
            rows,
            keys,
            a.ptr(),
        )?;
        gpu.indexer_qmma(
            query.ptr(),
            w.ptr(),
            cache.ptr(),
            keys,
            base,
            rows,
            keys,
            b.ptr(),
            tmp.ptr(),
        )?;
        let valid = |buf| -> EResult<Vec<f32>> {
            let mut dots = Vec::new();
            for (i, row) in download(&gpu, buf)?.chunks_exact(keys * 4).enumerate() {
                for (j, b) in row.chunks_exact(4).enumerate() {
                    let v = f32::from_le_bytes(b.try_into().unwrap());
                    if j < base + i {
                        dots.push(v);
                    } else {
                        assert_eq!(v, if j == base + i { f32::MAX } else { -f32::MAX });
                    }
                }
            }
            Ok(dots)
        };
        let c = cosine(&valid(&a)?, &valid(&b)?);
        assert!(c > 0.99, "indexer cosine={c}");
    }
    Ok(())
}

#[test]
fn prefill_wy_pair_matches_separate_tiles() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let m = 49;
    let q = fixture_bf16(m * 3072)?;
    let k = fixture_bf16(m * 9216)?;
    let v = fixture_bf16(m * 4608)?;
    let gate = fixture_bf16(m * 1536)?;
    let gains =
        upload(&(0..m * 72).map(|i| ((i * 137) % 101) as f32 * 0.01 - 0.7).collect::<Vec<_>>())?;
    let params = fixture_bf16(1536)?;
    let run = |parts: &[usize]| -> EResult<_> {
        let state = upload(&vec![0.125f32; state::S_ELEMS])?;
        let out = cuda::DeviceBuf::alloc(m * 1536 * 2)?;
        let mut first = 0u64;
        for &rows in parts {
            gpu.gdp_delta_h3_gate_norm(
                q.ptr() + first * 6144,
                k.ptr() + first * 18432,
                v.ptr() + first * 9216,
                gate.ptr() + first * 3072,
                gains.ptr() + first * 96,
                gains.ptr() + first * 288,
                params.ptr(),
                params.ptr(),
                params.ptr(),
                state.ptr(),
                0,
                out.ptr() + first * 3072,
                rows,
            )?;
            first += rows as u64;
        }
        Ok((download(&gpu, &out)?, download(&gpu, &state)?))
    };
    assert!(run(&[m])? == run(&[16, 16, 17])?, "changed WY outputs or recurrent state");
    Ok(())
}

#[test]
fn fused_q39_w2_matches_slots_scatter() -> EResult<()> {
    use crate::scratch::{HIDDEN, LATENT};
    use nemochonk_model::codebooks::f32_to_bf16_bits;
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;

    // All three panel widths, tails, a second grid-stride iteration,
    // repeated tokens across CTAs/groups and two independent reductions.
    let lengths = [0i32, 1, 1, 8, 9, 16, 17, 31, 32, 33, 130];
    let mut n = 0;
    let offsets = lengths.map(|len| { let off = n; n += len; off });
    let n = n as usize;
    let wo = 256;
    let so = wo + LATENT * 16 * 48;
    let mut record = vec![0u8; so + LATENT * 16 * 2];
    for (i, b) in record[wo..so].iter_mut().enumerate() {
        *b = (i * 37 + i / 31) as u8;
    }
    record[wo..wo + 48].fill(0);
    for scale in record[so..].chunks_exact_mut(2) {
        scale.copy_from_slice(&0x2000u16.to_le_bytes()); // 2^-7
    }
    let rec = upload(&record)?;
    let records = upload(&lengths.map(|_| rec.ptr()))?;
    let offsets = upload(&offsets)?;
    let lens = upload(&lengths)?;
    let slots = upload(&(0..n as i32).rev().collect::<Vec<_>>())?;
    let batch = ops::MoeBatch {
        rec_ptrs: records.ptr(), group_offs: offsets.ptr(), group_lens: lens.ptr(),
        slot_ids: slots.ptr(), num_groups: lengths.len(),
    };
    let mut h: Vec<_> = (0..n * HIDDEN)
        .map(|i| f32_to_bf16_bits(((i * 43 % 131) as f32 - 65.0) / 256.0))
        .collect();
    let mut weights: Vec<_> = (0..n).map(|i| (i % 13) as f32 * 0.037 - 0.21).collect();
    let mut tokens: Vec<i32> = (0..n).map(|i| {
        if i % 17 == 0 { -1 } else { 2 + (i % 23) as i32 }
    }).collect();
    // The first two reversed slots isolate +/-13.5 Q units:
    // codebook[0] = 108/64, scale = 2^-7 and input = 2^-14.
    for (i, weight) in weights.iter_mut().enumerate().take(2) {
        let slot = n - 1 - i;
        h[slot * HIDDEN..(slot + 1) * HIDDEN].fill(0);
        h[slot * HIDDEN] = f32_to_bf16_bits(1.0 / 16384.0);
        *weight = if i == 0 { 1.0 } else { -1.0 };
        tokens[slot] = i as i32;
    }
    let h = upload(&h)?;
    let w = upload(&weights)?;
    let tok = upload(&tokens)?;
    let z = cuda::DeviceBuf::alloc(n * LATENT * 4)?;
    let count = 25 * LATENT;
    let expected = cuda::DeviceBuf::alloc(count * 8)?;
    let got = cuda::DeviceBuf::alloc(count * 8)?;
    gpu.zero_i64(expected.ptr(), count)?;
    gpu.zero_i64(got.ptr(), count)?;
    gpu.w2_batched_slots_bf16(
        nemochonk_model::config::ExpertFormat::AbsVq8d16,
        h.ptr(), w.ptr(), &batch, wo as u64, so as u64, z.ptr(),
    )?;
    for _ in 0..2 {
        gpu.scatter_add_slots_i64(z.ptr(), tok.ptr(), n, expected.ptr(), LATENT)?;
        gpu.w2_batched_q39_bf16(
            nemochonk_model::config::ExpertFormat::AbsVq8d16,
            h.ptr(), w.ptr(), &batch, wo as u64, so as u64, tok.ptr(), got.ptr(),
        )?;
    }
    gpu.compute.synchronize()?;
    let mut a = vec![0; count * 8];
    let mut b = vec![0; count * 8];
    expected.copy_to_host(&mut a)?;
    got.copy_to_host(&mut b)?;
    for (i, (x, y)) in a.chunks_exact(8).zip(b.chunks_exact(8)).enumerate() {
        assert_eq!(x, y, "Q39.24 mismatch at token {} col {}", i / LATENT, i % LATENT);
    }
    assert_eq!(&b[..8], &28i64.to_le_bytes());
    assert_eq!(&b[LATENT * 8..][..8], &(-28i64).to_le_bytes());
    Ok(())
}

#[test]
fn moe_scatter_add_slots_i64_kernel_matches_cpu_and_order_invariant() {
    let gpu = Gpu::new().expect("gpu");
    let num_slots = 101usize;
    let tokens = 7usize;
    let dim = 768usize;
    let z: Vec<f32> = (0..num_slots * dim)
        .map(|i| {
            let a = ((i * 37 + 11) % 211) as f32 - 105.0;
            let b = ((i / 17) % 13) as f32 * 0.03125;
            a * 0.0113 + b
        })
        .collect();
    let tok_ids: Vec<i32> = (0..num_slots)
        .map(|s| {
            if s % 23 == 21 {
                -1
            } else {
                ((s * 7 + s / 3) % tokens) as i32
            }
        })
        .collect();
    let z_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(z.as_ptr().cast::<u8>(), z.len() * 4)
    };
    let t_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(tok_ids.as_ptr().cast::<u8>(), tok_ids.len() * 4)
    };
    let zd = cuda::DeviceBuf::alloc(z.len() * 4).unwrap();
    zd.copy_from_host(z_bytes).unwrap();
    let td = cuda::DeviceBuf::alloc(tok_ids.len() * 4).unwrap();
    td.copy_from_host(t_bytes).unwrap();
    // CPU reference: exact Q39.24 signed integer sum + scale for F32 view.
    let q: Vec<i64> = z
        .iter()
        .map(|&v| (v * 16777216.0f32).round() as i64)
        .collect();
    let mut expect_i64 = vec![0i64; tokens * dim];
    for s in 0..num_slots {
        let t = tok_ids[s];
        if t < 0 {
            continue;
        }
        let t = t as usize;
        for j in 0..dim {
            expect_i64[t * dim + j] += q[s * dim + j];
        }
    }
    let expect_f32: Vec<f32> = expect_i64
        .iter()
        .map(|&v| (v as f32) * (1.0f32 / 16777216.0f32))
        .collect();

    let run = |order: &[usize]| -> (Vec<u8>, Vec<u8>) {
        let zord: Vec<f32> = order
            .iter()
            .flat_map(|&s| z[s * dim..(s + 1) * dim].iter().copied())
            .collect();
        let tord: Vec<i32> = order.iter().map(|&s| tok_ids[s]).collect();
        let zod = cuda::DeviceBuf::alloc(zord.len() * 4).unwrap();
        let tord_d = cuda::DeviceBuf::alloc(tord.len() * 4).unwrap();
        zod.copy_from_host(unsafe {
            std::slice::from_raw_parts(zord.as_ptr().cast::<u8>(), zord.len() * 4)
        })
        .unwrap();
        tord_d
            .copy_from_host(unsafe {
                std::slice::from_raw_parts(tord.as_ptr().cast::<u8>(), tord.len() * 4)
            })
            .unwrap();
        let acc_i64 = cuda::DeviceBuf::alloc(tokens * dim * 8).unwrap();
        let out_f32 = cuda::DeviceBuf::alloc(tokens * dim * 4).unwrap();
        gpu.zero_i64(acc_i64.ptr(), tokens * dim).unwrap();
        gpu.scatter_add_slots_i64(
            zod.ptr(),
            tord_d.ptr(),
            num_slots,
            acc_i64.ptr(),
            dim,
        )
        .unwrap();
        gpu.i64_to_f32_scale(
            acc_i64.ptr(),
            out_f32.ptr(),
            tokens * dim,
        )
        .unwrap();
        gpu.compute.synchronize().unwrap();
        let mut raw = vec![0u8; tokens * dim * 8];
        acc_i64.copy_to_host(&mut raw).unwrap();
        let mut out = vec![0u8; tokens * dim * 4];
        out_f32.copy_to_host(&mut out).unwrap();
        (raw, out)
    };
    let forward: Vec<usize> = (0..num_slots).collect();
    let (raw0, out0) = run(&forward);
    let got_i64: Vec<i64> = raw0
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let got_f32: Vec<f32> = out0
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(got_i64, expect_i64, "i64 accumulator mismatch vs CPU");
    let mut max_err = 0f32;
    for i in 0..expect_f32.len() {
        max_err = max_err.max((got_f32[i] - expect_f32[i]).abs());
    }
    assert!(max_err < 1e-6, "i64 scaled F32 max abs error {max_err}");
    // Reversed and permuted slot orders must be BIT-IDENTICAL.
    let reversed: Vec<usize> = (0..num_slots).rev().collect();
    let permuted: Vec<usize> = (0..num_slots).map(|i| (i * 37 + 13) % num_slots).collect();
    for (name, order) in [("reversed", &reversed), ("permuted", &permuted)] {
        let (raw, out) = run(order);
        assert_eq!(raw, raw0, "i64 accumulator not bit-identical under {name} slot order");
        assert_eq!(out, out0, "F32 output not bit-identical under {name} slot order");
    }
}

#[test]
fn mtp_cache_and_last_row_match_full_batch() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut eng = Engine::new(EngineConfig {
        ram_gb: 4.0, ctx: 4096, mtp: true, imma_prefill: true,
        profile_path: Some(PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tmp/mtp_parity.bin")),
        ..EngineConfig::default()
    })?;
    let lay = eng.scratch.layout;
    let h = eng.scratch.p(lay.h_final);
    let cp = eng.states.kv_ptr(crate::state::DSA_MTP_LAYER);
    let tokens: Vec<u32> = (0..512).map(|i| 1000 + 31 * i).collect();
    let input: Vec<u8> = (0..512 * DIM).flat_map(|i| {
        let v = ((i * 71 % 193) as f32 - 96.) / 64.;
        ((v.to_bits() >> 16) as u16).to_ne_bytes()
    }).collect();
    eng.gpu.h2d(h, &input, &eng.gpu.compute)?;
    // Populate a real prefix for the first sparse query.
    for pos in (0..2048).step_by(512) {
        eng.run_mtp_forward(512, pos, &tokens, h, false)?;
    }
    for (pos, rows) in [(0, 1), (5, 2), (10, 3), (20, 4), (0, 13), (0, 512),
                        (2044, 4), (2045, 4), (2048, 65), (2048, 512)] {
        let mut regions = Vec::new();
        for (base, width) in [(cp.k_q, 128), (cp.k_s, 32), (cp.v_q, 128),
                              (cp.v_s, 32), (cp.idx, 132)] {
            regions.push((base + (pos * width) as u64, rows * width));
        }
        regions.push((eng.scratch.p(lay.mtp_h_out) + ((rows-1)*DIM*2) as u64, DIM*2));
        regions.push((eng.scratch.p(lay.logits), VOCAB*4));
        let mut reference = Vec::new();
        for (pass, queries) in [rows, 0, 1].into_iter().enumerate() {
            for &(ptr, size) in &regions {
                eng.gpu.zero_f32(ptr, size / 4)?;
            }
            eng.run_mtp_suffix(rows, pos, &tokens[..rows], h, queries)?;
            eng.gpu.compute.synchronize()?;
            for (i, &(ptr, size)) in regions.iter().enumerate() {
                let mut bytes = vec![0; size];
                eng.gpu.d2h(&mut bytes, ptr, &eng.gpu.compute)?;
                eng.gpu.compute.synchronize()?;
                if pass == 0 {
                    reference.push(bytes);
                } else if queries == 0 && i >= 5 {
                    assert!(bytes.iter().all(|&b| b == 0));
                } else {
                    let diff = bytes.iter().zip(&reference[i]).filter(|(a, b)| a != b).count();
                    assert_eq!(diff, 0, "pos={pos} M={rows} queries={queries} region={i}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn layer_major_group_prefill_parity_with_mtp() {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp");
    std::fs::create_dir_all(&dir).ok();
    let profile = dir.join(format!("engine_test_hot_{}.bin", std::process::id()));
    let _ = std::fs::remove_file(&profile);
    let config = EngineConfig {
        model_dir: nemochonk_model::test_checkpoint_dir(),
        ram_gb: 4.0,
        ctx: 4096,
        mtp: true,
        chunk_size: 64,
        profile_path: Some(profile.clone()),
        prefill_group_chunks: 4,
        pld: false,
        ..EngineConfig::default()
    };
    let mut eng = Engine::new(config).expect("engine init");
    let base = eng.tokenizer().encode_ordinary(
        "Explain in 3 concise sentences why PCIe Gen5 helps MoE offloading on a 12 GB GPU.",
    );
    assert!(!base.is_empty());
    let mut prompt = Vec::new();
    while prompt.len() < 200 {
        prompt.extend_from_slice(&base);
    }
    prompt.truncate(200);
    assert_eq!(prompt.len(), 200);
    eng.capture_prefill_logits = true;
    let mut sink = |_: &GeneratedToken| true;
    for mtp_on in [false, true] {
        let opts = GenOptions {
            max_tokens: 8,
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            use_mtp: Some(mtp_on),
            reasoning_effort: None,
            prefix_breakpoints: Vec::new(),
        };
        eng.config.prefill_group_chunks = 1;
        let g1 = eng.generate_stream(&prompt, &opts, &mut sink).expect("chunk-major");
        let l1 = eng.last_prefill_logits.clone();
        eng.config.prefill_group_chunks = 4;
        let g4 = eng.generate_stream(&prompt, &opts, &mut sink).expect("layer-major");
        let l4 = eng.last_prefill_logits.clone();
        assert_eq!(l1.len(), VOCAB);
        assert_eq!(l4.len(), VOCAB);
        let mut max_diff = 0f32;
        for i in 0..VOCAB {
            max_diff = max_diff.max((l1[i] - l4[i]).abs());
        }
        println!(
            "LAYER_MAJOR_PARITY mtp={mtp_on} max_logit_diff={max_diff:.6} tokens1={:?} tokens4={:?}",
            g1.tokens, g4.tokens
        );
        assert_eq!(g1.tokens, g4.tokens, "greedy token parity mtp={mtp_on}");
        assert_eq!(g1.used_mtp, g4.used_mtp);
        if mtp_on {
            assert!(g1.used_mtp);
        }
        assert!(
            max_diff < 1e-3,
            "layer-major prefill logit diff {max_diff} >= 1e-3 (mtp={mtp_on})"
        );
    }
    let _ = std::fs::remove_file(&profile);
}

#[test]
fn pld_greedy_decode_bit_exact_and_accepts() {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp");
    std::fs::create_dir_all(&dir).ok();
    let profile = dir.join(format!("engine_test_hot_{}.bin", std::process::id()));
    let _ = std::fs::remove_file(&profile);
    let config = EngineConfig {
        model_dir: nemochonk_model::test_checkpoint_dir(),
        ram_gb: 4.0,
        ctx: 4096,
        mtp: true,
        chunk_size: 64,
        profile_path: Some(profile.clone()),
        prefill_group_chunks: 8,
        pld: true,
        ..EngineConfig::default()
    };
    let mut eng = Engine::new(config).expect("engine init");
    let mut prompt_text = String::new();
    for _ in 0..80 {
        prompt_text.push_str("x = 1\n");
    }
    let prompt = eng.tokenizer().encode_ordinary(&prompt_text);
    assert!(!prompt.is_empty());
    let opts = GenOptions {
        max_tokens: 32,
        temperature: 0.0,
        top_p: 1.0,
        seed: 0,
        use_mtp: Some(true),
        reasoning_effort: None,
        prefix_breakpoints: Vec::new(),
    };
    let mut sink = |_: &GeneratedToken| true;
    eng.config.pld = false;
    let no_pld = eng.generate_stream(&prompt, &opts, &mut sink).expect("no-pld");
    assert!(no_pld.used_mtp);
    eng.pld_steps = 0;
    eng.pld_proposed = 0;
    eng.pld_accepted = 0;
    eng.config.pld = true;
    let with_pld = eng.generate_stream(&prompt, &opts, &mut sink).expect("pld");
    println!(
        "PLD_PARITY tokens={:?} steps={} proposed={} accepted={}",
        with_pld.tokens, eng.pld_steps, eng.pld_proposed, eng.pld_accepted
    );
    assert_eq!(no_pld.tokens, with_pld.tokens, "PLD greedy tokens must be bit-identical");
    assert!(
        eng.pld_steps > 0 && eng.pld_proposed > 0 && eng.pld_accepted > 0,
        "PLD should propose and accept on a repetitive prompt (steps={} proposed={} accepted={})",
        eng.pld_steps,
        eng.pld_proposed,
        eng.pld_accepted
    );
    let stats = eng.stats();
    assert_eq!(stats.pld_steps, eng.pld_steps);
    assert_eq!(stats.pld_proposed, eng.pld_proposed);
    assert_eq!(stats.pld_accepted, eng.pld_accepted);
    let _ = std::fs::remove_file(&profile);
}

#[test]
fn streamed_prefill_matches_resident_logits_and_mtp_across_turns() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut engine = Engine::new(EngineConfig {
        ram_gb: 4.0, ctx: 2048, chunk_size: 32, mtp: true, imma_prefill: true,
        prefill_group_chunks: 32, pld: false,
        profile_path: Some(PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tmp/streamed_parity.bin")),
        ..EngineConfig::default()
    })?;
    engine.suppress_profile_save();
    engine.capture_prefill_logits = true;
    let text = engine.tokenizer().encode_ordinary("Order matters for recurrent state, even between groups.");
    // Partial last chunk, ring reuse across two streamed groups with a
    // separate decode-size tail, then a short entirely resident turn.
    let ids: Vec<_> = text.iter().copied().cycle().take(41 * 32 + 7).collect();
    let opts = GenOptions { max_tokens: 7, temperature: 0.0, ..GenOptions::default() };
    for (n, staged, imma) in [
        (31 * 32 + 19, 31 * 32 + 19, true),
        (ids.len(), 41 * 32, true),
        (9 * 32, 9 * 32, false),
        (8 * 32 + 8, 0, false),
        (75, 0, true),
    ] {
        engine.config.imma_prefill = imma;
        engine.config.prefill_group_chunks = 8;
        let reference = engine.generate_stream(&ids[..n], &opts, &mut |_| true)?;
        let logits = engine.last_prefill_logits.clone();
        let old = engine.cache_stats.group_bytes_per_direction;
        engine.config.prefill_group_chunks = 32;
        let got = engine.generate_stream(&ids[..n], &opts, &mut |_| true)?;
        assert_eq!(got.tokens, reference.tokens);
        assert!(got.used_mtp);
        assert_eq!(engine.last_prefill_logits.len(), VOCAB);
        if imma && staged != 0 {
            // Fast HostGroup compresses residual streams to BF16 across PCIe.
            let cos = cosine(&logits, &engine.last_prefill_logits);
            assert!(cos > 0.98, "compressed HostGroup cosine {cos} at n={n}");
        } else {
            for (i, (a, b)) in logits.iter().zip(&engine.last_prefill_logits).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "prefill logit {i} at n={n}");
            }
        }
        let transferred = engine.cache_stats.group_bytes_per_direction - old;
        let row_bytes = if imma { DIM * 8 } else { DIM * 14 };
        assert_eq!(transferred, (28 * staged * row_bytes) as u64);
        assert_eq!(engine.cache_stats.nvme_resubmits, 0);
        assert!(engine.wave_pins.iter().all(RamPins::is_empty));
    }
    Ok(())
}

#[test]
fn wide_union_matches_streamed_logits_state_and_mtp() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut engine = Engine::new(EngineConfig {
        ram_gb: 4.0, ctx: 4096, chunk_size: 32, mtp: true, imma_prefill: true,
        prefill_group_chunks: 64, pld: false, profile: true,
        profile_path: Some(PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tmp/a22/wide_parity.bin")),
        ..EngineConfig::default()
    })?;
    engine.suppress_profile_save();
    engine.capture_prefill_logits = true;
    let text = engine.tokenizer().encode_ordinary("Across the last bank and into a new group.");
    let ids: Vec<_> = text.iter().copied().cycle().take(73 * 32 + 19).collect();
    let opts = GenOptions { max_tokens: 7, temperature: 0.0, ..GenOptions::default() };
    for (n, imma, chunks) in [(48 * 32 + 19, false, 49), (ids.len(), true, 64)] {
        engine.config.imma_prefill = imma;
        engine.config.prefill_group_chunks = 32;
        let reference = engine.generate_stream(&ids[..n], &opts, &mut |_| true)?;
        let logits = engine.last_prefill_logits.clone();
        let mut state = vec![0; engine.states.state_len_bytes()];
        engine.gpu.compute.synchronize()?;
        engine.states.raw_state().copy_to_host(&mut state)?;
        engine.config.prefill_group_chunks = 64;
        let got = engine.generate_stream(&ids[..n], &opts, &mut |_| true)?;
        assert_eq!(engine.cache_stats.max_group_chunks, chunks);
        assert_eq!(got.tokens, reference.tokens);
        assert!(got.used_mtp);
        assert_eq!(engine.last_prefill_logits.len(), VOCAB);
        for (i, (a, b)) in logits.iter().zip(&engine.last_prefill_logits).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "prefill logit {i} at n={n}");
        }
        let mut after = vec![0; state.len()];
        engine.gpu.compute.synchronize()?;
        engine.states.raw_state().copy_to_host(&mut after)?;
        assert!(state == after, "different recurrent state at n={n}");
        assert_eq!(engine.cache_stats.nvme_resubmits, 0);
        assert_eq!(engine.store.pending_nvme(), 0);
        assert!(engine.wave_pins.iter().all(RamPins::is_empty));
    }
    // Calibration uses the adjacent saliency slots in the borrowed
    // banks instead of the fused W2 scatter.
    assert!(engine.read_reap_saliency()?.iter().all(|&v| v == 0.0));
    assert_eq!(engine.prefill_tokens(&ids)?, ids.len());
    for layer in engine.read_reap_saliency()?.chunks_exact(512) {
        assert!(layer.iter().all(|&v| v.is_finite() && v >= 0.0));
        assert!(layer.iter().any(|&v| v > 0.0));
    }
    assert_eq!(engine.store.pending_nvme(), 0);
    assert!(engine.wave_pins.iter().all(RamPins::is_empty));
    Ok(())
}

#[test]
fn group_prefill_imma_bit_parity_and_saliency() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let profile = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp")
        .join(format!("group_imma_{}.bin", std::process::id()));
    let mut eng = Engine::new(EngineConfig {
        ram_gb: 4.0,
        ctx: 2048,
        chunk_size: 32,
        prefill_group_chunks: 16,
        imma_prefill: true,
        profile: true,
        profile_path: Some(profile),
        ..EngineConfig::default()
    })?;
    eng.suppress_profile_save();
    eng.capture_prefill_logits = true;
    // Cross the eight-chunk IMMA workspace boundary and end on an
    // exact (<32 row) tail that must not be folded into a quantized tile.
    let text = eng.tokenizer().encode_ordinary("Batched work must preserve token order.");
    let ids: Vec<_> = text.iter().copied().cycle().take(9 * 32 + 17).collect();
    let opts = GenOptions { max_tokens: 1, temperature: 0.0, ..GenOptions::default() };
    eng.config.prefill_group_chunks = 1;
    eng.generate_stream(&ids, &opts, &mut |_| true)?;
    let reference = eng.last_prefill_logits.clone();
    assert_eq!(reference.len(), VOCAB);
    eng.config.prefill_group_chunks = 8;
    eng.generate_stream(&ids, &opts, &mut |_| true)?;
    assert_eq!(eng.last_prefill_logits.len(), VOCAB);
    for (i, (&a, &b)) in reference.iter().zip(&eng.last_prefill_logits).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "IMMA resident grouped logit {i}: {a} vs {b}");
    }
    eng.config.prefill_group_chunks = 16;
    eng.generate_stream(&ids, &opts, &mut |_| true)?;
    assert_eq!(eng.last_prefill_logits.len(), VOCAB);
    let cos = cosine(&reference, &eng.last_prefill_logits);
    assert!(cos > 0.98, "IMMA compressed HostGroup cosine {cos}");
    let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    assert_eq!(argmax(&reference), argmax(&eng.last_prefill_logits));
    assert_eq!(eng.cache_stats.max_group_chunks, 10);
    assert!(eng.read_reap_saliency()?.iter().all(|&v| v == 0.0));
    eng.prefill_tokens(&ids)?;
    for layer in eng.read_reap_saliency()?.chunks_exact(512) {
        assert!(layer.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(layer.iter().any(|&v| v > 0.0));
    }
    assert!(eng.wave_pins.iter().all(RamPins::is_empty));
    assert_eq!(eng.cache_stats.nvme_resubmits, 0);
    Ok(())
}

#[test]
fn group_prefill_small_parity() {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp");
    std::fs::create_dir_all(&dir).ok();
    let profile = dir.join(format!("engine_test_hot_{}.bin", std::process::id()));
    let _ = std::fs::remove_file(&profile);
    let config = EngineConfig {
        model_dir: nemochonk_model::test_checkpoint_dir(),
        ram_gb: 4.0,
        ctx: 4096,
        mtp: false,
        chunk_size: 16,
        profile_path: Some(profile.clone()),
        prefill_group_chunks: 2,
        pld: false,
        ..EngineConfig::default()
    };
    let mut eng = Engine::new(config).expect("engine init");
    let base = eng.tokenizer().encode_ordinary(
        "PCIe Gen5 DMA overlaps sparse MoE expert reads from NVMe.",
    );
    let mut prompt = Vec::new();
    while prompt.len() < 32 {
        prompt.extend_from_slice(&base);
    }
    prompt.truncate(32);
    eng.capture_prefill_logits = true;
    let opts = GenOptions {
        max_tokens: 1,
        temperature: 0.0,
        top_p: 1.0,
        seed: 0,
        use_mtp: Some(false),
        reasoning_effort: None,
        prefix_breakpoints: Vec::new(),
    };
    let mut sink = |_: &GeneratedToken| true;
    eng.config.prefill_group_chunks = 1;
    let g1 = eng.generate_stream(&prompt, &opts, &mut sink).expect("chunk-major");
    let l1 = eng.last_prefill_logits.clone();
    eng.config.prefill_group_chunks = 2;
    let g2 = eng.generate_stream(&prompt, &opts, &mut sink).expect("layer-major");
    let l2 = eng.last_prefill_logits.clone();
    assert_eq!(g1.tokens, g2.tokens);
    assert_eq!(l1.len(), VOCAB);
    let mut max_diff = 0f32;
    for i in 0..VOCAB {
        max_diff = max_diff.max((l1[i] - l2[i]).abs());
    }
    println!("SMALL_GROUP_PARITY max_logit_diff={max_diff:.6}");
    assert!(max_diff < 1e-3, "small group prefill logit diff {max_diff}");
    // Release the first engine's VRAM/RAM before constructing the alt
    // cache-budget engine.
    let g2_tokens = g2.tokens.clone();
    drop(eng);
    // Cache-invariance: identical G=2 prefill on a fresh engine with a
    // different RAM budget and VRAM budget (ctx changes KV/scratch/hot
    // slots and wave tiering) must be bit-identical.
    let profile2 = dir.join(format!("engine_test_hot2_{}.bin", std::process::id()));
    let _ = std::fs::remove_file(&profile2);
    let config2 = EngineConfig {
        model_dir: nemochonk_model::test_checkpoint_dir(),
        ram_gb: 6.0,
        ctx: 8192,
        mtp: false,
        chunk_size: 16,
        profile_path: Some(profile2.clone()),
        prefill_group_chunks: 2,
        pld: false,
        ..EngineConfig::default()
    };
    let mut eng2 = Engine::new(config2).expect("engine2 init");
    eng2.capture_prefill_logits = true;
    let g2b = eng2
        .generate_stream(&prompt, &opts, &mut sink)
        .expect("layer-major alt cache budget");
    let l2b = eng2.last_prefill_logits.clone();
    assert_eq!(g2_tokens, g2b.tokens);
    assert_eq!(l2.len(), l2b.len());
    let mut max_diff_cache = 0f32;
    let mut bit_equal = true;
    for i in 0..VOCAB {
        max_diff_cache = max_diff_cache.max((l2[i] - l2b[i]).abs());
        if l2[i].to_bits() != l2b[i].to_bits() {
            bit_equal = false;
        }
    }
    println!(
        "SMALL_GROUP_CACHE_INVARIANCE max_logit_diff={max_diff_cache:.6} bit_equal={bit_equal}"
    );
    assert!(
        bit_equal,
        "G=2 prefill logits not bit-identical across cache budgets (max_diff {max_diff_cache})"
    );
    let _ = std::fs::remove_file(&profile);
    let _ = std::fs::remove_file(&profile2);
}

#[test]
fn greedy_parity_and_stochastic_mtp_determinism() {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp");
    std::fs::create_dir_all(&dir).ok();
    let profile = dir.join(format!("engine_test_hot_{}.bin", std::process::id()));
    let _ = std::fs::remove_file(&profile);
    let config = EngineConfig {
        model_dir: nemochonk_model::test_checkpoint_dir(),
        ram_gb: 4.0,
        ctx: 4096,
        mtp: true,
        chunk_size: 64,
        profile_path: Some(profile.clone()),
        ..EngineConfig::default()
    };
    let mut eng = Engine::new(config).expect("engine init");
    let prompt = eng.tokenizer().encode_ordinary(
        "Explain in 3 concise sentences why PCIe Gen5 helps MoE offloading on a 12 GB GPU.",
    );
    assert!(!prompt.is_empty());
    let mut sink = |_: &GeneratedToken| true;

    let greedy = GenOptions {
        max_tokens: 12,
        temperature: 0.0,
        top_p: 1.0,
        seed: 0,
        use_mtp: None,
        reasoning_effort: None,
        prefix_breakpoints: Vec::new(),
    };
    let plain = eng
        .generate_stream(&prompt, &GenOptions { use_mtp: Some(false), ..greedy.clone() }, &mut sink)
        .expect("plain greedy");
    let mtp = eng
        .generate_stream(&prompt, &GenOptions { use_mtp: Some(true), ..greedy }, &mut sink)
        .expect("mtp greedy");
    if mtp.tokens != plain.tokens {
        eprintln!("GREEDY_MISMATCH plain={:?} mtp={:?}", plain.tokens, mtp.tokens);
    }
    assert!(!mtp.used_mtp || mtp.tokens == plain.tokens);
    assert_eq!(plain.tokens, mtp.tokens, "greedy parity plain vs MTP");

    let stoch = GenOptions {
        max_tokens: 12,
        temperature: 0.8,
        top_p: 1.0,
        seed: 7,
        use_mtp: Some(true),
        reasoning_effort: None,
        prefix_breakpoints: Vec::new(),
    };
    let s1 = eng.generate_stream(&prompt, &stoch, &mut sink).expect("stoch 1");
    let s2 = eng.generate_stream(&prompt, &stoch, &mut sink).expect("stoch 2");
    assert!(s1.used_mtp, "stochastic MTP must stay enabled");
    assert_eq!(s1.tokens, s2.tokens, "stochastic MTP deterministic per seed");
    assert!(!s1.tokens.is_empty());

    // Exercise the W8A8 IMMA prefill path (rows >= 32, K % 128 == 0) on a
    // multi-chunk prompt and verify it runs cleanly and deterministically.
    eng.config.imma_prefill = true;
    let mut long_prompt = Vec::new();
    for _ in 0..4 {
        long_prompt.extend_from_slice(&prompt);
    }
    let imma_opts = GenOptions {
        max_tokens: 4,
        temperature: 0.0,
        top_p: 1.0,
        seed: 0,
        use_mtp: Some(false),
        reasoning_effort: None,
        prefix_breakpoints: Vec::new(),
    };
    let ia = eng
        .generate_stream(&long_prompt, &imma_opts, &mut sink)
        .expect("imma prefill run 1");
    let ib = eng
        .generate_stream(&long_prompt, &imma_opts, &mut sink)
        .expect("imma prefill run 2");
    assert_eq!(ia.tokens.len(), 4);
    assert_eq!(ia.tokens, ib.tokens, "imma prefill deterministic");
    eng.config.imma_prefill = false;
    let _ = std::fs::remove_file(&profile);
}

#[test]
fn spec_tree_encoding_and_walk_greedy() {
    let mut linear = SpecTree::new(10);
    let n1 = linear.push(0, 20);
    let n2 = linear.push(n1, 30);
    assert!(linear.is_linear());
    assert!(linear.to_tree_spec().is_none());
    let (path, acc, next) = linear.walk_greedy(&[20, 30, 99]);
    assert_eq!(path.as_slice(), &[0, 1, 2]);
    assert_eq!(acc.as_slice(), &[20, 30]);
    assert_eq!(next, 99);
    assert!(SpecTree::is_contiguous(&path));
    let _ = n2;

    // 2-branch tree: Branch A = 0->1->2->3, Branch B = 0->4->5
    let mut tr = SpecTree::new(100);
    let a1 = tr.push(0, 11);
    let a2 = tr.push(a1, 12);
    let _a3 = tr.push(a2, 13);
    let b1 = tr.push(0, 21);
    let _b2 = tr.push(b1, 22);
    assert!(!tr.is_linear());
    let spec = tr.to_tree_spec().expect("branching tree must emit TreeSpec");
    // parent_packed nibbles: [0]=F, [1]=0, [2]=1, [3]=2, [4]=0, [5]=4
    assert_eq!(spec.parent_packed & 0xF, 0xF);
    assert_eq!((spec.parent_packed >> 4) & 0xF, 0);
    assert_eq!((spec.parent_packed >> 8) & 0xF, 1);
    assert_eq!((spec.parent_packed >> 12) & 0xF, 2);
    assert_eq!((spec.parent_packed >> 16) & 0xF, 0);
    assert_eq!((spec.parent_packed >> 20) & 0xF, 4);
    // mask_packed bytes:
    // node 0: {0}=0x01, node 1: {0,1}=0x03, node 2: {0,1,2}=0x07,
    // node 3: {0,1,2,3}=0x0F, node 4: {0,4}=0x11, node 5: {0,4,5}=0x31
    assert_eq!(spec.mask_packed & 0xFF, 0x01);
    assert_eq!((spec.mask_packed >> 8) & 0xFF, 0x03);
    assert_eq!((spec.mask_packed >> 16) & 0xFF, 0x07);
    assert_eq!((spec.mask_packed >> 24) & 0xFF, 0x0F);
    assert_eq!((spec.mask_packed >> 32) & 0xFF, 0x11);
    assert_eq!((spec.mask_packed >> 40) & 0xFF, 0x31);

    // Branch B wins completely (0 -> 4 -> 5 -> 777)
    let (path_b, acc_b, next_b) = tr.walk_greedy(&[21, 99, 99, 99, 22, 777]);
    assert_eq!(path_b.as_slice(), &[0, 4, 5]);
    assert_eq!(acc_b.as_slice(), &[21, 22]);
    assert_eq!(next_b, 777);
    assert!(!SpecTree::is_contiguous(&path_b));
    assert_eq!(SpecTree::nodes_packed(&path_b), (4 << 4) | (5 << 8));
}

#[test]
fn argmax_top2_and_argmax_rows_match_reference() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let n = 65536usize;
    let rows = 8usize;
    let mut host = vec![0f32; rows * n];
    let expected_top1 = [7u32, 1234, 65535, 0, 32768, 4097, 8191, 50000];
    let expected_top2 = [19u32, 1235, 100, 1, 32767, 4096, 8192, 49999];
    for r in 0..rows {
        for i in 0..n {
            host[r * n + i] = -5.0 + ((i.wrapping_mul(17) ^ r.wrapping_mul(31)) % 100) as f32 * 0.01;
        }
        host[r * n + expected_top1[r] as usize] = 12.5;
        host[r * n + expected_top2[r] as usize] = 10.25;
    }
    let logits = cuda::DeviceBuf::alloc(rows * n * 4)?;
    logits.copy_from_host(unsafe {
        std::slice::from_raw_parts(host.as_ptr().cast(), rows * n * 4)
    })?;
    let out = cuda::DeviceBuf::alloc(256)?;

    // Check argmax_top2 on every row.
    for r in 0..rows {
        gpu.argmax_top2(logits.ptr() + (r * n * 4) as u64, n, out.ptr())?;
        gpu.compute.synchronize()?;
        let mut b = [0u8; 12];
        gpu.d2h(&mut b, out.ptr(), &gpu.compute)?;
        gpu.compute.synchronize()?;
        let id1 = u32::from_le_bytes(b[0..4].try_into().unwrap());
        let margin = f32::from_le_bytes(b[4..8].try_into().unwrap());
        let id2 = u32::from_le_bytes(b[8..12].try_into().unwrap());
        assert_eq!(id1, expected_top1[r], "top1 row {r}");
        assert_eq!(id2, expected_top2[r], "top2 row {r}");
        assert!((margin - 2.25).abs() < 1e-5, "margin row {r}: {margin}");
    }

    // Check argmax_rows for 1..=8 rows.
    for m in 1..=rows {
        gpu.argmax_rows(logits.ptr(), n, m, out.ptr())?;
        gpu.compute.synchronize()?;
        let mut b = vec![0u8; m * 4];
        gpu.d2h(&mut b, out.ptr(), &gpu.compute)?;
        gpu.compute.synchronize()?;
        for r in 0..m {
            let got = u32::from_le_bytes(b[r * 4..(r + 1) * 4].try_into().unwrap());
            assert_eq!(got, expected_top1[r], "argmax_rows m={m} row={r}");
        }
    }
    Ok(())
}

#[test]
fn spec_verify_multi_matches_target_distribution_k1_to_k7() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let n = 4096usize;
    let logits_dev = cuda::DeviceBuf::alloc(8 * n * 4)?;
    let draft_probs_dev = cuda::DeviceBuf::alloc(7 * n * 4)?;
    let ws_dev = cuda::DeviceBuf::alloc(n * 4)?;
    let out_dev = cuda::DeviceBuf::alloc(8)?;

    // Construct clean peaked target & draft distributions so rows 0..accept_target
    // match (p == q == 1 at draft[r]) and row accept_target diverges (p[alt] == 1).
    for k in [1usize, 4, 5, 7] {
        for accept_target in [0usize, k / 2, k] {
            let mut logits = vec![-20.0f32; (k + 1) * n];
            let mut q_probs = vec![0.0f32; k * n];
            let drafts: Vec<u32> = (0..k).map(|i| (100 + i * 17) as u32).collect();
            let alt_tok = 2048u32;
            let bonus_tok = 3072u32;
            for r in 0..k {
                q_probs[r * n + drafts[r] as usize] = 1.0;
                if r < accept_target {
                    logits[r * n + drafts[r] as usize] = 20.0;
                } else {
                    logits[r * n + alt_tok as usize] = 20.0;
                }
            }
            logits[k * n + bonus_tok as usize] = 20.0;
            logits_dev.copy_from_host(unsafe {
                std::slice::from_raw_parts(logits.as_ptr().cast(), logits.len() * 4)
            })?;
            draft_probs_dev.copy_from_host(unsafe {
                std::slice::from_raw_parts(q_probs.as_ptr().cast(), q_probs.len() * 4)
            })?;
            gpu.spec_verify_multi(
                logits_dev.ptr(),
                draft_probs_dev.ptr(),
                &drafts,
                n,
                n,
                0,
                1.0,
                1.0,
                12345,
                (k * 10 + accept_target) as u64,
                ws_dev.ptr(),
                out_dev.ptr(),
            )?;
            gpu.compute.synchronize()?;
            let mut res = [0u8; 8];
            out_dev.copy_to_host(&mut res)?;
            let accepted = i32::from_le_bytes(res[0..4].try_into().unwrap()) as usize;
            let next_tok = u32::from_le_bytes(res[4..8].try_into().unwrap());
            assert_eq!(accepted, accept_target, "k={k} accept_target={accept_target}");
            let expected_next = if accept_target == k { bonus_tok } else { alt_tok };
            assert_eq!(next_tok, expected_next, "k={k} accept_target={accept_target}");
        }
    }
    Ok(())
}

#[test]
fn tree_forward_and_kv_compaction_match_linear_branches() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp");
    std::fs::create_dir_all(&dir).ok();
    let profile = dir.join(format!("tree_parity_{}.bin", std::process::id()));
    let _ = std::fs::remove_file(&profile);
    let mut eng = Engine::new(EngineConfig {
        model_dir: nemochonk_model::test_checkpoint_dir(),
        ram_gb: 4.0,
        ctx: 4096,
        mtp: true,
        chunk_size: 256,
        profile_path: Some(profile.clone()),
        ..EngineConfig::default()
    })?;
    eng.suppress_profile_save();
    let lay = eng.scratch.layout;

    let read_all_logits = |e: &Engine, rows: usize| -> EResult<Vec<f32>> {
        let mut bytes = vec![0u8; rows * VOCAB * 4];
        e.gpu.d2h(&mut bytes, e.scratch.p(lay.logits), &e.gpu.compute)?;
        e.gpu.compute.synchronize()?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    };

    // 2-branch tree: Branch A = [t0, a1, a2, a3], Branch B = [t0, b1, b2],
    // followed by continuation token `t_cont` after compacting Branch B.
    let mut tr = SpecTree::new(447);
    let a1 = tr.push(0, 924);
    let a2 = tr.push(a1, 13401);
    let _a3 = tr.push(a2, 815);
    let b1 = tr.push(0, 1200);
    let _b2 = tr.push(b1, 2500);
    let tree_spec = tr.to_tree_spec().unwrap();
    let branch_a = [447u32, 924, 13401, 815];
    let branch_b = [447u32, 1200, 2500];
    let t_cont = 777u32;

    // Test BOTH dense (pos0 = 16 < 2048) AND sparse top-2048 (pos0 = 2056 >= 2048).
    for base_pos in [16usize, 2056usize] {
        let prefix_toks: Vec<u32> = (0..base_pos)
            .map(|i| 300 + ((i * 37) % 1000) as u32)
            .collect();

        let prefill_prefix = |e: &mut Engine| -> EResult<()> {
            e.reset_sequence(false)?;
            e.prefix.stable_math = true;
            let mut pos = 0usize;
            while pos < prefix_toks.len() {
                let m = e.chunk_size.min(prefix_toks.len() - pos);
                e.gather_embed(&prefix_toks[pos..pos + m], e.scratch.p(lay.embed))?;
                e.run_main_forward(m, pos, false, LogitsMode::None, false, None)?;
                pos += m;
            }
            Ok(())
        };

        // 1) Reference Branch A linear forward.
        prefill_prefix(&mut eng)?;
        eng.gather_embed(&branch_a, eng.scratch.p(lay.embed))?;
        eng.run_main_forward(4, base_pos, false, LogitsMode::AllRows { greedy: true }, false, None)?;
        let ref_a = read_all_logits(&eng, 4)?;

        // 2) Reference Branch B linear forward + continuation token.
        prefill_prefix(&mut eng)?;
        eng.gather_embed(&branch_b, eng.scratch.p(lay.embed))?;
        eng.run_main_forward(3, base_pos, false, LogitsMode::AllRows { greedy: true }, false, None)?;
        let ref_b = read_all_logits(&eng, 3)?;
        eng.gather_embed(&[t_cont], eng.scratch.p(lay.embed))?;
        eng.run_main_forward(1, base_pos + 3, false, LogitsMode::LastRow, false, None)?;
        let ref_cont = read_all_logits(&eng, 1)?;

        // 3) Single 6-node Tree forward + in-place Branch B compaction + continuation token!
        prefill_prefix(&mut eng)?;
        eng.gather_embed(&tr.tokens[..6], eng.scratch.p(lay.embed))?;
        eng.run_main_forward(6, base_pos, true, LogitsMode::AllRows { greedy: true }, false, Some(tree_spec))?;
        let tree_logits = read_all_logits(&eng, 6)?;

        let compare = |a: &[f32], b: &[f32]| {
            let mut max_d = 0f32;
            let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
            let (mut arg_a, mut best_a) = (0usize, f32::NEG_INFINITY);
            let (mut arg_b, mut best_b) = (0usize, f32::NEG_INFINITY);
            for v in 0..VOCAB {
                let xa = a[v];
                let xb = b[v];
                max_d = max_d.max((xa - xb).abs());
                dot += (xa as f64) * (xb as f64);
                na += (xa as f64) * (xa as f64);
                nb += (xb as f64) * (xb as f64);
                if xa > best_a { best_a = xa; arg_a = v; }
                if xb > best_b { best_b = xb; arg_b = v; }
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            (cos, max_d, arg_a, arg_b)
        };

        // Compare all 4 Branch A nodes (0, 1, 2, 3) and Branch B nodes (4, 5).
        for (r, node) in [(0, 0), (1, 1), (2, 2), (3, 3)] {
            let (cos, max_d, aa, ab) = compare(
                &tree_logits[node * VOCAB..(node + 1) * VOCAB],
                &ref_a[r * VOCAB..(r + 1) * VOCAB],
            );
            assert!(max_d == 0.0 && aa == ab,
                "base_pos={base_pos} branch A node={node} cos={cos} max_diff={max_d}");
        }
        for (r, node) in [(1, 4), (2, 5)] {
            let (cos, max_d, aa, ab) = compare(
                &tree_logits[node * VOCAB..(node + 1) * VOCAB],
                &ref_b[r * VOCAB..(r + 1) * VOCAB],
            );
            assert!(max_d == 0.0 && aa == ab,
                "base_pos={base_pos} branch B node={node} cos={cos} max_diff={max_d}");
        }

        // Compact Branch B [0, 4, 5] (note: node 5 == mv - 1, so live GDP state is ALREADY node 5!).
        eng.compact_winning_path(base_pos, &[0, 4, 5])?;
        eng.gather_embed(&[t_cont], eng.scratch.p(lay.embed))?;
        eng.run_main_forward(1, base_pos + 3, false, LogitsMode::LastRow, false, None)?;
        let got_cont = read_all_logits(&eng, 1)?;
        let (cos, max_cont, aa, ab) = compare(&got_cont, &ref_cont);
        assert!(
            max_cont == 0.0 && aa == ab,
            "base_pos={base_pos} post-compaction continuation cos={cos} max_diff={max_cont}"
        );
    }

    let _ = std::fs::remove_file(&profile);
    Ok(())
}

#[test]
fn dynamic_topk_routing_renormalizes_protects_top_and_piggybacks() {
    use crate::forward::apply_dynamic_topk_routing;
    // Two tokens in one batch (rows=2, TOPK=10).
    // Resident set: experts 0..100 are in VRAM/RAM; experts >= 100 are NvmeOnly.
    let mut ids = [0i32; 2 * TOPK];
    let mut w = [0.0f32; 2 * TOPK];
    // Token 0:
    //   rank 0: e=101 (NVMe, share=0.25 -> protected by min_rank AND >= threshold)
    //   rank 1: e=1   (res,  share=0.20)
    //   rank 2: e=2   (res,  share=0.15)
    //   rank 3: e=102 (NVMe, share=0.12 -> kept because >= 0.10)
    //   rank 4: e=3   (res,  share=0.08)
    //   rank 5: e=103 (NVMe, share=0.06 -> DROPPED!)
    //   rank 6: e=4   (res,  share=0.05)
    //   rank 7: e=104 (NVMe, share=0.04 -> DROPPED!)
    //   rank 8: e=105 (NVMe, share=0.03 -> DROPPED, then PIGGYBACKED by token 1? No, test 102!)
    //   rank 9: e=106 (NVMe, share=0.02 -> DROPPED!)
    let t0_ids = [101, 1, 2, 102, 3, 103, 4, 104, 105, 106];
    let t0_shares = [0.25, 0.20, 0.15, 0.12, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02];
    // Token 1:
    //   rank 0: e=105 (NVMe, share=0.30 -> KEPT -> forces e=105 to be fetched, so token 0 MUST piggyback e=105!)
    //   rank 1..8: resident
    //   rank 9: e=200 (NVMe, share=0.03 -> DROPPED!)
    let t1_ids = [105, 10, 11, 12, 13, 14, 15, 16, 17, 200];
    let t1_shares = [0.30, 0.15, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03];
    for r in 0..TOPK {
        ids[r] = t0_ids[r];
        w[r] = t0_shares[r] * 3.16;
        ids[TOPK + r] = t1_ids[r];
        w[TOPK + r] = t1_shares[r] * 3.16;
    }
    let (keep, eff, dropped, mass_sum, pruned_toks) =
        apply_dynamic_topk_routing(2, &ids, &w, 0.10, 6, 2, 0.40, |e| e < 100);

    // Token 0: 101 kept (rank 0), 102 kept (>=0.10), 105 PIGGYBACKED via token 1!
    // Dropped on token 0: 103 (r=5), 104 (r=7), 106 (r=9) => 3 dropped, 7 kept.
    assert!(keep[0] && keep[3] && keep[8], "t0 must keep 101, 102, and piggybacked 105");
    assert!(!keep[5] && !keep[7] && !keep[9], "t0 must drop 103, 104, 106");
    // Token 1: 105 kept (rank 0), 200 dropped (r=9).
    assert!(keep[TOPK] && !keep[TOPK + 9]);
    assert_eq!(dropped, 4);
    assert_eq!(pruned_toks, 2);
    assert!((mass_sum - (0.06 + 0.04 + 0.02 + 0.03)).abs() < 1e-5);
    // Exact weight-sum preservation (3.16) on BOTH tokens!
    let s0: f32 = eff[..TOPK].iter().sum();
    let s1: f32 = eff[TOPK..2 * TOPK].iter().sum();
    assert!((s0 - 3.16).abs() < 1e-5, "t0 sum={s0}");
    assert!((s1 - 3.16).abs() < 1e-5, "t1 sum={s1}");
    assert_eq!(eff[5], 0.0);
    assert_eq!(eff[TOPK + 9], 0.0);

    // Verify k_min floor prevents dropping below k_min even if all tail slots are NVMe.
    let all_nvme = [200, 201, 202, 203, 204, 205, 206, 207, 208, 209];
    let uniform = [0.316f32; TOPK];
    let (keep_u, _, dropped_u, _, _) =
        apply_dynamic_topk_routing(1, &all_nvme, &uniform, 0.50, 7, 2, 1.0, |_| false);
    assert_eq!(dropped_u, 3);
    assert_eq!(keep_u.iter().filter(|&&k| k).count(), 7);
}

#[test]
fn coarse_fine_indexer_exact_below_cutoff_and_finds_planted_needle_at_1m() -> EResult<()> {
    use std::time::Instant;

    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let qn = 256usize;
    let n_keys = 1_048_576usize;
    let pos0 = n_keys - qn;
    let max_sel = 1536usize;

    // 1. Exact identity check when total_blks <= max_sel (e.g. n_keys = 32_768 = 1024 blocks <= 1536).
    {
        let nk = 32_768usize;
        let p0 = nk - qn;
        let q_idx = fixture_bf16(qn * 512)?;
        let w_h = fixture_bf16(qn * 4)?;
        let mut init_k = vec![0u8; nk * 132];
        let mut s = 9876543u32;
        for row in 0..nk {
            for b in 0..128 {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                init_k[row * 132 + b] = ((s >> 24) as u8) & 0x3f;
            }
            init_k[row * 132 + 128..row * 132 + 132].copy_from_slice(&0.01f32.to_le_bytes());
        }
        let k_cache = upload(&init_k)?;
        let k_coarse = cuda::DeviceBuf::alloc(nk.div_ceil(32) * 132)?;
        gpu.dsa_indexer_coarse_pool32(k_cache.ptr(), k_coarse.ptr(), 0, nk, nk)?;
        let ws = cuda::DeviceBuf::alloc(74_448_896)?;
        let aux = cuda::DeviceBuf::alloc(qn * 512 * 4)?;
        let out_exact = cuda::DeviceBuf::alloc(qn * 2048 * 4)?;
        let out_cf = cuda::DeviceBuf::alloc(qn * 2048 * 4)?;
        let cap = 6016usize;
        let split_cnt = ws.ptr() + (qn * 6 * cap * 8) as u64;
        gpu.indexer_qmma_stream_topk(
            q_idx.ptr(), w_h.ptr(), k_cache.ptr(), nk, p0, qn, 6, cap,
            ws.ptr(), split_cnt, aux.ptr(), out_exact.ptr(),
        )?;
        gpu.indexer_qmma_coarse_fine_topk(
            q_idx.ptr(), w_h.ptr(), k_cache.ptr(), k_coarse.ptr(), nk, p0, qn,
            max_sel, ws.ptr(), ws.len(), aux.ptr(), out_cf.ptr(),
        )?;
        let a = download(&gpu, &out_exact)?;
        let b = download(&gpu, &out_cf)?;
        assert_eq!(a, b, "coarse-fine must be bitwise identical to stream_topk when total_blks <= max_sel");
    }

    // 2. Full 1M (1,048,576 keys) planted-needle + speed check vs exact stream_topk!
    let q_idx_h: Vec<u16> = (0..qn * 512)
        .map(|i| nemochonk_model::codebooks::f32_to_bf16_bits(if i % 128 < 64 { 0.5 } else { -0.5 }))
        .collect();
    let w_h_h: Vec<u16> = vec![nemochonk_model::codebooks::f32_to_bf16_bits(1.0); qn * 4];
    let q_idx = upload(&q_idx_h)?;
    let w_h = upload(&w_h_h)?;
    let k_cache = cuda::DeviceBuf::alloc(n_keys * 132)?;
    let k_coarse = cuda::DeviceBuf::alloc(n_keys.div_ceil(32) * 132)?;
    let mut tile = vec![0u8; 4096 * 132];
    let mut s = 1234567u32;
    for row in 0..4096 {
        for b in 0..128 {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            tile[row * 132 + b] = (((s >> 24) as u8) & 0x1f) | (((s >> 16) as u8) & 0x80);
        }
        tile[row * 132 + 128..row * 132 + 132].copy_from_slice(&0.005f32.to_le_bytes());
    }
    for c in 0..256 {
        gpu.h2d(k_cache.ptr() + (c * 4096 * 132) as u64, &tile, &gpu.compute)?;
    }
    // Plant a strong needle cluster (16 tokens) deep in the middle at pos 524_288 (block 16384)!
    let needle_pos = 524_288usize;
    let mut needle = vec![0u8; 16 * 132];
    for row in 0..16 {
        for b in 0..128 {
            // FP8 E4M3 0x38 = +1.0, 0xb8 = -1.0 -> strongly aligned with q_idx!
            needle[row * 132 + b] = if b < 64 { 0x38 } else { 0xb8 };
        }
        needle[row * 132 + 128..row * 132 + 132].copy_from_slice(&0.2f32.to_le_bytes());
    }
    gpu.h2d(k_cache.ptr() + (needle_pos * 132) as u64, &needle, &gpu.compute)?;
    gpu.dsa_indexer_coarse_pool32(k_cache.ptr(), k_coarse.ptr(), 0, n_keys, n_keys)?;

    let ws = cuda::DeviceBuf::alloc(74_448_896)?;
    let aux = cuda::DeviceBuf::alloc(qn * 512 * 4)?;
    let out_cf = cuda::DeviceBuf::alloc(qn * 2048 * 4)?;
    gpu.indexer_qmma_coarse_fine_topk(
        q_idx.ptr(), w_h.ptr(), k_cache.ptr(), k_coarse.ptr(), n_keys, pos0, qn,
        max_sel, ws.ptr(), ws.len(), aux.ptr(), out_cf.ptr(),
    )?;
    let got: Vec<i32> = download(&gpu, &out_cf)?
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    // Every query must retrieve all 16 planted needle tokens inside top-2048!
    for q in [0usize, 15, 127, 255] {
        let row = &got[q * 2048..(q + 1) * 2048];
        let hits = (needle_pos..needle_pos + 16)
            .filter(|&p| row.contains(&(p as i32)))
            .count();
        assert_eq!(hits, 16, "query {q} missed planted 1M needle tokens (hits={hits}/16)");
    }

    // Timing comparison at 1M!
    let iters = 8;
    let t0 = Instant::now();
    for _ in 0..iters {
        gpu.indexer_qmma_coarse_fine_topk(
            q_idx.ptr(), w_h.ptr(), k_cache.ptr(), k_coarse.ptr(), n_keys, pos0, qn,
            max_sel, ws.ptr(), ws.len(), aux.ptr(), out_cf.ptr(),
        )?;
    }
    gpu.compute.synchronize()?;
    let cf_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let t1 = Instant::now();
    let cap = 6016usize;
    let split_cnt = ws.ptr() + (qn * 6 * cap * 8) as u64;
    for _ in 0..iters {
        gpu.indexer_qmma_stream_topk(
            q_idx.ptr(), w_h.ptr(), k_cache.ptr(), n_keys, pos0, qn, 6, cap,
            ws.ptr(), split_cnt, aux.ptr(), out_cf.ptr(),
        )?;
    }
    gpu.compute.synchronize()?;
    let ex_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    println!(
        "[1M-IDX] coarse_fine={cf_ms:.3} ms vs exact_stream={ex_ms:.3} ms ({:.2}x speedup!)",
        ex_ms / cf_ms
    );
    assert!(cf_ms < ex_ms * 0.35, "expected >= 3x speedup at 1M (got cf={cf_ms:.3} vs ex={ex_ms:.3})");
    Ok(())
}
