use super::*;
use crate::{
    tests::ENGINE_TEST_LOCK, ChatMessage, Engine, GenFinish, GenOptions, Generation, RenderRequest,
};
use std::fs;
use std::io::{Seek, SeekFrom, Write};
use std::path::PathBuf;

struct TestDir(PathBuf);
impl TestDir {
    fn new(name: &str) -> Self {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tmp")
            .join(format!("prefix-{name}-{}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn pressure_evicts_oldest_first_and_never_borrows_the_safety_floor() {
    let mut cache = PrefixCache::default();
    for n in [1, 2] {
        cache.host.push_back(Parked {
            history: History::default(),
            kv: KvPrefix {
                frontier: n,
                data: vec![0; 1024],
            },
        });
    }
    let avail = std::cell::Cell::new(HOST_FLOOR);
    assert!(cache.admit_with(1024, || avail.replace(avail.get() + 1024)));
    assert_eq!(cache.host.len(), 1);
    assert_eq!(cache.host[0].kv.frontier, 2);
    cache.live.images.push_back(Arc::new(StateImage {
        frontier: 1,
        recurrent: vec![0; 1024],
        last_h_final: None,
    }));
    assert!(!cache.admit_with(1024, || HOST_FLOOR + 1023));
    assert!(cache.host.is_empty() && cache.live.images.is_empty());
}

#[test]
fn compatibility_and_disabled_tiers() -> EResult<()> {
    let dir = TestDir::new("disabled");
    let mut cfg = EngineConfig {
        mtp: true,
        prefix_cache_mib: 0,
        prefix_cache_dir: Some(dir.0.join("unused")),
        ..EngineConfig::default()
    };
    let live = PrefixCache::new(&cfg, b"a")?;
    assert_eq!(live.budget, 0);
    assert!(live.disk.is_none());
    let a = Key::new(&live.model, &cfg, true);
    assert!(a != Key::new(&live.model, &cfg, false));
    assert!(a != Key::new(&PrefixCache::new(&cfg, b"b")?.model, &cfg, true));
    cfg.imma_prefill = true;
    assert!(a != Key::new(&live.model, &cfg, true));
    cfg.imma_prefill = false;
    cfg.ctx *= 2;
    assert!(a != Key::new(&live.model, &cfg, true));
    cfg.no_prefix_cache = true;
    cfg.prefix_cache_mib = 1024;
    let none = PrefixCache::new(&cfg, b"a")?;
    assert!(none.disk.is_none() && none.budget == 0 && !none.active);
    assert!(!dir.0.join("unused").exists());
    Ok(())
}

#[test]
fn disk_capacity_evicts_the_least_recently_used_checkpoint() -> EResult<()> {
    let dir = TestDir::new("lru");
    let mut disk = disk::Disk::open(&dir.0, 0.07, 16)?;
    let key = Key::default();
    let image = StateImage {
        frontier: 1,
        recurrent: vec![3; state::state_bytes()],
        last_h_final: None,
    };
    let kv = KvPrefix {
        frontier: 1,
        data: vec![7; key.kv_bytes(1)],
    };
    disk.save(key, &[7], &image, &kv)?;
    disk.save(key, &[8], &image, &kv)?;
    let (name, _) = disk.candidates(key, &[7, 10], 0).pop().unwrap();
    assert!(disk.load(name, key, &[7]).is_some());
    disk.save(key, &[9], &image, &kv)?;
    let reopened = disk::Disk::open(&dir.0, 0.07, 16)?;
    assert!(reopened.contains(key, &[7]));
    assert!(!reopened.contains(key, &[8]));
    assert!(reopened.contains(key, &[9]));
    let bytes = fs::read_dir(&dir.0)?
        .map(|e| e.unwrap().metadata().unwrap().len())
        .sum::<u64>();
    assert!(bytes <= 70_000_000);
    Ok(())
}

/// Exercise the production fork addresses and the M=1 serial GDP reduction
/// without loading a model (also run under both sanitizer tools).
#[test]
fn tail_snapshot_matches_independent_single_rows() -> EResult<()> {
    use crate::scratch::Scratch;
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let states = StateManager::new(&gpu, 16, false)?;
    let scratch = Scratch::alloc(8, 16, 1)?;
    let lay = scratch.layout;
    assert!(lay.indexer_bytes >= GDP_LAYER_BYTES);
    let bf16: Vec<u8> = (0..4 * 9216)
        .flat_map(|j| {
            let x = ((j * 17 % 127) as f32 - 63.) / 128.;
            ((x.to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect();
    let p = |off| scratch.p(off);
    for (off, cols) in [
        (lay.gdp_q_conv, 3072),
        (lay.gdp_k_conv, 9216),
        (lay.gdp_v_conv, 4608),
        (lay.gdp_gate, 1536),
    ] {
        gpu.h2d(p(off), &bf16[..4 * cols * 2], &gpu.compute)?;
    }
    gpu.zero_f32(p(lay.gdp_decay), 4 * 24)?;
    gpu.zero_f32(p(lay.gdp_beta), 4 * 72)?;
    gpu.zero_f32(states.raw_state().ptr(), states.state_len_bytes() / 4)?;
    let base = states.gdp_ptr(0).s;
    let tmp = p(lay.dense_h);
    gpu.d2d(tmp, base, GDP_LAYER_BYTES, &gpu.compute)?;
    let delta = |ptr, i: usize, count| {
        gpu.gdp_recurrent(
            p(lay.gdp_q_conv) + (i * 3072 * 2) as u64,
            p(lay.gdp_k_conv) + (i * 9216 * 2) as u64,
            p(lay.gdp_v_conv) + (i * 4608 * 2) as u64,
            p(lay.gdp_gate) + (i * 1536 * 2) as u64,
            p(lay.gdp_decay) + (i * 24 * 4) as u64,
            p(lay.gdp_beta) + (i * 72 * 4) as u64,
            p(lay.gdp_q_conv),
            p(lay.gdp_q_conv),
            p(lay.gdp_q_conv),
            ptr,
            0,
            p(lay.gdp_z),
            count,
            true,
            false,
        )
    };
    let mut capture = TailCapture::new()?;
    capture.arm(4);
    delta(tmp, 0, 3)?;
    for i in 0..state::GDP_LAYERS {
        capture.save_layer(&gpu, i, tmp)?;
    }
    for i in 0..3 {
        delta(base, i, 1)?;
    }
    let mut reference = vec![0; GDP_LAYER_BYTES];
    gpu.d2h(&mut reference, base, &gpu.compute)?;
    gpu.compute.synchronize()?;
    assert!(reference.iter().any(|&b| b != 0));
    let stored = capture.finish()?;
    for layer in stored.chunks_exact(GDP_LAYER_BYTES) {
        assert!(layer == reference);
    }
    Ok(())
}

/// Isolated, no model. Check all 45 strided planes, including the invalid
/// shifted MTP row, both sides of a disk restart and every byte of GDP.
#[test]
fn disk_restart_restore_and_corruption() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TestDir::new("disk");
    let cfg = EngineConfig {
        ctx: 2051,
        mtp: true,
        prefix_cache_dir: Some(dir.0.clone()),
        ..EngineConfig::default()
    };
    let gpu = Gpu::new()?;
    let state = StateManager::new(&gpu, cfg.ctx, true)?;
    let h = nemochonk_cuda::DeviceBuf::alloc(HIDDEN_BYTES)?;
    let ids: Vec<u32> = (10..=2040).collect();
    let f = ids.len() - 1;
    let mut cache = PrefixCache::new(&cfg, b"test")?;
    assert!(cache.begin(&gpu, &state, &cfg, &ids, true)?.is_none());
    let raw: Vec<u8> = (0..state.kv_len_bytes())
        .map(|i| ((i * 17 + i / 83) % 251) as u8)
        .collect();
    state.raw_kv().copy_from_host(&raw)?;
    state
        .raw_state()
        .copy_from_host(&vec![37; state.state_len_bytes()])?;
    h.copy_from_host(&[42; HIDDEN_BYTES])?;
    cache.save(&gpu, &state, &ids[..f], h.ptr(), false)?;
    cache.persist(&gpu, &state)?;
    drop(cache);
    state
        .raw_state()
        .copy_from_host(&vec![0; state.state_len_bytes()])?;
    state.raw_kv().copy_from_host(&vec![0; raw.len()])?;
    let mut restart = PrefixCache::new(&cfg, b"test")?;
    assert!(restart.begin(&gpu, &state, &cfg, &ids, false)?.is_none());
    let mut fork = ids.clone();
    fork[f - 1] += 1;
    assert!(restart.begin(&gpu, &state, &cfg, &fork, true)?.is_none());
    let (tier, image) = restart.begin(&gpu, &state, &cfg, &ids, true)?.unwrap();
    assert_eq!(tier, PrefixTier::Disk);
    assert_eq!((image.frontier, image.mtp_pos()), (f, f - 1));
    assert_eq!(image.last_h_final.as_deref(), Some(&[42; HIDDEN_BYTES][..]));
    let mut gdp = vec![0; state.state_len_bytes()];
    state.raw_state().copy_to_host(&mut gdp)?;
    assert!(gdp.iter().all(|&b| b == 37));
    let mut got = vec![0; raw.len()];
    state.raw_kv().copy_to_host(&mut got)?;
    for (i, ptr) in state.kv_planes().enumerate() {
        let offset = (ptr - state.raw_kv().ptr()) as usize;
        let width = KV_WIDTHS[i % 5];
        let bytes = (f - usize::from(i >= 40)) * width;
        assert!(
            got[offset..offset + bytes] == raw[offset..offset + bytes],
            "wrong KV plane {i}"
        );
        assert!(got[offset + bytes..offset + cfg.ctx * width]
            .iter()
            .all(|&b| b == 0));
    }
    let path = fs::read_dir(&dir.0)?.next().unwrap()?.path();
    let mut file = fs::OpenOptions::new().write(true).open(&path)?;
    file.seek(SeekFrom::Start(65536))?;
    file.write_all(&[123])?;
    file.sync_all()?;
    let mut damaged = PrefixCache::new(&cfg, b"test")?;
    assert!(damaged.begin(&gpu, &state, &cfg, &ids, true)?.is_none());
    assert!(!path.exists());
    Ok(())
}

fn generate(
    engine: &mut Engine,
    ids: &[u32],
    opts: &GenOptions,
) -> EResult<(Generation, Vec<f32>)> {
    engine.capture_prefill_logits = true;
    let g = engine.generate_stream(ids, opts, &mut |_| true)?;
    Ok((g, std::mem::take(&mut engine.last_prefill_logits)))
}

fn valid_kv(e: &Engine, f: usize) -> EResult<Vec<u8>> {
    let mut all = vec![0; e.states.kv_len_bytes()];
    e.gpu.compute.synchronize()?;
    e.states.raw_kv().copy_to_host(&mut all)?;
    let mut valid = Vec::new();
    for (i, ptr) in e.states.kv_planes().enumerate() {
        let start = (ptr - e.states.raw_kv().ptr()) as usize;
        let rows = f - usize::from(i / 5 == DSA_MAIN_LAYERS);
        valid.extend_from_slice(&all[start..start + rows * KV_WIDTHS[i % 5]]);
    }
    Ok(valid)
}

fn prompt_image(e: &Engine, f: usize) -> Arc<StateImage> {
    e.prefix
        .live
        .images
        .iter()
        .find(|i| i.frontier == f)
        .unwrap()
        .clone()
}

#[track_caller]
fn same_image(a: &StateImage, b: &StateImage) {
    assert_eq!(a.frontier, b.frontier);
    for (layer, (x, y)) in a
        .recurrent
        .chunks_exact(GDP_LAYER_BYTES)
        .zip(b.recurrent.chunks_exact(GDP_LAYER_BYTES))
        .enumerate()
    {
        let diffs = |from: usize, to: usize| {
            x[from..to]
                .iter()
                .zip(&y[from..to])
                .filter(|(x, y)| x != y)
                .count()
        };
        let split = state::S_ELEMS * 4;
        assert!(
            x == y,
            "F={} GDP layer {layer}: S bytes differ by {}, conv by {}",
            a.frontier,
            diffs(0, split),
            diffs(split, GDP_LAYER_BYTES)
        );
    }
    assert!(
        a.last_h_final == b.last_h_final,
        "hidden state at F={}",
        a.frontier
    );
}

#[track_caller]
fn same(a: &(Generation, Vec<f32>), b: &(Generation, Vec<f32>)) {
    assert_eq!(a.1.len(), crate::scratch::VOCAB);
    assert_eq!(a.1.len(), b.1.len());
    if let Some((i, (x, y))) =
        a.1.iter()
            .zip(&b.1)
            .enumerate()
            .find(|(_, (x, y))| x.to_bits() != y.to_bits())
    {
        panic!("different prefill logit at {i}: {x} vs {y}");
    }
    assert_eq!(a.0.tokens, b.0.tokens);
}

fn fresh(e: &mut Engine, ids: &[u32], opts: &GenOptions) -> EResult<(Generation, Vec<f32>)> {
    e.prefix.invalidate();
    e.prefix.host.clear();
    let result = generate(e, ids, opts)?;
    assert_eq!((result.0.cached_tokens, result.0.cache_tier), (0, None));
    Ok(result)
}

#[test]
fn active_kv_model_logits_tokens_and_tiers() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TestDir::new("active");
    let ids: Vec<_> = (0..2113).map(|i| (i * 41) % 25000 + 1000).collect();
    for mtp in [false, true] {
        let run = |active| -> EResult<Vec<(Generation, Vec<f32>)>> {
            let mut e = Engine::new(EngineConfig {
                ram_gb: 4.,
                ctx: 131072,
                kv_ram_active: active,
                mtp,
                cuda_graphs: true,
                profile_path: Some(dir.0.join("unused.bin")),
                ..Default::default()
            })?;
            e.suppress_profile_save();
            let mut results = Vec::new();
            for fast in [false, true] {
                e.config.imma_prefill = fast;
                for (len, graphs) in [(127, false), (2048, true), (ids.len(), true)] {
                    e.graphs.enabled = graphs;
                    for temperature in [0., 0.8] {
                        let opts = GenOptions {
                            max_tokens: 7,
                            temperature,
                            seed: 42,
                            ..Default::default()
                        };
                        let result = fresh(&mut e, &ids[..len], &opts)?;
                        assert_eq!(result.0.used_mtp, mtp);
                        assert!(!result.0.tokens.is_empty());
                        results.push(result);
                    }
                }
                // Stable prefix math deliberately bypasses block graphs.
                // Fast generation must have captured more than MTP tails.
                if fast {
                    assert!(e.graphs.count() > 6);
                }
                let opts = GenOptions { max_tokens: 5, seed: 17, ..Default::default() };
                let mut follow = ids.clone();
                follow.extend([3456, 6789, 9234]);
                let live = generate(&mut e, &follow, &opts)?;
                assert_eq!(live.0.cache_tier, Some(PrefixTier::Live));
                assert_eq!(live.0.cached_tokens, ids.len());
                results.push(live);
                generate(&mut e, &[42, 73, 98], &opts)?;
                let swap = generate(&mut e, &follow, &opts)?;
                assert_eq!(swap.0.cache_tier, Some(PrefixTier::Host));
                assert_eq!(swap.0.cached_tokens, follow.len() - 1);
                results.push(swap);
            }
            // Reopen the disk index with no live or parked state. Both
            // placements read the same checkpoint written by the first run.
            e.config.prefix_cache_dir = Some(dir.0.join(format!("disk-{mtp}")));
            let header = e.store.header().encode();
            let opts = GenOptions { max_tokens: 6, seed: 42, temperature: 0.8, ..Default::default() };
            if !active {
                e.prefix = PrefixCache::new(&e.config, &header)?;
                generate(&mut e, &ids, &opts)?;
            }
            e.prefill_tokens(&[62, 49, 70])?;
            e.prefix = PrefixCache::new(&e.config, &header)?;
            let disk = generate(&mut e, &ids, &opts)?;
            assert_eq!(disk.0.cache_tier, Some(PrefixTier::Disk));
            assert_eq!(disk.0.cached_tokens, ids.len() - 1);
            results.push(disk);
            assert_eq!(e.cache_stats.nvme_resubmits, 0);
            Ok(results)
        };
        let device = run(false)?;
        let host = run(true)?;
        assert_eq!(device.len(), host.len());
        for (a, b) in device.iter().zip(&host) {
            same(a, b);
        }
    }
    Ok(())
}

#[test]
fn active_kv_disk_packed_bytes_bidirectional() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TestDir::new("packed");
    let gpu = Gpu::new()?;
    let ctx = 2051;
    let source = StateManager::new(&gpu, ctx, true)?;
    let host = StateManager::allocate(&gpu, ctx, true, true, None)?;
    let cfg = EngineConfig { ctx, mtp: true, prefix_cache_dir: Some(dir.0.clone()), ..Default::default() };
    let key = Key::new(&[13; 32], &cfg, true);
    assert!(key == Key::new(&[13; 32], &EngineConfig { kv_ram_active: true, ..cfg }, true));
    let mut stage = PinnedBuf::alloc(32768)?;
    let raw: Vec<_> = (0..source.kv_len_bytes()).map(|i| ((i*71 + i/79)%251) as u8).collect();
    source.raw_kv().copy_from_host(&raw)?;
    let saved = KvPrefix::capture(&gpu, &source, key, ctx, &mut stage)?;
    // Use a smaller frontier than the packed image, including the MTP shift.
    let f = ctx-2;
    saved.restore(&gpu, &host, key, f, &mut stage)?;
    let packed = KvPrefix::capture(&gpu, &host, key, f, &mut stage)?;
    let reference = KvPrefix::capture(&gpu, &source, key, f, &mut stage)?;
    assert!(packed.data == reference.data);
    let image = StateImage {
        frontier: f,
        recurrent: vec![7; state::state_bytes()],
        last_h_final: Some(vec![41; HIDDEN_BYTES]),
    };
    let ids = vec![345; f];
    disk::Disk::open(&dir.0, 1., ctx)?.save(key, &ids, &image, &packed)?;
    let mut disk = disk::Disk::open(&dir.0, 1., ctx)?;
    let mut next = ids.clone();
    next.push(101);
    let (name, _) = disk.candidates(key, &next, 0).pop().unwrap();
    let restored = disk.load(name, key, &ids).unwrap();
    for dst in [&source, &host] {
        dst.raw_kv().copy_from_host(&vec![0; dst.kv_len_bytes()])?;
        restored.kv.restore(&gpu, dst, key, f, &mut stage)?;
        let got = KvPrefix::capture(&gpu, dst, key, f, &mut stage)?;
        assert!(got.data == reference.data);
    }
    Ok(())
}

#[test]
fn repeated_and_live_continuations_bit_exact() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TestDir::new("live");
    for mtp in [false, true] {
        let mut e = Engine::new(EngineConfig {
            ram_gb: 4.,
            ctx: 4096,
            chunk_size: 32,
            mtp,
            profile_path: Some(dir.0.join("live.bin")),
            ..EngineConfig::default()
        })?;
        e.suppress_profile_save();
        let text = e.tokenizer.encode_ordinary(
            "A checkpoint is not a generated answer. What does the next row mean? ",
        );
        let ids: Vec<_> = text.into_iter().cycle().take(77).collect();
        for temp in [0., 0.8] {
            let opts = GenOptions {
                temperature: temp,
                max_tokens: 8,
                seed: 42,
                ..Default::default()
            };
            let cold = fresh(&mut e, &ids, &opts)?;
            let original = prompt_image(&e, ids.len());
            let kv = valid_kv(&e, ids.len())?;
            let repeat = generate(&mut e, &ids, &opts)?;
            assert_eq!(repeat.0.cache_tier, Some(PrefixTier::Live));
            assert_eq!(repeat.0.cached_tokens, ids.len() - 1);
            same_image(&original, &prompt_image(&e, ids.len()));
            assert!(kv == valid_kv(&e, ids.len())?, "repeat KV, mtp={mtp}");
            same(&cold, &repeat);
            let mut next = ids.clone();
            next.extend_from_slice(&cold.0.tokens);
            next.extend(
                e.tokenizer
                    .encode_ordinary(" Please give one more example."),
            );
            let hit = generate(&mut e, &next, &opts)?;
            assert_eq!(hit.0.cache_tier, Some(PrefixTier::Live));
            assert_eq!(hit.0.cached_tokens, ids.len() + cold.0.decode_tokens);
            assert!(e.prefix.host.is_empty(), "a linear continuation was parked");
            let continued = prompt_image(&e, next.len());
            let kv = valid_kv(&e, next.len())?;
            let reference = fresh(&mut e, &next, &opts)?;
            same_image(&continued, &prompt_image(&e, next.len()));
            assert!(
                kv == valid_kv(&e, next.len())?,
                "continuation KV, mtp={mtp}"
            );
            same(&reference, &hit);
        }
    }
    Ok(())
}

#[test]
fn exact_prefix_cuts_across_sparse_attention_boundary() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TestDir::new("sparse");
    let mut e = Engine::new(EngineConfig {
        ram_gb: 4.,
        ctx: 4096,
        mtp: true,
        profile_path: Some(dir.0.join("sparse.bin")),
        ..EngineConfig::default()
    })?;
    e.suppress_profile_save();
    let prompt: Vec<_> = (0..2305).map(|i| (i * 41) % 25000 + 1000).collect();
    let opts = GenOptions {
        max_tokens: 1,
        ..Default::default()
    };
    let cold = fresh(&mut e, &prompt, &opts)?;
    let image = prompt_image(&e, prompt.len());
    let kv = valid_kv(&e, prompt.len())?;
    let repeat = generate(&mut e, &prompt, &opts)?;
    assert_eq!(repeat.0.cached_tokens, 2304);
    same_image(&image, &prompt_image(&e, prompt.len()));
    assert!(kv == valid_kv(&e, prompt.len())?);
    same(&cold, &repeat);
    let split = GenOptions {
        prefix_breakpoints: vec![2048, 2049],
        ..opts
    };
    let sliced = fresh(&mut e, &prompt, &split)?;
    same_image(&image, &prompt_image(&e, prompt.len()));
    assert!(kv == valid_kv(&e, prompt.len())?);
    same(&cold, &sliced);
    Ok(())
}

#[test]
fn shared_tools_host_lru_and_fresh_only_paths() -> EResult<()> {
    let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TestDir::new("host");
    let mut e = Engine::new(EngineConfig {
        ram_gb: 4.,
        ctx: 4096,
        chunk_size: 32,
        mtp: true,
        prefix_cache_mib: 128,
        profile: true,
        profile_path: Some(dir.0.join("host.bin")),
        ..EngineConfig::default()
    })?;
    e.suppress_profile_save();
    let render = |q| {
        e.tokenizer.render_mistral5(&RenderRequest::new(vec![
        ChatMessage::system("Answer in metric units."), ChatMessage::user(q),
    ]).with_tools(vec![serde_json::json!({"type":"function", "function":{"name":"weather", "description":"weather forecast"}})]))
    };
    let a = render("Paris?")?;
    let b = render("Berlin?")?;
    let opts = GenOptions {
        prefix_breakpoints: a.prefix_breakpoints.clone(),
        max_tokens: 3,
        temperature: 0.8,
        seed: 32,
        ..Default::default()
    };
    assert_eq!(opts.prefix_breakpoints.len(), 2);
    let first = fresh(&mut e, &a.token_ids, &opts)?;
    let shared = generate(&mut e, &b.token_ids, &opts)?;
    assert_eq!(shared.0.cached_tokens, opts.prefix_breakpoints[1]);
    assert_eq!(shared.0.cache_tier, Some(PrefixTier::Live));
    let restored = generate(&mut e, &a.token_ids, &opts)?;
    assert_eq!(restored.0.cache_tier, Some(PrefixTier::Host));
    assert_eq!(restored.0.cached_tokens, a.token_ids.len() - 1);
    same(&first, &restored);
    same(&shared, &fresh(&mut e, &b.token_ids, &opts)?);
    let plain = GenOptions {
        max_tokens: 1,
        ..Default::default()
    };
    let x = fresh(&mut e, &a.token_ids, &plain)?;
    let unrelated = e
        .tokenizer
        .encode_ordinary("Entirely different branch, no shared system prefix.");
    generate(&mut e, &unrelated, &plain)?;
    let swap = generate(&mut e, &a.token_ids, &plain)?;
    assert_eq!(swap.0.cache_tier, Some(PrefixTier::Host));
    same(&x, &swap);
    // A canceled token stream must not leave a partly committed frontier.
    let mut remaining = 2;
    let stopped = e.generate_stream(&a.token_ids, &opts, &mut |_| {
        remaining -= 1;
        remaining > 0
    })?;
    assert_eq!(stopped.finish, GenFinish::Cancelled);
    assert!(e.prefix.live.images.is_empty());
    let mut bad = a.token_ids.clone();
    bad.push(u32::MAX);
    assert!(e.generate_stream(&bad, &opts, &mut |_| true).is_err());
    assert!(e.prefix.live.images.is_empty() && e.prefix.capture().is_none());
    // No-prefix mode must also ignore the parked history.
    e.config.no_prefix_cache = true;
    let uncached = generate(&mut e, &a.token_ids, &plain)?;
    assert_eq!(uncached.0.cached_tokens, 0);
    assert!(e.prefix.live.images.is_empty());
    same(&x, &uncached);
    e.config.no_prefix_cache = false;
    generate(&mut e, &b.token_ids, &plain)?;
    let before = e.cache_stats.requests;
    e.prefill_logits(&b.token_ids)?;
    assert!(e.prefix.live.images.is_empty());
    assert_eq!(
        e.cache_stats.requests - before,
        (b.token_ids.len() * 28 * 10) as u64
    );
    generate(&mut e, &b.token_ids, &plain)?;
    e.prefill_tokens(&b.token_ids)?;
    assert!(e.prefix.live.images.is_empty());

    // Reopen the disk index with no live history and deliberately overwrite
    // the original KV so an accidental in-place hit cannot pass this test.
    e.config.prefix_cache_dir = Some(dir.0.join("restart"));
    let header = e.store.header().encode();
    e.prefix = PrefixCache::new(&e.config, &header)?;
    let disk_cold = generate(&mut e, &a.token_ids, &opts)?;
    let kv = valid_kv(&e, a.token_ids.len())?;
    e.prefill_tokens(&unrelated)?;
    e.prefix = PrefixCache::new(&e.config, &header)?;
    let from_disk = generate(&mut e, &a.token_ids, &opts)?;
    assert_eq!(from_disk.0.cache_tier, Some(PrefixTier::Disk));
    assert_eq!(from_disk.0.cached_tokens, a.token_ids.len() - 1);
    assert!(valid_kv(&e, a.token_ids.len())? == kv);
    same(&disk_cold, &from_disk);
    Ok(())
}
