use bytemuck::{Pod, Zeroable};
use std::env;
use vk_agx::amx;
use vk_agx::models::inkling2_lamq::Inkling2LamqEngine;
use vk_agx::models::ternary_bonsai::{LogitsMode, TernaryBonsaiEngine};
use vk_agx::shaders;
use vk_agx::vk::VkContext;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BenchBwPush {
    src_addr: u64,
    dst_addr: u64,
    num_vec4: u32,
    iters: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BenchCoopMatPush {
    a_addr: u64,
    b_addr: u64,
    c_addr: u64,
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

fn cmd_probe() -> Result<(), String> {
    let ctx = VkContext::new()?;
    let c = &ctx.caps;
    println!("=== vk_agx Hardware Probe ===");
    println!("Device:       {}", c.device_name);
    println!("Driver:       {}", c.driver_name);
    println!(
        "API Version:  {}.{}.{}",
        ash::vk::api_version_major(c.api_version),
        ash::vk::api_version_minor(c.api_version),
        ash::vk::api_version_patch(c.api_version)
    );
    println!("Subgroup:     {}", c.subgroup_size);
    println!("Shared Mem:   {} KiB", c.max_compute_shared_memory_size / 1024);
    println!("Push Consts:  {} B", c.max_push_constants_size);
    println!("GPU Heap:     {:.2} GiB", c.device_local_heap_bytes as f64 / (1024.0 * 1024.0 * 1024.0));
    println!(
        "Extensions:   coopmat={}, bf16={}, fp8={}, ext_mem_host={}",
        c.has_coopmat, c.has_bfloat16, c.has_float8, c.has_external_memory_host
    );
    println!("CoopMat shapes ({}):", c.coopmat_shapes.len());
    for s in &c.coopmat_shapes {
        println!(
            "  {}x{}x{} A={:?} B={:?} C={:?} R={:?} scope={:?}",
            s.m, s.n, s.k, s.a_type, s.b_type, s.c_type, s.r_type, s.scope
        );
    }
    match amx::verify_amx_self_test() {
        Ok(err) => println!("Apple AMX:    OK (16x16x4 FP32 self-test max_err={err:.2e})"),
        Err(e) => println!("Apple AMX:    ERR ({e})"),
    }
    Ok(())
}

fn cmd_audit_shaders() -> Result<(), String> {
    let ctx = VkContext::new()?;
    println!(
        "=== Auditing {} SPIR-V compute shaders (set AGX_MESA_DEBUG=shaderdb) ===",
        shaders::all_audit_shaders().len()
    );
    for &(name, spv) in shaders::all_audit_shaders() {
        if (name == "bench_coopmat" || name == "pq2_gemm_cm") && !ctx.caps.has_coopmat {
            println!("  [SKIP] {name} (VK_KHR_cooperative_matrix unavailable)");
            continue;
        }
        eprintln!("--- SHADER: {name} ---");
        let _pipe = ctx.create_pipeline(spv, &[])?;
        println!("  [OK]   {name} ({} bytes SPIR-V)", spv.len());
    }
    Ok(())
}

fn cmd_bench_hw() -> Result<(), String> {
    let ctx = VkContext::new()?;
    let runner = ctx.new_cmd_runner()?;

    let bytes = 256usize * 1024 * 1024;
    let num_vec4 = (bytes / 16) as u32;
    let mut src = ctx.alloc_buffer(bytes)?;
    for (i, b) in src.as_mut_slice().iter_mut().step_by(4096).enumerate() {
        *b = (i & 0xFF) as u8;
    }
    let dst = ctx.alloc_buffer(4096 * 16)?;
    let bw_pipe = ctx.create_pipeline(shaders::BENCH_BW_SPV, &[])?;

    runner.begin()?;
    runner.dispatch(&bw_pipe, &BenchBwPush { src_addr: src.addr(), dst_addr: dst.addr(), num_vec4, iters: 1 }, 1024, 1, 1);
    runner.submit_and_wait()?;

    let iters = 8u32;
    let mut best_gb_s = 0.0f64;
    for _ in 0..5 {
        runner.begin()?;
        runner.dispatch(&bw_pipe, &BenchBwPush { src_addr: src.addr(), dst_addr: dst.addr(), num_vec4, iters }, 1024, 1, 1);
        let (wall, gpu) = runner.submit_and_wait()?;
        let t = gpu.unwrap_or(wall);
        best_gb_s = best_gb_s.max((bytes as f64 * iters as f64) / (t * 1e9));
    }
    println!("[bench-hw] Unified Memory Read BW: {:.2} GB/s ({:.1}% of 200 GB/s)", best_gb_s, best_gb_s / 2.0);

    if ctx.caps.has_coopmat {
        let (m, n, k) = (2048u32, 2048u32, 2048u32);
        let mut a = ctx.alloc_buffer((m * k * 2) as usize)?;
        let mut b = ctx.alloc_buffer((k * n * 2) as usize)?;
        let c = ctx.alloc_buffer((m * n * 4) as usize)?;
        a.zero();
        b.zero();
        let cm_pipe = ctx.create_pipeline(shaders::BENCH_COOPMAT_SPV, &[(0, 8), (1, 8), (2, 8)])?;
        runner.begin()?;
        runner.dispatch(&cm_pipe, &BenchCoopMatPush { a_addr: a.addr(), b_addr: b.addr(), c_addr: c.addr(), m, n, k, _pad: 0 }, n / 32, m / 64, 1);
        runner.submit_and_wait()?;

        let mut best_tf = 0.0f64;
        for _ in 0..5 {
            runner.begin()?;
            runner.dispatch(&cm_pipe, &BenchCoopMatPush { a_addr: a.addr(), b_addr: b.addr(), c_addr: c.addr(), m, n, k, _pad: 0 }, n / 32, m / 64, 1);
            let (wall, gpu) = runner.submit_and_wait()?;
            let t = gpu.unwrap_or(wall);
            best_tf = best_tf.max((2.0 * m as f64 * n as f64 * k as f64) / (t * 1e12));
        }
        println!("[bench-hw] CoopMat FP16->FP32 GEMM (2048^3): {:.2} TFLOPS ({:.1}% of 4.93 TF G13S MMA ceiling)", best_tf, best_tf / 4.93 * 100.0);
    }
    Ok(())
}

fn cmd_verify_bonsai(gguf_path: &str) -> Result<(), String> {
    let ctx = VkContext::new()?;
    let mut engine = TernaryBonsaiEngine::load(ctx, gguf_path, 4096)?;
    engine.verify_kernels_vs_cpu()?;

    // 1. Exact Oracle Parity Check #1: Raw "What is 17 * 29?" (exact IDs from scratch/ternary_bonsai_ref_logits.json)
    // Expected CPU FP32 oracle: Trunk top-1 = 271 ("\n\n", 18.089), MTP step-0 top-1 = 1206 ("To", 18.174)
    let raw_ids = [3710u32, 369, 220, 16, 22, 348, 220, 17, 24, 30];
    let (raw_top1, raw_s) = engine.prefill_prompt(&raw_ids, true)?;
    let raw_top5 = engine.topk_col(0, 5);
    println!("[oracle-raw] Prefill {} tok in {:.3}s ({:.1} tok/s)", raw_ids.len(), raw_s, raw_ids.len() as f64 / raw_s);
    println!("[oracle-raw] Trunk top-5 (ref: 271 18.089, 248046 16.598, 6558 16.146, 198 15.037, 1946 14.478):");
    for (id, sc) in &raw_top5 {
        println!("    id={:<6} ({:?}) logit={:.3}", id, engine.tokenizer.decode_token(*id), sc);
    }
    if raw_top1 != 271 {
        return Err(format!("Oracle raw top-1 mismatch: got {raw_top1}, expected 271"));
    }
    engine.forward_mtp(&[raw_top1], engine.h_norm_addr(), raw_ids.len() - 1, true)?;
    let raw_mtp3 = engine.topk_col(0, 3);
    println!("[oracle-raw] MTP step-0 top-3 (ref: 1206 \"To\" 18.174): {:?}", raw_mtp3);
    if raw_mtp3[0].0 != 1206 {
        return Err(format!("Oracle raw MTP step-0 mismatch: got {}, expected 1206", raw_mtp3[0].0));
    }

    // 2. Exact Oracle Parity Check #2: ChatML <think>\n "What is 17 * 29?"
    // Expected CPU FP32 oracle: Trunk top-1 = 760 ("The", 21.123), MTP step-0 = 1156 (" user", 29.752)
    let chat_ids = [248045u32, 846, 198, 3710, 369, 220, 16, 22, 348, 220, 17, 24, 30, 248046, 198, 248045, 74455, 198, 248068, 198];
    let (chat_top1, chat_s) = engine.prefill_prompt(&chat_ids, true)?;
    let chat_top5 = engine.topk_col(0, 5);
    println!("[oracle-chat] Prefill {} tok in {:.3}s ({:.1} tok/s)", chat_ids.len(), chat_s, chat_ids.len() as f64 / chat_s);
    println!("[oracle-chat] Trunk top-5 (ref: 760 21.123, 40 19.046, 9764 18.837, 15893 17.670, 16 17.539):");
    for (id, sc) in &chat_top5 {
        println!("    id={:<6} ({:?}) logit={:.3}", id, engine.tokenizer.decode_token(*id), sc);
    }
    if chat_top1 != 760 {
        return Err(format!("Oracle chat top-1 mismatch: got {chat_top1}, expected 760"));
    }
    engine.forward_mtp(&[chat_top1], engine.h_norm_addr(), chat_ids.len() - 1, true)?;
    let chat_mtp3 = engine.topk_col(0, 3);
    println!("[oracle-chat] MTP step-0 top-3 (ref: 1156 \" user\" 29.752): {:?}", chat_mtp3);
    if chat_mtp3[0].0 != 1156 {
        return Err(format!("Oracle chat MTP step-0 mismatch: got {}, expected 1156", chat_mtp3[0].0));
    }

    // 3. Math coherence check ("What is 17 * 29? Answer with just the number.")
    let math_prompt = "<|im_start|>user\nWhat is 17 * 29? Answer with just the number.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    let math_ids = engine.tokenizer.encode(math_prompt);
    let math_res = engine.generate_greedy(&math_ids, 16, 0)?;
    let math_txt = engine.tokenizer.decode(&math_res.tokens);
    println!("[verify-math] Output ({} tok): {:?}", math_res.tokens.len(), math_txt);
    if !math_txt.contains("493") {
        return Err(format!("Math check failed: expected 493, got {math_txt:?}"));
    }

    // 4. BIT-EXACT Greedy Parity: `greedy(no-mtp) == greedy(mtp K=3)` over 48 tokens on ChatML <think> prompt!
    println!("[verify-mtp] Comparing 48-token greedy generation: no-MTP vs MTP (K=3)...");
    let no_mtp = engine.generate_greedy(&chat_ids, 48, 0)?;
    let with_mtp = engine.generate_greedy(&chat_ids, 48, 3)?;
    let no_dec_toks = no_mtp.tokens.len().saturating_sub(1);
    let mtp_dec_toks = with_mtp.tokens.len().saturating_sub(1);
    println!(
        "[verify-mtp] no-MTP:  {} tok in {:.3}s -> {:.2} tok/s",
        no_dec_toks, no_mtp.decode_secs, no_dec_toks as f64 / no_mtp.decode_secs.max(1e-9)
    );
    println!(
        "[verify-mtp] MTP K=3: {} tok in {:.3}s -> {:.2} tok/s (rounds={}, acc={}/{} = {:.2} tok/rd, speedup={:.2}x)",
        mtp_dec_toks,
        with_mtp.decode_secs,
        mtp_dec_toks as f64 / with_mtp.decode_secs.max(1e-9),
        with_mtp.rounds,
        with_mtp.total_accepted,
        with_mtp.total_drafted,
        (with_mtp.total_accepted + with_mtp.rounds) as f64 / with_mtp.rounds.max(1) as f64,
        (mtp_dec_toks as f64 / with_mtp.decode_secs.max(1e-9)) / (no_dec_toks as f64 / no_mtp.decode_secs.max(1e-9))
    );
    if no_mtp.tokens != with_mtp.tokens {
        println!("  no-MTP tokens:   {:?}", no_mtp.tokens);
        println!("  with-MTP tokens: {:?}", with_mtp.tokens);
        return Err("MTP greedy parity mismatch!".into());
    }
    println!("[verify-mtp] 100% BIT-EXACT GREEDY PARITY ({} == {} tokens)!", no_mtp.tokens.len(), with_mtp.tokens.len());
    println!("[verify-mtp] Sample text:\n{}", engine.tokenizer.decode(&with_mtp.tokens));

    // 5. Multi-prompt coherence check: JSON structured tool output + Rust code!
    let json_prompt = "<|im_start|>user\nReturn a valid JSON object with keys \"language\" (\"Rust\") and \"sum\" (42). Output JSON only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    let json_ids = engine.tokenizer.encode(json_prompt);
    let json_res = engine.generate_greedy(&json_ids, 32, 3)?;
    let json_txt = engine.tokenizer.decode(&json_res.tokens);
    println!("[verify-json] Output ({} tok): {:?}", json_res.tokens.len(), json_txt);
    if !json_txt.contains("\"Rust\"") || !json_txt.contains("42") {
        return Err(format!("JSON coherence check failed: {json_txt:?}"));
    }

    let code_prompt = "<|im_start|>user\nWrite a 3-line Rust function `fn add(a: i32, b: i32) -> i32`.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    let code_ids = engine.tokenizer.encode(code_prompt);
    let code_res = engine.generate_greedy(&code_ids, 32, 3)?;
    let code_txt = engine.tokenizer.decode(&code_res.tokens);
    println!("[verify-code] Output ({} tok): {:?}", code_res.tokens.len(), code_txt);
    if !code_txt.contains("fn add") {
        return Err(format!("Code coherence check failed: {code_txt:?}"));
    }

    Ok(())
}

fn cmd_bench_bonsai(gguf_path: &str, gen_len: usize) -> Result<(), String> {
    let ctx = VkContext::new()?;
    let mut engine = TernaryBonsaiEngine::load(ctx, gguf_path, 4096)?;

    // 1. Prefill pp512 benchmark: GPU-only CoopMat vs Heterogeneous GPU + Dual-AMX!
    let pp_ids: Vec<u32> = (0..512u32).map(|i| 1000 + (i % 500)).collect();
    engine.use_amx_prefill = false;
    let (tok_gpu, pp_gpu_s) = engine.prefill_prompt(&pp_ids, false)?;
    println!("[bench-bonsai] pp512 (GPU CoopMat 8x8x8 only):     {:.3}s -> {:.1} tok/s (top1={})", pp_gpu_s, 512.0 / pp_gpu_s, tok_gpu);
    if nemochonk_amx_m1::is_amx_available() {
        engine.use_amx_prefill = true;
        let (tok_het, pp_het_s) = engine.prefill_prompt(&pp_ids, false)?;
        println!(
            "[bench-bonsai] pp512 (GPU CoopMat + Dual-AMX):     {:.3}s -> {:.1} tok/s (top1={}, speedup={:.2}x)",
            pp_het_s, 512.0 / pp_het_s, tok_het, pp_gpu_s / pp_het_s
        );
        if tok_het != tok_gpu {
            return Err(format!("pp512 GPU vs GPU+AMX top1 mismatch: {tok_gpu} vs {tok_het}"));
        }
    }

    // 2. Raw decode tgN (T=1)
    engine.reset_state();
    for _ in 0..3 {
        engine.forward_trunk_ex(&[9707], LogitsMode::All, false)?;
    }
    let mut total_wall = 0.0f64;
    let mut total_gpu = 0.0f64;
    let mut tok = 9707u32;
    for _ in 0..gen_len {
        let (w, g) = engine.forward_trunk_ex(&[tok], LogitsMode::All, false)?;
        total_wall += w;
        total_gpu += g.unwrap_or(w);
        tok = engine.argmax_col(0).0;
    }
    let tok_s = gen_len as f64 / total_wall;
    let pq2_active_bytes = 7.10e9; // 6.80 GB PQ2 + 0.30 GB GDN R+W
    let raw_model_bytes = 5.93e9;  // PTQ1_0 equivalent model size
    println!(
        "[bench-bonsai] tg{} RAW: wall={:.3}s -> {:.2} tok/s (gpu={:.2} tok/s) | PQ2 bus={:.1} GB/s ({:.1}% of 200) | equiv={:.1} GB/s",
        gen_len, total_wall, tok_s, gen_len as f64 / total_gpu,
        pq2_active_bytes * tok_s / 1e9, pq2_active_bytes * tok_s / 2e9,
        raw_model_bytes * tok_s / 1e9
    );

    // 3. Real prompt MTP K=1, 2, 3 decode benchmark (coding/reasoning prompt!)
    let code_prompt = "<|im_start|>user\nWrite a clean Rust function implementing quicksort on a mutable slice `&mut [i32]` and explain its time complexity.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    let code_ids = engine.tokenizer.encode(code_prompt);
    for k in [0usize, 1, 2, 3] {
        let st = engine.generate_greedy(&code_ids, gen_len, k)?;
        let dec_n = st.tokens.len().saturating_sub(1);
        let rate = dec_n as f64 / st.decode_secs.max(1e-9);
        println!(
            "[bench-bonsai] code tg{} (MTP K={}): {:.2} tok/s ({} tok in {:.3}s, rounds={}, acc={}/{})",
            gen_len, k, rate, dec_n, st.decode_secs, st.rounds, st.total_accepted, st.total_drafted
        );
    }

    Ok(())
}

fn cmd_verify_inkling2(model_dir: &str) -> Result<(), String> {
    let ctx = VkContext::new()?;
    let mut engine = Inkling2LamqEngine::load(ctx, model_dir, 4096)?;
    engine.verify_kernels_vs_cpu()?;

    // 1. Oracle Raw Prompt: "What is 17 * 29?"
    // Native BF16/NVFP4 CPU FP32 oracle top-5: 220 (" ", 28.92), 196977 (" =", 25.05), 149917 (" The", 23.95), 68014 ("\n\n", 23.64)
    let raw_ids = [1775u32, 149884, 220, 68107, 196987, 220, 68237, 30];
    let (raw_top1, raw_s) = engine.prefill_prompt(&raw_ids)?;
    let raw_top5 = engine.topk_col(0, 5);
    println!(
        "[inkling2-raw] Prefill {} tok in {:.3}s ({:.1} tok/s) | top1={}",
        raw_ids.len(),
        raw_s,
        raw_ids.len() as f64 / raw_s,
        raw_top1
    );
    for (id, sc) in &raw_top5 {
        println!("    id={:<6} ({:?}) logit={:.3}", id, engine.tokenizer.decode_token(*id), sc);
    }

    // 2. Oracle Chat Prompt (Thinking effort level: 0) -> Native oracle top-1 = 200001 (<|message_model|>, 24.85)
    let chat_ids = [
        200002u32, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010,
        200000, 200004, 1775, 149884, 220, 68107, 196987, 220, 68237, 30, 200010,
    ];
    let (chat_top1, chat_s) = engine.prefill_prompt(&chat_ids)?;
    let chat_top5 = engine.topk_col(0, 5);
    println!(
        "[inkling2-chat] Prefill {} tok in {:.3}s ({:.1} tok/s) | top1={} (ref: 200001 <|message_model|> 24.85)",
        chat_ids.len(),
        chat_s,
        chat_ids.len() as f64 / chat_s,
        chat_top1
    );
    for (id, sc) in &chat_top5 {
        println!("    id={:<6} ({:?}) logit={:.3}", id, engine.tokenizer.decode_token(*id), sc);
    }
    if chat_top1 != 200001 {
        return Err(format!("Inkling-2 chat top-1 mismatch: got {chat_top1}, expected 200001"));
    }

    // 3. Math coherence check + BIT-EXACT DSpark parity check (`greedy(no-dspark) == greedy(dspark K=3)`)!
    let math_res = engine.generate_greedy_ex(&chat_ids, 32, 0)?;
    let math_txt = engine.tokenizer.decode(&math_res.tokens);
    let math_dec = math_res.tokens.len().saturating_sub(1);
    println!(
        "[inkling2-math] no-DSpark ({} tok, {:.2} tok/s): {:?}",
        math_res.tokens.len(),
        math_dec as f64 / math_res.decode_secs.max(1e-9),
        math_txt
    );
    if !math_txt.contains("493") {
        return Err(format!("Inkling-2 math check failed (expected 493): {math_txt:?}"));
    }

    if engine.has_dspark() {
        let ds_res = engine.generate_greedy_ex(&chat_ids, 32, 3)?;
        let ds_dec = ds_res.tokens.len().saturating_sub(1);
        let raw_rate = math_dec as f64 / math_res.decode_secs.max(1e-9);
        let ds_rate = ds_dec as f64 / ds_res.decode_secs.max(1e-9);
        println!(
            "[inkling2-dspark] K=3: {} tok in {:.3}s -> {:.2} tok/s (rounds={}, acc={}/{} = {:.2} tok/rd, speedup={:.2}x)",
            ds_dec,
            ds_res.decode_secs,
            ds_rate,
            ds_res.rounds,
            ds_res.total_accepted,
            ds_res.total_drafted,
            (ds_res.total_accepted + ds_res.rounds) as f64 / ds_res.rounds.max(1) as f64,
            ds_rate / raw_rate.max(1e-9)
        );
        if math_res.tokens != ds_res.tokens {
            println!("  no-DSpark tokens: {:?}", math_res.tokens);
            println!("  DSpark K=3 tokens: {:?}", ds_res.tokens);
            return Err("DSpark greedy parity mismatch!".into());
        }
        println!("[inkling2-dspark] 100% BIT-EXACT GREEDY PARITY ({} == {} tokens)!", math_res.tokens.len(), ds_res.tokens.len());
    }

    // 4. Multi-token prefill determinism (T=32, T=64) + prefill(65) vs sequential T=1 parity
    for &t_det in &[32usize, 64usize] {
        let ids: Vec<u32> = (0..t_det as u32).map(|i| 1000 + (i * 13) % 500).collect();
        let (top_a, _) = engine.prefill_prompt(&ids)?;
        let log_a = engine.logits_row(0).to_vec();
        let (top_b, _) = engine.prefill_prompt(&ids)?;
        let log_b = engine.logits_row(0);
        let max_diff = log_a
            .iter()
            .zip(log_b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("[inkling2-det] T={t_det} repeat max_diff={max_diff:.2e} (top1={top_a}/{top_b})");
        if top_a != top_b || max_diff > 1e-5 {
            return Err(format!("Inkling-2 T={t_det} nondeterminism: max_diff={max_diff}"));
        }
    }
    {
        let ids65: Vec<u32> = (0..65u32).map(|i| 1000 + (i * 17) % 500).collect();
        let (top_batch, _) = engine.prefill_prompt(&ids65)?;
        let log_batch = engine.logits_row(0).to_vec();
        engine.reset_state();
        for &tok in &ids65 {
            engine.forward_tokens(&[tok], false)?;
        }
        let (top_seq, _) = engine.argmax_col(0);
        let log_seq = engine.logits_row(0);
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut max_abs = 0.0f32;
        for (&a, &b) in log_batch.iter().zip(log_seq.iter()) {
            let af = a as f64;
            let bf = b as f64;
            dot += af * bf;
            na += af * af;
            nb += bf * bf;
            max_abs = max_abs.max((a - b).abs());
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        println!(
            "[inkling2-prefill-parity] T=65 batch vs seq1: top1={top_batch}/{top_seq}, cos={cos:.6}, max_abs={max_abs:.2e}"
        );
        if top_batch != top_seq || cos < 0.999 {
            return Err(format!(
                "Inkling-2 T=65 prefill vs seq1 mismatch: top1={top_batch}/{top_seq}, cos={cos:.6}, max_abs={max_abs}"
            ));
        }
    }

    // 5. 64-token prompt DSpark K=3 bit-exact parity (exercises full T=64 prefill + DSpark!)
    if engine.has_dspark() {
        let ids64: Vec<u32> = (0..64u32).map(|i| 1000 + (i * 19) % 500).collect();
        let raw64 = engine.generate_greedy_ex(&ids64, 16, 0)?;
        let ds64 = engine.generate_greedy_ex(&ids64, 16, 3)?;
        if raw64.tokens != ds64.tokens {
            return Err(format!(
                "Inkling-2 T=64 DSpark K=3 parity mismatch: raw={:?} vs ds={:?}",
                raw64.tokens, ds64.tokens
            ));
        }
        println!(
            "[inkling2-dspark-t64] 100% BIT-EXACT GREEDY PARITY ({} == {} tokens after T=64 prefill)!",
            raw64.tokens.len(),
            ds64.tokens.len()
        );
    }

    // 6. Full post-thinking JSON coherence check
    let json_prompt = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Return a valid JSON object with keys \"language\" (\"Rust\") and \"sum\" (42). Output JSON only.<|end_message|>";
    let json_ids = engine.tokenizer.encode(json_prompt);
    let json_res = engine.generate_greedy(&json_ids, 128)?;
    let json_txt = engine.tokenizer.decode(&json_res.tokens);
    println!("[inkling2-json] ({} tok): {:?}", json_res.tokens.len(), json_txt);
    let json_answer = json_txt.split("<|content_text|>").nth(1).unwrap_or("");
    if !json_answer.contains("Rust") || !json_answer.contains("42") {
        return Err(format!("Inkling-2 post-thinking JSON check failed: {json_txt:?}"));
    }

    // 7. Full post-thinking Rust code coherence check
    let code_prompt = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Write a 3-line Rust function `fn add(a: i32, b: i32) -> i32`.<|end_message|>";
    let code_ids = engine.tokenizer.encode(code_prompt);
    let code_res = engine.generate_greedy(&code_ids, 256)?;
    let code_txt = engine.tokenizer.decode(&code_res.tokens);
    println!("[inkling2-code] ({} tok): {:?}", code_res.tokens.len(), code_txt);
    let code_answer = code_txt.split("<|content_text|>").nth(1).unwrap_or("");
    if !code_answer.contains("fn add") || !code_answer.contains("a + b") {
        return Err(format!("Inkling-2 post-thinking code check failed: {code_txt:?}"));
    }

    Ok(())
}

fn cmd_bench_inkling2(model_dir: &str, gen_len: usize) -> Result<(), String> {
    let ctx = VkContext::new()?;
    let mut engine = Inkling2LamqEngine::load(ctx, model_dir, 4096)?;

    // 1. Prefill pp128 & pp512
    for pp_len in [128usize, 512] {
        let pp_ids: Vec<u32> = (0..pp_len as u32).map(|i| 1000 + (i % 500)).collect();
        let (top1, pp_s) = engine.prefill_prompt(&pp_ids)?;
        println!(
            "[bench-inkling2] pp{pp_len}: {:.3}s -> {:.1} tok/s (top1={top1})",
            pp_s,
            pp_len as f64 / pp_s
        );
    }

    // 2. Decode tgN (T=1)
    engine.reset_state();
    for _ in 0..3 {
        engine.forward_tokens(&[1775], false)?;
    }
    let mut total_wall = 0.0;
    let mut total_gpu = 0.0;
    let mut tok = 1775u32;
    for _ in 0..gen_len {
        let (w, g) = engine.forward_tokens(&[tok], false)?;
        total_wall += w;
        total_gpu += g.unwrap_or(w);
        tok = engine.argmax_col(0).0;
    }
    let tok_s = gen_len as f64 / total_wall;
    let gpu_tok_s = gen_len as f64 / total_gpu;
    let active_gb = 1.63; // ~509 MB dense + 802 MB 8/128 MoE + 96 MB steering + 221 MB head
    println!(
        "[bench-inkling2] tg{gen_len} RAW: wall={:.3}s -> {:.2} tok/s (gpu={:.2} tok/s) | active BW~={:.1} GB/s ({:.1}% of 178 GB/s DRAM)",
        total_wall,
        tok_s,
        gpu_tok_s,
        active_gb * tok_s,
        (active_gb * tok_s / 178.0) * 100.0
    );

    // 3. Real prompt decode benchmark (no-DSpark vs DSpark K=3, 5, 7!)
    let code_prompt = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Write a clean Rust function implementing quicksort on a mutable slice `&mut [i32]` and explain its time complexity.<|end_message|>";
    let code_ids = engine.tokenizer.encode(code_prompt);
    let ks: &[usize] = if engine.has_dspark() { &[0, 1, 2, 3, 5] } else { &[0] };
    for &k in ks {
        let st = engine.generate_greedy_ex(&code_ids, gen_len, k)?;
        let dec_n = st.tokens.len().saturating_sub(1);
        println!(
            "[bench-inkling2] code tg{gen_len} (DSpark K={k}): {:.2} tok/s ({dec_n} tok in {:.3}s, rounds={}, acc={}/{})",
            dec_n as f64 / st.decode_secs.max(1e-9),
            st.decode_secs,
            st.rounds,
            st.total_accepted,
            st.total_drafted
        );
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let res = match args.get(1).map(|s| s.as_str()) {
        Some("probe") => cmd_probe(),
        Some("audit-shaders") => cmd_audit_shaders(),
        Some("bench-hw") => cmd_bench_hw(),
        Some("verify-bonsai") => {
            let p = args.get(2).expect("usage: vk_agx verify-bonsai <gguf>");
            cmd_verify_bonsai(p)
        }
        Some("bench-bonsai") => {
            let p = args.get(2).expect("usage: vk_agx bench-bonsai <gguf> [gen_len]");
            let n = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(64);
            cmd_bench_bonsai(p, n)
        }
        Some("prof-bonsai") => {
            let p = args.get(2).expect("usage: vk_agx prof-bonsai <gguf>");
            let ctx = VkContext::new().unwrap();
            let mut engine = TernaryBonsaiEngine::load(ctx, p, 4096).unwrap();
            engine.profile_stages()
        }
        Some("verify-inkling2") => {
            let p = args.get(2).expect("usage: vk_agx verify-inkling2 <model_dir>");
            cmd_verify_inkling2(p)
        }
        Some("bench-inkling2") => {
            let p = args.get(2).expect("usage: vk_agx bench-inkling2 <model_dir> [gen_len]");
            let n = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(64);
            cmd_bench_inkling2(p, n)
        }
        Some("prof-inkling2") => {
            let p = args.get(2).expect("usage: vk_agx prof-inkling2 <model_dir>");
            let ctx = VkContext::new().unwrap();
            let mut engine = Inkling2LamqEngine::load(ctx, p, 4096).unwrap();
            engine.profile_stages()
        }
        Some("chat") => {
            let p = args.get(2).expect("usage: vk_agx chat <model_path> [--prompt <text>] [--max-tokens <N>] [--spec <K>]");
            let mut prompt: Option<String> = None;
            let mut max_tokens = 256usize;
            let mut spec: Option<usize> = None;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--prompt" | "-p" if i + 1 < args.len() => {
                        prompt = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--max-tokens" | "-n" if i + 1 < args.len() => {
                        max_tokens = args[i + 1].parse().unwrap_or(256);
                        i += 2;
                    }
                    "--spec" | "-k" if i + 1 < args.len() => {
                        spec = args[i + 1].parse().ok();
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            vk_agx::serve::run_chat(p, prompt.as_deref(), max_tokens, spec)
        }
        Some("serve") => {
            let p = args.get(2).expect("usage: vk_agx serve <model_path> [--host 127.0.0.1] [--port 8080] [--spec <K>]");
            let mut host = "127.0.0.1".to_string();
            let mut port = 8080u16;
            let mut spec: Option<usize> = None;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--host" if i + 1 < args.len() => {
                        host = args[i + 1].clone();
                        i += 2;
                    }
                    "--port" if i + 1 < args.len() => {
                        port = args[i + 1].parse().unwrap_or(8080);
                        i += 2;
                    }
                    "--spec" | "-k" if i + 1 < args.len() => {
                        spec = args[i + 1].parse().ok();
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            vk_agx::serve::run_serve(p, &host, port, spec)
        }
        _ => {
            eprintln!("Usage: vk_agx <probe | audit-shaders | bench-hw | verify-bonsai | bench-bonsai | prof-bonsai | verify-inkling2 | bench-inkling2 | prof-inkling2 | chat | serve>");
            std::process::exit(2);
        }
    };
    if let Err(e) = res {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}
