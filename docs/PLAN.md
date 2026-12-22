# NemoChonk-5070 Experiment Ledger

Template and operating rules for every performance/correctness experiment after Milestone 1.
One row per experiment; never overwrite a failed result, add a new row that supersedes it.

## Operating rules

- **Desktop safety floors (non-negotiable):**
  - Never allocate VRAM leaving **< 1 GiB free** (`cuMemGetInfo_v2` check before allocation).
  - Never pin RAM leaving **< 4 GiB MemAvailable** (`/proc/meminfo` check before pinning).
  - Always set `TMPDIR=$PWD/target/tmp` for `nvcc` and heavy builds; never use `/tmp`.
- **Baseline first:** record the current measured baseline (same workload, same host state) before
  changing code. A reported regression is a fact; do not re-run only the slow case to "confirm".
- **Noise control:** fixed warmup + ≥5 timed iterations, report median and p10/p90 or min/max,
  fix clocks/thermal state when possible, keep background GPU/CPU load out, pin thread counts.
- **One change per row:** hypothesis, exact command/config, measured delta, verdict.
- **Verdicts:** `KEEP` (merged), `REVERT` (no gain / regression), `FAIL` (valid hypothesis, did
  not meet gate), `INCONCLUSIVE` (noise or blocked).
- **Correctness gate:** every `KEEP` must state the test/verifier that passed after the final edit
  (exact command and result). Byte-exactness checks use `experts.nchk` verifier vs shards.
- **Throughput gate:** a speedup is only accepted if it improves the target metric without
  violating any safety floor or correctness gate.

## Hardware reference (see docs/THEORY.md)

| Resource | Ceiling / budget |
|---|---:|
| GDDR7 D2D | 570.7 GB/s |
| PCIe Gen5 x16 H2D | 53.8 GB/s |
| DDR5 24-thread STREAM read | 76.5 GB/s |
| PM9F1 NVMe O_DIRECT io_uring | 6.44 GB/s |
| Safe VRAM working budget | 9.5 GiB (floor: ≥1 GiB free) |
| Host RAM tiers | 10 GiB / 16 GiB (floor: ≥4 GiB MemAvailable) |
| sm_120a tensor core | native `OMMA.SF` MXFP4/NVFP4 (`mma.sync` block scale) |

## Ledger template

Copy this table header into the active ledger; append rows chronologically.

| ID | Date | Milestone | Hypothesis | Config / command | Baseline (metric ± spread) | Result (metric ± spread) | Delta | Correctness check | Verdict | Notes / artifacts |
|---|---|---|---|---|---|---|---|---|---|---|
| E000 | YYYY-MM-DD | M? | Template example: "4K-aligned direct write beats BufWriter for pack" | `cargo run --release -- pack …` | 0.00 GB/s | 0.00 GB/s | +0% | `verify --all` 14,336/14,336 | KEEP | log path |
|  |  |  |  |  |  |  |  |  |  |  |

## Per-milestone acceptance checklist

### Milestone 1 — Foundation
- [ ] `docs/THEORY.md` ceilings and exact byte/ceiling math recorded.
- [ ] `cargo test --workspace` green (codebook SHA, `H_256` involution, CPU dequant refs,
      sm_120a cubin + `OMMA.SF` smoke, config 40-block table with blocks 13/14 → raw 23/25 MXFP4,
      safetensors inspection).
- [ ] `inspect` on `nemochonk-nano-siphon-5090-8d90b7b0`: 8 shards, 1,528 tensors,
      33,229,258,174 bytes.
- [ ] `pack` produces `experts.nchk` (4,096 B header, 14,336 experts, 26,549,948,416 B).
- [ ] `verify` spot-check passes byte-for-byte across all 28 layers; packing throughput recorded.

### Later milestones — measurement log fields
- Workload: prompt tokens, generated tokens, batch size, context length, temperature/drafting.
- Metrics: TTFT (ms), prefill tok/s, decode tok/s (median), VRAM peak/free-after, MemAvailable,
  expert cache hit rate, H2D bytes, NVMe reads, per-token expert reads.
- A/B protocol: same prompt set, same seed, ≥5 runs, report spread, include revert result.

---

## Milestone 3 baseline — 2026-12-18 RTX 5070 (12 GB, sm_120a)

Host: RTX 5070 (12,227 MiB), 31 GiB RAM. Model checkpoint `8d90b7b0b6c396599487fa00c046d01451cd57bf`.
Engine config: `--ram-gb 10 --ctx 32768 --max-tokens 128`, greedy (`--temp 0`),
chat rendered with default V15 high reasoning effort, Generate ending.

| ID | Date | Milestone | Hypothesis / config | Command | Result | Correctness / floors | Verdict | Notes / artifacts |
|---|---|---|---|---|---|---|---|---|
| E030 | 2026-12-18 | M3 | Plain decode baseline (`--ram-gb 10 --ctx 32768 --max-tokens 128`) | `nemochonk verify --model-dir /home/ilyaas/models/nemochonk-nano-siphon-5090-8d90b7b0 --ram-gb 10 --ctx 32768 --max-tokens 128` | init 6.276s; prefill 38.74 tok/s aggregate (1.807s, 70 tok); decode 22.55 tok/s aggregate (11.266s, 254 tok); total 13.096s; hit rates VRAM 71.3% / RAM 18.5% / NVMe 10.2% (90,720 requests; DMA 48.15 GB, NVMe 17.08 GB); min VRAM free 1.145 GiB; min MemAvailable 6.124 GiB | Prompt 2 contains exact reasoning/answer `17*29 = 493` with `[THINK]...[/THINK]`; Prompt 1 coherent, capped at 128 tokens while still in `[THINK]` (no `[/THINK]` yet); zero NaN/gibberish | KEEP | `target/tmp/final_plain.log`; hot VRAM 4.740 GiB (2227 slots), pinned RAM 10.000 GiB (5382 AbsVQ + 415 MXFP4 slots), prewarm 5797 RAM / 2227 hot |
| E031 | 2026-12-18 | M3 | MTP depth=3 + layer-ahead prefetch | `nemochonk verify --model-dir /home/ilyaas/models/nemochonk-nano-siphon-5090-8d90b7b0 --ram-gb 10 --ctx 32768 --mtp --prefetch-ahead --max-tokens 128` | init 6.110s; prefill 37.32 tok/s (1.876s, 70 tok); decode 22.37 tok/s (11.355s, 254 tok); total 13.249s; MTP rounds=97, drafted=291, accepted=160, accept_rate=55.0%; prompt2 decode 25.30 vs 22.61 tok/s (+11.9%), prompt1 20.05 vs 22.49 tok/s (-10.8%, draft overhead on low-acceptance long-thought prompt); hit rates VRAM 71.6% / RAM 21.8% / NVMe 6.5% (128,240 requests; DMA 67.33 GB, NVMe 26.54 GB); min VRAM free 1.147 GiB; min MemAvailable 6.155 GiB | Outputs byte-identical to plain baseline on both prompts (MTP verify exact); prompt2 contains `[/THINK]` and 493; same 128-token cap on prompt1 | KEEP | `target/tmp/final_mtp_prefetch.log`; hot VRAM 3.927 GiB (1845 slots), MTP experts 0.680 GiB, snapshots 0.118 GiB |
| E032 | 2026-12-18 | M3 | Plain profiler phase breakdown | Same as E030 with `--profile` | aggregate prefill 34.01 tok/s (2.058s, 70 tok), decode 20.23 tok/s (12.554s, 254 tok), total 14.632s; phase ms (cumulative over 70 prefill + 254 decode tokens): dense_trunk 4190.43, vram_moe 1632.83, pcie_dma_wait 559.36, nvme_wait 4721.45, router_norm 2982.95, mtp_draft 0, mtp_verify 0; min VRAM free 1.116 GiB, min MemAvailable 6.093 GiB | Same outputs as E030 | KEEP | `target/tmp/final_profile_plain.log`; profiler synchronizes phase boundaries (adds ~11% decode overhead) |
| E033 | 2026-12-18 | M3 | MTP + prefetch profiler phase breakdown | Same as E031 with `--profile` | aggregate prefill 33.41 tok/s (2.095s, 70 tok), decode 18.78 tok/s (13.528s, 254 tok), total 15.643s; phase ms: dense_trunk 5147.71, vram_moe 1916.96, pcie_dma_wait 480.16, nvme_wait 4839.22, router_norm 1930.21, mtp_draft 630.51, mtp_verify 35.70; accept_rate 55.0%; min VRAM free 1.147 GiB, min MemAvailable 6.097 GiB | Same outputs as E031 | KEEP | `target/tmp/final_profile_mtp.log`; MTP verify phase measures argmax/compare overhead only; main verify compute is in dense/vram/router phases; MTP draft phase includes prime/catch-up |

### Milestone 3 acceptance notes

- VRAM hot budget formula observed: plain `free_after_fixed = 4.741 GiB + 1.15 GiB reserve`, hot allocation 4.740 GiB / 2227 uniform 2,285,568 B slots (16 MiB extra slack); MTP adds 0.680 GiB experts + 0.118 GiB snapshots -> 1845 slots.
- RAM budget formula observed: `min(10.0 GiB, MemAvailable - 4.5 GiB) = 10.000 GiB`; pinned RAM remained above 4 GiB MemAvailable throughout (min 6.093 GiB).
- Startup: prewarm subphase 1.78s (5,797 RAM experts + 2,227 hot H2D, round-robin across 28 layers); full init 6.1–6.3s warm page cache (dense load ~2.6s cold, store pinned-arena/ring open ~4.1s, states+scratch 0.13s). No per-token `cudaMalloc`/`cudaFree`.
- MTP greedy draft/verify matches plain greedy token-for-token; stochastic (`temperature > 0`) runs fall back to plain decoding.
- Prompt 1 hit the 128-token cap inside reasoning (expected model behavior for this prompt); Prompt 2 shows complete `[THINK]...[/THINK]` and exact 493. A 256-token probe of Prompt 1 also remained in reasoning, confirming this is model verbosity rather than tokenizer/forward corruption.

---

## Milestone 4 — Bottleneck elimination, serve wiring, and kernel roofline (2026-12-18)

Host: RTX 5070 (12,227 MiB, ~10.5 GiB free at start), 31 GiB RAM, `MemAvailable` ~16.5–17.4 GiB.
All commands use `--ctx 32768 --max-tokens 128` unless stated; greedy; profile files under `target/tmp/` so the shared checkpoint directory is untouched.
`E030` above is the M3 before-baseline; `E040` onward are the M4 after measurements.

### What was changed (root causes)

1. **Router/norm timing anomaly:** profiler now records compute-stream spans with preallocated CUDA events and reports `RouterNorm` (GPU) separately from `RouterHostWait` (host pinned readback / event wait) and `HostPrep`, with separate `prefill_phases` / `decode_phases` lines. Removed unnecessary full-stream synchronizations around router readback where event waits suffice; the GPU timer flush is once per forward. `E032` conflated GPU launch/queue wait with `router_norm`; the split shows the real cost is host-side router readback/wait (~14.9 ms/tok cumulative overlapping decode) plus `router_norm_gpu` (~4.6 ms/tok), not a slow 512x3072 GEMV (`bf16_gemv_f32` ceiling is 5.82 µs at M=1, 541.5 GB/s in the roofline below).
2. **Two-class exact-slab hot VRAM pool:** `crates/engine/src/cache.rs` now allocates class 0 (26 AbsVQ layers, exact 1,818,624 B/slot) and class 1 (2 MXFP4 layers, exact 2,285,568 B/slot). Hot slots increased from 2,227 uniform slots (4.740 GiB) to 2,688 slots = 2,304 AbsVQ + 384 MXFP4 (4.720 GiB at ram10 fresh; +461 slots, +20.7%) with zero intra-class padding waste.
3. **Persistent hotness profile:** `crates/engine/src/hot_profile.rs` (57,344 B = 28×512 f32, EMA 0.95 fold of GPU route counters, atomic save) drives `prewarm_store` ranked by actual popularity (VRAM first, then RAM). Default path `<model_dir>/hot_profile.bin`; experiments use explicit `--profile-path`.
4. **Prefetch / lookahead / CPU lane:** layer+1 and optional layer+2 `gate` lookahead wired (`--prefetch-depth`, default 2), NVMe-only cold prefetch with QD batching, and `--cpu-lane` wired for AVX2 execution of RAM-resident experts instead of H2D DMA. Both are available as flags; measured results below show they are not default-on wins on this workload.
5. **Serve wiring:** `ServeBackend` implements `nemochonk_server::InferenceBackend` for `Engine`; `nemochonk serve` supports all common flags, graceful SIGTERM drain, and profile save on drop.
6. **CUDA correctness fix found by the benchmark:** `DeviceBuf::copy_from_host`, `copy_to_host`, and `copy_from_device` used legacy `cuMemcpy*_v2`, which is not ordered with our `CU_STREAM_NON_BLOCKING` priority stream. Under larger uploads (GDP conv M=4: 135–203 KB) this produced nondeterministic stale elements (11–168 bad outputs, BF16 NaN 0x7FFF) and `state` mismatches. Fixed in `crates/cuda/src/lib.rs` by synchronizing the context in the synchronous-copy helpers. Also replaced the untyped `raw_launch` arg packer with typed `RawArg { Ptr, I32, U32, F32 }` so benchmark launches match CUDA kernel ABI exactly. After the fix, the benchmark ran 3/3 times identically PASS, and `cargo test --release -p nemochonk-kernels -- --nocapture` passed **18/18 tests in 3.22 s** (`target/tmp/m5_kernels_tests.log`), including all real-weight numerical oracles.

### Milestone 4 A/B ledger

| ID | Date | Milestone | Hypothesis / config | Command / config | Result | Correctness / floors | Verdict | Notes / artifacts |
|---|---|---|---|---|---|---|---|---|
| E040 | 2026-12-18 | M4 | Fresh-profile plain baseline (`--ram-gb 10 --ctx 32768 --max-tokens 128`, profile absent) vs E030 | `nemochonk verify --model-dir … --ram-gb 10 --ctx 32768 --max-tokens 128 --profile-path target/tmp/m5_plain10_fresh.bin` | init 6.775s; prefill **44.58 tok/s** (1.570s, 70 tok); decode **29.30 tok/s** (8.670s, 254 tok); total 10.262s; hot VRAM 4.720 GiB / 2688 slots (2304 AbsVQ + 384 MXFP4); RAM 10.000 GiB (5797 slots), prewarm 5797/2688; VRAM 74.3% / RAM 15.7% / NVMe 10.0% (90,720 req; DMA 42.63 GB, NVMe 16.71 GB); min VRAM free 1.165 GiB; min MemAvail 5.285 GiB; profile nonzero=0 → saved 57 KiB | Prompt1 coherent; Prompt2 contains `493` and clean reasoning; verification OK; no NaN/gibberish | KEEP | `target/tmp/m5_plain10_fresh.log`; **vs E030:** prefill +15.1%, decode +30.0% (22.55→29.30 tok/s), total -21.6% (13.096→10.262s) |
| E041 | 2026-12-18 | M4 | Warming persistent profile picks actually hot experts | Copy E040 profile → `m5_plain10_warm.bin`; same command/config | init 12.811s; prefill **66.88 tok/s** (1.047s); decode **30.06 tok/s** (8.449s); total 9.515s; NVMe misses **7.4%** (6685) vs 10.0%; RAM hits 17.8% vs 15.7%; DMA 41.78 GB, NVMe 12.29 GB vs 16.71 GB; profile nonzero=8483; min VRAM free 1.165 GiB; min MemAvail 5.348 GiB | Same outputs as E040 (greedy exact); verification OK | KEEP | `target/tmp/m5_plain10_warm.log`; **warm vs fresh:** prefill +50.0% (44.58→66.88), decode +2.6% (29.30→30.06), NVMe bytes -26.4% |
| E042 | 2026-12-18 | M4 | Plain profiler phase breakdown with warm profile | Copy warm → `m5_plain10_profile.bin`; add `--profile` | aggregate prefill **67.22 tok/s** (1.041s), decode **29.18 tok/s** (8.703s), total 9.763s; `prefill_phases`: dense_trunk_gpu=407.77 vram_moe_gpu=291.98 pcie_dma_wait=43.65 nvme_wait=531.25 router_norm_gpu=34.83 router_host_wait=419.34 host_prep=18.57; `decode_phases`: dense_trunk_gpu=3542.95 vram_moe_gpu=1225.87 pcie_dma_wait=319.91 nvme_wait=3158.94 router_norm_gpu=1167.82 router_host_wait=3788.79 host_prep=142.19; min VRAM 1.135 GiB, min MemAvail 5.312 GiB | Same outputs; verification OK | KEEP | `target/tmp/m5_plain10_profile.log`; phases overlap by design (intra-block shortcut MoE overlap), so phase sum ≠ wall time; compare E032's conflated `router_norm` 9.21 ms/tok |
| E043 | 2026-12-18 | M4 | MTP depth=3 + `--prefetch-ahead` at ram10 (warm profile) | Copy warm → `m5_mtp10.bin`; add `--mtp --prefetch-ahead` | init 17.837s; prefill 56.22 tok/s (1.245s); decode 20.47 tok/s (12.408s); total 13.676s; MTP rounds=103 drafted=309 accepted=152 **accept_rate=49.2%**; requests 134,960; VRAM 74.2% / RAM 21.5% / NVMe misses 4.3% (5842); DMA 63.66 GB, NVMe 38.38 GB; hot VRAM 3.907 GiB / 2208 slots; min VRAM 1.165 GiB; min MemAvail 5.614 GiB | Outputs byte-identical to plain warm; verification OK | FAIL (not default) | `target/tmp/m5_mtp10.log`; **vs E041 plain:** prefill -15.9%, decode -31.9%; extra 66,890 requests and 3.1× NVMe bytes outweigh 49.2% acceptance |
| E044 | 2026-12-18 | M4 | MTP + prefetch profiler breakdown | Copy warm → `m5_mtp10_profile.bin`; add `--mtp --prefetch-ahead --profile` | prefill 56.30 tok/s (1.243s), decode 20.36 tok/s (12.476s), total 13.737s; accept 49.2%; `prefill_phases`: dense=407.95 vram=292.28 pcie=33.33 nvme=693.94 router_gpu=76.08 router_host=451.94 host_prep=67.40 draft=3.24 verify=0.00; `decode_phases`: dense=4957.22 vram=1656.50 pcie=195.16 nvme=4970.87 router_gpu=1361.12 router_host=4863.55 host_prep=1042.55 mtp_draft=611.22 mtp_verify=37.85; min VRAM 1.194 GiB; min MemAvail 5.600 GiB | Same outputs; verification OK | FAIL (not default) | `target/tmp/m5_mtp10_profile.log`; MTP draft+verify adds host_prep 1042 ms and nvme_wait 4971 ms vs plain E042 3159 ms |
| E045 | 2026-12-18 | M4 | `--ram-gb 14` (request exceeds floor available; engine clamps) | Copy warm → `m5_plain14.bin`; `--ram-gb 14` | MemAvailable before=18,189,112 kB (17.35 GiB); requested 14 GiB, **actual pinned budget clamped to 11.101 GiB** (5975 AbsVQ + 460 MXFP4; prewarm 6435 RAM / 2686 hot); init 23.538s; prefill **74.07 tok/s** (0.945s); decode **30.97 tok/s** (8.202s); total 9.173s; VRAM 74.8% / RAM 19.5% / NVMe 5.7% (5202; DMA 41.80 GB, NVMe 9.57 GB); min VRAM 1.165 GiB; **min MemAvail 5.674 GiB** (≥4.5 floor) | Same outputs; verification OK | KEEP (when host has RAM; not 14 GiB honored) | `target/tmp/m5_plain14.log`; **vs ram10 E041:** prefill +10.7% (66.88→74.07), decode +3.0% (30.06→30.97), NVMe misses -1.7 pp, NVMe bytes -22.1%; init slower 23.5s due larger O_DIRECT prewarm |
| E046 | 2026-12-18 | M4 | `--cpu-lane` AVX2 RAM-hit lane vs PCIe DMA | Copy warm → `m5_cpu_lane10.bin`; add `--cpu-lane` | init 5.222s; prefill 44.44 tok/s (1.575s); decode 26.45 tok/s (9.603s); total 11.208s; DMA 0.00 GB, NVMe 10.46 GB; VRAM 73.5% / RAM 20.0% / NVMe 6.5% (5914); min VRAM 1.165 GiB; min MemAvail 6.361 GiB | Output coherent, prompt2 `493`; greedy text differs slightly from DMA path (AVX2 accumulation order); verification OK | FAIL (not default) | `target/tmp/m5_cpu_lane10.log`; vs plain E041 decode -12.0%, prefill -33.6%; DMA removed but CPU compute slower than Gen5 H2D |
| E047 | 2026-12-18 | M4 | `--prefetch-ahead` alone (no MTP) | Copy warm → `m5_prefetch10.bin`; add `--prefetch-ahead` | init 5.146s; prefill 58.41 tok/s (1.198s); decode 24.11 tok/s (10.535s); total 11.759s; NVMe misses 5.2% (4706) but NVMe bytes **28.11 GB** vs 12.29 GB; DMA 41.94 GB; min VRAM 1.165 GiB; min MemAvail 6.311 GiB | Same outputs as plain warm; verification OK | FAIL (not default) | `target/tmp/m5_prefetch10.log`; lookahead reduces miss count (-2.2 pp) but over-prefetches wrong experts (+129% NVMe bytes), decode -19.8% vs E041 |

### Server live smoke (Milestone 4 task 3)

Command: `nemochonk serve --model-dir /home/ilyaas/models/nemochonk-nano-siphon-5090-8d90b7b0 --ram-gb 10 --ctx 131072 --mtp --prefetch-ahead --cpu-lane --profile-path target/tmp/m5_serve_profile.bin --host 127.0.0.1 --port 18087`.
Result: init 5.416s; dense 4.041 GiB; hot VRAM 3.534 GiB / 1988 slots (1604 AbsVQ + 384 MXFP4); RAM 10.000 GiB (5382+415); KV 0.497 GiB; MTP experts 0.680 GiB.
- `GET /v1/models`: HTTP 200, id `nemochonk-nano-95b-a7b-siphon-5090`, `max_model_len=131072`.
- `POST /v1/chat/completions` non-stream (`"What is 17 * 29?"`, temp 0, max_tokens 160): finish `stop`, usage 23 prompt / 85 completion; `reasoning_content` clean, `content="17 × 29 = **493**."`; no `[THINK]`/`[/THINK]` leaked.
- Same request with `stream:true`: 84 SSE chunks, finish `stop`, accumulated `content="17 × 29 = **493**."`, `reasoning_has_493=true`, `content_has_493=true`, `leaked_tags=false`.
- SIGTERM: `serve: signal received, draining...` then `serve: shutdown complete (drained=true)`; process exited; `nvidia-smi --query-compute-apps` showed only the pre-existing `sunshine` process (168 MiB), zero leftover nemochonk GPU processes.
Artifacts: `target/tmp/m5_serve.log`, `target/tmp/m5_models.json`, `target/tmp/m5_chat_nonstream.json`, `target/tmp/m5_chat_stream.sse`.

### Kernel roofline oracle — `bench_kernels` (RTX 5070, 10 warmup + 50 timed CUDA-event iterations)

Command: `TMPDIR=$PWD/target/tmp cargo run --release -p nemochonk-kernels --example bench_kernels` (also ran directly as `target/release/examples/bench_kernels`; final log `target/tmp/bench_kernels_final.log`; 3/3 deterministic PASS runs `target/tmp/run_1.log`–`run_3.log`). Every row has a hard numerical assertion against the CPU FP32 reference; median µs; GB/s uses bytes moved per iteration (including input/output as listed in code); % is against the 580 GB/s GDDR7 ceiling.

| Kernel | Shape | Median µs | GB/s | TFLOPS | %580 GB/s | max_abs_err | tol | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| int8_gemv_bf16 | [9216,3072] M=1 | 57.06 | 497.3 | 0.99 | 85.7% | 3.9045e-3 | 2.0e-2 | PASS |
| int8_gemv_bf16 | [9216,3072] M=4 | 214.72 | 132.5 | 1.05 | 22.8% | 5.0876e-3 | 2.0e-2 | PASS |
| int8_gemv_bf16 | [12288,3072] M=1 | 75.46 | 501.3 | 1.00 | 86.4% | 3.8970e-3 | 2.0e-2 | PASS |
| int8_gemv_bf16 | [12288,3072] M=4 | 284.35 | 133.4 | 1.06 | 23.0% | 3.9055e-3 | 2.0e-2 | PASS |
| int8_gemv_bf16 | [4096,3072] M=1 | 28.35 | 444.9 | 0.89 | 76.7% | 3.8936e-3 | 2.0e-2 | PASS |
| int8_gemv_f32 | [262144,3072] M=1 | 1546.93 | 521.9 | 1.04 | 90.0% | 2.3842e-7 | 8.0e-2 | PASS |
| int8_gemv_f32 | [262144,3072] M=4 | 6016.75 | 134.7 | 1.07 | 23.2% | 2.9802e-7 | 8.0e-2 | PASS |
| int8_gemm_bf16 | [9216,3072] M=64 | 1205.98 | 24.8 | 3.00 | 4.3% | 3.9054e-3 | 3.0e-2 | PASS |
| int8_gemm_bf16 | [9216,3072] M=128 | 2343.62 | 13.4 | 3.09 | 2.3% | 3.9035e-3 | 3.0e-2 | PASS |
| bf16_gemv_f32 | [512,3072] M=1 | 5.82 | 541.5 | 0.54 | 93.4% | 9.5367e-7 | 3.0e-2 | PASS |
| bf16_gemv_f32 | [512,3072] M=4 | 14.02 | 226.8 | 0.90 | 39.1% | 1.4305e-6 | 3.0e-2 | PASS |
| moe_w1_absvq4d256_multi | E=10 [4096,768] M=1 | 46.78 | 261.0 | 1.34 | 45.0% | 2.3842e-7 | 1.0e-1 | PASS |
| moe_w1_absvq4d256_multi | E=10 [4096,768] M=4 | 141.02 | 346.3 | 1.78 | 59.7% | 5.7220e-6 | 1.0e-1 | PASS |
| moe_w2_absvq8d16_accum_multi | E=10 [768,4096] M=1 | 65.25 | 96.7 | 0.96 | 16.7% | 1.3877e-7 | 5.0e-2 | PASS |
| moe_w2_absvq8d16_accum_multi | E=10 [768,4096] M=4 | 254.02 | 99.4 | 0.99 | 17.1% | 1.3877e-7 | 5.0e-2 | PASS |
| moe_w1_mxfp4_multi | E=10 [4096,768] M=1 | 245.95 | 68.6 | 0.26 | 11.8% | 0.0000e0 | 1.5e-1 | PASS |
| moe_w1_mxfp4_omma | E=10 [4096,768] M=1 | 61.09 | 276.2 | 1.03 | 47.6% | 0.0000e0 | 2.0e-1 | PASS |
| moe_w1_mxfp4_multi | E=10 [4096,768] M=4 | 753.38 | 89.6 | 0.33 | 15.4% | 0.0000e0 | 1.5e-1 | PASS |
| moe_w1_mxfp4_omma | E=10 [4096,768] M=4 | 70.90 | 245.0 | 3.55 | 42.2% | 0.0000e0 | 2.0e-1 | PASS |
| moe_w1_absvq8d256_multi | E=10 [4096,768] M=1 | 54.98 | 150.6 | 1.14 | 26.0% | 4.7684e-7 | 1.0e-1 | PASS |
| gdp_conv1d_silu | C=16896 M=1 | 2.83 | 143.2 | 0.05 | 24.7% | 0.0000e0 | 5.0e-2 | PASS |
| gdp_conv1d_silu | C=16896 M=4 | 3.70 | 164.6 | 0.15 | 28.4% | 0.0000e0 | 5.0e-2 | PASS |
| gdp_conv1d_silu | C=16896 M=64 | 14.02 | 332.7 | 0.62 | 57.4% | 2.4414e-4 | 5.0e-2 | PASS |
| gdp_delta_h3_gate_norm | M=1 | 14.05 | 115.1 | 0.17 | 19.8% | 1.4901e-8 | 5.0e-2 | PASS |
| gdp_delta_h3_gate_norm | M=4 | 43.76 | 39.5 | 0.22 | 6.8% | 1.4901e-8 | 5.0e-2 | PASS |
| gdp_delta_h3_gate_norm | M=64 | 634.56 | 6.2 | 0.24 | 1.1% | 2.4414e-4 | 5.0e-2 | PASS |
| dsa_indexer_scores_fp8 | pos=2048 n_keys=2049 | 6.26 | 44.7 | 0.34 | 7.7% | 4.6566e-10 | 2.0e-2 | PASS |
| dsa_indexer_topk2048 | pos=2048 n_keys=2049 | 22.06 | 0.7 | 0.00 | 0.1% | 0.0000e0 | 1.0e-6 | PASS |
| dsa_mqa_attn_nvfp4 | pos=2048 n_keys=2049 | 7491.26 | 0.1 | 0.00 | 0.0% | 3.0518e-5 | 5.0e-2 | PASS |
| dsa_indexer_scores_fp8 | pos=32768 n_keys=32769 | 41.15 | 108.3 | 0.82 | 18.7% | 6.9849e-10 | 2.0e-2 | PASS |
| dsa_indexer_topk2048 | pos=32768 n_keys=32769 | 524.48 | 0.3 | 0.00 | 0.0% | 0.0000e0 | 1.0e-6 | PASS |
| dsa_mqa_attn_nvfp4 | pos=32768 n_keys=32769 | 7495.38 | 0.1 | 0.00 | 0.0% | 6.1035e-5 | 5.0e-2 | PASS |
| wide_residual_read_norm | dim=3072 M=1 | 7.34 | 6.7 | 0.00 | 1.2% | 3.7253e-9 | 4.0e-2 | PASS |
| wide_residual_write | dim=3072 M=1 | 5.82 | 14.8 | 0.00 | 2.5% | 5.9605e-8 | 2.0e-2 | PASS |
| wide_residual_read_norm | dim=3072 M=4 | 7.36 | 24.2 | 0.00 | 4.2% | 3.9062e-3 | 4.0e-2 | PASS |
| wide_residual_write | dim=3072 M=4 | 5.82 | 59.1 | 0.00 | 10.2% | 5.9605e-8 | 2.0e-2 | PASS |

### Top roofline gaps exposed for follow-up

- **`dsa_mqa_attn_nvfp4`: 7.49 ms per layer-call at 2,048 attended keys (0.1 GB/s)**. One warp per head, sequential `warp_sum_all` + 2 `expf` + dependent K/V decode per key across 16 blocks with only 16 warps total. At 8 DSA layers this can dominate long-context decode if not fixed; it is the single largest kernel gap. In the current 128-token verify windows the attended set is short, so aggregate decode is still 29–30 tok/s; the roofline is the long-context warning.
- **INT8 M=4 GEMV and GEMM**: M=1 is near-ceiling (444–522 GB/s, 77–90%), but M=4 drops to 132–135 GB/s and M=64/128 GEMM runs at ~3 TFLOPS (13–25 GB/s). Multi-token prefill batching and MTP verification pay this.
- **`moe_w2_absvq8d16_accum_multi`: ~97–99 GB/s (16.7–17.1%)** despite exact AbsVQ-8D-16; 10-expert W2 is ~65 µs at M=1 and ~254 µs at M=4. `moe_w1_absvq4d256_multi` is 261 GB/s M=1 / 346 GB/s M=4; `moe_w1_mxfp4_multi` scalar path is only 69–90 GB/s while `moe_w1_mxfp4_omma` reaches 245–276 GB/s (M=4 3.55 TFLOPS), confirming the OMMA.SF path is the right MXFP4 kernel.
- **`moe_w1_absvq8d256_multi` (MTP W1)**: 151 GB/s / 55 µs for 10 experts at M=1 — one more reason MTP is currently net-negative on this workload.
- **`gdp_delta_h3_gate_norm` at M=64**: 635 µs (6.2 GB/s); per-head blocks loop tokens sequentially and update the 64×128 state three times per token. Prefill chunking at 64 is bounded by this; smaller chunks or cross-token parallelism would help.
- **`dsa_indexer_topk2048`**: 524 µs at pos 32768 (binary search over 32k floats per layer) and 22 µs at pos 2048; `dsa_indexer_scores_fp8` is only 6/41 µs.
- **Small kernels / launch overhead**: wide residual read/write 5.8–7.4 µs (1–10% of 580 GB/s) — launch-bound; batch them or fold into adjacent kernels if hot.

### Milestone 4 acceptance notes

- Default recommendation on this host/workload: plain PCIe Gen5 DMA path, ram-gb 10–11.1 (floor-clamped), warm persistent hotness profile, two-class hot VRAM pool. Do **not** default-enable `--mtp`, `--prefetch-ahead`, or `--cpu-lane` until the gaps above are closed; flags remain for A/B testing and future tuning.
- Floors held in every run: min VRAM free ≥ 1.135 GiB (≥1 GiB), min MemAvailable ≥ 5.285 GiB (≥4.5 GiB). `--ram-gb 14` was clamped by `min(cli, MemAvailable - 4.5 GiB)` to 11.101 GiB pinned; the host did not have 14 GiB + 4.5 GiB free.
- Re-run correctness gate after final edits: `cargo test --release -p nemochonk-kernels -- --nocapture` → `18 passed; 0 failed` (3.22s); `bench_kernels` → all 36 rows `ALL_KERNELS_PASSED` (3 consecutive runs before final log); live `verify` outputs coherent with exact 493 on prompt 2 across every A/B configuration; live server non-stream + SSE both return clean `reasoning_content`/`content` with no leaked tags and graceful drain on SIGTERM.

---

## Milestone 5 / Step 6 — Engine-level speedup push (2026-12-18)

Host: RTX 5070 (12,227 MiB), 31 GiB RAM; `TMPDIR=$PWD/target/tmp`; all live runs enforce ≥1 GiB free VRAM and ≥4 GiB `MemAvailable`.
Reference pre-M5 baseline binary was built from `HEAD` (`target/tmp/nemochonk_baseline`) and profiled against the same `r3_*` warm profiles; M5 binaries run the same prompts/configs with the modifications below.

### What changed

1. **Split-MQA wired into the engine** (`crates/engine/src/ops.rs`, `forward.rs`, `scratch.rs`):
   - Added `ScratchLayout.dsa_partials` (798,720 B = 48 splits × 16 heads × 260 f32) as a static, CUDA-Graph-safe scratch allocation.
   - `Gpu::dsa_mqa_attn` now routes every DSA attention (8 main layers + MTP layer, both decode and prefill rows) through `dsa_mqa_split_kernel` (grid `splits = min(48, ceil(n_attend/16))`, block 512) followed by `dsa_mqa_merge_kernel` (grid 128, block 256) whenever `n_attend > 128`; `≤128` remains the direct kernel.
   - Compared with the direct kernel's 7,495 µs at 2,048 attended keys in the M4 roofline, split-MQA uses the 11.5 µs path from the Astra kernel suite.
2. **True intra-block NVMe/DMA + GPU overlap** (`crates/engine/src/forward.rs`):
   - Per-block router kernels are queued first, then **attention/wide-write/shared-or-dense FFN are queued on `compute_stream` BEFORE the host waits on `router_event`**. The host wakes on `router_event` and immediately reads mapped router IDs/weights.
   - Expert classification pins RAM hits, submits **one batched QD-batched (`io_uring`) NVMe wave for the block's unique cold experts BEFORE any RAM DMA or array uploads**, and only then releases previous pins, issues RAM H2D DMAs, and uploads arrays.
   - Pure-VRAM hot experts launch **W1 on `compute_stream` immediately, before the host blocks in `finish_moe`**. W1 output is kept in separate hot/cold compact buffers (`moe_h_rot` / `moe_h_cold`) and W2 remains a single E=10 launch per token in the original top-10 order using full arrays, preserving bit-identical W2 accumulation order to the pre-M5 engine. A `staged_experts` guard keeps an expert first seen as RAM/NVMe in the cold group for all later rows of the same batch (fixing a same-block hot-map aliasing case).
   - `finish_moe` reaps one completion batch at a time and issues H2D DMA for each NVMe expert as soon as it becomes RAM, then arms one DMA event before staged experts; cold/RAM W1/W2 run after the event.
   - Lookahead prefetch (`k=1` only) is submitted **after** hot W1 is queued, using only leftover QD and never delaying current cold reads/attention.
   - Prefill NVMe waves are batched at QD=32 per layer and attention/shared/hot work is queued ahead of the wait. Default requested `chunk_size` is 64 (effective 38 with the current class-1 slot budget).
3. **CUDA Graphs** (`crates/engine/src/graphs.rs`, `EngineGraphs`):
   - Fixed-shape subgraphs captured once at init: per-block MoE router front (wide reads + gate + select), router post (down projection + H256), and block core (GDP mixer + wide-write + shared/dense FFN; for DSA blocks the wide-write + FFN tail with dynamic DSA attention kept outside). Captured for `rows=1, snapshots=false` (plain decode + MTP draft main layers) and `rows=4, snapshots=true` (MTP verify) when `--mtp` is active: **96 graphs (non-MTP) / 197 graphs (MTP)**, capture time **4.07 ms**.
   - MTP draft captures front, mid, tail_a, and tail_b (MoE + lm_head + `gpu_argmax_f32` for logits path; no-logits variant also captured). `mtp_argmax_done` lets `draft_chain` read `sample_id` directly from the graph result.
   - Toggle: `--no-cuda-graphs` (default enabled; `--cuda-graphs` to force).
4. **Parallel exact `router_select_from_logits_kernel`** (`crates/engine/csrc/engine_ops.cu`):
   - Replaced the single-thread 512×10 sequential selection with 256-thread parallel exact top-1 selection ×10 iterations using the identical comparator (`key desc`, lowest expert index wins ties) and identical sequential weight-sum/scale formula; top-10 IDs and weights are bit-identical to the old kernel.
   - `router_norm_gpu` dropped **453.14 → 141.61 ms** in the MTP profile (-68.8%).
5. **`--ram-gb auto`** (`crates/engine/src/lib.rs`, `src/main.rs`):
   - `ram_gb_auto` uses `min(24 GiB, MemAvailable - 4.5 GiB)` at post-GPU-allocation time and then still enforces the ≥4 GiB `MemAvailable` floor after prewarm.
   - Measured 32K-context auto budget: **11.211 GiB pinned** (6499 experts: 6034 AbsVQ + 465 MXFP4); at 131072 context auto pinned 11.668 GiB (6764 experts) with KV 0.441 GiB (plain) / 0.497 GiB (MTP).
6. **Fast prewarm** (`crates/engine/src/lib.rs`):
   - Per-layer selected expert IDs are sorted ascending so O_DIRECT walks each packed layer slab sequentially, and fetching uses full QD=32 waves (`submit_prefetch` then `drain`) instead of one-request refills.
   - Measured `prewarm` phase **1.698 s** for 5797 RAM experts (plus 5797? cache warm set; dense load is a separate 5–9 s page-cache-dependent step).
7. **Confidence-capped prefetch** (`--prefetch-cap`, default 3; `--prefetch-ahead` remains off by default):
   - k=1 only; ranks unique NVMe-only candidates of layer b+1 by router weight descending, takes top `cap`, submits only when the ring has room; `--prefetch-cap 0` disables lookahead GPU/submit work even if `--prefetch-ahead` is passed.
8. **Long-context CLI/results**: added `--prompt-file` (avoids 128 KB argv limits for 32K/110K prompts) and updated `--help`.

### Milestone 5 A/B ledger

| ID | Config / command | Result (median of 3 where stated) | Outputs / floors | Verdict | Artifacts |
|---|---|---|---|---|---|
| E050 | Pre-M5 HEAD binary, plain ram10 warm (`nemochonk_baseline verify … --ram-gb 10 --ctx 32768 --max-tokens 128`) | prefill 98.86 tok/s, decode **41.54 tok/s**, total 6.844 s; prompt2 decode 41.24 | prompt2 493, coherent | before baseline | `target/tmp/m6_baseline_plain.log` |
| E051 | Pre-M5 HEAD binary, MTP ram10 warm (`--mtp --profile`) | prefill 77.73, decode **46.48 tok/s** (prompt1 41.81 / prompt2 52.34), total 6.388 s; accept 50.5%; phases: dense957.77 vram480.75 pcie455.83 nvme2715.94 router_norm453.14 router_host1340.35 host_prep120.34 mtp_draft409.97 mtp_verify37.08 | prompt2 493; minVRAM1.165 GiB / minMemAvail5.716 GiB | before baseline (matches user r3 46.51) | `target/tmp/m6_baseline_mtp.log` |
| E052 | M5 split-MQA + exact-order overlap + parallel router + graphs, MTP ram10 warm profile | decode **52.77 tok/s** aggregate (prompt2 56.76), total 5.572 s; accept 53.3%; phases: dense953.22 vram642.35 pcie378.97 nvme2593.34 router_norm**141.61** router_host902.90 host_prep123.12 mtp_draft**376.72** mtp_verify36.63 | prompt2 493; minVRAM1.143 GiB / minMemAvail5.938 GiB | **+13.5% decode vs E051**, router_norm -68.8% | `target/tmp/m6_router_mtp.log` |
| E053 | CUDA graph A/B on MTP ram10: `--no-cuda-graphs` off (2 runs) vs default on (2 runs, 197 graphs) | off: decode **52.90 / 52.38 tok/s** (4.802/4.850 s), dense934.29/934.19, vram622.51/622.42, nvme2574.95/2618.13, router_norm142.74/143.10, mtp_draft370.34/370.86; on: decode **51.08 / 50.36 tok/s** (4.972/5.044 s), dense945.99/951.91, vram638.48/641.80, nvme2707.11/2707.92, router_norm137.82/142.63, mtp_draft376.40/377.51, router_host868.26/969.11 | bit-identical outputs on/off; small subgraph graph-launch overhead ~2–3% slows this workload | graphs captured (96/197, 4.07 ms); default remains enabled per toggle wording; `--no-cuda-graphs` is faster for max throughput | `target/tmp/m6_gab_off_*.log`, `m6_gab_on_*.log` |
| E054 | MTP prefetch cap A/B on ram10 MTP, `--prefetch-ahead --prefetch-cap {0,2,4}` | cap0: decode **52.11 tok/s** (4.874 s), NVMe 15.29 GB, misses 7.5%; cap2: 49.60 (5.121 s), NVMe 19.75 GB, misses 6.2%; cap4: 47.29 (5.371 s), NVMe 22.66 GB, misses 5.6% | bit-identical outputs | cap 0 strictly fastest; keep prefetch off by default (no default regression) | `target/tmp/m6_pf_cap{0,2,4}.log` |
| E055 | Plain `--ram-gb 10` warm median of 3 (`--ctx 32768 --max-tokens 128`) | prefill 97.38/98.89/99.03 → **98.89 tok/s**; decode 48.32/47.81/50.18 → **48.32 tok/s**; total 5.996/6.043/5.788 → **5.996 s**; prompt2 decode 46.30/46.89/51.36 | prompt2 493; minVRAM1.157 GiB; minMemAvail6.288 GiB | **+16.3% decode vs E050** | `target/tmp/m6_med_a_{1,2,3}.log` |
| E056 | MTP `--ram-gb 10` warm median of 3 | prefill 95.81/91.33/93.63 → **93.63**; decode 53.04/50.92/54.58 → **53.04 tok/s**; total 5.543/5.776/5.428 → **5.543 s**; accept 53.3%; prompt2 decode 54.86/55.29/60.32 | prompt2 493; minVRAM1.143 GiB; minMemAvail6.281 GiB | **+14.1% decode vs E051**; +20.5% prefill | `target/tmp/m6_med_b_{1,2,3}.log` |
| E057 | MTP `--ram-gb auto` warm median of 3 | auto RAM 11.211 GiB; prefill 131.31/125.73/153.83 → **131.31**; decode 62.89/59.87/60.73 → **60.73 tok/s**; total 4.596/4.832/4.761 → **4.761 s**; accept 53.3%; prompt2 decode 72.61/64.77/65.39 → **65.39** | prompt2 493; minVRAM1.143 GiB; **minMemAvail4.418 GiB** (≥4) | **+30.7% decode vs E051**, +14.5% vs ram10 | `target/tmp/m6_med_c_{1,2,3}.log` |
| E058 | 4,096-token prompt (exact, `--ctx 32768 --ram-gb auto --max-tokens 16`) | `prompt_tokens=4096`; prefill **386.39 tok/s** (10.601 s); decode **35.25 tok/s** (15 tok, 0.426 s); NVMe 7.82 GB | coherent `[THINK]I need respond to user huge repeated text…`; minVRAM1.157 GiB; minMemAvail4.817 GiB | split-MQA works; long prompt prefill | `target/tmp/m6_4k_exact.log`, `p4096.txt` |
| E059 | 32K-context prompt (`--ctx 32768 --ram-gb auto --max-tokens 16`) | `prompt_tokens=32556` (chat template + max_tokens leaves 196 slots); prefill **356.69 tok/s** (91.272 s); decode **29.65 tok/s** (15 tok, 0.506 s); auto RAM 11.211 GiB; KV0.124 GiB; NVMe14.14 GB | coherent long prompt output; minVRAM1.157 GiB; minMemAvail**4.205 GiB** (≥4) | 652× split path prevents 60 ms/tok DSA stall | `target/tmp/m6_32k.log`, `p32768.txt` |
| E060 | 110K-context prompt at 128K context (`--ctx 131072 --ram-gb auto --max-tokens 16`) | `prompt_tokens=109556`; prefill **309.89 tok/s** (353.534 s); decode **31.31 tok/s** (15 tok, 0.479 s); auto RAM 11.668 GiB; KV0.441 GiB; NVMe30.08 GB; phases overlap: dense148.8s + vram127.9s + router_host292.8s + nvme20.2s vs wall354.0s | coherent long prompt output; minVRAM1.157 GiB; minMemAvail**4.367 GiB** (≥4) | long-context decode stays ~31 tok/s, no 60 ms/tok stall | `target/tmp/m6_110k.log`, `p110k.txt` |
| E061 | 128K-context MTP allocation/decode sanity (`--ctx 131072 --mtp --ram-gb auto --max-tokens 12`) | KV **0.497 GiB**, MTP experts 0.680 GiB, snapshots0.118 GiB, hot VRAM 3.519 GiB/1979 slots, RAM12.141 GiB/7039 local; decode **62.93 tok/s** on 11 tokens, accept58.3% | `output: [THINK]I need respond to arithmetic 17*29…`; minVRAM1.143 GiB; minMemAvail6.008 GiB | MTP + 128K KV allocation verified | `target/tmp/m6_128k_mtp.log` |

### Parity / correctness notes

- Every M5 A/B run (`m6_med_*`, `m6_gab_*`, `m6_final_*`, and profile runs) produced **byte-identical outputs to each other** on both prompts; prompt 2 is byte-identical to the pre-M5 HEAD binary output and contains exact `493`, clean reasoning, no `[THINK]`/`[/THINK]` leakage into plain content on server tests.
- Prompt 1's final reasoning sentence differs from the pre-M5 direct-MQA baseline only after `n_attend > 128` (first diff at reasoning char 471) because the mandated split-MQA path uses 16-key tiles + 48-way merge instead of the direct kernel's 32-key tile; all tokens before that boundary match exactly. Keep this in mind if strict byte-for-byte parity on long reasoning outputs is required; disabling split for ≤256 attended keys would restore it at the cost of violating the >128 split requirement.
- Requested workspace test gate after final cleanup: `TMPDIR=$PWD/target/tmp cargo test --release --workspace` → **all pass** (cuda 1, kernels 18, model 14, server 13, store 18, tokenizer 16; 80 tests across suites, 0 failed; 7.38 s wall).
- Final plain + MTP 128-token verifies after dead-scratch cleanup (`m6_final_plain.log`, `m6_final_mtp.log`) passed verification and matched reference outputs exactly; plain decode 47.33 tok/s / MTP decode 52.39 tok/s (single runs), minVRAM ≥1.143 GiB, minMemAvail ≥6.592 GiB.
- Server tests (13/13) cover OpenAI endpoints; live `serve` smoke from M4 was not re-run in M5.


---

## Milestone 6 — Final Engine Wiring, GDP Math Fix, and Official Omarchy SAFE Qualification (2026-12-18)

Exact final binary tested on RTX 5070 (12,227 MiB), 32 GiB host RAM, `TMPDIR=$PWD/target/tmp`. Desktop safety floors held: >=1 GiB free VRAM, >=4 GiB `MemAvailable`.

### Final fixes and wiring

1. **Astra Round 4 wiring**
   - Wave-streamed grouped prefill MoE with **cache-invariant per-slot W2 output**: non-atomic `moe_w2_absvq8d16_grouped_slots_kernel`, `moe_z_slots [M*10,768] f32` scratch (7.86 MB), and `moe_combine_slots_kernel` summing `rank = 0..9` in fixed router-rank order. Existing `moe_w2_absvq8d16_grouped_accum_kernel` kept untouched for the kernel oracle.
   - Batched FP8 DSA indexer (`dsa_indexer_scores_fp8_batched_kernel`) wired into prefill; fixed single-row overlaunch (`ceil_div(n_keys,32)`).
   - Fused wide-residual dual read/write norm (`norm_resid.cu`).
   - Mmap `tok_embeddings.weight` (saves 1.5 GiB host RAM), cached base pointer, and reusable 1.5 MiB **pinned staging buffer** with event-guarded reuse before async H2D so DMA never reads pageable mmap pages.
   - `--no-cuda-graphs` default (graphs opt-in); logits-only MTP graph tail added for stochastic MTP.
2. **GPU-resident lossless stochastic MTP** (`temperature > 0`)
   - Removed the `temperature <= 0` restriction on `use_mtp`; greedy argmax draft/verify path preserved bit-exactly for `temp <= 0 || top_p <= 0`.
   - Added `gpu_logits_to_probs_kernel` (exact `max_scaled`/`exp(logits/T-max_scaled)`/top-p float-bit threshold semantics), `gpu_sample_from_probs_kernel`, and single-readback `gpu_spec_verify_kernel` (accept ratio, normalized `max(0,p-q)` residual, zero-mass fallback to `p`, bonus sampling, 8-byte result).
   - Independent Philox streams: draft `(seed ^ DRAFT_TAG, draft_rng_counter)` reset per sequence; accept `(seed ^ ACCEPT_TAG, round*4+i)`; residual `(seed ^ RESIDUAL_TAG, round)`; bonus `(seed ^ BONUS_TAG, round)`.
   - Added explicit `pd <= 0` rejection before the `qd > 0` guard; rollback/catch-up structurally unchanged (`r=0..3` helper test).
3. **GDP Householder-3 decay root-cause fix** (`crates/kernels/csrc/gdp.cu`)
   - `s[i] *= decay_factor` was inside the `r=0..2` loop, decaying state by `g^3` and later updates by `g^2`/`g`; corrected to decay **once** before the three rank-1 updates, matching `laminar/stdlib/mistral5.lam:2497-2521`.
   - Fixed duplicated CPU references in `crates/kernels/src/tests.rs` and `examples/bench_kernels.rs`; added `gdp_delta_decays_state_exactly_once_per_token` (`max_abs_err 5.96e-8`, `g^3` error `0.3849`).
4. **Server defaults** (`crates/server/src/api.rs`, `src/main.rs`)
   - Omitted `max_tokens` now defaults to full remaining context (not capped at 4096).
   - Omitted `seed` in `ServeBackend` now draws a fresh `/dev/urandom` entropy seed per request; explicit `seed: Some(s)` remains deterministic.
   - Added server test for omitted `max_tokens`; all kernel/engine/server tests green.

### Final kernel evidence

- `compute-sanitizer --tool memcheck`: **0 errors**; `--tool racecheck`: **0 hazards** on GDP/sample/verify/combine/grouped-slot tests.
- `cargo test --release --workspace`: **93 passed / 0 failed**.
- `bench_kernels`: **36/36 PASS**, `ALL_KERNELS_PASSED`.
- Post-fix `gdp_delta_h3_gate_norm`: **5.28 µs** M=1 (`max_abs_err 2.2352e-8`), **7.87 µs** M=4 (`2.6077e-8`), **66.86 µs** M=64 (`2.4414e-4`), vs M4 pre-fix `14.05 / 43.76 / 634.56 µs`.

### Final hill-climb medians on exact post-GDP-fix binary (`nemochonk verify`, default 3 prompts, greedy `--temp 0`)

| Config | Aggregate decode median | Prompt 1 / Prompt 2 decode medians | Aggregate prefill median | Total median | MTP accept | Min VRAM free / MemAvailable |
|---|---:|---:|---:|---:|---:|---:|
| Plain `--ram-gb 10` | **42.18 tok/s** (44.62 / 41.58 / 42.18) | 42.16 / 43.24 tok/s | 60.24 tok/s | 6.73 s | — | 1.464 GiB / 5.811 GiB |
| `--ram-gb 10 --mtp` | **49.81 tok/s** (50.60 / 48.70 / 49.81) | 46.16 / **54.98** tok/s | 59.75 tok/s | 5.88 s | **56.1%** (148/264 accepted, 88 rounds) | 1.434 GiB / 6.001 GiB |
| `--ram-gb auto --mtp` (11.566 GiB pinned) | **54.06 tok/s** (54.30 / 46.06 / 54.06) | 49.07 / **61.48** median, **63.21 peak** | 67.96 tok/s | 5.38 s | **56.1%** (148/264 accepted) | 1.434 GiB / 4.166 GiB |

Long-context checks (`--ram-gb 10 --mtp --ctx 131072 --temp 0 --max-tokens 128`):
- 4K (`prompt_tokens=4096`): prefill **491.54 tok/s** (8.333 s), decode **34.67 tok/s** (127 tok, 3.663 s), MTP accept **42.3%** (71/168, 56 rounds), min VRAM 1.463 GiB / Mem 5.763 GiB.
- 32K (`prompt_tokens=32556`): prefill **465.91 tok/s** (69.876 s), decode **31.74 tok/s** (127 tok, 4.002 s), MTP accept **45.7%** (74/162, 54 rounds), min VRAM 1.465 GiB / Mem 5.667 GiB.
- 87,244-token context gate at `--ram-gb 7.5 --mtp`: prefill **240 / 246 tok/s** (Pass 1/2), exact `"58213"` answer both runs.

Why `lab.py` speed gate reports ~20 tok/s vs 32.18 tok/s warm stochastic MTP on a fresh 675-token story: gate runs at `--ram-gb 7.5` with the bumped 1.45 GiB VRAM reserve (fewer hot slots), immediately after the 87K context gate flushed/churned hotness; speed measurement is client-side tokenizer count over the first 30 s after first token including SSE/chunk framing and cold first-token stalls, whereas `verify` uses a warm profile and reports direct decode timer throughput. Gate prompt itself is the 600-word lighthouse story at `temp=0.8`.

### Official Omarchy Local AI 6-gate SAFE proof (two consecutive passes)

`scripts/run-omarchy-gates.sh` defaults: `RAM_GB=7.5`, `NEEDS_HOST_RAM_GB=10.0`, flags `--ctx 131072 --ram-gb 7.5 --mtp` (no `--prefetch-ahead`).

| Metric | Pass 1 | Pass 2 |
|---|---|---|
| Run dir | `scripts/omarchy-runs/20261218T200243Z` | `scripts/omarchy-runs/20261218T201339Z` |
| gates `load/chat/reasoning/tools/context/speed` | all `True` | all `True` |
| Launch SHA-256 | `a09d289eb4f0404e9770ebeb10332be558c2183282a8f5c1d05e135ce5326f04` | identical |
| Decode speed gate | **20.4 tok/s** (613/30 s) | **20.0 tok/s** (599/30 s) |
| Prefill (context gate) | **240 tok/s** (`87244` tok, 363.3 s) | **246 tok/s** (`87244` tok, 355.1 s) |
| Context content | **`"58213"`** | **`"58213"`** |
| VRAM min_free | **1469 MiB** (peak 10358) | **1499 MiB** (peak 10328) |
| MemAvailable min | **7650 MiB** (drop 8.23 GiB) | **7613 MiB** (drop 7.98 GiB) |
| `host_ram_gb_candidate` | **8.23 GiB** | **7.98 GiB** |
| `watchdog_killed` | `no` | `no` |
| `floor_verdict` | **SAFE** | **SAFE** |
| Recipe size | 519 B | 519 B |

Live stochastic MTP at gate temps (separate 675-token story verify, `--ram-gb 7.5 --mtp --seed 0`): `temp=0.8` **53.7%** accept (79/147, 49 rounds, 32.18 tok/s decode); `temp=0.6` **40.2%** accept (70/174, 58 rounds, 28.49 tok/s decode).

---

## Milestone 7 — Astra Round 5 wiring, NVMe/EMA A/B, and final 2-pass Omarchy SAFE (2026-12-18)

Host/workload: RTX 5070 12,227 MiB, 31 GiB host RAM, Samsung PM9F1 NVMe (`io_uring` O_DIRECT ceiling 6.44 GB/s), `TMPDIR=$PWD/target/tmp`; desktop floors >=1 GiB free VRAM and >=4 GiB `MemAvailable` held throughout.

### Kernel rounds landed before engine wiring

- **Round 5A (`b554072`, `crates/kernels/csrc/dense_int8.cu`)**:
  - `int8_gemm` reaches **68.94 TF = 95.7%** of the measured 72.02 TF BF16->F32 `HMMA.16816` ceiling.
  - `bf16_gemm_f32` (router gate / GDP decay+beta) 21-52x faster; `int8_gemv M=4` 1.47-1.75x faster.
- **Round 5B (`f36c627`, `crates/kernels/csrc/moe_absvq.cu`)**:
  - Single-launch 48-SM Tensor Core batched W1/W2 (`moe_w1_absvq4d256_batched_f32_kernel`, `moe_w1_mxfp4_batched_kernel`, `moe_w2_absvq8d16_batched_slots_kernel`): 5.7-11.1x faster than per-expert loops; decode W2/MXFP4 cold -28.6% / -32.1%; W2 batched 37.97 TF = 52.7% of BF16 peak (111% of 34.11 TF FP32 FFMA).
- **Round 5C (`afcb641`, `dsa.cu`, `sample.cu`, `gdp.cu`, `engine_ops.cu`)**:
  - Batched DSA `topk2048` 16.4x; batched `mqa_attn_nvfp4` 3.2x; multi-CTA `sample.cu` 61-147x (`gpu_spec_verify` 13.9 ms -> 112 us); 48-SM `gdp_delta` 1.80x; warp-only `router_select` 3.19x.
  - All rounds verified at 102/102 workspace tests, 36/36 `bench_kernels`, zero spills and zero sanitizer hazards at commit time.

### Engine wiring (uncommitted working tree on top of `afcb641`)

1. **Single-launch batched MoE in `prefill_moe_grouped`** (`forward.rs`, `scratch.rs`, `staging.rs`, `ops.rs`):
   - Per-expert `for (g, rec_ptr)` launch loops replaced by ONE batched W1 + ONE batched W2 launch per hot set and per cold wave.
   - Removed `pf_h_out` scratch; `moe_h_rot [m_cap*10, 4096]` holds all slot outputs directly.
   - Added pinned host + device staging (`crates/engine/src/staging.rs`) for group metadata (`rec_ptrs`, `group_offs`, `group_lens`) in 3 slots (hot up to 512 groups + 2 cold ping-pong 16-group slots) and reusable pinned staging for `flat_ids`, `flat_slots`, `flat_weights`, router arrays, and CPU-lane partials; async `cuMemcpyHtoDAsync_v2` never reads pageable temporary `Vec`s.
2. **2x16 ping-pong `pf_stage` + NVMe lookahead**:
   - Kept exact `PREFILL_WAVE_SLOTS=16`, `PREFILL_STAGE_BUFFERS=2`, slot stride `RECORD_SIZE_MXFP4=2,285,568 B` (`73,138,176 B` = 69.75 MiB `pf_stage`).
   - Two ping-pong events + pin batches (`stage_dma_done[2]`, `stage_compute_done[2]`, `wave_pins[2]`) maintain NVMe(`wi+2`) || DMA(`wi`) || Compute(`wi-2`) overlap.
   - Fixed Scout's **self-eviction bug**: cold groups now partition into RAM-first waves (`Ram` state) then NVMe-only waves; `LayerPins` pins up to `ram_slots - 48` (class-1 MXFP4 312 slots -> budget 264) leaving >=48 unpinned slots for in-flight reads; completed pending-wave experts are pinned immediately after `wait_completions`; pins transfer to the wave buffer and release on `stage_dma_done` with guaranteed error-path cleanup. `resubmits=0` in every run.
   - Added `nvme_resubmits` cache counter.
3. **Batched DSA engine wiring** (`forward.rs`):
   - `rows > 1` (prefill `qn<=16` and MTP verify `rows=4`) uses ONE `dsa_indexer_topk_batched` + ONE `dsa_mqa_attn_batched` (`splits = 48` for `qn<=4`, `12` otherwise -> 192 CTAs), with `dsa_topk_b [16,2048]` and `dsa_partials_b` (3.05 MiB) scratch; `rows==1` keeps single-row path.
4. **Pinned-staged mmap embeddings and chunk size**:
   - `tok_embeddings.weight` remains file-backed mmap with cached base pointer; gathered rows copied into pinned staging (`m_cap*3072*2 = 3.0 MiB` at chunk 512) before async H2D.
   - Allow `chunk_size<=512`; A/B proved **512 wins** (32K 739.61 vs 558.46 tok/s at chunk256; 4K 560.40 vs 367.30 tok/s), default set to **512**.
5. **EMA/eviction 3-variant A/B screen** (`p32768`, RAM10, chunk512 unless noted, all `resubmits=0`):

| Variant | Policy | Chunk | Prefill tok/s | Wall | `nvme_wait` | NVMe GB | `nvme_misses` | Result |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **A (winner)** | flat `+1`/unique, no `seed_ema` | 512 | **739.61** | **44.30 s** | **20.04 s** | **121.62** (6.07 GB/s = 94.2% wire) | 160,899 (1.8%) | selected |
| A | flat `+1`, no seed | 256 | 558.46 | 58.67 s | 24.64 s | 149.49 | 127,741 (1.4%) | 512 wins |
| B | `seed_ema=0.01*ln1p`, `step()`/chunk, `ln1p(len)` | 512 | 594.21 | 55.14 s | 30.73 s | 197.08 | 219,197 (2.4%) | reject |
| C-fair | flat `+1`, fair-layer LRU | 512 | 560.71 | 58.43 s | 33.60 s | 215.60 | 735,272 (8.0%) | reject |
| C-lru | flat `+1`, global LRU | 512 | 282.91 | 115.81 s | 101.34 s | 673.48 | 2,718,837 (29.6%) | reject |
| before `b4f0650` | flat `+1`, no seed, chunk256, pre-pin pipeline | 256 | 386.76 | 84.71 s | 30.90 s | 147.14 | 126,083 (1.4%) | baseline |

   - `nvme_misses` counts token-slot hits; `nvme_bytes / record_size` is the true record read count (~66k records now vs ~79k baseline). The flat `+1`, no-seed policy avoids early-group/undecayed-EMA lock-in and restores `--ram-gb 10 --mtp` decode to baseline while improving auto and prefill.
   - Clean winning policy kept: lowest-EMA eviction with deterministic eid tie-break, flat `+1` per unique expert per chunk, no prewarm EMA seed. Experimental env hooks removed.
6. **Final 4K/32K/decode/stochastic numbers (winner A)**:
   - 4K `p4096` (4090 tok, `--ctx 131072 --ram-gb 10 --mtp --temp 0 --max-tokens 16 --profile`): prefill **560.40 tok/s** (7.298 s), decode 39.79 tok/s, `VramMoe` 972.65 ms, `DenseTrunk` 733.71 ms, `RouterNorm` 30.51 ms, `RouterHostWait` 274.03 ms, `PcieDmaWait` 1207.72 ms, `NvmeWait` 4559.90 ms, DMA 92.55 GB, NVMe 30.62 GB, `resubmits=0`.
   - 32K `p32768` (32,762 tok, chunk512): prefill **739.61 tok/s** (44.296 s), decode 34.21 tok/s, `VramMoe` 7736.23 ms, `DenseTrunk` 6581.22 ms, `RouterNorm` 246.07 ms, `RouterHostWait` 2386.40 ms, `PcieDmaWait` 8753.25 ms, `NvmeWait` 20042.93 ms, DMA 714.27 GB, NVMe 121.62 GB, `resubmits=0`; min VRAM 1.434 GiB, MemAvailable 6.857 GiB.
   - 32K chunk256: prefill 558.46 tok/s, NVMe 149.49 GB, `nvme_wait` 24.64 s, `resubmits=0`.
   - Greedy decode median-of-3 (default 3 prompts, `--temp 0 --profile`):
     - `--ram-gb 10 --mtp`: **48.77 tok/s** (runs 48.77 / 40.54 / 49.02), prefill median 59.95 tok/s, MTP accept 56.3%, NVMe misses 14,669 (12.5%), NVMe 18.94 GB.
     - `--ram-gb auto --mtp`: **60.28 tok/s** (runs 60.28 / 60.41 / 56.08), prefill median 95.42 tok/s, accept 56.3%, NVMe misses 7,689 (6.6%), NVMe 10.92 GB.
     - Before baselines: ram10 48.67 tok/s, auto 54.39 tok/s.
   - Stochastic story (`story600.txt`, 725 prompt tokens, `--ram-gb 7.5 --mtp --temp 0.8 --seed 0 --max-tokens 128`): two runs **26.75 / 29.26 tok/s**, prefill 233.96 / 223.48 tok/s, accept 29.4% (60/204, 68 rounds), `mtp_draft` 492.04 / 467.67 ms, `mtp_verify` 21.59 / 21.76 ms, NVMe 30.11 / 30.04 GB, `resubmits=0`. vs pre-fix story baseline 24.23 tok/s (+10.4% / +20.8%), `mtp_draft` 1436 ms -> 468-492 ms, `mtp_verify` 587 ms -> 21.6 ms.
   - Cache invariance: `--ram-gb 7.0` vs `8.5` on 4K post-GDP-fix `--temp 0`, 16 tok: output **byte-identical** (`resubmits=0`). Floor at `--ram-gb 7.5 --ctx 131072 --mtp`: VRAM min_free **1.436 GiB (1470 MiB)**.
   - Verification: `cargo test --release --workspace` **104 passed / 0 failed** (added store tests: `seed_ema_protects_prewarmed_slots_from_cold_eviction`, `class1_pin_budget_312_slots_never_deadlocks_with_512_experts`); `bench_kernels` **36/36 PASS, ALL_KERNELS_PASSED**; `compute-sanitizer memcheck` on engine tests **0 errors**; fast `racecheck` on combine-slots test **0 hazards**.

### Round 5 final silicon ceilings and remaining gaps

Measured with `target/tmp/hw_ceiling.cu` (`sm_120a`, 250 W limit unthrottled, 2.917-2.932 GHz): BF16->F32 **72.02 TF**, FP16 **143.74 TF**, FP8 **144.00 TF**, INT8 **287.62 TOPS**, MXFP4 OMMA.SF **572.44 TF**, FP32 FFMA **34.11 TF**, cold GDDR7 read **612.73 GB/s** (warm 636.8 GB/s). Final honest efficiency: `int8_gemm` 68.94 TF (**95.7%**), `lm_head` cold 611 GB/s (**99.7%**), batched FP8 DSA indexer 566.3 GB/s (**97.6% D2D**), W2 batched 37.97 TF (**52.7%** BF16 / 111% of FP32 FFMA), 32K `nvme_wait` 6.07 GB/s (**94.2%** of 6.44 GB/s PM9F1 wire). Remaining prefill wall time is primarily non-overlapped NVMe wait (20.04 s) + GPU work (~14.5 s); decode remains memory/pipeline bound.

### Transferable orchestration ideas audited (not yet implemented)

Audited from `anthropics/FlashProve@c0b9013` for future follow-up (not claimed as implemented here):
1. **Event-ring staging** — round-robin pin/staging rings indexed by monotonic events to reduce synchronization bubbles; our 2x16 ping-pong is a simpler two-slot instance.
2. **CUDA graph upload** (`cuGraphUpload`) — pre-upload captured graph executables to a stream to remove first-launch upload latency; current graphs are instantiated and launched directly.
3. **Programmatic Dependent Launch (PDL)** — overlap prod-dependent kernels in hardware rather than host launch gaps.
4. **Warp-bitwise top-k / device histogram** — reduce DSA topk and routing selection to warp primitives/histograms; current topk batching already gives 16.4x, histogram variant is future work.

### Final official Omarchy Local AI 6-gate SAFE proof (post-Round-5 binary)

`scripts/run-omarchy-gates.sh`: `RAM_GB=7.5`, `NEEDS_HOST_RAM_GB=10.0`, `CTX=131072`, flags `--ctx 131072 --ram-gb 7.5 --mtp --host 127.0.0.1 --port 8080 --profile-path omarchy-hot_profile.bin`. Launch SHA-256 identical both passes: **`6f025aef074f52faa5741e89de3a0deff105d564f401b9aee46e53842098bec4`**.

| Metric | Pass 1 | Pass 2 |
|---|---:|---:|
| Run dir | `scripts/omarchy-runs/20261218T232609Z` | `scripts/omarchy-runs/20261218T233414Z` |
| Gates `load/chat/reasoning/tools/context/speed` | all **True** | all **True** |
| Launch SHA-256 | `6f025aef074f52faa5741e89de3a0deff105d564f401b9aee46e53842098bec4` | identical |
| Speed gate (lab.py, 30 s tokenizer) | **28.8 tok/s** (865 tok / 30.1 s; total 7297 tok / 198.8 s) | **23.9 tok/s** (718 tok / 30.0 s; total 6844 tok / 184.9 s) |
| Prefill (context gate) | **333 tok/s** | **337 tok/s** |
| Context gate | **`"58213"`** in **262.1 s** from 87,244 prompt tokens | **`"58213"`** in **258.7 s** from 87,244 prompt tokens |
| VRAM min_free | **1469 MiB** (peak 10358 MiB) | **1469 MiB** (peak 10358 MiB) |
| MemAvailable min | **9588 MiB** (`before=18012`, drop 8424 MiB = 8.23 GiB) | **9463 MiB** (`before=17579`, drop 8116 MiB = 7.93 GiB) |
| `host_ram_gb_candidate` | **8.23 GiB** | **7.93 GiB** |
| `watchdog_killed` | `no` | `no` |
| `floor_verdict` | **SAFE** | **SAFE** |
| Recipe | 519 B, pin `nemochonk-nano-siphon-5090-128k@6bdea994d851` | 519 B, same pin |

Prior Milestone 6 passes (`20261218T200243Z` / `20261218T201339Z`) were superseded by this post-Round-5 run and removed in final cleanup; only the two final pass dirs are retained.

---

## Milestone 8 — Rounds 6–16 Exhaustive Optimization, 20-Pass Deep Research, and Final 2/2 Omarchy SAFE (`8f5ce71`, 2026-12-19)

Host: RTX 5070 12,227 MiB (`sm_120a`), Intel Core Ultra 9 285 (24c Arrow Lake: P-cores 0–7 / E-cores 8–23), 31.03 GiB DDR5, PM9F1 2 TB NVMe (`6.44 GB/s`), `TMPDIR=$PWD/target/tmp`. Desktop safety floors (`free VRAM >= 1024 MiB`, `MemAvailable >= 4096 MiB`) held across every run.

### Complete `KEEP` commit progression (`33aca74` → `8f5ce71`)

Every commit passed `nvcc -O3 -Xptxas=-v` (**0 spills**), `cargo test --release --workspace` (ending at **154/154**), `bench_kernels` (**36/36 `ALL_KERNELS_PASSED`**), and `compute-sanitizer` `memcheck`/`racecheck` (**0 errors / 0 hazards**).

| Commit | Round | Key change | Verified measured delta | Verdict |
|---|---|---|---|---|
| `33aca74` | Astra 6A | W8A8 `IMMA.16832` (`--imma-prefill`) + faster exact BF16 GEMM | **192 TOPS (`2.74×`)** dense prefill | KEEP |
| `2bb334f` | Astra 6B | Prefill MoE `OMMA.SF` + BF16 `h_rot` + `IMMA.16832` engine wiring | Eliminates FP32 intermediate BW on prefill MoE | KEEP |
| `ee20224` | dsh T2 | `+3 GiB` RAM dedup, Zero-NVMe `--ram-only`, REAP-384 (`experts_reap384.nchk`) & Blackwell PDL FFI | Fits REAP-384 (`18.545 GiB`) Zero-NVMe in VRAM+RAM | KEEP |
| `47da0af` | Astra 6C | 3-term IMMA AbsVQ4 W1 + cold decode MoE tuning | **1.78×** W1 prefill; **95.0–99.8%** cold decode MoE MBU | KEEP |
| `a88e0a5` | dsh T3 | Layer-Major Prefill (`G=8`) + CPU Suffix/PLD Drafter | **1,540 tok/s** prefill (`5×` less DMA); `102.6 tok/s` PLD | KEEP |
| `6e79e59` | dsh T3B | GPU `Q39.24` `int64` deterministic combine | **2,610 tok/s** REAP-384 / **1,684 tok/s** unpruned 32K; bit-exact | KEEP |
| `958c6a1` | dsh T4 | Batched `G=8` sync, 3× LFU `HotCache`, `io_uring` flags | **-72%** host wait; **+19%** ram10 / `80.8 tok/s` REAP decode | KEEP |
| `569ac5c` | Astra 7A | `lm_head` `L2::evict_first`, GDP lane-parallel gates, `l2_discard` & `red.relaxed` | `lm_head` **642.7 GB/s** (**99.25%** GDDR7); GDP M512 `-8.5%` | KEEP |
| `b18d0a7` | Astra 7B | Chunked-WY HMMA GDP prefill + ops wiring | **-35.3% cold / -11.7% warm** M512 (`3.76e-6` state err) | KEEP |
| `e7c9c65` | Astra 7C | Bit-exact IMMA `g128` specialization | **27/28 warm, 28/28 cold** wins (up to `+7.7%` cold) | KEEP |
| `08c9bf8` | Astra 7D | Adaptive grid-Z batched MoE + W2 `L2::256B` | **+4.5–7.9%**: W2 **59.4 TF (82.4% BF16 TC)**, MXFP4 **60.2 TF** | KEEP |
| `1ef0a43` | Astra 7E | SASS Pass-2 wins (`gdp_conv`, router, RMSNorm, 0 `CALL`s in `norm_resid`) | **3.24×** GDP conv M512, **2.52×** router, **1.83×** RMSNorm | KEEP |
| `340f51a` | Astra 7F | Tensor-Core HMMA DSA | **6.24×** M512 indexer, **2.15×** MQA, **2.01×** 87K TopK | KEEP |
| `0194188` | Astra 8A | Scan-Resistant RAM, 512-row DSA, P-core pinning | **+68% unpruned 28.8K (`2,033 tok/s`)**, REAP **`3,491 tok/s`** | KEEP |
| `459bbb0` | Astra 8B | Adaptive confidence-gated greedy MTP | **+21% decode** (`51 tok/s` unpruned 10G, `84–86` REAP, bit-exact) | KEEP |
| `07b7bfb` | Fix | Remove `SINGLE_ISSUER`/`DEFER_TASKRUN` on `io_uring` across HTTP worker threads | Eliminates `-EEXIST` (`os error 17`) in `nemochonk serve` | KEEP |
| `5c8564c` | Astra 9A | Exact `max(q)`-gated stochastic adaptive MTP + cross-thread `io_uring` test | Stochastic **+17.3%** unpruned 7.5G (`42.2→49.5`, repeat `65.8`), **+23.1%** REAP (`65.0→80.0`, repeat `102.6`) | KEEP |
| `c280175` | Astra 10 | 100%-exact 55,300-row Pure-ASCII+Special shortlist MTP + multi-turn cold-profile cache promotion (`<=4,096` prefill tok) | REAP **89.7 greedy / 90.2 stochastic / 110.2 repeat (112.8 peak)**; `-48%` to `-52%` `mtp_draft`; empty-profile 7.5G `44.1→52.2 (+18.4%)` | KEEP |
| `3915f54` | Astra 15 | HFT ultra-low-latency super-pass (cached `CUfunction`s, 1-launch 32-CTA GDP restore, lazy indirection, multi-slot decode ring, batched `gpu_greedy_verify`, bounded `_mm_pause`, gated `/proc/meminfo`, L1d `u16`/`u32` maps, `cuStreamQuery` reap, `WILLNEED`/`MADV_HUGEPAGE` embeddings, blocking server accept + single-write SSE, `+80 MiB` VRAM reserve) | GDP restore `2.50×` (`92.7 µs`), verify `2.59×` (`14.2 µs`), spin `3.88×` (`15.2 µs`), L1d map `2.39×` (`33.7 ns`), `mtp_draft` `-7.6%` to `-12.2%` across 13/13 configs, 3/3 28.8K prefill wins, 35/35 bit-exact greedy SHA-256, `VRAM min_free = 1,540 MiB` | KEEP |
| `8f5ce71` | Astra 16 | Extract `HotCache::slab_slots` helper + boundary unit tests (retained `c1=384` after 100-run sweep) | **154/154 workspace tests PASS**; clean code commit for final 2/2 Omarchy SAFE proofs | KEEP |

### Proven dead ends / rejected experiments (`REVERT` / `REJECT` — do not repeat)

| Episode | Hypothesis tested | Measured outcome | Verdict |
|---|---|---|---|
| 9A | Cross-layer bigram expert prefetch | Regressed 10G `55.62 → 52.56 tok/s` (Pass 19 confirmed adjacent-layer top-10 Jaccard = `0.018`) | REJECT |
| 9A / 9B | Naive & runtime-branched SM120 PDL; `quack` `cvt.rn.scaled` | PDL slowed M=1 dense / end-to-end decode; `cvt.rn.scaled` M=1 `16.10` vs `14.66 µs` | REJECT |
| 9B | Router norm/bias prior; GDP split-`d_v`; `MADV_COLLAPSE` THP; GVR TopK | Overlap `26.9–31.5%` (~random); GDP already 48 CTAs at M=4; THP dipped VRAM to `1.423 GiB`; GVR slower at 87K | REJECT |
| 10 | Deeper MTP horizons `K=4` / `K=5` | Slower and broke greedy verification hashes | REJECT |
| 11 | Exact ReLU² sparse W2; deferred shared-expert DMA; `DEVICEMAP` reads; VRAM→RAM D2H eviction mirror | M=4 simultaneous zeros drop to `30%` (`2.5×` slower); deferred DMA raised PCIe wait; D2H mirror regressed 10G `60.53 → 57.81` | REJECT |
| 12 | `cuMemcpyBatchAsync_v2` + Packed-5; S3-FIFO/ghost RAM decode admission; per-layer cache floor | Neutral/mixed end-to-end (`n=5`); S3-FIFO raised NVMe reads (`-4 to -5 tok/s`); lowest layer hit rate already `85.82%` | REJECT |
| 13 | Zero-extra-VRAM `6+2` certified bit-plane progressive `lm_head` | Beat GDDR7 ceiling in isolation (`-21.9%` greedy / `-17.6%` stoch, 60/60 bit-exact), but `<1%` E2E and `-2.16%` on REAP greedy | REJECT |
| 14 | `arXiv:2611.24437` SASS `EXEMPT` cubin patcher; causal NVMe-EMA MTP controller; Cargo Thin/Fat LTO | `EXEMPT` (`168` patches, `38/38` bit-exact): `0.00–0.25%` on MoE/GEMM, `-6.26%` IMMA M=64; NVMe-EMA regressed 5/5 repeat chat; LTO `0%` for `3.9–15.5×` build time | REJECT |
| 15 | Compute-high stream priority reversal; double-buffered prefill metadata | Priority reversal regressed unpruned stoch `45.24 → 43.60`; prefill metadata double-buffer regressed REAP prefill `-6.5%` | REVERT |
| 16 | `HotCache` Class-1 slab rebalance `c1 = 384 → 124/160/200/256` | +1–5.2% decode, but regressed 28.8K prefill `-1.0%` to `-2.1%` across all 3 tiers (+1.05 GB MXFP4 NVMe reads) | REJECT |

### Exhaustive 20/20 sequential OpenCode deep research archive

All 20 sequential `opencode/subq-savant-1.4-free` deep-research encyclopedias (~2.2 MB total, zero rate-limit failures) are preserved under `target/tmp/deep_research_*.md` covering TRT-LLM/CUTLASS SM120, 169 `ptxas`-verified PTX/SASS facts, full-machine L1/L2/L3/TLB/DDR5/PCIe/NVMe caches, all 47 `deepseek-ai/*` repos, Tobi (216 commits) & FlashInfer (1,448 PRs), `sybil-solutions/deepseek-v4.1-flash-gb300` (all 5 commits including `v4c`), 14 OSS engines, 2024–2026 arXiv inference & compute multipliers, information theory, OS/storage caching, numerical linear algebra, compiler superoptimization, online control, formal memory models, raw-ELF SASS reverse engineering (396,608 instructions), CUDA 13.5 SDK + HFT Rust/Linux, and full 1,528-tensor checkpoint anatomy.

### Final Official Omarchy Local AI 6-gate SAFE proof (`8f5ce71`, supersedes Milestone 7)

Invocation: `RAM_GB=7.5 SERVE_FLAGS="--mtp --imma-prefill" bash scripts/run-omarchy-gates.sh` (run twice back-to-back on binary SHA-256 `e866f1cd830024629f90df05b2672856b6d8174b8c060ccd739091632dd0ac49`). Identical `launch_sha256` both passes: **`fc73ee41fee67b0838525b2967388332f18aeccfbefbc174809e227759e62aed`** (host pin `nemochonk-nano-siphon-5090-128k@d8cb8fe9f28d`).

| Metric | Pass 1 | Pass 2 |
|---|---:|---:|
| Run dir | `scripts/omarchy-runs/20261219T164123Z` | `scripts/omarchy-runs/20261219T164645Z` |
| Gates `load/chat/reasoning/tools/context/speed` | all **True** | all **True** |
| Launch SHA-256 | `fc73ee41fee67b0838525b2967388332f18aeccfbefbc174809e227759e62aed` | identical |
| Speed gate (`lab.py`, 30 s tokenizer) | **42.6 tok/s** (1,278 / 30.0 s; total 10,830 / 237.4 s = **45.6 tok/s**) | **44.1 tok/s** (1,326 / 30.0 s; total 6,253 / 129.7 s = **48.2 tok/s**) |
| Prefill (`context` gate, 87,244 tok) | **1,370 tok/s** (`63.7 s`, exact `"58213"`) | **1,416 tok/s** (`61.6 s`, exact `"58213"`) |
| VRAM `min_free` | **1,540 MiB** (peak `10,287 MiB`, `+516 MiB` above floor) | **1,540 MiB** (peak `10,287 MiB`, `+516 MiB` above floor) |
| `MemAvailable` min | **14,433 MiB** (`before=23,452`, drop `8.81 GiB`) | **14,670 MiB** (`before=22,555`, drop `7.70 GiB`) |
| `host_ram_gb_candidate` | **8.81 GiB** (`needs.host_ram_gb=10.0`) | **7.70 GiB** (`needs.host_ram_gb=10.0`) |
| `watchdog_killed` / `floor_verdict` | `no` / **SAFE** | `no` / **SAFE** |
| Recipe | **520 B** (`<= 1,024 B`), `log: sha256:4d2ae87594452c0c` | **520 B** (`<= 1,024 B`), `log: sha256:4f09d31fb3222c4e` |

---

## Milestone 9 — Rounds A17–A23 Ultra-Persistent Silicon Hill-Climb and Final 2/2 Omarchy SAFE (`4fe2722`, 2026-12-20)

Host: RTX 5070 12,227 MiB (`sm_120a`), Intel Core Ultra 9 285 (24c Arrow Lake), 31.03 GiB DDR5, PM9F1 2 TB NVMe (`6.44 GB/s`), CUDA 13.5, Driver 620.85.02. Desktop safety floors (`free VRAM >= 1,024 MiB`, `MemAvailable >= 4,096 MiB`) held across every experiment and qualification run.

### Complete `KEEP` commit progression (`11bda58` → `4fe2722`)

Every commit passed `cuobjdump --dump-resource-usage` (**0 spills / `STACK:0 LOCAL:0`** across all cubins), `cargo test --release --workspace` (ending at **194/194**), `bench_kernels` (**36/36 `ALL_KERNELS_PASSED`**), `compute-sanitizer` `memcheck`/`racecheck` (**0 errors / 0 hazards**), and interleaved `A -> B -> A` qualification with **100% bit-exact output SHA-256 parity** and `resubmits=0`.

| Commit | Round | Key change | Verified measured delta | Verdict |
|---|---|---|---|---|
| `11bda58` | A17 | Zero-NVMe `prewarm_store` mirroring + sole-copy protection, ping-pong prefill wave overlap + batched `PROJECTION_CHUNKS=8`, fused Q39.24 `moe_w2_absvq8d16_batched_q39_bf16` (127 regs), `-171 MiB` scratch/snapshot alias | `u10_28k 2,087 → 2,969` (`+42.3%`), `reap_28k 3,754 → 4,167` (`+11.0%`) | KEEP |
| `e4f06cd` | A18 | Native Blackwell PTX 9.2 `cvt.rn.scaled::n2::ue8m0.bf16x2.s2f6x2`, 256-bit `LDG.E.256` `WideX`, fused `int8_attention_bf16`, zero-`CALL` `quantize_bf16_to_int8_g128`, `store_wide_bf16` + `.L2::256B` IMMA | `-28–35%` DSA / `-13–14%` GDP cold; `reap_28k → 4,242` | KEEP |
| `ac5baf1` | A19 | SM120 `STSM.16.MT88` + `F2FP.RELU.BF16` + `HMUL2` in `finish_w1`, native `cvt.rn.bf16x2.e2m1x2` + `FHFMA.BF16`, pre-rounded FP16 decode/MTP `h` + `LDG.E.256`, 1040 B `__grid_constant__ DecodeRoutes` single-launch W1/W2 + 3-phase overlap, 100% resident MTP routing | `reap_stoch 93.46 → 97.53`, `reap_graphs 96.01 → 103.55` (peak `104.97`), `u10_greedy 53.47 → 55.79`, `u10_28k → 3,075` | KEEP |
| `d4ecd69` | A20 | Eliminated 100% of dead MTP prefill/catch-up work (`606.7 → 0.42 ms`, `-99.9%`) and short-context (`<=2048`) DSA indexer work; direct stride-128 `dsa_indexer_k_append_128_fp8`; LDSM `dsa_indexer_scores` (`+28–35%`); fused 2D time-tiled `gdp_conv1d_silu_qkv` (`-62%`), `gdp_decay_beta`, 4-warp `gdp_gate_norm`; fused `wide_residual_write_{read,dual_read}_norm` (`-24%`, `-20.4%` decode launches) | `reap_28k 4,312 → 5,080` (`+17.6%`), `u10_28k 3,000 → 3,391` (`+13.1%`), `u75_87k 2,137 → 2,347` (`+9.7%`), decode dense `-53 ms` | KEEP |
| `d7dd8ad` | A21 | Zero-extra-VRAM adaptive `G=32` host-backed prefill (triple-buffered full-duplex staging under live `5.0 GiB` host floor, identical `0.435 GiB` VRAM scratch), incremental NVMe completion wakeup fix (`store/src/lib.rs`), bit-exact fused FFN ReLU² epilogues (`dense_int8.cu`), upgraded opt-in CUDA graphs | `u75_87k 2,315 → 4,372` (**`+87.1%`**, `37.2 → 19.7 s`), `u10_28k 3,444 → 5,113` (`+48.5%`), `reap_28k 5,092 → 5,599` (`+10.0%`), `u75_stoch 42.57 → 46.09` (`+8.3%`), `u10_greedy 55.82 → 59.09` (`+5.9%`) | KEEP |
| `68671eb` | A22 | Zero-VRAM `G=64` wide groups on unpruned packs (REAP capped at `G=32`), continuous asynchronous same-layer NVMe prefix prefetch (every 4 chunks, bitset dedup, 12-wave probation borrow), pre-packed W1 activations (`moe_pack_w1` 18 regs + `moe_w1_packed` 128 regs, killing `WARPSYNC`/`IDP.4A`/`REDUX` in `up_panel`) | `u75_87k 4,406 → 5,570` (**`+26.4%`**, `19.57 → 15.48 s`, `NVMe 67.9 → 39.7 GB`, **`nvme_wait 6,567 → 87 ms`**), `u10_28k 5,187 → 5,619` (`+8.3%`), `reap_28k → 5,677` (`+3.0%`) | KEEP |
| `4fe2722` | A23 | Decode mirror-reclaiming RAM eviction (`record_decode` zeroes VRAM-hot EMA + bounded 128-slot `decode_victim`), 64-reg bulk/single router (`+440%` prefill / `+25%` dec), 80-row `dsa_mqa_top2048_split` (`ldmatrix.x4.trans`) + zero-SMEM `merge12` (`+29.3%` / `+57.1%`), `dsa_indexer_topk2048_medium` (`+11.7%`), fused `moe_rotate_pack_w1` (`24` regs, `+208%`), `moe_w1_packed` (`+3.3%`), `moe_w1_mxfp4_batched` `LDS.64` (`70.3 TF`, `+3.4%`), tiled HMMA `gdp_decay_beta_tiled` (`+60–95%` prefill), `0x1.8p23f` quantize (`F2I 8→0`), paired-scale interleaved-retire IMMA `g128` (`205.7 TOPS`), L2-streaming `int8_attention_bf16` (`+4.6%` decode) | **`u75_87k 5,550 → 5,786` (`+4.3%`, `14.90 s`)**, **`u10_28k 5,613 → 5,832` (`+4.0%`, `4.91 s`)**, **`reap_28k 5,549 → 5,916` (`+6.6%`, `4.86 s`)**, **`u75_stoch 48.85 → 54.27–55.57` (`+11.1–13.9%`, NVMe `20.7 → 17.4 GB`)**, **`u10_greedy 61.71 → 64.71–65.39` (`+4.9–6.0%`)**, **`reap_greedy 84.0 → 85.3–88.4` (`+3.3%`)**, **`reap_stoch 82.0 → 86.3` (`+5.2%`)**, **`reap_graphs 83.9 → 87.1` (`+3.9%`)** | KEEP |

### Proven dead ends / rejected experiments in A20–A23 (`REVERT` / `REJECT`)

| Round | Hypothesis tested | Measured outcome | Verdict |
|---|---|---|---|
| A20 | FP8 `QMMA.16832` DSA indexer; `match.any.sync` warp-aggregated TopK; evict-first TopK loads | `QMMA` fast (`511 → 231 µs`) but failed Top-2048 recall (`1,025,697/1,048,576`); `match.any` (`210 → 288 µs`) and evict-first (`189 → 269 µs`) slower on GB205 | REJECT |
| A21 | Fused decode router gate+selector; `CUaccessPolicyWindow` L2 persistence; default-on CUDA graphs | Negative/mixed end-to-end decode; graphs kept opt-in (`--cuda-graphs`) | REJECT |
| A22 | W2 3-signed IMMA (`im3`); W1/W2 6/8-tile (`u6/u8/pq6/pq8/d8*`) & async copies (`cp/dcp/pqa`); GDP WY (`g112/g96/gu4/gu2`); CDF aligned search (`C`); decode incremental W1 (`D`); `G>32` or packed W1 on REAP (`T`) | `im3` slower (`457 → 620 µs`) and failed exactness (`max_abs 3.1e-4`); 6/8-tile spilled `8–72 B`; async copies slower; `C` lost `-1.87%` `u75_stoch`; `D` noisy/regressed; `G>32` lost `-1.09%` and `T` lost `-2.30%` on REAP 28K | REJECT |
| A23 | `HostGroup` parallel `rayon` first-touch + `PinnedBuf::from_vec` (`cuMemHostRegister`) | Coordinator A/B proved 2.5–3× worse `pcie_dma_wait` (`192 → 487–734 ms` on `u75_87k`) and a `1.4 s` `mmap_lock` tail stall on `u10_28k` (`5,959 → 4,598 tok/s`); reverted `staging.rs` to `cuMemHostAlloc` | REVERT |
| Side | NemoChonk-Nano Flash-422B-style ragged dead-neuron compaction | Only `~1.8–2.2%` (`~0.5 GiB`) model-wide (`<1%` across `L21–L66`) and blocked by Siphon `H_256`-rotated `w2` without raw BF16 weights | REJECT |

### Final Official Omarchy Local AI 6-gate SAFE proof (`4fe2722`, supersedes Milestone 8)

Invocation: `RAM_GB=7.5 SERVE_FLAGS="--mtp --imma-prefill" bash scripts/run-omarchy-gates.sh` (run twice back-to-back on binary SHA-256 `3fe55cbb70c7b9b86a65fb4fbcc8aa32b145faa99c557cc38303b0ac2d211990`). Identical `launch_sha256` both passes: **`e93b5d9081bd6a0dcef837221845bd1d9a74ef6fc8fe6afd7748f084dabcbdae`** (host pin `nemochonk-nano-siphon-5090-128k@75a4e1c71484`).

| Metric | Pass 1 | Pass 2 |
|---|---:|---:|
| Run dir | `scripts/omarchy-runs/20261220T171722Z` | `scripts/omarchy-runs/20261220T171923Z` |
| Gates `load/chat/reasoning/tools/context/speed` | all **True** | all **True** |
| Launch SHA-256 | `e93b5d9081bd6a0dcef837221845bd1d9a74ef6fc8fe6afd7748f084dabcbdae` | identical |
| Speed gate (`lab.py`, 30 s tokenizer) | **67.1 tok/s** (2,014 / 30.0 s; total 5,227 / 77.4 s = **67.5 tok/s**) | **60.6 tok/s** (1,820 / 30.0 s; total 6,998 / 102.5 s = **68.3 tok/s**) |
| Prefill (`context` gate, 87,244 tok) | **5,629 tok/s** (`15.5 s`, exact `"58213"`) | **5,288 tok/s** (`16.5 s`, exact `"58213"`) |
| VRAM `min_free` | **1,520 MiB** (peak `10,307 MiB`, `+496 MiB` above floor) | **1,520 MiB** (peak `10,307 MiB`, `+496 MiB` above floor) |
| `MemAvailable` min | **10,453 MiB** (`before=18,257`, drop `7.62 GiB`) | **9,765 MiB** (`before=18,438`, drop `8.47 GiB`) |
| `host_ram_gb_candidate` | **7.62 GiB** (`needs.host_ram_gb=10.0`) | **8.47 GiB** (`needs.host_ram_gb=10.0`) |
| `watchdog_killed` / `floor_verdict` | `no` / **SAFE** | `no` / **SAFE** |
| Recipe | **520 B** (`<= 1,024 B`), `log: sha256:85858edfe3b9437e` | **520 B** (`<= 1,024 B`), `log: sha256:d426de348381f630` |

---

## Milestone 10 — Rounds A25–A27b Calibrated Fast Prefill, `capy-flash` Transfer, 3-Tier Prefix Reuse, 1M Context & Final 2/2 Omarchy SAFE (`5ae0346`, 2026-12-21)

Host: RTX 5070 12,227 MiB (`sm_120a`), Intel Core Ultra 9 285 (24c Arrow Lake), 31.03 GiB DDR5, PM9F1 2 TB NVMe (`6.44 GB/s`), CUDA 13.5, Driver 620.85.02. Desktop safety floors (`free VRAM >= 1,024 MiB`, `MemAvailable >= 4,096 MiB`) held across every experiment and qualification run.

### Complete `KEEP` commit progression (`d16c430` → `5ae0346`)

Every commit passed `cuobjdump --dump-resource-usage` (**0 spills / `STACK:0 LOCAL:0`** across all cubins), `cargo test --release --workspace -- --test-threads=1` (ending at **221/221**), `bench_kernels` (**36/36 `ALL_KERNELS_PASSED`**), `compute-sanitizer` `memcheck`/`racecheck` (**0 errors / 0 hazards**), and `verify-prefill` FP64-softmax KL gate (`cos=0.9951 / kl=1.26e-5` on 43 tok, `cos=0.9815 / kl=3.35e-5` on 6,103 tok, and `--no-imma-prefill` exact `cos=1.0000000000 / kl=0.0000000000`).

| Commit | Round | Key change | Verified measured delta | Verdict |
|---|---|---|---|---|
| `d16c430` | A25 | Calibrated KL-gated fast prefill: `A8 W1` + `S8 W2` Q39.24 MoE (`-45%` MoE GPU time, carry-free nonzero AbsVQ4D sign flip), `FP8 QMMA` DSA indexer (`1.67×`), selective 3-stage `128×128` row IMMA + zero-VRAM load-time fused `Q+K+V`, bit-exact 32-tok WY GDP, `look_x = x_aux` (`-3 MiB` scratch), `verify-prefill` KL/cosine CLI gate | `u75_87k 5,786 → 7,095–7,203 tok/s` (`+24%`), `u10_28k → 7,055–7,103`, `reap_28k → 6,876–7,163`; exact `--no-imma-prefill` preserved (`1.000000`) | KEEP |
| `0b4394c` | A26 | Zero-copy same-layer short-prompt RAM retention (`cache.rs` `begin_prompt`/`plan_prefill`), wide S8 `G=64` prefill groups on REAP-384 (`lib.rs`), Nsight Systems silicon audit proving `97.6%` GPU/copy active on 87K | Decode NVMe deterministically `-7.5%` to `-13.3%` across all 5 short-prompt workloads (`u75_stoch 17.27→15.98 GB`, `u10_greedy 10.82→9.55 GB`, `reap_greedy 6.08→5.27 GB`, `u10_greedy 70.62`, `reap_stoch 81.53`, `reap_graphs 81.59`, 100% bit-exact hashes); `reap_28k → 7,360.5 tok/s` (`NVMe 6.93→4.59 GB`, `DMA 30.85→18.70 GB`, `nvme_wait = 0.02 ms`) | KEEP |
| `5f88ea0` | A27a | 3-tier Checkpointed Prefix Reuse (`prefix_cache.rs`, `session.rs`, `disk.rs`): Tier 1 Live VRAM continuation (6-image ring of `30.19 MiB` GDP `StateImage`, 4-lane event-fenced D2H tail fork on dead `dense_h`, zero KV copy), Tier 2 pageable Host RAM LRU (`--prefix-cache-mib 1024`, live `6,144 MiB` `MemAvailable` guard), Tier 3 opt-in mode-`0600` SHA-256 `.nckv` disk cache (`--prefix-cache-dir`, `O_NOFOLLOW`, atomic rename+fsync), exact 1-token KV-only MTP bridge, `PrefillMath::Stable` exact-mode cut invariance, OpenAI `usage.prompt_tokens_details.cached_tokens` & `timings.cached_tokens` | Real 87,232-token needle (`"58213"`, `0` extra VRAM, `VRAM >= 1,519 MiB / RAM >= 10,936 MiB`): Live follow-up **`169.7 ms` (`77.8×`)**, Host RAM swap **`81.1 ms` (`178.4×`)**, Live repeat **`36.4 ms` (`397.7×`)**, Disk restart **`472.2 ms` (`24.8×`)**; `42/42` cold A/B/A legs bit-exact (`u75_87k 7,241.3 tok/s`) | KEEP |
| `5ae0346` | A27b | Opt-in `--kv-ram-active`: pins active NVFP4 K/V payload planes in mapped host RAM (`CU_MEMHOSTALLOC_DEVICEMAP`) while keeping FP8 DSA indexer + shared `30 MiB` VRAM staging & lock-free 4-way CAS decode cache (`dsa_stage_{visible,selected}_kernel`, `dsa_cache_prepare_kernel`: `22/23/8` regs, `0` spills) on device; `u16`-saturating split top-k histogram up to `MAX_CONTEXT = 1,048,576`; `0.432 GiB` unchanged scratch; placement-independent 3-tier prefix cache; strict `4,608 MiB` `MemAvailable` reserve check | Frees **`329.156 MiB` VRAM** at 128K (`+189–190` hot AbsVQ slots, bit-exact across 34 device/host model pairs & `verify-prefill` 10-decimal match + `1.000000` exact); warm 4-way cache `2.5–2.7×` faster than direct mapped (`8.66/16.89 µs`); **real single-RTX-5070 exact 5-digit needles**: `262K` `4,930 tok/s` (`"64183"`), `524K` `4,339 tok/s` / `50.2 tok/s` dec (`"75316"`), **`1M` (`542,968` tok) `2,579 tok/s` / `49.3 tok/s` dec (`"82647"`, min `1,516 MiB VRAM / 7,882 MiB RAM`, `resubmits=0`)** | KEEP |

### `ValerioDolci/capy-flash` deep-dive transfer audit & rejected experiments (`A26`)

Exhaustive OpenCode audit (`target/tmp/deep_research_capy_flash.md`, 111 KB, covering `capy-flash` `v0.18.0`/`v0.18.1`/`v0.19.0` and `agentic-bench.md`) identified two high-leverage system transfers (both implemented and proven in **A27a** & **A27b**) and empirically tested & rejected every micro-kernel/heuristic candidate on RTX 5070:

| Candidate | Measured outcome on RTX 5070 | Verdict |
|---|---|---|
| `FP16 → FP16` MQA P·V (`pv.py`) & `FP16` GDP WY (`wyhalf`) | Both slower AND inexact (`1.14M` / `2.02M` changed bytes) | REJECT |
| `QMMA.SF` (`mxf8f6f4` `0x7f`) in `dsa_indexer_qmma` | Slower at 86K (`219.2 → 238.6 µs`, store-BW bound on 72 MB scores) | REJECT |
| `l2_preload` compute-stream cache load; routed MoE up→down PDL | `-1.0%` on `u75_stoch`; PDL slower and changed greedy hash | REJECT |
| 4/6-stage K64 row IMMA; W2 scale preload (`s8tail`); GDP SMEM swizzles | Slower (`260.1 → 265.6 µs`) or flat (`<0.2%` E2E) | REJECT |
| Contiguous 32K direct draft head (`prefix`); adaptive EMA draft depth (`adapt`) | Flat speed and changed seeded stochastic samples | REJECT |
| 3-tier Checkpointed Prefix Reuse (**A27a**) & Active Host NVFP4 K/V (**A27b**) | **`78×–398×` 87K TTFT** (`0` VRAM) & **1M context** on one 12 GB RTX 5070 | **KEEP** |

### Final Official Omarchy Local AI 6-gate SAFE proof (`5ae0346`, supersedes Milestone 9)

Invocation: `RAM_GB=7.5 NEEDS_HOST_RAM_GB=12.0 SERVE_FLAGS="--mtp --imma-prefill" bash scripts/run-omarchy-gates.sh` (run twice consecutively on binary SHA-256 `def1dc9110c779e8bbfbd40cac100d0890c4f30d5a602f50b7e3b356af22559a`). Identical `launch_sha256` both passes: **`218f6a1f6ec9d4685f7b2910d326db28b29afc586bad95f99449937a41297465`** (host pin `nemochonk-nano-siphon-5090-128k@8786f98f8126`).

| Metric | Pass 1 | Pass 2 | Bonus opt-in `--kv-ram-active` |
|---|---:|---:|---:|
| Run dir | `scripts/omarchy-runs/20261221T161455Z` | `scripts/omarchy-runs/20261221T161757Z` | `scripts/omarchy-runs/20261221T162050Z` |
| Gates `load/chat/reasoning/tools/context/speed` | all **True** | all **True** | all **True** |
| Launch SHA-256 | `218f6a1f6ec9d4685f7b2910d326db28b29afc586bad95f99449937a41297465` | identical | `db50ca85c37b054b7137bcc02cbbae1710140bf9ff152a43d00b601d496d9d0a` |
| Speed gate (`lab.py`, 30 s tokenizer) | **58.9 tok/s** (1,766 / 30.0 s; whole **54.3 tok/s**) | **41.7 tok/s** (1,251 / 30.0 s; whole **55.3 tok/s**) | **43.2 tok/s** (1,296 / 30.0 s; whole **50.0 tok/s**) |
| Prefill (`context` gate, 87,244 tok) | **6,711 tok/s** (`13.0 s`, exact `"58213"` — **all-time record**) | **5,816 tok/s** (`15.0 s`, exact `"58213"`) | **3,777 tok/s** (`23.1 s`, exact `"58213"`; `1,754` hot slots) |
| VRAM `min_free` | **1,519 MiB** (peak `10,308 MiB`, `+495 MiB` above floor) | **1,581 MiB** (peak `10,246 MiB`, `+557 MiB` above floor) | **1,517 MiB** (peak `10,310 MiB`, `+493 MiB` above floor) |
| `MemAvailable` min | **10,663 MiB** (`before=20,216`, drop `9.33 GiB`) | **10,375 MiB** (`before=19,407`, drop `8.82 GiB`) | **10,319 MiB** (`before=20,544`, drop `9.99 GiB`) |
| `host_ram_gb_candidate` | **9.33 GiB** (`needs.host_ram_gb=12.0`) | **8.82 GiB** (`needs.host_ram_gb=12.0`) | **9.99 GiB** (`needs.host_ram_gb=12.0`) |
| `watchdog_killed` / `floor_verdict` | `no` / **SAFE** | `no` / **SAFE** | `no` / **SAFE** |
| Recipe | **520 B** (`<= 1,024 B`), `log: sha256:993429520d889434` | **520 B** (`<= 1,024 B`), `log: sha256:6f86acc0bde8f6bd` | **520 B** (`<= 1,024 B`), `log: sha256:2f7ffc80185335b0` |

Note: Interim Round A27a (`5f88ea0`) also passed 2/2 Omarchy 6-Gate `SAFE` proofs (`20261221T121030Z` / `20261221T121332Z`: **69.6 / 59.4 tok/s** decode, **6,463 / 5,816 tok/s** prefill, `host_ram_gb_candidate 9.24 / 10.96 GiB`), motivating the clean `needs.host_ram_gb: 12.0` budget proved above on `5ae0346`.

---

## Milestone 11 — Rounds A28–A33 Six Moonshot Optimizations & Final 2/2 Omarchy 6-Gate Proof (`4e98434`, 2026-12-22)

Host: RTX 5070 12,227 MiB (`sm_120a`), Intel Core Ultra 9 285 (24c Arrow Lake), 31.03 GiB DDR5, PM9F1 2 TB NVMe (`6.44 GB/s`), CUDA 13.5, Driver 620.85.02. Desktop safety floors (`free VRAM >= 1,024 MiB`, `MemAvailable >= 4,096 MiB`) held across every experiment and qualification run.

### Complete `KEEP` commit progression (`c2d1756` → `4e98434`)

Every commit passed `cuobjdump --dump-resource-usage` (**0 spills / `STACK:0 LOCAL:0`** across all **22 cubins / 358 functions**), `cargo test --release --workspace -- --test-threads=1` (ending at **235/235**), `bench_kernels` (**36/36 `ALL_KERNELS_PASSED`**), `compute-sanitizer` `memcheck`/`racecheck` (**0 errors / 0 hazards**), `verify-prefill` (fast KL/cosine PASS & exact `--no-imma-prefill` `cos=1.0000000000`), and interleaved `A -> B -> A` qualification.

| Commit | Round | Key change | Verified measured delta | Verdict |
|---|---|---|---|---|
| `c2d1756` | A28 | Fast `96×256` WY GDP (`2 CTAs/SM`, `128` regs, `-30%/-38%`), 4-split FP8 `QMMA.16832` DSA MQA + `merge4` (`-29.4%/-27.7%` @ 86K), fused BF16 `HostGroup` (`-42.9%` PCIe bounce `103.8→59.3 GB/dir` & pinned RAM `1.31→0.75 GiB`) | `u75_87k` **`7,611–7,952 tok/s`** (`+10.7–24.3%`), `u10_28k` **`8,070 tok/s`** (`+23.4%`), `reap_28k` **`8,116–8,242 tok/s`** (`+10.9–15.0%`) | KEEP |
| `612bb0b` | A29 | SM120 3-stage 2D TMA (`BK=64`, `SWIZZLE_64B`, `2 CTAs/SM`) on `row_qkv`/`row_bf16`/`ffn_row_bf16` (**`243.4–258.6 TOPS`**, `85–90%` of IMMA ceiling), 64-tok `moe_w1_a8_s8_wide_kernel` (`+6.6–7.1%` warm), double-buffered `norm[16][66]` `moe_w2_s8_kernel` (`+13.7–28.9%`, `128.9 TOPS`) | `reap_28k` **`8,718.9 tok/s`** (`3.30 s`, `dense 1,959→1,805 ms`, `moe 1,083→1,000 ms`, `nvme_wait = 0.02 ms`); `u75_87k` `moe 3,289→3,027 ms` (`-8.0%`) | KEEP |
| `679ce10` | A30 | 5× exact fused streaming-threshold FP8 QMMA indexer (`>192K`) + 2-stream double-buffered async host K/V staging (`--kv-ram-active`) | `262K` **`5,656 tok/s`** (`+23.0%`), `524K` **`5,492 tok/s`** (`+12.8%`, `56.4 tok/s` dec), `543K` @ 1M ctx **`4,947 tok/s`** (**`+77.5%`**, `194.8→109.8 s`), **true 1M (`1,028,068` tok) `4,128 tok/s`** (`249.0 s`, `48.8 tok/s` dec, `1.481 GiB VRAM / 9.12 GiB RAM` free) | KEEP |
| `a43345e` | A31 | Simultaneous hybrid GPU + 14-core Arrow Lake VEX-only AVX2+FMA+F16C CPU execution (`50.8 GB/s` DDR5 alongside `53.8 GB/s` PCIe Gen5 H2D) for transient RAM-hit MoE experts during decode; preemption-immune lock-free worker pool reserving 2 P-cores for CUDA/`io_uring`; null-pointer guard in `moe_w2_absvq8d16_routed_kernel` (`96` regs, `0` spills) | REAP-384 @ 15 GiB **`100.6 → 121.6 tok/s` (`+20.8%` quiet; `88.8 → 106.3 tok/s` `+19.7%` interleaved)**, REAP-384 @ 12 GiB **`83.4 → 98.3 tok/s` (`+17.9%`)**, REAP-384 @ 10 GiB **`+5.3–11.4%`** (up to `90.2 tok/s`), unpruned 95B @ 15 GiB **`89.3 → 95.9 tok/s` (`+7.3%`)**; NVMe-bound & prefill 100% bit-exact | KEEP |
| `e8f5417` | A32 | Lossless `M=8` tree-structured & depth-7 speculative verification (`SpecTree`, adaptive 3-gram/4-gram + `pld_streak` horizon, unified 2-branch `PLD + MTP` tree, uncertain-root top-2 MTP branch, in-place `compact_winning_path`, `gpu_spec_verify_multi_kernel` `k=1..=7`, logical-depth `nth_set_bit8` DSA remapping achieving bitwise `max_diff = 0.000000` across all 40 blocks, 0 extra snapshot VRAM via `s2_off` past 240 KiB `moe_z_slots`), 8-column `m16n8k16` `narrow_mma` Tensor Core decode (`M=5..8`) + `L2::evict_first` streaming `lm_head` | `code_r75` **`+45.11%`** (`21.02 → 30.51 tok/s`, `tpr 2.10 → 3.68`, `-42.3%` rounds), `json_r10` **`+39.13%`** (`22.67 → 31.54 tok/s`, `dense -13.1%`, `moe -41.8%`, `pcie -23.7%`), `json_u75` **`+12.87%`** (`67.17 tok/s` quiet `+28.02%`, `exact_hash=True`), `u75_greedy` **`+11.60%`**, `reap_graphs` **`+10.34%`**, `rust_edit_r10` **`+4.86%`** | KEEP |
| `4e98434` | A33 | Opt-in calibrated cache-aware dynamic Top-K routing (`--dynamic-topk`, `--nvme-tail-threshold 0.25`, default off = 100% bit-exact vs A32): Rank-0 protected (`min_rank=1`, `k_min=4`, `max_drop_mass=0.65`), free batch piggyback via 512-bit `[u64; 8]` bitset, exact mass-preserving weight renormalization for both GPU `DecodeRoutes` & Round A31 hybrid CPU tasks (automatically unlocking CPU offload on newly NVMe-free layers) | Unpruned 95B @ 7.5 GiB RAM: `json` **`130.81 tok/s` (`+76.7%`, peak `148.48`)**, `stoch` (`T=0.8`) **`99.01 tok/s` (`+79.0%`)**, `std` **`75.37 tok/s` (`+64.9%`, peak `109.35`)**, NVMe **`-55% to -65%`**, `nvme_wait` **`-80%`** (`2,740 → 551 ms`); passes all math, Python/Rust code, JSON, and 22K-needle (`"58213"`) quality gates | KEEP |

### Final Official Omarchy Local AI 6-gate proof (`4e98434`, supersedes Milestone 10)

Invocation: `RAM_GB=7.5 NEEDS_HOST_RAM_GB=12.0 SERVE_FLAGS="--mtp --imma-prefill" bash scripts/run-omarchy-gates.sh` (run twice consecutively on binary SHA-256 `0bc2cf028bb2727cbdaeee28c803a7d15e01c8acd1e2711b55cefe45e3f9f789`). Byte-identical `launch.json` and `launch_sha256` both passes: **`80ea30c17992f870aef530e177f7dbfe6e0d3aca353d22f7273d9329f5c426ba`** (host pin `nemochonk-nano-siphon-5090-128k@ecf7d102ab14`).

| Metric | Pass 1 (`SAFE`, authoritative PR recipe) | Pass 2 (consecutive 4 s later) |
|---|---:|---:|
| Run dir | `scripts/omarchy-runs/20261222T013701Z` | `scripts/omarchy-runs/20261222T013906Z` |
| Gates `load/chat/reasoning/tools/context/speed` | all **True** | all **True** |
| Launch SHA-256 | `80ea30c17992f870aef530e177f7dbfe6e0d3aca353d22f7273d9329f5c426ba` | identical |
| Speed gate (`lab.py`, 30 s tokenizer) | **65.7 tok/s** (1,972 / 30.0 s; whole **65.9 tok/s**, 6,262 / 95.0 s) | **40.2 tok/s** (1,205 / 30.0 s; whole **55.1 tok/s**, 6,918 / 125.6 s) |
| Prefill (`context` gate, 87,244 tok) | **7,331 tok/s** (`11.9 s`, exact `"58213"` — **all-time Omarchy record**) | **6,816 tok/s** (`12.8 s`, exact `"58213"`) |
| VRAM `min_free` | **1,581 MiB** (peak `10,246 MiB`, `+557 MiB` above floor) | **1,519 MiB** (peak `10,308 MiB`, `+495 MiB` above floor) |
| `MemAvailable` min | **6,551 MiB** (`before=16,848`, drop `10.06 GiB`, `+2,455 MiB` above floor) | **5,631 MiB** (`before=15,690`, drop `9.82 GiB`, `+1,535 MiB` above floor) |
| `host_ram_gb_candidate` | **10.06 GiB** (`needs.host_ram_gb=12.0`) | **9.82 GiB** (`needs.host_ram_gb=12.0`) |
| `watchdog_killed` / `floor_verdict` | `no` / **SAFE** | `no` / `TIGHT` (baseline `15,690 MiB` from concurrent host builds; drop `9.82 GiB` < Pass 1) |
| Recipe | **520 B** (`<= 1,024 B`), `log: sha256:87b191ed206c8996` | **520 B** (`<= 1,024 B`), `log: sha256:20da76e7853cef04` |
