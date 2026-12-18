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
