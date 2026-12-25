# NemoChonk-5070 Architecture, Hardware Ceilings & Design Notes

Single source of truth for hardware ceilings, V1/V3 byte accounting, subsystem design, and proven dead ends on an **RTX 5070 12 GB (`sm_120a`, 48 SMs, PCIe Gen5 x16)**, **Intel Core Ultra 9 285 (24c Arrow Lake)**, **32 GB DDR5**, and **PM9F1 NVMe**. For exact math and binary layout details see [`SPEC.md`](SPEC.md).

---

## 1. Measured Hardware Ceilings & Desktop Safety Floors

| Subsystem | Measured Ceiling | Notes |
|---|---:|---|
| GDDR7 read-only (cold L2 / warm L2) | **612.7 / 642.7 GB/s** | `lm_head` hits `611.0–637.9 GB/s` (**98.1–99.7%**) |
| PCIe Gen5 x16 H2D (pinned async DMA) | **53.8 GB/s** | Parallel with DDR5 CPU lane (`104+ GB/s` combined) |
| DDR5 host STREAM read (24 threads) | **76.5 GB/s** | VEX-only AVX2+FMA+F16C CPU lane hits `50.8 GB/s` |
| PM9F1 NVMe `O_DIRECT` (`io_uring`) | **6.44 GB/s** | Continuous same-layer prefetch reaches `6.07 GB/s` (`94.2%`) |
| `sm_120a` Tensor Cores (2.92 GHz, 250 W TDP) | **72.0 TF** BF16 · **144.0 TF** FP8 · **287.6 TOPS** INT8 · **572.4 TF** MXFP4 | 3-stage 2D TMA `row_qkv`/`row_bf16` hits `243–259 TOPS` (**85–90%**) |

> **GB205 Silicon Truth Calibration (Lock #34, `#430`)**: 5 GPCs with harvested 8-SM `GPC0` (`+13.8%` RD BW/SM; `smid = 10*tpc + 2*gpc + sm`), non-monotonic L2 latency (`59.6 clk` spread: `GPC3` fastest, `GPC1` slowest), no strong 2 MiB color cliff (`10/10 cudaMalloc(46 MiB) = 0.000` miss → `L2ColoredArena` opt-in `NEMOCHONK_L2_COLOR=1`), `ASTR=512 B` optimal for 1-hop AR (`4096 B` regresses `+19%`), `~20.2–21.3 req/clk` L2 row-width chip cap (`W >= 64 B`), `.L2::256B` wins wide contiguous streams and loses `-22.6% / -26.2%` on narrow random gathers, `red.v4.f32 = 1,444 GB/s (3.46×)` / `red.noftz.v8.f16 = 6.9×`, SMEM `red.u64 = 16.35/96 clk` banned, `64 KB` cold / `112 KB` warm I-cache cliffs, `250 W` TDP never trips `0x4` (`211.1 W` peak), `direct cuLaunchKernel` (`1.28 us`) beats `cudaLaunch` (`1.42 us`) and `graph+set` (`1.99 us`, `+55%` slower). See [`MULTI_MODEL_ARCHITECTURE.md`](MULTI_MODEL_ARCHITECTURE.md) for full Lock #34 and Lock #35 ("The 5-Wall Conquest": default-ON lossless `e4m7 v2` KV + `FA4 32K`, `BONSAI_R2_TOPO=2`, `Bark` `15,110×` / exact `smart` `10,947×`, `Qwen4-EXL3` `106.0 tok/s`, `Inkling-2-LAMQ` `5,773 tok/s`) numbers and env knobs.

**Hard desktop safety floors** (enforced in `nemochonk-cuda` on every allocation):
- **VRAM**: refuse `DeviceBuf` unless `free - size >= 1 GiB` (`cuMemGetInfo_v2`). Usable budget after driver/desktop reserve is `~9.5 GiB`.
- **Host RAM**: refuse `PinnedBuf` unless `MemAvailable - size >= 4 GiB` (`/proc/meminfo`).
- **Build scratch**: `crates/kernels/build.rs` forces `TMPDIR=<workspace>/target/tmp` so `nvcc` never fills `/tmp`.

---

## 2. Siphon-5090 V3 vs V1 Byte Accounting

Both checkpoints share identical dense weights (`~4.04 GiB` VRAM loaded), 40 blocks (32 GDP + 8 DSA main; 28 MoE layers × 512 experts, top-10), and 1 embedded MTP block. Format selection is automatic from `siphon_quant.json`.

| Layout | Siphon-5090 V3 (`5090-maxq-v3-g256`, `b5225c115743`) | Siphon-5090 V1 (`8d90b7b0`) |
|---|---|---|
| **Class 0 W1 + W2** | 18 layers: `AbsVQ-4D-256` W1 + `AbsVQ-8D-256` W2 (**`1,966,080 B`** / 480 pages) | 26 layers: `AbsVQ-4D-256` W1 + `AbsVQ-8D-16` W2 (**`1,818,624 B`** / 444 pages) |
| **Class 1 W1 + W2** | 10 layers: `AbsVQ-8D-256` W1 + `AbsVQ-8D-256` W2 (**`1,572,864 B`** / 384 pages) | 2 layers (blocks 13/14): `MXFP4` W1 + `AbsVQ-8D-16` W2 (**`2,285,568 B`** / 558 pages) |
| **MTP experts (512)** | `AbsVQ-8D-16` W1 + `AbsVQ-8D-16` W2 (**`599.6 MiB`** VRAM, `-96 MiB` vs V1) | `AbsVQ-8D-256` W1 + `AbsVQ-8D-16` W2 (**`696.0 MiB`** VRAM) |
| **`experts.nchk` size** | **`26,877,104,128 B`** (`25.031 GiB`, 100% 4K-aligned) | **`26,549,948,416 B`** (`24.727 GiB`, 100% 4K-aligned) |
| **Full dir on disk** | **`60.37 GB`** (raw safetensors + `experts.nchk`) | **`59.82 GB`** (raw safetensors + `experts.nchk`) |

**Active KV + Indexer memory (with MTP, 9 DSA layers)**:
- NVFP4 K/V payload: `320 B/tok/layer` (`360 MiB` at 128K; `2,880 MiB` at 1M).
- FP8 Indexer K: `132 B/tok/layer` (`148.5 MiB` at 128K; `1,188 MiB` at 1M).
- 32:1 Coarse Block Indexer (`ctx > 131,072` only): `4.125 B/tok/layer` (`33 MiB` for 8 main layers at 1M; `0 B` at `ctx <= 131,072`).
- At `ctx > 131,072`, `--kv-ram-active` auto-enables: NVFP4 K/V lives in pinned mapped host RAM while a shared `34.3 MiB` VRAM staging + lock-free 4-way CAS decode cache (`98,304` tokens) keeps VRAM flat (`1.48+ GiB` free even at **1,048,576 tokens**).

---

## 3. Core Subsystems

1. **Unified Parallel CUDA Build (`crates/kernels`, 7 cubins / 140 functions / `BAD_SPILLS=0`)**:
   - `dense_int8.cu`: 3-stage SM120 2D TMA (`cp.async.bulk.tensor.2d`, `BK=64`, `SWIZZLE_64B`, 2 CTAs/SM) for `row_qkv`/`row_bf16`/`ffn_row_bf16`, `M=1..8` 8-column `narrow_mma`, and `L2::evict_first` streaming `lm_head`.
   - `moe_absvq.cu`: Full V1 & V3 (`AbsVQ-4D-256`, `AbsVQ-8D-256`, `AbsVQ-8D-16`, `MXFP4` `OMMA.SF`) prefill (`A8/S8` Q39.24 + BF16 exact) and single-launch routed decode.
   - `dsa.cu`: 4-split FP8 `QMMA.16832` DSA MQA, exact streaming-threshold FP8 indexer, 2-level `32:1` hierarchical coarse-to-fine FP8 block indexer (`>131K` fast prefill: `32` sink + `128` local + `1,376` peak-normalized coarse blocks = `49,152` exact keys/tile, **`6.88×` faster at 1M**), 2-stream async host K/V staging, and tree-masked MQA + KV compaction.
   - `gdp.cu`: `96×256` `gdp_delta_h3_wy_fast_kernel` (2 CTAs/SM) with `inv_exp[48]` eliminating `64×` redundant `__expf` SFU calls (`log_g[15] > -60` overflow guard), plus exact serial/split/tree recurrences.
   - `norm_resid.cu`, `sample.cu`, `engine_ops.cu`: fused wide-residual reads/writes, bulk mapped-host router top-10, multi-CTA speculative rejection sampling, and REAP saliency accumulation.
2. **3-Tier Expert Store + Simultaneous Hybrid CPU Lane (`crates/store`)**:
   - Fixed VRAM hot slabs (`HotCache`, proportional per-class sizing, 3× LFU admission hysteresis) + pinned DDR5 pool + `io_uring` `O_DIRECT` NVMe reader with continuous same-layer prefix prefetch (`resubmits=0`).
   - On pure VRAM+RAM decode layers (residency `>= 62%`), half of transient RAM-hit experts run on a strictly VEX-encoded AVX2+FMA+F16C worker pool (`50.8 GB/s` DDR5) simultaneously with PCIe Gen5 H2D (`53.8 GB/s`) for the other half, with automatic contention backoff (`> 1.2 ms` streak).
3. **Speculation, Bounded Decode Graphs & Prefix Reuse (`crates/engine`)**:
   - Embedded MTP + Prompt-Lookup Suffix Drafter (`PLD`) unified into a lossless `M <= 8` topological `SpecTree` with logical-depth DSA masking (`max_diff = 0.000000`) and in-place KV compaction.
   - Bounded `DecodeGraphs` cache (`DECODE_GRAPH_CAP = 192`, `<= 35 MiB` VRAM, bypassable via `NEMOCHONK_NO_GRAPHS=1`) capturing all 32 static GDP decode segments and the 15-kernel post-DSA MTP tail (`~302` launches eliminated/step, `+3.2%` to `+9.0%` decode, 100% bit-exact).
   - 3-tier Checkpointed Prefix Reuse (Live VRAM ring + 1,024 MiB pageable Host RAM LRU + opt-in mode-`0600` SHA-256 `.nckv` disk cache; `0` extra VRAM).
   - Opt-in `--dynamic-topk` (`--nvme-tail-threshold 0.25`, default off): prunes low-weight NVMe-miss tail experts (`min_rank=1` protecting Rank-0, `k_min=4`, batch piggyback, exact mass renormalization).
4. **Dual-Protocol Server (`crates/server`, `crates/tokenizer`)**:
   - Native Tekken v15 / Mistral-5 tokenizer, reasoning (`[THINK]...[/THINK]`) & tool-call parser.
   - OpenAI `/v1/chat/completions` (`response_format`, `tools`, `parallel_tool_calls`, SSE) + Anthropic `/v1/messages` (sync + SSE `thinking_delta`/`text_delta`/`input_json_delta`, `tool_use`/`tool_result`, `stop_sequences`).

---

## 4. Proven Dead Ends (Do Not Repeat)

| Idea Tested | Measured Result | Why It Failed |
|---|---|---|
| **EVEX / AVX-VNNI (`_mm256_dpbusd_epi32`) on Arrow Lake** | **`SIGILL` (exit 132)** | `rustc 1.96` emits EVEX-encoded `vpdpbusd`, illegal on Core Ultra 9 285 (VEX AVX2 only). Keep CPU kernels strictly VEX-encoded. |
| **Lossless weight re-compression of `experts.nchk`** | **Max 2.6–3.0% savings** | Weight signs have `H = 0.99999 bit`; cross-expert XOR entropy is `7.99/8` bits. Already at the Shannon bound. |
| **Cross-layer bigram / predictive expert prefetch** | **End-to-end regression** | Adjacent-layer top-10 routing Jaccard is `0.018` (near-independent, `cos <= 0.003`). |
| **Dead-neuron compaction (as in Flash-422B)** | **Not viable on Nano** | Exhaustive scan across all 58.72M Nano neurons found only `~1.8–2.2%` (`~0.5 GiB`) dead (`<1%` in `L21–L66`), and `H_256` rotation prevents exact compaction without BF16 weights. |
| **FP8 `QMMA` inside `gdp_delta_h3_wy_fast_kernel`** | **Net prefill regression** | All 38 BF16 HMMAs per 16-token chunk across 32 layers on 86K tokens total only `2.58 TF / 72 TF = 35.8 ms` (~3% of GDP WY time); per-chunk FP8 quant + transpose + 3 barriers costs more than it saves. |
| **Admissible box-bound pruning on 1M NoPE indexer** | **`0/2069` (`0.0%`) pruned** | High-dim NoPE min/max boxes collapse to trivial upper bounds, whereas `32:1` mean-pooled coarse blocks rank real needle blocks `#5 / 2,069`. |
| **Dropping Rank-0 in `--dynamic-topk`** | **Breaks math (`19*24=476`)** | Sharp phase transition: protecting Rank-0 (`min_rank=1`, `k_min=4`, `threshold=0.25`) preserves math, code, JSON, logic, and needle quality while cutting NVMe I/O `-55%` to `-79%`. |
