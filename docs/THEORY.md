# NemoChonk-Nano on RTX 5070 — Theory, Budgets and Ceilings

Measured hardware ceilings and exact byte accounting for
`hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090` (`8d90b7b0b6c396599487fa00c046d01451cd57bf`)
on the local RTX 5070 (Blackwell GB205, `sm_120a`, 12,227 MiB VRAM, 31 GiB DDR5, PM9F1 NVMe).
All formats, layouts and math are code-verified in [`docs/SPEC.md`](SPEC.md).

## 1. Measured hardware ceilings

Recorded on this host; M1 does not re-run the full benchmark suite.

| Path | Measured ceiling | Notes |
|---|---:|---|
| GDDR7 device-to-device (`cuMemcpyDtoD`) | **570.7 GB/s** | RTX 5070, 12 GiB, 192-bit GDDR7 |
| PCIe Gen5 x16 host-to-device | **53.8 GB/s** | pinned host memory, async DMA |
| DDR5 host STREAM read (24 threads) | **76.5 GB/s** | dual-channel DDR5, 24 worker threads |
| PM9F1 NVMe O_DIRECT (`io_uring`) | **6.44 GB/s** | raw 4K-aligned O_DIRECT reads, queue depth > 1 |
| Tensor cores | **sm_120a native `OMMA.SF` MXFP4/NVFP4** | warp-level block-scaled `mma.sync`; no `tcgen05` on SM120 |

`sm_120a` facts:
- MXFP4/NVFP4 warp MMA uses `mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0`
  (NVFP4 uses `kind::mxf4nvf4` with `ue4m3`/`ue8m0` scales). NVCC `-arch=sm_120a -cubin`
  lowers this to SASS `OMMA.SF.16864.F32.E2M1.E2M1.E8`.
- The M1 smoke kernel verifies the instruction numerically on the RTX 5070:
  all-one E2M1 fragments with block-0 scale `2^0` and block-1 scale `2^1` produce `32·1 + 32·2 = 96.0`
  on every accumulator lane.

## 2. Desktop safety floors

Enforced in `nemochonk-cuda` for every allocation:

| Resource | Floor | Rule |
|---|---:|---|
| GPU VRAM | **≥ 1 GiB free after allocation** | `cuMemGetInfo_v2`: refuse `DeviceBuf` unless `free - size >= 1 GiB` |
| Host RAM (pinned) | **≥ 4 GiB `MemAvailable` after pinning** | `/proc/meminfo` `MemAvailable`: refuse `PinnedBuf` unless `avail - size >= 4 GiB` |
| Build scratch | `TMPDIR=<workspace>/target/tmp` | set by `crates/kernels/build.rs` for all `nvcc` calls |

The `/tmp` tmpfs has a quota issue on this host; never point `nvcc` or heavy builds at it.

### 2.1 Safe VRAM budget: 9.5 GiB

`nvidia-smi` reports 12,227 MiB (≈ 11.94 GiB); the CUDA context sees 12,400,394,240 B
(≈ 11.55 GiB) after driver reservation. After the 1 GiB desktop floor and driver/context/runtime
headroom, the usable model budget is **9.5 GiB = 10,200,547,328 bytes**.
KV/indexer allocations must come out of this same 9.5 GiB.

KV/indexer reference (code-exact from SPEC):
- Main DSA KV (NVFP4): 8 layers × 320 B/token = 2,560 B/token.
- Main indexer K (FP8): 8 layers × 132 B/token = 1,056 B/token.
- With MTP (9 DSA caches): 9 × 452 = 4,068 B/token; at 128K capacity = 533,725,184 B (0.497 GiB).

### 2.2 Host RAM tiers: 10 GiB / 16 GiB

Pinned/host-cache allocations must leave ≥ 4 GiB `MemAvailable`.
Two interpretations are tabulated below so the budget is unambiguous:

**(a) Expert-cache budget tier itself (10 GiB or 16 GiB usable for expert storage):**

| Cache budget | Bytes | AbsVQ experts (`1,818,624 B`) | MXFP4 experts (`2,285,568 B`) | Mixed avg (`1,851,977 B`) | Min installed RAM for 4 GiB floor |
|---|---:|---:|---:|---:|---:|
| 10 GiB | 10,737,418,240 | 5,904 | 4,697 | 5,797 | 14 GiB |
| 16 GiB | 17,179,869,184 | 9,446 | 7,516 | 9,276 | 20 GiB |

**(b) Machine total RAM tier, after the 4 GiB `MemAvailable` floor:**

| Installed RAM | Max host cache (`RAM - 4 GiB`) | Mixed avg experts |
|---|---:|---:|
| 10 GiB | 6,442,450,944 B | 3,478 |
| 16 GiB | 12,884,901,888 B | 6,957 |

Combined with the 9.5 GiB VRAM budget:
- 9.5 GiB VRAM alone = 10,200,547,328 B → **5,608** AbsVQ / **4,463** MXFP4 / **5,507** mixed-average experts
  (38.4% of all 14,336 main experts at mixed average).
- 9.5 GiB VRAM + 10 GiB RAM cache = 19.5 GiB → **78.86%** of the main expert store.
- 9.5 GiB VRAM + 16 GiB RAM cache = 25.5 GiB → **103.13%** of the main expert store (fits every main expert).

## 3. Exact NemoChonk-Nano byte accounting

Checkpoint: 8 shards, 1,528 tensors, `metadata.total_size = 33,229,258,174 B` (30.947 GiB / 33.229 GB).

| Component | Bytes | GiB | Share |
|---|---:|---:|---:|
| Main routed experts (28 layers × 512) | 26,549,944,320 | 24.7266 | 79.899% |
| Main dense/attention/shared/router/norm/etc. | 3,451,367,696 | 3.2140 | 10.386% |
| `tok_embeddings.weight` (BF16) | 1,610,612,736 | 1.5000 | 4.847% |
| `output.weight` + `output.int8_scale` (I8 head) | 806,354,944 | 0.7510 | 2.427% |
| MTP routed experts (1 layer × 512) | 729,808,896 | 0.6797 | 2.196% |
| MTP non-expert tensors | 81,169,408 | 0.0756 | 0.244% |
| Misc (`__metadata__`-less extra tensors) | 174 | 0.0000 | 0.000% |
| **Total** | **33,229,258,174** | **30.9472** | **100%** |

### 3.1 Expert record layout in `experts.nchk`

Every expert record is contiguous `[w1_weight | w1_scale | w2_weight | w2_scale]`.
Main W1 has `K=768, N=4096`; W2 has `K=4096, N=768`.

| Block type | w1_weight | w1_scale | w2_weight | w2_scale | Record size | Pages @4K |
|---|---:|---:|---:|---:|---:|---:|
| AbsVQ-4D-256 W1 + AbsVQ-8D-16 W2 (26 layers, 13,312 experts) | 4096×288 = 1,179,648 | 4096×3×2 = 24,576 | 768×768 = 589,824 | 768×16×2 = 24,576 | **1,818,624** | **444** |
| MXFP4 W1 + AbsVQ-8D-16 W2 (blocks 13,14 → raw 23,25; 1,024 experts) | 4096×384 = 1,572,864 | 4096×24 = 98,304 | 589,824 | 24,576 | **2,285,568** | **558** |
| MTP AbsVQ-8D-256 W1 + AbsVQ-8D-16 W2 (512 experts, not in main store) | 4096×192 = 786,432 | 4096×3×2 = 24,576 | 589,824 | 24,576 | **1,425,408** | **348** |

Zero padding: both main record sizes are exact multiples of 4096, so every expert is 4K-aligned
by construction and the fixed 9,856 B difference between MXFP4 and AbsVQ records is absorbed in
the MXFP4 size itself.

`experts.nchk` file size = 4,096-byte header + 14,336 records:
- AbsVQ: 13,312 × 1,818,624 = 24,209,522,688 B
- MXFP4: 1,024 × 2,285,568 = 2,340,421,632 B
- **Total = 26,549,948,416 B (24.726566 GiB)**

### 3.2 Per-token active weight bytes (batch 1, top-10)

Worst-case routed experts read per token (no cache reuse):
- 26 AbsVQ layers × 10 × 1,818,624 = 472,842,240 B
- 2 MXFP4 layers × 10 × 2,285,568 = 45,711,360 B
- **Routed = 518,553,600 B/token (494.53 MiB)**

Dense/attention/shared/router/norm + lm_head weight reads per token:
- `3,451,367,696 + 806,354,944 = 4,257,722,640 B`
- plus one BF16 embedding row: 3,072 × 2 = 6,144 B
- **Non-routed = 4,257,728,784 B/token (3.965 GiB)**

Total weight traffic per token (main model, no MTP, no KV-indexer traffic):
**4,776,282,384 B/token (4.448 GiB)**. The 805 MiB INT8 lm_head dominates non-routed traffic.

## 4. Bandwidth ceilings (batch 1)

Ceiling = bytes moved / measured bandwidth; zero compute/sync overhead, 100% hit at that level.

| Memory level | BW (GB/s) | Routed only ms/tok | Routed only tok/s | Full weight traffic ms/tok | Full tok/s |
|---|---:|---:|---:|---:|---:|
| GDDR7 D2D (VRAM-resident) | 570.7 | 0.909 | 1,100.56 | 8.369 | 119.49 |
| DDR5 STREAM read (host-resident) | 76.5 | 6.778 | 147.53 | 62.435 | 16.02 |
| PCIe Gen5 H2D (VRAM ↔ host) | 53.8 | 9.639 | 103.75 | 88.778 | 11.26 |
| PM9F1 NVMe O_DIRECT | 6.44 | 80.521 | 12.42 | 741.659 | 1.35 |

Consequences:
- VRAM-resident decode is bounded near **119 tok/s** by reading all dense weights + 10 experts
  every token; routed-only bound is 1,101 tok/s.
- A 9.5 GiB VRAM cache misses roughly 61.6% of experts at steady state; miss traffic pays PCIe
  H2D and/or DDR5/NVMe ceilings. At 6.44 GB/s NVMe, routed-only misses would bound decode at
  12.4 tok/s; prefetch/lookahead and cache hit rate dominate.
- Layer-ahead router lookahead is the only prefetch signal worth testing (SPEC §5); it is a
  residency hint, never changes routing math.

## 5. Milestone 1 verification anchors

- AbsVQ codebooks (SHA-256): `absvq4d_u8_k256` 1024 B `f5b1c4ff…39866`,
  `absvq8d_u8_k16` 128 B `a9ac7eb9…6c95`, `absvq8d_u8_k256` 2048 B `ddc8c854…5e32`.
- `H_256` involution: `H_256² = I`.
- CUDA smoke: `sm_120a` cubin load/launch, async copies, pinned + mapped memory, priority stream,
  events, graph capture/instantiate/upload/launch, and `OMMA.SF` MXFP4 result 96.0.
- Expert store: 14,336 experts, byte-for-byte verifier vs safetensors shards (blocks 13/14 MXFP4).

## 6. Sustained sm_120a silicon ceilings and final subsystem gaps (Milestone 7 audit)

Standalone microbench `target/tmp/hw_ceiling.cu` (`sm_120a`, 48 SMs, 8x256-thread blocks/CTA, 100 ms
`nvidia-smi` sampling). The RTX 5070 power limit is 250 W; these are **unthrottled sustained peaks**
(2.917-2.932 GHz SM clock, 79-171 W measured, 37-53 C, no power/thermal throttling).

| Operation / instruction | SASS | Measured peak | Clock | Power median | Temperature |
|---|---|---:|---:|---:|---:|
| BF16 -> F32 `HMMA.16816` | `HMMA.16816.F32.BF16` | **72.02 TFLOPS** | 2925 MHz | 78.7 W | 37.1 C |
| FP16 -> FP16 `HMMA.16816` | `HMMA.16816.F16` | **143.74 TFLOPS** (144.0) | 2925 MHz | 89.0 W | 39.5 C |
| FP8 E4M3 -> F32 `QMMA.16832` | `QMMA.16832.F32.E4M3.E4M3` | **144.00 TFLOPS** | 2925 MHz | 80.6 W | 38.8 C |
| INT8 -> S32 `IMMA.16832` | `IMMA.16832.S8.S8` | **287.62 TOPS** | 2925 MHz | 97.3 W | 41.2 C |
| MXFP4 -> F32 `OMMA.SF.16864` | `OMMA.SF.16864.F32.E2M1.E2M1.E8` | **572.44 TFLOPS** | 2917 MHz | 109.5 W | 44.2 C |
| FP32 FFMA (reference for AbsVQ W2) | `FFMA` | **34.11 TFLOPS** | 2880 MHz | 170.7 W | 52.6 C |
| GDDR7 read-only (256 MiB, 256 MiB L2 flush; 48 MiB L2) | vector loads | **612.73 GB/s** | 2932 MHz | 132.9 W | 43.0 C |
| GDDR7 warm-L2 read (`lm_head`) | vector loads | **636.8 GB/s** | - | - | - |

The 570.7 GB/s in section 1 is the initial `cuMemcpyDtoD` M1 copy ceiling; cold-L2 streaming reads
sustain **612.73 GB/s**, and the 805 MiB `lm_head` cold read (does not fit in 48 MiB L2) reaches
**611.0 GB/s = 99.7%** of that physical read ceiling. Ratios vs BF16: FP16 2.00x, FP8 2.00x,
INT8 3.99x, MXFP4 7.95x.

### Final efficiency vs physical ceiling (honest remaining gaps)

| Kernel / path | Achieved | Ceiling | % of physical ceiling | Remaining gap |
|---|---:|---:|---:|---|
| `int8_gemm` (dense prefill, Round 5A) | **68.94 TF** | 72.02 TF BF16->F32 | **95.7%** | 4.3% M-dependent tile/wave overhead |
| `lm_head` `int8_gemv_f32 [262144,3072]` M=1 cold | **611.0 GB/s** | 612.73 GB/s GDDR7 | **99.7%** | 0.3% floor; M=4 warm 633.9 GB/s |
| `dsa_indexer_scores_fp8` (batched) | **566.3 GB/s** | 580 GB/s D2D / 612.73 GB/s read | **97.6% D2D** | indexer K FP8 scaling + launch tail |
| `moe_w2_absvq8d16_batched_slots` (Round 5B) | **37.97 TF** | 72.02 TF BF16 / 34.11 TF FP32 | **52.7% of BF16** (111% of FP32 FFMA) | scalar FP32 transform/dequant vs tensor-core W2 |
| `moe_w1_absvq4d256_batched` / MXFP4 batched | 5.7-11.1x faster than per-expert loops | mixed AbsVQ dequant + HMMA | still BF16-dot path where OMMA.SF can apply | AbsVQ 4D decode overhead; MXFP4 OMMA.SF path available for M>=4 |
| 32K prefill NVMe (`nvme_wait`) | **121.62 GB / 20.04 s = 6.07 GB/s** | 6.44 GB/s PM9F1 wire | **94.2% of wire** | 5.8% io_uring/pipeline bubbles; `resubmits=0` |
| 32K prefill end-to-end (`p32768`, chunk512, RAM10) | **739.61 tok/s** (44.30 s) | GPU compute ~14.5 s + NVMe floor ~18.9 s | compute/NVMe overlap-limited | remaining 20.0 s NVMe wait + 14.5 s GPU non-overlapped |
| 4K prefill (`p4096`, chunk512, RAM10) | **560.40 tok/s** (7.30 s) | - | - | NVMe 30.62 GB / 4.56 s wait; VramMoe 0.97 s, DenseTrunk 0.73 s |
| Stochastic MTP story (`story600`, 725 tok, RAM7.5, T0.8) | **26.75-29.26 tok/s** | memory/NVMe bound | - | 25.9% RAM miss; NVMe wait 2.65-2.95 s of 4.34-4.75 s decode |
| `dsa_mqa_attn_nvfp4` batched (Round 5C) | 3.2x faster | - | - | long-context decode NVMe/memory bound |
| `gpu_spec_verify` multi-CTA `sample.cu` | **112 us** (was 13.9 ms) | - | - | 124x faster; `mtp_verify` 21.6 ms per 127-token story |

Sustained BF16 peak 72.02 TF explains all reported MFU percentages; no 100% claim is made where
the kernel does not physically reach it.

## 7. Final post-Round-16 silicon ceilings, roofline, and information-theoretic bounds (`8f5ce71`)

Final subsystem measurements after Rounds 6–16 (`33aca74` through `8f5ce71`, 0 register spills
across all 20 `sm_120a` cubins, 36/36 `bench_kernels`, 154/154 workspace tests):

| Kernel / path | Final achieved | Physical ceiling | % of ceiling / gain | Commit |
|---|---:|---:|---:|---|
| `lm_head` `int8_gemv_f32` `M=1..4` (`L2::evict_first`) | **637.9 / 632.2 / 630.7 / 630.7 GB/s** | 642.7 GB/s warm GDDR7 | **98.13–99.25%** | `569ac5c` |
| MTP draft `lm_head` (55,300-row Pure-ASCII+Special shortlist) | **162 MiB** vs 768 MiB full vocab | exact lossless shortlist | **4.74× smaller** (`-48%` to `-52%` `mtp_draft`) | `c280175` |
| `int8_gemm_imma_g128` (W8A8 prefill, `--imma-prefill`) | **192+ TOPS** (`+7.7%` cold g128) | 287.62 TOPS IMMA / 250 W TDP | **2.74×** vs BF16 HMMA; TDP-capped | `33aca74`, `e7c9c65` |
| `moe_w2_absvq8d16_batched_slots` (adaptive grid-Z + `L2::256B`) | **59.4 TF** | 72.02 TF BF16 TC | **82.4%** (up from 37.97 TF in R5B) | `08c9bf8` |
| `moe_w1_mxfp4_batched` (`OMMA.SF` + BF16 `h_rot`) | **60.2 TF** | 572.44 TF raw OMMA.SF | dequant/routing/BF16-activation bound | `2bb334f`, `08c9bf8` |
| `moe_w1_absvq4d256` (3-term IMMA + cold decode MBU) | **1.78×** prefill / **95.0–99.8%** decode MBU | 612.73 GB/s cold GDDR7 | **95.0–99.8% MBU** | `47da0af` |
| Tensor-Core HMMA DSA (`indexer`, `MQA`, `87K TopK`, 512-row) | **6.24× / 2.15× / 2.01×** vs R5C | 72.02 TF / GDDR7 | eliminates DSA prefill & long-ctx stall | `340f51a`, `0194188` |
| Chunked-WY HMMA GDP (`M=512`) & 1-launch `gdp_snapshot_restore` | **-35.3% cold / -11.7% warm**; **92.7 µs** | 72.02 TF / GDDR7 | `3.76e-6` state err; **2.50×** restore | `b18d0a7`, `3915f54` |
| Batched `gpu_greedy_verify` & `HotCache` L1d maps | **14.2 µs** (was 36.7 µs); **33.7 ns** | launch + L1d floor | **2.59×** verify; **2.39×** map lookup | `3915f54` |
| 87K Omarchy `context` prefill (`--ram-gb 7.5 --mtp --imma-prefill`) | **1,370 / 1,416 tok/s** (`63.7 / 61.6 s`) | Layer-Major G=8 + Q39.24 + IMMA | **4.11×–4.20×** vs Round 5 (`333 / 337`) | `8f5ce71` |
| 28.8K prefill (`p28800`, Unpruned 10G / REAP-384 Zero-NVMe) | **2,033 / 3,491 tok/s** | PCIe/NVMe + GPU overlap | **5.26× / 9.03×** vs pre-M7 (`386.8`) | `0194188`, `3915f54` |

### Exact all-VRAM `M=1` roofline & information-theoretic limits

Empirical checkpoint anatomy and Shannon-entropy audits (`target/tmp/deep_research_pass11_info_theory.md`,
`target/tmp/deep_research_pass19_model_anatomy.md`) establish the hard mathematical boundaries on this
checkpoint and silicon:

1. **Exact all-VRAM `M=1` plain decode roofline = `7.967 ms` (`125.5 tok/s`)** using warm GDDR7
   (`642.7 GB/s`) and exact active tensor bytes across the 40 blocks (4 dense FFNs, 28 routed+shared
   MoE blocks, 8 FFN-less attention blocks, 3-stream wide residual). With REAP-384 + 3-tier
   offloading and exact shortlist MTP, the engine achieves **`89.7–90.2 tok/s`** fresh and
   **`110.2–112.8 tok/s`** repeat chat (**88–90% of the theoretical all-VRAM M=1 plain ceiling**).
2. **`experts.nchk` (`24.727 GiB`) is within `2.6–3.0%` (`0.65–0.73 GiB`) of its lossless Shannon limit**:
   weight signs measure `H = 0.99999 bit` and cross-expert XOR raises byte entropy to `7.99 / 8` bits.
   Lossless weight re-compression cannot materially shrink PCIe or NVMe transfers.
3. **Zero exploitable inter-expert or cross-layer routing correlation**: routed experts are
   near-orthogonal (`cos <= 0.003`), router projection matrices are full-rank, and adjacent-layer
   top-10 routing Jaccard is `0.018` (explaining why cross-layer bigram prefetch regresses end-to-end).
4. **Tekken v15 vocabulary skew**: `138,465 / 262,144` (`52.8%`) tokens are non-ASCII scripts.
   Filtering special tokens `0..1000` plus pure-ASCII tokens `< 98,304` yields `55,300` rows
   (`2.3%` OOV on English vs `20.7%` for a naive 32K prefix) with a `<= 12.5%` non-ASCII prompt guard
   and causal rolling OOV fallback to full `262,144` — preserving 100% mathematical exactness.
5. **Exact adaptive speculative decoding invariance**: discarding drafts based on `q_s(d_s)` biases
   rejection sampling; gating on **`max(q_s)`** (a deterministic function of the prefix alone) keeps
   the target distribution strictly exact.
6. **Host CPU compiler constraint (Arrow Lake, Intel Core Ultra 9 285)**: `rustc 1.96` lowers
   `_mm256_dpbusd_epi32` to EVEX-encoded `vpdpbusd`, which traps with `SIGILL` (`exit 132`) on
   Arrow Lake (AVX2/AVX-VNNI only, no AVX-512/EVEX). Keep CPU paths strictly VEX-encoded.

## 8. Final post-Round-A23 silicon ceilings and plateau audit (`4fe2722`, 2026-12-20)

Ultra-persistent Blackwell `sm_120a` hill-climb Rounds A17–A23 (`11bda58` through `4fe2722`,
**0 spills / 0 stack / 0 local across all 288 functions in all 22 cubins**, 194/194 workspace tests,
36/36 `bench_kernels`, `memcheck`/`racecheck` clean, 100% bit-exact parity across all 8 workloads)
pushed 87K long-context prefill on a 12 GB RTX 5070 (7.5 GiB pinned RAM) from I/O-bound (`61.6 s`,
`1,416 tok/s`) to **92% pure GPU compute-bound (`14.90 s`, `5,786 tok/s`, `nvme_wait = 80 ms`)**:

| Kernel / path | Final A23 achieved | Physical ceiling | % of ceiling / gain vs R16 (`8f5ce71`) |
|---|---:|---:|---:|
| `int8_gemm_imma_g128_bf16_wide` + `int8_ffn_imma` | **205.7 TOPS** (paired `LDG.E.64`, interleaved scale retire) | 287.62 TOPS IMMA / 250 W TDP | `71.5%` peak (FP32 group-scale ceiling) |
| `moe_w2_absvq8d16_batched_q39_bf16` (127 regs, fused Q39.24) | **59.4 TF** (`2.56 s` on 87K vs `2.11 s` hard TC floor) | 72.02 TF BF16 TC | **82.4%** incl. 8D-VQ dequant + i64 scatter |
| `moe_w1_mxfp4_batched_bf16` (`OMMA.SF` + `LDS.64`) | **70.3 TF** (`+3.35%` over A22) | 72.02 TF BF16-eq / 572 TF OMMA | **97.6%** BF16-eq; routing/dequant-bound |
| `moe_w1_packed` + fused `moe_rotate_pack_w1` (24 regs) | **-280 ms** (A22) + **-120 ms** (A23), `+208%` pack | 287.62 TOPS IMMA | eliminates FP32 intermediate & inline quant |
| `dsa_mqa_top2048_split` (`ldmatrix.x4.trans`) + `merge12` | **`+29.3%` MQA / `+57.1%` merge** (80-row waves, 0 SMEM) | 72.02 TF / 48 MiB L2 | `5×` fewer launches, bit-exact 12-split tree |
| `router_select_bulk` / `from_logits` / `moe_router_top10` | **64 regs** (`LOP3 524→137`, `+440%` prefill / `+25%` dec) | 642.7 GB/s GDDR7 | eliminates fragmented 40 B mapped PCIe writes |
| `gdp_decay_beta_tiled` (32×32 HMMA) | **`+60–95%` prefill** (`HMMA 8→64`, `FFMA 298→0`) | 72.02 TF BF16 TC | exact 8-slice split-K FP32 order |
| `int8_attention_bf16` (L2 streaming >48 MiB GDP) | **`+4.55%` warm / `+2.36%` cold** (`LDG.E.ENL2.256`) | 642.7 GB/s GDDR7 | keeps `x` resident while streaming GDP weights |
| 87K prefill (`u75_87k`, `RAM=7.5 GiB`, `G=64` + prefix NVMe) | **`5,786 tok/s` (`14.90 s`)** (`nvme_wait = 80 ms`) | `13.71 s` GPU compute (`92.0%`) | **`4.09×` vs R16 (`1,416`); `24.1×` vs M6 (`240`)** |
| Official Omarchy `context` (87,244 tok) / `speed` (30s) | **`5,629 / 5,288 tok/s`** (`15.5 / 16.5 s`); **`67.1 / 60.6 tok/s`** | `67.5 / 68.3 tok/s` whole-answer | **`4.04×` prefill / `+52%` decode vs R16** |

### Dead-neuron compaction audit (NemoChonk-Nano vs Flash-422B)

Exhaustive scan across all 58.72M routed neurons, 28 shared experts, MTP, and 4 dense FFN layers on
`/home/ilyaas/models/nemochonk-nano-siphon-5090-8d90b7b0/` confirmed the same qualitative Clamped-ReLU²
dead-neuron signature in early layers (`L05` `w1=0` `10.19%`, outlier expert `78.4%`; `L03` dense `w2`
`8.50%`; `L12` shared `w2` `9.01%`; `0.000–0.002%` all-dead 32-blocks), **but sparsity collapses to `<1%`
across `L21`–`L66`** (21 of 28 MoE layers). Total model-wide dead neurons are only **~1.8–2.2% (~0.5 GiB)**,
and Siphon-5090's `H_256`-rotated `w2` prevents exact `cos=1.0` neuron compaction without raw BF16 weights.
Ruled out as non-viable for NemoChonk-Nano.

## 9. Final post-Rounds-A25–A27b ceilings, prefix-cache & 1M active-host-KV budgets (`5ae0346`, 2026-12-21)

Relaxing strict 0-ULP prefill exactness under an explicit FP64-softmax KL/cosine gate (`verify-prefill`,
preserving `--no-imma-prefill` as a `cos=1.0000000000` reference and keeping decode bit-exact) plus
system-level serving breakthroughs audited from `ValerioDolci/capy-flash` pushed the engine to its
measured single-pass RTX 5070 silicon ceiling (**`97.6%` GPU/copy active** on 87K in Nsight Systems)
and unlocked multi-turn `78×–398×` TTFT reuse and **1,048,576-token (1M) context** on one 12 GB card:

| Subsystem / path | Final `5ae0346` achieved | Bound / reference | Notes |
|---|---:|---:|---|
| Prefill MoE `A8 W1` + `S8 W2` Q39.24 (`moe_w1_a8_s8` / `moe_w2_s8`) | **-45% MoE GPU time** (`3,270 ms` total on 87K) | `287.62 TOPS` IMMA (`118/64` regs, 0 spills) | carry-free nonzero AbsVQ4D sign flip; KL `1.26e-5` / `3.35e-5` |
| `dsa_indexer_qmma_kernel` (FP8 E4M3 `QMMA.16832`) | **1.67× faster** (`367.8 ms` on 87K) | `144.00 TF` FP8 TC (`92` regs, 0 spills) | `QMMA.SF` (`0x7f`) rejected (store-BW bound) |
| Selective 3-stage `128×128` row IMMA + fused `Q+K+V` (`row_qkv`) | **`1,508.8 ms` QKV** (`224.5 µs`/call, `0` extra VRAM) | `287.62 TOPS` IMMA / `250 W` TDP (`130` regs) | load-time contiguous `Q+K+V` fusion |
| 87K single-pass prefill (`u75_87k`, `RAM=7.5 GiB`) | **`7,095–7,301 tok/s` (`11.8–12.2 s`)** | **`97.6%` GPU/copy active** (Nsight: `10.39 s` kernels + `0.92 s` copies / `11.59 s`) | `277.6 ms` idle across 86,232 tokens; single-pass silicon ceiling |
| REAP-384 28.8K prefill (`reap_28k`, `RAM=10 GiB`, wide S8 `G=64`) | **`7,355–7,396 tok/s` (`3.89–3.91 s`)** | NVMe `4.59 GB`, DMA `18.70 GB`, **`nvme_wait = 0.02 ms`** | zero-copy short-prompt RAM retention cuts decode NVMe `-7.5%` to `-13.3%` |
| 3-tier Checkpointed Prefix Reuse (87,232 tok, `"58213"`, `0` extra VRAM) | **`36.4–169.7 ms` live/RAM (`77.8×–397.7×`)**; **`472.2 ms` disk (`24.8×`)** | `30.19 MiB` GDP `StateImage` + `354.9 MB` packed KV | 6-image live ring, 4-lane D2H tail fork, mode-`0600` SHA-256 `.nckv` |
| Active host NVFP4 K/V 4-way VRAM staging cache (`131,072` ctx) | **`8.66 µs` (`M=1`) / `16.89 µs` (`M=4`)** warm | `21.60 / 45.41 µs` direct mapped (`2.5–2.7×` faster) | lock-free 4-way CAS (`23` regs, 0 spills); `+189` hot VRAM slots at 128K |

### Active Host NVFP4 K/V (`--kv-ram-active`) exact memory budgets (with MTP, 9 DSA layers)

Because NemoChonk-5070 stores K/V in NVFP4 (`320 B/tok/layer`), pinning active payload planes in
mapped host RAM while keeping the FP8 indexer (`132 B/tok/layer`) and shared `30 MiB` staging/4-way
decode cache (`98,304` tokens) in VRAM keeps `ScratchLayout` flat at **`0.432 GiB`** (`464,258,048 B`)
up to **1,048,576 tokens** on a single 12 GB RTX 5070:

| Configured context | Host K/V (MiB) | Device indexer (MiB) | Device stage + tags (MiB) | Device total (MiB) | Net VRAM saved (MiB) | Real single-5070 needle (`--ram-gb 7.5`) |
|---:|---:|---:|---:|---:|---:|---|
| 131,072 | 360 | 148.5 | 30.844 | 179.344 | **329.156** (`+189–190` slots) | `u75_87k` `6,837 tok/s`, `u75_stoch` `59.13 tok/s`, bit-exact |
| 262,144 | 720 | 297.0 | 31.344 | 328.344 | **688.656** | `217,468` tok: **`4,930 tok/s`** (`44.1 s`), `"64183"`, `1,518 / 10,454 MiB` free |
| 524,288 | 1,440 | 594.0 | 32.344 | 626.344 | **1,407.656** | `328,768` tok: **`4,339 tok/s`** (`75.8 s`), **`50.16 tok/s`** dec, `"75316"`, `1,518 / 9,192 MiB` |
| **1,048,576** | **2,880** | **1,188.0** | **34.344** | **1,222.344** | **2,845.656** | `542,968` tok: **`2,579 tok/s`** (`210.5 s`), **`49.30 tok/s`** dec, `"82647"`, **`1,516 / 7,882 MiB`** |

## 10. Final post-Rounds-A28–A33 ceilings, 1M streaming indexer, hybrid GPU+CPU bandwidth, `M=8` tree parity & dynamic Top-K (`4e98434`, 2026-12-22)

Six architectural moonshot rounds (**A28–A33**, `c2d1756` through `4e98434`, **235/235** workspace
tests, **36/36 `bench_kernels`**, **22 cubins / 358 functions / `BAD_SPILLS=0`**, `memcheck` &
`racecheck` clean) broke through the single-stream prefill, 1M `O(N^2)` indexer, single-channel
PCIe H2D, linear `M=4` speculation, and low-RAM NVMe-tail decode walls on one RTX 5070 12 GB +
Core Ultra 9 285:

| Subsystem / path | Final `4e98434` achieved | Physical ceiling / bound | Notes |
|---|---:|---:|---|
| SM120 3-stage 2D TMA (`BK=64`, `SWIZZLE_64B`, 2 CTAs/SM) on `row_qkv`/`row_bf16`/`ffn_row_bf16` (A29) | **`243.4–258.6 TOPS`** IMMA (`+17–20%` vs A28 `203–214 TOPS`) | `287.62 TOPS` IMMA / `250 W` TDP | **`84.6–89.9%`** of peak SM120 INT8 Tensor Core ceiling |
| `gdp_delta_h3_wy_fast_kernel` (`96×256`, 2 CTAs/SM, 128 regs) + 4-split FP8 `QMMA.16832` DSA MQA (A28) | **-30%/-38% GDP** (`155.6/163.3 µs`); **-29.4%/-27.7% MQA** (`361.5/388.1 µs` @ 86K) | `72.02 TF` BF16 / `144.00 TF` FP8 TC | `0` spills; fused BF16 `HostGroup` cuts PCIe bounce & RAM `-42.9%` (`103.8 → 59.3 GB/dir`) |
| 64-tok `moe_w1_a8_s8_wide_kernel` + double-buffered `norm[16][66]` `moe_w2_s8_kernel` (A29) | **`+6.6–7.1%` W1** (`101.2 TOPS`); **`+13.7–28.9%` W2** (`128.9 TOPS`) | `287.62 TOPS` IMMA + AbsVQ LUT dequant | `reap_28k` hits **`8,718.9 tok/s`** (`3.30 s`, `nvme_wait = 0.02 ms`); `u75_87k` **`7,611–7,952 tok/s`** |
| 5× exact fused streaming-threshold FP8 QMMA indexer (`>192K`) + 2-stream async host K/V staging (A30) | **`4,947 tok/s` @ 543K** (`+77.5%` vs A29 `2,787`); **`4,128 tok/s` @ 1,028,068 tok** | Eliminates `O(N^2)` score-matrix traffic (`72+ MB/chunk`) | Single-pass streaming top-2048 threshold + double-buffered staging hiding host PCIe fetch behind MQA |
| Simultaneous hybrid GPU + 14-core Arrow Lake VEX-only CPU execution for RAM-hit MoE (A31) | **`50.8 GB/s` DDR5 CPU** + **`53.8 GB/s` PCIe Gen5 H2D** in parallel (`104+ GB/s` eff.) | `76.5 GB/s` DDR5 + `53.8 GB/s` PCIe Gen5 | Strictly VEX-encoded AVX2+FMA+F16C (0 EVEX/`SIGILL`); REAP-384 @ 15 GiB **`121.6 tok/s`** (`+20.8%`), @ 12 GiB **`98.3 tok/s`** (`+17.9%`), unpruned @ 15 GiB **`95.9 tok/s`** (`+7.3%`) |
| Lossless `M=8` tree (`MTP + PLD` & top-2 MTP) + 8-col `narrow_mma` (`m16n8k16`) + `L2::evict_first` `lm_head` (A32) | **`+45.1%` `code_r75`** (`tpr 2.10→3.68`); **`+39.1%` `json_r10`**; **`max_diff = 0.000000`** | Free `n=8` Tensor Core columns (`M=5..8` matches `M=4` latency) | Logical-depth `nth_set_bit8` DSA remapping preserves bitwise split/lane parity; `ScratchLayout = 472,646,656 B` (`0.440 GiB`, `+8 MiB`, 0 extra snapshot VRAM via `s2_off` past 240 KiB `moe_z_slots`) |
| Opt-in calibrated dynamic Top-K routing (`--dynamic-topk`, `--nvme-tail-threshold 0.25`, A33) | **`130.8 tok/s` JSON** (`+76.7%`, peak `148.5`), **`99.0 tok/s` `T=0.8` prose** (`+79.0%`) | Cuts NVMe reads **`-55% to -65%`** & unlocks A31 hybrid CPU on NVMe-free layers | Sharp quality phase transition: dropping Rank-0 (`min_rank=0`) breaks arithmetic (`19*24=476`), while protecting Rank-0 (`min_rank=1`, `k_min=4`, `max_drop=0.65`, ~83–85% mass kept) + free batch piggyback + exact mass renormalization passes all math/code/JSON/22K-needle gates |

### Updated single-RTX-5070 `--kv-ram-active` long-context performance (post-Round A30, `--ram-gb 7.5`)

| Configured context | Real prompt tokens | A27b (`5ae0346`) | A29 (`612bb0b`) | A30–A33 (`4e98434`) | Gain vs A29 | Decode / Min headroom |
|---:|---:|---:|---:|---:|---:|---|
| 262,144 | 217,468 | 4,930 tok/s | 4,598 tok/s | **`5,656 tok/s`** (`38.45 s`) | `+23.0%` | `36.95 tok/s` / `1.483 GiB VRAM`, `10.42 GiB RAM` |
| 524,288 | 328,768 | 4,339 tok/s | 4,868 tok/s | **`5,492 tok/s`** (`59.86 s`) | `+12.8%` | **`56.38 tok/s`** / `1.485 GiB VRAM`, `10.22 GiB RAM` |
| 1,048,576 | 542,968 | 2,579 tok/s | 2,787 tok/s | **`4,947 tok/s`** (`109.75 s`) | **`+77.5%`** | `42.47 tok/s` / `1.481 GiB VRAM`, `9.26 GiB RAM` |
| **1,048,576** | **1,028,068** | — | — | **`4,128 tok/s`** (`249.04 s`) | **true 1M** | **`48.84 tok/s`** / **`1.481 GiB VRAM`, `9.12 GiB RAM`** |
