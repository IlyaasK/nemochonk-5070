# Multi-Model & Multi-Backend Modular Architecture

Resin-inspired (`ekzhang/resin`) modular architecture supporting **6 frontier model families** and **multiple weight quantization backends** across two native Rust backends:
1. **Desktop RTX 5070 12 GB (`sm_120a`, 48 SMs, 612.7 GB/s GDDR7, 572.4 TF NVFP4, PCIe Gen5 x16 53.8 GB/s) + Core Ultra 9 285 + 32 GB DDR5 + PM9F1 NVMe** (`nemochonk`, 31 AOT cubins, 514 kernels, `BAD_SPILLS=0`, `FAST_MATH_COUNT=0`, `EVEX_COUNT=0`, 0% NemoChonk-Nano regression).
2. **Apple M1 Pro 32 GB Omarchy Linux (`G13S C0`, Mesa Honeykrisp Vulkan `VK_KHR_cooperative_matrix`, ~178 GB/s real unified DRAM + Dual-AMX)** (`crates/vk_agx` + `crates/amx_m1`, 56/56 audit + 40/40 live Inkling-2 pipelines `0:0 spills:fills`, `0 scratch`).

---

## 1. Design Principles (Adopted from `ekzhang/resin`)

1. **Share infrastructure, never build a generic Transformer/Attention/MoE inheritance tower:**
   - Every model family lives flat and self-contained behind one coarse-grained `ModelRunner` trait (called once per request — **zero dynamic dispatch inside layer or token loops**).
2. **Orthogonal separation of Model Architecture × Weight Quant Backend:**
   - Architecture crates (`engine`, `muse_glimmer`, `ternary_bonsai`, `inkling2`, `qwen4`, `nemotron35`, and M1 `vk_agx::models::*`) own exact layer math and speculation.
   - Kernel & quant backends (`nvfp4_sm120`, `absvq`, `ternary_sm120`, `quant_lowbit::{lamq,exl3}`, and M1 `vk_agx` SPIR-V + `amx_m1` Dual-AMX) stay cleanly separated and zero-spill.
3. **Unified fungible slab cache & hard desktop safety floors:**
   - `crates/runtime::CachePool` (`#![forbid(unsafe_code)]`) unifies full KV, sliding-window KV, draft KV, and recurrent states.
   - `crates/cuda` enforces `free VRAM >= 1 GiB` and `MemAvailable >= 4 GiB` on every allocation (including demand-faulted `cuMemHostAlloc` pinned arenas on 32 GB hosts).
4. **Speculation is runner-local with lossless Shared-Gumbel coupling:**
   - `SpecTree` + `PLD` (NemoChonk), CUDA-graphed `DFlash2` `K=15` (Muse-Glimmer), `MTP` `K=3` (Ternary-Bonsai), 3-layer `DSpark` (Inkling-2-Mini), 1-layer `IndexShare` `MTP` (Qwen4), and `LiLiCorr` DFlash `K=3` / recursive `MTP` (Nemotron-3.5) all live inside their model runner and emit plain token streams to `crates/server`.

---

## 2. Workspace Crate Boundaries

| Crate | Role | Shared Across |
|---|---|---|
| `crates/cuda` | Raw `libcuda.so.1` FFI, priority streams, CUDA graphs, 2D TMA, PDL (`launch_ex`), 1 GiB/4 GiB safety floors | All 6 RTX 5070 models |
| `crates/model` | Multi-shard safetensors & GGUF, `detect_model_family`, SHA-256, AbsVQ codecs, `.nchk` + 0-pad `pack_v2` `.rpk` | All 6 RTX 5070 models |
| `crates/tokenizer` | `Tokenizer`, `OutputParser`, `SpecialAction` traits; Tekken v15 + pure-Rust HF BPE (`o200k`/`Qwen`/`Nemotron`/`Inkling2`) + Muse/Bonsai renderers | All 6 RTX 5070 models |
| `crates/kernels` | Parallel AOT `sm_120a` cubins (`BAD_SPILLS=0`): `GpuContext`, `SampleKernels`, `nvfp4_sm120`, `attn_sm120`, `recurrent_sm120`, plus NemoChonk cubins | All 6 RTX 5070 models |
| `crates/quant_lowbit` | `LAMQ` (`mt19937_signs`, RTR/FHT) + `EXL3` (`exl3_ngram_trellis`) with 12 `sm_120a` kernels (`STACK:0`) | Low-bit checkpoints |
| `crates/store` | 3-tier VRAM + pinned DDR5 + `io_uring` `O_DIRECT` NVMe + strictly VEX AVX2+FMA+F16C hybrid CPU NVFP4 lane (`EVEX_COUNT=0`) | Offloaded MoE / dense models |
| `crates/runtime` | `ModelRunner`, `#![forbid(unsafe_code)]` `CachePool`, `SharedGumbel`, `SuffixDrafter` (PLD), `DecodeGraphs`, `Profiler`, `InferenceAffinity` | All 6 RTX 5070 models |
| `crates/server` | Pure-Rust OpenAI (`/v1/chat/completions`) + Anthropic (`/v1/messages`) HTTP/SSE server over `&dyn Tokenizer` + `ModelRunner` | All 6 RTX 5070 models |
| `crates/engine` | NemoChonk-Nano (`Siphon-5090` V1/V3) specialized runner (0% regression) | NemoChonk-Nano |
| `crates/models/*` | Flat, self-contained runners: `muse_glimmer`, `ternary_bonsai`, `inkling2`, `qwen4`, `nemotron35` | 1 crate per model |
| `crates/vk_agx` & `crates/amx_m1` | Standalone Apple M1 Pro Omarchy Linux Vulkan Honeykrisp CoopMat + zero-copy strided Dual-AMX engine + `chat`/`serve` | M1 Pro (`Inkling-2-LAMQ`, `Ternary-Bonsai`) |

---

## 3. RTX 5070 (`9.5 GiB` Usable VRAM + 32 GB DDR5 + NVMe) Placement & Verified Throughput

| Model | Primary Checkpoint | Placement Matrix (32 GB Host) | Speculator & Key Kernel Angle | Verified RTX 5070 Numbers |
|---|---|---|---|---|
| **NemoChonk-Nano 95B-A7B** | `Siphon-5090 V3` & `V1` | `4.04 GiB` dense + hot MoE in VRAM; `7.5–15 GiB` pinned DDR5; cold `.nchk` on NVMe | 3-stage 2D TMA, 4-split FP8 QMMA MQA, `96×256` WY GDP, 2-level 1M indexer, bounded `M<=8` `DecodeGraphs` + MTP/PLD | **`8,310 tok/s`** 87K prefill · **`5,210 tok/s`** 1M ctx · **`88.04 tok/s`** V3 `--mtp` (`V1_BIT_EXACT=True`, `#91`) |
| **Muse-Glimmer-1.5 30B** | `NVFP4` + `DFlash2` | `1.74 GiB` DFlash2 + `lm_head` + 22 layers + 2L stage in VRAM; 30 layers in pinned DDR5 (`0` NVMe) | CUDA-graphed PDL **DFlash2 `K=15`** (`5.07–5.37 ms/call`) + `OMMA.SF` prefill + in-layer VEX AVX2 CPU F-split (`cpu_f_split=4096`) | **`3,072.9 tok/s`** `8K` / **`2,258.4`** `64K` · **`45.14–59.07 tok/s`** math (`7.00×`), **`28.14`** code (`4.40×`, `#64`) |
| **Ternary-Bonsai-2.5 27B** | `PTQ1_0` + `PQ2` + `MTP` GGUF | 100% resident in VRAM (`~9.3 GiB`, `0` PCIe, `0` NVMe; `1.18 GiB` free VRAM) | Native `sm_120a` `OMMA.SF` ternary GEMM + `483.4 GB/s` GEMV + **MTP `K=3`** (`M=4` verify `14.42 ms` == `M=1` `15.19 ms`) | **`4,492.3 tok/s`** `pp512` / **`2,149.6`** `pp8192` · **`77.69`** raw / **`156.96–206.14 tok/s`** MTP `K=3` (`#70`) |
| **Inkling-2-Mini 26.4B** | Native NVFP4/MXFP8 + `DSpark` / `LAMQ-8.9GB` | Native: dense + 9/12 looped core + 3L DSpark in VRAM, outer layers in DDR5 (`0` NVMe). `LAMQ-8.9GB`: **100% VRAM** (`0` PCIe) | Looped `6 + 12×3 + 6 = 48` visit schedule + 3L **DSpark `K=3`** (`7/7` oracle exact) + `quant_lowbit` LAMQ RTR/FHT | Native: **`437.39`** `pp512`, **`29.7 raw / 48.43–51.69`** DSpark. LAMQ: **`178.20`** `pp512`, **`33.61`** raw (`#81`) |
| **Qwen4-35B-A3B** | `nvidia/Qwen4-35B-A3B-NVFP4` | Dense + **native FP4-KV** (`0.703 GiB` @ 128K) + `2,470` hot MoE in VRAM; `7,770` cold MoE in pinned DDR5 (`disk_e=0`); `19.07 GiB` FP8 PLE via L0-hidden `O_DIRECT` | 30 sigmoid-GDN + 10 QSA FP4-E4M3-blk16 KV + 4-stream HC + wave-deduped `STAGE=32` PCIe MoE (`PREFILL=128`) + 1L `IndexShare` MTP | **`310.39 tok/s`** `pp512` / **`341.84`** `pp2048` · **`37.16 tok/s`** `tg64` raw (`45.4–55.1` code/math, `36.11` verify MTP, `#91`) |
| **Nemotron-3.5-Super 120B** | `nvidia/...-120B-A12B-NVFP4` + `LiLiCorr` | Dense + `1.32 GB` LiLiCorr + FP8 KV + Mamba-2 + 44 hot MoE in VRAM; `2,427` experts (`~7 GiB`) pinned DDR5 (`MemAvail >= 12 GiB`); 60G 0-pad `.rpk` (`756×4K`) on NVMe | 88L `MEMEMEM*` + `PREFILL=512` + 65% GPU PCIe Gen5 / 35% 20T VEX-AVX2 CPU F-split + `io_uring` `O_DIRECT` + **LiLiCorr `K=3`** (7/7 oracle exact) + `--dynamic-topk` | **`40.06`** (`41.15` dyn) `pp512` · **`3.63 raw / 3.76`** LiLiCorr (`4.22 / 4.46` `--dynamic-topk`, `cos=0.999989`, `#91`) |

---

## 4. Apple M1 Pro 32 GB (Omarchy Linux) Backend (`crates/vk_agx` + `crates/amx_m1`)

| Model | Execution Architecture | Verified M1 Pro Numbers (`#83`, `#89`) |
|---|---|---|
| **Inkling-2-Mini-LAMQ-8.9GB** | 100% unified-memory Vulkan Honeykrisp (`VK_KHR_cooperative_matrix`, `simd_matrix_fmadd32`), fused `inkling2_moe_mid_fused` (`71 GPRs`, -96 dispatches/tok), 4-WG/core `lamq_moe_nvfp4_tiled_cm` (`81 GPRs`), `COMPUTE_SHADER` global BDA barrier, 3L DSpark | **`126.2 tok/s`** `pp512` · **`87.3`** `pp128` · **`112.8`** `T=256` · **`17.49`** GPU / **`17.28`** wall `T=1` · **`16.82`** `tg64` wall (`17.07` GPU, `3.45×` vs v0) · `200K Head` `3.05 ms / 72.4 GB/s` |
| **Ternary-Bonsai-2.5-27B** | Vulkan Honeykrisp CoopMat + **Zero-Copy Strided Dual-AMX** (`crates/amx_m1`, `4.66 TFLOPS` 64×FFN = `94.5%` GPU ceiling, `1.47×` vs GPU-only) + `PQ2` + `Q4p` MTP `K=3` | **`78.6 tok/s`** `pp512` (`1.38×` vs GPU-only `57.0`) · **`15.54–15.62 tok/s`** `tg64` raw (`157.6 GB/s` = `88.5%` real DRAM) · **`20.12 tok/s`** MTP `K=3` (`48/48` bit-exact) |

Both M1 Pro models ship with auto-detecting `vk_agx chat` and zero-dep OpenAI HTTP/SSE `vk_agx serve` (`/health`, `/v1/models`, `/v1/chat/completions` non-stream & SSE `stream: true` + `data: [DONE]`), independently live-verified PASS (`#83`, `#89`).
