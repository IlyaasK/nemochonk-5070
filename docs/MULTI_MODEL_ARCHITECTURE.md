# Multi-Model & Multi-Backend Modular Architecture

Resin-inspired (`ekzhang/resin`) modular architecture supporting **6 frontier LLM families + 1 ASR family** and **multiple weight quantization backends** (NVFP4, AbsVQ, EXL3, LAMQ, direct ternary, lossless `.bark` Levels2) across two native Rust backends:
1. **Desktop RTX 5070 12 GB (`sm_120a`, 48 SMs, `642.7 GB/s` practical / `672 GB/s` nominal GDDR7, `572.4 TF` NVFP4, PCIe Gen5 x16 `53.8 GB/s`) + Core Ultra 9 285 + 32 GB DDR5 + PM9F1 NVMe** (`nemochonk`, 19 `.cu` sources / 35 built cubins in `target/release/build`, `BAD_SPILLS=0`, `FAST_MATH_COUNT=0`, `EVEX_COUNT=0`, 0% NemoChonk-Nano V1 regression).
2. **Apple M1 Pro 32 GB Omarchy Linux (`G13S C0`, Mesa Honeykrisp Vulkan `VK_KHR_cooperative_matrix`, `4.93 TF` G13S MMA / `~9.0 TF` GPU+Dual-AMX, `~178 GB/s` real / `200 GB/s` nominal unified DRAM + Dual-AMX)** (`crates/vk_agx` + `crates/amx_m1`, 59 `.comp` shaders; 60/60 audit + 22/22 live Bonsai + 53/53 live Inkling-2 pipelines `0:0 spills:fills`, `0 scratch`).

---

## 1. Design Principles (Adopted from `ekzhang/resin`)

1. **Share infrastructure, never build a generic Transformer/Attention/MoE inheritance tower:**
   - Every model family lives flat and self-contained behind one coarse-grained `ModelRunner` trait (called once per request — **zero dynamic dispatch inside layer or token loops**).
2. **Orthogonal separation of Model Architecture × Weight Quant Backend:**
   - Architecture crates (`engine`, `muse_glimmer`, `ternary_bonsai`, `inkling2`, `qwen4`, `nemotron35`, `bark_asr`, and M1 `vk_agx::models::*`) own exact layer math and speculation.
   - Kernel & quant backends (`nvfp4_sm120`, `absvq`, `ternary_sm120`, `muse_mfu_sm120`, `puli_ternary_sm120`, `quant_lowbit::{lamq,exl3}`, `bark_sm120`, and M1 `vk_agx` SPIR-V + `amx_m1` Dual-AMX) stay cleanly separated and zero-spill.
3. **Unified fungible slab cache & hard desktop safety floors:**
   - `crates/runtime::CachePool` (`#![forbid(unsafe_code)]`) unifies full KV, sliding-window KV, draft KV, and recurrent states.
   - `crates/cuda` enforces `free VRAM >= 1 GiB` and `MemAvailable >= 4 GiB` on every allocation (including demand-faulted `cuMemHostAlloc` pinned arenas on 32 GB hosts).
4. **Speculation is runner-local with lossless Shared-Gumbel coupling:**
   - `SpecTree` + `PLD` (NemoChonk), CUDA-graphed `DFlash2` `K=15` (Muse-Glimmer-1.5 & Loyal-Puli-30B), `MTP` `K=4` (`K=3` coding, Ternary-Bonsai), 3-layer `DSpark` (Inkling-2-Mini), 1-layer `IndexShare` `MTP` (Qwen4 NVFP4), and `LiLiCorr` DFlash `K=3` / recursive `MTP` (Nemotron-3.5) all live inside their model runner and emit plain token streams to `crates/server`.

---

## 2. Workspace Crate Boundaries

| Crate | Role | Shared Across |
|---|---|---|
| `crates/cuda` | Raw `libcuda.so.1` FFI, priority streams, CUDA graphs, 2D TMA, PDL (`launch_ex`), 1 GiB/4 GiB safety floors | All RTX 5070 models |
| `crates/model` | Multi-shard safetensors & GGUF, `detect_model_family`, SHA-256, AbsVQ codecs, `.nchk` + 0-pad `pack_v2` `.rpk` | All RTX 5070 LLMs |
| `crates/tokenizer` | `Tokenizer`, `OutputParser`, `SpecialAction` traits; Tekken v15 + pure-Rust HF BPE (`o200k`/`Qwen`/`Nemotron`/`Inkling2`) + Muse/Bonsai renderers | All RTX 5070 LLMs |
| `crates/kernels` | Parallel AOT `sm_120a` cubins (`BAD_SPILLS=0`): `GpuContext`, `SampleKernels`, `nvfp4_sm120`, `attn_sm120`, `recurrent_sm120`, plus NemoChonk cubins | All RTX 5070 LLMs |
| `crates/quant_lowbit` | `LAMQ` (`mt19937_signs`, RTR/FHT) + `EXL3` (`exl3_ngram_trellis`) with 24 `sm_120a` kernels (`STACK:0`) | Low-bit checkpoints (`Inkling-2-LAMQ`, `Qwen4-EXL3`, `lamq_nano`) |
| `crates/store` | 3-tier VRAM + pinned DDR5 + `io_uring` `O_DIRECT` NVMe + strictly VEX AVX2+FMA+F16C hybrid CPU NVFP4 lane (`EVEX_COUNT=0`) | Offloaded MoE / dense models |
| `crates/runtime` | `ModelRunner`, `#![forbid(unsafe_code)]` `CachePool`, `SharedGumbel`, `SuffixDrafter` (PLD), `DecodeGraphs`, `Profiler`, `InferenceAffinity` | All RTX 5070 LLMs |
| `crates/server` | Pure-Rust OpenAI (`/v1/chat/completions`, `/v1/audio/transcriptions`) + Anthropic (`/v1/messages`) HTTP/SSE server over `AppBackend::{Llm, Audio}` | All RTX 5070 LLM & ASR models |
| `crates/engine` | NemoChonk-Nano (`Siphon-5090` V1/V3) specialized runner + `nano_mfu_sm120.cu` + `lamq_nano` CPU helper / bench (0% V1 regression) | NemoChonk-Nano, Mistral-5-Nano-LAMQ |
| `crates/models/*` | Flat, self-contained runners: `muse_glimmer` (+ `puli` / `Loyal-Puli-30B`), `ternary_bonsai`, `inkling2`, `qwen4` (+ `EXL3` & `Pack-of-Pups`), `nemotron35`, `bark_asr` (`Pro` & pure-Rust `.bark` `Plus`) | 1 crate per model family |
| `crates/vk_agx` & `crates/amx_m1` | Standalone Apple M1 Pro Omarchy Linux Vulkan Honeykrisp CoopMat + zero-copy strided Dual-AMX engine + `chat`/`serve` | M1 Pro (`Inkling-2-LAMQ`, `Ternary-Bonsai`) |

---

## 3. RTX 5070 (`9.5 GiB` Usable VRAM + 32 GB DDR5 + NVMe) Placement & Verified Throughput

*All numbers below are independently verified (`#126`, `#129`, `#135`, `#143`, `#167`, `#177`, `#180`, `#183`, `#186`), 100%-synced wall-clock, `BAD_SPILLS=0`, `EVEX_COUNT=0`, and `compute-sanitizer --tool memcheck` `0 errors`.*

| Model | Primary Checkpoint | Placement Matrix (32 GB Host) | Speculator & Key Kernel Angle | Verified RTX 5070 Numbers |
|---|---|---|---|---|
| **NemoChonk-Nano 95B-A7B** | `Siphon-5090 V3` & `V1` | `4.04 GiB` dense + hot MoE in VRAM; `7.5–15 GiB` pinned DDR5; cold `.nchk` on NVMe | 3-stage 2D TMA, 4-split FP8 QMMA MQA, `96×256` WY GDP, 2-level 1M indexer (`transient_h_rot_reserved` prevents `score_tile`/`moe_h_rot` DMA overlap), bounded `M<=8` `DecodeGraphs` + MTP/PLD | **`8,996–9,053 tok/s`** `86K` · **`5,949–5,986 tok/s`** `1M` needle (`+14.2–14.9%`, `44.17–44.91` dec, vault `"82647"` 2/2 pass) · **`76.04 tok/s`** `--ram-gb auto` (`95.96` p2, V1 bit-exact, `#177`) |
| **Mistral-5-Nano-LAMQ-24GB** | Pure-CPU LAMQ + `lamq_nano_bench` | `lamq_nano` helpers over `quant_lowbit::lamq` (0 GPU regression surface) | 4-rate LAMQ kernel validation | **`cos=0.999999–1.000000`** (4/4 rates) · `M=1` **`230.7 us/layer`** (`60.1 GB/s`), `M=4` **`253.9 us/layer`** (`#167`/`#177`) |
| **Nemotron-3.5-Super 120B** | `nvidia/...-120B-A12B-NVFP4` + `LiLiCorr` | Dense + `1.32 GB` LiLiCorr + FP8 KV + Mamba-2 + hot MoE in VRAM; pinned DDR5; 60G 0-pad `.rpk` on NVMe | 88L `MEMEMEM*` + super-chunk prefill + GPU PCIe Gen5 / VEX-AVX2 CPU F-split + `io_uring` `O_DIRECT` + **LiLiCorr `K=3`** + `--dynamic-topk` | **`97.3–104.6`** `pp512` · **`414.9`** `pp4k` · **`697.5`** `pp8k` · **`2,055.3 tok/s`** `pp32k` (`49.9x`) · **`2.78–3.14` raw / `3.60–4.16`** spec (`dyn 3.39 / 4.05`, math `4.11–5.12`, `verify p2 5.27`, `#167`/`#177`) |
| **Ternary-Bonsai-2.5 27B** | `PTQ1_0` + `PQ2` + `MTP` GGUF | 100% resident in VRAM (`~9.3 GiB`, `0` PCIe, `0` NVMe; `1.21–1.47 GiB` free VRAM) | Persistent `sm_120a` `OMMA.SF` TMA ternary GEMM (`380.6 TF` = `66.1%` FFN MFU) + `564.5 GB/s` GEMV + **MTP `K=4`** (`K=3` coding); synced `prefill_tokens()` (`#129`) | **`5,502`** (`512@512`) · **`5,810 tok/s`** (`1024@512`; `6,313` trunk) · **`5,527`** (`1024@4096`) · **`90.72–90.87`** raw (`87.8%` GDDR7) / **`192.44`** coding / **`227.8–277.4 tok/s`** MTP (`#126`) |
| **Muse-Glimmer-1.5 30B** | `NVFP4` + `DFlash2` | `1.74 GiB` DFlash2 + `lm_head` + 22 layers + 2L stage in VRAM; 30 layers in pinned DDR5 (`0` NVMe) | 5-stage TMA `OMMA.SF` fused `gate_up+SwiGLU+A4` (`433.5 TF` = `75.7%` FFN MFU), 2-stage `cp.async.ca` `QMMA.SF` FP8 FA2, zero-copy CPU F-split (`f_cpu=6144`), CUDA-graphed **DFlash2 `K=15`** | **`6,599.5 tok/s`** `8K` (`69.2%` e2e `572.4 TF` MFU) / **`5,051.7`** `64K` · **`6.82–6.84`** raw / **`25.92–49.44 tok/s`** bit-exact DFlash2 (`#135`) |
| **LoyalAI/Loyal-Puli-30B** | Direct ternary (`pack.json` + `.st`) + `DFlash2` | **100% VRAM**: `6.480 GB` Puli + `1.74 GiB` DFlash2 (`VRAM=52/52`; `1.119 GiB` free @ `16K+df`, `2.725 GiB` @ `64K df=false`) | `puli_ternary_sm120.cubin` (46 kernels, `STACK:0`), auto-detected via `is_loyal_puli_dir`; BF16 KV (`832 MiB` @ 64K — FP8 KV needed for `64K+df`) | **`4,240.3`** `pp512` · **`5,228.3 tok/s`** `pp8k` · **`3,391.6`** `pp64k` (`df=false`) · **`53.10–53.16`** raw (`7.8x` NVFP4 Muse) / **`85.96–200.02 tok/s`** DFlash2 (`#183`) |
| **Qwen4-35B-A3B** (3 quants) | `NVFP4` / `EXL3-v3-12GB` / `Pack-of-Pups` | NVFP4: dense + FP4-KV + hot MoE VRAM, cold MoE DDR5, `O_DIRECT` FP8 PLE. EXL3: `mul1` dense + 2-bpw MoE mostly VRAM. **Pack-of-Pups**: `7,665–7,739` VRAM / `2,501–2,575` RAM ternary MoE + ternary PLE | Auto-detected via `Qwen4WeightsFormat::detect` (`pack.json` → `PackOfPups`; `quant_method=exl3` → `Exl3`; else `NativeNvfp4`). `qwen4_sm120.cubin` (49 kernels, `STACK:0`), zero-unpack direct ternary + FWHT-512 on Pack-of-Pups | **NVFP4**: `pp2048` **`3,899–3,907`**, `tg64` **`52.7–53.4` raw / `62.4–63.2` (`rust 92.5`)**. **EXL3**: `pp2048` **`3,058–3,074`**, `tg64` **`63.1–65.3` (`math 81.5`)**. **Pack-of-Pups**: warm `pp2048` **`6,816.5`** / `pp4096` **`6,118.1`**, `tg64` **`82.8–100.2` raw** (`lm_head 621.7 GB/s = 96.7%` GDDR7, `math 106.9–125.7`, `#143`/`#180`) |
| **Inkling-2-Mini 26.4B** | Native NVFP4/MXFP8 + `DSpark` / `LAMQ-8.9GB` | Native: dense + 9/12 core + 3L DSpark in VRAM, outer layers in DDR5. `LAMQ-8.9GB`: **100% VRAM** (`12/12` core, `0` PCIe) | Looped `6 + 12×3 + 6 = 48` visit schedule + 3L **DSpark** + `quant_lowbit` LAMQ RTR/FHT (`inkling2_sm120.cubin` 51 kernels, `lowbit_sm120.cubin` 24 kernels, `STACK:0`) | **Native**: `pp512` **`1,608.0`** / `pp4096` **`3,037.8`**, `tg64` **`29.9–30.2` raw / `43.65–48.77`** DSpark. **LAMQ**: `pp512` **`867.4`** / `pp4096` **`844.2`**, `tg64` **`47.5–49.0` raw** (`#143`) |
| **Underdog-Bark-3.0** (`Pro` & `Plus`) | `SafetensorsPro` (`BF16`/`MXFP8`) & `BarkLevelsPlus` (pure-Rust `.bark` `Levels2`/`MXFP8`) | **100% VRAM**: `367.50 MB` (`Plus Native`), `681.29 MB` (`MXFP8`), `1,254.11 MB` (`Pro BF16`) | `bark_sm120.cubin` (28 kernels, `STACK:0`), `QMMA.SF`+INT8 MXFP8 encoder, CUDA-graphed `10s/30s/60s` + `B=32`, pure-Rust `.bark` `dlopen("liblzma.so.5")` + 24-bit stack rANS; `nemochonk transcribe` + `POST /v1/audio/transcriptions` | **Pro MXFP8**: **`7.34 ms` (`1,363x RT`)** 10s, **`24.11 ms` (`2,489x`)** 60s, **`99.1 ms` (`3,229x`, `80.0 TF`)** `B=32`. **Pro BF16**: **`11.11 ms` (`900x`)** / **`1,805x`** `B=32`. **Plus Native**: **`14.02 ms` (`713x`)** / **`1,653x`** `B=32` (`cos=0.999890`, exact `48/48`, `#186`) |

*Disclosed open gaps from independent verification:*
- **`Loyal-Puli-30B`**: `M=1` (`DP4A-G8` + FP32 `lm_head` GEMV) vs `M=2..63` (`IMMA-G8 sk4` + BF16 MMA `lm_head`) can flip near-ties run-to-run (`math_17x29` `exact=false @53`, `tool_call` `exact=false @20` valid call); `ctx=65536 + df=true` hits the 1 GiB `VramFloor` by `7.3 MiB` (BF16 KV = `832 MiB`); `verify-prefill` self-compares W4A4 vs W4A4 (real parity is the CPU FP32 oracle).
- **`Nemotron-3.5-Super`**: One `nemotron35_parity_bench` run reported `MemAvail=2.000 GiB` post-bench while others stayed `4.54–6.91 GiB`.
- **`NemoChonk-Nano` CLI**: `nemochonk chat --prompt-file` hung waiting on TTY (`wait_woken`); use `nemochonk verify --prompt-file` for non-interactive runs.
- **`Underdog-Bark-3.0-Plus MXFP8`**: `49/48` tokens on the truncated 10s clip (1 trailing `.`); `Pro Native`, `Pro MXFP8`, and `Plus Native` are exact `48/48`.

---

## 4. Apple M1 Pro 32 GB (Omarchy Linux) Backend (`crates/vk_agx` + `crates/amx_m1`)

| Model | Execution Architecture | Verified M1 Pro Numbers (`#122`) |
|---|---|---|
| **Ternary-Bonsai-2.5-27B** | Vulkan Honeykrisp CoopMat + **Zero-Copy Strided Dual-AMX** (`crates/amx_m1`, `64×FFN T=512 = 6.12 TF`, `1.93×` vs GPU-only `3.17 TF`) + `PQ2` + `Q4p` MTP `K=3` | **`117.1 tok/s`** `pp512` (`~6.3 TF` e2e = **`128%` of `4.93 TF` GPU peak**, `1.92×` vs `60.9` GPU-only) · **`16.99` wall / `17.08` GPU** `tg64` raw (`120.6 GB/s`; FFN `157.1 GB/s`, LM head `148.5 GB/s`) · **`27.77 tok/s`** MTP `K=3` (`1.64×`, `48/48` bit-exact math; `22.10` code `1.32×`) |
| **Inkling-2-Mini-LAMQ-8.9GB** | 100% unified-memory Vulkan Honeykrisp (`VK_KHR_cooperative_matrix`, `simd_matrix_fmadd32`), fused `inkling2_moe_mid_fused`, 4-WG/core `lamq_moe_nvfp4_tiled_cm`, `lamq_rht_p72_f16`, `COMPUTE_SHADER` global BDA barrier, 3L DSpark | **`99.4 tok/s`** `pp128` · **`142.9 tok/s`** `pp512` · **`18.27` wall / `18.37` GPU** `tg64` raw (`18.79 tok/s` `prof` steady-state; `T=8 verify` `23.5 tok/s`; `200K Head` `87.5 GB/s`) · `0.00e0` determinism, `T=65 cos=0.999995`, DSpark `32/32` & `16/16` bit-exact |

Both M1 Pro models ship with auto-detecting `vk_agx chat` and zero-dep OpenAI HTTP/SSE `vk_agx serve` (`/health`, `/v1/models`, `/v1/chat/completions` non-stream & SSE `stream: true` + `data: [DONE]`). All `59` `.comp` shaders pass `0:0 spills:fills`, `0 scratch` (`60/60` `audit-shaders`, `22/22` live Bonsai, `53/53` live Inkling-2), with `0` Clippy warnings and `9/9` tests passing on both `x86_64` (`EVEX_COUNT=0`) and `aarch64`.
