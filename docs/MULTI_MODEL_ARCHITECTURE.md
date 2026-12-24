# Multi-Model & Multi-Backend Modular Architecture

Resin-inspired (`ekzhang/resin`) modular architecture supporting **5 frontier LLM families + 1 ASR family** (**VRAM-resident and VRAM+RAM models only**, plus flagship **NemoChonk-Nano**) and **multiple weight quantization backends** (NVFP4, AbsVQ, EXL3, LAMQ, direct ternary, lossless `.bark` Levels2) across two native Rust backends:
1. **Desktop RTX 5070 12 GB (`GB205`, `sm_120a`, 48 SMs, 48 MiB L2, `642.7 GB/s` GDDR7 / `637.0 GB/s` `ld16+evict_first`, `557.0 TF` `OMMA.SF` / `574.3 TF` pure TMA peak, `281.2 TF` `QMMA.SF`, `284.0 TOPS` `IMMA`, `141.4–144.0 TF` `HMMA`, `76.5 GB/s` shared DDR5+PCIe, `53.8 GB/s` PCIe Gen5 x16 H2D) + Core Ultra 9 285 + 32 GB DDR5 + PM9F1 NVMe** (`nemochonk`, 18 `.cu` sources / 34 active cubins, `BAD_SPILLS=0`, `FAST_MATH_COUNT=0`, `EVEX_COUNT=0`, 0% NemoChonk-Nano V1 regression).
2. **Apple M1 Pro 32 GB Omarchy Linux (`G13S C0`, Mesa Honeykrisp Vulkan `VK_KHR_cooperative_matrix`, `4.93 TF` G13S MMA / `~9.0 TF` GPU+Dual-AMX, `~178 GB/s` real / `200 GB/s` nominal unified DRAM + Dual-AMX)** (`crates/vk_agx` + `crates/amx_m1`, 59 `.comp` shaders; 60/60 audit + 22/22 live Bonsai + 53/53 live Inkling-2 pipelines `0:0 spills:fills`, `0 scratch`).

---

## 1. Design Principles (Adopted from `ekzhang/resin`)

1. **Share infrastructure, never build a generic Transformer/Attention/MoE inheritance tower:**
   - Every model family lives flat and self-contained behind one coarse-grained `ModelRunner` trait (called once per request — **zero dynamic dispatch inside layer or token loops**).
2. **Orthogonal separation of Model Architecture × Weight Quant Backend:**
   - Architecture crates (`engine`, `muse_glimmer`, `ternary_bonsai`, `inkling2`, `qwen4`, `bark_asr`, and M1 `vk_agx::models::*`) own exact layer math and speculation.
   - Kernel & quant backends (`nvfp4_sm120`, `absvq`, `ternary_sm120`, `muse_mfu_sm120`, `puli_ternary_sm120`, `quant_lowbit::{lamq,exl3}`, `bark_sm120`, and M1 `vk_agx` SPIR-V + `amx_m1` Dual-AMX) stay cleanly separated and zero-spill.
3. **Unified fungible slab cache & hard desktop safety floors:**
   - `crates/runtime::CachePool` (`#![forbid(unsafe_code)]`) unifies full KV, sliding-window KV, draft KV, and recurrent states.
   - `crates/cuda` enforces `free VRAM >= 1 GiB` and `MemAvailable >= 4 GiB` on every allocation (including demand-faulted `cuMemHostAlloc` pinned arenas on 32 GB hosts).
4. **Speculation is runner-local with lossless Shared-Gumbel coupling:**
   - `SpecTree` + `PLD` (NemoChonk), CUDA-graphed `DFlash2` `K=15` (Muse-Glimmer-1.5 & Loyal-Puli-30B), `MTP` `K=4` (`K=3` coding, Ternary-Bonsai), 3-layer `DSpark` (Inkling-2-Mini), and 1-layer `IndexShare` `MTP` (Qwen4 NVFP4) all live inside their model runner and emit plain token streams to `crates/server`.

---

## 2. Workspace Crate Boundaries

| Crate | Role | Shared Across |
|---|---|---|
| `crates/cuda` | Raw `libcuda.so.1` FFI, priority streams, CUDA graphs, 2D TMA, PDL (`launch_ex`), 1 GiB/4 GiB safety floors | All RTX 5070 models |
| `crates/model` | Multi-shard safetensors & GGUF, `detect_model_family`, SHA-256, AbsVQ codecs, `.nchk` + 0-pad `pack_v2` `.rpk` | All RTX 5070 LLMs |
| `crates/tokenizer` | `Tokenizer`, `OutputParser`, `SpecialAction` traits; Tekken v15 + pure-Rust HF BPE (`o200k`/`Qwen`/`Inkling2`) + Muse/Bonsai renderers | All RTX 5070 LLMs |
| `crates/kernels` | Parallel AOT `sm_120a` cubins (`BAD_SPILLS=0`): `GpuContext`, `SampleKernels`, `nvfp4_sm120`, `attn_sm120`, `recurrent_sm120`, plus NemoChonk cubins | All RTX 5070 LLMs |
| `crates/quant_lowbit` | `LAMQ` (`mt19937_signs`, RTR/FHT) + `EXL3` (`exl3_ngram_trellis`) with 33 `sm_120a` kernels (`STACK:0`, `OVER_64KB=[]`) | Low-bit checkpoints (`Inkling-2-LAMQ`, `Qwen4-EXL3`, `lamq_nano`) |
| `crates/store` | 3-tier VRAM + pinned DDR5 + `io_uring` `O_DIRECT` NVMe + strictly VEX AVX2+FMA+F16C hybrid CPU NVFP4 lane (`EVEX_COUNT=0`) | Offloaded MoE / dense models |
| `crates/runtime` | `ModelRunner`, `#![forbid(unsafe_code)]` `CachePool`, `SharedGumbel`, `SuffixDrafter` (PLD), `DecodeGraphs`, `Profiler`, `InferenceAffinity` | All RTX 5070 LLMs |
| `crates/server` | Pure-Rust OpenAI (`/v1/chat/completions`, `/v1/audio/transcriptions`) + Anthropic (`/v1/messages`) HTTP/SSE server over `AppBackend::{Llm, Audio}` | All RTX 5070 LLM & ASR models |
| `crates/engine` | NemoChonk-Nano (`Siphon-5090` V1/V3) specialized runner + `nano_mfu_sm120.cu` + `lamq_nano` CPU helper / bench (0% V1 regression) | NemoChonk-Nano, Mistral-5-Nano-LAMQ |
| `crates/models/*` | Flat, self-contained runners: `muse_glimmer` (+ `puli` / `Loyal-Puli-30B`), `ternary_bonsai`, `inkling2`, `qwen4` (+ `EXL3` & `Pack-of-Pups`), `bark_asr` (`Pro` & pure-Rust `.bark` `Plus`) | 1 crate per model family |
| `crates/vk_agx` & `crates/amx_m1` | Standalone Apple M1 Pro Omarchy Linux Vulkan Honeykrisp CoopMat + zero-copy strided Dual-AMX engine + `chat`/`serve` | M1 Pro (`Inkling-2-LAMQ`, `Ternary-Bonsai`) |

---

## 3. RTX 5070 (`9.5 GiB` Usable VRAM + 32 GB DDR5 + NVMe) Placement & Verified Throughput

*All numbers below are independently verified (`#126`, `#129`, `#135`, `#143`, `#167`, `#177`, `#241`, `#245`, `#249`, `#253`, `#256`, `#266`), 100%-synced wall-clock, `BAD_SPILLS=0`, `EVEX_COUNT=0`, and `compute-sanitizer` clean.*

| Model | Primary Checkpoint | Placement Matrix (32 GB Host) | Speculator & Key Kernel Angle | Verified RTX 5070 Numbers |
|---|---|---|---|---|
| **NemoChonk-Nano 95B-A7B** | `Siphon-5090 V3` & `V1` | `4.04 GiB` dense + hot MoE in VRAM; `7.5–15 GiB` pinned DDR5; cold `.nchk` on NVMe | 3-stage 2D TMA, 4-split FP8 QMMA MQA, `96×256` WY GDP, 2-level 1M indexer (`transient_h_rot_reserved` prevents `score_tile`/`moe_h_rot` DMA overlap), bounded `M<=8` `DecodeGraphs` + MTP/PLD | **`8,996–9,053 tok/s`** `86K` · **`5,949–5,986 tok/s`** `1M` needle (`+14.2–14.9%`, `44.17–44.91` dec, vault `"82647"` 2/2 pass) · **`76.04 tok/s`** `--ram-gb auto` (`95.96` p2, V1 bit-exact, `#177`) |
| **Mistral-5-Nano-LAMQ-24GB** | Pure-CPU LAMQ + `lamq_nano_bench` | `lamq_nano` helpers over `quant_lowbit::lamq` (0 GPU regression surface) | 4-rate LAMQ kernel validation | **`cos=0.999999–1.000000`** (4/4 rates) · `M=1` **`230.7 us/layer`** (`60.1 GB/s`), `M=4` **`253.9 us/layer`** (`#167`/`#177`) |
| **Ternary-Bonsai-2.5 27B** | `PTQ1_0` + `PQ2` + `MTP` GGUF | 100% resident in VRAM (`~9.3 GiB`, `0` PCIe, `0` NVMe; `1.20 GiB` free VRAM) | `ternary_sm120.cubin` (94 kernels, `STACK:0`), `par5_norm`, 4-warp `merge_gate`, `triple_qkv` (`92.4%` MBU), `tma_swiglu_fp8` (`gu 382.2 TF`, `dn 349.4 TF`), `cp.async.cg` Q4_0 **MTP `K=4`** | **`3,454–5,027 tok/s`** `pp512..8192` trunk+MTP (`M=1024@4096` **`306.2 TF`**) · **`93.22–93.28`** raw (**`560.3 GB/s = 87.2%`** GDDR7) · **`210.5`** `tg128 K=3` · **`263.5` math, `257.4` JSON, `282.0` Rust, `283.3` tool** (`exact=true`, `#256`) |
| **Muse-Glimmer-1.5 30B** | `NVFP4` + `DFlash2` | `1.74 GiB` DFlash2 + `lm_head` + 22 layers + 2L stage in VRAM; 30 layers in pinned DDR5 (`0` NVMe) | `muse_mfu_sm120.cubin` (**29 kernels**, `STACK:0`): 5-stage TMA `OMMA.SF` fused `gate_up+SwiGLU+A4` (`433.5 TF` = `75.7%` FFN MFU), FA4 `m32_tau0` (`LOG_SV + M=32 + LPT=1`, pow2 `ring_cap` fast path) `QMMA.SF` FP8 prefill, zero-copy CPU F-split (`f_cpu=6144`), CUDA-graphed **DFlash2 `K=15`** | **`6,701.2 tok/s`** `8K` (`70.2%` e2e `572.4 TF` MFU, `attn 167.2 -> 154.3 ms`) / **`5,230.8`** `64K` (`nodf`, `+3.97%` vs `5,031.3` `FA4_BASE=1`; `#266`) · **`6.82–6.84`** raw / **`25.92–49.44 tok/s`** bit-exact DFlash2 (`#135`; R2 verify `40.54`, `#241`) |
| **LoyalAI/Loyal-Puli-30B** | Direct ternary (`pack.json` + `.st`) + FP8 KV + `DFlash2` | **100% VRAM**: `6.480 GB` Puli + `1.74 GiB` DFlash2 + native FP8 KV (`1.063 GiB` free @ **`64K+df`**) | `puli_ternary_sm120.cubin` (107 kernels, `STACK:0`), unified 2T `OMMA.SF` + 4-warp split-K KV (`r8_kv_sk4`), `puli_nvfp4_tma_gemm` **`414.9 TF` (`74.5%` `OMMA557`)**, FA4 `m32_tau0` **`gqa_prefill_fp8` `148.3 TF` (`52.7%` `QMMA281`, `151.8 TF` full, `1.214×`)**, real BF16 ref `verify-prefill` (`5923t kl=0.00639`, `-41.7%` vs `FA4_BASE=1`) | **`4,140.3`** `pp512` · **`5,267.5`** `pp8k` (`+1.31%` vs `5,199.6`) · **`4,385.6`** `pp64k` (`nodf`, `+5.50%` / `-822 ms` vs `4,156.8`; R2 `df=true` `4,187.9`) · **`12/12 exact=true`**: **`145.4` math, `222.8` tool, `108.0` JSON, `127.1` python**, `raw=38.0` (`V4` alt **`71.0`**, `#241`/`#266`) |
| **Qwen4-35B-A3B** (3 quants) | `NVFP4` / `EXL3-v3-12GB` / `Pack-of-Pups` | NVFP4: dense + FP4-KV + hot MoE VRAM, cold MoE DDR5, `O_DIRECT` FP8 PLE. EXL3: `mul1` dense + 2-bpw MoE mostly VRAM. **Pack-of-Pups**: `7,973–8,047` VRAM / `2,193–2,267` RAM ternary MoE + **`4.113 GiB` RAM-mmap PLE** (`0` NVMe) | Auto-detected via `Qwen4WeightsFormat::detect`. `qwen4_sm120.cubin` (82 kernels, `STACK:0`, `OVER_64KB=[]`), `8×20` PCIe `promote`, `q8_gemm_imma_bm64`, split-QK `qsa_fp4_prefill_gqa4`, opt-in `PUPS_MOE_OMMA=1` | **NVFP4**: `pp2048` **`3,899–3,907`**, `tg64` **`52.7–53.4` / `62.4–63.2`**. **EXL3**: `pp2048` **`3,058–3,074`**, `tg64` **`63.1–65.3`**. **Pack-of-Pups**: `IMMA` `pp2048` **`8,088.8`** (`91.5 TF`), `pp4096` **`7,433.6`**, `tg64/128` **`119.8–122.7`** (`51.2%` MBU); `OMMA+BM64` **`9,964.6`** (`112.8 TF`), `pp4096` **`8,915.6`**, `tg128` **`121.0`**, `math 154.5` (`#143`/`#249`) |
| **Inkling-2-Mini 26.4B** | Native NVFP4/MXFP8 + `DSpark` / `LAMQ-8.9GB` | Native: dense + 9/12 core + 3L DSpark in VRAM, outer layers in DDR5. `LAMQ-8.9GB`: **100% VRAM** (`12/12` core, `0` PCIe, `1.08–1.14 GiB` free) | `inkling2_sm120.cubin` (56 kernels) + `lowbit_sm120.cubin` (33 kernels, `STACK:0`, `OVER_64KB=[]`), 1-`SHF.R` RTR decoder, `paley_72` bank-free RHT, `lm8` (`595.8 GB/s = 92.7%` GDDR7) | **Native**: `pp4096` **`3,090.9`** (`>99%` PCIe Gen5), `DSpark` **`48.2`** exact. **LAMQ**: `pp512` **`2,315.1`** (`2.69×`), `pp4096` **`2,341.4`** (`2.59×`), `tg64` **`60.8–62.4` raw** (`+27.7%`, `T=1 = 65.8`, `#253`) |
| **Underdog-Bark-3.0** (`Pro` & `Plus`) | `SafetensorsPro` (`BF16`/`MXFP8`) & `BarkLevelsPlus` (pure-Rust `.bark` `Levels2`/`MXFP8`) | **100% VRAM**: `388.73 MB` (`Plus Native`), `681.29 MB` (`MXFP8`), `1,254.11 MB` (`Pro BF16`) | `bark_sm120.cubin` (55 kernels, `STACK:0`), `BK=128` TMA warp-spec `QMMA.SF` (**`228.3 TF = 81.2%`**), `Levels2 FP16A` (**`105.0 TF = 74.3%`**), batched `i8_dp4a` TDT decoder | **Pro MXFP8**: **`4.034 ms` (`2,479×`)** 10s, **`17.84 ms` (`3,363×`)** 60s, **`56.22 ms` (`5,692×`, `7,100×` enc-RT)** `B=32`. **Plus Native**: **`6.363 ms` (`1,572×`)** / **`82.12 ms` (`3,897×`)**, `cos=0.999888`, exact `48/48` (`#245`) |

*Disclosed R2 trade-offs & remaining gaps from independent verification:*
- **`Ternary-Bonsai-2.5-27B`**: `synccheck --profile = 0 errors`; `synccheck --parity` hits pre-existing `RC=11` on both R1 and R2; `tg64 MTP K=4` shifted `225.6 -> 196.1 tok/s` (`exact=true`, acc `67.6% -> 53.8%` from FP8-prefill trajectory shift).
- **`Loyal-Puli-30B`**: Default unified 2T `OMMA.SF` trades raw `M=1` (`38.0` vs `V4` alt `71.0 tok/s`, `exact=false`) to guarantee `12/12 exact=true` greedy parity; FA4 `m32_tau0` (`29` kernels in `muse_mfu_sm120.cubin`, `STACK:0`, `memcheck+synccheck = 0 errors`) lifts isolated `muse_gqa_prefill_fp8_qmma` from `122.2` to **`148.3 TF` (`52.7%` `QMMA281`, `151.8 TF` full, `1.214×` @ `64K`)** and cuts `5923t` KL `-41.7%` (`0.01095 -> 0.00639`). Isolated `lpt=0` is `0.16–0.23%` faster than default `lpt=1` (`lpt=0,1,2` bit-identical); `FA4_TAU8=1` and `FA4_FMA_EXP2=1/2` stay opt-in (`TAU8` regresses `64K` full causal `-1.2%` / `Loyal-Puli` to `11/12 exact=true`; `FMA_EXP2` runs `0.945–0.958×` slower because `MUFU.EX2` is not the bottleneck).
- **`Underdog-Bark-3.0`**: `Pro MXFP8` has 1 word diff (`"imprint"->"inference"`, `mode=old` exact `48/48`); `Plus MXFP8` emits 1 trailing `.` (`49/48`); both Native configs (`Pro BF16`, lossless `Plus Levels2`) are exact `48/48` at `B=1, 8, 32`.
- **`LoyalAI/Pack-of-Pups`**: `PUPS_MOE_OMMA=1` stays opt-in (1-term scale, `m=512` KL `0.0274` vs exact default `IMMA` `0.0092`); decode `51.2%` GDDR7 (`~60%` combined GDDR7+PCIe roof vs `4.91 ms/tok` floor).
- **`Inkling-2-Mini-LAMQ-8.9GB`**: `dspark=false` (`mtp.safetensors` `607 MiB` exceeds the `1.0 GiB` VRAM floor at `ctx=8192`); decode e2e `20.1–20.7%` MBU bounded by `s_lut[4096]` SMEM lookups (`lm8` head already `92.7%` GDDR7); `memcheck --bench-only` passes `0 errors` at `ctx=4096` (`ctx=8192` tool overhead trips `VramFloor` by `1.77 MiB`).
- **`NemoChonk-Nano` CLI**: `nemochonk chat --prompt-file` hung waiting on TTY (`wait_woken`); use `nemochonk verify --prompt-file` for non-interactive runs.

---

## 4. Apple M1 Pro 32 GB (Omarchy Linux) Backend (`crates/vk_agx` + `crates/amx_m1`)

| Model | Execution Architecture | Verified M1 Pro Numbers (`#122`) |
|---|---|---|
| **Ternary-Bonsai-2.5-27B** | Vulkan Honeykrisp CoopMat + **Zero-Copy Strided Dual-AMX** (`crates/amx_m1`, `64×FFN T=512 = 6.12 TF`, `1.93×` vs GPU-only `3.17 TF`) + `PQ2` + `Q4p` MTP `K=3` | **`117.1 tok/s`** `pp512` (`~6.3 TF` e2e = **`128%` of `4.93 TF` GPU peak**, `1.92×` vs `60.9` GPU-only) · **`16.99` wall / `17.08` GPU** `tg64` raw (`120.6 GB/s`; FFN `157.1 GB/s`, LM head `148.5 GB/s`) · **`27.77 tok/s`** MTP `K=3` (`1.64×`, `48/48` bit-exact math; `22.10` code `1.32×`) |
| **Inkling-2-Mini-LAMQ-8.9GB** | 100% unified-memory Vulkan Honeykrisp (`VK_KHR_cooperative_matrix`, `simd_matrix_fmadd32`), fused `inkling2_moe_mid_fused`, 4-WG/core `lamq_moe_nvfp4_tiled_cm`, `lamq_rht_p72_f16`, `COMPUTE_SHADER` global BDA barrier, 3L DSpark | **`99.4 tok/s`** `pp128` · **`142.9 tok/s`** `pp512` · **`18.27` wall / `18.37` GPU** `tg64` raw (`18.79 tok/s` `prof` steady-state; `T=8 verify` `23.5 tok/s`; `200K Head` `87.5 GB/s`) · `0.00e0` determinism, `T=65 cos=0.999995`, DSpark `32/32` & `16/16` bit-exact |

Both M1 Pro models ship with auto-detecting `vk_agx chat` and zero-dep OpenAI HTTP/SSE `vk_agx serve` (`/health`, `/v1/models`, `/v1/chat/completions` non-stream & SSE `stream: true` + `data: [DONE]`). All `59` `.comp` shaders pass `0:0 spills:fills`, `0 scratch` (`60/60` `audit-shaders`, `22/22` live Bonsai, `53/53` live Inkling-2), with `0` Clippy warnings and `9/9` tests passing on both `x86_64` (`EVEX_COUNT=0`) and `aarch64`.
