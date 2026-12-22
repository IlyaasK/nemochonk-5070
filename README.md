# nemochonk-5070

Custom Rust multi-model, multi-backend inference engine built around a Resin-inspired flat `ModelRunner` architecture — targeting **6 frontier model families** on a **single 12 GB NVIDIA RTX 5070 (`sm_120a`) + 32 GB DDR5 + NVMe**, plus a **Vulkan Honeykrisp (`crates/vk_agx`) + Dual-AMX (`crates/amx_m1`)** backend for **Apple M1 Pro 32 GB (Omarchy Linux)**.

- **Auto-detecting CLI & HTTP server (`nemochonk`)**: `serve` (OpenAI `/v1/chat/completions`, `/v1/models`, `/v1/token/encode` + Anthropic `/v1/messages` with SSE, reasoning, tool calls, prompt-cache stats), `chat`, `bench`, `verify`, `verify-prefill`, `pack`, `reap-pack`.
- **Zero Python runtime, zero framework overhead, zero register spills**:
  - **RTX 5070 (`sm_120a`)**: **31** AOT cubins, **514** GPU kernels, **`BAD_SPILLS=0`** (`STACK:0 LOCAL:0`), **0** `--use_fast_math`, **`EVEX_COUNT=0`** (strictly VEX AVX2+FMA+F16C for Arrow Lake), **0** Clippy warnings (`-D warnings`).
  - **Apple M1 Pro (Omarchy Linux)**: **56/56** audit + **40/40** live Vulkan pipelines **`0:0 spills:fills`, `0 scratch`** (`1024` thr/core, native `simd_matrix_fmadd32`), zero-copy strided Dual-AMX, **0** Clippy warnings (`x86_64` & `aarch64`), standalone `vk_agx chat` / OpenAI HTTP `vk_agx serve`.
- **Hard desktop safety floors** enforced on every allocation (`free VRAM >= 1 GiB`, `MemAvailable >= 4 GiB`).

---

## Independently Verified Performance — RTX 5070 12 GB (`sm_120a`)

*Host: RTX 5070 12 GB + Core Ultra 9 285 + 32 GB DDR5 + PM9F1 NVMe. Every number below was independently reproduced with bit-exact speculative parity and pure-CPU FP32 oracle / `verify-prefill` checks.*

| Model Family | Quant / Speculator | Prefill | Decode | Parity & Headroom |
|---|---|---:|---:|---|
| **NemoChonk-Nano-95B-A7B** (`Siphon-5090 V3` & `V1`) | AbsVQ-8D/4D + INT8 + Embedded MTP/PLD | **`6,188–7,331 tok/s`** (128K HTTP) · **`8,310 tok/s`** (87K) · **`5,210 tok/s`** (1M ctx) | **`88.04 tok/s`** V3 `--mtp` · `48.7–62.5` (7.5 GiB RAM) · **`95.5–130.8`** (`--dynamic-topk`) | `V1_BIT_EXACT=True` (0% regression), 1M needle `"82647"`, `VRAM >= 1.48 GiB`, `MemAvail >= 4.3 GiB` |
| **Muse-Glimmer-1.5-30B-NVFP4** | NVFP4 + 2L PCIe stage + CPU F-split + CUDA-graphed **DFlash2 `K=15`** | **`3,072.9 tok/s`** (`8K`) · **`2,258.4 tok/s`** (`64K`) | **`45.14–59.07 tok/s`** math (`7.00×` vs `6.45` raw) · **`28.14 tok/s`** code (`4.40×`) | 4/4 bit-exact `no-df==df`, `verify-prefill` `cos=0.9995/0.9996`, `5.07–5.37 ms` DFlash2, `VRAM 1.16–1.37 GiB` |
| **Ternary-Bonsai-2.5-27B** | `PTQ1_0` + `PQ2` + `OMMA.SF` + **MTP `K=3`** | **`4,492.3 tok/s`** (`pp512`) · **`2,666.0 tok/s`** (`pp2048`) · **`2,149.6 tok/s`** (`pp8192`) | **`77.69 tok/s`** raw (`483.4 GB/s`) · **`156.96–206.14 tok/s`** MTP `K=3` (`2.02–2.64×`) | Oracle exact, 4/4 bit-exact `no-mtp==mtp`, `verify-prefill` `cos=0.9936/0.9899`, `VRAM 1.18 GiB`, `MemAvail 17.9 GiB` |
| **Inkling-2-Mini-26.4B** (Native) | NVFP4/MXFP8 + 9/12 core pinned + **3L DSpark `K=3`** | **`437.39 tok/s`** (`pp512`) · **`435.82 tok/s`** (`pp4096`) | **`29.33–29.69 tok/s`** raw · **`48.43–51.69 tok/s`** DSpark (`1.63–1.89×`; `49.17` @ `K=7`) | Oracle + `7/7` DSpark exact, 3/3 (`96/96`) bit-exact, `verify-prefill` `cos=0.9932/0.9903`, `VRAM 1.42–1.47 GiB` |
| **Inkling-2-Mini-LAMQ-8.9GB** (100% VRAM) | LAMQ RTR + 12/12 core in VRAM (`0` PCIe) | **`178.20 tok/s`** (`pp512`) · **`168.28 tok/s`** (`pp4096`) | **`33.53–33.61 tok/s`** raw | Oracle exact, `verify-prefill` `cos=0.9984/0.9995`, `VRAM 1.08 GiB`, `MemAvail 16.6–19.2 GiB` |
| **Qwen4-35B-A3B-NVFP4** | 30 GDN + 10 QSA **FP4-KV** + 256E NVFP4 MoE + `O_DIRECT` PLE + **1L MTP** | **`310.39 tok/s`** (`pp512`) · **`341.84 tok/s`** (`pp2048`) | **`37.16 tok/s`** `tg64` raw (`45.44–55.14` code/math) · **`36.11 tok/s`** verify MTP | Oracle trunk+MTP exact, 3/3 bit-exact, `verify-prefill` `cos=0.9859/0.9831 kl=0`, `disk_e=0`, `VRAM 1.19–1.25 GiB` |
| **Nemotron-3.5-Super-VL-120B-A12B-NVFP4** | 88L (40 Mamba-2 + 8 NoPE GQA + 40 LatentMoE 512E-top22) + **LiLiCorr `K=3`** | **`40.06 tok/s`** (`pp512` top-22) · **`41.15 tok/s`** (`--dynamic-topk`) | **`3.63 raw / 3.76 tok/s`** LiLiCorr · **`4.22 raw / 4.46 tok/s`** (`--dynamic-topk`) | Oracle + **7/7 bit-exact** ChatML LiLiCorr, 32/32 bit-exact, `verify-prefill` `cos=0.999989/0.999917 (5/5)`, `VRAM 1.18–1.24 GiB`, `MemAvail 12.0–12.9 GiB` |

---

## Independently Verified Performance — Apple M1 Pro 32 GB (Omarchy Linux)

*Host: Apple M1 Pro (`G13S C0`, Mesa Honeykrisp Vulkan `VK_KHR_cooperative_matrix`, 200 GB/s nominal / ~178 GB/s real unified LPDDR5 + Dual-AMX). Crates: `crates/vk_agx/` + `crates/amx_m1/`.*

| Model | Backend | Prefill | Decode | Parity & Audits |
|---|---|---:|---:|---|
| **Inkling-2-Mini-LAMQ-8.9GB** | Vulkan Honeykrisp CoopMat + fused RHT/SwiGLU + 3L DSpark | **`126.2 tok/s`** (`pp512`) · **`87.3 tok/s`** (`pp128`) · **`112.8 tok/s`** (`T=256`) | **`17.49 tok/s`** GPU / **`17.28`** wall (`T=1`) · **`16.82 tok/s`** `tg64` wall (`17.07` GPU, `3.45×` over v0) | `0.00e0` determinism, `T=65` `cos=0.999999`, DSpark `32/32` & `16/16` bit-exact, `vk_agx chat`/`serve` PASS |
| **Ternary-Bonsai-2.5-27B** | Vulkan CoopMat + **Zero-Copy Strided Dual-AMX** (`4.66 TF` 64×FFN, `1.47×`) + MTP `K=3` | **`78.6 tok/s`** (`pp512`, `1.38×` vs GPU-only `57.0`) | **`15.54–15.62 tok/s`** `tg64` raw (`157.6 GB/s` = `88.5%` DRAM) · **`20.12 tok/s`** MTP `K=3` | `48/48` bit-exact MTP `K=3`, raw+chat+MTP oracles exact, `vk_agx chat`/`serve` PASS |

---

## Quick Start

### 1. Build (RTX 5070 `sm_120a`)

Requires Linux (`liburing`), NVIDIA Blackwell GPU (`sm_120a`) with CUDA 13.x (`nvcc` in `PATH`), x86_64 AVX2+FMA+F16C CPU, and Rust 1.85+:

```bash
export PATH="/opt/cuda/bin:$PATH"
cargo build --release
```

### 2. Serve, Chat, Verify, Benchmark (Auto-Detects All 6 Model Families)

`nemochonk` inspects `config.json` / `.gguf` / `siphon_quant.json` automatically and dispatches to the matching runner:

```bash
# OpenAI (/v1/chat/completions) + Anthropic (/v1/messages) HTTP/SSE server
target/release/nemochonk serve --model-dir /path/to/model

# Interactive or single-prompt CLI chat
target/release/nemochonk chat --model-dir /path/to/model --prompt "What is 17 * 29?"

# Live verification (coherence, math 493, telemetry, headroom)
target/release/nemochonk verify --model-dir /path/to/model --max-tokens 64

# Batched prefill vs sequential decode logit agreement gate
target/release/nemochonk verify-prefill --model-dir /path/to/model

# NemoChonk-Nano 1M-context server (--kv-ram-active auto-enabled > 128K)
target/release/nemochonk serve --model-dir /path/to/nemochonk-nano-v3 --ctx 1048576 --ram-gb 7.5
```

### 3. Tests & Strict Clippy

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --release --workspace -- --test-threads=1
```

---

## Repository Layout

- `src/main.rs` — Unified auto-detecting CLI (`serve`, `chat`, `bench`, `verify`, `verify-prefill`, `pack`, `verify-nchk`, `reap-pack`, `reap-profile`, `inspect`, `smoke`)
- `crates/cuda/` — Raw `libcuda.so.1` Driver API wrapper (streams, events, pinned/mapped memory, 2D TMA, PDL `launch_ex`, CUDA graphs, 1 GiB / 4 GiB safety floors)
- `crates/model/` — Multi-shard safetensors & GGUF loaders, `detect_model_family`, AbsVQ-4D/8D codecs, `.nchk` & 0-pad `pack_v2` `.rpk` packers
- `crates/tokenizer/` — `Tokenizer` / `OutputParser` traits, Tekken v15, pure-Rust HF BPE (`o200k`/`Qwen`/`Nemotron`/`Inkling2`), Muse & Bonsai dialects
- `crates/kernels/` — Parallel AOT `sm_120a` cubins (`BAD_SPILLS=0`): shared `GpuContext`, `nvfp4_sm120`, `attn_sm120`, `recurrent_sm120`, plus NemoChonk cubins
- `crates/quant_lowbit/` — Pluggable low-bit weight backends: `LAMQ` (`mt19937_signs`, RTR/FHT) & `EXL3` (`exl3_ngram_trellis`) with 12 `sm_120a` kernels (`STACK:0`)
- `crates/store/` — 3-tier VRAM / pinned DDR5 / `io_uring` `O_DIRECT` NVMe expert store + strictly VEX AVX2+FMA+F16C CPU NVFP4 lane
- `crates/runtime/` — `ModelRunner` trait, `#![forbid(unsafe_code)]` `CachePool`, `SharedGumbel`, `SuffixDrafter` (PLD), `DecodeGraphs`, `InferenceAffinity`
- `crates/server/` — Pure-Rust OpenAI + Anthropic HTTP/SSE server
- `crates/engine/` — NemoChonk-Nano (`Siphon-5090` V1/V3) runner
- `crates/models/{muse_glimmer,ternary_bonsai,inkling2,qwen4,nemotron35}/` — Flat, self-contained model runners + model-specific `sm_120a` cubins & parity/hillclimb examples
- `crates/vk_agx/` & `crates/amx_m1/` — Standalone Apple M1 Pro Omarchy Linux Vulkan Honeykrisp + zero-copy strided Dual-AMX backend
- `docs/` — [MULTI_MODEL_ARCHITECTURE.md](docs/MULTI_MODEL_ARCHITECTURE.md), [ARCHITECTURE.md](docs/ARCHITECTURE.md), [SPEC.md](docs/SPEC.md), [OMARCHY_PR.md](docs/OMARCHY_PR.md)

---

## License

[MIT](LICENSE)
