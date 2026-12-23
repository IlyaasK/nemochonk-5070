# nemochonk-5070

Custom Rust multi-model, multi-backend inference engine built around a Resin-inspired flat `ModelRunner` architecture — targeting **6 frontier LLM families + 1 ASR family (12+ verified checkpoints/quants)** on a **single 12 GB NVIDIA RTX 5070 (`sm_120a`) + 32 GB DDR5 + NVMe**, plus a **Vulkan Honeykrisp (`crates/vk_agx`) + Dual-AMX (`crates/amx_m1`)** backend for **Apple M1 Pro 32 GB (Omarchy Linux)**.

- **Auto-detecting CLI & HTTP server (`nemochonk`)**: `serve` (OpenAI `/v1/chat/completions`, `/v1/audio/transcriptions`, `/v1/models`, `/v1/token/encode` + Anthropic `/v1/messages` with SSE, reasoning, tool calls, prompt-cache stats), `transcribe`, `chat`, `bench`, `verify`, `verify-prefill`, `pack`, `reap-pack`.
- **Zero Python runtime, zero framework overhead, zero register spills**:
  - **RTX 5070 (`sm_120a`)**: **19** `.cu` sources (**35** built cubins across `target/release/build`, **`BAD_SPILLS=0`**, `STACK:0 LOCAL:0`), **0** `--use_fast_math`, **`EVEX_COUNT=0`** (strictly VEX AVX2+FMA+F16C for Arrow Lake), **0** Clippy warnings (`-D warnings`).
  - **Apple M1 Pro (Omarchy Linux)**: **59** `.comp` shaders; **60/60** `audit-shaders`, **22/22** live Bonsai, and **53/53** live Inkling-2 Vulkan pipelines **`0:0 spills:fills`, `0 scratch`** (`1024` thr/core, native `simd_matrix_fmadd32`), zero-copy strided Dual-AMX, **0** Clippy warnings and **9/9** tests passing on both `x86_64` and `aarch64`, standalone `vk_agx chat` / OpenAI HTTP `vk_agx serve`.
- **Hard desktop safety floors** enforced on every allocation (`free VRAM >= 1 GiB`, `MemAvailable >= 4 GiB`).

---

## Independently Verified Performance — RTX 5070 12 GB (`sm_120a`)

*Host: RTX 5070 12 GB + Core Ultra 9 285 + 32 GB DDR5 + PM9F1 NVMe. Every number below was independently reproduced with 100%-synced wall-clock timing, `BAD_SPILLS=0`, `EVEX_COUNT=0`, `compute-sanitizer --tool memcheck` (`0 errors`), and CPU FP32 oracle / `verify-prefill` checks.*

### LLM Families

| Model Family | Quant / Speculator | Prefill | Decode | Parity & Headroom |
|---|---|---:|---:|---|
| **NemoChonk-Nano-95B-A7B** (`Siphon-5090 V3` & `V1`) | AbsVQ-8D/4D + INT8 + Embedded MTP/PLD | **`8,996–9,053 tok/s`** (`86K`, `9.53–9.59s`) · **`5,949–5,986 tok/s`** (`1M` needle, `+14.2–14.9%`) | **`76.04 tok/s`** V3 `--ram-gb auto` agg (`62.97` p1 / **`95.96`** p2) · `44.17–44.91` (`1M`) · `43.64–54.45` (`86K`) | V1 bit-exact vs `nemochonk_a33`; 1M vault `"82647"` exact (2/2 consecutive pass after DSA/DMA `score_tile` overlap fix); `VRAM >= 1.52 GiB`, `MemAvail 4.73–10.95 GiB` |
| **Mistral-5-Nano-LAMQ-24GB** (`lamq_nano_bench`) | Pure-CPU LAMQ helper + `sm_120a` microbench | — | `M=1` **`230.7 us/layer`** (`60.1 GB/s` eff) · `M=4` **`253.9 us/layer`** (`54.6 GB/s` eff) | 4/4 real rates **`cos=0.999999–1.000000`** (`max_abs<=0.00026`) |
| **Nemotron-3.5-Super-VL-120B-A12B-NVFP4** | 88L (40 Mamba-2 + 8 NoPE GQA + 40 LatentMoE 512E-top22) + **LiLiCorr `K=3`** | **`97.3–104.6`** (`pp512`) · **`414.9`** (`pp4k`) · **`697.5`** (`pp8k`) · **`2,055.3 tok/s`** (`pp32k`, `49.9x`) | **`2.78–3.14` raw / `3.60–4.16`** spec (`dyn`: `3.39 / 4.05`) · **`4.11–5.12`** math · **`5.27 tok/s`** `verify` p2 | Oracle exact (`raw 1256 9/10`, `chat 1784 10/10`), `super_chunk_640 cos>=0.999953`, `memcheck = 0 errors` *(note: 1 `parity_bench` run dipped to `MemAvail 2.00 GiB`; others `4.54–6.91 GiB`)* |
| **Ternary-Bonsai-2.5-27B** | `PTQ1_0` + `PQ2` + `OMMA.SF` TMA + **MTP `K=4`** (`K=3` coding) | **`5,502`** (`512@512`) · **`5,810 tok/s`** (`1024@512`; `6,313` trunk, `380.6 TF` `66.1%` FFN MFU) · **`5,527`** (`1024@4096`) | **`90.72–90.87 tok/s`** raw (`564.5 GB/s = 87.8%` GDDR7) · **`192.44`** coding (`K=3`) · **`227.8–277.4 tok/s`** MTP `K=4` (`2.51–3.05x`) | Oracle exact, 4/4 bit-exact, `verify-prefill cos=0.9891–0.9942`, `memcheck = 0 errors`, `VRAM 1.21–1.47 GiB`, `MemAvail 18.0 GiB` |
| **Muse-Glimmer-1.5-30B-NVFP4** | NVFP4 + 2L PCIe stage + CPU F-split + CUDA-graphed **DFlash2 `K=15`** | **`6,599.5 tok/s`** (`8K`, `69.2%` e2e / `433.5 TF = 75.7%` FFN NVFP4 MFU) · **`5,051.7 tok/s`** (`64K`) | **`6.82–6.84 tok/s`** raw · **`25.92–49.44 tok/s`** bit-exact DFlash2 (`math 49.44`, `tool 46.63`, `code 30.39`, `json 25.92`) | 4/4 bit-exact `no-df==df`, `verify-prefill cos=0.9993/0.9996`, `memcheck = 0 errors`, `VRAM 1.16–1.29 GiB`, `MemAvail 11.0–12.7 GiB` |
| **LoyalAI/Loyal-Puli-30B** (100% VRAM) | Direct ternary (`6.48 GB`) + **DFlash2 `K=15`** (`1.74 GiB`) | **`4,240.3`** (`pp512`) · **`5,140.9`** (`pp2048`) · **`5,228.3 tok/s`** (`pp8k`) · **`3,391.6 tok/s`** (`pp64k`, `df=false`) | **`53.10–53.16 tok/s`** raw (`7.8x` NVFP4 Muse) · **`85.96–200.02 tok/s`** DFlash2 (**`200.02`** `tool_call`, **`131.91`** `verify` p2, **`106.24`** math, `86.23` JSON, `85.96` code `K=7`) | CPU FP32 oracle exact (`cos=0.999999/0.999641`), `memcheck = 0 errors`, `VRAM 1.12 GiB` (`16K+df`) / `2.73 GiB` (`64K df=false`). *Caveats:* `M=1` (`DP4A-G8`/FP32 head) vs `M=2..63` (`IMMA-G8`/BF16 head) flips near-ties (`code`/`json` exact, `math`/`tool` near-tie); `64K+df` exceeds 1 GiB `VramFloor` by `7.3 MiB` (BF16 KV `832 MiB`); `verify-prefill` is W4A4 self-compare |
| **Qwen4-35B-A3B-NVFP4** | 30 GDN + 10 QSA FP4-KV + 256E NVFP4 MoE + `O_DIRECT` PLE + **1L MTP** | **`1,966–2,016`** (`pp512`) · **`3,899–3,907 tok/s`** (`pp2048`, PCIe Gen5-bound) | **`52.70–53.38 tok/s`** raw · **`62.40–63.24`** MTP (`json 85.0`, `rust 92.5`) | Oracle exact (`10/10, 9/10, mtp0 9/10`), 3/3 bit-exact, `memcheck = 0 errors`, `VRAM 1.16–1.22 GiB`, `MemAvail 5.5–6.3 GiB` |
| **Qwen4-35B-A3B-EXL3-v3-12GB** | EXL3 `mul1` dense + 2-bpw 256E MoE + EXL3 PLE | **`2,177–2,202`** (`pp512`) · **`3,058–3,074 tok/s`** (`pp2048`) | **`63.08–65.28 tok/s`** raw (`69.59–71.54` warm LRU; `math 81.5`, `rust 71.8`; no MTP) | Oracle exact (`cos=0.9902/0.9893`), 3/3 exact, `VRAM 1.20–1.26 GiB`, `MemAvail 17.8–18.8 GiB` |
| **LoyalAI/Pack-of-Pups** (`Qwen4-35B-A3B`) | Zero-unpack direct ternary 256E MoE + Q8 dense/head + ternary PLE | Warm **`4,472.1`** (`pp512`) · **`6,816.5`** (`pp2048`) · **`6,118.1 tok/s`** (`pp4096`) *(cold: `3,190–5,221`)* | **`82.84–86.32`** cold LRU / **`99.92–100.18 tok/s`** warm LRU raw (`tg128 93.54–96.42`, `math 106.9–125.7`, no MTP; Q8 `lm_head` **`621.7 GB/s = 96.7%`** GDDR7) | Oracle exact (`10/10` raw, `10/10` chat), `verify-prefill cos=0.9932/0.9930`, `memcheck = 0 errors`, `VRAM 1.10–1.22 GiB`, `MemAvail 16.9–18.0 GiB` |
| **Inkling-2-Mini-26.4B** (Native) | NVFP4/MXFP8 + 9/12 core pinned + **3L DSpark** | **`1,608.0`** (`pp512`) · **`3,037.8 tok/s`** (`pp4096`) | **`29.87–30.23 tok/s`** raw · **`43.65–48.77 tok/s`** DSpark (`rust 48.77`, `json 48.13`, `math K=5 46.29`, `code K=3 43.65`, `prose K=1 33.57`) | Oracle + `7/7` DSpark exact, 3/3 bit-exact, `memcheck = 0 errors`, `VRAM 1.25–1.27 GiB`, `MemAvail 9.9–10.5 GiB` |
| **Inkling-2-Mini-LAMQ-8.9GB** (100% VRAM) | LAMQ RTR + 12/12 core in VRAM (`0` PCIe, `dspark=false`) | **`867.4`** (`pp512`) · **`844.2 tok/s`** (`pp4096`) | **`47.48–48.99 tok/s`** raw | Oracle exact, `T=49 cos=0.99968`, `det_diff=0`, 3/3 exact, `memcheck = 0 errors`, `VRAM 1.01–1.07 GiB`, `MemAvail 20.3–20.6 GiB` |

### ASR Family (`crates/models/bark_asr/`)

| Model Variant | Format / VRAM Weights | `10s` Graph | `30s` Graph | `60s` Graph | `B=32×10s` (Enc / Total) | Parity & Safety |
|---|---:|---:|---:|---:|---:|---|
| **Underdog-Bark-3.0-Pro MXFP8** | `QMMA.SF`+INT8 (`681.29 MB`) | **`7.34 ms` (`1,363x RT`)** | **`15.24 ms` (`1,968x RT`)** | **`24.11 ms` (`2,489x RT`)** | `67.3 ms` (`80.0 TF`) / **`99.1 ms` (`3,229x RT`)** | `cos=0.997182`, exact `48/48`, `memcheck = 0 errors` |
| **Underdog-Bark-3.0-Pro Native** | BF16 (`1,254.11 MB`) | **`11.11 ms` (`900x RT`)** | `25.12 ms` (`1,194x RT`) | `39.96 ms` (`1,502x RT`) | `110.6 ms` (`48.7 TF`) / **`177.3 ms` (`1,805x RT`)** | `cos=0.999765`, exact `48/48`, `memcheck = 0 errors` |
| **Underdog-Bark-3.0-Plus Native** | Lossless `Levels2`+INT8, pure-Rust `.bark` `liblzma`+rANS (`367.50 MB`) | **`14.02 ms` (`713x RT`)** | `27.95 ms` (`1,073x RT`) | `42.06 ms` (`1,426x RT`) | `161.8 ms` (`33.3 TF`) / **`193.6 ms` (`1,653x RT`)** | `cos=0.999890`, exact `48/48`, `memcheck = 0 errors` |
| **Underdog-Bark-3.0-Plus MXFP8** | `QMMA.SF`+INT8 (`681.29 MB`) | `7.35 ms` (`1,361x RT`) | `15.37 ms` (`1,952x RT`) | `24.35 ms` (`2,464x RT`) | `67.6 ms` (`79.7 TF`) / `99.7 ms` (`3,209x RT`) | `cos=0.998031`, `49/48` (1 trailing `.` on truncated 10s clip), `memcheck = 0 errors` |

---

## Independently Verified Performance — Apple M1 Pro 32 GB (Omarchy Linux)

*Host: Apple M1 Pro (`G13S C0`, Mesa Honeykrisp Vulkan `VK_KHR_cooperative_matrix`, `4.93 TF` G13S MMA / `~9.0 TF` GPU+Dual-AMX, `200 GB/s` nominal / `~178 GB/s` real unified LPDDR5). Crates: `crates/vk_agx/` + `crates/amx_m1/`. Verified `0:0 spills:fills`, `0 scratch` across `60/60` audit + `22/22` live Bonsai + `53/53` live Inkling-2 pipelines.*

| Model | Backend | Prefill | Decode | Parity & Audits |
|---|---|---:|---:|---|
| **Ternary-Bonsai-2.5-27B** | Vulkan CoopMat + **Zero-Copy Strided Dual-AMX** + MTP `K=3` | **`117.1 tok/s`** (`pp512`, `~6.3 TF` e2e = **`128%` GPU peak**, `1.92x` vs `60.9` GPU-only; `64×FFN = 6.12 TF`) | **`16.99` wall / `17.08` GPU** `tg64` raw (`120.6 GB/s`; standalone FFN `157.1 GB/s`) · **`27.77 tok/s`** MTP `K=3` (`1.64x` math, `22.10` code `1.32x`) | `48/48` bit-exact MTP `K=3`, raw+chat+MTP oracles exact, `FWHT 0.000e0`, `PQ2` `1.9e-4–5.8e-4` |
| **Inkling-2-Mini-LAMQ-8.9GB** | Vulkan Honeykrisp CoopMat + fused RHT/SwiGLU + 3L DSpark | **`99.4 tok/s`** (`pp128`) · **`142.9 tok/s`** (`pp512`) | **`18.27` wall / `18.37` GPU** `tg64` raw (`18.79 tok/s` `prof` steady-state; `T=8 verify` `23.5 tok/s`; `200K Head` `87.5 GB/s`) | `0.00e0` determinism (`T=32/64`), `T=65 cos=0.999995`, DSpark `32/32` & `16/16` bit-exact |

---

## Quick Start

### 1. Build (RTX 5070 `sm_120a`)

Requires Linux (`liburing`; `liblzma.so.5` for `.bark` audio checkpoints), NVIDIA Blackwell GPU (`sm_120a`) with CUDA 13.x (`nvcc` in `PATH`), x86_64 AVX2+FMA+F16C CPU, and Rust 1.85+:

```bash
export PATH="/opt/cuda/bin:$PATH"
cargo build --release
```

### 2. Serve, Chat, Transcribe, Verify, Benchmark

`nemochonk` auto-detects model family and quant format from checkpoint files:
- **`LoyalAI/Pack-of-Pups`**: `Qwen4WeightsFormat::detect` checks `pack.json` (else `quantization_config.json` with `quant_method == "exl3"` for `EXL3-v3-12GB`, else native `NVFP4`).
- **`LoyalAI/Loyal-Puli-30B`**: `is_loyal_puli_dir` checks `pack.json` + `layer-00.st` + `scales.st` + `head.st` + `embedding.st`.
- **`Underdog-Bark-3.0`**: `BarkAsrConfig::detect_format` checks `model.safetensors` + `config.json` (`Pro`) or `model.bark` (`Plus`).

```bash
# OpenAI (/v1/chat/completions) + Anthropic (/v1/messages) HTTP/SSE server
target/release/nemochonk serve --model-dir /path/to/model

# Interactive or single-prompt CLI chat
target/release/nemochonk chat --model-dir /path/to/model --prompt "What is 17 * 29?"

# Bark-3.0 ASR CLI transcription (--precision native|mxfp8, optional --json)
target/release/nemochonk transcribe --model-dir /path/to/bark-model --precision mxfp8 --json audio.wav

# Bark-3.0 OpenAI-compatible HTTP server (POST /v1/audio/transcriptions; multipart `file` or raw audio/wav)
target/release/nemochonk serve --model-dir /path/to/bark-model --precision mxfp8 --port 8080
curl -s http://127.0.0.1:8080/v1/audio/transcriptions -F file=@audio.wav -F response_format=verbose_json

# Live verification (non-interactive; use verify --prompt-file instead of chat --prompt-file)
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

*(Note: `nemochonk-server` tests expect `NEMOCHONK_MODEL_DIR` pointing at a checkpoint containing `tekken.json`.)*

---

## Repository Layout

- `src/main.rs` — Unified auto-detecting CLI (`serve`, `transcribe`, `chat`, `bench`, `verify`, `verify-prefill`, `pack`, `verify-nchk`, `reap-pack`, `reap-profile`, `inspect`, `smoke`)
- `crates/cuda/` — Raw `libcuda.so.1` Driver API wrapper (streams, events, pinned/mapped memory, 2D TMA, PDL `launch_ex`, CUDA graphs, 1 GiB / 4 GiB safety floors)
- `crates/model/` — Multi-shard safetensors & GGUF loaders, `detect_model_family`, AbsVQ-4D/8D codecs, `.nchk` & 0-pad `pack_v2` `.rpk` packers
- `crates/tokenizer/` — `Tokenizer` / `OutputParser` traits, Tekken v15, pure-Rust HF BPE (`o200k`/`Qwen`/`Nemotron`/`Inkling2`), Muse & Bonsai dialects
- `crates/kernels/` — Parallel AOT `sm_120a` cubins (`BAD_SPILLS=0`): shared `GpuContext`, `nvfp4_sm120`, `attn_sm120`, `recurrent_sm120`, plus NemoChonk cubins
- `crates/quant_lowbit/` — Pluggable low-bit weight backends: `LAMQ` (`mt19937_signs`, RTR/FHT) & `EXL3` (`exl3_ngram_trellis`) with 24 `sm_120a` kernels (`STACK:0`)
- `crates/store/` — 3-tier VRAM / pinned DDR5 / `io_uring` `O_DIRECT` NVMe expert store + strictly VEX AVX2+FMA+F16C CPU NVFP4 lane
- `crates/runtime/` — `ModelRunner` trait, `#![forbid(unsafe_code)]` `CachePool`, `SharedGumbel`, `SuffixDrafter` (PLD), `DecodeGraphs`, `InferenceAffinity`
- `crates/server/` — Pure-Rust OpenAI (`/v1/chat/completions`, `/v1/audio/transcriptions`) + Anthropic (`/v1/messages`) HTTP/SSE server
- `crates/engine/` — NemoChonk-Nano (`Siphon-5090` V1/V3) runner, `nano_mfu_sm120.cu`, and `lamq_nano` CPU helper / bench
- `crates/models/{muse_glimmer,ternary_bonsai,inkling2,qwen4,nemotron35,bark_asr}/` — Flat, self-contained model runners (incl. `Loyal-Puli-30B` inside `muse_glimmer`, `EXL3` + `Pack-of-Pups` inside `qwen4`, and pure-Rust `.bark` LZMA+rANS inside `bark_asr`) + model-specific `sm_120a` cubins & parity/hillclimb examples
- `crates/vk_agx/` & `crates/amx_m1/` — Standalone Apple M1 Pro Omarchy Linux Vulkan Honeykrisp + zero-copy strided Dual-AMX backend
- `docs/` — [MULTI_MODEL_ARCHITECTURE.md](docs/MULTI_MODEL_ARCHITECTURE.md), [ARCHITECTURE.md](docs/ARCHITECTURE.md), [SPEC.md](docs/SPEC.md), [OMARCHY_PR.md](docs/OMARCHY_PR.md)

---

## License

[MIT](LICENSE)
