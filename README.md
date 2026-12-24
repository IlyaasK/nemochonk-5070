# nemochonk-5070

Custom Rust multi-model, multi-backend inference engine built around a Resin-inspired flat `ModelRunner` architecture — targeting **5 frontier LLM families + 1 ASR family (12+ verified checkpoints/quants)** (**VRAM-resident and VRAM+RAM models only**, plus flagship **NemoChonk-Nano**) on a **single 12 GB NVIDIA RTX 5070 (`sm_120a`) + 32 GB DDR5**, plus a **Vulkan Honeykrisp (`crates/vk_agx`) + Dual-AMX (`crates/amx_m1`)** backend for **Apple M1 Pro 32 GB (Omarchy Linux)**.

- **Auto-detecting CLI & HTTP server (`nemochonk`)**: `serve` (OpenAI `/v1/chat/completions`, `/v1/audio/transcriptions`, `/v1/models`, `/v1/token/encode` + Anthropic `/v1/messages` with SSE, reasoning, tool calls, prompt-cache stats), `transcribe`, `chat`, `bench`, `verify`, `verify-prefill`, `pack`, `reap-pack`.
- **Zero Python runtime, zero framework overhead, zero register spills**:
  - **RTX 5070 (`sm_120a`)**: **18** `.cu` sources (**35** built cubins across `target/release/build`, **`BAD_SPILLS=0`**, `STACK:0 LOCAL:0`), **0** `--use_fast_math`, **`EVEX_COUNT=0`** (strictly VEX AVX2+FMA+F16C for Arrow Lake), **0** Clippy warnings (`-D warnings`).
  - **Apple M1 Pro (Omarchy Linux)**: **59** `.comp` shaders; **60/60** `audit-shaders`, **22/22** live Bonsai, and **53/53** live Inkling-2 Vulkan pipelines **`0:0 spills:fills`, `0 scratch`** (`1024` thr/core, native `simd_matrix_fmadd32`), zero-copy strided Dual-AMX, **0** Clippy warnings and **9/9** tests passing on both `x86_64` and `aarch64`, standalone `vk_agx chat` / OpenAI HTTP `vk_agx serve`.
- **Hard desktop safety floors** enforced on every allocation (`free VRAM >= 1 GiB`, `MemAvailable >= 4 GiB`).

---

## Independently Verified Performance — RTX 5070 12 GB (`sm_120a`)

*Host: RTX 5070 12 GB + Core Ultra 9 285 + 32 GB DDR5 + PM9F1 NVMe. Targets **VRAM-resident and VRAM+RAM models only**, plus flagship **NemoChonk-Nano-95B**. Every number below was independently reproduced with 100%-synced wall-clock timing, `BAD_SPILLS=0`, `EVEX_COUNT=0`, `compute-sanitizer --tool memcheck` (`0 errors`), and CPU FP32 oracle / `verify-prefill` checks.*

### LLM Families

| Model Family | Quant / Speculator | Prefill | Decode | Parity & Headroom |
|---|---|---:|---:|---|
| **NemoChonk-Nano-95B-A7B** (`Siphon-5090 V3` & `V1`) | AbsVQ-8D/4D + INT8 + Embedded MTP/PLD | **`8,996–9,053 tok/s`** (`86K`, `9.53–9.59s`) · **`5,949–5,986 tok/s`** (`1M` needle, `+14.2–14.9%`) | **`76.04 tok/s`** V3 `--ram-gb auto` agg (`62.97` p1 / **`95.96`** p2) · `44.17–44.91` (`1M`) · `43.64–54.45` (`86K`) | V1 bit-exact vs `nemochonk_a33`; 1M vault `"82647"` exact (2/2 consecutive pass after DSA/DMA `score_tile` overlap fix); `VRAM >= 1.52 GiB`, `MemAvail 4.73–10.95 GiB` |
| **Mistral-5-Nano-LAMQ-24GB** (`lamq_nano_bench`) | Pure-CPU LAMQ helper + `sm_120a` microbench | — | `M=1` **`230.7 us/layer`** (`60.1 GB/s` eff) · `M=4` **`253.9 us/layer`** (`54.6 GB/s` eff) | 4/4 real rates **`cos=0.999999–1.000000`** (`max_abs<=0.00026`) |
| **Ternary-Bonsai-2.5-27B** | `PTQ1_0` + `PQ2` + `OMMA.SF` TMA + **MTP `K=4`** (`K=3` coding) | **`3,454–5,027 tok/s`** (`pp512..8192` trunk+MTP; `M=1024@4096` `306.2 TF`, `gu 382.2 TF`, `dn 349.4 TF`, `IMMA attn 138.6 TF`) | **`93.22–93.28 tok/s`** raw (`560.3 GB/s = 87.2%` GDDR7) · **`210.5`** `tg128 K=3` · **`263.5` math, `257.4` JSON, `282.0` Rust, `283.3` tool** (`K=4`) | Oracle exact, `4/4` bit-exact, `verify-prefill cos=0.9940/0.9907`, `memcheck = 0 errors`, `synccheck --profile = 0 errors`, `VRAM 1.20 GiB` |
| **Muse-Glimmer-1.5-30B-NVFP4** | NVFP4 + 2L PCIe stage + CPU F-split + CUDA-graphed **DFlash2 `K=15`** | **`6,810–6,826 tok/s`** (`8K`, `attn 125.4 ms`, `-27.6 ms` / `-18.0%` vs `FA4_TMA_W16=0`; `433.5 TF = 75.7%` FFN NVFP4 MFU) · **`5,609–5,610 tok/s`** (`64K` `nodf`, **`+6.60%` / `-772 ms`** vs `5,257–5,267`) | **`6.82–6.84 tok/s`** raw · **`25.92–49.44 tok/s`** bit-exact DFlash2 (`math 49.44`, `tool 46.63`, `code 30.39`, `json 25.92`) | 4/4 bit-exact `no-df==df`, `verify-prefill cos=0.9996/0.9991` (`kl=0.0120/0.0014`, `5/5, 4/5`), `w16_tma` `memcheck+synccheck = 0 errors` (`7/7` edge cases), `VRAM 1.07–1.28 GiB`, `MemAvail 6.0–10.7 GiB` |
| **LoyalAI/Loyal-Puli-30B** (100% VRAM) | Direct ternary (`6.48 GB`) + FP8 KV + **DFlash2 `K=15`** (`1.74 GiB`) | **`4,085.6`** (`pp512`) · **`5,370.1`** (`pp2048`) · **`5,493.2–5,523.2 tok/s`** (`pp8k`, **`+224.5 tok/s` / `-63.5 ms`** vs `ALL OFF`; `tma_gemm 414.9 TF`) · **`4,644.0 tok/s`** (`pp64k` `nodf c2048`, **`+238.6 tok/s` / `-764 ms`** vs `4,405.4`; `df=true` default `c1536` `4,552.7` / explicit `c2048` `4,633.3`) | **`37.7–37.9 tok/s`** raw unified R8 (`V4` alt `exact=false`: **`71.0`**) · **`134.3` math, `190.3` tool, `101.6` JSON, `91.7` python** (`K=15`, `puli_parity_bench`) | **`12/12 exact=true`** (4 prompts × `k7/k15/adap_pld`), `ORACLE 10/10` (`raw 0.999981`, `chat 0.997875`), `verify-prefill cos=0.9988/0.9988` (`5923t kl=0.0187`, `5/5`), `memcheck+synccheck = 0 errors` (incl. `M=163/159`), `ctx=65536 + df=true` (`1.10–1.19 GiB` free) |
| **Qwen4-35B-A3B-NVFP4** | 30 GDN + 10 QSA FP4-KV + 256E NVFP4 MoE + `O_DIRECT` PLE + **1L MTP** | **`1,966–2,016`** (`pp512`) · **`3,899–3,907 tok/s`** (`pp2048`, PCIe Gen5-bound; `2,750` when RAM-constrained `disk=797`) | **`52.70–53.38 tok/s`** raw · **`62.40–63.24`** MTP (`json 85.0`, `rust 92.5`) | Oracle exact (`10/10, 9/10, mtp0 9/10`), 3/3 bit-exact, `verify-prefill` `5/5, 4/5` (`kl=0.0`), `memcheck` (`205t`) + `synccheck` (`684t`) `= 0 errors`, `VRAM 1.21–1.36 GiB` |
| **Qwen4-35B-A3B-EXL3-v3-12GB** | EXL3 `mul1` dense + 2-bpw 256E MoE + EXL3 PLE | **`2,177–2,202`** (`pp512`) · **`3,058–3,074 tok/s`** (`pp2048`) | **`61.29–65.35 tok/s`** raw (`69.59–71.54` warm LRU; `math 81.5`, `rust 71.8`; no MTP) | Oracle exact (`cos=0.9902/0.9893`), 3/3 exact, `verify-prefill` `kl=0.0` `top1=true` (`2/3` pass `4/5`, `1/3` borderline rank 3–5 tie `3/5`), `VRAM 1.28–1.40 GiB`, `MemAvail 12.5–14.8 GiB` |
| **LoyalAI/Pack-of-Pups** (`Qwen4-35B-A3B`) | Zero-unpack ternary 256E MoE + Q8 dense/head + **`4.113 GiB` RAM-mmap PLE** (`0` NVMe) | Default `IMMA`: **`4,132.5`** (`pp512`) · **`8,088.8`** (`pp2048`, `91.5 TF`) · **`7,433.6`** (`pp4096`) · `OMMA+BM64`: peak **`9,964.6`** (`pp2048`, `112.8 TF`) / **`8,915.6`** (`pp4096`); Lock #20 desktop-load `7,633.5` / `7,177.2` | **`116.0–122.7 tok/s`** `tg64` (`121.8` `mtp=true`) / **`118.2–121.2`** `tg128` (`OMMA+BM64`: `math 154.5`) | Oracle exact (`10/10` raw/chat), `math/json/rust exact=true`, `verify-prefill cos=0.9934/0.9893` (`4/5, 5/5`), `memcheck+synccheck = 0 errors` (`684t` default + `PUPS_UNPACK_OVERLAP=1`), `VRAM 1.10–1.17 GiB`, `MemAvail 13.2–14.7 GiB` |
| **Inkling-2-Mini-26.4B** (Native) | NVFP4/MXFP8 + 9–11/12 core pinned + `pchunk=4096` + **3L DSpark** | **`1,608.0`** (`pp512`) · **`4,045.0–4,064.1 tok/s`** (`pp4096`, `4076t, core=11/12`, **`+45.3%` / `1.45×`** vs `OLD` `2,787–2,793`, **`+31.2%`** vs prior `3,091`) | **`29.82–30.23 tok/s`** raw · **`43.65–48.77 tok/s`** DSpark (`verify` `45.58`, `74.4%` math accept) | Oracle + DSpark exact, `verify-prefill cos=0.9947/0.9895/0.9982` (`5/5, 4/5, 4/5`), `memcheck+synccheck = 0 errors` (`755t, ctx=8192`), `VRAM 1.05–1.43 GiB` |
| **Inkling-2-Mini-LAMQ-8.9GB** (100% VRAM) | LAMQ RTR + 12/12 core in VRAM + `pchunk=4096` TMA `QMMA.SF` (`0` PCIe, `dspark=false`) | **`2,315.1`** (`pp512`) · **`2,627.2–2,835.1 tok/s`** (`p4050=4076t`, `pa_sub=256/512`, **`~27.8 TF = 9.9%` `QMMA281`**, **`1.50×`** vs `OLD_SAFE` `1,754–1,889`, **`+21.1%`** vs prior `2,341`; `pp4096` `2,691.5`) | **`58.94–61.51 tok/s`** `tg64` raw (`T=1 = 64.33 tok/s`) | Oracle exact (`raw 4/5`, `chat top1`), `T=49 cos=0.99969 det_diff=0`, `verify-prefill` `5/5, 4/5, 4/5` (`kl<=0.0540`; `TMA_MOE=0` fixed `pa_sub=256` `4/5`), `memcheck+synccheck = 0 errors`, `VRAM 1.02–1.08 GiB` |

### ASR Family (`crates/models/bark_asr/`)

| Model Variant | Format / VRAM Weights | `10s` Graph | `30s` Graph | `60s` Graph | `B=32×10s` (Enc / Total) | Parity & Safety |
|---|---:|---:|---:|---:|---:|---|
| **Underdog-Bark-3.0-Pro MXFP8** | `QMMA.SF`+INT8 (`681.29 MB`) | **`4.034 ms` (`2,479× RT`)** | **`8.916 ms` (`3,365× RT`)** | **`17.84 ms` (`3,363× RT`)** | `45.07 ms` (`119.6 TF`, `7,100×` enc-RT) / **`56.22 ms` (`5,692× RT`)** | `cos=0.998109`, `48/48` (1 diff `"imprint"->"inference"`; `mode=old` exact `48/48`), `memcheck+synccheck = 0` |
| **Underdog-Bark-3.0-Pro Native** | BF16 (`1,254.11 MB`) | **`10.84 ms` (`923× RT`)** | `24.17 ms` (`1,241× RT`) | `37.82 ms` (`1,586× RT`) | `105.0 ms` (`51.3 TF`) / **`165.0 ms` (`1,940× RT`)** | `cos=0.999814`, exact `48/48`, `memcheck+synccheck = 0` |
| **Underdog-Bark-3.0-Plus Native** | Lossless `Levels2` FP16-ACC, pure-Rust `.bark` (`388.73 MB`) | **`6.363 ms` (`1,572× RT`)** | **`12.01 ms` (`2,499× RT`)** | **`23.91 ms` (`2,509× RT`)** | `70.73 ms` (`76.2 TF`, `4,524×` enc-RT) / **`82.12 ms` (`3,897× RT`)** | **`cos=0.999888`**, exact `48/48`, `memcheck+synccheck = 0` |
| **Underdog-Bark-3.0-Plus MXFP8** | `QMMA.SF`+INT8 (`681.29 MB`) | **`4.053 ms` (`2,467× RT`)** | `8.984 ms` (`3,339× RT`) | `18.08 ms` (`3,319× RT`) | `45.12 ms` (`119.4 TF`) / **`56.46 ms` (`5,667× RT`)** | `cos=0.998274`, `49/48` (1 trailing `.` on truncated 10s clip), `memcheck = 0` |

### Verified RTX 5070 (`GB205`, 48 SMs, 48 MiB L2) Roofline Proof Table

*Measured silicon ceilings (`gb205_probe` / `probe_tma_ceil`): **`557.0 TF`** `OMMA.SF` (**`574.3 TF`** pure TMA peak), **`281.2 TF`** double-rate `QMMA.SF`, **`284.0 TOPS`** `IMMA`, **`141.4–144.0 TF`** `HMMA`, **`642.7 GB/s`** GDDR7 (**`637.0 GB/s`** `ld16+evict_first`), **`76.5 GB/s`** shared DDR5+PCIe, **`53.8 GB/s`** PCIe Gen5 x16 H2D.*

| Model | Compute / Prefill vs Ceiling | Decode / Bandwidth vs Ceiling | Key Disclosed Trade-off / Bound |
|---|---|---|---|
| **Ternary-Bonsai-2.5-27B** | `M=1024@4096`: **`306.2 TF`** (`55.0%` `OMMA557`); `gu` **`382.2 TF` (`68.6%`)**, `dn` **`349.4 TF` (`62.7%`)**, `IMMA attn` **`138.6 TF`** | `tg64/tg128` RAW: **`560.3 GB/s` (`87.2%` strict GDDR7 MBU)**; `lm_head`: **`97.2–99.1%` MBU**; `triple_qkv`: **`92.4%` MBU** | `synccheck --profile = 0`; pre-existing `synccheck --parity` `RC=11` on both R1 & R2 |
| **LoyalAI/Loyal-Puli-30B** | `puli_nvfp4_tma_gemm`: **`414.9 TF` (`74.5%` `OMMA557`)**; `muse_gqa_prefill_fp8_qmma_fa4_w16_tma` (`30` kernels in `muse_mfu_sm120.cubin`): **`192.8 TF` 52L (`68.6%` `QMMA281`, `196.6 TF` full, `1.54×` vs base `125.2 TF`, `1.25×` vs `m32` `154.6 TF` @ `64K`)** · **`180.0 TF` (`64.0%` @ `8K`)** | Unified R8 `M=1 = 37.9 tok/s` (`12/12 exact=true`); `V4` alt (`exact=false`): **`71.0 tok/s` (`71.6%` e2e / `86.1%` SwiGLU MBU)** | Native FP8 KV fits `ctx=65536 + df=true` (`c1536` auto-fallback `1.19 GiB` / explicit `c2048` `1.10 GiB` free); unified 2T `OMMA` trades raw `M=1` for `12/12` greedy parity; `FA4_TAU8`/`FA4_FMA_EXP2` stay opt-in |
| **Underdog-Bark-3.0-Pro MXFP8** | TMA `QMMA.SF` GEMM: **`228.3 TF` (`81.2%` of `281.2 TF`)**; `B=32` enc: `119.6 TF` (`42.5%`, `7,100×` enc-RT) | `M=129 N=4096` GEMM: **`94.8%` GDDR7 MBU** | `48/48` w/ 1 word diff (`"imprint"->"inference"`); `mode=old` exact `48/48` |
| **Underdog-Bark-3.0-Plus Native** | `Levels2 FP16A`: **`105.0 TF` (`74.3%` of `141.4 TF`, `2.80×`)**; `B=32` enc: `76.2 TF` (`52.9%` of `144 TF`) | `388.73 MB` 100% VRAM (`10s = 6.363 ms`, `B=32 = 82.12 ms`) | Lossless `cos=0.999888`, exact `48/48` at `B=1, 8, 32` |
| **LoyalAI/Pack-of-Pups** | `IMMA` `pp2048`: **`91.5 TF`** (`32.2%` `IMMA284`); opt-in `OMMA+BM64` `pp2048`: **`112.8 TF`** (`20.2%` `OMMA557`, `40.1%` `QMMA281`, `80.2%` `BF16`) | `tg64/tg128`: **`329.2 GB/s` (`51.2%` GDDR7 MBU, `~60%` combined GDDR7+PCIe roof)** | `4.113 GiB` RAM-mmap PLE (`0` NVMe); `PUPS_MOE_OMMA=1` stays opt-in (`m=512` KL `0.0274` vs exact `IMMA` `0.0092`) |
| **Inkling-2-Mini-LAMQ-8.9GB** | `p4050`: **`26.37–27.79 TF`** (`9.4–9.9%` `QMMA281`, `2,627–2,835 tok/s`; `1.50×` vs `OLD_SAFE`; `Native p4050 = 4,045–4,064 tok/s`, `1.45×` vs `OLD`) | `tg64` e2e: **`20.1–20.7%` GDDR7 MBU** (`128.0–131.0 GB/s`); `lm8` head bucket: **`595.8 GB/s` (`92.7%` GDDR7 MBU)** | E2E prefill dominated by trellis FP8 unpack (`45.6 GB`); `VRAM 1.02–1.08 GiB` toggles `pa_sub=256/512`; `dspark=false` (`mtp.safetensors` `607 MiB` exceeds `1 GiB` floor) |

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
- `crates/tokenizer/` — `Tokenizer` / `OutputParser` traits, Tekken v15, pure-Rust HF BPE (`o200k`/`Qwen`/`Inkling2`), Muse & Bonsai dialects
- `crates/kernels/` — Parallel AOT `sm_120a` cubins (`BAD_SPILLS=0`): shared `GpuContext`, `nvfp4_sm120`, `attn_sm120`, `recurrent_sm120`, plus NemoChonk cubins
- `crates/quant_lowbit/` — Pluggable low-bit weight backends: `LAMQ` (`mt19937_signs`, RTR/FHT) & `EXL3` (`exl3_ngram_trellis`) with 39 `sm_120a` kernels (`BK=128` 3-stage TMA warp-spec `QMMA.SF`, `STACK:0`, `OVER_64KB=[]`)
- `crates/store/` — 3-tier VRAM / pinned DDR5 / `io_uring` `O_DIRECT` NVMe expert store + strictly VEX AVX2+FMA+F16C CPU NVFP4 lane
- `crates/runtime/` — `ModelRunner` trait, `#![forbid(unsafe_code)]` `CachePool`, `SharedGumbel`, `SuffixDrafter` (PLD), `DecodeGraphs`, `InferenceAffinity`
- `crates/server/` — Pure-Rust OpenAI (`/v1/chat/completions`, `/v1/audio/transcriptions`) + Anthropic (`/v1/messages`) HTTP/SSE server
- `crates/engine/` — NemoChonk-Nano (`Siphon-5090` V1/V3) runner, `nano_mfu_sm120.cu`, and `lamq_nano` CPU helper / bench
- `crates/models/{muse_glimmer,ternary_bonsai,inkling2,qwen4,bark_asr}/` — Flat, self-contained model runners (incl. `Loyal-Puli-30B` inside `muse_glimmer`, `EXL3` + `Pack-of-Pups` inside `qwen4`, and pure-Rust `.bark` LZMA+rANS inside `bark_asr`) + model-specific `sm_120a` cubins & parity/hillclimb examples
- `crates/vk_agx/` & `crates/amx_m1/` — Standalone Apple M1 Pro Omarchy Linux Vulkan Honeykrisp + zero-copy strided Dual-AMX backend
- `docs/` — [MULTI_MODEL_ARCHITECTURE.md](docs/MULTI_MODEL_ARCHITECTURE.md), [ARCHITECTURE.md](docs/ARCHITECTURE.md), [SPEC.md](docs/SPEC.md), [OMARCHY_PR.md](docs/OMARCHY_PR.md)

---

## License

[MIT](LICENSE)
