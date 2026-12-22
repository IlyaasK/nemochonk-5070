# nemochonk-5070

Custom Rust + Blackwell (`sm_120a`) CUDA inference engine for **[NemoChonk-Nano-95B-A7B-Siphon-5090](https://huggingface.co/hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090)** (95B total / 7B active hybrid Gated Delta Product + DeepSeek Sparse Attention MoE) engineered specifically for a **single 12 GB NVIDIA RTX 5070** with 32 GB DDR5 and local NVMe storage.

Zero Python runtime, zero framework overhead, zero register spills across all 22 compiled cubins (358 GPU functions), and built-in desktop safety floors (`>= 1 GiB` free VRAM, `>= 4 GiB` `MemAvailable`).

---

## Highlights & Measured Performance

Measured on an **RTX 5070 12 GB (`sm_120a`, PCIe 5.0 x16)**, Intel Core Ultra 9 285 (24c Arrow Lake), 32 GB DDR5, and a PM9F1 2 TB NVMe SSD (CUDA 13.5, Driver 620.85.02):

| Workload / Mode | Measured Speed | Notes |
|---|---:|---|
| **Official Omarchy 6-Gate HTTP (`128K` ctx, `7.5 GiB` RAM)** | **`7,331 tok/s`** prefill · **`65.7 tok/s`** decode | 87,244-tok needle (`"58213"`) in `11.9 s`; `65.9 tok/s` whole-answer; `1,581 MiB` free VRAM (`SAFE`) |
| **Unpruned 95B prefill (`--imma-prefill`)** | **`7,611–7,952 tok/s`** (86K @ 7.5 GiB) · **`8,070 tok/s`** (28.8K @ 10 GiB) | 3-stage SM120 2D TMA (`243–259 TOPS`, `85–90%` IMMA peak), 4-split FP8 QMMA MQA, `96×256` WY GDP, fused BF16 `HostGroup` |
| **REAP-384 prefill (`28.8K`, `10 GiB` RAM)** | **`8,719 tok/s`** (`3.30 s`) | `nvme_wait = 0.02 ms`, `dense 1,805 ms`, `moe 1,000 ms` |
| **Single-5070 1M Context (`--kv-ram-active`, `7.5 GiB` RAM)** | **`5,656 tok/s`** (262K) · **`5,492 tok/s`** (524K) · **`4,947 tok/s`** (543K @ 1M) · **`4,128 tok/s`** (**1,028,068 tok**) | 5× exact streaming FP8 QMMA indexer (`>192K`) + 2-stream async host NVFP4 K/V staging + 4-way CAS VRAM decode cache; `48.8–56.4 tok/s` decode, `>= 1.48 GiB` free VRAM |
| **3-Tier Prefix Reuse (`87,232`-tok needle, `0` extra VRAM)** | **`36–170 ms`** live/RAM (`78×–398×`) · **`472 ms`** disk (`25×`) | Cold TTFT `14.5 s`; OpenAI `usage.prompt_tokens_details.cached_tokens` |
| **Hybrid GPU + 14-Core CPU Decode (RAM-hit MoE)** | **`121.6 tok/s`** REAP-384 @ 15 GiB (`+20.8%`) · **`98.3 tok/s`** @ 12 GiB · **`95.9 tok/s`** unpruned @ 15 GiB | VEX-only AVX2+FMA+F16C (`50.8 GB/s` DDR5) in parallel with PCIe Gen5 H2D (`53.8 GB/s`) |
| **Lossless `M=8` Tree Speculation (`MTP + PLD`)** | **`+45.1%`** code (`code_r75`) · **`+39.1%`** JSON (`json_r10`) · **`67.2 tok/s`** JSON @ 7.5 GiB | Bitwise `max_diff = 0.000000` via logical-depth DSA remapping + 8-col `m16n8k16` `narrow_mma` (`M=5..8`) |
| **Opt-in Calibrated Dynamic Top-K (`--dynamic-topk`, `7.5 GiB` RAM, unpruned 95B)** | **`130.8 tok/s`** JSON (peak `148.5`) · **`99.0 tok/s`** `T=0.8` prose (`+79%`) · **`75.4–109.4 tok/s`** std | Default off (bit-exact); Rank-0 protected (`--nvme-tail-threshold 0.25`), `-55% to -65%` NVMe I/O, passes math/code/JSON/22K-needle gates |

---

## Architecture

- **3-Tier Expert Store (`crates/store`)**: Fixed VRAM hot-slot indirection table (dynamically sized to keep `>= 1.5 GiB` VRAM free) + pinned DDR5 RAM pool + `io_uring` `O_DIRECT` NVMe reader (`experts.nchk`) with continuous same-layer prefix prefetch and adaptive hotness tracking.
- **Custom Blackwell `sm_120a` Kernels (`crates/kernels`)**:
  - **Dense INT8**: 3-stage 2D TMA (`cp.async.bulk.tensor.2d`, `BK=64`, `SWIZZLE_64B`, 2 CTAs/SM) for `row_qkv`/`row_bf16`/`ffn_row_bf16` (`243–259 TOPS`), load-time contiguous `Q+K+V` fusion, `M=1..8` 8-column `m16n8k16` `narrow_mma`, and `L2::evict_first` streaming `lm_head`.
  - **Routed MoE (AbsVQ-4D/8D + MXFP4)**: Carry-free `A8/S8` Q39.24 grouped prefill MoE, 64-token `W1` & double-buffered `W2`, native Blackwell `cvt.rn.scaled::n2::ue8m0.bf16x2.s2f6x2` / `OMMA.SF` MXFP4, and `__grid_constant__` single-launch routed decode.
  - **Hybrid GDP + DSA Attention**: `96×256` WY Gated Delta Product (`2 CTAs/SM`), 4-split FP8 `QMMA.16832` DSA MQA, 5× exact streaming-threshold FP8 QMMA indexer (`>192K`), NVFP4 KV cache (`320 B/tok/layer`), and optional mapped host K/V (`--kv-ram-active`) with 2-stream async staging and a lock-free 4-way CAS VRAM decode cache.
  - **Simultaneous Hybrid GPU + CPU Execution**: Strictly VEX-encoded AVX2+FMA+F16C worker pool (`crates/store/src/cpu_lane.rs`) running half a layer's RAM-hit experts on DDR5 in parallel with PCIe Gen5 H2D + GPU execution on the other half.
- **Speculative Decoding & Serving (`crates/engine`, `crates/server`, `crates/tokenizer`)**:
  - Embedded MTP + Prompt-Lookup Suffix Drafter (`PLD`) unified into a lossless `M <= 8` topological tree (`SpecTree`) with in-place KV compaction and exact multi-token rejection sampling.
  - 3-tier Checkpointed Prefix Reuse (Live VRAM ring + pageable Host RAM LRU + opt-in SHA-256 `.nckv` disk cache).
  - Native Rust Tekken v15 / Mistral-5 tokenizer, reasoning/tool-call parser, and OpenAI-compatible HTTP/SSE server (`/v1/chat/completions`, `/v1/models`, `/v1/token/encode`).

---

## Requirements

- **GPU**: NVIDIA RTX 50-series Blackwell (`sm_120a`, tested on RTX 5070 12 GB) with CUDA 13.x (`nvcc` in `PATH`)
- **OS / CPU**: Linux with `io_uring` (`liburing`), x86_64 AVX2+FMA+F16C CPU, 32 GB RAM recommended
- **Storage**: ~60 GB free on NVMe SSD (`33.26 GB` raw safetensors checkpoint + `26.55 GB` generated `experts.nchk`)
- **Toolchain**: Rust 1.85+ (`cargo`)

---

## Quick Start

### 1. Build

```bash
export PATH="/opt/cuda/bin:$PATH"
cargo build --release
```

### 2. Download Weights & Pack Experts

Download [`hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090`](https://huggingface.co/hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090) (revision `8d90b7b0b6c396599487fa00c046d01451cd57bf`), then build the `O_DIRECT`-aligned expert pack once:

```bash
target/release/nemochonk pack /path/to/nemochonk-nano-siphon-5090 /path/to/nemochonk-nano-siphon-5090/experts.nchk
```

### 3. Serve (OpenAI-Compatible API)

**Standard 128K server (`7.5 GiB` pinned RAM, lossless decode, fast prefill + MTP):**

```bash
target/release/nemochonk serve \
  --model-dir /path/to/nemochonk-nano-siphon-5090 \
  --ctx 131072 \
  --ram-gb 7.5 \
  --mtp \
  --imma-prefill \
  --host 127.0.0.1 \
  --port 8080
```

**Single-RTX-5070 1M-context server (pins active NVFP4 K/V in host RAM):**

```bash
target/release/nemochonk serve \
  --model-dir /path/to/nemochonk-nano-siphon-5090 \
  --ctx 1048576 \
  --ram-gb 7.5 \
  --kv-ram-active \
  --mtp \
  --imma-prefill
```

**Opt-in maximum low-RAM decode speed (`--dynamic-topk`, Rank-0 protected):**

```bash
target/release/nemochonk serve \
  --model-dir /path/to/nemochonk-nano-siphon-5090 \
  --ctx 131072 \
  --ram-gb 7.5 \
  --mtp \
  --imma-prefill \
  --dynamic-topk \
  --nvme-tail-threshold 0.25
```

### 4. CLI Verification & Tests

```bash
# Quick prompt + arithmetic + telemetry check
target/release/nemochonk verify --model-dir /path/to/nemochonk-nano-siphon-5090 --ram-gb 7.5 --mtp --imma-prefill --profile

# FP64-softmax KL / cosine gate comparing fast IMMA prefill vs exact (--no-imma-prefill)
target/release/nemochonk verify-prefill --model-dir /path/to/nemochonk-nano-siphon-5090 --ram-gb 6.0

# Full workspace test suite (235 tests) and kernel microbenchmark suite (36 kernels)
cargo test --release --workspace -- --test-threads=1
cargo run --release -p nemochonk-kernels --example bench_kernels
```

---

## Repository Layout

- `src/main.rs` — CLI entrypoint (`serve`, `chat`, `bench`, `verify`, `verify-prefill`, `pack`, `reap-pack`, `reap-profile`, `inspect`)
- `crates/cuda/` — Low-level CUDA Driver API wrapper (streams, events, pinned/mapped memory, 2D TMA tensor maps, CUDA graphs)
- `crates/model/` — Safetensors loader, AbsVQ-4D/8D codebooks, `.nchk` expert packer & REAP subset repacker
- `crates/kernels/` — Custom `sm_120a` CUDA/PTX kernels (`dense_int8.cu`, `moe_absvq.cu`, `dsa.cu`, `gdp.cu`, `norm_resid.cu`, `sample.cu`)
- `crates/store/` — 3-tier VRAM/RAM/NVMe `io_uring` expert store + VEX-only AVX2/FMA/F16C hybrid CPU execution lane
- `crates/engine/` — Forward pass, wave-streamed grouped prefill, `M <= 8` speculative tree + PLD, 3-tier prefix cache, host-KV staging
- `crates/tokenizer/` — Tekken v15 / Mistral-5 tokenizer and chat/reasoning/tool-call parser
- `crates/server/` — OpenAI-compatible HTTP/SSE server
- `scripts/run-omarchy-gates.sh` — Watchdog-guarded Omarchy Local AI 6-gate qualification runner
- `docs/` — [SPEC.md](docs/SPEC.md), [THEORY.md](docs/THEORY.md), [PLAN.md](docs/PLAN.md), [OMARCHY_PR.md](docs/OMARCHY_PR.md)

---

## License

[MIT](LICENSE)
