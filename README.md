# nemochonk-5070

Custom Rust + Blackwell (`sm_120a`) CUDA inference engine for **[NemoChonk-Nano-95B-A7B-Siphon-5090](https://huggingface.co/hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090)** (95B total / 7B active hybrid Gated Delta Product + DeepSeek Sparse Attention MoE), built for a **single 12 GB NVIDIA RTX 5070** with 32 GB DDR5 and local NVMe storage.

- **Supports Siphon-5090 V3 (`b5225c115743`, recommended) and V1 (`8d90b7b0`)** automatically from `siphon_quant.json`, auto-packing `experts.nchk` on first launch.
- **OpenAI (`/v1/chat/completions`, `/v1/models`, `/v1/token/encode`) and Anthropic (`/v1/messages`)** HTTP + SSE APIs with reasoning, tool calls, `response_format`, and prompt-cache usage reporting.
- **Zero Python runtime, zero framework overhead, zero register spills** across all **7** `sm_120a` cubins (**140** GPU functions), **`9.1 MiB`** release binary, **`9.8 s`** cold-clone release build, **0** Clippy warnings (`-D warnings`), **180/180** workspace tests.
- **Hard desktop safety floors** enforced on every allocation (`>= 1 GiB` free VRAM, `>= 4 GiB` `MemAvailable`).

---

## Measured Performance (RTX 5070 12 GB + Core Ultra 9 285 + 32 GB DDR5 + PM9F1 NVMe)

| Workload / Mode | Measured Speed | Notes |
|---|---:|---|
| **Official Omarchy 6-Gate HTTP (`128K` ctx, V3, `7.5 GiB` RAM)** | **`6,188–7,331 tok/s`** prefill · **`48.7–62.5 tok/s`** decode | 2/2 consecutive `SAFE` passes (`5bfb9fe`); 87,244-tok needle `"58213"` in `11.9 s`; `1,498 MiB` free VRAM, `9.5–10.2 GiB` `MemAvailable` |
| **V3 87K prefill (`7.5 GiB` RAM, warmed profile)** | **`8,310 tok/s`** (`10.38 s`, 86,232 tok) | 3-stage SM120 2D TMA (`243–259 TOPS`), 4-split FP8 QMMA MQA, `96×256` WY GDP (`inv_exp` SFU elimination), fused BF16 `HostGroup` |
| **V3 Single-5070 1M Context (`--ctx 1048576`, `7.5 GiB` RAM)** | **`5,210 tok/s`** (**1,045,906 tok** in `200.8 s`) · **`5,064 tok/s`** (262K) | 2-level `32:1` hierarchical FP8 QMMA block indexer (`6.88×` faster at 1M) + 2-stream async host NVFP4 K/V staging; exact needles `"82647"` (1M) & `"64183"` (262K); `1.48 GiB` free VRAM |
| **V3 Decode (`--ram-gb auto`, ~14.9 GiB RAM, lossless)** | **`84.5 tok/s`** (`77.5 / 94.2 tok/s`) | Simultaneous GPU + VEX-only AVX2 CPU RAM-hit MoE + bounded `M=1..8` `DecodeGraphs` + lossless `M <= 8` MTP/PLD tree |
| **V3 Decode (`--ram-gb 7.5`, lossless)** | **`62.2 tok/s`** (`54.7 / 72.0 tok/s`) | Bounded `DecodeGraphs` (`+9.0%` vs no graphs, 100% bit-exact, `compute-sanitizer` 0 errors) |
| **V3 Opt-in Dynamic Top-K (`--dynamic-topk`, `7.5 GiB` RAM)** | **`95.5 tok/s`** coding (`-79%` NVMe) · **`130.8 tok/s`** JSON (V1) | Default off (lossless); Rank-0 protected (`--nvme-tail-threshold 0.25`); passes math, executable Python, strict JSON, logic, and tool gates |
| **3-Tier Prefix Reuse (87,232-tok needle, `0` extra VRAM)** | **`36–170 ms`** live/RAM (`78×–398×`) · **`472 ms`** disk (`25×`) | Live VRAM ring + pageable Host RAM LRU + optional SHA-256 `.nckv` disk cache |
| **REAP-384 (`experts_reap384.nchk`, `10–15 GiB` RAM)** | **`8,719 tok/s`** prefill (28.8K) · **`121.6 tok/s`** decode (15 GiB) | `nvme_wait = 0.02 ms` on 28.8K prefill |

---

## Requirements

- **GPU**: NVIDIA RTX 50-series Blackwell (`sm_120a`, tested on RTX 5070 12 GB) with CUDA 13.x (`nvcc` in `PATH`)
- **OS / CPU**: Linux with `io_uring` (`liburing`), x86_64 AVX2+FMA+F16C CPU, 32 GB RAM recommended
- **Storage**: ~60.4 GB free on NVMe SSD (~33.5 GB safetensors + ~26.9 GB generated `experts.nchk`)
- **Toolchain**: Rust 1.85+ (`cargo`)

---

## Quick Start

### 1. Build (~10 s from cold clone)

```bash
export PATH="/opt/cuda/bin:$PATH"
cargo build --release
```

### 2. Download Weights

Download [`hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090`](https://huggingface.co/hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090) (V3 `b5225c1157437243c7ddb0229397bdb64191416f` recommended; V1 `8d90b7b0` also supported). `nemochonk` auto-packs `experts.nchk` on first launch (takes ~15 s once), or run `nemochonk pack <model_dir> <model_dir>/experts.nchk` manually.

### 3. Serve (OpenAI + Anthropic APIs)

Fast defaults (`--mtp`, `--imma-prefill`, `--ram-gb auto`, `--ctx 131072`) are enabled automatically:

```bash
target/release/nemochonk serve --model-dir /path/to/nemochonk-nano-siphon-5090-v3
```

**Fixed `7.5 GiB` RAM budget (lowest host memory footprint, Omarchy-qualified config):**

```bash
target/release/nemochonk serve \
  --model-dir /path/to/nemochonk-nano-siphon-5090-v3 \
  --ram-gb 7.5
```

**Single-RTX-5070 1M-context server** (`--kv-ram-active` auto-enables for `--ctx > 131072`):

```bash
target/release/nemochonk serve \
  --model-dir /path/to/nemochonk-nano-siphon-5090-v3 \
  --ctx 1048576 \
  --ram-gb 7.5
```

**Opt-in maximum low-RAM decode speed (`--dynamic-topk`, Rank-0 protected):**

```bash
target/release/nemochonk serve \
  --model-dir /path/to/nemochonk-nano-siphon-5090-v3 \
  --ram-gb 7.5 \
  --dynamic-topk
```

Both OpenAI (`POST /v1/chat/completions`, `GET /v1/models`, `POST /v1/token/encode`) and Anthropic (`POST /v1/messages`, sync + SSE streaming, `thinking`, `tool_use`/`tool_result`, `stop_sequences`) endpoints are served on `http://127.0.0.1:8080`.

### 4. CLI Verification & Tests

```bash
# Quick prompt + arithmetic + telemetry check
target/release/nemochonk verify --model-dir /path/to/nemochonk-nano-siphon-5090-v3 --ram-gb 7.5

# FP64-softmax KL / cosine gate comparing fast IMMA prefill vs exact (--no-imma-prefill)
target/release/nemochonk verify-prefill --model-dir /path/to/nemochonk-nano-siphon-5090-v3 --ram-gb 7.5

# Full workspace test suite (180 tests) and strict Clippy check
cargo test --release --workspace -- --test-threads=1
cargo clippy --workspace --all-targets -- -D warnings
```

---

## Repository Layout

- `src/main.rs` — CLI entrypoint (`serve`, `chat`, `bench`, `verify`, `verify-prefill`, `pack`, `verify-nchk`, `reap-pack`, `reap-profile`, `inspect`, `smoke`)
- `crates/cuda/` — Raw `libcuda.so.1` Driver API wrapper (streams, events, pinned/mapped memory, 2D TMA tensor maps, CUDA graphs, safety floors)
- `crates/model/` — Safetensors loader, AbsVQ-4D/8D codebooks, `.nchk` expert packer (V1 & V3), REAP subset repacker
- `crates/kernels/` — Unified parallel `nvcc` build of 7 `sm_120a` cubins (`dense_int8`, `moe_absvq`, `dsa`, `gdp`, `norm_resid`, `sample`, `engine_ops`; 140 functions, 0 spills)
- `crates/store/` — 3-tier VRAM/RAM/NVMe `io_uring` expert store + VEX-only AVX2/FMA/F16C hybrid CPU execution lane
- `crates/engine/` — Forward pass, wave-streamed grouped prefill, 2-level 1M indexer, `M <= 8` speculative tree + PLD, bounded `DecodeGraphs`, 3-tier prefix cache, host-KV staging
- `crates/tokenizer/` — Tekken v15 / Mistral-5 tokenizer and reasoning/tool-call parser
- `crates/server/` — OpenAI + Anthropic HTTP/SSE server
- `scripts/run-omarchy-gates.sh` — Watchdog-guarded Omarchy Local AI 6-gate qualification runner
- `docs/` — [ARCHITECTURE.md](docs/ARCHITECTURE.md), [SPEC.md](docs/SPEC.md), [OMARCHY_PR.md](docs/OMARCHY_PR.md)

---

## License

[MIT](LICENSE)
