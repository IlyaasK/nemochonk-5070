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
