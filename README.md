# nemochonk-5070

Custom Rust multi-model, multi-backend inference engine built around a Resin-inspired flat `ModelRunner` architecture — targeting **5 frontier LLM families + 1 ASR family (12+ verified checkpoints/quants)** (**VRAM-resident and VRAM+RAM models only**, plus flagship **NemoChonk-Nano**) on a **single 12 GB NVIDIA RTX 5070 (`sm_120a`) + 32 GB DDR5**, plus a **Vulkan Honeykrisp (`crates/vk_agx`) + Dual-AMX (`crates/amx_m1`)** backend for **Apple M1 Pro 32 GB (Omarchy Linux)**.

- **Auto-detecting CLI & HTTP server (`nemochonk`)**: `serve` (OpenAI `/v1/chat/completions`, `/v1/audio/transcriptions`, `/v1/models`, `/v1/token/encode` + Anthropic `/v1/messages` with SSE, reasoning, tool calls, prompt-cache stats), `transcribe`, `chat`, `bench`, `verify`, `verify-prefill`, `pack`, `reap-pack`.
- **Zero Python runtime, zero framework overhead, zero register spills**:
  - **RTX 5070 (`sm_120a`)**: **18** `.cu` sources (**35** built cubin files / **21** unique, **897** unique kernels / **1,108** total across `target/release/build`, plus **6** vendored pure-SASS `EXL3 K=5/K=6` `.cubin`s / **6** kernels; **`BAD_SPILLS=0`**, `STACK:0 LOCAL:0`), **0** `--use_fast_math`, **`EVEX_COUNT=0`** (strictly VEX AVX2+FMA+F16C for Arrow Lake), **0** Clippy warnings (`-D warnings`).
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
| **Ternary-Bonsai-2.5-27B** | `PTQ1_0` + `PQ2` + `OMMA.SF` TMA + `FA4 W16 D=256` + **MTP `K=4`** (`Q4_0→MXFP8`) | **`3,686–5,606 tok/s`** (`pp512..8192`, **`+12.4%` / `+620 tok/s` @ `8K`**; `pp1024 4,703`, `pp2048 5,262`; `M=1024@4096` **`328.6 TF`**, `gu 413.5 TF` / **`430.2 TF` @ `M=512 = 77.2%` `OMMA557`**, **`FA4 208.0 TF` `+50.8%`**, **`blk.64` MTP `1.79×`**) | **`93.48–93.56 tok/s`** raw (**`87.4%`** strict GDDR7 MBU) · **`234.6` math, `258.6` JSON, `282.0` Rust, `282.6` tool** (`K=4`) | Oracle `4/4`, **`4/4` exact**, `verify-prefill cos=0.9942/0.9905` (`5/5`), `memcheck+synccheck+racecheck = 0`, `VRAM 1.38 GiB` |
| **Muse-Glimmer-1.5-30B-NVFP4** | NVFP4 + 2L PCIe stage + CPU F-split + CUDA-graphed **DFlash2 `K=15`** | **`6,816 tok/s`** (`8K`, `433.5 TF = 75.7%` FFN NVFP4 MFU) · **`5,544 tok/s`** (`64K` `nodf`; `FA4_VTMA=2` opt-in `170.6 TF`) | **`6.82–6.84 tok/s`** raw · **`25.92–49.44 tok/s`** bit-exact DFlash2 (`math 49.44`, `tool 46.63`, `code 30.39`, `json 25.92`) | 4/4 bit-exact `no-df==df`, `verify-prefill cos=0.9995/0.9992` (`5923t kl=0.0020`, `5/5`), `memcheck+synccheck = 0`, `VRAM 1.08 GiB` |
| **LoyalAI/Loyal-Puli-30B** (100% VRAM) | Direct ternary (`6.48 GB`) + FP8 KV + **DFlash2 `K=15`** (`1.74 GiB`) | **`4,099`** (`pp512`) · **`5,413`** (`pp2048`, `nodf 5,936`) · **`5,617 tok/s`** (`pp8k`, `nodf 5,747`) · **`4,572` `df` / `4,743` `nodf`** (`pp64k`) | **`65.95–67.46 tok/s`** raw `M=1` (**`+78.5%` / `+86.0%` tool**, `mlp_down` cold **`617 GB/s = 96.3%` GDDR7**) · **`210.3` tool, `160.7` math, `101.1` python, `95.9` JSON** (`df_k15`) | **`12/12 exact=true`**, `ORACLE` `top1=true`, `verify-prefill cos=0.9988/0.9989` (`5923t kl=0.0074`, `5/5`), `memcheck+synccheck = 0`, `VRAM 1.42 GiB` (`64K+df 1.13–1.19 GiB`) |
| **Qwen4-35B-A3B-NVFP4** | 30 GDN + 10 QSA FP4-KV + 256E NVFP4 MoE + `O_DIRECT` PLE + **1L MTP** | **`1,966–2,016`** (`pp512`) · **`3,899–3,907 tok/s`** (`pp2048`, PCIe Gen5-bound) | **`55.58 tok/s`** raw · **`68.97`** MTP (`json 85.0`, `rust 92.5`) | Oracle exact, 3/3 bit-exact, `verify`/`verify-prefill` PASS (`5/5, 4/5`, `kl=0.0`, Lock #27 re-verified), `memcheck+synccheck = 0`, `VRAM 1.21–1.36 GiB` |
| **Qwen4-35B-A3B-EXL3-v3-12GB** | EXL3 `mul1` dense + **pure-SASS `K=5/K=6` dense cubins** (`DenseCtaDesc` fused, `NEMOCHONK_EXL3_SASS=0` opt-out) + 2-bpw 256E MoE + EXL3 PLE | **`2,367`** (`pp512`, `+12.1%` vs `2,111`) · **`3,171`** (`pp2048`, `+4.5%` vs `3,033`) · **`2,727 tok/s`** (`pp4096`, `+2.1%` vs `2,670`) | **`74.00 tok/s`** `tg64` raw (`+22.6%` vs `60.35`) · **`88.79 tok/s`** `tg64 mtp=true` (`+25.9%` vs `70.55`) · **`83.66 tok/s`** `tg128` raw (`+24.0%` vs `67.47`) | `verify` PASS (`493`, `562/565` prefill, `73.2/76.3` dec); `verify-prefill` PASS (`RC=0`, `0.9855/0.9927`, `4/5, 4/5`, `kl=0.0, top1=true`); `3/3 exact=true`; `memcheck+synccheck = 0`; `VRAM 1.23–1.29 GiB` |
| **LoyalAI/Pack-of-Pups** (`Qwen4-35B-A3B`) | Zero-unpack ternary 256E MoE + `OMMA` + `Q8_TMA_64` + `qsa_attn_tc` + `qsa_indexer_scores_tc` + **`4.113 GiB` RAM-mmap PLE** (`0` NVMe) | **`6,311 tok/s`** (`pp512` `wall - ple`, `+9.5%`) · **`9,693–10,464`** (`pp2048`) · **`10,269 tok/s`** E2E (`pp4096`, `0.399s`, **`117.9 TF`**, `21.2% OMMA557` / `41.9% QMMA281`) / **`10,645`** (`wall - ple`, **`+14.0%`**, `L3 qsa_attn_tc 3.12×`) | **`123.45 tok/s`** `tg64(mtp=true)` clean (`8.10 ms/tok`, **`52.2%` GDDR7 MBU**; swapped A/B mean `119.81 vs 117.26 = +2.2%`; `math 155.8, json 124.4, rust 125.5`) | `ORACLE 10/10`, **`3/3 exact=true`**, `verify`/`verify-prefill` PASS (`4/5, 5/5`, `kl=0.0`), `memcheck+synccheck = 0`, `vram_e=8,140` (`+40` experts, `VRAM free 1.10 GiB`) |
| **Inkling-2-Mini-26.4B** (Native) | NVFP4/MXFP8 + 9/12 core pinned + `pchunk=4096` + **3L DSpark** | **`4,395 tok/s`** (`pp4096`, `ctx=8192`; Lock #26 `3,914–4,239`) | **`30.2 tok/s`** raw · **`32.2` math, `48.3` JSON, `48.8` Rust** (`DSpark K=3` **`3.10 ms`**) | `ORACLE top1=true` (`5/5, 3/5–4/5`), `DSpark exact=true`, `verify`/`verify-prefill`/`memcheck = 0` PASS (Lock #26), `VRAM 1.40–1.45 GiB` |
| **Inkling-2-Mini-LAMQ-8.9GB** (100% VRAM) | LAMQ RTR + FP8 KV + `12/12` core + on-the-fly **`Q4_G64` DSpark `K=3`** (`0` PCIe) | **`2,644–2,675`** (`pp512`, **`+14%`**) · **`5,460–5,462 tok/s`** (`pp4096`, `0.750s`, **`53.5 TF`**, **`19.0% QMMA.SF`**, **`+24.5%`** vs `4,388`) | **`79.0 tok/s`** `T=1` raw (`12.65 ms`, **`+23.3%`**) · **`76.8–78.0`** `tg64` raw (`25.5–25.9% MBU`, `+25–28%`) · **`109.5–110.0` JSON, `108.1–108.3` Rust, `100.0` math** (`hillclimb`, `code 90.8`; `dspark K=3` **`1.74–1.75 ms`**, `lm8 587 GB/s = 91.3% MBU`) | **`exact=true` ALL**, `ORACLE top1=true`, `T=49 cos=0.999586 det_diff=0`, `verify` + `verify-prefill` (incl. `T=586`) PASS, `memcheck+synccheck = 0` on `verify` *(CUDA 13.5 `libsanitizer-collection.so` SIGSEGV on `LAMQ verify-prefill`, `0` CUDA errors)*, `VRAM free 1.06–1.09 GiB` |

### ASR Family (`crates/models/bark_asr/`)

| Model Variant | Format / Footprint | `10s` Graph | `60s` Graph | `B=32×10s` (Enc / Total) | Parity & Safety |
|---|---:|---:|---:|---:|---|
| **Underdog-Bark-3.0-Pro NVFP4** *(opt-in `full`, default for `BarkPrecision::Nvfp4`)* | `OMMA.SF` (`557.0 TF` peak, `418.29 MB`, `-42.2%` vs MXFP8) | `3.91 ms` | **`11.99 ms` (`~5,004× RT`)** | **`18.64 ms` (`289.0 TF = 51.9%` of `557.0 TF`, `17,164×` enc-RT)** / **`24.23 ms = 13,210×` RT** (`1.50×` enc / `1.36×` tot vs MXFP8) | `cos=0.970743`, `max_abs=1.49946`, **`exact_ids=false` (`"contact ... infant"`)**, `5/5` determ., full `memcheck+synccheck = 0` |
| **Underdog-Bark-3.0-Pro NVFP4** *(opt-in `BARK_NVFP4_MODE=ffn_only`)* | Hybrid FFN `OMMA.SF` + Attn/Conv `QMMA.SF` (`518.17 MB`) | — | `12.67 ms` | `21.31 ms` (`252.9 TF = 45.4%` of `557.0 TF`) / `26.77 ms = 11,953×` RT | `cos=0.978286`, `max_abs=1.54536`, **`exact_ids=false` (`n_tok=47`)**, `5/5` determ., `B=32` `memcheck+synccheck = 0` |
| **Underdog-Bark-3.0-Pro MXFP8** *(default for exact parity, post-race-fix)* | `b100_mxfp8_tma_bk64_impl` + `fa4_f16` (`723.73 MB`) | **`3.83 ms`** | `13.64 ms` | **`27.93 ms` (`193.0 TF = 68.6%` of `281.2 TF`)** / **`33.00 ms = 9,698×` RT** | `cos=0.998458`, **`exact 48/48` (`"imprint"`)**, `B=1/8/32=true`, `5/5` determ., full `memcheck+synccheck = 0` |
| **Underdog-Bark-3.0-Pro Native** | BF16 (`1,254.11 MB` weights) | `10.63 ms` (`941× RT`) | `33.82 ms` (`55.15s`, `1,601× RT`) | `96.42 ms` (`55.9 TF`) / `2,052×` RT | `cos=0.999927`, **`exact 48/48` (`"imprint"`)**, `B=1/8/32=true`, full `memcheck+synccheck = 0` |
| **Underdog-Bark-3.0-Plus Native** *(post-race-fix)* | Lossless `Levels2` FP16-ACC, pure-Rust `.bark` (`751.54 MB`) | `5.83 ms` | `17.21 ms` | **`46.73 ms` (`115.3 TF = 80.1%` of `144.0 TF`)** / **`51.24 ms = 6,245×` RT** | `cos=0.997654`, **`exact 48/48` (`"infant"`)**, `B=1/8/32=true`, `5/5` determ., full `memcheck+synccheck = 0` |
| **Underdog-Bark-3.0-Plus MXFP8** *(Lock #30 pre-fix baseline)* | `b100_mxfp8_tma_bk64_impl` + `fa4_f16` | `3.73 ms` (`2,680× RT`) | `6.39 ms` (`55.15s` eager) | `27.68 ms` (`194.7 TF = 69.2%`) / `32.76 ms = 9,768×` RT | `cos=0.998167`, **`10s exact 48/48` (`"infant"`)**, `B=1=true`, `B=8/32 item0_exact=false` |

### Verified RTX 5070 (`GB205`, 48 SMs, 48 MiB L2) Roofline Proof Table

*Measured silicon ceilings (`gb205_probe` / `probe_tma_ceil`): **`557.0 TF`** `OMMA.SF` (**`574.3 TF`** pure TMA peak), **`281.2 TF`** double-rate `QMMA.SF`, **`284.0 TOPS`** `IMMA`, **`141.4–144.0 TF`** `HMMA`, **`642.7 GB/s`** GDDR7 (**`637.0 GB/s`** `ld16+evict_first`), **`76.5 GB/s`** shared DDR5+PCIe, **`53.8 GB/s`** PCIe Gen5 x16 H2D.*

| Model | Compute / Prefill vs Ceiling | Decode / Bandwidth vs Ceiling | Key Disclosed Trade-off / Bound |
|---|---|---|---|
| **Ternary-Bonsai-2.5-27B** | `M=1024@4096`: **`328.6 TF`** (`59.0%` `OMMA557`); `gu` **`413.5 TF`** (**`430.2 TF` @ `M=512 = 77.2%` `OMMA557`**), `dn` `341.4 TF`, `gqkvg` `393.7 TF`, **`FA4 W16 2D-TMA D=256`: `208.0 TF` (`74.0%` `QMMA.SF` / `83.5%` live TDP roof, `+50.8%`)** | `tg64/tg128` RAW: **`93.48–93.56 tok/s` (`87.4%` strict GDDR7 MBU)**; `blk.64 MTP`: **`14.74→8.25 ms` (`1.79×`)** | `memcheck+synccheck+racecheck = 0`; `4/4 exact=true` (`math acc 81.7%→72.3%` from `gdn_o_gated` BF16 rounding) |
| **LoyalAI/Loyal-Puli-30B** | `puli_nvfp4_tma_gemm`: **`414.9 TF` (`74.5%` `OMMA557`)**; `FA4 w16_tma` (`muse_mfu_sm120.cubin`, `31` kernels): **`192.8 TF` 52L (`68.6%` `QMMA281`)**; `FA4_VTMA=2` opt-in **`170.6 TF`** | **`raw M=1 = 65.95–67.46 tok/s`** (`+78.5%` / `+86.0%` tool); `mlp_down` cold **`617 GB/s = 96.3%` GDDR7** | `12/12 exact=true` with bit-exact DP4A/IMMA (`PULI_W1_EXACT=1`); native FP8 KV fits `64K+df` (`1.13–1.19 GiB` free); `FA4_VTMA` stays opt-in |
| **Underdog-Bark-3.0-Pro NVFP4** | Isolated `FF2` (`M=4128`): **`458.7 TF` (`82.4%` of `557.0 TF`)**; **`B=32` enc: `289.0 TF` (`51.9%`, `17,164×` enc-RT)** | Opt-in `BarkPrecision::Nvfp4` (`full`: `418.29 MB`, `-42.2%`, `24.23 ms = 13,210×` RT; `ffn_only`: `518.17 MB`, `26.77 ms = 11,953×` RT) | Honest parity: `exact_ids=false` (`full cos=0.970743`, `ffn_only cos=0.978286`); `5/5` determ., `8/8` full `memcheck+synccheck = 0` across suite |
| **Underdog-Bark-3.0-Pro MXFP8** | Isolated `FF1` peak: **`236.98 TF` (`84.3%` of `281.2 TF`)**; **`B=32` enc (post-race-fix): `193.0 TF` (`68.6%` of `281.2 TF`)** | `bark_mbar_arrive_dep` fixes TMA `SYNCS.ARRIVE` race across all `73` kernels (`LDSM_LDS_AFTER_BAD=0`); **`33.00 ms = 9,698×` RT** | Default for exact parity: **`exact 48/48` (`"imprint"`)**, `B=1/8/32=true`, `5/5` determ. (zero race flips), full `memcheck+synccheck = 0` |
| **Underdog-Bark-3.0-Plus Native** | Isolated `Levels2` `FF1` peak: **`122.28 TF` (beats `cuBLASLt` pure `FP16.F16` `120.1 TF`)**; **`B=32` enc (post-race-fix): `115.3 TF` (`80.1%` of `144.0 TF`)** | `b100_l2_tma_128x128x64_4s_impl` + `bark_mbar_arrive_dep` + lossless `HMMA.F16.F16` Rel-Pos FA4, **`51.24 ms = 6,245×` RT** | Lossless `cos=0.997654`, **`exact 48/48` (`"infant"`)**, `B=1/8/32=true`, `5/5` determ., full `memcheck+synccheck = 0` |
| **Qwen4-35B-A3B-EXL3-v3-12GB** | `pp512`: **`2,367 tok/s` (`+12.1%`)**; `pp2048`: **`3,171` (`+4.5%`)** | `tg64 mtp=true`: **`88.79 tok/s` (`+25.9%`)**; `tg128`: **`83.66` (`+24.0%`)**; `m=1` attn `1.40×` | Vendored `6/6 REG:64 STACK:0` pure-SASS `EXL3 K=5/6` cubins (Apache-2.0); `verify` & `verify-prefill` PASS (`RC=0`, `4/5, 4/5`, `kl=0.0`), `3/3 exact=true` |
| **LoyalAI/Pack-of-Pups** | `pp4096`: **`10,269 tok/s` E2E (`117.9 TF`, `21.2% OMMA557` / `41.9% QMMA281`)** / **`10,645`** `wall - ple` (`+14.0%`, `L3 qsa_attn_tc 3.12×`, `qsa_indexer_scores_tc 14.8–23.3×`) | `tg64(mtp=true)`: **`123.45 tok/s` clean (`8.10 ms/tok`, `52.2%` GDDR7 MBU**; swapped mean `119.81 vs 117.26 = +2.2%`) | `4.113 GiB` RAM-mmap PLE (`0` NVMe); `vram_e=8,140` (`+40` experts); `Qwen4-EXL3` `verify-prefill` rank 3–5 tie (`kl=0.0, top1=true`) |
| **Inkling-2-Mini-LAMQ-8.9GB** | `pp4096`: **`5,460–5,462 tok/s` (`0.750s`, `53.5 TF`, `19.0% QMMA.SF`, `+24.5%` vs `4,388`)**; `pp512`: **`2,644–2,675`** (`+14%`) | `T=1` raw: **`79.0 tok/s` (`12.65 ms`, `+23.3%`)**; `lm8`: **`587 GB/s` (`91.3%` MBU)**; **`dspark K=3`**: **`1.74–1.75 ms`** -> **`109.5–110.0` JSON, `108.1–108.3` Rust, `100.0` math** | `100%` VRAM (`1.06–1.09 GiB` free); `exact=true` ALL; `verify` `memcheck+synccheck = 0` *(CUDA 13.5 `libsanitizer-collection.so` SIGSEGV on `LAMQ verify-prefill`, `0` CUDA errors)* |

### Pure-SASS `cubit`/`sasskit` Surgery Audit (Lock #25, `ptxas 13.5 V13.5.37`)

All 7 finalized post-Lock-#24 cubins (`bark=60`, `inkling2=76`, `lowbit=47`, `muse_mfu=31`, `puli_ternary=126`, `qwen4=87`, `ternary=124`) were live swapped-A/B/B/A tested against `ptxas 13.5` (`V13.5.37`). `Tier-A/B/y1s2` passes (`SGXT`, `R2UR Y0`, `y1s2-tighten`) produced `0%` to `+1.0%` regression on modern TMA/OMMA/QMMA/DP4A cubins, so **`OUT_DIR` stays pure `ptxas 13.5`** with zero `cubit` build-time dependency. Isolated **`reuse-inject` only** (`13` words changed, `reuse+14`, `Y0→1=11`, `0` op/bar/stall Δ) delivered a verified **`-4.02%` to `-4.46%` hot-L2 (`9.985 → 9.540–9.584 µs`) / `-3.27%` cold-L2 BIT-EXACT win** on `exl3_moe_2bpw_down_accum_kernel` (`~+0.15%` E2E; `memcheck`/`synccheck`/`racecheck = 0`, staged outside the repo).

*Lock #32 (wired into `crates/quant_lowbit/` + `crates/models/qwen4/`): Six vendored `REG:64, STACK:0, LOCAL:0` pure-SASS `cubit` `EXL3 K=5/K=6` dense cubins live under `crates/quant_lowbit/sass/exl3_dense_k56/` with Apache-2.0 `LICENSE` + `NOTICE` + `gen_exl3_dense_k56.py` (adapted from `kacper-daftcode/vLLM-Moet`'s `gen_exl3_dense_k7.py`), fused via `DenseCtaDesc` (`in_proj_qkv+z`, `q+k+v`, `shared_gu`, `lm_head`; `NEMOCHONK_EXL3_SASS=0` opt-out). Separate production CUDA engines **`Brotato R10`** (`1.824M SPS`) and **`AIGP R10`** (`22.27M` wall / `23.7M` printed SPS) remain untouched in their own directories (`aigp-cuda/` `0` content diffs vs `r10_ref/`); Lock #29 **`AIGP R11`** (`205 KB` staged patch only, prod untouched) verified **`22.33M → 23.35M` true wall SPS (`+4.54%`)**, `MEGA v3` `102.37 TF (36.4% QMMA281)`, `memcheck+synccheck = 0`.*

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
- `crates/quant_lowbit/` — Pluggable low-bit weight backends: `LAMQ` (`mt19937_signs`, RTR/FHT) & `EXL3` (`exl3_ngram_trellis`) with **55** `sm_120a` kernels (`BK=128` 3-stage TMA warp-spec `QMMA.SF`, `lb_st_cs_u4`, `lamq_{rtr,rtr2,lm8}_gemv_mr4`, `STACK:0`) plus **6** vendored Apache-2.0 pure-SASS `EXL3 K=5/K=6` dense cubins (`sass/exl3_dense_k56/`, `REG:64`, `DenseCtaDesc`)
- `crates/store/` — 3-tier VRAM / pinned DDR5 / `io_uring` `O_DIRECT` NVMe expert store + strictly VEX AVX2+FMA+F16C CPU NVFP4 lane
- `crates/runtime/` — `ModelRunner` trait, `#![forbid(unsafe_code)]` `CachePool`, `SharedGumbel`, `SuffixDrafter` (PLD), `DecodeGraphs`, `InferenceAffinity`
- `crates/server/` — Pure-Rust OpenAI (`/v1/chat/completions`, `/v1/audio/transcriptions`) + Anthropic (`/v1/messages`) HTTP/SSE server
- `crates/engine/` — NemoChonk-Nano (`Siphon-5090` V1/V3) runner, `nano_mfu_sm120.cu`, and `lamq_nano` CPU helper / bench
- `crates/models/{muse_glimmer,ternary_bonsai,inkling2,qwen4,bark_asr}/` — Flat, self-contained model runners (incl. `Loyal-Puli-30B` inside `muse_glimmer`, `EXL3` + `Pack-of-Pups` inside `qwen4`, and pure-Rust `.bark` LZMA+rANS inside `bark_asr`) + model-specific `sm_120a` cubins & parity/hillclimb examples
- `crates/vk_agx/` & `crates/amx_m1/` — Standalone Apple M1 Pro Omarchy Linux Vulkan Honeykrisp + zero-copy strided Dual-AMX backend
- `docs/` — [MULTI_MODEL_ARCHITECTURE.md](docs/MULTI_MODEL_ARCHITECTURE.md), [ARCHITECTURE.md](docs/ARCHITECTURE.md), [SPEC.md](docs/SPEC.md), [OMARCHY_PR.md](docs/OMARCHY_PR.md)

---

## License

[MIT](LICENSE) — *except `crates/quant_lowbit/sass/exl3_dense_k56/` (`gen_exl3_dense_k56.py` + 6 pre-assembled `.cubin`s), which is licensed under **Apache-2.0** (adapted from `kacper-daftcode/vLLM-Moet`'s `gen_exl3_dense_k7.py`; see [LICENSE](crates/quant_lowbit/sass/exl3_dense_k56/LICENSE) and [NOTICE](crates/quant_lowbit/sass/exl3_dense_k56/NOTICE)).*
