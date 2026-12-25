# nemochonk-5070

Custom Rust multi-model, multi-backend inference engine built around a Resin-inspired flat `ModelRunner` architecture — targeting **5 frontier LLM families + 1 ASR family (12+ verified checkpoints/quants)** (**VRAM-resident and VRAM+RAM models only**, plus flagship **NemoChonk-Nano**) on a **single 12 GB NVIDIA RTX 5070 (`sm_120a`) + 32 GB DDR5**, plus a **Vulkan Honeykrisp (`crates/vk_agx`) + Dual-AMX (`crates/amx_m1`)** backend for **Apple M1 Pro 32 GB (Omarchy Linux)**.

- **Auto-detecting CLI & HTTP server (`nemochonk`)**: `serve` (OpenAI `/v1/chat/completions`, `/v1/audio/transcriptions`, `/v1/models`, `/v1/token/encode` + Anthropic `/v1/messages` with SSE, reasoning, tool calls, prompt-cache stats), `transcribe`, `chat`, `bench`, `verify`, `verify-prefill`, `pack`, `reap-pack`.
- **Zero Python runtime, zero framework overhead, zero register spills**:
  - **RTX 5070 (`sm_120a`)**: **18** `.cu` sources (**41/41** release cubins: **35** built + **6** vendored pure-SASS `EXL3 K=5/K=6` `.cubin`s; **`BAD_SPILLS=0`** — only untouched legacy `bark_rel_fa4_qmma_tma_b128_mxfp8_kernel` `STK:256, LOCAL:0`; `bark_sm120` `166` funcs **`ARRIVE_ZERO=0, LDSM_LDS_AFTER_BAD=0`**, `qwen4` `103`, `lowbit` `57`), **0** `--use_fast_math`, **`EVEX_COUNT=0`** (strictly VEX AVX2+FMA+F16C for Arrow Lake), **0** Clippy warnings (`-D warnings`).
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
| **Ternary-Bonsai-2.5-27B** | `PTQ1_0` + `PQ2` + `OMMA.SF` TMA + `FA4 32K D=256` + **lossless `e4m7 v2` KV** + `TOPO=2` + **MTP `K=4`** | **`5,599–5,633 tok/s`** (`pp8192`) · **`5,189–5,262 tok/s`** (`23.1K–24.0K`, *prev. OOM in BF16!*) · `gu 430.2 TF` (`77.2%`), **`FA4 208.0 TF`** | **`93.5`** raw (`MEGAKERNEL=1`: **`76.17–76.28`, `+1.12%`**) · **`15.2K` `+9.8%` / `+7.5%` MTP** · **`18.7K` `+11.5%` / `+20.3%` MTP** · **`23.1K–24.0K` MTP `118.4–124.0`** · short `K=4` **`220.4` (`+2.72%`)** | **`ctx=25,789` (`+33.0%`, `-24.8%` KV VRAM)**; `e4m7 v2` **`0` bit errs (`14,274/14,274`)**, **better KL than BF16** (`0.002415/0.000226`), `memcheck+synccheck = 0`, `VRAM 1.21 GiB` @ `24K` |
| **Muse-Glimmer-1.5-30B-NVFP4** | NVFP4 + 2L PCIe stage + **`2×4` VEX-AVX2 `M_BLK=16` CPU F-split** + CUDA-graphed **DFlash2 `K=15`** | **`6,894 tok/s`** (`8K`; `433.5 TF = 75.7%` FFN MFU) · **`5,614 tok/s`** (`64K`; `FA4_VTMA=2` opt-in `170.6 TF`) | **`6.71–6.84 tok/s`** raw (`f=6144`; opt-in `f=12288`: **`7.41–7.64`, `+27.3%`**, `92.7%` ceil) · **`math K=15 52.20`** (`Adap+PLD 49.98`; opt-in `f=16384 MAX_M=1`: **`55.03`**) · `code 23.74 / json 25.53 / prose 21.51` | `verify-prefill cos=0.9996/0.9993` (`5/5, 4/5`), `EVEX_COUNT=0`, `memcheck+synccheck = 0`, `VRAM 1.15 GiB` |
| **LoyalAI/Loyal-Puli-30B** (100% VRAM) | Direct ternary (`6.48 GB`) + FP8 KV + **DFlash2 `K=15`** (`1.74 GiB`) | **`4,153`** (`pp512`, tie) · **`5,517`** (`pp2048`, **`+0.78%`** vs `5,475`) · **`5,673 tok/s`** (`pp8k`, tie) · **`4,572` `df` / `4,743` `nodf`** (`pp64k`) | **`65.95–67.46 tok/s`** raw `M=1` (`mlp_down` cold **`617 GB/s = 96.3%` GDDR7**) · **`df_k7` `+0.50%..+0.65%`** (`tool 165.95`, `math 153.99`, `py 105.16`, `json 94.87`) · **`df_k15`** (`tool 211.71`, `math 162.21`, `py 102.09`, `json 96.87`) | **`12/12 exact=true`**, `ORACLE` `top1=true`, `verify-prefill cos=0.9988/0.9988` (`4/5, 4/5`), `memcheck+synccheck = 0`, `VRAM 1.34 GiB` (`64K+df 1.13–1.19 GiB`) |
| **Qwen4-35B-A3B-NVFP4** | 30 GDN + 10 QSA FP4-KV + 256E NVFP4 MoE + `O_DIRECT` PLE + **1L MTP** | **`1,966–2,016`** (`pp512`) · **`3,899–3,907 tok/s`** (`pp2048`, PCIe Gen5-bound) | **`55.58 tok/s`** raw · **`68.97`** MTP (`json 85.0`, `rust 92.5`) | Oracle exact, 3/3 bit-exact, `verify`/`verify-prefill` PASS (`5/5, 4/5`, `kl=0.0`, Lock #27 re-verified), `memcheck+synccheck = 0`, `VRAM 1.21–1.36 GiB` |
| **Qwen4-35B-A3B-EXL3-v3-12GB** | EXL3 `mul1` + pure-SASS `K=5/K=6` + **2-bpw `v2/sk4/sk8` `auto` MoE** (`LTC256B`, `prmt+fma.f16x2`, `down_accum_v2 det_slots`, `DEC_STACK`, `PROMO=1`) | **`3,380–3,763`** (`pp2048`) · **`2,907–3,029 tok/s`** (`pp4096`) · cold `M=1` `gu` **`3.27×`**, pair **`2.38×`** (`71.39→29.99 us`) | **`98.0–99.8 tok/s`** `tg64` raw (**`+31.5%`**, peak `100.6`) · **`104.2–106.0 tok/s`** `tg64 mtp` (**`+27.5%`**, **`57.7%` MBU**) · **`103.4–104.7`** `tg128` · **`math 138.0 / json 110.4 / rust 110.2`** | `verify` PASS (`493`); `verify-prefill` PASS (`0.9904/0.9944`, `4/5, 4/5`, `kl=0/0`); **`3/3 exact=true`**; `memcheck+synccheck = 0`; `VRAM 1.23 GiB` |
| **LoyalAI/Pack-of-Pups** (`Qwen4-35B-A3B`) | Zero-unpack ternary 256E MoE + `OMMA` (`.L2::256B`) + `Q8_TMA_64` + `qsa_attn_tc` + **`4.113 GiB` RAM-mmap PLE** (`0` NVMe) | **`5,910`** (`pp512`) · **`10,647`** (`pp2048`) · **`10,798 tok/s`** E2E (`pp4096`) | **`120.26 tok/s`** `tg64` raw · **`123.44 tok/s`** `tg64(mtp=true)` (**`math 155.2, json 123.7, rust 124.5`**) · **`121.76`** `tg128` | `ORACLE 10/10`, **`3/3 exact=true`**, `verify`/`verify-prefill` PASS (`0.9907/0.9890`, `4/5, 5/5`, `kl=0/2e-10`), `memcheck+synccheck = 0`, `VRAM free 1.10 GiB` |
| **Inkling-2-Mini-26.4B** (Native) | NVFP4/MXFP8 + 9/12 core pinned + `pchunk=4096` + **3L DSpark** | **`4,395 tok/s`** (`pp4096`, `ctx=8192`; Lock #26 `3,914–4,239`) | **`30.2 tok/s`** raw · **`32.2` math, `48.3` JSON, `48.8` Rust** (`DSpark K=3` **`3.10 ms`**) | `ORACLE top1=true` (`5/5, 3/5–4/5`), `DSpark exact=true`, `verify`/`verify-prefill`/`memcheck = 0` PASS (Lock #26), `VRAM 1.40–1.45 GiB` |
| **Inkling-2-Mini-LAMQ-8.9GB** (100% VRAM) | LAMQ RTR + FP8 KV + 1-wave persistent `mid_fused_w4`/`rht_out_scatter_f32` + `sconv_static TPC=16` + bitwise `block_attn_res_2304` + Head FP16 `s_lut2` + **`Q4_G64` DSpark `K=3`** | **`2,754–2,792`** (`pp512`, **`+1.27%`**, peak `2,802`) · **`5,723–5,744 tok/s`** (`pp4096`, **`+3.83%`**, peak **`5,773`**) | **`79.5 tok/s`** `T=1` raw (up from `78.4`; peak `79.9`) · `tg64 K=0` `76.7–77.2` · **`tg64 K=3`: `math 100.23 / code 89.80 / prose 69.48`** | **`exact=true`**, `BAR2304` **`0/96` bitwise diffs**, `verify` (`92.80`) + `verify-prefill` (`0.9901/0.9967`, `5/5, 5/5`) PASS, `memcheck+synccheck = 0`, `VRAM free 1.01–1.12 GiB` |

### ASR Family (`crates/models/bark_asr/`)

| Model Variant | Format / Footprint | `10s` Graph | `60s` Graph | `B=32×10s` (Enc / Total) | Parity & Safety |
|---|---:|---:|---:|---:|---|
| **Underdog-Bark-3.0-Pro NVFP4** *(opt-in `full`, Lock #35)* | `OMMA.SF` (`O_DIRECT=1`, `o_dx=1.0`, `DEC_V2=1`, `RELK_N64=1`, `418.29 MB`) | `3.79–3.81 ms` (`2,624–2,636×`) | **`11.06 ms` (`5,425× RT`)** · `55.15s_graph`: **`10.61 ms` (`5,200× RT`)** | `18.31–18.48 ms` (**`291.6–294.2 TF`**) / **`21.18–21.38 ms = 14,970–15,110× RT`** (`dec -13.9%`) | `cos=0.970743` (`fa4_f16`: `0.973621`), `exact_ids=false`, `5/5` determ., `memcheck+synccheck = 0` |
| **Underdog-Bark-3.0-Pro NVFP4** *(**exact** `smart ffn,conv+skip23`)* | Selective NVFP4+MXFP8 (`658.69 MB`, faster & smaller than MXFP8!) | `4.26 ms` (`2,347×`) | `55.15s_graph`: **`11.85–11.92 ms` (`4,628–4,653× RT`)** | `26.61 ms` / **`29.23–29.34 ms = 10,907–10,947× RT`** | `cos=0.995654` (`max_abs=0.746`), **`exact 48/48` (`"imprint"`)** `10s/B1/B8/B32`, `5/5` determ. |
| **Underdog-Bark-3.0-Pro NVFP4** *(**exact** `smart rht16+ffn,conv`)* | `RHT-16` + selective NVFP4/MXFP8 (`656.09 MB`, faster & smaller than MXFP8!) | `4.26 ms` (`2,346×`) | `55.15s_graph`: **`11.84–11.88 ms` (`4,642–4,657× RT`)** | `26.70 ms` / **`29.37–29.46 ms = 10,862–10,897× RT`** | `cos=0.996391` (`max_abs=0.510`), **`exact 48/48` (`"imprint"`)** `10s/B1/B32`, `5/5` determ., `memcheck+synccheck = 0` |
| **Underdog-Bark-3.0-Pro MXFP8** *(default exact parity, Lock #35)* | `b100_mxfp8_tma_bk64_impl` + `fa4_f16` + `grid_barrier_1hop` + `DEC_V2` (`723.73 MB`) | **`3.74 ms` (`2,671–2,673× RT`)** | **`12.80 ms` (`4,687× RT`)** · `55.15s_graph`: **`12.30–12.36 ms` (`4,464–4,482× RT`)** | `27.96–28.21 ms` / **`30.82–30.95 ms = 10,338–10,382× RT`** (best `10,427×`, `dec -10.4%`) | `cos=0.998458`, **`exact 48/48` (`"imprint"`)**, `B=1/8/32=true`, `5/5` determ., `memcheck+synccheck = 0` |
| **Underdog-Bark-3.0-Pro Native** | BF16 (`1,254.11 MB` weights) | `10.63 ms` (`941× RT`) | `33.82 ms` (`55.15s`, `1,601× RT`) | `96.42 ms` (`55.9 TF`) / `2,052×` RT | `cos=0.999927`, **`exact 48/48` (`"imprint"`)**, `B=1/8/32=true`, full `memcheck+synccheck = 0` |
| **Underdog-Bark-3.0-Plus Native** *(Lock #35)* | Lossless `Levels2` FP16-ACC + `grid_barrier_1hop` + `DEC_V2`, `.bark` (`751.54 MB`) | `5.72–5.73 ms` (`1,744–1,748×`) | **`16.47 ms` (`3,643× RT`)** · `55.15s_graph`: **`15.91–16.00 ms` (`3,446–3,466× RT`)** | `47.51–47.78 ms` / **`50.14–50.28 ms = 6,364–6,382× RT`** (`dec -9.4%`) | `cos=0.997654`, **`exact 48/48` (`"infant"`)**, `B=1/8/32=true`, `5/5` determ., `memcheck+synccheck = 0` |
| **Underdog-Bark-3.0-Plus MXFP8** *(Lock #30 pre-fix baseline)* | `b100_mxfp8_tma_bk64_impl` + `fa4_f16` | `3.73 ms` (`2,680× RT`) | `6.39 ms` (`55.15s` eager) | `27.68 ms` (`194.7 TF = 69.2%`) / `32.76 ms = 9,768×` RT | `cos=0.998167`, **`10s exact 48/48` (`"infant"`)**, `B=1=true`, `B=8/32 item0_exact=false` |

### Verified RTX 5070 (`GB205`, 48 SMs, 48 MiB L2) Roofline Proof Table

*Measured silicon ceilings (`gb205_probe` / `probe_tma_ceil`): **`557.0 TF`** `OMMA.SF` (**`574.3 TF`** pure TMA peak), **`281.2 TF`** double-rate `QMMA.SF`, **`284.0 TOPS`** `IMMA`, **`141.4–144.0 TF`** `HMMA`, **`642.7 GB/s`** GDDR7 (**`637.0 GB/s`** `ld16+evict_first`), **`76.5 GB/s`** shared DDR5+PCIe, **`53.8 GB/s`** PCIe Gen5 x16 H2D.*

| Model | Compute / Prefill vs Ceiling | Decode / Bandwidth vs Ceiling | Key Disclosed Trade-off / Bound |
|---|---|---|---|
| **Ternary-Bonsai-2.5-27B** | `M=1024@4096`: **`328.6 TF`** (`59.0%` `OMMA557`); `gu` **`413.5 TF`** (**`430.2 TF` @ `M=512 = 77.2%` `OMMA557`**), `dn` `341.4 TF`, `gqkvg` `393.7 TF`, **`FA4 W16 2D-TMA D=256`: `208.0 TF` (`74.0%` `QMMA.SF` / `83.5%` live TDP roof, `+50.8%`)** | `tg64/tg128` RAW: **`93.48–93.56 tok/s` (`87.4%` strict GDDR7 MBU)**; `blk.64 MTP`: **`14.74→8.25 ms` (`1.79×`)** | `memcheck+synccheck+racecheck = 0`; `4/4 exact=true` (`math acc 81.7%→72.3%` from `gdn_o_gated` BF16 rounding) |
| **LoyalAI/Loyal-Puli-30B** | `puli_nvfp4_tma_gemm`: **`414.9 TF` (`74.5%` `OMMA557`)**; `FA4 w16_tma` (`muse_mfu_sm120.cubin`, `31` kernels): **`192.8 TF` 52L (`68.6%` `QMMA281`)**; `FA4_VTMA=2` opt-in **`170.6 TF`** | **`raw M=1 = 65.95–67.46 tok/s`** (`+78.5%` / `+86.0%` tool); `mlp_down` cold **`617 GB/s = 96.3%` GDDR7** | `12/12 exact=true` with bit-exact DP4A/IMMA (`PULI_W1_EXACT=1`); native FP8 KV fits `64K+df` (`1.13–1.19 GiB` free); `FA4_VTMA` stays opt-in |
| **Underdog-Bark-3.0-Pro NVFP4** | Isolated `FF2`: **`458.7 TF` (`82.4%` of `557.0 TF`)**; **`B=32` enc: `18.31–18.48 ms` (`291.6–294.2 TF`)** | Lock #35 `DEC_V2=1` (`dec -13.9%`): **`21.18–21.38 ms = 14,970–15,110×` RT** | `full` (`418.29 MB`, `exact_ids=false`); exact `48/48` `smart` Pareto (`656–659 MB`, **`10,862–10,947×`**) beats `Pro MXFP8` on speed & VRAM |
| **Underdog-Bark-3.0-Pro MXFP8** | Isolated `FF1` peak: **`236.98 TF` (`84.3%` of `281.2 TF`)**; `B=32` enc: `27.96–28.21 ms` | Lock #35 `DEC_V2=1` (`dec -10.4%`): **`30.82–30.95 ms = 10,338–10,382×` RT** (best `10,427×`) | Default exact parity: **`exact 48/48` (`"imprint"`)**, `ARRIVE_ZERO=0, LDSM_LDS_AFTER_BAD=0`, `5/5` determ., `memcheck+synccheck = 0` |
| **Underdog-Bark-3.0-Plus Native** | Isolated `Levels2` `FF1`: **`122.28 TF`**; `B=32` enc: `47.51–47.78 ms` | Lock #35 `DEC_V2=1` (`dec -9.4%`): **`50.14–50.28 ms = 6,364–6,382×` RT** | Lossless `cos=0.997654`, **`exact 48/48` (`"infant"`)**, `5/5` determ., `memcheck+synccheck = 0` |
| **Qwen4-35B-A3B-EXL3-v3-12GB** | Cold `M=1` `gu` **`57.28→17.52 us (3.27×)`**, pair **`71.39→29.99 us (2.38×)`**; `pp2048 3,380–3,763`, `pp4096 2,907–3,029` | **`tg64 raw 98.0–99.8 (+31.5%, peak 100.6)`**, **`tg64 mtp 104.2–106.0 (+27.5%, 57.7% MBU)`**, **`tg128 103.4–104.7`** | `LTC256B`, `prmt+fma.f16x2`, `sk4/sk8 auto`, `down_accum_v2 det_slots`, `DEC_STACK`, `PROMO=1`; `3/3 exact=true`, `kl=0` |
| **LoyalAI/Pack-of-Pups** | `pp4096`: **`10,798 tok/s`**; `OMMA gu_v3 +14.6%..+16.6%`, `dn_v3 +4.0%..+9.9%` | **`tg64 raw 120.26 / mtp 123.44 / tg128 121.76`** | `4.113 GiB` RAM-mmap PLE (`0` NVMe); `PUPS_HYBRID_CPU_EXPERTS` kept opt-in default-OFF (`48.2 us` DDR5 vs `15.9 us` PCIe) |
| **Inkling-2-Mini-LAMQ-8.9GB** | **`pp512 2,754–2,792 (+1.27%)`**; **`pp4096 5,723–5,744 (+3.83%, peak 5,773)`** | **`T=1 79.5`** (`Head 0.61 ms`); `tg64 K=3`: **`math 100.23 / code 89.80 / prose 69.48`** | `100%` VRAM (`1.01–1.12 GiB` free); 1-wave `mid_fused_w4`/`rht_out_scatter_f32`, `BAR2304 0/96` diffs, `sconv_static TPC=16`, `memcheck+synccheck = 0` |

### Lock #35 — "The 5-Wall Conquest" (`#460`, `#462`, `#464`, `#466`, `#472`, `#474`)

- **Wall #1 — `Inkling-2-Mini-LAMQ-8.9GB` (`#460`, `#474`)**: `pp4096` **`5,512 → 5,723–5,744 tok/s (+3.83%, peak 5,773.24)`**, `pp512` **`2,719 → 2,754–2,792 (+1.27%)`**, `T=1` **`78.4 → 79.5`** (V16/17 `79.9`), `tg64 K=3` `math 100.23 / code 89.80 / prose 69.48`. Wins: Head exact FP16 `s_lut2` (`rtr2 -31.3%`, `rtr1p5 -31.8%`), exact 1-wave persistent `mid_fused_w4` (`WC=96`, `-6.90 ms`) and `rht_out_scatter_f32` (`SC=144, RB=1` + `float4` `LDS.128`, `-6.09 ms`), `uint4` `combine_top8`, register sliding-window `sconv_static` (`SCONV_TPC=16`), GB205 `nvfp4_moe_omma` threshold `16→4`, bitwise-exact `block_attn_res_2304_s{2..6}q{1,4}` (**`0/96` diffs**, `1.14×–1.49×`), `controller_mix_tc`, `controller_norm`, `copy_strided_bf16`, `304 KiB` VRAM reclaimed. `memcheck+synccheck = 0`.
- **Wall #2 — `Underdog-Bark-3.0` (`#462`, `#474`)**: Fixed latent Lock #33 `mbarrier.arrive [0x0]` bug (`bark_mbar_arrive_dep` dual-predicated arrive → **`ARRIVE_ZERO=0, LDSM_LDS_AFTER_BAD=0`**), recovered `Pro MXFP8` `+0.65 ms` (reverted `pol_l2_keep()` on `layernorm_*_d1024*`), bumped `bark_mel_norm_fast_kernel` `s_x[1024→1088]` (`-0.22 ms` FE). **`Pro NVFP4 full`** (`418.29 MB`, `O_DIRECT=1, o_dx=1.0, DEC_V2=1, RELK_N64=1`) hits **`21.18–21.38 ms = 14,970–15,110× RT`** (`291.6–294.2 TF` enc, `dec -13.9%`, `55.15s_graph 10.61 ms = 5,200×`, `cos=0.9707` / `fa4_f16 0.9736`). **New exact `48/48 "imprint"` NVFP4 Pareto champions** (`BARK_NVFP4_MODE=smart`, faster AND smaller than `Pro MXFP8`!): **`smart ffn,conv+skip23`** (`658.69 MB`, `cos=0.995654`, exact `10s/B1/B8/B32`, **`29.23–29.34 ms = 10,907–10,947× RT`**, `55.15s_graph 4,628–4,653×`) and **`smart rht16+ffn,conv`** (`656.09 MB`, `cos=0.996391`, `max_abs=0.510`, exact `10s/B1/B32`, **`29.37–29.46 ms = 10,862–10,897× RT`**, `55.15s_graph 4,642–4,657×`). `Pro MXFP8` **`30.82–30.95 ms (10,338–10,382×, best 10,427×, dec -10.4%)`**; `Plus Native` **`50.14–50.28 ms (6,364–6,382×, dec -9.4%)`**. All 5 modes `5/5` bit-identical, `memcheck+synccheck = 0`.
- **Wall #3 — `Ternary-Bonsai-2.5-27B` & Long-Context Primitives (`#464`, `#474`)**:
  - **Default-ON lossless 4-tok `uint4`-coalesced `e4m7 v2` KV (`NEMOCHONK_KV_CODEC=e4m7|off|eg`) + `FA4 32K` (`GQA_IMMA_MAX_TILES=512`, `+32.75 MiB`)**: **`0` bit errors (`14,274/14,274`)**, **better KL than BF16** (`0.002415/0.000226`), **`-24.8%` KV VRAM → `+33.0%` max ctx (`19,392 → 25,789` w/ MTP)**, isolated `D=256` decode **`1.71×–2.01×`** (`4K..64K`), E2E **`15.2K` `+9.76%` / `+7.50%` MTP**, **`18.7K` `+11.46%` / `+20.33%` MTP**, **`23.1K–24.0K` E2E (`5,189–5,262` prefill, `118.4–124.0` MTP decode, `1.207 GiB` VRAM free — prev. OOM in BF16!)**, short-ctx MTP `+2.72%` (`220.4`).
  - **Default-ON `GpuTopology::fast_sm_order()` (`BONSAI_R2_TOPO=2`, `0|1|2`, GPC3 latency-first)**: `bonsai_decode_megakernel --no-mtp` **`75.32 → 76.17–76.28 tok/s (+1.12%)`**.
  - **Opt-in default-OFF** (honest calibration): `NEMOCHONK_KV_CODEC=eg` (`pass=true`, extra buf), `NEMOCHONK_DSA_TAKE128` / `NEMOCHONK_DSA_QMMA_OPT` (`memcheck+synccheck=0`, slower at `rows=32` due to `merge4/12` efficiency & `opt_bias=0` cold fallback), `NEMOCHONK_ATTN_OPT` (`pass=true`, `903→352 tok/s` cold fallback), `NEMOCHONK_DIRECT_LAUNCH` (tie `75.45 vs 75.46`).
- **Wall #4 — `Qwen4-EXL3-v3-12GB` + `Muse-Glimmer-1.5-30B` + `Pack-of-Pups` (`#466`, `#474`)**:
  - **`Qwen4-EXL3-v3-12GB`**: Default-ON `EXL3_MOE_DEC_V2=1`, `EXL3_MOE_DEC_SK2=auto` (`n<=3: sk8, n>=4: sk4`), `EXL3_DEC_STACK=1`, `EXL3_DECODE_PROMO=1`, `EXL3_PROMOTE_PER_LAYER=4` (`LDG.E.NA.LTC256B.128`, `prmt+fma.f16x2`, `down_accum_v2 det_slots`, fixed `cuEventDestroy_v2` Drop-order segfault): cold `M=1` **`gu 57.28→17.52 us (3.27×)`**, pair **`71.39→29.99 us (2.38×)`**; E2E **`tg64 raw 75.87→98.0–99.8 (+31.5%, peak 100.6)`**, **`tg64 mtp 81.70→104.2–106.0 (+27.5%, 57.7% MBU)`**, **`tg128 103.4–104.7`**, `math 138.0 / json 110.4 / rust 110.2` (`3/3 exact=true`), `pp2048 3,380–3,763`, `pp4096 2,907–3,029`. (`EXL3_COLD_RING=0` default.)
  - **`Muse-Glimmer-1.5-30B`**: `2×4` VEX-AVX2 (`EVEX_COUNT=0`) + `M_BLK=16` `cpu_fsplit` (`73.4 GB/s` cold DDR5 `M=1`, `2.20×` @ `M=32`) + `MUSE_CPU_SPLIT_MAX_M`; default `f=6144` `M=1 6.71–6.84`, `math K=15 52.20`; opt-in `f=12288` **`M=1 7.41–7.64 (+27.3% vs GPU, 92.7% ceiling)`**, `f=16384 MAX_M=1` **`math K=15 55.03`**.
  - **`Pack-of-Pups`**: `pp4096 10,798`, **`tg64 raw 120.26 / mtp 123.44 / tg128 121.76`**, `3/3 exact=true`; opt-in `PUPS_HYBRID_CPU_EXPERTS` (`crates/models/qwen4/src/pups_cpu.rs`) default-OFF (`48.2 us` DDR5 unpack vs `15.9 us` PCIe).
- **Wall #5 — External Prod RL Engines (`#472`, `#474`, untouched by this repo commit)**: Live prod binaries promoted with zero R13 env vars (`memcheck+synccheck = 0`, `nan=0`): **`AIGP R13`** (`puffer_aigp_r8`, register-resident `quad_step_legacy_r13_impl`, `step 493.45→112.81 us = 4.374×`) `obs_mode=2` **`20.94→34.81–34.90M true SPS (+66.2%..+66.6%)`**, `obs_mode=1` **`21.82→36.45–36.51M (+66.8%..+67.0%)`**; **`Brotato R13`** (`puffer_v55_r7b`) `slow`/`reset` hot-body shrink **`33.5×`/`51.6×`**, `5/6` env kernel wins (`reset -20.6%`), **`2.806–2.818M`** @ `mb=8192` (**`3.1M` panel** @ `mb=16384`).

### Lock #34 — Opus 5.6 All-12+ SM120 Alpha + GB205 Silicon Truth Calibration (`#430`, `#433`, `#435`, `#437`, `#439`, `#441`, `#443`)

- **GB205 Silicon Truth (`RTX 5070`, 48 SMs / 48 MiB L2 / 250 W TDP, `#430`)**:
  - **Topology & L2**: 5 GPCs with harvested `GPC0` (8 SMs / 4 TPCs; `GPC1..4` = 10 SMs / 5 TPCs; `smid = 10*tpc + 2*gpc + sm`). Read caps per GPC (`~267 B/clk`) give `GPC0` **`+13.8%` RD BW/SM** (`30.40 vs 26.72`); store caps per TPC (`32.0 B/clk/TPC`). Light-load L2 latency is **non-monotonic** (`GPC3` `294–316 clk` vs `GPC1` `333–354 clk`, **`59.6 clk / 21.8 ns` spread**).
  - **2 MiB coloring & L2 hints**: No strong 2 MiB color cliff (`800` subsets Gaussian `p10=-0.010, p90=+0.010`, `10/10 cudaMalloc(46 MiB) = 0.000` miss) → `L2ColoredArena` stays opt-in (`NEMOCHONK_L2_COLOR=1`). `ev_norm+ef = 0.000` miss (`4..40 MiB`), while hintless `noalloc` hot or `ev_norm` + hintless/`ev_unch` stream misses `0.97–1.00`. **`.L2::256B`** wins on wide contiguous streams (e.g. Pups `GU_v3` `W=64B +14.6%`), and **loses `-22.6% / -26.2%`** on narrow random gathers (`W=32/64 B`). L2 row-width chip cap is **`~20.2–21.3 req/clk`** (`W=32 B` cliffs at 24 SMs → keep `W >= 64 B`).
  - **Atomics, barriers, SMEM, I-cache, TDP, launch**: Scalar `atomicAdd` = `412–417 GB/s` vs **`red.v4.f32 = 1,444 GB/s (3.46×)`** and **`red.noftz.v8.f16/bf16 = 1,423–1,441 GB/s (6.9× elem)`**. 1-hop `u64` AR peaks at **`ASTR=512 B` (`1,603 clk`)** while `4096 B` regresses **`+19%` (`1,910 clk`)** and `8192 B` `+44%`. `st.relaxed` (`580–605 clk`) beats `st.release` (`1,065–1,105 clk`, `1.83×`). `LDS.128`/`STS.128`/`exch.b128`/`red.u32` = **`4.00 clk/warp-op`**; SMEM `red.u64` = **`16.35/16.31/96.00` (banned)**. I-cache cliffs: **`64 KB` cold preload** (`+259 clk/KB`) and **`112 KB` warm loop** (`→ 4.00 clk/in` at `144 KB+`). `250 W` TDP (`5.21 W/SM`) never tripped `0x4` (`SwPowerCap`; 2.0 s 16w/SM peak **`211.1 W, 48°C, 2923 MHz`**, `0x400` `Reliability` only). Under CPU load, `direct cuLaunchKernel` (`1.28 us` disp) beats `cudaLaunch` (`1.42 us`) and `graph+set` (`1.99 us`, **`+55%` slower**).
- **Core Infrastructure (`crates/cuda/`, `crates/kernels/`, `crates/engine/`, `#433`)**:
  - Added `common.cuh` SM120 PTX toolkit, `L2ColoredArena` (`vmm.rs`, opt-in `NEMOCHONK_L2_COLOR=1`), `GpuTopology` (`topology.rs`), `DirectLauncher<A>` (`CU_LAUNCH_PARAM_BUFFER_POINTER`), and `NvmlTelemetry` (`telemetry.rs`).
  - `nano_mfu_sm120` `q4_g64_gemv_bf16` (`v8.b32`): **`23.19 → 17.68 us (+31.2%, 406.9 → 533.8 GB/s)`** (`cos=1.0000000`). `rtr_moe_w1_relu2 +1.7%`, `rtr_moe_w2_accum` (`red.v4.f32`) `+0.5%`.
  - `dsa_mqa_merge_take128_kernel` (`ATOMS.EXCH.128`, opt-in): **`B=8 s=16: +77.5%` (`4.57 → 2.58 us`)**, **`B=8 s=32: +20.1%` (`4.60 → 3.83 us`)**.
  - `attn_sm120` GQA prefill (`n_q=64, n_kv=4, GQA=16`): default **`+5.8%..+6.6%`** (`T=1024: 498.15 → 471.01 us`, `T=256: 76.63 → 71.89 us`, `cos=1.0000000`); opt-in optimistic 1-pass **`+9.6%..+16.7%`** (`T=1024: 456.04 us`, `T=256: 65.99 us`, extreme-spike fallback `nan_diff=0`).
  - Bit-exact lossless KV codecs (`attn_sm120.cu`, exponent bug fixed): **`e4m7`** (`0/4.19M` mismatch, `32k: 14.37 → 6.96 us =` **`2.064×`**, `1204.6 GB/s` eff) and Bidirectional Exp-Golomb **`EG`** (`0/1.57M` mismatch across all 3 paths, **`128k: 54.49 → 45.09 us = 1.208×`**, fast-only **`1.296×`**).
- **`Underdog-Bark-3.0` (`#439`, `#443`)**: `grid_barrier_1hop` + `uint4` (`64 B/row` L2, 4× fewer requests) + `656 B` bank-free SMEM + transposed `win_*` + `UNROLL_K=1,1,2` + interleaved `dp4a` loads cut decoder latency **`-46.6%..-48.1%`** at `B=8/32` (**40/40 workload cells improved!**):
  - **`Pro MXFP8`** (default exact parity, `exact 48/48 "imprint"`, `cos=0.998458`, `5/5` det): `B=32` **`31.06–31.17 ms = 10,266–10,303× RT`** (`+6.3%`, `dec 4.14 → 2.21 ms`), `B=8` **`7,672× RT` (`+16.8%`)**, `55.15s_eager` **`4,478× RT` (`+6.3%`)**, `10s_graph` **`2,688× RT`**.
  - **`Pro NVFP4 full`** (opt-in, `cos=0.970743`, `exact_ids=false`, `5/5` det): `B=32` **`22.05–22.09 ms = 14,486–14,512× RT`** (`+10.3%`, `dec 4.67 → 2.47–2.49 ms`), `B=8` **`9,492× RT` (`+23.9%`)**. (`ffn_only`: `B=32` `24.75 ms = 12,930× RT`, `B=8` `9,060× RT`.)
  - **`Plus Native`** (`exact 48/48 "infant"`, `cos=0.997654`, `5/5` det): `B=32` **`49.78–50.09 ms = 6,388–6,428× RT`** (`+2.9%`, `dec 3.60 → 1.91 ms`), `B=8` **`5,180× RT` (`+10.5%`)**.
- **`Qwen4-35B-A3B-EXL3-v3-12GB` & `LoyalAI/Pack-of-Pups` (`#435`, `#443`)**:
  - EXL3 MoE (L2-flushed isolated): **DN `+80.9%..+89.3%`** (`5 CTAs/SM`, `red.v4.f32`, `29.3 KB`), **GU `+7.8%..+9.9%`** (`3 CTAs/SM`, `2-LDS` funnelshift, `62.9 KB`), **combined `+33.0%..+34.5%`**. Swapped A/B/B/A warm `B1/B2` vs `A2`: `pp512/pp2048/pp4096` **`+7.6% / +8.4% / +6.7%`** (`tg64 +1.1%`; honest cold single-shot variance noted above), `verifier-mega` **`tg64(mtp=true) = 88.94 tok/s`**.
  - Pack-of-Pups (L2-flushed isolated): OMMA **`gu_v3 +14.6%..+16.6%`**, **`dn_v3 +4.0%..+9.9%`**, `QSA evict_normal` **`+1.3%..+1.6%`**. `verifier-mega`: **`pp4096 = 10,725.68 tok/s`** (`kl=0, 4/5, 5/5`, `3/3 exact=true`).
- **`Inkling-2-Mini-LAMQ-8.9GB`, `Ternary-Bonsai-2.5-27B`, `Loyal-Puli-30B`, `Muse-Glimmer-1.5-30B` (`#437`, `#443`)**:
  - Zero scalar `atomicAdd`s, `>108 KB` I-cache violations **`5 → 0`** (`puli 240→54, 116→27, 101→19.5 KB`; `inkling2 mid_fused_w4 127.8→55.8 KB`, `dedup4 123.9→90.1 KB < 112 KB`).
  - `Inkling-2-LAMQ`: `pp512` **`+2.18%` (`2,735`)**, `pp4096` **`+1.05%` (`5,553`)**, `DSpark K=3 exact=true` (`json 109.94`, `rust 108.18`).
  - `Ternary-Bonsai`: dropped `.L2::256B` on `224 B` rows (`-2.22%` regression fixed), `pp8192` **`+0.25%` (`5,633`)**, `BONSAI_R2_MEGAKERNEL=1` **`+0.39%` (`73.54–73.65`)**.
  - `Loyal-Puli`: `pp2048` **`+0.78%` (`5,517`)**, `df_k7` **`+0.50%..+0.65%`** (`12/12 exact=true`). `Muse-Glimmer`: `pp8k`/`pp64k` tie (`0.00% / -0.05%`).
- **Global Verification (`#443`)**: **`41/41`** release `.cubin`s `BAD_SPILLS=0` (`ldl_stl_funcs=0`), **`0`** `--use_fast_math`, `bark_sm120` `LDSM_LDS_AFTER_BAD=0`, `clippy --workspace --all-targets -- -D warnings = 0`, all `memcheck=0` + `synccheck=0`.

### Pure-SASS `cubit`/`sasskit` Surgery Audit (Lock #25, `ptxas 13.5 V13.5.37`)

All 7 finalized post-Lock-#24 cubins (`bark=60`, `inkling2=76`, `lowbit=47`, `muse_mfu=31`, `puli_ternary=126`, `qwen4=87`, `ternary=124`) were live swapped-A/B/B/A tested against `ptxas 13.5` (`V13.5.37`). `Tier-A/B/y1s2` passes (`SGXT`, `R2UR Y0`, `y1s2-tighten`) produced `0%` to `+1.0%` regression on modern TMA/OMMA/QMMA/DP4A cubins, so **`OUT_DIR` stays pure `ptxas 13.5`** with zero `cubit` build-time dependency. Isolated **`reuse-inject` only** (`13` words changed, `reuse+14`, `Y0→1=11`, `0` op/bar/stall Δ) delivered a verified **`-4.02%` to `-4.46%` hot-L2 (`9.985 → 9.540–9.584 µs`) / `-3.27%` cold-L2 BIT-EXACT win** on `exl3_moe_2bpw_down_accum_kernel` (`~+0.15%` E2E; `memcheck`/`synccheck`/`racecheck = 0`, staged outside the repo).

*Lock #32 (wired into `crates/quant_lowbit/` + `crates/models/qwen4/`): Six vendored `REG:64, STACK:0, LOCAL:0` pure-SASS `cubit` `EXL3 K=5/K=6` dense cubins live under `crates/quant_lowbit/sass/exl3_dense_k56/` with Apache-2.0 `LICENSE` + `NOTICE` + `gen_exl3_dense_k56.py` (adapted from `kacper-daftcode/vLLM-Moet`'s `gen_exl3_dense_k7.py`), fused via `DenseCtaDesc` (`in_proj_qkv+z`, `q+k+v`, `shared_gu`, `lm_head`; `NEMOCHONK_EXL3_SASS=0` opt-out). Separate production CUDA engines (untouched by this repo commit) shipped Lock #34 **R12** (`#441`, `#443`): **`AIGP R12`** (`100.66M`, `22.67M → 23.49M` true SPS, `+3.64%`; `verifier-mega 23.53M vs 22.75M`) and **`Brotato R12`** (`12M: 2.800M → 2.829M`, `+1.04%`; `6M: 1.733M → 1.754M`, `+1.21%`), both `memcheck+synccheck = 0`.*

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
- `crates/cuda/` — Raw `libcuda.so.1` Driver API wrapper (streams, events, pinned/mapped memory, 2D TMA, PDL `launch_ex`, `DirectLauncher` packed-buffer `cuLaunchKernel`, opt-in `L2ColoredArena` `NEMOCHONK_L2_COLOR=1`, `GpuTopology`, `NvmlTelemetry`, CUDA graphs, 1 GiB / 4 GiB safety floors)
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
