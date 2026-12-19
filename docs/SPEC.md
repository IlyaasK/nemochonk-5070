# Siphon-5090 & Mistral 5 / NemoChonk-Nano-95B-A7B-Preview — Exact Specification

Code-verified specification. Every formula, constant, layout, and tensor name below was read from source or checkpoint metadata, not inferred.

## 0. Sources, revisions, verification artifacts

| Source | Revision | Use |
|---|---|---|
| `hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090` | `8d90b7b0b6c396599487fa00c046d01451cd57bf` | checkpoint metadata, `params.json` (identical to `mistralai/NemoChonk-Nano-95B-A7B-Preview`, sha256 `71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297`), `siphon_quant.json` (sha256 `338b479643f9369b50156fd447c6009bf8b28a794dc9965cf3e41d172be36c26`), safetensors headers |
| `hxyulin/siphon-engine` | `f07100d40db12eddd829305e65a18bb2ff738fad` | authoritative Siphon format, packer, runtime/kernels, MTP, tokenizer/chat renderer |
| `hxyulin/laminar` | `4a192cc8febe2945d0b1da3ffd1d1e5be161a661` | `stdlib/mistral5.lam` reference CUDA/Metal kernels |
| `mistral/Mistral5-NemoChonk-Preview` | `16916ca8d880553d3fa46e40715654c1b6d2f2c3` | official Mistral vLLM implementation (forward math, wide residual, MoE, GDP, DSA indexer, MTP) |
| `ggml-org/llama.cpp` | master `87a9305f08205364d0b1c3fcee77ef72f6477501` | `src/models/nemochonk.cpp`, `conversion/nemochonk.py` |

Checkpoint metadata: Siphon-5090 has 8 shards, `model.safetensors.index.json` `metadata.total_size = 33229258174` bytes; headers contain **1,528 tensors**; `model-00001` holds 1410 tensors, shards 2–8 hold 14/18/16/18/18/16/16 tensors. No vision-encoder tensors are present in Siphon-5090 (text-only distillation of the 95B-A7B-A-VL-Preview predecessor); MTP is embedded.

## 1. Architecture and exact parameter mapping

`params.json` (full exact file):

```json
{
  "dim": 3072,
  "n_layers": 72,
  "head_dim": 256,
  "hidden_dim": 12288,
  "n_heads": 16,
  "n_kv_heads": 1,
  "rope_theta": 10000.0,
  "norm_eps": 1e-05,
  "vocab_size": 262144,
  "tied_embeddings": false,
  "max_position_embeddings": 1048576,
  "ragged_attention": null,
  "nope": "nope",
  "softmax_tanh_gating": null,
  "llama_4_scaling": null,
  "q_lora_rank": null,
  "qk_rope_head_dim": null,
  "qk_nope_head_dim": null,
  "kv_lora_rank": null,
  "v_head_dim": null,
  "ssmax_scaling": false,
  "lerope": false,
  "dsa": {
    "topk": 2048,
    "n_heads": 4,
    "head_dim": 128,
    "rope_head_dim": 0,
    "match_nope": true,
    "ssmax_scaling": false,
    "norm_eps": 1e-06,
    "sharing": "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off",
    "fp8_indexer": true,
    "fp8_kv_cache": true
  },
  "yarn": null,
  "kv_sharing": null,
  "moe": {
    "expert_parallel": 1,
    "expert_model_parallel": 1,
    "route_every_n": 1,
    "first_k_dense_replace": 0,
    "num_experts": 512,
    "num_experts_per_tok": 10,
    "num_expert_groups": 1,
    "num_expert_groups_per_tok": 1,
    "routed_scale": 3.16,
    "expert_hidden_dim": 4096,
    "num_shared_experts": 1,
    "expert_latent_dim": 768,
    "expert_latent_rms_norm": true,
    "shortcut_moe_pos1": true,
    "experts_fake_quant": "mxfp4",
    "renorm_strategy": "NORMALIZED_SIGMOID",
    "use_load_balancing_bias": true,
    "router_bias_space": "score"
  },
  "vision_encoder": {
    "image_token_id": 10,
    "image_break_token_id": 12,
    "image_end_token_id": 13,
    "intermediate_size": 6144,
    "num_hidden_layers": 30,
    "num_attention_heads": 16,
    "mm_projector_id": "patch_merge",
    "spatial_merge_size": 2,
    "hidden_size": 2048,
    "num_channels": 3,
    "image_size": 1540,
    "max_image_size": 1540,
    "patch_size": 14,
    "rope_theta": 10000.0,
    "add_pre_mm_projector_layer_norm": true,
    "adapter_bias": false,
    "projector_gelu_tanh_approximate": true
  },
  "mtp": {
    "n_layers": 1,
    "depth": 3,
    "ragged_attention": null,
    "target_activation_layers": "-1",
    "norm_strategy": "megatron",
    "dspark": null,
    "is_moe": true,
    "nope": "nope",
    "shortcut_moe": true,
    "dsa": {
      "topk": 2048,
      "n_heads": 4,
      "head_dim": 128,
      "rope_head_dim": 0,
      "match_nope": true,
      "ssmax_scaling": false,
      "norm_eps": 1e-06,
      "sharing": null,
      "fp8_indexer": true,
      "fp8_kv_cache": false
    }
  },
  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
  "layer_naming_convention": "megatron",
  "ffn_type": "squared_relu",
  "squared_relu_tanh_clamp_scale": 16.0,
  "unemb_logits_in_fp32": true,
  "gdp": {
    "n_qk_heads": 24,
    "n_v_heads": 24,
    "qk_head_dim": 128,
    "v_head_dim": 64,
    "conv_kernel_size": 4,
    "output_gate": "mamba2",
    "decay": {
      "activation": "softplus",
      "lower_bound": null
    },
    "num_householder": 3
  },
  "residual": {
    "residual_discount": null,
    "wide_residual": {
      "num_residuals": 3,
      "wide_embedding": false,
      "write_init_scale": 0.01,
      "retention": {
        "init": 0.999,
        "max_forget": 0.1
      }
    }
  },
  "quantization": {
    "qscheme_act": "BLOCK",
    "qformat_weight": "fp8_e4m3",
    "qdynamic_act": true,
    "qscheme_weight": "BLOCK",
    "use_ue8m0_for_qscales": true,
    "block_size_out": 1,
    "block_size_in": 32,
    "quantize_kv_a": false,
    "qformat_act": "fp8_e4m3",
    "quantize_attn_projections": true,
    "quantize_indexer_q_projection": true
  },
  "converted": {
    "PackMxfp4RoutedExperts": true
  }
}
```

### 1.1 What the 72-character pattern means

`n_layers = 72` is the **sublayer string length**, not the number of decoder blocks. Parsing (`vllm/models/mistral/common/layer_pattern.py`, `siphon-engine/crates/siphon/src/mistral5.rs`): a mixer character (`M` = GDP, `*` = DSA) opens a new block; the immediately following `-` (dense FFN), `E` (MoE), or next mixer (no FFN) assigns that block's FFN. Result: **40 decoder blocks** = 32 GDP + 8 DSA mixers; **32 FFNs** = 28 MoE + 4 dense; 8 blocks have no FFN (all GDP: blocks 2,6,11,16,21,26,31,35). Every DSA `*` corresponds to `sharing = full`; all 8 DSA blocks own an indexer (`full` = compute/own indexer + overwrite shared top-k buffer; `shared` would reuse the preceding full layer's top-k buffer; `off` = no sparse attention). No block uses shared/off DSA.

**Raw checkpoint key indexing vs block indexing.** Siphon-5090 keeps original raw tensor names `layers.<raw>.…` and the canonicalizer maps `raw` through `blocks_of_sublayers`. Raw index = character position in the 72-char pattern for every mixer and for standalone dense FFN; for MoE the experts and mixer live under the mixer's raw index (there is no raw key at an `E` character position). Hence 44 distinct raw indices = 40 mixer indices + 4 dense-FFN indices (`1,3,69,71`). `siphon_quant.json` `moe_layers` keys are **block indices** 0..39 (the struct's doc comment says raw layer index but packer inserts `b` = block index, `mistral5_pack.rs:1045`; header inspection confirms: blocks `13,14` → raw keys `layers.23`, `layers.25` carry MXFP4 W1).

| block | pattern chars | raw attn key | raw FFN key | mixer | FFN | DSA sharing |
|---:|---|---:|---:|---|---|---|
| 0 | 0+1 | 0 | 1 | M | dense | off |
| 1 | 2+3 | 2 | 3 | M | dense | off |
| 2 | 4 | 4 | - | M | none | off |
| 3 | 5+6 | 5 | 5 | * | moe | full |
| 4 | 7+8 | 7 | 7 | M | moe | off |
| 5 | 9+10 | 9 | 9 | M | moe | off |
| 6 | 11 | 11 | - | M | none | off |
| 7 | 12+13 | 12 | 12 | * | moe | full |
| 8 | 14+15 | 14 | 14 | M | moe | off |
| 9 | 16+17 | 16 | 16 | M | moe | off |
| 10 | 18+19 | 18 | 18 | M | moe | off |
| 11 | 20 | 20 | - | M | none | off |
| 12 | 21+22 | 21 | 21 | * | moe | full |
| 13 | 23+24 | 23 | 23 | M | moe | off |
| 14 | 25+26 | 25 | 25 | M | moe | off |
| 15 | 27+28 | 27 | 27 | M | moe | off |
| 16 | 29 | 29 | - | M | none | off |
| 17 | 30+31 | 30 | 30 | * | moe | full |
| 18 | 32+33 | 32 | 32 | M | moe | off |
| 19 | 34+35 | 34 | 34 | M | moe | off |
| 20 | 36+37 | 36 | 36 | M | moe | off |
| 21 | 38 | 38 | - | M | none | off |
| 22 | 39+40 | 39 | 39 | * | moe | full |
| 23 | 41+42 | 41 | 41 | M | moe | off |
| 24 | 43+44 | 43 | 43 | M | moe | off |
| 25 | 45+46 | 45 | 45 | M | moe | off |
| 26 | 47 | 47 | - | M | none | off |
| 27 | 48+49 | 48 | 48 | * | moe | full |
| 28 | 50+51 | 50 | 50 | M | moe | off |
| 29 | 52+53 | 52 | 52 | M | moe | off |
| 30 | 54+55 | 54 | 54 | M | moe | off |
| 31 | 56 | 56 | - | M | none | off |
| 32 | 57+58 | 57 | 57 | * | moe | full |
| 33 | 59+60 | 59 | 59 | M | moe | off |
| 34 | 61+62 | 61 | 61 | M | moe | off |
| 35 | 63 | 63 | - | M | none | off |
| 36 | 64+65 | 64 | 64 | * | moe | full |
| 37 | 66+67 | 66 | 66 | M | moe | off |
| 38 | 68+69 | 68 | 69 | M | dense | off |
| 39 | 70+71 | 70 | 71 | M | dense | off |

DSA raw layers are therefore `[5,12,21,30,39,48,57,64]`; GDP raw layers are the remaining 32 mixer raws. Dense FFN raw layers are `1,3,69,71`. MoE raw layers are the 28 blocks with `E`; their experts are stored under that raw mixer index.

### 1.2 Complete tensor key schema (1,528 tensors; every unique pattern)

Columns: pattern, dtype, shape, count, example key. All shapes are safetensors row-major shapes:

```text
layers.N.attention.decay.A_log	BF16	[24]	32	layers.0...
layers.N.attention.decay.dt_bias	BF16	[24]	32	layers.0...
layers.N.attention.indexer.k_norm.bias	BF16	[128]	8	layers.12...
layers.N.attention.indexer.k_norm.weight	BF16	[128]	8	layers.12...
layers.N.attention.indexer.q_input_norm.bias	BF16	[3072]	8	layers.12...
layers.N.attention.indexer.q_input_norm.weight	BF16	[3072]	8	layers.12...
layers.N.attention.indexer.weights_proj.weight	BF16	[4,3072]	8	layers.12...
layers.N.attention.indexer.wk.weight	BF16	[128,3072]	8	layers.12...
layers.N.attention.indexer.wq_b.int8_scale	F32	[512]	8	layers.12...
layers.N.attention.indexer.wq_b.weight	I8	[512,3072]	8	layers.12...
layers.N.attention.k_conv1d.weight	BF16	[9216,4]	32	layers.0...
layers.N.attention.o_norm.weight	BF16	[1536]	32	layers.0...
layers.N.attention.q_conv1d.weight	BF16	[3072,4]	32	layers.0...
layers.N.attention.v_conv1d.weight	BF16	[4608,4]	32	layers.0...
layers.N.attention.w_beta.weight	BF16	[72,3072]	32	layers.0...
layers.N.attention.w_decay.weight	BF16	[24,3072]	32	layers.0...
layers.N.attention.wk.int8_scale	F32	[256]	8	layers.12...
layers.N.attention.wk.int8_scale	F32	[9216]	32	layers.0...
layers.N.attention.wk.weight	I8	[256,3072]	8	layers.12...
layers.N.attention.wk.weight	I8	[9216,3072]	32	layers.0...
layers.N.attention.wo.int8_scale	F32	[3072]	40	layers.0...
layers.N.attention.wo.weight	I8	[3072,1536]	32	layers.0...
layers.N.attention.wo.weight	I8	[3072,4096]	8	layers.12...
layers.N.attention.wo_gate.int8_scale	F32	[1536]	32	layers.0...
layers.N.attention.wo_gate.weight	I8	[1536,3072]	32	layers.0...
layers.N.attention.wq.int8_scale	F32	[3072]	32	layers.0...
layers.N.attention.wq.int8_scale	F32	[4096]	8	layers.12...
layers.N.attention.wq.weight	I8	[3072,3072]	32	layers.0...
layers.N.attention.wq.weight	I8	[4096,3072]	8	layers.12...
layers.N.attention.wv.int8_scale	F32	[256]	8	layers.12...
layers.N.attention.wv.int8_scale	F32	[4608]	32	layers.0...
layers.N.attention.wv.weight	I8	[256,3072]	8	layers.12...
layers.N.attention.wv.weight	I8	[4608,3072]	32	layers.0...
layers.N.attention_connection.reader.read_logit	BF16	[3]	40	layers.0...
layers.N.attention_connection.writer.discount.retention_logit	BF16	[3]	40	layers.0...
layers.N.attention_connection.writer.write_logit	BF16	[3]	40	layers.0...
layers.N.attention_norm.weight	BF16	[3072]	40	layers.0...
layers.N.experts.w1.scale	F16	[512,4096,3]	26	layers.5... (AbsVQ-4D-256)
layers.N.experts.w1.scale	U8	[512,4096,24]	2	layers.23... (B13/B14 MXFP4)
layers.N.experts.w1.weight	U8	[512,4096,288]	26	layers.5... (AbsVQ-4D-256 raw)
layers.N.experts.w1.weight	U8	[512,4096,384]	2	layers.23... (B13/B14 MXFP4 raw)
layers.N.experts.w2.scale	F16	[512,768,16]	28	layers.5... (AbsVQ-8D-16)
layers.N.experts.w2.weight	U8	[512,768,768]	28	layers.5... (AbsVQ-8D-16 raw)
layers.N.ffn.ffn.w1.int8_scale	F32	[12288]	4	layers.1...
layers.N.ffn.ffn.w1.weight	I8	[12288,3072]	4	layers.1...
layers.N.ffn.ffn.w2.int8_scale	F32	[3072]	4	layers.1...
layers.N.ffn.ffn.w2.weight	I8	[3072,12288]	4	layers.1...
layers.N.ffn_connection.reader.read_logit	BF16	[3]	32	layers.1...
layers.N.ffn_connection.writer.discount.retention_logit	BF16	[3]	32	layers.1...
layers.N.ffn_connection.writer.write_logit	BF16	[3]	32	layers.1...
layers.N.ffn_norm.weight	BF16	[3072]	32	layers.1...
layers.N.gate.weight	BF16	[512,3072]	28	layers.12...
layers.N.routed_expert_down_proj.int8_scale	F32	[768]	28	layers.12...
layers.N.routed_expert_down_proj.weight	I8	[768,3072]	28	layers.12...
layers.N.routed_expert_norm.weight	BF16	[768]	28	layers.12...
layers.N.routed_expert_up_proj.int8_scale	F32	[3072]	28	layers.12...
layers.N.routed_expert_up_proj.weight	I8	[3072,768]	28	layers.12...
layers.N.router_biases	F32	[512]	28	layers.12...
layers.N.shared_experts.w1.int8_scale	F32	[4096]	28	layers.12...
layers.N.shared_experts.w1.weight	I8	[4096,3072]	28	layers.12...
layers.N.shared_experts.w2.int8_scale	F32	[3072]	28	layers.12...
layers.N.shared_experts.w2.weight	I8	[3072,4096]	28	layers.12...
layers.N.shortcut_moe_pre_norm.weight	BF16	[3072]	28	layers.12...
layers.N.shortcut_moe_reader.read_logit	BF16	[3]	28	layers.12...
mtp_layers.N.attention.indexer.k_norm.bias	BF16	[128]	1	mtp_layers.0...
mtp_layers.N.attention.indexer.k_norm.weight	BF16	[128]	1	mtp_layers.0...
mtp_layers.N.attention.indexer.q_input_norm.bias	BF16	[3072]	1	mtp_layers.0...
mtp_layers.N.attention.indexer.q_input_norm.weight	BF16	[3072]	1	mtp_layers.0...
mtp_layers.N.attention.indexer.weights_proj.weight	BF16	[4,3072]	1	mtp_layers.0...
mtp_layers.N.attention.indexer.wk.weight	BF16	[128,3072]	1	mtp_layers.0...
mtp_layers.N.attention.indexer.wq_b.int8_scale	F32	[512]	1	mtp_layers.0...
mtp_layers.N.attention.indexer.wq_b.weight	I8	[512,3072]	1	mtp_layers.0...
mtp_layers.N.attention.wk.int8_scale	F32	[256]	1	mtp_layers.0...
mtp_layers.N.attention.wk.weight	I8	[256,3072]	1	mtp_layers.0...
mtp_layers.N.attention.wo.int8_scale	F32	[3072]	1	mtp_layers.0...
mtp_layers.N.attention.wo.weight	I8	[3072,4096]	1	mtp_layers.0...
mtp_layers.N.attention.wq.int8_scale	F32	[4096]	1	mtp_layers.0...
mtp_layers.N.attention.wq.weight	I8	[4096,3072]	1	mtp_layers.0...
mtp_layers.N.attention.wv.int8_scale	F32	[256]	1	mtp_layers.0...
mtp_layers.N.attention.wv.weight	I8	[256,3072]	1	mtp_layers.0...
mtp_layers.N.attention_norm.weight	BF16	[3072]	1	mtp_layers.0...
mtp_layers.N.experts.w1.scale	F16	[512,4096,3]	1	mtp_layers.0... (AbsVQ-8D-256: 3 f16 per row)
mtp_layers.N.experts.w1.weight	U8	[512,4096,192]	1	mtp_layers.0... (AbsVQ-8D-256 raw u16 LE)
mtp_layers.N.experts.w2.scale	F16	[512,768,16]	1	mtp_layers.0... (AbsVQ-8D-16)
mtp_layers.N.experts.w2.weight	U8	[512,768,768]	1	mtp_layers.0... (AbsVQ-8D-16)
mtp_layers.N.ffn_norm.weight	BF16	[3072]	1	mtp_layers.0...
mtp_layers.N.gate.weight	BF16	[512,3072]	1	mtp_layers.0...
mtp_layers.N.routed_expert_down_proj.int8_scale	F32	[768]	1	mtp_layers.0...
mtp_layers.N.routed_expert_down_proj.weight	I8	[768,3072]	1	mtp_layers.0...
mtp_layers.N.routed_expert_norm.weight	BF16	[768]	1	mtp_layers.0...
mtp_layers.N.routed_expert_up_proj.int8_scale	F32	[3072]	1	mtp_layers.0...
mtp_layers.N.routed_expert_up_proj.weight	I8	[3072,768]	1	mtp_layers.0...
mtp_layers.N.router_biases	F32	[512]	1	mtp_layers.0...
mtp_layers.N.shared_experts.w1.int8_scale	F32	[4096]	1	mtp_layers.0...
mtp_layers.N.shared_experts.w1.weight	I8	[4096,3072]	1	mtp_layers.0...
mtp_layers.N.shared_experts.w2.int8_scale	F32	[3072]	1	mtp_layers.0...
mtp_layers.N.shared_experts.w2.weight	I8	[3072,4096]	1	mtp_layers.0...
mtp_layers.N.shortcut_moe_pre_norm.weight	BF16	[3072]	1	mtp_layers.0...
mtp_linear.int8_scale	F32	[3072]	1	mtp_linear...
mtp_linear.weight	I8	[3072,6144]	1	mtp_linear...
mtp_norm.weight	BF16	[3072]	1	mtp_norm...
mtp_norm_e.weight	BF16	[3072]	1	mtp_norm_e...
mtp_norm_h.weight	BF16	[3072]	1	mtp_norm_h...
norm.weight	BF16	[3072]	1	norm...
output.int8_scale	F32	[262144]	1	output...
output.weight	I8	[262144,3072]	1	output...
tok_embeddings.weight	BF16	[262144,3072]	1	tok_embeddings...
wide_residual_readout.read_logit	BF16	[3]	1	wide_residual_readout...
```

Notable structural facts: attention/dense/shared/latent/lm-head/MTP matrices are **INT8 per-row** (`I8` + `F32 int8_scale`), **not BF16**; router `gate.weight`, indexer `wk`/`weights_proj`, GDP `A_log`/`dt_bias`/convs, all norms/logits, embeddings are BF16; only `router_biases`, all `int8_scale`, and FP8 indexer scales are F32. Wide connection logits are stored BF16 in this checkpoint (runtime converts to F32 before sigmoid).

## 2. Storage formats and quantization

Global conventions: tensors are row-major, little-endian. A linear weight `W [out, in]` maps `x` via `y[o] = Σ_i dequant(W[o,i]) x[i]`. Every dense INT8 row and AbsVQ chunk is indexed along **input axis `in`** independently for each output row.

### 2.1 Symmetric per-row INT8 dense format

Encoder (`siphon-engine/crates/siphon-runtime/src/absvq.rs:302-365`):
- Read BF16 row `x[0..K]` as F32; `amax = max_i |x_i|`; `s = max(amax / 127.0, 1e-12)` (F32).
- `q_i = round(x_i / s)` clamped to `[-127, 127]` (F32 round = round-to-nearest-away? Rust `f32::round` = half away from zero), stored as `i8` in `weight` tensor.
- Store `s` in `<key>.int8_scale[o]` (`F32`).
- Decode: `W[o,i] = float(q[o,i]) * scale[o]`. Matmul is exact dequantized dot product (or equivalently `scale[o] * Σ q[o,i] x[i]`, accumulated F32).

Applies to every `I8` pattern in §1.2: GDP `wq/wk/wv/wo/wo_gate`; DSA `wq/wk/wv/wo` and indexer `wq_b`; dense FFN `w1/w2`; MoE `shared_experts.w1/w2`, `routed_expert_down_proj`, `routed_expert_up_proj`; `output.weight`; MTP `mtp_linear`, DSA matrices, MoE projections, shared experts. Exceptions left BF16: embeddings, all RMS/LayerNorm weights & biases, GDP `w_beta`/`w_decay`/`A_log`/`dt_bias`/convs, MoE `gate.weight`, router biases (F32), indexer `wk`/`weights_proj`/norms, connection/readout logits.

### 2.2 OCP MXFP4 (native checkpoint format, retained for blocks 13/14 W1)

- E2M1 LUT (`absvq.rs:272-274`): `[0, .5, 1, 1.5, 2, 3, 4, 6, -0, -.5, -1, -1.5, -2, -3, -4, -6]`, indexed by 4-bit nibble (bit 3 sign; magnitude table 0..7).
- Payload `U8 [E, rows, K/2]`: each byte packs element `2j` in low nibble, `2j+1` in high nibble. Scale `U8 [E, rows, K/32]`: one UE8M0 exponent byte per 32 elements. Decode scale: `s==0 ? 0 : f32::from_bits((s as u32) << 23)` (`2^(s-127)`; zero byte maps to 0; byte `0xFF` yields `+Inf` in this code path, though checkpoint exponents are finite). Dequant: `w[2j]=LUT[byte&15]*scale; w[2j+1]=LUT[byte>>4]*scale`.
- Siphon-5090: blocks 13 and 14 (`raw layers.23` block 13, `layers.25` block 14) keep W1 as MXFP4 `[512,4096,384]` + `[512,4096,24]` = **4.25 bpw** (4.0 payload + 0.25 scale). All other 26 W1 blocks and all 28 W2 are AbsVQ below. All 28 MoE blocks have latent/hidden 768/4096, 512 experts.

### 2.3 AbsVQ codebooks and `H_256`

Codebooks are `include_bytes!` compiled into Siphon, **not stored in the checkpoint**. They are universal Gaussian codebooks: values are fixed-point `u8 / 64.0` (nonnegative centroids of `|N(0,1)|^d`; 4D K=256, 8D K=16, 8D K=256). No generator/training script is published in `siphon-engine`/`laminar`; exact tables are the committed assets (reproduce byte-exact from base64 below).

```text
absvq4d_u8_k256.bin size=1024 sha256=f5b1c4ff9a7b26020f5f17eb9b6d924b17fae229c1947f9a9beba8b9a6539866
DA8oTBVgb0EkO1LBFEEdqCBvRz0RQQ5ap11fL5RMKxIUDltbMRq0TncjJylgFBeCbEMfjykjCRwT
fjhgLQxHTA9PLQx+qBgccCkRDTwjDQkQTI8XERKPLA41YFhfFKEfXDIQZCU7Ig1MDTVJHAtUKhJO
VDVBbj1ZdHQTFDSQFD0bt10jEIYRPi00KCgRqxMdCg1AIg4QOmUsETVxRGUTKwoeKScNMSlANkgP
JBJOUHcOJAkLFXsml20OPzYePwwlGK8mYFBYYjczQD1JPCwMVGUKEzSdIYswCmc8FDcUUSltMkER
EHAtMSsmYUIOLBJ7FiS8GSxpHkVORUcSGEOKa3cSMFpaeFSZYCR+j3ItDT0NPw0MCxNJQg01Lg1H
YlwOOg4PbkwpT00Vj2JKWCEgQg0JICA/URelVyEoFCwScxZfPSMPRHtyYGgoVSsOMy5kWyUNKVNQ
FE84Xw0MEBdvel4RSA0mRiJCSwwhDFEPI2M9H4sRNoEVd4wQFjwvO0ctRC8uYAoNDzFRDkInTRBk
FGUWc1UxNhZ5PA4yHCAOPwtPQ45iU6AuWSELNCAZDR4KEpE8GBM2bAwKCjAMen5NFWpSEDBCjFIg
Ih8Mak4vbzUOOyAmgEMPE6FNS3A4EYM7EhWJVxoUHLI+DD4KKzyINQx9ExMbZak/SQ4MJBIOEoRM
LD4qDCNUJhVuEGILUxclCSAeDg0QCR1kNDJDonMdMToSEDd9TlcXL0djITIOMzaZIF0QKz1FDS0K
GiBXUT5TUDMMDw0mDlQkDQguElEXfg41cjFuNENmIiI4Tz9bOTASJFELJA4KTg8yPCgvTAo/lxsa
gQsMDEcohhYPbhFuFyJrJg4NEXERQUNLhXFBfxcrTzBnIyUaCjZKX1c5VIISTkMmKSkrDDkkKB5S
Iw4KDUeKDxQKCg8KSxAMSx2EixYPNEdGV4MxHQ5cD0Rfs2gtOBRyZE4MJis6SywOZRgqtiEhPjAd
Dh47Ew9rOg1BSxFlWjQRnz4UNgtfDg4nLk5qJVIrImd2hyB3fEpUclM5NUAoSQ12R3JSvycqFAog
OQxNN2cPMgwjUQ0lDjg7KCg8XncZQA9OOTBALiwLtxwcTFIRTG4XdnSCVVINECt1QxEfVA4OIGcM
KY4zPj0oEVuPKStfHQ0/DTwVeGIZhUcaXEVoLhFKOg84ixNafX92FHNbEA0NObsnGTFRD18LLgog
Dws0NmkNKxF6Dg4TNyAhHSZZSRU8CwsNNxYNlw8aOYlwEQ1YFxeVDQ5UM1NLC10/T1sZdQ8NFWUu
DCUJjhJWQIkSOhMvPQsMHSIcJQ0LUw4/HDKPJSQ2EJkWExdJQ7IdHx+alkEsDiUtD1kMEFljDg==

absvq8d_u8_k16.bin size=128 sha256=a9ac7eb95f76c764bc769aecb352f4482461d1829684433170d6b5251cf46c95
bCooZiosLyxfJiEcJSYiIi0ufCstLC0fJjo7iSolOzUpLi5qUGcrMS9xLCowLy1lK3ssLS0tLR0s
LS0pfCwuLC4hHiwuKy16izpAJDg4NjgrLS0lKHstKyAhIlQmJB4iODQ1Mzg9jTQrKGkvKzAtaCQk
JSUkIWMlGiMlGCQkGyU=

absvq8d_u8_k256.bin size=2048 sha256=ddc8c85466fb7c2459cd48a414053f584987854af563b5d64231a30def305e32
HxtTHBkZdSF6KHsiJCAfVIIeGxsnG1obHBsXRhcYGlxIVTpBbJUoJB5RdBtFHiAgbmwdJhsnaRkl
G2UZHlweZBwgUVUcZyxfKiknLCUsNcsYHFJOWR0aGW0tHnwfbCMmGBghICJOX1gcIyKwJCUjGRYb
G1BIV0MkWh1WHnkcGyEfJzIkXyEsmB9lF1cmTFIdKiLBMCMhIzlnHiEpKJ0mIFEaRxpEGkkfZhtr
IRwjaR4mciBxdSYiJ1EcGBohGENGWR0hIBwlfVsiKSItKCWxXytsl2MjJygnXxcXGxpRHRchFyYe
khokFh4qKXIjICGVLSlfHJkjYS2QHiEjZiMeIx4hIh5uHoseGUYUFBkYVCYfa3MsLoMmLEU4ThkU
GBpHJYQyYzwmSm4ZIB4aUlBWGiBqIxpLHlIWdSgib20nLR8jG38fHCVLTRgbVB5UHVUcRB1mYBwj
HWhGFh0VFidYGCsspx4qZSIpFjweO0YZQDUvJmUhYmVYG3kuJRkbGR0WRhcZHBQUGhocGhcgbEYZ
HhxEHXZGWBwcFXAaHBpOHR5KGhlCShkdNrocISMjKSUgYyAcG21hICFxrSwmQCksLygkJalsKCY1
G00aGkQcGlYmFRYXFTMaPhwdR3AcGhkXGGBnHjI2ayNJIhwYTFdLQ1MaHEZDSFQXVR5IHCMhKIgn
fCQuH5wlLG0tYCc2J2NpIT4bhx0YZScVIVUlV1MbHKZkKDImISEqWhdRGRZKHygfWiQcXShuVVMo
SEYUGDkmHlAgIiEhih4fVRpvGiMXGR4UGBU3UhoZJR4ZWRpQGVMgH3xTHhgbHSAcGSEZd0kaIIwj
GRgcUigZGkMWRBgZGUYaFU4YGk8ZHBYXPDweGRVXIiAjJCmpHXMhGzojMSSZHBwXGkYYShUmaHsf
ISMfZRkpfE8hUBofTlNjHR9UNBt5LkJoTmdfNyGeICNfHiIkdVwhHVUiPiVEORlFFkQeGRpRFR2D
Ji4cI4FqJXcxL0BGcFQnIGk9ajwnKphEKo00Jy1+MyQ0LKAmJi0nIpIijBtdTT8fUBsYHY5EYCQc
JCFRFRkXRR0ZGXo5QyFtKX8gGBdAGhdXGRtcIiFpUC4daiWSJiEgIh9flBwnHh5MJ1ofJiVijFok
JldSUVsbIRkcFhUWHhQUPxpMHhkfch1OGyG8JzImRCskXSAonyQhLSYkaiMfWWUoYXAnZCdnSyZS
R0pBGhkZVRtJHk0ZSEwZGHIknDsvKiofISdcICghfnUpLCalJ1wkW1cXYRsgFhsZQj8YGSs8QRcj
Zx8sfR0hYBxZF2YoHSJUJSciayU3aH9yZCMZICgebChvIFocYx1VMSkqJpxNJ4Z+LSIyRoEncRYe
WEUhTVEdIC6dLSodYx1aHhsZYB8bXWNeKCpjJCuFKzMmKGFlkiZCVzsZQxwkQSsiZ2B1KFcgdRko
Hh4XGEgsKI0pIXF1OiAlWVphHh1fGhgZFiEYfSJUWRQaGB4ZIB8cGmheHBgZWlpgPFwhIyAZHXUd
HhkWUBlMGBwSGxtQJGIeIiIjan4ZWU8gFxcXG0cfKFibHyE1NhhOHUMbGU97HBtRHSUcHj4UHUxG
XhYfGxwgVR8liB0XPx4/HHUbHCc1JynJJCkqIx4kJFWNJFMiMSViKHqJLCYlHiyWY1svHiAkGxtd
lCQZVR5DRhkXHBkWGUwXSRkXWB8kHnAkY2AtHWh1IB1mH08fIi0XZE1SICEmUnEla2gqjCg2JyqZ
MR8pIWFVYih7FRkWZhwbORpRUR5DUE4dJHBqYRsdIB4hHBseYWIdVhsiLYsYFhkjFz9KIRUacBog
FRcXFjMVGEYgeSMlaWEsG05GGkgaGhhPKTegQ4AuHyEeHR4aG50aIVhcGSogK1VRRR4WFxkXF2Mb
HEB8GlkZHB9kKSYnIB6UGlBJTyIZURocGCMZThlQTR8ZFiElJhqMaF8cczEfNiAZGmwXHD4dGhoX
OxYVGj5EKhlSEh1VUx8eVBdBFhs+GScraDg5J6kliVojJyVrIyMWGBwZGWIcUUpKGx1bGBYZHR4c
HlRJHFobHBlJGhtWSCskZ3xVcC4vGB0WF14VGBwaLB4gXIkjGCOQex0kJigfb2lQaCknIWdSHyEh
HlYVVh4dGBsdG1R1FyJLGXciHUUcfx4dHhcXHFcXU1tDHh4dGxwWH4MbJlYUFBUVGRoUFXNgKiue
LygoLn8npyUsJysaU0ogGx9LWSYmhZwpKSk9YB0fYhwfSWMXUFJUHiAaTRdLIBpIQxkeGxRIGRMV
FBckaSseI29mIFN5eCwkIm0uJiiII20dL20WHEQeGhsbdBcwFxYTRBkYGRdDQBwjFjwhIGQjJJAg
H0QaGGIcGhYdGUodHRpRS0RQhCcWJ00fIDw6Ox0aJhQTHhtRVCkfUlQVGRohF0NPGKwpISc0I1df
JCYlayiiKCsYLBlEFBQUHCEWhRxZHB8dLisrJjF0eYdzKCggIG5uHhpGFxQhFBkYJUkbHhpUIHly
Jm0sI4gnPClnJktzIHEgFDpFFh0fPxhFJjtSFldcG4UiLWEgIXEiGBsbV1IgHVIgHSKIHhoeTSEk
MyMrp2MvMGlPdyJKZS0mTFuAWCIlIJwjWSQmRCobHx0dgxxWUiNLhhtKHiIfHxdWRyBvGx0aHxRF
PR0ZOxScI0d7JiYjMBtGRhgeSBhFLCVKHZdlGiMfKWYlW2YrYUwzJUpAF3AnUR1XVBtZGho=
```

**`H_256` (`fwht_256_inplace`, `absvq.rs:276-295`).** For each contiguous 256-element chunk along the input axis, perform in-place iterative butterfly: for `stride = 1,2,4,8,16,32,64,128`, for each `base` multiple of `2*stride`, for `idx=base..base+stride`: `(lo,hi)←(lo+hi, lo-hi)`; then multiply every element by `1/16` (`0.0625`). Matrix form `H_256 = (1/16)·H_2^{⊗8}`, symmetric, `H_256^2 = I`. It is applied **within each 256-chunk of a weight row** (input-axis/k dimension), not across rows; dequantization applies the same transform again to the signed reconstructed rotated vector. Because `H` is orthogonal, kernels may equivalently pre-transform the activation vector (`H x`) and dot with rotated weights (`(H x)·(H w) = x·w`).

**AbsVQ-4D-256** (26 W1 blocks; 96 payload bytes/256 weights + one F16 scale per 256 group = **3.0625 bpw**, g256; g128 = 3.125 bpw). Layout per 256-weight chunk: bytes `[0..64)` = 64 code bytes, bytes `[64..96)` = 32 sign bytes. For lane `l=0..31` (8 rotated coefficients `8l..8l+7`): `idx0 = chunk[2l]`, `idx1 = chunk[2l+1]`, `sgn = chunk[64+l]`; codebook centroid `c0[j]=cb4d[idx0*4+j]/64`, `c1[j]=cb4d[idx1*4+j]/64`. Reconstructed rotated values: for `j=0..3`, `v[8l+j] = (sgn bit j ? -c0[j] : c0[j]) * scale[s_idx]`, `v[8l+4+j] = (sgn bit (j+4) ? -c1[j] : c1[j]) * scale[s_idx]`, where `s_idx = (chunk*256 + l*8) >> group_shift` (one scale per g256 chunk). After all chunks, apply `H_256` per chunk to obtain the unrotated weight row. Encoder (`absvq.rs:839-906`): rotate each 256 chunk with `H_256`; over the 256-group compute `rms = sqrt(mean(x^2)).max(1e-8)`, `inv = 1/rms`; for each 8-element lane form two independent 4D magnitude vectors `a0[j]=|v[j]|*inv`, `a1[j]=|v[4+j]|*inv`; record sign bits `v<0` (`0` is nonnegative); `idx = argmin_k (||c_k||^2 - 2 a·c_k)` with `c_k=cb4d[k]/64` (all 256 entries brute-forced); then accumulate in f64 `num=Σ |v|*c`, `den=Σ c^2` over the whole group and store `f16(den>1e-12 ? num/den : rms)`. Search uses raw `rms`; decode uses the stored F16 scale.

**AbsVQ-8D-16** (all 28 W2; 48 payload bytes/256 weights + F16 per 256 = **1.5625 bpw** g256). Per chunk: bytes `[0..16)` = 32 nibble codes, bytes `[16..48)` = 32 sign bytes. For lane `l=0..31`: `nib = chunk[l>>1]`; `idx = (l even)? nib&0xf : nib>>4`; `sgn = chunk[16+l]`; `c[j]=cb8d16[idx*8+j]/64`; reconstructed `v[8l+j] = (sgn bit j ? -c[j] : c[j]) * scale[s_idx]`; apply `H_256`. Encoder (`absvq.rs:948-1014`): rotate each 256 chunk, `rms = sqrt(mean(x^2)).max(1e-8)`, `u=sl/rms`; `(idx,sgn)=cb8d16.encode_vec8(u)` (brute-force argmax `dot(a,c)-0.5||c||^2`; sign bits from original `v<0`); even lane writes low nibble, odd lane high nibble; signs written separately; group-f64 scale refinement `opt_s = (Σ |v|*c)/(Σ c^2)` if `den>1e-12` else `rms`, stored `f16(opt_s)`.

**AbsVQ-8D-256** (MTP W1 only; 64 payload bytes/256 weights + F16 per 256 = **2.0625 bpw** g256). Stored as 32 little-endian `u16` codes per 256 chunk (tensor viewed U8 has 64 bytes/chunk, so 192 bytes per MTP W1 row of 768). For lane `l`: `code = u16_le[chunk*32+l]`; `idx = code & 0xff`; `sgn = code >> 8`; `v[8l+j] = (sgn bit j ? -1 : 1) * (cb8d256[idx*8+j]/64) * scale[s_idx]`; apply `H_256`. Decoder code `absvq.rs:557-581`. CPU encoder (`absvq.rs:449-488`): rotates each 256 chunk, `rms=sqrt(mean(x^2))`, `sc_h=f16(rms)`, `inv_sc = float(sc_h)>1e-12 ? 1/float(sc_h) : 0`, then `encode_vec8(u=x*inv_sc)` and stores `sc_h` — **RMS scale with no refit**. macOS Metal packer (`mistral5_pack.rs:473-540`) uses refined `num/den` scale for this format; Linux uses CPU encoder. Stored scales make decode exact regardless of packer.

Per-block storage for Siphon-5090:
- Blocks 13,14 (raw 23,25): W1 MXFP4 `[512,4096,384]` U8 + scale `[512,4096,24]` U8 = 1.711 GB/block for W1; W2 AbsVQ-8D-16 `[512,768,768]` U8 + scale `[512,768,16]` F16 = 0.928 GB/block.
- Other 26 MoE blocks: W1 AbsVQ-4D-256 `[512,4096,288]` U8 + scale `[512,4096,3]` F16 = 1.290 GB/block; W2 same 0.928 GB/block.
- MTP block: W1 AbsVQ-8D-256 `[512,4096,192]` U8 + scale `[512,4096,3]` F16 = 0.859 GB; W2 AbsVQ-8D-16 0.928 GB.
- All dense matrices INT8 = 8.0 bpw + F32 scale per row; embeddings/lm-head accounting etc. See `siphon_quant.json` for the per-block manifest (`w1`, `w2`, `group_shift: 8`, `contiguous_moe_slabs: true`).

### 2.4 DSA KV cache and indexer cache formats

Siphon KV precision enum (`absvq.rs:30-42`): `Bf16` = exact BF16 K and V, `1024 B/token/layer` (256×2 each); `Nvfp4` = `320 B/token/layer` for K+V: K_q `capacity*(head_dim/2)=128 B`, K_s `capacity*(head_dim/16)*2=32 B`, V_q 128 B, V_s 32 B. `Nvfp4Host` is identical bytes in zero-copy UVA host-pinned memory chosen automatically when free VRAM < on-GPU KV + indexer + 512 MiB headroom (`mod.rs:360-389`). DSA layers cached: 8 main DSA + optional MTP DSA (`n_dsa_layers=9`).

**NVFP4 block-16 encode** (`ml5_dsa_kv_append_nvfp4`, `mistral5.lam:2715-2781`): for each token, `is_v∈{0(K),1(V)}` and lane `0..31`, load 8 BF16 values `x[0..8]` at dim `lane*8`. `am = max_j |x[j]|`; combine with `shfl_xor(am,1)` to get `max` over the 16-element block `[lane pair]` (lanes 2p,2p+1). `sc_h = half(am * (1/6))` (F16 round-to-nearest); `sc=float(sc_h)`; `inv_sc = sc>1e-12 ? 1/sc : 0`. E2M1 quantize each `x*inv_sc` using Siphon `e2m1_encode_nibble` (`mistral5.lam:51-59`, `425-432`): `sgn = (u<0 ? 8 : 0)`; `a=|u|`; `mag = a<0.25 ? 0 : a<0.75 ? 1 : a<1.25 ? 2 : a<1.75 ? 3 : a<2.50 ? 4 : a<3.50 ? 5 : a<5.00 ? 6 : 7`; nibble `= sgn|mag`. pack 4 bytes per lane: byte j = `nib(x[2j]) | (nib(x[2j+1])<<4)`. Store K_q at `pos*128 + lane*4`; store scale F16 at `k_s[pos*16 + (lane>>1)]` only for even lanes (so 16 scales per 256-vector, one per 16 values). V uses same with `v_q`/`v_s`. Dequant in attention: `k = E2M1_lowNibble_or_high * half_to_float(k_s[pos*16 + lane/2])`; no global scale, no Hadamard rotation. Attention scores use BF16 q (scaled 1/16) · dequantized NVFP4 k; V weighted by softmax uses dequantized NVFP4 v.

**Indexer K cache**: BF16 mode = `capacity*128*2 = 256 B/token/layer` storing LayerNormed K. FP8 mode (used automatically whenever KV precision is Nvfp4/Nvfp4Host) = `capacity*128` FP8 E4M3FN bytes + `capacity*4` F32 scale bytes = **132 B/token/layer**. Siphon FP8 append (`mistral5.lam:5375-5404`): given `kw` (raw 132-col projection output; first 128 = wk), LayerNorm over 128 with `eps=1e-6` and BF16 `k_norm_w,b`; `d=x-mean; inv_std=rsqrt(mean(d*d)+eps); y=fma(d*inv_std,w,b)`; `amax=max|y|`; `sc=max(amax*0.002232143 (that is amax/448), 1e-12)` stored F32; quantize `y/sc` to FP8 E4M3FN (Siphon `f32_to_fp8_e4m3`: clamp ±448, round-to-nearest-even mantissa, subnormal if exp<-6, saturate code 0x7E). Dequant score kernel `ml5_dsa_indexer_scores_fp8` multiplies `fp8_to_float(kb)*sc`. Exact bytes/token/layer: NVFP4 KV 320 + FP8 indexer 132 = **452 B/token/layer**; for 9 caches × 131072 capacity = **533,725,184 bytes (0.497 GiB)**. For BF16 indexer instead 576 B/token/layer. (README's `0.72 GiB` figure is a rounded capacity budget, not the kernel allocation; code-exact is 452 B/token/layer in NVFP4 mode.)
Official vLLM additionally quantizes Q indexer per head group-128 with upward power-of-two F32 scales (amax floor 1e-10) and scales indexer weights by `q_scale * 1/sqrt(128*4)`, K cache row is 128 FP8 bytes + 4-byte scale (132 B), per `upstream/mistral-vllm/vllm/models/mistral/mistral_large5/nvidia/indexer.py`; Siphon kernel keeps q_idx BF16 and only FP8-quantizes K (exact Siphon formulas above).
Main KV BF16 mode: `1024 B/token/layer`; NVFP4 mode: 320 B.

**Original checkpoint `dsa.fp8_kv_cache=true` / official vLLM `fp8_ds_mla` KV format** (`upstream/.../sparse_mqa_fp8_cache.py:1-113`): each token row is exactly **528 bytes**: `[K_e4m3 256 B | V_e4m3 256 B | 4 fp32 scales 16 B]`. The four F32 scales are `[K[0:128], K[128:256], V[0:128], V[128:256]]`. For each 128-value group: `amax = max(max|v|, 448 * scale_floor)` (`scale_floor=0.0` for Nano); `scale = ceil_pow2(amax / 448)` computed by `bits = (f32_bits(amax/448) + 0x7FFFFF) & 0x7F800000` (bitcast to F32); `q = cast_fp8_e4m3(clamp(v / scale, -448, 448))`; store q bytes and F32 scale. Dequant/attention uses `v*q_scale` per group (K scales folded into qk dot, V scales folded into value accumulation). Nano target uses this 528 B FP8 KV; **Siphon-5090 replaces it** with the NVFP4 block-16 format above (`siphon_quant.json` `default_kv_precision="nvfp4"`, 320 B) and ignores the params `fp8_kv_cache` flag; MTP in Siphon uses the same global KV precision.

### 2.5 MTP and output head storage

`mtp_linear.weight` I8 `[3072,6144]` + F32 scale `[3072]`; `mtp_layers.0` DSA/MoE/INT8/absorbed as listed; W1 AbsVQ-8D-256, W2 AbsVQ-8D-16; `output.weight` I8 `[262144,3072]` + F32 scale `[262144]` (shared for main and MTP); `tok_embeddings.weight` BF16 `[262144,3072]` (host-pinned in Siphon when ≤36 GB GPU); `norm.weight`, `mtp_norm*` BF16 `[3072]`.

## 3. Forward-pass mathematics (exact)

Notation: `RMSNorm_w(x, eps) = x / sqrt(mean(x²) + eps) * w` (F32 internal, eps `norm_eps=1e-5` for all model RMSNorm; result rounded/stored BF16). `LayerNorm_{w,b}(x, eps) = ((x-mean)/sqrt(mean((x-mean)²)+eps))*w+b` with eps `1e-6` for indexer only. `sigmoid(x)=1/(1+e^{-x})`; `silu(x)=x·sigmoid(x)`; `softplus(x)=x>20 ? x : log(1+e^x)` (Siphon `safe_softplus` threshold 20); `clamped_relu2(x)` defined below. All linear layers `y = dequant(W)·x` (F32 accumulation; output cast BF16 except router logits/exact `f32` paths noted). `W` shapes are `[out,in]`; `x` is the row vector for one token (or generalizes over tokens).

### 3.1 Embedding, wide residual streams, block loop, final readout

- `tok_embeddings [262144,3072]` BF16. Wide residual has `S = 3` streams per token. Initialization: `streams[0]=streams[1]=streams[2]=convert_f32(embed(token))` (broadcast/repeat, `wide_embedding=false`; `vllm/.../model.py:849-856`). **Siphon runtime stores streams in FP32** (`laminar` `kernel ml5_wide_residual_op` `streams: f32`, modulo allocation `num_streams*dim*4` bytes at `siphon-runtime/src/mistral5/mod.rs:477`). Official vLLM defaults to BF16 streams (`residual_in_fp32=false`); if `residual_in_fp32=true` it uses F32 streams.
- Every wide connection (attention, FFN, and final readout) holds three logits per stream stored BF16 `r_i,w_i,q_i` (`read_logit`, `write_logit`, `retention_logit`; checkpoint BF16 converted to F32 at runtime):
  - **Siphon-5090 exact (`ml5_wide_residual_op`, `mistral5.lam:692-772`)**: `wf_i = 2*sigmoid(write_logit_i)` F32; `rf_i = 1 - max_forget*sigmoid(-retention_logit_i)` F32 (max_forget=0.1); `r_i = sigmoid(read_logit_i)` F32 (not rounded).
    - `write(update1, optional update2)`: `upd = f32(update1) + (extra ? f32(update2) : 0)`; for i=0..2: `S_i ← fma(upd, wf_i, S_i * rf_i)` in F32, stored F32. In the fused op (flags bit0) write happens before reads, so subsequent reads see the updated FP32 streams.
    - `read(norm_w)`: `m = Σ_{i=0..2} r_i * S_i` F32; `o = bf16(m)` (round BEFORE RMS); `inv_rms = rsqrt(mean(o²)+eps)`; output `bf16(o * inv_rms * norm_w)` (`eps=1e-5`). `flags=4` reads one stream mix (`x_attn`), `4|8` also reads the second mix (`x_shortcut`) from the same pre-update streams.
  - **Official vLLM (`wide_residual.py:70-83,164-201`)**: streams are BF16 by default (`residual_in_fp32=false`); `write`: `wf_i=2*sigmoid(w_i)`, `rf_i=1-max_forget*sigmoid(-q_i)`, `fma(update,wf_i,x*retention)` evaluated F32 and cast to stream dtype on store (`update` = delta + extra_update); `read`: `factor=sigmoid(r_i)` is **cast to stream dtype** (BF16) before multiply, `mix` accumulated F32, then `mix` cast to weight dtype (BF16) before variance/rsqrt; output in weight dtype. All formulas match Siphon except Siphon's FP32 stream storage and absence of factor/dtype rounding.
  - `wide_residual_readout`: in Siphon, same `ml5_wide_residual_op` read path with `wide_residual_readout.read_logit` (`r_i=sigmoid(read_logit_i)` F32, `m=Σ r_i*S_i` F32, `o=bf16(m)`, RMSNorm `o/rsqrt(mean(o²)+1e-5)*norm.weight`, stored BF16 `h_final`); official vLLM uses its read path (mix F32, cast to BF16 before variance, output weight dtype). `write_init_scale=0.01`, `retention.init=0.999` are training init only; checkpoint values govern.
- Block `b=0..39` (execution order table §1.1). At block entry streams `S_b`:
  1. **Mixer read**: `x_attn = read(attention_connection, S_b)` using `attention_connection.reader.read_logit` and `attention_norm.weight`.
  2. **Shortcut read (MoE blocks)**: computed BEFORE attention modifies streams: `x_sc = read(shortcut_moe_reader, S_b)` using `shortcut_moe_reader.read_logit` and `shortcut_moe_pre_norm.weight`. Used by MoE router + down_proj (`shortcut_moe_pos1=true`; in Siphon kernel flags compute this from pre-update streams). If `shortcut_moe_pos1` were false, routed input would be post-attention `x_ffn`.
  3. **Mixer**: `attn_out = GDP(x_attn)` for `M` or `DSA(x_attn)` for `*`; then `S_{b+½} = write(attention_connection, S_b, attn_out)` using `attention_connection.writer.write_logit` and `writer.discount.retention_logit`.
  4. **FFN (only if block has dense/MoE)**: `x_ffn = read(ffn_connection, S_{b+½})` using `ffn_connection.reader.read_logit` + `ffn_norm.weight`; compute `ffn_out` (dense or MoE); update `S_{b+1} = write(ffn_connection, S_{b+½}, ffn_out)` using `ffn_connection.writer.write_logit` + retention logit. If block has no FFN, `S_{b+1}=S_{b+½}`.
  5. For a dense-FFN block whose raw attention index != raw FFN index (blocks 0,1,38,39: raw `0/2/68/70` vs `1/3/69/71`), the attention connection keys live under the raw attention layer and the FFN connection keys under the raw FFN layer; canonical block combines them.
- After block 39: `h_final = readout(S_40)`; `logits = output.weight_dequant @ h_final` in **F32** (`unemb_logits_in_fp32=true`, `ml5` dispatch_linear_wm_f32). `lm_head` shares `output.weight` with MTP. No final residual add beyond streams (embedding only enters streams); `tok_embeddings` untied from `output.weight`.

### 3.2 GDP (Gated DeltaProduct linear attention, 32 layers)

Weights: `wq [3072,3072]`, `wk [9216,3072]`, `wv [4608,3072]`, `wo_gate [1536,3072]`, `w_decay [24,3072]`, `w_beta [72,3072]`, `wo [3072,1536]` (all INT8 per-row); `q_conv1d [3072,4]`, `k_conv1d [9216,4]`, `v_conv1d [4608,4]`, `A_log [24]`, `dt_bias [24]`, `o_norm [1536]` (BF16). No biases in projections; no RoPE/position in GDP (`gdp.py:1532`).

Per token (given mixer input `x = x_attn` BF16):
1. Projections:
   - `mixed_qkv = concat(wq·x, wk·x, wv·x)` in layout `[q(dim 3072 = 24·128) | k(dim 9216 = 24·3·128, head-major then house r=0..2, each 128) | v(dim 4608 = 24·3·64, head-major r=0..2, each 64)]`.
   - `gate_raw = wo_gate · x` `[1536 = 24·64]` (computed from same `x`; NOT convolved and raw, not SiLU yet).
   - `decay_beta = concat(w_decay·x, w_beta·x)` `[96]` (Siphon layout `[decay 24 | beta 72]`; F32).
2. Causal depthwise conv1d (`k=4`, no bias) + SiLU on every channel of `mixed_qkv` only (not gate; Siphon `ml5_gdp_conv1d_silu`, `mistral5.lam:2290-2343`): with weights `w[c,0..3]` where `w[c,3]` is current token and state `s=[x_{t-3},x_{t-2},x_{t-1}]` initialized zero, `y_t = s0*w0 + s1*w1 + s2*w2 + x_t*w3`; then `z_t = silu(y_t)`; state shifts `(s0,s1,s2)←(s1,s2,x_t)`. Prefill maintains state across chunks and saves per-token snapshots for rollback; decode updates state in place. Apply to q,k,v slices only; split resulting `q [24,128]`, `k [24,3,128]`, `v [24,3,64]` per head.
3. Per-head gate parameters: `a_h = exp(A_log[h])`; `dt_h = dt_bias[h]`; `g_h = exp(-a_h * softplus(decay_h + dt_h))` where `decay_h = (w_decay·x)[h]`; `beta_{h,r} = sigmoid((w_beta·x)[h*3+r])` for r=0,1,2 (F32; official notes sigmoid computed in F32 because BF16 >0.998 rounds to 1; Siphon kernel `fast_sigmoid`).
4. L2 normalization (`ml5_gdp_delta_h3`, `mistral5.lam:2468-2475`, exact eps `1e-6`):
   - `q̂_h = q_h * rsqrt(Σ_{d=0..127} q_h[d]² + 1e-6) * (1/sqrt(qk_head_dim))`; `qk_head_dim=128`, so `q_scale = 1/sqrt(128) = 0.08838834764831845` (`mod.rs:1249`).
   - `k̂_{h,r} = k_{h,r} * rsqrt(Σ_d k_{h,r}[d]² + 1e-6)` separately for each r∈{0,1,2}. `v` is NOT normalized.
5. State `S_h ∈ R^{64×128}` (rows v-dim 0..63, cols k-dim 0..127), initialized zero, stored F32. For token t, head h:
   - `S ← g_h * S` (all entries; scalar decay computed from `exp(-exp(A_log)·softplus(w_decay x + dt_bias))`; no lower bound since `decay.lower_bound=null`).
   - For `r=0,1,2` in order: `d_r = S · k̂_{h,r} ∈ R^{64}`; `c_r = beta_{h,r} * (v_{h,r} − d_r)`; `S ← S + c_r ⊗ k̂_{h,r}` (rank-1 outer product; `S_{i,j} += c_r[i] k̂_r[j]`). This is exactly the 3-step GatedDeltaRule recurrence (`mistral5.lam:2502-2521`); it is equivalent to applying 3 Householder-like rank-1 updates sequentially (not `I − β k k^T`; beta multiplies `v − S k`).
   - Output for head: `y_h = S · q̂_h ∈ R^{64}` (using the final S after all 3 updates; `mistral5.lam:2525`).
6. Output gate + norm (`mistral5.lam:2645-2663`): per head `h`, `ỹ_h[i] = y_h[i] * silu(gate_raw[h*64+i])`; then **per-head RMSNorm over the 64-dim group** using the matching 64-slice of `o_norm.weight[h*64..(h+1)*64]` with eps `1e-5`: `z_h[i] = ỹ_h[i] / sqrt(mean_{j<64} ỹ_h[j]² + 1e-5) * o_norm[h*64+i]`. Layout `z = [head-major 64]` length 1536, rounded BF16.
7. Output projection: `attn_out = wo · z` (`wo [3072,1536]`, INT8 dequant), BF16. Then wide residual write (attention connection).

### 3.3 DSA (Dynamic Sparse Attention, 8 layers)

Weights: `wq [4096,3072]`, `wk [256,3072]`, `wv [256,3072]`, `wo [3072,4096]` INT8; indexer `q_input_norm.weight/bias [3072]`, `k_norm.weight/bias [128]`, `wq_b [512,3072]` INT8, `wk [128,3072]` BF16, `weights_proj [4,3072]` BF16. Main attention: `n_heads=16`, `n_kv_heads=1` (MQA), `head_dim=256`, no RoPE (`nope="nope"`; `dsa.rope_head_dim=0`), no qk norm; scale `1/sqrt(256)=1/16=0.0625` (`mod.rs:1434`).

Per token with `x = x_attn` (BF16):
1. Main qkv: `q = reshape(wq·x, [16,256])`, `k = wk·x [256]`, `v = wv·x [256]`; compute F32 scores `s_j = (q·k_j) * (1/16)` for allowed keys.
2. Indexer projection:
   - `x_norm = LayerNorm_{q_input_norm.w,b}(x, eps=1e-6)`.
   - `q_idx = wq_b_dequant · x_norm` → reshape `[4,128]` (INT8 weight dequantised; `mod.rs` dispatch_linear_wm; BF16 output).
   - `kw = concat(wk_indexer · x, weights_proj · x)` raw BF16 `[132]` (works on original x; LayerNorm k is applied after projection: `y_k = LayerNorm_{k_norm.w,b}(kw[0:128], eps=1e-6)`).
   - `w_h = (weights_proj · x)[h]` for h=0..3; `weights_scale = 1/sqrt(idx_dim * idx_heads) = 1/sqrt(512) = 0.044194173824159216` (`mod.rs:2742`).
   - Indexer score for each causal key `k_pos ≤ q_pos`:
     `score(q_pos,k_pos) = Σ_{h=0..3} (w_h * weights_scale) * max(0, q_idx[h] · k_idx[k_pos])`, with `k_idx[k_pos]` = the LayerNormed `y_k` (Siphon BF16 cache) or FP8-dequantized K (Siphon FP8 cache: `sc = max(max|y_k| * 0.002232143, 1e-12)` F32 — literal approximated `1/448`, `mistral5.lam:5375-5404`; `k_idx = fp8_e4m3(y_k/sc) * sc`). **ReLU after each head dot, no softmax across heads/keys.** Current key `k_pos == q_pos` is assigned `score = 3.402823e38` (`FLT_MAX`) in Siphon kernels so self is always selected (`mistral5.lam:2888-2893`, `5442-5447`). Keys `k_pos > q_pos` are not computed.
   - Official vLLM FP8 indexer variant (for parity): additionally per-head quantization `q_scaled = q_idx[h]*q_scale` where `q_scale` is upward power-of-two `(max|q_idx[h]|/448)` with amax floor 1e-10 (UE8M0 scales), and for each key uses cached FP8 `k` with per-token scale `k_scale`; score is `Σ_h (w_h * q_scale_h * weights_scale) * relu(dot_fp8(q_scaled,k_fp8)*k_scale)`. `k_cache` row layout FP8 mode = 128 FP8 bytes + 4-byte scale (132 B/token/layer); Siphon stores that 4-byte scale as F32 (`IdxKCache::Fp8`), official vLLM stores UE8M0/F32 depending MX_SCALE mode. Main model mathematical scores are identical to the BF16 formula before quantization.
3. Top-k selection (`topk=2048`, `ml5_dsa_indexer_topk`, `mistral5.lam:2960-3039`): if `n_keys = q_pos+1 <= topk` the kernel returns immediately (no top-k needed; attention attends all causal keys `0..q_pos`). Otherwise it maps each F32 score to monotonic ordered u32 `u = (bits&0x80000000) ? ~bits : bits^0x80000000` (`float_to_ordered_u32`) and binary-searches the largest threshold `lo` with `count(u >= lo) >= topk`. It writes first all keys with `u > lo` (in atomicAdd order), then keys with `u == lo` until `topk` entries are filled (atomicAdd order among boundary ties is unspecified; the selected set is exact top-2048 by score, with self `+FLT_MAX` always above `lo` so always included). Attention kernels `ml5_dsa_mqa_attention`/`_nvfp4` use `n_attend = (q_pos >= topk) ? topk : q_pos+1`, reading `row_topk[0..n_attend]` only in the sparse branch (dense branch uses `idx` directly). `full` sharing: all 8 DSA blocks own and update their own indexer/top-k buffer. **Siphon indexer diagonal divergence**: Siphon forces the current key's indexer score to `3.402823e38` (`FLT_MAX`) so the current token is always selected; official vLLM (`sparse_attn_indexer.py`, `sparse_mqa_triton.py`) and llama.cpp (`lightning-indexer.cu`, `ops.cpp`) do **not** force the diagonal — they compute the current token's normal score and rely on causal masking/top-k (it is included only if it ranks in top-k, or always in the dense `q_pos < topk` path). Siphon also skips computing indexer q/scores entirely while `start_pos + chunk_len <= 2048` (K cache append still runs every token); upstream computes scores then skips top-k when visible keys ≤ topk.
4. Attention: per head h=0..15, online softmax over the selected keys: scores `s_j = (q_h·K_j)/16` where K_j is BF16 or dequantized NVFP4 K (`E2M1_nibble * f16_scale` per block-16); softmax in F32: `m←max(m,s_j)`, `p_j=exp(s_j-m)` (Siphon `fast_expf`), `acc = acc*exp(m_old-m_new)+p_j*V_j`, `l=l*exp(...)+p_j`; final `out_h = acc/l` cast BF16; V_j is BF16 or dequantized NVFP4 V. Concatenate heads `[16,256]=4096`, project `attn_out = wo · out` `[3072]` BF16.
5. KV append: store raw K,V (BF16 mode) at position `q_pos`, or encode NVFP4 blocks immediately (§2.4) before attention; indexer cache appended similarly (FP8 or BF16) with index `q_pos`. Sparse attention only references committed/current positions; verify step uses speculative positions and rollback overwrites/uses KV slicing with snapshot positions.
6. Siphon top-k attention uses the unordered top-k index set (softmax invariant to key order); dense branch when `q_pos < topk` attends every causal key including current; sparse branch `q_pos >= topk` attends exactly `topk=2048` indices (Siphon always contains current via forced `FLT_MAX`; official vLLM may omit current if its indexer score is not in top-2048).

### 3.4 MoE (28 layers)

Weights (per MoE block): `gate [512,3072]` BF16; `router_biases [512]` F32; `routed_expert_down_proj [768,3072]`, `routed_expert_up_proj [3072,768]`, `shared_experts.w1 [4096,3072]`, `shared_experts.w2 [3072,4096]` INT8 per-row; `routed_expert_norm [768]` BF16; `experts.w1` `[512,4096,768]` stored per format, `experts.w2` `[512,768,4096]`; shortcut `shortcut_moe_reader.read_logit [3]` BF16, `shortcut_moe_pre_norm.weight [3072]` BF16. Expert count 512, top-k 10, hidden 4096, latent 768, shared experts 1.

Inputs at block entry (pre-attention streams `S_b`):
- `x_sc = read(shortcut_moe_reader, S_b)` normalized with `shortcut_moe_pre_norm.weight` (post-attn read is `x_ffn`; `shortcut_moe_pos1=true` makes routed path use pre-mixer read `x_sc`, while shared path always uses `x_ffn`).
- Router logits `l_e = (gate · x_sc)_e` computed BF16-input × BF16 gate with **F32 output**.
- For each expert e: `s_e = sigmoid(l_e)` (F32). Selection key `key_e = s_e + router_biases[e]` because `router_bias_space="score"` (Siphon kernel `bias_on_logits = (router_bias_space=="logit")`, `mistral5.lam:3611`, `mod.rs:2296`). Select 10 distinct experts with largest `key_e`; descending; ties lowest expert index wins (`v > best || (v==best && e<best_idx)`). **Weights use unbiased sigmoid scores**, not biased keys: `w_e = routed_scale * s_e / Σ_{j∈top10} s_j` with `routed_scale=3.16`; if sum=0 all weights 0 (`mistral5.lam:3657-3668`). `NORMALIZED_SIGMOID` = renormalize top-10 selected unbiased sigmoid scores and multiply by 3.16.
- Routed path:
  - `z = dequant(routed_expert_down_proj) · x_sc` → `[768]` (INT8 matrix dequant; BF16).
  - For each selected expert `e` with weight `w_e`: `h_e = clamped_relu2(dequant(w1_e) · z)` (`[4096]` from `[768]`; w1 per-block format MXFP4 / AbsVQ-4D / 8D-256 with exact decode + `H_256` inverse as in §2.3); `y_e = dequant(w2_e) · h_e` (`[768]` from `[4096]`; AbsVQ-8D-16). `z_out = Σ_{e∈top10} w_e * y_e` (combine FP32/appropriate; Siphon accumulates).
  - **Norm placement**: `z_norm = RMSNorm(z_out, routed_expert_norm.weight, eps=1e-5)` applied **after** experts combine, on the 768 latent, before up_proj (`mod.rs:1679-1705`, `moe.py:427-429`). There is no norm on the down_proj input before w1.
  - `routed_out = dequant(routed_expert_up_proj) · z_norm` `[3072]` BF16.
- Shared path (uses `x_ffn` read from post-attention streams, normalized by `ffn_connection` reader + `ffn_norm.weight`):
  - `h_s = clamped_relu2(dequant(shared_w1) · x_ffn)` `[4096]`.
  - `shared_out = dequant(shared_w2) · h_s` `[3072]` BF16.
- FFN delta written via FFN wide connection: `delta = routed_out + shared_out` (bf16/f32 add; Siphon adds routed + shared in wide write). No router weight on shared expert. Then wide residual update.

**`clamped_relu2(x)` exact** (`ml5_clamped_relu2_inplace`, `mistral5.lam:3552-3567`; official matches minus explicit clamp because tanh saturates): `c = bf16(16.0 * tanh(clamp(x/16.0, -10.0, 10.0)))`; `r = max(0, float(c))`; output `bf16(r*r)`. Equivalently `relu(16·tanh(x/16))²` with Siphon's BF16 intermediate rounding; saturation max 256. Scale `squared_relu_tanh_clamp_scale=16.0`.

### 3.5 Dense FFN (4 layers: blocks 0,1,38,39)

`x_ffn = read(ffn_connection, S_post_attn)` (norm weight `ffn_norm.weight`, eps 1e-5); `h = clamped_relu2(dequant(w1)·x_ffn)` with `w1 [12288,3072]` INT8; `ffn_out = dequant(w2)·h` with `w2 [3072,12288]` INT8; write `ffn_out` via FFN wide connection. No gating, no bias.

### 3.6 MTP (depth=3, `mtp_layers.0`)

Weights: `mtp_norm.weight [3072]` (final norm after MTP layer), `mtp_norm_e.weight`, `mtp_norm_h.weight [3072]` (Megatron strategy pre-norms), `mtp_linear [3072,6144]` INT8, `mtp_layers.0.attention_norm`, `ffn_norm`, `shortcut_moe_pre_norm` BF16; DSA weights same shapes as main (`wq [4096,3072]`, `wk/wv [256,3072]`, `wo [3072,4096]`, indexer 4×128, `wq_b [512,3072]`, `wk [128,3072]`, `weights_proj [4,3072]`, q_input/k_norm); MoE weights 512 experts, latent 768, hidden 4096, shared expert, gate+biases, shortcut; expert W1 AbsVQ-8D-256, W2 AbsVQ-8D-16; MTP DSA uses its own KV + FP8/BF16 indexer caches (same allocation logic; `mtp_cfg.dsa.topk=2048`).
- **Input construction** (`ml5_mtp_embed_concat_norm`, `mistral5.lam:5542-5577`; `mod.rs:2017-2056`): for each token position, with `h_target` = main model **final normed** hidden (`target_h`, i.e. `RMSNorm(mix(streams), norm.weight, 1e-5)`; main model writes target_h after final norm; `mod.rs:1823-1842`) and `tok` = the target/next token id paired with it: `e = RMSNorm_{mtp_norm_e.weight}(embed(tok), eps=1e-5)`, `h = RMSNorm_{mtp_norm_h.weight}(h_target, eps=1e-5)`; `concat = [e || h]` (first 3072 embed-normalized, next 3072 target-normalized); `h0 = dequant(mtp_linear) · concat` (`[3072]`). (In this checkpoint `norm_strategy="megatron"` ⇒ both pre-norms applied; target_h is already final-normed and then normalized again by `mtp_norm_h`.)
- **MTP decoder block**:
  1. `x_attn = RMSNorm(h0, attention_norm.weight, 1e-5)`.
  2. `x_sc = RMSNorm(h0, shortcut_moe_pre_norm.weight, 1e-5)` computed from pre-attention `h0` (`shortcut_moe=true`).
  3. DSA on `x_attn` using MTP's own KV/indexer cache at MTP position `pos`, same math as §3.3 (`n_heads=16`, `head_dim=256`, `n_kv_heads=1`, topk=2048, no RoPE, self forced; indexer 4×128). `h1 = h0 + attn_out` (BF16 residual add); compute `x_ffn = RMSNorm(h1, ffn_norm.weight, 1e-5)`.
  4. MoE: router + down_proj on `x_sc` (shortcut), shared expert on `x_ffn`; same routing/activation/latent norm order as §3.4 (`routed_out + shared_out`); `h2 = h1 + routed_out + shared_out`; `h_out = RMSNorm(h2, mtp_norm.weight, 1e-5)` (Siphon `mtp_w.final_norm_w = mtp_norm.weight`, `weights.rs:771`, `mod.rs:2405-2419`).
  5. `logits = output.weight_dequant · h_out` F32; **lm_head is shared** with main model. No wide residual connections/norms in MTP.
- **Greedy `--mtp`**: prompt lookup takes priority when enabled. Otherwise each draft's top-two logit gap determines whether to discard it, keep it and stop, or keep it and continue (up to three drafts). The keep/continue thresholds are 1.5/4.0 for pinned RAM budgets up to 10 GiB and 0.5/2.0 above that. With zero drafts the target processes just the committed token. Stochastic sampling does not use this gate.
- **Prefill priming**: target prefill chunks are up to 256 tokens. For **every non-last chunk**, MTP runs in parallel on shifted tokens `prompt[offset+1 .. offset+chunk_len]` paired with target hidden rows `prompt[offset .. offset+chunk_len-1]`, with `compute_last_logits=false`, extending its KV/indexer cache through all prompt positions. On the **last chunk**, after sampling committed token `t0` from target logits, MTP runs on token sequence `prompt[offset+1..prompt.len()] + [t0]` paired with target hidden rows `[h_target(prompt[offset])..h_target(prompt[prompt.len()-1])]` (length = chunk length; Siphon `mtp_toks = prompt[offset+1..] + [first_tok]`, `mod.rs:815-877`), `compute_last_logits=true`; the last row (target hidden of last prompt token + `mtp_norm_e(embed(t0))` paired with `mtp_norm_h(target_h)`) produces logits and draft `d1` (prediction after t0). MTP KV/indexer positions are now 0..prompt_len-1.
- **Drafting (`depth=3`)**: The prime row produces logits for `d1` (slot 0). Subsequent draft steps `s=1..k-1` (k=`min(draft_steps, depth=3, max_verify-1, capacity-pos-1)`) copy previous MTP `h_out` into `h_in`, feed token `d_s` (embedding) with MTP position `base_pos+s-1`, run one MTP step, cache KV, and sample `d_{s+1}` from slot `s` logits. So depth 3 produces up to **3 sequential draft tokens** using the one MTP layer each step (no independent parallel MTP heads/trees; sequential chain).
- **Verification**: main model runs one batched forward on `verify_toks = [last_tok, d1,…,dk]` at positions `base_pos..base_pos+k` with `TargetHiddenAndAll`, saving GDP snapshots and producing target logits for all rows and target hidden rows. For `i=0..k-1`, compare draft `d_{i+1}` with target distribution from row `i` (row 0 predicts after last_tok): greedy (`temp<=0`) accept if `d_{i+1} == argmax(target_logits[i])`; on first mismatch emit target argmax and stop; if all accepted emit bonus argmax of row `k`. Stochastic (`temp>0`) uses exact speculative rejection against target and draft distributions (`verify_stochastic_draft`: accept with `min(1,p/q)` or resample residual); on first rejection emit resampled token and stop; if all accepted sample bonus token from row k. Main KV beyond accepted cut by resetting `pos=base_pos+accepted_drafts+1`; GDP state restored from snapshot slot `accepted_drafts` (or keep final if all accepted); MTP state rolls back to `base_pos` and catches up by running `run_mtp_from_target_h` over accepted tokens paired with target_h rows starting at row 0 (target hidden of last_tok paired with first accepted/corrected token, etc.), producing next primed `draft_logits_host[0]` for the next round. If MTP unavailable, fallback is plain main-model step.
- `mtp.dsa.sharing=null`, `fp8_kv_cache=false` in original params; Siphon runtime ignores per-MTP `fp8_kv_cache` boolean for cache storage and uses global KV precision (`nvfp4` when manifest `default_kv_precision="nvfp4"`), with FP8 indexer cache when `use_fp8_idx` (`mod.rs:390-439`). `depth` is clamped to `min(depth, 7)`; `max_verify = clamp(depth+1,1,8)`.

## 4. Tekken v15 tokenizer and Mistral v15 chat template

`tekken.json`: config `{"pattern":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+","num_vocab_tokens":262144,"default_vocab_size":262144,"default_num_special_tokens":1000,"version":"v15"}`; 1000 special-token ranks 0..999 (no extra added_tokens). Exact special IDs/strings:

| id | token | id | token | id | token |
|---:|---|---:|---|---:|---|
|0|`<unk>`|13|`[IMG_END]`|32|`[ARGS]`|
|1|`<s>`|14|`[PREFIX]`|33|`[CALL_ID]`|
|2|`</s>`|15|`[MIDDLE]`|34|`[THINK]` (is_control=false)|
|3|`[INST]`|16|`[SUFFIX]`|35|`[/THINK]` (is_control=false)|
|4|`[/INST]`|17|`[SYSTEM_PROMPT]`|36|`[MODEL_SETTINGS]`|
|5|`[AVAILABLE_TOOLS]`|18|`[/SYSTEM_PROMPT]`|37|`[/MODEL_SETTINGS]`|
|6|`[/AVAILABLE_TOOLS]`|19|`[TOOL_CONTENT]`|38..999|`<SPECIAL_n>` placeholders|
|7|`[TOOL_RESULTS]`|20..23|`<SPECIAL_20>`..`<SPECIAL_23>`|||
|8|`[/TOOL_RESULTS]`|24|`[AUDIO]`|||
|9|`[TOOL_CALLS]`|25|`[BEGIN_AUDIO]`|||
|10|`[IMG]`|26..31|`<SPECIAL_26>`..`<SPECIAL_31>`|||
|11|`<pad>`|32..37|see right columns|||
|12|`[IMG_BREAK]`| | | | |

There is no `<think>` token; thinking uses `[THINK]`/`[/THINK]` (ranks 34/35, `is_control=false`; all other special tokens are `is_control=true`). `tekken.json` has 1,000 special-token entries (ranks 0..999) plus 261,144 BPE vocab entries. **Token ID mapping**: special tokens use their 0..999 rank as ID; ordinary BPE vocabulary entry at index `r` maps to `ID = r + 1000` (Siphon `tekken.rs:82-90,117-147,293-304`), covering IDs 1000..262143. Siphon `tekken.rs` implements the split regex, BPE rank merges, and decode (decode omits control tokens when `skip_control=true`, preserving `[THINK]`/`[/THINK]`).

### 4.1 Authoritative Mistral v15 chat template (`mistral-common` `InstructTokenizerV15`)
Reference: `mistral-common` `src/mistral_common/tokens/tokenizers/instruct.py:1397-1546`, `base.py:193-276,438-577`, `test/data/expected/chat-v15-*`; vLLM uses mistral-common `InstructTokenizerV15`. V15 inherits V13 tool format.
1. **BOS**: `<s>` = ID 1.
2. **System messages**: `system` (and `developer`, normalized to system) messages are emitted in order, **one block per message**: `[SYSTEM_PROMPT]` (17) + content + `[/SYSTEM_PROMPT]` (18). `ThinkChunk` in a system message is rejected. A system message block is separate from user/tool blocks; no global merging.
3. **Tools and ModelSettings insertion point**: inserted immediately before the **first user message** (once), tools first, then settings:
   - If `available_tools` nonempty: emit `[AVAILABLE_TOOLS]` (5) + `json.dumps(tools_serialized, ensure_ascii=False)` + `[/AVAILABLE_TOOLS]` (6). Each tool is dumped from its schema object with `function.strict` excluded, preserving object field order/shape; `json.dumps` defaults apply: separators `", "` and `": "` (spaces after commas/colons), `ensure_ascii=False`.
   - If `ModelSettings` is not all-None (`reasoning_effort` default `"high"`, allowed `"low"|"high"|"max"`, `accepts_none=true`; `json_schema` nullable, default `null`): emit `[MODEL_SETTINGS]` (36) + `json.dumps(settings.model_dump(exclude_none=True), ensure_ascii=False)` with **top-level keys sorted alphabetically** + `[/MODEL_SETTINGS]` (37). Default Python separators `", "`/`": "` apply. If both fields are None, emit no settings block. Official template does **not** append `[THINK][/THINK]` automatically.
4. **User message**: `[INST]` (3) + content + `[/INST]` (4). Text chunks concatenate; thinking chunks are unsupported for user. Image chunks encode to `[IMG]` (10) image placeholder runs / `[IMG_BREAK]` (12) / `[IMG_END]` (13) using the image processor; text-only requests have no image tokens. `force_img_first` ordering may move image tokens first in image+text chunks.
5. **Assistant message**:
   - Closed thinking chunks: `[THINK]` (34) + reasoning + `[/THINK]` (35). Top-level `reasoning`/`reasoning_content` becomes a leading closed thinking chunk. Open/unclosed thinking chunks have no `[/THINK]`.
   - Assistant text chunks follow (exact ordered content chunks are preserved for multi-chunk content).
   - Tool calls in order: `[TOOL_CALLS]` (9) + function name + `[ARGS]` (32) + `json.dumps(arguments, ensure_ascii=False)` (Python default separators with spaces; dict insertion order; arrays preserved). **No `[CALL_ID]`** in V13/V15 (`[CALL_ID]` was V11 only).
   - Message end: `</s>` (2) unless the assistant message is marked as a prefix/continued final message (`prefix` true): then no EOS and generation starts from that prefix.
6. **Tool message**: `[TOOL_RESULTS]` (7) + content + `[/TOOL_RESULTS]` (8). **No `[CALL_ID]` and no `[TOOL_CONTENT]`** in V13/V15.
7. **Generation suffix / stopping**: A standard user-ending prompt ends right after `[/INST]`; the model generates assistant text/tools/thinking itself. Stop token EOS = `</s>` (2). `[THINK]`/`[/THINK]` are non-control and preserved by `skip_control` decode.
Expected V15 decoded example (`chat-v15-policy-high-both`):
`<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]U1[/INST]A1[TOOL_CALLS]F1[ARGS]{}[TOOL_CALLS]F2[ARGS]{}</s>[TOOL_RESULTS]R1[/TOOL_RESULTS][TOOL_RESULTS]R2[/TOOL_RESULTS]A2</s>[INST]U2[/INST]`.

### 4.2 Siphon server renderer (`render_mistral5`, `siphon-cli/src/serve/chat.rs:1778-1923`)
Siphon's server implements a text-only subset of the V15 sequence; these are **exact server conventions/deviations** from official mistral-common:
- Start with `<s>` (1). Default reasoning effort `DEFAULT_EFFORT=0.9` (`chat.rs:366`).
- **System merge**: collects all `system`/`developer` text in order, joins nonempty texts with `"\n\n"` into one block `[SYSTEM_PROMPT]` (17) + text + `[/SYSTEM_PROMPT]` (18) (official emits one block per system message).
- **Tools/settings insertion point**: emitted once before the first non-system message (or after loop if none), not specifically before the first user message.
  - Tools: removes `"strict"` from each `.function`, serializes with `serde_json::to_string` = **compact JSON with no spaces** (field order preserved), wrapped `[AVAILABLE_TOOLS]` (5) … `[/AVAILABLE_TOOLS]` (6).
  - Settings: emits only if ending is not `Answer` and `effort > 0.0`; maps `effort<=0.35 → "low"`, `<=0.95 → "high"`, `>0.95 → "max"`; exact bytes `{"reasoning_effort": "<level>"}` (space after colon; `format!` at `chat.rs:1837`), wrapped `[MODEL_SETTINGS]` (36) … `[/MODEL_SETTINGS]` (37). No `json_schema` handling and no `ModelSettings.none()` distinction; omits settings when `effort==0` or ending `Answer`.
- **User**: `[INST]` (3) + text + `[/INST]` (4).
- **Tool**: `[TOOL_RESULTS]` (7) + text + `[/TOOL_RESULTS]` (8); no `[CALL_ID]`/`[TOOL_CONTENT]`.
- **Assistant**: if `reasoning_content`/`reasoning` nonempty emit closed `[THINK]` (34)+reasoning+`[/THINK]` (35); then text; then each call in order `[TOOL_CALLS]` (9)+name+`[ARGS]` (32)+`write_canonical_map` compact JSON with object keys **sorted recursively**, no whitespace, standard JSON escapes, arrays in order (`chat.rs:2415-2452`) — differs from official `json.dumps` default spacing/insertion order. Emits `</s>` (2) unless final message and ending `Continue`.
- **Server ending extensions** (not part of official template): `Answer` appends `[THINK][/THINK]` (34,35); `Call(name)` appends `[TOOL_CALLS]`+name+`[ARGS]`; `AnyCall` appends `[TOOL_CALLS]`; `Generate`/`Bare`/`Continue` append nothing.
No explicit role markers beyond these tokens; assistant content follows user `[/INST]`/tool `[/TOOL_RESULTS]` directly. Token-id special tokens encode as their single special ID; other text uses Tekken BPE. Siphon-5090 has no vision tower; image tokens exist in Tekken (`[IMG]`=10, `[IMG_BREAK]`=12, `[IMG_END]`=13) but `render_mistral5` is text-only (`images=[]`).

## 5. MoE router prediction / lookahead findings (0x0 / sybil-solutions)

No NemoChonk/Mistral-5-specific router-prediction or expert-lookahead study exists in sybil-solutions repos or public writeups found (checked local repos, GitHub code/repos, web; sybil NemoChonk material is vLLM SM120 serving with `RoutedMoEOverlap`, MTP, MXFP4/MXFP8; `local-ai-registry` PR #735 / `registry/launches/vllm-nemochonk-nano-1024k-2x.json`; `local-ai-images/vllm-moet-nemochonk`). Reported sybil evidence is for GLM-5.2/5.3 in `glm53-flash-offload`, `moetier`, and upstream vLLM-Moet `moe_w2_looka.py`:
- **Mechanism**: 0xSero/sybil "layer-ahead router lookahead" runs the **real next-layer router** (same gate weight, sigmoid/selection bias, top-k) on the **current layer's MoE input** (post-attention hidden entering layer L's MoE), which is one residual short of layer L+1's true router input. It is a residency hint only, never alters routing/computation; decode-only, `k=1` layer ahead, top-8 shipped (`GLM53_NV_PREFETCH=1`, `glm53/nv2.py:_predict`). No learned predictor.
- **Measured recall/benefit (GLM-5.3, 42 MoE ×288 experts, top-8, 55 GB RAM + NVMe)**: real next-router lookahead recalls **0.548–0.568 @N=8** of NVMe-served picks (0.563 ledger 55GB, 0.622 ledger 16GB), **0.748–0.771 @N=16**, **0.876–0.888 @N=32**; live same-session A/B: **14.21 → 16.04 tok/s (+13%)**, NVMe misses/token **40.2 → 21.9**. GLM-5.2 `moe_w2_looka.py` reports **71.6%** recall of true top-8 vs **41.3%** previous-token set; GLM-5.3 same-token router lookahead on NVMe picks 0.548 @8 (precision 0.42–0.43).
- **Why route-only/learned predictors fail**: route-only predictor mixes recall only **0.066 @8 / 0.200 @24** on NVMe picks (best all-picks 0.396 @8), 92–95% wasted reads; FIFO prefetch slows down (23.37→23.06/19.42/9.09 tok/s). Edge0-style next-token learned prerouter heads (input = layer N MoE input + top-k one-hots at t,t−1) recall **0.087 @8, 0.165 @16, 0.286 @32** on NVMe picks vs **0.548/0.748/0.876** for same-token real router lookahead — declared FAIL. Serialized weights/layer prefixes fail; 74.1% of NVMe picks are reused at distance 64–255 tokens, so temporal history cannot predict cold misses. Only hidden-state router lookahead worth testing (`moetier/docs/prefetch-predictor-glm53.md`, `prerouter-glm53.md`).
- **Depth/lead-time**: k=1 only production; deeper `k=2..4` with older hidden states loses recall (0.568/0.467/0.409/0.373 @8); best k≥2 simulated +1.6–2.1% at 55GB (gate required +5%) → no patch. Even perfect k=1 lands only 63% (55GB)/29% (16GB) of reads before use (lead time is bottleneck); k2@8+k1@8 0.624 recall, +7.5% sim best; k2@2+k1@8 +13.5% at 16GB.
- **NemoChonk adaptation note**: geometry 28 MoE blocks ×512 experts, top-10, ~3.34 MB/expert (MXFP4) / 1.57+1.65 MB AbsVQ; no sybil measurement yet. If applying the same mechanism, run layer L+1's `gate [512,3072]` (BF16) on layer L's routed-input `x_sc` (or `x_ffn` post-attention for MoE L+1) one layer ahead; exact router formula §3.4; predicted top-10/key scores for prefetch only. Source: `glm53-flash-offload/docs/how-it-works.md` §6; `docs/results.md`; `moetier/docs/prefetch-predictor-glm53.md`, `prerouter-glm53.md`, `prefetch-depth-glm53.results.json`.

## 6. Exactness notes / uncertainties

**ZERO unresolved uncertainties in the decoded checkpoint format and forward math** as implemented by Siphon (`f07100d`) and official `mistral/Mistral5-NemoChonk-Preview` (`16916ca`). Implementation divergences are resolved explicitly above and summarized as facts, not guesses: (a) AbsVQ codebook assets are committed binaries embedded with `include_bytes!`; no codebook-training script is published, so reproducing the exact tables uses the base64/SHA-256 above. (b) `siphon_quant.json` `moe_layers` keys are block indices (13/14 = raw tensor keys `layers.23`/`layers.25`); this resolves the doc-comment wording in `absvq.rs:209`. (c) Siphon vs official vLLM serving-only indexer differences: Siphon keeps `q_idx` BF16, quantizes only K FP8 with FP32 scale `max(amax*0.002232143,1e-12)`, skips indexer scoring while `start_pos+chunk_len <= 2048`, and forces current-token score `FLT_MAX`; official vLLM additionally quantizes Q per head with upward power-of-two UE8M0 scales, computes scores at all positions, and does **not** force the diagonal. Underlying BF16 score formula is identical. (d) Siphon runtime uses global FP8 indexer cache whenever KV precision is NVFP4, including MTP (ignoring MTP params' `fp8_kv_cache:false` boolean for that choice); cache bytes are code-exact 452 B/token/layer (9 DSA caches incl. MTP → 0.497 GiB at 128K), not README's rounded 0.72 GiB budget. (e) Siphon-5090 contains no vision tensors; Tekken image special tokens exist but text-only renderer emits no images. (f) Residual stream dtype: Siphon and llama.cpp store wide-residual streams FP32; official vLLM defaults to BF16 streams and casts read factors/updates to stream dtype. (g) KV cache: original checkpoint/vLLM `params.dsa.fp8_kv_cache=true` uses 528-byte `fp8_ds_mla` rows above; Siphon-5090 replaces all target/MTP KV with the 320-byte NVFP4 format from `siphon_quant.json`. (h) Chat rendering: official `InstructTokenizerV15` (mistral-common) differs from Siphon `render_mistral5` in system-message merging, tools/settings insertion point, JSON whitespace/key ordering, `json_schema` support, `[MODEL_SETTINGS]` omission rules, and server-only `[THINK][/THINK]`/tool-call ending suffixes; both specified exactly in §4.
