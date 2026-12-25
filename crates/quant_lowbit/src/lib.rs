//! Low-bit trellis quantization backends for RTX 5070 (`sm_120a`):
//! - `lamq` — LookAtMyQuant (`lamq_trellis` v4: `rtr*`, `ht*`, `lm*`, `q4_g64`, `nvfp4`, Sylvester⊗Paley RHT)
//! - `exl3` — EXL3 (`ExLlamaV3 v1.7.1`: `mul1` 4-inst ALU codebook, 16×16 circular bit-ring, `H_128`, `exl3_ngram_trellis`)
//! - `kernels` — Blackwell `sm_120a` CUDA cubin loader & typed launchers (`STACK:0`, NO `--use_fast_math`)

pub mod exl3;
pub mod exl3_sass;
pub mod kernels;
pub mod lamq;

pub use exl3::{
    codebook_3inst_f32, codebook_decode_f32, codebook_mcg_f32, codebook_mul1_f16,
    codebook_mul1_f32, decode_exl3_ngram_row_f32, decode_exl3_tile_f32, exl3_linear_f32,
    extract_ring_state16, had128_f32, tile_coord, tile_u32_words, Exl3Codebook, Exl3QuantConfig,
    EXL3_NGRAM_ROW_DIM,
};
pub use exl3_sass::{build_dense_cta_descs, DenseCtaDesc, Exl3SassKernels, Exl3SassShard};
pub use kernels::{
    Exl3MoeTile, LamqFusedRtrMoeTile, LamqTmaMoeTile, LamqWaveUnpackItem, LowbitSm120Kernels,
};
pub use lamq::{
    decode_ht_row_f32, decode_lm_row_f32, decode_rtr_row_f32, f16_bits_to_f32, hadamard_factors,
    mt19937_signs, paley_matrix_i8, rht_in_f32, rht_out_f32, HtSpec, LamqEmbedBucketMeta,
    LamqFormat, LamqLayerMeta, LamqLinearMeta, LamqManifest, RtrSpec,
};
