//! Raw CUDA kernel launches owned by the engine. All memory is caller-managed
//! static scratch/arenas; no allocations happen in these methods.

pub mod attn;
pub mod context;
pub mod nvfp4;
pub mod recurrent;
pub use attn::AttnSm120Kernels;
pub use context::{Bf16GemmKernels, GpuContext, KernelArgs, SampleKernels};
pub use nvfp4::Nvfp4Sm120Kernels;
pub use recurrent::RecurrentSm120Kernels;

use nemochonk_cuda as cuda;
use nemochonk_cuda::{Context, Device, Event, Module, Stream};
use nemochonk_model::codebooks::{ABSVQ4D_U8_K256, ABSVQ8D_U8_K16, ABSVQ8D_U8_K256};
use nemochonk_model::config::ExpertFormat;
use std::ffi::c_void;
use std::sync::OnceLock;

fn env_flag_once(name: &str, cell: &'static OnceLock<bool>) -> bool {
    *cell.get_or_init(|| {
        matches!(
            std::env::var(name).as_deref(),
            Ok("1" | "true" | "TRUE" | "yes" | "on")
        )
    })
}

fn dsa_take128_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    env_flag_once("NEMOCHONK_DSA_TAKE128", &V)
}

fn dsa_qmma_opt_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    env_flag_once("NEMOCHONK_DSA_QMMA_OPT", &V)
}

fn direct_launch_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    env_flag_once("NEMOCHONK_DIRECT_LAUNCH", &V)
}

pub type EResult<T> = Result<T, Box<dyn std::error::Error>>;

pub const DIM: usize = 3072;
pub const TOPK: usize = 10;
pub const VOCAB: usize = 262_144;
pub const LOGIT_ROWS: usize = 8;
pub const DSA_BATCH: usize = 32;
pub const MQA_BATCH: usize = 80;
pub const MAX_CONTEXT: usize = 1_048_576;

/// Device pointers for an INT8 weight matrix [n, k] with per-row FP32 scales.
#[derive(Debug, Clone, Copy)]
pub struct Int8Mat {
    pub w: u64,
    pub scale: u64,
    pub n: usize,
    pub k: usize,
}

/// Device pointers for 3-stream wide residual connection weights.
#[derive(Debug, Clone, Copy)]
pub struct WideConnPtrs {
    pub read: u64,
    pub write: u64,
    pub retention: u64,
}

/// Wide residual read + RMSNorm weight pointers.
#[derive(Debug, Clone, Copy)]
pub struct WideNormPtrs {
    pub conn: WideConnPtrs,
    pub norm_w: u64,
}

/// Device/mapped pointers for one DSA layer's NVFP4 KV cache and FP8 indexer.
#[derive(Debug, Clone, Copy)]
pub struct KvPtrs {
    pub k_q: u64,
    pub k_s: u64,
    pub v_q: u64,
    pub v_s: u64,
    pub idx: u64,
}

/// One Q/K/V conv1d channel-group argument bundle for `gdp_conv_qkv_raw`.
#[derive(Debug, Clone, Copy)]
pub struct GdpConvArg {
    pub input: u64,
    pub weight: u64,
    pub output: u64,
    pub state: u64,
    pub snap: u64,
}

/// GDP state snapshot layout counts (in F32 elements / bytes).
#[derive(Debug, Clone, Copy)]
pub struct GdpSnapLayout {
    pub gdp_layers: usize,
    pub max_snaps: usize,
    pub snapshot_layer_bytes: usize,
    pub state_layer_bytes: usize,
    pub s_elems: usize,
    pub conv_q_elems: usize,
    pub conv_k_elems: usize,
    pub conv_v_elems: usize,
}

/// MTP resident expert record layout.
#[derive(Debug, Clone, Copy)]
pub struct MtpExpertLayout {
    pub w1_format: ExpertFormat,
    pub record_size: usize,
    pub w2_weight_off: usize,
    pub w2_scale_off: usize,
}

/// Summary returned by `run_smoke` (`nemochonk smoke`).
pub struct SmokeReport {
    pub device_name: String,
    pub compute_capability: (i32, i32),
    pub driver_version: i32,
}

pub fn run_smoke() -> EResult<SmokeReport> {
    let _gpu = Gpu::new()?;
    let dev = Device::get(0)?;
    Ok(SmokeReport {
        device_name: dev.name()?,
        compute_capability: dev.compute_capability()?,
        driver_version: cuda::driver_version()?,
    })
}


pub const NORM_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/norm_resid.cubin"));
pub const DENSE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dense_int8.cubin"));
pub const MOE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/moe_absvq.cubin"));
pub const GDP_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gdp.cubin"));
pub const DSA_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dsa.cubin"));
pub const SAMPLE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sample.cubin"));
pub const OPS_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/engine_ops.cubin"));
// sample.cu Scratch plus up to eight parallel target distributions for M=8 verify.
const SAMPLE_SCRATCH_BYTES: usize = 320 * 1024;
const ARGMAX_BLOCKS: u32 = 96;

fn ceil_div(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

pub const DECODE_ROWS: usize = 8;
const DECODE_SLOTS: usize = DECODE_ROWS * TOPK;

/// By-value kernel argument, matching DecodeRoutes in moe_absvq.cu. Only
/// `order` is partitioned by readiness; records and weights stay rank-major
/// within each token. cuLaunchKernel copies the packet before it returns.
#[repr(C)]
pub struct DecodeRoutes {
    pub records: [u64; DECODE_SLOTS],
    pub weights: [f32; DECODE_SLOTS],
    pub order: [u8; DECODE_SLOTS],
}

const _: () = assert!(std::mem::size_of::<DecodeRoutes>() == 1040);

impl DecodeRoutes {
    pub fn new(weights: &[f32]) -> Self {
        let mut routes = Self {
            records: [0; DECODE_SLOTS],
            weights: [0.; DECODE_SLOTS],
            order: [0; DECODE_SLOTS],
        };
        routes.weights[..weights.len()].copy_from_slice(weights);
        routes
    }
}

#[repr(C, align(8))]
struct Args {
    vals: [u64; 24],
    count: usize,
}

const ROW_SMEM: u32 = 3 * 128 * 128 * 2;
const ROW_TMA_SMEM: u32 = 3 * 128 * 64 * 2 + 128;

impl Args {
    fn new() -> Self {
        Args {
            vals: [0; 24],
            count: 0,
        }
    }
    fn p(&mut self, v: u64) -> &mut Self {
        assert!(self.count < 24);
        self.vals[self.count] = v;
        self.count += 1;
        self
    }
    fn i(&mut self, v: i32) -> &mut Self {
        self.p(v as u32 as u64)
    }
    fn f(&mut self, v: f32) -> &mut Self {
        self.p(v.to_bits() as u64)
    }
    fn launch(
        &mut self,
        func: &cuda::Function,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        stream: &Stream,
        routes: Option<&DecodeRoutes>,
        smem: u32,
    ) -> EResult<()> {
        let mut ptrs: [*mut c_void; 24] = [std::ptr::null_mut(); 24];
        for (ptr, val) in ptrs.iter_mut().zip(self.vals.iter_mut()).take(self.count) {
            *ptr = (val as *mut u64).cast();
        }
        let mut n = self.count;
        if let Some(routes) = routes {
            ptrs[n] = std::ptr::from_ref(routes).cast_mut().cast();
            n += 1;
        }
        func.launch(grid, block, smem, Some(stream), &mut ptrs[..n])?;
        Ok(())
    }
}

/// One same-format wave. Offsets index the flattened routing arrays, and
/// every active slot must be unique across all groups in the wave.
pub struct MoeBatch {
    pub rec_ptrs: u64,
    pub group_offs: u64,
    pub group_lens: u64,
    pub slot_ids: u64,
    pub num_groups: usize,
}

// Each field is resolved exactly once. Keeping its module alive is mandatory
// even when CUDA graphs, rather than direct launches, use the handle.
macro_rules! kernels {
    ($($module:ident: $image:ident => [$($kernel:ident),+ $(,)?]),+ $(,)?) => {
        struct Kernels {
            $($module: Module, $( $kernel: cuda::Function, )+)+
        }
        impl Kernels {
            fn load() -> EResult<Self> {
                $(let $module = Module::load_data($image)?;)+
                Ok(Self {
                    $($( $kernel: $module.function(stringify!($kernel))?, )+ $module,)+
                })
            }
        }
        #[test]
        fn all_launch_handles_resolve_at_startup() {
            let gpu = Gpu::new().unwrap();
            $($(assert!(!gpu.k.$kernel.raw().is_null(), stringify!($kernel));)+)+
        }
    };
}

kernels! {
    _norm: NORM_CUBIN => [
        rms_norm_bf16_kernel,
        rms_norm_f32_to_bf16_kernel,
        layer_norm_bf16_kernel,
        wide_residual_read_norm_f32_kernel,
        wide_residual_write_f32_kernel,
        wide_residual_write_read_norm_f32_kernel,
        wide_residual_write_dual_read_norm_f32_kernel,
        host_pack_residual_kernel,
        host_unpack_dual_kernel,
        host_unpack_kernel,
        wide_residual_dual_read_norm_f32_kernel,
        clamped_relu2_inplace_kernel,
        mtp_embed_concat_norm_kernel,
    ],
    _dense: DENSE_CUBIN => [
        int8_attention_bf16_kernel,
        int8_verify_bf16_kernel,
        int8_ffn_bf16_kernel,
        int8_verify_ffn_bf16_kernel,
        int8_ffn_imma_bf16_kernel,
        int8_gemv_f32_indexed_kernel,
        int8_gemv_f32_kernel,
        int8_gemv_bf16_kernel,
        int8_gemm_f32_kernel,
        int8_gemm_bf16_kernel,
        quantize_bf16_to_int8_g128_kernel,
        quantize_bf16_to_int8_row_kernel,
        int8_gemm_imma_row_bf16_kernel,
        int8_ffn_imma_row_bf16_kernel,
        int8_gemm_imma_row_qkv_kernel,
        int8_gemm_imma_row_bf16_tma_kernel,
        int8_ffn_imma_row_bf16_tma_kernel,
        int8_gemm_imma_row_qkv_tma_kernel,
        int8_gemm_imma_g128_qkv_kernel,
        int8_gemm_imma_g128_f32_wide_kernel,
        int8_gemm_imma_g128_bf16_wide_kernel,
        int8_gemm_imma_g128_f32_kernel,
        int8_gemm_imma_g128_bf16_kernel,
        bf16_gemv_f32_kernel,
        bf16_gemv_bf16_kernel,
        bf16_gemm_narrow_f32_kernel,
        gdp_decay_beta_kernel,
        gdp_decay_beta_tiled_kernel,
        bf16_gemm_f32_kernel,
        bf16_gemm_bf16_kernel,
    ],
    _ops: OPS_CUBIN => [
        router_select_from_logits_kernel,
        router_select_bulk_kernel,
        zero_f32_kernel,
        add_f32_kernel,
        gdp_snapshot_restore_kernel,
        embed_to_streams_f32_kernel,
        reap_saliency_accum_kernel,
        moe_combine_slots_kernel,
        moe_combine_slots_q39_kernel,
        moe_scatter_add_slots_kernel,
        moe_scatter_add_slots_i64_kernel,
        i64_to_f32_scale_kernel,
        vec_add_bf16_kernel,
        vec_add3_bf16_kernel,
        sm120_init_u32_kernel,
        sm120_l2_color_scan_kernel,
        sm120_gpu_topology_probe_kernel,
    ],
    _moe: MOE_CUBIN => [
        fwht_256_vec_kernel,
        moe_w1_absvq4d256_routed_kernel,
        moe_w1_mxfp4_routed_kernel,
        moe_w1_absvq8d256_routed_kernel,
        moe_w2_absvq8d16_routed_kernel,
        moe_w2_absvq8d256_routed_kernel,
        moe_w1_absvq8d256_mtp_kernel,
        moe_w1_absvq8d16_mtp_kernel,
        moe_w2_absvq8d16_mtp_kernel,
        moe_w1_absvq4d256_batched_bf16_kernel,
        moe_w1_absvq8d256_batched_bf16_kernel,
        moe_rotate_pack_w1_kernel,
        moe_rotate_pack_w1_a8_kernel,
        moe_w1_a8_s8_wide_kernel,
        moe_w1_8d256_a8_s8_wide_kernel,
        moe_w1_mx_s8_kernel,
        moe_w2_s8_kernel,
        moe_w2_8d256_s8_kernel,
        moe_w1_packed_kernel,
        moe_w1_8d256_packed_kernel,
        moe_w1_mxfp4_batched_bf16_kernel,
        moe_w2_absvq8d16_batched_slots_bf16_kernel,
        moe_w2_absvq8d16_batched_q39_bf16_kernel,
        moe_w2_absvq8d256_batched_slots_bf16_kernel,
        moe_w2_absvq8d256_batched_q39_bf16_kernel,
    ],
    _gdp: GDP_CUBIN => [
        gdp_conv1d_silu_qkv_kernel,
        gdp_conv1d_silu_qkv_vec4_kernel,
        gdp_conv1d_silu_qkv_tree_kernel,
        gdp_delta_h3_wy_kernel,
        gdp_delta_h3_wy_fast_kernel,
        gdp_delta_h3_split_kernel,
        gdp_gate_norm_kernel,
        gdp_delta_h3_gate_norm_kernel,
        gdp_delta_h3_gate_norm_tree_kernel,
    ],
    _dsa: DSA_CUBIN => [
        dsa_kv_append_nvfp4_kernel,
        dsa_kv_compact_tree_kernel,
        dsa_stage_visible_kernel,
        dsa_stage_selected_kernel,
        dsa_stage_selected_persistent_kernel,
        dsa_cache_prepare_kernel,
        dsa_indexer_k_append_128_fp8_kernel,
        dsa_indexer_coarse_pool32_kernel,
        dsa_indexer_coarse_score_q64_kernel,
        dsa_indexer_coarse_select_tile_kernel,
        dsa_indexer_fine_blocks_topk_kernel,
        dsa_indexer_scores_fp8_kernel,
        dsa_indexer_scores_fp8_exact_kernel,
        dsa_indexer_scores_fp8_tree_kernel,
        dsa_indexer_scores_fp8_batched_kernel,
        dsa_pack_queries_fp8_kernel,
        dsa_indexer_qmma_kernel,
        dsa_indexer_qmma_stream_topk_kernel,
        dsa_topk_merge_splits_kernel,
        dsa_topk_hist_kernel,
        dsa_topk_finish_kernel,
        dsa_indexer_topk2048_kernel,
        dsa_indexer_topk2048_batched_kernel,
        dsa_indexer_topk2048_medium_kernel,
        dsa_mqa_top2048_split_kernel,
        dsa_mqa_top2048_qmma_kernel,
        dsa_mqa_top2048_qmma_opt_kernel,
        dsa_mqa_merge12_kernel,
        dsa_mqa_merge4_kernel,
        dsa_mqa_merge_take128_kernel,
        dsa_mqa_attn_nvfp4_batched_split_kernel,
        dsa_mqa_attn_nvfp4_tree_split_kernel,
        dsa_mqa_attn_nvfp4_batched_merge_kernel,
        dsa_mqa_split_kernel,
        dsa_mqa_merge_kernel,
        dsa_mqa_attn_nvfp4_kernel,
    ],
    _sample: SAMPLE_CUBIN => [
        gpu_argmax_f32_kernel,
        gpu_greedy_verify_kernel,
        gpu_argmax_rows_merge_kernel,
        gpu_argmax_margin_f32_kernel,
        gpu_argmax_margin_merge_kernel,
        gpu_argmax_top2_merge_kernel,
        gpu_argmax_merge_kernel,
        gpu_sample_top_p_kernel,
        gpu_sample_from_probs_kernel,
        gpu_cdf_finish_kernel,
        gpu_logits_to_probs_kernel,
        gpu_top_p_digit_kernel,
        gpu_normalize_kernel,
        gpu_spec_verify_kernel,
        gpu_spec_verify_multi_kernel,
        gpu_spec_distribution_kernel,
    ],
}

pub struct Gpu {
    k: Kernels,
    sample_scratch: cuda::DeviceBuf,
    pub cb4d: cuda::DeviceBuf,
    pub cb8d16: cuda::DeviceBuf,
    pub cb8d256: cuda::DeviceBuf,
    pub compute: Stream,
    pub dma: Stream,
    pub stage_stream: Stream,
    pub stage_done: [Event; 2],
    pub mqa_done: [Event; 2],
    pub idx_done: Event,
    _ctx: Context,
}

impl Gpu {
    pub fn new() -> EResult<Gpu> {
        cuda::init()?;
        let dev = Device::get(0)?;
        let ctx = Context::new(&dev)?;
        let (least, greatest) = Stream::priority_range()?;
        let compute = Stream::with_priority(least)?;
        let dma = Stream::with_priority(greatest)?;
        let stage_stream = Stream::with_priority(greatest)?;
        let stage_done = [Event::new()?, Event::new()?];
        let mqa_done = [Event::new()?, Event::new()?];
        let idx_done = Event::new()?;
        let k = Kernels::load()?;
        for f in [k.int8_gemm_imma_row_bf16_kernel, k.int8_ffn_imma_row_bf16_kernel, k.int8_gemm_imma_row_qkv_kernel] {
            f.set_max_dynamic_shared(ROW_SMEM as i32)?;
        }
        for f in [k.int8_gemm_imma_row_bf16_tma_kernel, k.int8_ffn_imma_row_bf16_tma_kernel, k.int8_gemm_imma_row_qkv_tma_kernel] {
            f.set_max_dynamic_shared(ROW_TMA_SMEM as i32)?;
        }
        let cb4d = cuda::DeviceBuf::alloc(ABSVQ4D_U8_K256.len())?;
        cb4d.copy_from_host(&ABSVQ4D_U8_K256)?;
        let cb8d16 = cuda::DeviceBuf::alloc(ABSVQ8D_U8_K16.len())?;
        cb8d16.copy_from_host(&ABSVQ8D_U8_K16)?;
        let cb8d256 = cuda::DeviceBuf::alloc(ABSVQ8D_U8_K256.len())?;
        cb8d256.copy_from_host(&ABSVQ8D_U8_K256)?;
        Ok(Gpu {
            k,
            sample_scratch: cuda::DeviceBuf::alloc(SAMPLE_SCRATCH_BYTES + LOGIT_ROWS * VOCAB * 4)?,
            cb4d,
            cb8d16,
            cb8d256,
            compute,
            dma,
            stage_stream,
            stage_done,
            mqa_done,
            idx_done,
            _ctx: ctx,
        })
    }

    fn go(
        &self,
        func: cuda::Function,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        stream: &Stream,
        args: &mut Args,
    ) -> EResult<()> {
        args.launch(&func, grid, block, stream, None, 0)
    }

    pub fn make_current(&self) -> EResult<()> {
        self._ctx.set_current()?;
        Ok(())
    }

    pub fn h2d(&self, dst: u64, src: &[u8], stream: &Stream) -> EResult<()> {
        cuda::memcpy_h2d_async(dst, src.as_ptr(), src.len(), Some(stream))?;
        Ok(())
    }
    pub fn d2h(&self, dst: &mut [u8], src: u64, stream: &Stream) -> EResult<()> {
        cuda::memcpy_dtoh_async(dst.as_mut_ptr(), src, dst.len(), Some(stream))?;
        Ok(())
    }
    pub fn d2d(&self, dst: u64, src: u64, len: usize, stream: &Stream) -> EResult<()> {
        cuda::memcpy_d2d_async(dst, src, len, Some(stream))?;
        Ok(())
    }

    /// Expose the SM120 L2 physical-page color scan & init kernels for `L2ColoredArena`.
    pub fn alloc_l2_colored_arena(&self, bytes: usize) -> EResult<cuda::L2ColoredArena> {
        let num_sms = Device::get(0)?.attribute(cuda::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;
        let cfg = cuda::L2ColorConfig {
            num_sms,
            ..cuda::L2ColorConfig::default()
        };
        Ok(cuda::L2ColoredArena::alloc_with_scan(
            bytes,
            0,
            &self.k.sm120_l2_color_scan_kernel,
            Some(&self.k.sm120_init_u32_kernel),
            &self.compute,
            cfg,
        )?)
    }

    /// Probe and cache `%smid` GPC boundaries + light-load L2 read latency once per device.
    pub fn gpu_topology(&self, smax_bytes: i32) -> EResult<cuda::GpuTopology> {
        let num_sms = Device::get(0)?.attribute(cuda::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as usize;
        Ok(cuda::GpuTopology::probe_or_cached(
            0,
            num_sms,
            smax_bytes,
            &self.k.sm120_gpu_topology_probe_kernel,
            &self.compute,
        )?)
    }

    // ------------------------------------------------------------------
    // norm_resid
    // ------------------------------------------------------------------
    pub fn rms_norm_bf16(
        &self,
        x: u64,
        w: u64,
        out: u64,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(x).p(w).p(out).i(rows as i32).i(dim as i32).f(eps);
        self.go(
            self.k.rms_norm_bf16_kernel,
            (rows as u32, 1, 1),
            (32, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn rms_norm_f32_to_bf16(
        &self,
        x: u64,
        w: u64,
        out: u64,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(x).p(w).p(out).i(rows as i32).i(dim as i32).f(eps);
        self.go(
            self.k.rms_norm_f32_to_bf16_kernel,
            (rows as u32, 1, 1),
            (32, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn layer_norm_bf16(
        &self,
        x: u64,
        w: u64,
        b: u64,
        out: u64,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(x).p(w).p(b).p(out).i(rows as i32).i(dim as i32).f(eps);
        self.go(
            self.k.layer_norm_bf16_kernel,
            (rows as u32, 1, 1),
            (32, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    /// Fixed model dimension. Each CTA writes all three streams before
    /// emitting the next normalized input(s), possibly over the old deltas.
    pub fn wide_update_raw(
        &self, streams: u64, conn: WideConnPtrs, delta: u64, extra: u64,
        rows: usize, read: WideNormPtrs, out: u64, dual: Option<(u64, u64, u64)>,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(streams).p(conn.write).p(conn.retention).p(delta).p(extra)
            .p(read.conn.read).p(read.norm_w).p(out);
        let kernel = if let Some((logit, norm, dst)) = dual {
            a.p(logit).p(norm).p(dst);
            self.k.wide_residual_write_dual_read_norm_f32_kernel
        } else {
            self.k.wide_residual_write_read_norm_f32_kernel
        };
        self.go(kernel, (rows as u32, 1, 1), (384, 1, 1), &self.compute, &mut a)
    }

    pub fn host_pack_from_raw(
        &self, streams: u64, conn: WideConnPtrs, delta: u64,
        ffn: WideNormPtrs, x_ffn: u64, dst: u64, rows: usize,
    ) -> EResult<()> {
        self.go(
            self.k.host_pack_residual_kernel, (rows as u32, 1, 1), (384, 1, 1), &self.compute,
            Args::new().p(streams).p(conn.write).p(conn.retention).p(delta)
                .p(ffn.conn.read).p(ffn.norm_w).p(x_ffn).p(dst),
        )
    }

    pub fn host_unpack_residual_raw(
        &self, src: u64, streams: u64, conn: WideConnPtrs, routed: u64,
        shared: u64, rows: usize, dual: Option<(WideNormPtrs, u64, u64, u64, u64)>,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(src).p(conn.write).p(conn.retention).p(routed).p(shared).p(streams);
        if let Some((read, out, sc, norm, x_sc)) = dual {
            self.go(
                self.k.host_unpack_dual_kernel, (rows as u32, 1, 1), (384, 1, 1), &self.compute,
                a.p(read.conn.read).p(read.norm_w).p(out).p(sc).p(norm).p(x_sc),
            )
        } else {
            self.go(self.k.host_unpack_kernel, (rows as u32, 6, 1), (64, 1, 1), &self.compute, &mut a)
        }
    }

    pub fn wide_read_f32(
        &self,
        streams: u64,
        read_logit: u64,
        norm_w: u64,
        out: u64,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(streams)
            .p(read_logit)
            .p(norm_w)
            .p(out)
            .i(rows as i32)
            .i(dim as i32)
            .f(eps);
        self.go(
            self.k.wide_residual_read_norm_f32_kernel,
            (rows as u32, 1, 1),
            (384, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn wide_write_f32(
        &self,
        streams_in: u64,
        write_logit: u64,
        retention_logit: u64,
        delta: u64,
        extra: u64,
        streams_out: u64,
        rows: usize,
        dim: usize,
        max_forget: f32,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(streams_in)
            .p(write_logit)
            .p(retention_logit)
            .p(delta)
            .p(extra)
            .p(streams_out)
            .i(rows as i32)
            .i(dim as i32)
            .f(max_forget);
        self.go(
            self.k.wide_residual_write_f32_kernel,
            (rows as u32, 6, 1),
            (64, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wide_dual_read_f32(
        &self,
        streams: u64,
        attn_logit: u64,
        attn_norm: u64,
        sc_logit: u64,
        sc_norm: u64,
        attn_out: u64,
        sc_out: u64,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(streams)
            .p(attn_logit)
            .p(attn_norm)
            .p(sc_logit)
            .p(sc_norm)
            .p(attn_out)
            .p(sc_out)
            .i(rows as i32)
            .i(dim as i32)
            .f(eps);
        self.go(
            self.k.wide_residual_dual_read_norm_f32_kernel,
            (rows as u32, 1, 1),
            (384, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn clamped_relu2_inplace(&self, x: u64, n: usize) -> EResult<()> {
        let mut a = Args::new();
        a.p(x).i(n as i32);
        self.go(
            self.k.clamped_relu2_inplace_kernel,
            (ceil_div(n, 2048), 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn mtp_embed_concat_norm(
        &self,
        embed: u64,
        target: u64,
        w_e: u64,
        w_h: u64,
        out: u64,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(embed)
            .p(target)
            .p(w_e)
            .p(w_h)
            .p(out)
            .i(rows as i32)
            .i(dim as i32)
            .f(eps);
        self.go(
            self.k.mtp_embed_concat_norm_kernel,
            (rows as u32, 2, 1),
            (32, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    // ------------------------------------------------------------------
    // dense_int8
    // ------------------------------------------------------------------
    pub fn attention_decode_raw(
        &self, x: u64, rows: usize, use_mma: bool, projections: &[(Int8Mat, u64)],
    ) -> EResult<()> {
        assert!((2..=4).contains(&projections.len()));
        debug_assert!(use_mma || x & 31 == 0);
        let mut a = Args::new();
        a.p(x).i(rows as i32).i(use_mma as i32);
        let mut channels = 0;
        for &(w, out) in projections {
            a.p(w.w).p(w.scale).p(out).i(w.n as i32);
            channels += w.n;
        }
        for _ in projections.len()..4 {
            a.p(0).p(0).p(0).i(0);
        }
        let blocks = channels / if use_mma { 16 } else { 8 };
        self.go(
            self.k.int8_attention_bf16_kernel, (blocks as u32, 1, 1),
            (256, 1, 1), &self.compute, &mut a,
        )
    }

    pub fn verify_linear(
        &self, w: u64, scale: u64, x: u64, out: u64, rows: usize, n: usize,
    ) -> EResult<()> {
        self.go(
            self.k.int8_verify_bf16_kernel, (ceil_div(n, 16), 1, 1),
            (256, 1, 1), &self.compute,
            Args::new().p(w).p(scale).p(x).p(out).i(rows as i32).i(n as i32),
        )
    }

    /// Engine W1 inputs have a fixed 3072-column, 32-byte aligned stride.
    pub fn ffn_decode_raw(
        &self, w: Int8Mat, x: u64, out: u64, rows: usize, split_k: bool,
    ) -> EResult<()> {
        debug_assert_eq!(w.k, DIM);
        debug_assert_eq!((w.w & 15) | (x & 31), 0);
        debug_assert!((1..=8).contains(&rows));
        let (func, width) = if split_k || rows >= 4 {
            (self.k.int8_verify_ffn_bf16_kernel, 16)
        } else {
            (self.k.int8_ffn_bf16_kernel, 8)
        };
        self.go(
            func, (ceil_div(w.n, width), 1, 1), (256, 1, 1), &self.compute,
            Args::new().p(w.w).p(w.scale).p(x).p(out).i(rows as i32).i(w.n as i32),
        )
    }

    pub fn ffn_imma_raw(
        &self, w: Int8Mat, x_q: u64, scales: u64, out: u64, rows: usize,
    ) -> EResult<()> {
        debug_assert!(Self::wide_imma(rows, w.n, w.k) && out & 15 == 0);
        self.go(
            self.k.int8_ffn_imma_bf16_kernel,
            ((rows / 64) as u32, (w.n / 128) as u32, 1), (128, 1, 1), &self.compute,
            Args::new().p(w.w).p(w.scale).p(x_q).p(scales).p(out)
                .i(rows as i32).i(w.n as i32).i(w.k as i32),
        )
    }

    pub fn indexed_head(
        &self, w: u64, scale: u64, x: u64, out: u64, n: usize, ids: u64,
    ) -> EResult<()> {
        self.go(
            self.k.int8_gemv_f32_indexed_kernel, (ceil_div(n, 8), 1, 1),
            (256, 1, 1), &self.compute,
            Args::new().p(w).p(scale).p(x).p(out).i(n as i32)
                .i(DIM as i32).p(ids),
        )
    }

    pub fn int8_linear(
        &self,
        w: u64,
        scale: u64,
        x: u64,
        out: u64,
        m: usize,
        n: usize,
        k: usize,
        out_f32: bool,
    ) -> EResult<()> {
        self.int8_linear_batch(w, scale, x, out, m, n, k, out_f32, m)
    }

    pub fn int8_linear_batch(
        &self,
        w: u64,
        scale: u64,
        x: u64,
        out: u64,
        m: usize,
        n: usize,
        k: usize,
        out_f32: bool,
        batch: usize,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(w).p(scale).p(x).p(out).i(m as i32).i(n as i32).i(k as i32);
        if batch <= 8 {
            let func = if out_f32 {
                self.k.int8_gemv_f32_kernel
            } else {
                self.k.int8_gemv_bf16_kernel
            };
            self.go(
                func,
                (ceil_div(n, 8), 1, 1),
                (256, 1, 1),
                &self.compute,
                &mut a,
            )
        } else {
            let func = if out_f32 {
                self.k.int8_gemm_f32_kernel
            } else {
                self.k.int8_gemm_bf16_kernel
            };
            self.go(
                func,
                (ceil_div(n, 32), ceil_div(m, 32), 1),
                (128, 1, 1),
                &self.compute,
                &mut a,
            )
        }
    }

    /// Quantize once into caller-owned [M,K] bytes and [M,K/128] FP32 scales.
    pub fn quantize_bf16_to_int8_g128(
        &self, x: u64, x_q: u64, x_scale: u64, m: usize, k: usize,
    ) -> EResult<()> {
        if m == 0 || k == 0 || !k.is_multiple_of(128) || !x.is_multiple_of(16) || !x_q.is_multiple_of(16) {
            return Err("quantize_bf16_to_int8_g128: invalid shape or unaligned buffer".into());
        }
        let mut a = Args::new();
        a.p(x).p(x_q).p(x_scale).i(m.try_into()?).i(k.try_into()?);
        self.go(
            self.k.quantize_bf16_to_int8_g128_kernel,
            (ceil_div(m * (k / 128), 8), 1, 1),
            (128, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn quantize_row(&self, x: u64, q: u64, s: u64, m: usize, k: usize) -> EResult<()> {
        self.go(
            self.k.quantize_bf16_to_int8_row_kernel, (m as u32, 1, 1), (256, 1, 1),
            &self.compute, Args::new().p(x).p(q).p(s).i(k as i32),
        )
    }

    pub fn row_gemm_raw(
        &self, w: Int8Mat, q: u64, s: u64, out: u64, m: usize, relu: bool,
    ) -> EResult<()> {
        debug_assert!(m.is_multiple_of(128) && w.n.is_multiple_of(128) && w.k.is_multiple_of(384));
        if (w.w | q).is_multiple_of(16) {
            let mut tw = cuda::encode_tensor_map_2d_u8(
                w.w, w.n, w.k, 128, 64, cuda::CU_TENSOR_MAP_SWIZZLE_64B,
            )?;
            let mut tx = cuda::encode_tensor_map_2d_u8(
                q, m, w.k, 128, 64, cuda::CU_TENSOR_MAP_SWIZZLE_64B,
            )?;
            let mut sw = w.scale;
            let mut sx = s;
            let mut dst = out;
            let mut n = w.n as i32;
            let mut k = w.k as i32;
            let f = if relu {
                self.k.int8_ffn_imma_row_bf16_tma_kernel
            } else {
                self.k.int8_gemm_imma_row_bf16_tma_kernel
            };
            let mut params: [*mut c_void; 7] = [
                (&mut tw as *mut cuda::CUtensorMap).cast(),
                (&mut sw as *mut u64).cast(),
                (&mut tx as *mut cuda::CUtensorMap).cast(),
                (&mut sx as *mut u64).cast(),
                (&mut dst as *mut u64).cast(),
                (&mut n as *mut i32).cast(),
                (&mut k as *mut i32).cast(),
            ];
            f.launch(
                ((m / 128) as u32, (w.n / 128) as u32, 1),
                (256, 1, 1),
                ROW_TMA_SMEM,
                Some(&self.compute),
                &mut params,
            )?;
            return Ok(());
        }
        let f = if relu { self.k.int8_ffn_imma_row_bf16_kernel } else { self.k.int8_gemm_imma_row_bf16_kernel };
        Args::new().p(w.w).p(w.scale).p(q).p(s).p(out).i(w.n as i32).i(w.k as i32)
            .launch(&f, ((m / 128) as u32, (w.n / 128) as u32, 1), (256, 1, 1), &self.compute, None, ROW_SMEM)
    }

    pub fn qkv_imma_raw(
        &self, p: &[(Int8Mat, u64)], q: u64, s: u64, m: usize, row: bool,
    ) -> EResult<()> {
        let [(wq, oq), (wk, ok), (wv, ov)] = p else { return Err("QKV requires three outputs".into()) };
        debug_assert!(p.iter().all(|(w, _)| w.k == 3072 && w.n % 128 == 0));
        let n = wq.n + wk.n + wv.n;
        if row && (wq.w | q).is_multiple_of(16) {
            let mut tw = cuda::encode_tensor_map_2d_u8(
                wq.w, n, 3072, 128, 64, cuda::CU_TENSOR_MAP_SWIZZLE_64B,
            )?;
            let mut tx = cuda::encode_tensor_map_2d_u8(
                q, m, 3072, 128, 64, cuda::CU_TENSOR_MAP_SWIZZLE_64B,
            )?;
            let mut sw = wq.scale;
            let mut sx = s;
            let mut dst_q = *oq;
            let mut dst_k = *ok;
            let mut dst_v = *ov;
            let mut nq = wq.n as i32;
            let mut nk = wk.n as i32;
            let mut nv = wv.n as i32;
            let mut params: [*mut c_void; 10] = [
                (&mut tw as *mut cuda::CUtensorMap).cast(),
                (&mut sw as *mut u64).cast(),
                (&mut tx as *mut cuda::CUtensorMap).cast(),
                (&mut sx as *mut u64).cast(),
                (&mut dst_q as *mut u64).cast(),
                (&mut dst_k as *mut u64).cast(),
                (&mut dst_v as *mut u64).cast(),
                (&mut nq as *mut i32).cast(),
                (&mut nk as *mut i32).cast(),
                (&mut nv as *mut i32).cast(),
            ];
            self.k.int8_gemm_imma_row_qkv_tma_kernel.launch(
                ((m / 128) as u32, (n / 128) as u32, 1),
                (256, 1, 1),
                ROW_TMA_SMEM,
                Some(&self.compute),
                &mut params,
            )?;
            return Ok(());
        }
        let (f, bm, threads, smem) = if row {
            (self.k.int8_gemm_imma_row_qkv_kernel, 128, 256, ROW_SMEM)
        } else {
            (self.k.int8_gemm_imma_g128_qkv_kernel, 64, 128, 0)
        };
        Args::new().p(wq.w).p(wq.scale).p(q).p(s).p(*oq).p(*ok).p(*ov)
            .i(wq.n as i32).i(wk.n as i32).i(wv.n as i32)
            .launch(&f, ((m / bm) as u32, (n / 128) as u32, 1), (threads, 1, 1), &self.compute, None, smem)
    }

    // Same complete-rotation and single-wave rules as nemochonk-kernels.
    pub fn wide_imma(m: usize, n: usize, k: usize) -> bool {
        m.is_multiple_of(64) && n.is_multiple_of(128) && k.is_multiple_of(256)
            && (m / 64) * (n / 128) > 48 && n / 128 <= 65535
    }

    /// Optional prefill path. The activation buffers may be shared across projections.
    pub fn int8_gemm_imma_g128(
        &self, w: u64, w_scale: u64, x_q: u64, x_scale: u64, out: u64,
        m: usize, n: usize, k: usize, out_f32: bool,
    ) -> EResult<()> {
        if m == 0 || n == 0 || k == 0 || !k.is_multiple_of(128) || !(w | x_q).is_multiple_of(16)
            || !out.is_multiple_of(if out_f32 { 8 } else { 4 })
        {
            return Err("int8_gemm_imma_g128: invalid shape or unaligned buffer".into());
        }
        let mut a = Args::new();
        a.p(w).p(w_scale).p(x_q).p(x_scale).p(out)
            .i(m.try_into()?).i(n.try_into()?).i(k.try_into()?);
        let wide = Self::wide_imma(m, n, k) && (out_f32 || x_scale.is_multiple_of(8));
        let func = match (wide, out_f32) {
            (true, true) => self.k.int8_gemm_imma_g128_f32_wide_kernel,
            (true, false) => self.k.int8_gemm_imma_g128_bf16_wide_kernel,
            (false, true) => self.k.int8_gemm_imma_g128_f32_kernel,
            (false, false) => self.k.int8_gemm_imma_g128_bf16_kernel,
        };
        let grid = if wide {
            (ceil_div(m, 64), ceil_div(n, 128), 1)
        } else {
            (ceil_div(n, 64), ceil_div(m, 64), 1)
        };
        self.go(func, grid, (128, 1, 1), &self.compute, &mut a)
    }

    pub fn bf16_linear(
        &self,
        w: u64,
        x: u64,
        out: u64,
        m: usize,
        n: usize,
        k: usize,
        out_f32: bool,
    ) -> EResult<()> {
        self.bf16_linear_batch(w, x, out, m, n, k, out_f32, m)
    }

    pub fn bf16_linear_batch(
        &self,
        w: u64,
        x: u64,
        out: u64,
        m: usize,
        n: usize,
        k: usize,
        out_f32: bool,
        batch: usize,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(w).p(x).p(out).i(m as i32).i(n as i32).i(k as i32);
        if batch <= 8 {
            let func = if out_f32 {
                self.k.bf16_gemv_f32_kernel
            } else {
                self.k.bf16_gemv_bf16_kernel
            };
            self.go(
                func,
                (ceil_div(n, 8), 1, 1),
                (256, 1, 1),
                &self.compute,
                &mut a,
            )
        } else if out_f32 && k == 3072 && n <= 96 && (w | x) & 15 == 0 {
            self.go(
                self.k.bf16_gemm_narrow_f32_kernel,
                (ceil_div(n, 8), ceil_div(m, 16), 1),
                (256, 1, 1),
                &self.compute,
                &mut a,
            )
        } else {
            let func = if out_f32 {
                self.k.bf16_gemm_f32_kernel
            } else {
                self.k.bf16_gemm_bf16_kernel
            };
            self.go(
                func,
                (ceil_div(n, 32), ceil_div(m, 32), 1),
                (128, 1, 1),
                &self.compute,
                &mut a,
            )
        }
    }

    // ------------------------------------------------------------------
    // moe_absvq
    // ------------------------------------------------------------------
    #[allow(clippy::too_many_arguments)]
    pub fn router_select_from_logits(
        &self,
        logits: u64,
        biases: u64,
        expert_masks: u64,
        ids_dev: u64,
        weights_dev: u64,
        counters: u64,
        m: usize,
        layer: i32,
        routed_scale: f32,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(logits)
            .p(biases)
            .p(expert_masks)
            .p(ids_dev)
            .p(weights_dev)
            .p(counters)
            .i(m as i32)
            .i(layer)
            .f(routed_scale);
        let (kernel, warps) = if m >= 32 {
            (self.k.router_select_bulk_kernel, 8)
        } else {
            (self.k.router_select_from_logits_kernel, 1)
        };
        self.go(kernel, (ceil_div(m, warps), 1, 1), (32 * warps as u32, 1, 1), &self.compute, &mut a)
    }

    pub fn zero_f32(&self, x: u64, n: usize) -> EResult<()> {
        let mut a = Args::new();
        a.p(x).i(n as i32);
        self.go(
            self.k.zero_f32_kernel,
            (ceil_div(n, 256), 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn add_f32(&self, a_ptr: u64, b_ptr: u64, out: u64, n: usize) -> EResult<()> {
        let mut a = Args::new();
        a.p(a_ptr).p(b_ptr).p(out).i(n as i32);
        self.go(
            self.k.add_f32_kernel,
            (ceil_div(n, 256), 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn fwht_256_vec(&self, x_bf16: u64, out_f32: u64, rows: usize, dim: usize) -> EResult<()> {
        let mut a = Args::new();
        a.p(x_bf16).p(out_f32).i(rows as i32).i(dim as i32);
        self.go(
            self.k.fwht_256_vec_kernel,
            ((rows * (dim / 256)) as u32, 1, 1),
            (32, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn routed_w1(
        &self,
        routes: &DecodeRoutes,
        fmt: ExpertFormat,
        z: u64,
        h: u64,
        range: std::ops::Range<usize>,
    ) -> EResult<()> {
        if range.is_empty() {
            return Ok(());
        }
        let mut a = Args::new();
        a.p(z);
        let func = match fmt {
            ExpertFormat::Mxfp4 => &self.k.moe_w1_mxfp4_routed_kernel,
            ExpertFormat::AbsVq4d256 => {
                a.p(self.cb4d.ptr());
                &self.k.moe_w1_absvq4d256_routed_kernel
            }
            ExpertFormat::AbsVq8d256 => {
                a.p(self.cb8d256.ptr());
                &self.k.moe_w1_absvq8d256_routed_kernel
            }
            other => return Err(format!("unsupported routed_w1 format {other:?}").into()),
        };
        a.p(h).i(range.start as i32);
        a.launch(func, (16, range.len() as u32, 1), (256, 1, 1), &self.compute, Some(routes), 0)
    }

    pub fn routed_w2(
        &self,
        routes: &DecodeRoutes,
        fmt: ExpertFormat,
        h: u64,
        weight_off: usize,
        scale_off: usize,
        out: u64,
        rows: usize,
    ) -> EResult<()> {
        let (func, cb) = match fmt {
            ExpertFormat::AbsVq8d16 => (&self.k.moe_w2_absvq8d16_routed_kernel, self.cb8d16.ptr()),
            ExpertFormat::AbsVq8d256 => (&self.k.moe_w2_absvq8d256_routed_kernel, self.cb8d256.ptr()),
            other => return Err(format!("unsupported routed_w2 format {other:?}").into()),
        };
        let mut a = Args::new();
        a.p(h).i(weight_off as i32).i(scale_off as i32).p(cb).p(out);
        a.launch(
            func, (96, rows as u32, 1),
            (256, 1, 1), &self.compute, Some(routes), 0,
        )
    }

    /// MTP's expert table is entirely resident. W1 resolves the router IDs
    /// against this table and publishes one address per slot for W2.
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_experts_raw(
        &self,
        z: u64,
        ids: u64,
        weights: u64,
        base: u64,
        records: u64,
        h: u64,
        out: u64,
        rows: usize,
        layout: MtpExpertLayout,
    ) -> EResult<()> {
        let (w1_func, w1_cb) = match layout.w1_format {
            ExpertFormat::AbsVq8d256 => (self.k.moe_w1_absvq8d256_mtp_kernel, self.cb8d256.ptr()),
            ExpertFormat::AbsVq8d16 => (self.k.moe_w1_absvq8d16_mtp_kernel, self.cb8d16.ptr()),
            other => return Err(format!("unsupported MTP W1 format {other:?}").into()),
        };
        let mut a = Args::new();
        a.p(z).p(ids).p(base).i(layout.record_size as i32).p(w1_cb).p(h).p(records);
        self.go(
            w1_func, (16, TOPK as u32, rows as u32),
            (256, 1, 1), &self.compute, &mut a,
        )?;
        let mut a = Args::new();
        a.p(h).p(records).p(weights).i(layout.w2_weight_off as i32).i(layout.w2_scale_off as i32)
            .p(self.cb8d16.ptr()).p(out);
        self.go(
            self.k.moe_w2_absvq8d16_mtp_kernel, (96, rows as u32, 1),
            (256, 1, 1), &self.compute, &mut a,
        )
    }

    /// AbsVQ-4D-256 batched W1: F32 rotated input, BF16 h_slots output.
    pub fn w1_batched_absvq4d_bf16(
        &self,
        z_rot: u64,
        tok_ids: u64,
        batch: &MoeBatch,
        scale_off: u64,
        h_slots_bf16: u64,
    ) -> EResult<()> {
        self.batched_w1(
            self.k.moe_w1_absvq4d256_batched_bf16_kernel,
            z_rot,
            tok_ids,
            batch,
            scale_off,
            h_slots_bf16,
            None,
        )
    }

    /// AbsVQ-8D-256 batched W1 (V3): F32 rotated input, BF16 h_slots output.
    pub fn w1_batched_absvq8d256_bf16(
        &self,
        z_rot: u64,
        tok_ids: u64,
        batch: &MoeBatch,
        scale_off: u64,
        h_slots_bf16: u64,
    ) -> EResult<()> {
        self.batched_w1(
            self.k.moe_w1_absvq8d256_batched_bf16_kernel,
            z_rot,
            tok_ids,
            batch,
            scale_off,
            h_slots_bf16,
            Some(self.cb8d256.ptr()),
        )
    }

    pub fn rotate_pack_w1(&self, x: u64, packed: u64, rows: usize) -> EResult<()> {
        self.go(
            self.k.moe_rotate_pack_w1_kernel, (ceil_div(rows * 3, 8), 1, 1), (256, 1, 1),
            &self.compute, Args::new().p(x).p(packed).i(rows as i32),
        )
    }

    #[cfg(test)]
    pub fn pack_w1(&self, x: u64, packed: u64, rows: usize) -> EResult<()> {
        let mut a = Args::new();
        a.p(x).p(packed).i(rows as i32);
        let reference = self.k._moe.function("moe_pack_w1_kernel")?;
        self.go(reference, (ceil_div(rows * 3, 8), 1, 1), (256, 1, 1), &self.compute, &mut a)
    }

    pub fn w1_packed(
        &self, fmt: ExpertFormat, packed: u64, tok_ids: u64, batch: &MoeBatch, scale_off: u64, h: u64,
    ) -> EResult<()> {
        let (f, cb) = match fmt {
            ExpertFormat::AbsVq4d256 => (self.k.moe_w1_packed_kernel, None),
            ExpertFormat::AbsVq8d256 => (self.k.moe_w1_8d256_packed_kernel, Some(self.cb8d256.ptr())),
            other => return Err(format!("unsupported packed W1 format {other:?}").into()),
        };
        self.batched_w1(f, packed, tok_ids, batch, scale_off, h, cb)
    }

    /// MXFP4 batched W1: BF16 input and BF16 h_slots output.
    pub fn w1_batched_mxfp4_bf16(
        &self,
        z_bf16: u64,
        tok_ids: u64,
        batch: &MoeBatch,
        scale_off: u64,
        h_slots_bf16: u64,
    ) -> EResult<()> {
        self.batched_w1(
            self.k.moe_w1_mxfp4_batched_bf16_kernel,
            z_bf16,
            tok_ids,
            batch,
            scale_off,
            h_slots_bf16,
            None,
        )
    }

    /// Three 256-byte planes of rotated signed bytes, each with an F32 scale.
    pub fn rotate_pack_w1_a8(&self, x: u64, packed: u64, rows: usize) -> EResult<()> {
        self.go(
            self.k.moe_rotate_pack_w1_a8_kernel, (ceil_div(rows * 3, 8), 1, 1), (256, 1, 1),
            &self.compute, Args::new().p(x).p(packed).i(rows as i32),
        )
    }

    pub fn w1_s8(
        &self, fmt: ExpertFormat, x: u64, ids: u64, batch: &MoeBatch, scale: u64, h: u64,
    ) -> EResult<()> {
        let (f, cb) = match fmt {
            ExpertFormat::Mxfp4 => (self.k.moe_w1_mx_s8_kernel, None),
            ExpertFormat::AbsVq4d256 => (self.k.moe_w1_a8_s8_wide_kernel, None),
            ExpertFormat::AbsVq8d256 => (self.k.moe_w1_8d256_a8_s8_wide_kernel, Some(self.cb8d256.ptr())),
            other => return Err(format!("unsupported s8 W1 format {other:?}").into()),
        };
        self.batched_w1(f, x, ids, batch, scale, h, cb)
    }

    pub fn row_gemm_legacy_raw(
        &self, w: Int8Mat, q: u64, s: u64, out: u64, m: usize, relu: bool,
    ) -> EResult<()> {
        let f = if relu {
            self.k.int8_ffn_imma_row_bf16_kernel
        } else {
            self.k.int8_gemm_imma_row_bf16_kernel
        };
        Args::new().p(w.w).p(w.scale).p(q).p(s).p(out).i(w.n as i32).i(w.k as i32)
            .launch(&f, ((m / 128) as u32, (w.n / 128) as u32, 1), (256, 1, 1), &self.compute, None, ROW_SMEM)
    }

    pub fn qkv_imma_row_legacy_raw(
        &self, p: &[(Int8Mat, u64)], q: u64, s: u64, m: usize,
    ) -> EResult<()> {
        let [(wq, oq), (wk, ok), (wv, ov)] = p else { return Err("QKV requires three outputs".into()) };
        let n = wq.n + wk.n + wv.n;
        Args::new().p(wq.w).p(wq.scale).p(q).p(s).p(*oq).p(*ok).p(*ov)
            .i(wq.n as i32).i(wk.n as i32).i(wv.n as i32)
            .launch(&self.k.int8_gemm_imma_row_qkv_kernel, ((m / 128) as u32, (n / 128) as u32, 1), (256, 1, 1), &self.compute, None, ROW_SMEM)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn w2_s8(
        &self, fmt: ExpertFormat, h: u64, weights: u64, batch: &MoeBatch, wo: u64, so: u64, ids: u64, z: u64,
    ) -> EResult<()> {
        let (f, cb) = match fmt {
            ExpertFormat::AbsVq8d16 => (self.k.moe_w2_s8_kernel, None),
            ExpertFormat::AbsVq8d256 => (self.k.moe_w2_8d256_s8_kernel, Some(self.cb8d256.ptr())),
            other => return Err(format!("unsupported s8 W2 format {other:?}").into()),
        };
        self.batched_w2_q39(f, h, weights, batch, wo, so, ids, z, cb)
    }

    #[allow(clippy::too_many_arguments)]
    fn batched_w1(
        &self,
        func: cuda::Function,
        z: u64,
        tok_ids: u64,
        batch: &MoeBatch,
        scale_off: u64,
        h_slots: u64,
        extra_cb: Option<u64>,
    ) -> EResult<()> {
        if batch.num_groups == 0 {
            return Ok(());
        }
        let mut a = Args::new();
        a.p(z)
            .p(tok_ids)
            .p(batch.slot_ids)
            .p(batch.rec_ptrs)
            .p(batch.group_offs)
            .p(batch.group_lens)
            .p(scale_off)
            .i(batch.num_groups as i32)
            .p(h_slots);
        if let Some(cb) = extra_cb {
            a.p(cb);
        }
        self.go(
            func,
            (16, batch.num_groups as u32, if batch.num_groups <= 16 { 2 } else { 1 }),
            (512, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    /// Batched W2 reading BF16 h_slots; writes F32 z_slots (8D-16 or 8D-256).
    #[allow(clippy::too_many_arguments)]
    pub fn w2_batched_slots_bf16(
        &self,
        fmt: ExpertFormat,
        h_slots_bf16: u64,
        weights: u64,
        batch: &MoeBatch,
        weight_off: u64,
        scale_off: u64,
        z_slots: u64,
    ) -> EResult<()> {
        if batch.num_groups == 0 {
            return Ok(());
        }
        let (func, extra_cb) = match fmt {
            ExpertFormat::AbsVq8d16 => (self.k.moe_w2_absvq8d16_batched_slots_bf16_kernel, None),
            ExpertFormat::AbsVq8d256 => (
                self.k.moe_w2_absvq8d256_batched_slots_bf16_kernel,
                Some(self.cb8d256.ptr()),
            ),
            other => return Err(format!("unsupported batched W2 format {other:?}").into()),
        };
        let mut a = Args::new();
        a.p(h_slots_bf16)
            .p(batch.slot_ids)
            .p(weights)
            .p(batch.rec_ptrs)
            .p(batch.group_offs)
            .p(batch.group_lens)
            .p(weight_off)
            .p(scale_off)
            .i(batch.num_groups as i32)
            .p(z_slots);
        if let Some(cb) = extra_cb {
            a.p(cb);
        }
        self.go(
            func,
            (6, batch.num_groups as u32, if batch.num_groups <= 32 { 4 } else { 1 }),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    /// Fused grouped-prefill W2: reduce to the token selected by each slot (8D-16 or 8D-256).
    #[allow(clippy::too_many_arguments)]
    pub fn w2_batched_q39_bf16(
        &self,
        fmt: ExpertFormat,
        h_slots: u64,
        weights: u64,
        batch: &MoeBatch,
        weight_off: u64,
        scale_off: u64,
        tok_ids: u64,
        acc: u64,
    ) -> EResult<()> {
        let (func, extra_cb) = match fmt {
            ExpertFormat::AbsVq8d16 => (self.k.moe_w2_absvq8d16_batched_q39_bf16_kernel, None),
            ExpertFormat::AbsVq8d256 => (
                self.k.moe_w2_absvq8d256_batched_q39_bf16_kernel,
                Some(self.cb8d256.ptr()),
            ),
            other => return Err(format!("unsupported batched W2 Q39 format {other:?}").into()),
        };
        self.batched_w2_q39(func, h_slots, weights, batch, weight_off, scale_off, tok_ids, acc, extra_cb)
    }

    #[allow(clippy::too_many_arguments)]
    fn batched_w2_q39(
        &self, func: cuda::Function, h_slots: u64, weights: u64, batch: &MoeBatch,
        weight_off: u64, scale_off: u64, tok_ids: u64, acc: u64, extra_cb: Option<u64>,
    ) -> EResult<()> {
        if batch.num_groups == 0 {
            return Ok(());
        }
        let mut a = Args::new();
        a.p(h_slots)
            .p(batch.slot_ids)
            .p(weights)
            .p(batch.rec_ptrs)
            .p(batch.group_offs)
            .p(batch.group_lens)
            .p(weight_off)
            .p(scale_off)
            .i(batch.num_groups as i32)
            .p(tok_ids)
            .p(acc);
        if let Some(cb) = extra_cb {
            a.p(cb);
        }
        self.go(
            func,
            (6, batch.num_groups as u32, if batch.num_groups <= 32 { 4 } else { 1 }),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    // ------------------------------------------------------------------
    // gdp
    // ------------------------------------------------------------------
    pub fn gdp_decay_beta_raw(
        &self, x: u64, w_decay: u64, w_beta: u64, decay: u64, beta: u64, rows: usize,
        stable: bool,
    ) -> EResult<()> {
        // The small kernel switches to GEMV at M<=8. The tiled version
        // retains the same eight K slices down to a singleton continuation.
        let (kernel, grid) = if stable || rows > 15 * 32 {
            (self.k.gdp_decay_beta_tiled_kernel, (3, ceil_div(rows, 32), 1))
        } else {
            (self.k.gdp_decay_beta_kernel, (12, ceil_div(rows, 16), 1))
        };
        self.go(
            kernel, grid, (256, 1, 1), &self.compute,
            Args::new().p(x).p(w_decay).p(w_beta).p(decay).p(beta).i(rows as i32),
        )
    }

    pub fn gdp_conv_qkv_raw(&self, qkv: [GdpConvArg; 3], rows: usize) -> EResult<()> {
        if qkv[0].snap == 0 && rows >= 64 {
            let mut a = Args::new();
            for c in qkv {
                a.p(c.input).p(c.weight).p(c.output).p(c.state);
            }
            a.i(rows as i32);
            let tiles = ceil_div(rows, 64);
            return self.go(
                self.k.gdp_conv1d_silu_qkv_vec4_kernel,
                (33, tiles, 1),
                (128, 1, 1),
                &self.compute,
                &mut a,
            );
        }
        let mut a = Args::new();
        for c in qkv {
            a.p(c.input).p(c.weight).p(c.output).p(c.state).p(c.snap);
        }
        a.i(rows as i32);
        let tiles = if qkv[0].snap == 0 { ceil_div(rows, 16) } else { 1 };
        self.go(self.k.gdp_conv1d_silu_qkv_kernel, (66, tiles, 1), (256, 1, 1),
                &self.compute, &mut a)
    }

    pub fn gdp_conv_qkv_tree_raw(
        &self, qkv: [GdpConvArg; 3], rows: usize, parent_packed: u32,
    ) -> EResult<()> {
        let mut a = Args::new();
        for c in qkv {
            a.p(c.input).p(c.weight).p(c.output).p(c.state).p(c.snap);
        }
        a.i(rows as i32).i(parent_packed as i32);
        self.go(self.k.gdp_conv1d_silu_qkv_tree_kernel, (66, 1, 1), (256, 1, 1),
                &self.compute, &mut a)
    }

    pub fn gdp_snapshot_restore_raw(
        &self, bases: [u64; 3], split1: usize, split2: usize, dst: u64, row: usize,
        layout: GdpSnapLayout,
    ) -> EResult<()> {
        // Counts and strides are in uint4 units, not bytes.
        let mut a = Args::new();
        a.p(bases[0]).p(bases[1]).p(bases[2])
            .i(split1 as i32).i(split2 as i32)
            .p(dst).i(row as i32).i(layout.max_snaps as i32)
            .i((layout.snapshot_layer_bytes / 16) as i32)
            .i((layout.state_layer_bytes / 16) as i32);
        for n in [layout.s_elems, layout.conv_q_elems, layout.conv_k_elems, layout.conv_v_elems] {
            assert_eq!(n % 4, 0);
            a.i((n / 4) as i32);
        }
        self.go(self.k.gdp_snapshot_restore_kernel, (2, layout.gdp_layers as u32, 1),
                (256, 1, 1), &self.compute, &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_delta_tree(
        &self, q: u64, k: u64, v: u64, gate_raw: u64, decay: u64, beta: u64,
        a_log: u64, dt_bias: u64, o_norm: u64, state: u64, snapshots: u64,
        out: u64, rows: usize, parent_packed: u32,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(q).p(k).p(v).p(gate_raw).p(decay).p(beta)
            .p(a_log).p(dt_bias).p(o_norm).p(state).p(snapshots).p(out)
            .i(rows as i32).i(parent_packed as i32);
        self.go(
            self.k.gdp_delta_h3_gate_norm_tree_kernel,
            (24, 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_delta_h3_gate_norm(
        &self,
        q: u64,
        k: u64,
        v: u64,
        gate_raw: u64,
        decay: u64,
        beta: u64,
        a_log: u64,
        dt_bias: u64,
        o_norm: u64,
        state: u64,
        snapshots: u64,
        out: u64,
        rows: usize,
    ) -> EResult<()> {
        self.gdp_recurrent(q, k, v, gate_raw, decay, beta, a_log, dt_bias, o_norm,
                            state, snapshots, out, rows, false, false)
    }

    /// The serial recurrence uses the same F32 reduction tree at every cut,
    /// including singleton bridge/continuation rows. WY is batch dependent.
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_recurrent(
        &self, q: u64, k: u64, v: u64, gate_raw: u64, decay: u64, beta: u64,
        a_log: u64, dt_bias: u64, o_norm: u64, state: u64, snapshots: u64,
        out: u64, rows: usize, stable: bool, fast: bool,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(q)
            .p(k)
            .p(v)
            .p(gate_raw)
            .p(decay)
            .p(beta)
            .p(a_log)
            .p(dt_bias);
        if stable || (4..=512).contains(&rows) {
            // Stream-ordered with sampling. Its target-probability arena
            // also holds all 512 * 24 * 64 unrounded gated activations.
            let gated = self.sample_scratch.ptr() + SAMPLE_SCRATCH_BYTES as u64;
            a.p(state).p(snapshots).p(gated).i(rows as i32);
            if !stable && fast && rows >= 64 && snapshots == 0 {
                self.go(self.k.gdp_delta_h3_wy_fast_kernel, (96, 1, 1), (256, 1, 1),
                        &self.compute, &mut a)?;
            } else if !stable && rows >= 16 && snapshots == 0 {
                self.go(self.k.gdp_delta_h3_wy_kernel, (48, 1, 1), (512, 1, 1),
                        &self.compute, &mut a)?;
            } else {
                self.go(self.k.gdp_delta_h3_split_kernel, (48, 1, 1), (256, 1, 1),
                        &self.compute, &mut a)?;
            }
            return self.go(self.k.gdp_gate_norm_kernel, (6 * rows as u32, 1, 1),
                           (128, 1, 1), &self.compute, Args::new().p(gated).p(o_norm).p(out));
        }
        a.p(o_norm)
            .p(state)
            .p(snapshots)
            .p(out)
            .i(rows as i32);
        self.go(
            self.k.gdp_delta_h3_gate_norm_kernel,
            (24, 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    // ------------------------------------------------------------------
    // dsa
    // ------------------------------------------------------------------
    #[allow(clippy::too_many_arguments)]
    pub fn dsa_kv_append(
        &self,
        k: u64,
        v: u64,
        k_q: u64,
        k_s: u64,
        v_q: u64,
        v_s: u64,
        pos0: usize,
        rows: usize,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(k)
            .p(v)
            .p(k_q)
            .p(k_s)
            .p(v_q)
            .p(v_s)
            .i(pos0 as i32)
            .i(rows as i32);
        self.go(
            self.k.dsa_kv_append_nvfp4_kernel,
            (rows as u32, 1, 1),
            (64, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn dsa_cache_prepare(
        &self, tags: u64, slots: usize, start: usize, end: usize,
    ) -> EResult<()> {
        self.go(
            self.k.dsa_cache_prepare_kernel, (ceil_div(slots, 256), 1, 1), (256, 1, 1),
            &self.compute, Args::new().p(tags).i(slots as i32).i(start as i32).i(end as i32),
        )
    }

    fn stage_args(src: KvPtrs, dst: KvPtrs) -> Args {
        let mut a = Args::new();
        a.p(src.k_q).p(src.k_s).p(src.v_q).p(src.v_s)
            .p(dst.k_q).p(dst.k_s).p(dst.v_q).p(dst.v_s);
        a
    }

    pub fn dsa_stage_visible_raw(
        &self, src: KvPtrs, dst: KvPtrs, rows: usize,
    ) -> EResult<()> {
        self.go(
            self.k.dsa_stage_visible_kernel, (ceil_div(rows, 16), 1, 1), (128, 1, 1),
            &self.compute, Self::stage_args(src, dst).i(rows as i32),
        )
    }

    pub fn dsa_stage_selected_raw(
        &self, src: KvPtrs, dst: KvPtrs, indices: u64,
        rows: usize, tags: u64, slots: usize, overflow: usize,
    ) -> EResult<()> {
        self.go(
            self.k.dsa_stage_selected_kernel, ((rows * 512) as u32, 1, 1), (128, 1, 1),
            &self.compute, Self::stage_args(src, dst).p(indices).p(tags)
                .i(slots as i32).i(overflow as i32),
        )
    }

    pub fn dsa_stage_selected_async_raw(
        &self, src: KvPtrs, dst: KvPtrs, indices: u64,
        rows: usize, map: u64, keys: usize, buf_idx: usize,
    ) -> EResult<()> {
        let mut za = Args::new();
        za.p(map).i(keys as i32);
        self.go(
            self.k.zero_f32_kernel,
            (ceil_div(keys, 256), 1, 1),
            (256, 1, 1),
            &self.stage_stream,
            &mut za,
        )?;
        self.go(
            self.k.dsa_stage_selected_persistent_kernel,
            (128, 1, 1),
            (128, 1, 1),
            &self.stage_stream,
            Self::stage_args(src, dst)
                .p(indices)
                .p(map)
                .i((rows * 2048) as i32),
        )?;
        self.stage_done[buf_idx].record(&self.stage_stream)?;
        Ok(())
    }

    pub fn dsa_indexer_k_append_128(
        &self,
        kw: u64,
        k_norm_w: u64,
        k_norm_b: u64,
        k_cache: u64,
        pos0: usize,
        rows: usize,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(kw)
            .p(k_norm_w)
            .p(k_norm_b)
            .p(k_cache)
            .i(pos0 as i32)
            .i(rows as i32);
        self.go(
            self.k.dsa_indexer_k_append_128_fp8_kernel,
            (rows as u32, 1, 1),
            (32, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn dsa_indexer_scores(
        &self,
        q_idx: u64,
        w_h: u64,
        k_cache: u64,
        n_keys: usize,
        q_pos: usize,
        scores: u64,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(q_idx)
            .p(w_h)
            .p(k_cache)
            .i(n_keys as i32)
            .i(q_pos as i32)
            .p(scores);
        self.go(
            self.k.dsa_indexer_scores_fp8_kernel,
            (ceil_div(n_keys, 32), 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_indexer_scores_batched(
        &self, q_idx: u64, w_h: u64, k_cache: u64, n_keys: usize,
        pos0: usize, queries: usize, stride: usize, scores: u64,
    ) -> EResult<()> {
        self.dsa_indexer_score_tile(
            q_idx, w_h, k_cache, n_keys, pos0, queries, stride, scores, queries,
        )
    }

    pub fn indexer_qmma(
        &self, q: u64, w: u64, cache: u64, keys: usize, base: usize, rows: usize,
        stride: usize, scores: u64, tmp: u64,
    ) -> EResult<()> {
        let sw = tmp + (512 * rows) as u64;
        self.go(
            self.k.dsa_pack_queries_fp8_kernel, ((rows * 4) as u32, 1, 1), (32, 1, 1),
            &self.compute, Args::new().p(q).p(w).p(tmp).p(sw),
        )?;
        self.go(
            self.k.dsa_indexer_qmma_kernel, (ceil_div(stride, 32), 1, 1), (256, 1, 1),
            &self.compute, Args::new().p(tmp).p(sw).p(cache).i(keys as i32).i(base as i32)
                .i(rows as i32).i(stride as i32).p(scores),
        )
    }

    pub fn dsa_indexer_coarse_pool32(
        &self,
        k_cache: u64,
        k_coarse: u64,
        pos0: usize,
        rows: usize,
        total_keys: usize,
    ) -> EResult<()> {
        if rows == 0 || k_coarse == 0 {
            return Ok(());
        }
        let blk0 = pos0 / 32;
        let blk1 = (pos0 + rows - 1) / 32;
        let n_blocks = blk1 - blk0 + 1;
        let mut a = Args::new();
        a.p(k_cache)
            .p(k_coarse)
            .i(blk0 as i32)
            .i(n_blocks as i32)
            .i(total_keys as i32);
        self.go(
            self.k.dsa_indexer_coarse_pool32_kernel,
            (n_blocks as u32, 1, 1),
            (32, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    /// 2-Level Coarse-to-Fine 32:1 FP8 QMMA Indexer (ctx > 131,072, Fast prefill).
    /// Reuses caller's `workspace` (`>= 36 MiB`, zero extra VRAM) for coarse scores,
    /// per-tile selected block lists (`max_sel <= 1536`), and 3-split fine buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_qmma_coarse_fine_topk(
        &self,
        q: u64,
        w: u64,
        k_cache: u64,
        k_coarse: u64,
        keys: usize,
        base: usize,
        rows: usize,
        max_sel: usize,
        workspace: u64,
        workspace_bytes: usize,
        tmp: u64,
        out_indices: u64,
    ) -> EResult<()> {
        let n_blocks = keys.div_ceil(32);
        let n_tiles = rows.div_ceil(16);
        let sw = tmp + (512 * rows) as u64;
        self.go(
            self.k.dsa_pack_queries_fp8_kernel,
            ((rows * 4) as u32, 1, 1),
            (32, 1, 1),
            &self.compute,
            Args::new().p(q).p(w).p(tmp).p(sw),
        )?;

        // Reserve the last 128 KiB of workspace for sel_blocks & sel_counts so
        // Stage 3/4 split_buf can safely alias the front of workspace.
        const TAIL_RESERVE: usize = 128 * 1024;
        let sel_blocks = workspace + (workspace_bytes - TAIL_RESERVE) as u64;
        let sel_counts = sel_blocks + ((n_tiles * max_sel * 4 + 255) & !255) as u64;
        let coarse_bytes = (rows * n_blocks * 4 + 255) & !255;
        let tile_scores = workspace + coarse_bytes as u64;
        debug_assert!(coarse_bytes + n_tiles * n_blocks * 4 + TAIL_RESERVE <= workspace_bytes);

        // Stage 1: Coarse 32:1 FP8 QMMA (QPerCta=64).
        self.go(
            self.k.dsa_indexer_coarse_score_q64_kernel,
            (ceil_div(n_blocks, 32), ceil_div(rows, 64), 1),
            (128, 1, 1),
            &self.compute,
            Args::new()
                .p(tmp)
                .p(sw)
                .p(k_coarse)
                .i(n_blocks as i32)
                .i(rows as i32)
                .p(workspace),
        )?;

        // Stage 2: Per-tile peak-normalized max + top-max_sel disjoint blocks.
        self.go(
            self.k.dsa_indexer_coarse_select_tile_kernel,
            (n_tiles as u32, 1, 1),
            (512, 1, 1),
            &self.compute,
            Args::new()
                .p(workspace)
                .i(n_blocks as i32)
                .i(base as i32)
                .i(keys as i32)
                .i(rows as i32)
                .i(max_sel as i32)
                .p(tile_scores)
                .p(sel_blocks)
                .p(sel_counts),
        )?;

        // Stage 3 & 4: Exact fine FP8 QMMA over selected blocks + 6-split merge (96 CTAs = 2/SM).
        const FINE_SPLITS: usize = 6;
        let avail = workspace_bytes - TAIL_RESERVE;
        let cnt_bytes = (rows * FINE_SPLITS * 4 + 255) & !255;
        let cap = (((avail - cnt_bytes) / (rows * FINE_SPLITS * 8)) & !63).min(4096);
        let split_cnt = workspace + (rows * FINE_SPLITS * cap * 8) as u64;
        self.go(
            self.k.dsa_indexer_fine_blocks_topk_kernel,
            (n_tiles as u32, FINE_SPLITS as u32, 1),
            (256, 1, 1),
            &self.compute,
            Args::new()
                .p(tmp)
                .p(sw)
                .p(k_cache)
                .p(sel_blocks)
                .p(sel_counts)
                .i(max_sel as i32)
                .i(keys as i32)
                .i(base as i32)
                .i(rows as i32)
                .i(FINE_SPLITS as i32)
                .i(cap as i32)
                .p(workspace)
                .p(split_cnt),
        )?;
        self.go(
            self.k.dsa_topk_merge_splits_kernel,
            (rows as u32, 1, 1),
            (512, 1, 1),
            &self.compute,
            Args::new()
                .p(workspace)
                .p(split_cnt)
                .i(FINE_SPLITS as i32)
                .i(cap as i32)
                .i(base as i32)
                .i(rows as i32)
                .p(out_indices),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn indexer_qmma_stream_topk(
        &self, q: u64, w: u64, cache: u64, keys: usize, base: usize, rows: usize,
        n_splits: usize, cap: usize, split_buf: u64, split_cnt: u64, tmp: u64, out_indices: u64,
    ) -> EResult<()> {
        let sw = tmp + (512 * rows) as u64;
        self.go(
            self.k.dsa_pack_queries_fp8_kernel, ((rows * 4) as u32, 1, 1), (32, 1, 1),
            &self.compute, Args::new().p(q).p(w).p(tmp).p(sw),
        )?;
        self.go(
            self.k.dsa_indexer_qmma_stream_topk_kernel,
            (ceil_div(rows, 16), n_splits as u32, 1),
            (256, 1, 1),
            &self.compute,
            Args::new()
                .p(tmp)
                .p(sw)
                .p(cache)
                .i(keys as i32)
                .i(base as i32)
                .i(rows as i32)
                .i(n_splits as i32)
                .i(cap as i32)
                .p(split_buf)
                .p(split_cnt),
        )?;
        self.go(
            self.k.dsa_topk_merge_splits_kernel,
            (rows as u32, 1, 1),
            (512, 1, 1),
            &self.compute,
            Args::new()
                .p(split_buf)
                .p(split_cnt)
                .i(n_splits as i32)
                .i(cap as i32)
                .i(base as i32)
                .i(rows as i32)
                .p(out_indices),
        )
    }

    pub fn dsa_indexer_score_tile(
        &self,
        q_idx: u64,
        w_h: u64,
        k_cache: u64,
        n_keys: usize,
        pos0: usize,
        queries: usize,
        stride: usize,
        scores: u64,
        batch_queries: usize,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(q_idx)
            .p(w_h)
            .p(k_cache)
            .i(n_keys as i32)
            .i(pos0 as i32)
            .i(queries as i32)
            .i(stride as i32)
            .p(scores);
        self.go(
            if batch_queries <= 32 {
                self.k.dsa_indexer_scores_fp8_exact_kernel
            } else {
                self.k.dsa_indexer_scores_fp8_batched_kernel
            },
            (ceil_div(stride, 32), 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn dsa_indexer_topk(
        &self,
        scores: u64,
        n_keys: usize,
        topk: usize,
        out_indices: u64,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(scores)
            .i(n_keys as i32)
            .i(topk as i32)
            .p(out_indices);
        if topk == 2048 && (16384..=MAX_CONTEXT).contains(&n_keys) {
            self.go(self.k.dsa_topk_hist_kernel, (16, 1, 1), (256, 1, 1),
                    &self.compute, &mut a)?;
            return self.go(self.k.dsa_topk_finish_kernel, (1, 1, 1), (1024, 1, 1),
                           &self.compute, &mut a);
        }
        self.go(
            self.k.dsa_indexer_topk2048_kernel,
            (1, 1, 1),
            (if n_keys >= 8192 { 1024 } else { 256 }, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn dsa_indexer_topk2048_batched(
        &self,
        scores: u64,
        stride: usize,
        pos0: usize,
        queries: usize,
        topk: usize,
        out_indices: u64,
    ) -> EResult<()> {
        if !(1..=512).contains(&queries) || !(1..=2048).contains(&topk)
            || stride > i32::MAX as usize || pos0.checked_add(queries).is_none_or(|n| n > stride)
        {
            return Err("invalid DSA top-k batch".into());
        }
        let mut a = Args::new();
        a.p(scores).i(stride as i32).i(pos0 as i32).i(queries as i32)
            .i(topk as i32).p(out_indices);
        let (kernel, threads) = if queries >= 128 && stride <= 65536 {
            (self.k.dsa_indexer_topk2048_medium_kernel, 512)
        } else {
            (self.k.dsa_indexer_topk2048_batched_kernel, 1024)
        };
        self.go(kernel, (queries as u32, 1, 1), (threads, 1, 1), &self.compute, &mut a)
    }

    /// Complete causal top-k rows from the engine selector, never padded.
    /// Fast prefill uses 4-split FP8 QMMA (up to 240-row waves); exact mode
    /// keeps the original 12-way BF16 HMMA softmax tree.
    /// Opt-in: `NEMOCHONK_DSA_TAKE128=1` switches merge to lock-free `ATOMS.EXCH.128`,
    /// `NEMOCHONK_DSA_QMMA_OPT=1` switches fast QMMA to optimistic 1-pass softmax
    /// (paired with `take128` base-2 merge), and `NEMOCHONK_DIRECT_LAUNCH=1` uses
    /// `CU_LAUNCH_PARAM_BUFFER_POINTER` packed-arg launch.
    pub fn dsa_mqa_top2048(
        &self, q: u64, k_q: u64, k_s: u64, v_q: u64, v_s: u64, topk: u64,
        queries: usize, out: u64, partials: u64, fast: bool,
    ) -> EResult<()> {
        let use_qmma = fast && queries >= DSA_BATCH;
        let use_qmma_opt = use_qmma && dsa_qmma_opt_enabled();
        let use_take128 = dsa_take128_enabled() || use_qmma_opt;
        let (split_k, splits, use_log2) = if use_qmma_opt {
            (self.k.dsa_mqa_top2048_qmma_opt_kernel, 4u32, 1i32)
        } else if use_qmma {
            (self.k.dsa_mqa_top2048_qmma_kernel, 4u32, 1i32)
        } else {
            (self.k.dsa_mqa_top2048_split_kernel, 12u32, 0i32)
        };
        if direct_launch_enabled() {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct SplitArgs {
                q: u64,
                k_q: u64,
                k_s: u64,
                v_q: u64,
                v_s: u64,
                topk: u64,
                partials: u64,
            }
            let mut sargs = SplitArgs { q, k_q, k_s, v_q, v_s, topk, partials };
            split_k.launch_packed_buf(
                (splits, queries as u32, 1),
                (128, 1, 1),
                0,
                Some(&self.compute),
                &mut sargs,
            )?;
        } else {
            self.go(
                split_k, (splits, queries as u32, 1), (128, 1, 1),
                &self.compute, Args::new().p(q).p(k_q).p(k_s).p(v_q).p(v_s).p(topk).p(partials),
            )?;
        }
        if use_take128 {
            self.go(
                self.k.dsa_mqa_merge_take128_kernel, (16, queries as u32, 1), (128, 1, 1),
                &self.compute, Args::new().p(partials).i(splits as i32).i(use_log2).p(out),
            )
        } else {
            let merge_k = if use_qmma {
                self.k.dsa_mqa_merge4_kernel
            } else {
                self.k.dsa_mqa_merge12_kernel
            };
            if direct_launch_enabled() {
                #[repr(C)]
                #[derive(Clone, Copy)]
                struct MergeArgs {
                    partials: u64,
                    out: u64,
                }
                let mut margs = MergeArgs { partials, out };
                merge_k.launch_packed_buf(
                    (16, queries as u32, 1),
                    (128, 1, 1),
                    0,
                    Some(&self.compute),
                    &mut margs,
                )?;
                Ok(())
            } else {
                self.go(
                    merge_k, (16, queries as u32, 1), (128, 1, 1),
                    &self.compute, Args::new().p(partials).p(out),
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_indexer_scores_tree(
        &self,
        q_idx: u64,
        w_h: u64,
        k_cache: u64,
        n_keys: usize,
        pos0: usize,
        queries: usize,
        stride: usize,
        mask_packed: u64,
        scores: u64,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(q_idx).p(w_h).p(k_cache)
            .i(n_keys as i32).i(pos0 as i32).i(queries as i32).i(stride as i32)
            .p(mask_packed).p(scores);
        self.go(
            self.k.dsa_indexer_scores_fp8_tree_kernel,
            (ceil_div(stride, 32), 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_mqa_tree_batched(
        &self,
        q: u64,
        k_q: u64,
        k_s: u64,
        v_q: u64,
        v_s: u64,
        pos0: usize,
        queries: usize,
        mask_packed: u64,
        splits: usize,
        out: u64,
        partials: u64,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(q).p(k_q).p(k_s).p(v_q).p(v_s)
            .i(pos0 as i32).i(queries as i32).p(mask_packed).p(partials);
        self.go(
            self.k.dsa_mqa_attn_nvfp4_tree_split_kernel,
            (splits as u32, queries as u32, 1),
            (128, 1, 1),
            &self.compute,
            &mut a,
        )?;
        if dsa_take128_enabled() {
            self.go(
                self.k.dsa_mqa_merge_take128_kernel,
                (16, queries as u32, 1),
                (128, 1, 1),
                &self.compute,
                Args::new().p(partials).i(splits as i32).i(0).p(out),
            )
        } else {
            let mut m = Args::new();
            m.p(partials).i(splits as i32).p(out);
            self.go(
                self.k.dsa_mqa_attn_nvfp4_batched_merge_kernel,
                (if splits > 16 { 128 } else { 16 }, queries as u32, 1),
                (256, 1, 1),
                &self.compute,
                &mut m,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_kv_compact_tree_raw(
        &self,
        cp: KvPtrs,
        pos0: usize,
        len: usize,
        nodes_packed: u32,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(cp.k_q).p(cp.k_s).p(cp.v_q).p(cp.v_s).p(cp.idx)
            .i(pos0 as i32).i(len as i32).i(nodes_packed as i32);
        self.go(
            self.k.dsa_kv_compact_tree_kernel,
            (1, 1, 1),
            (128, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    /// Caller supplies [queries, 16, splits * 260] F32 scratch. Prefer
    /// min(48, 192 / queries) splits; indices are unused for dense rows.
    #[allow(clippy::too_many_arguments)]
    pub fn dsa_mqa_attn_nvfp4_batched(
        &self,
        q: u64,
        k_q: u64,
        k_s: u64,
        v_q: u64,
        v_s: u64,
        indices: u64,
        pos0: usize,
        queries: usize,
        splits: usize,
        out: u64,
        partials: u64,
    ) -> EResult<()> {
        let bulk = queries <= MQA_BATCH && splits == 12;
        if queries == 0 || !(1..=48).contains(&splits)
            || (!bulk && (queries > DSA_BATCH || queries * splits > 192))
            || pos0 >= i32::MAX as usize / 32
            || (pos0 + queries > 2048 && indices == 0)
        {
            return Err("invalid DSA MQA batch".into());
        }
        let mut a = Args::new();
        a.p(q).p(k_q).p(k_s).p(v_q).p(v_s).p(indices).i(pos0 as i32).p(partials);
        self.go(
            self.k.dsa_mqa_attn_nvfp4_batched_split_kernel,
            (splits as u32, queries as u32, 1),
            (128, 1, 1),
            &self.compute,
            &mut a,
        )?;
        if dsa_take128_enabled() {
            self.go(
                self.k.dsa_mqa_merge_take128_kernel,
                (16, queries as u32, 1),
                (128, 1, 1),
                &self.compute,
                Args::new().p(partials).i(splits as i32).i(0).p(out),
            )
        } else {
            let mut m = Args::new();
            m.p(partials).i(splits as i32).p(out);
            self.go(
                self.k.dsa_mqa_attn_nvfp4_batched_merge_kernel,
                (if splits > 16 { 128 } else { 16 }, queries as u32, 1),
                (256, 1, 1),
                &self.compute,
                &mut m,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_mqa_attn(
        &self,
        q: u64,
        k_q: u64,
        k_s: u64,
        v_q: u64,
        v_s: u64,
        indices: u64,
        n_attend: usize,
        out: u64,
        partials: u64,
    ) -> EResult<()> {
        if n_attend > 128 {
            let splits = (48u32).min(ceil_div(n_attend, 16));
            let mut a = Args::new();
            a.p(q)
                .p(k_q)
                .p(k_s)
                .p(v_q)
                .p(v_s)
                .p(indices)
                .i(n_attend as i32)
                .p(partials);
            self.go(
                self.k.dsa_mqa_split_kernel,
                (splits, 1, 1),
                (128, 1, 1),
                &self.compute,
                &mut a,
            )?;
            if dsa_take128_enabled() {
                self.go(
                    self.k.dsa_mqa_merge_take128_kernel,
                    (16, 1, 1),
                    (128, 1, 1),
                    &self.compute,
                    Args::new().p(partials).i(splits as i32).i(0).p(out),
                )
            } else {
                let mut m = Args::new();
                m.p(partials).i(splits as i32).p(out);
                self.go(
                    self.k.dsa_mqa_merge_kernel,
                    (128, 1, 1),
                    (256, 1, 1),
                    &self.compute,
                    &mut m,
                )
            }
        } else {
            let mut a = Args::new();
            a.p(q)
                .p(k_q)
                .p(k_s)
                .p(v_q)
                .p(v_s)
                .p(indices)
                .i(n_attend as i32)
                .p(out);
            self.go(
                self.k.dsa_mqa_attn_nvfp4_kernel,
                (16, 1, 1),
                (32, 1, 1),
                &self.compute,
                &mut a,
            )
        }
    }

    // ------------------------------------------------------------------
    // sample
    // ------------------------------------------------------------------
    fn sample_go(&self, func: cuda::Function, blocks: u32, rows: u32, threads: u32, args: &mut Args) -> EResult<()> {
        self.go(func, (blocks, rows, 1), (threads, 1, 1), &self.compute, args)
    }

    fn sample_max(&self, logits: u64, n: usize, rows: u32) -> EResult<()> {
        let s = self.sample_scratch.ptr();
        let blocks = ARGMAX_BLOCKS;
        self.sample_go(self.k.gpu_argmax_f32_kernel, blocks, rows, 256,
                       Args::new().p(logits).i(n as i32).p(s).p(s + 32 * u64::from(blocks)))
    }

    pub fn greedy_verify(&self, logits: u64, n: usize, drafts: &[u32], out: u64) -> EResult<()> {
        let mut ids = [0u32; 3];
        ids[..drafts.len()].copy_from_slice(drafts);
        self.sample_max(logits, n, drafts.len() as u32 + 1)?;
        self.sample_go(self.k.gpu_greedy_verify_kernel, 1, 1, 32,
            Args::new().p(self.sample_scratch.ptr()).i(drafts.len() as i32)
                .i(ids[0] as i32).i(ids[1] as i32).i(ids[2] as i32).p(out))
    }

    pub fn argmax_rows(&self, logits: u64, n: usize, rows: usize, out_ids: u64) -> EResult<()> {
        self.sample_max(logits, n, rows as u32)?;
        self.sample_go(self.k.gpu_argmax_rows_merge_kernel, rows as u32, 1, 32,
                       Args::new().p(self.sample_scratch.ptr()).i(rows as i32).p(out_ids))
    }

    pub fn argmax_margin(&self, logits: u64, n: usize, out: u64) -> EResult<()> {
        let s = self.sample_scratch.ptr();
        self.sample_go(self.k.gpu_argmax_margin_f32_kernel, ARGMAX_BLOCKS, 1, 256,
                       Args::new().p(logits).i(n as i32).p(s))?;
        self.sample_go(self.k.gpu_argmax_margin_merge_kernel, 1, 1, 32,
                       Args::new().p(s).p(out))
    }

    /// Writes `{ u32 id, f32 margin, u32 second_id }` (12 bytes) into `out`.
    pub fn argmax_top2(&self, logits: u64, n: usize, out: u64) -> EResult<()> {
        let s = self.sample_scratch.ptr();
        self.sample_go(self.k.gpu_argmax_margin_f32_kernel, ARGMAX_BLOCKS, 1, 256,
                       Args::new().p(logits).i(n as i32).p(s))?;
        self.sample_go(self.k.gpu_argmax_top2_merge_kernel, 1, 1, 32,
                       Args::new().p(s).p(out))
    }

    pub fn argmax_f32(&self, logits: u64, n: usize, out_id: u64, out_max: u64) -> EResult<()> {
        self.sample_max(logits, n, 1)?;
        self.sample_go(self.k.gpu_argmax_merge_kernel, 1, 1, 32,
                       Args::new().p(self.sample_scratch.ptr()).p(out_id).p(out_max))
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_cdf(
        &self, probs: u64, n: usize, rows: u32, top_p: f32,
        seed: u64, counter: u64, token: u64, k: i32,
    ) -> EResult<()> {
        let s = self.sample_scratch.ptr();
        let width = n.div_ceil(2048).next_multiple_of(32).max(64);
        let chunks = ceil_div(n, width);
        self.sample_go(self.k.gpu_sample_top_p_kernel, chunks, rows, 256,
                       Args::new().p(probs).i(n as i32).f(top_p).p(s))?;
        self.sample_go(self.k.gpu_sample_from_probs_kernel, chunks.div_ceil(32), rows, 32,
                       Args::new().p(probs).i(n as i32).p(s))?;
        self.sample_go(self.k.gpu_cdf_finish_kernel, 1, rows, 256,
                       Args::new().p(probs).i(n as i32).p(s).p(seed).p(counter).p(token).i(k))
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_distribution(
        &self, logits: u64, probs: u64, n: usize, rows: u32, temp: f32, top_p: f32,
        draw: Option<(u64, u64, u64)>,
    ) -> EResult<()> {
        let s = self.sample_scratch.ptr();
        self.sample_max(logits, n, rows)?;
        self.sample_go(self.k.gpu_logits_to_probs_kernel, 128, rows, 256,
                       Args::new().p(logits).p(probs).i(n as i32).f(temp).f(top_p).p(s))?;
        let cutoff = if temp <= 0.0 || top_p <= 0.0 { 1.0 } else { top_p };
        if cutoff < 1.0 {
            for digit in 0..6 {
                self.sample_go(self.k.gpu_top_p_digit_kernel, 64, rows, 128,
                               Args::new().p(probs).i(n as i32).f(cutoff).p(s).i(digit))?;
            }
        }
        let (seed, counter, token) = draw.unwrap_or_default();
        self.sample_cdf(probs, n, rows, cutoff, seed, counter, token, 0)?;
        if draw.is_none() {
            self.sample_go(self.k.gpu_normalize_kernel, 128, rows, 256,
                           Args::new().p(probs).i(n as i32).p(s))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_top_p(
        &self, logits: u64, probs: u64, n: usize, temperature: f32, top_p: f32,
        seed: u64, counter: u64, out_tok: u64,
    ) -> EResult<()> {
        if temperature <= 0.0 || top_p <= 0.0 {
            return self.argmax_f32(logits, n, out_tok, 0);
        }
        self.sample_distribution(logits, probs, n, 1, temperature, top_p, Some((seed, counter, out_tok)))
    }

    pub fn normalize_logits(
        &self, logits: u64, probs: u64, n: usize, temperature: f32, top_p: f32,
    ) -> EResult<()> {
        self.sample_distribution(logits, probs, n, 1, temperature, top_p, None)
    }

    /// Keep the normalized proposal for verification. The second CDF pass
    /// uses the first pass's total to return max(q) alongside the token.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_draft_with_peak(
        &self, logits: u64, probs: u64, n: usize, temperature: f32, top_p: f32,
        seed: u64, counter: u64, out_pair: u64,
    ) -> EResult<()> {
        self.normalize_logits(logits, probs, n, temperature, top_p)?;
        self.sample_cdf(probs, n, 1, 1.0, seed, counter, out_pair, -1)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spec_verify(
        &self,
        logits_rows: u64,
        draft_probs: u64,
        draft0: u32,
        draft1: u32,
        draft2: u32,
        k: usize,
        n: usize,
        draft_vocab: usize,
        reverse: u64,
        temperature: f32,
        top_p: f32,
        seed: u64,
        round_counter: u64,
        probs_ws: u64,
        out_result: u64,
    ) -> EResult<()> {
        if !(1..=3).contains(&k) || !(1..=VOCAB).contains(&n)
            || !(1..=n).contains(&draft_vocab)
            || (reverse == 0 && draft_vocab != n)
            || [draft0, draft1, draft2][..k].iter().any(|&d| d as usize >= n)
        {
            return Err("invalid speculative sampling batch".into());
        }
        let s = self.sample_scratch.ptr();
        let target = s + SAMPLE_SCRATCH_BYTES as u64;
        self.sample_distribution(logits_rows, target, n, (k + 1) as u32, temperature, top_p, None)?;
        self.sample_go(self.k.gpu_spec_verify_kernel, 64, 1, 32,
            Args::new().p(target).p(draft_probs).i(draft0 as i32).i(draft1 as i32)
                .i(draft2 as i32).i(k as i32).i(n as i32).i(draft_vocab as i32)
                .p(reverse).p(seed).p(round_counter).p(s).p(out_result))?;
        self.sample_go(self.k.gpu_spec_distribution_kernel, 128, 1, 256,
            Args::new().p(target).p(draft_probs).i(k as i32).i(n as i32).i(draft_vocab as i32)
                .p(reverse).p(s).p(out_result).p(probs_ws))?;
        self.sample_cdf(probs_ws, n, 1, 1.0, seed, round_counter, out_result, k as i32)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spec_verify_multi(
        &self,
        logits_rows: u64,
        draft_probs: u64,
        drafts: &[u32],
        n: usize,
        draft_vocab: usize,
        reverse: u64,
        temperature: f32,
        top_p: f32,
        seed: u64,
        round_counter: u64,
        probs_ws: u64,
        out_result: u64,
    ) -> EResult<()> {
        let k = drafts.len();
        if !(1..=7).contains(&k) || !(1..=VOCAB).contains(&n)
            || !(1..=n).contains(&draft_vocab)
            || (reverse == 0 && draft_vocab != n)
            || drafts.iter().any(|&d| d as usize >= n)
        {
            return Err("invalid multi-draft speculative sampling batch".into());
        }
        let mut d = [0u32; 7];
        d[..k].copy_from_slice(drafts);
        let s = self.sample_scratch.ptr();
        let target = s + SAMPLE_SCRATCH_BYTES as u64;
        self.sample_distribution(logits_rows, target, n, (k + 1) as u32, temperature, top_p, None)?;
        let mut a = Args::new();
        a.p(target).p(draft_probs)
            .i(d[0] as i32).i(d[1] as i32).i(d[2] as i32).i(d[3] as i32)
            .i(d[4] as i32).i(d[5] as i32).i(d[6] as i32)
            .i(k as i32).i(n as i32).i(draft_vocab as i32)
            .p(reverse).p(seed).p(round_counter).p(s).p(out_result);
        self.sample_go(self.k.gpu_spec_verify_multi_kernel, 64, 1, 32, &mut a)?;
        self.sample_go(self.k.gpu_spec_distribution_kernel, 128, 1, 256,
            Args::new().p(target).p(draft_probs).i(k as i32).i(n as i32).i(draft_vocab as i32)
                .p(reverse).p(s).p(out_result).p(probs_ws))?;
        self.sample_cdf(probs_ws, n, 1, 1.0, seed, round_counter, out_result, k as i32)
    }

    // ------------------------------------------------------------------
    // engine_ops
    // ------------------------------------------------------------------
    pub fn embed_to_streams_f32(
        &self,
        embed: u64,
        streams: u64,
        rows: usize,
        dim: usize,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(embed).p(streams).i(rows as i32).i(dim as i32);
        let total = rows * dim;
        self.go(
            self.k.embed_to_streams_f32_kernel,
            (ceil_div(total, 256), 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn reap_saliency_accum(
        &self,
        z_slots: u64,
        slot_expert_ids: u64,
        num_slots: usize,
        layer: i32,
        saliency: u64,
        dim: usize,
    ) -> EResult<()> {
        if num_slots == 0 {
            return Ok(());
        }
        if dim == 0 || dim > 4096 {
            return Err("reap_saliency_accum: invalid dim".into());
        }
        let mut a = Args::new();
        a.p(z_slots)
            .p(slot_expert_ids)
            .i(num_slots as i32)
            .i(layer)
            .p(saliency)
            .i(dim as i32);
        self.go(
            self.k.reap_saliency_accum_kernel,
            (num_slots as u32, 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn combine_slots(
        &self,
        slots: u64,
        out: u64,
        rows: usize,
        dim: usize,
        topk: usize,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(slots).p(out).i(rows as i32).i(dim as i32).i(topk as i32);
        self.go(
            self.k.moe_combine_slots_kernel,
            (ceil_div(rows * dim, 256), 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    /// Q39.24 fixed-point combine used by multi-chunk chunk-major prefill so
    /// its output matches the grouped prefill i64 accumulator bit-for-bit.
    pub fn combine_slots_q39(
        &self,
        slots: u64,
        out: u64,
        rows: usize,
        dim: usize,
        topk: usize,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(slots).p(out).i(rows as i32).i(dim as i32).i(topk as i32);
        self.go(
            self.k.moe_combine_slots_q39_kernel,
            (ceil_div(rows * dim, 256), 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    /// Layer-major grouped prefill scatter-add of compact per-wave MoE slots
    /// into the per-token F32 accumulator. Race-free via F32 atomicAdd.
    pub fn scatter_add_slots(
        &self,
        z_slots: u64,
        tok_ids: u64,
        num_slots: usize,
        z_acc: u64,
        dim: usize,
    ) -> EResult<()> {
        if num_slots == 0 {
            return Ok(());
        }
        if dim == 0 || dim > 4096 {
            return Err("scatter_add_slots: invalid dim".into());
        }
        let mut a = Args::new();
        a.p(z_slots).p(tok_ids).i(num_slots as i32).p(z_acc).i(dim as i32);
        self.go(
            self.k.moe_scatter_add_slots_kernel,
            (1, 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    /// Zero `n` 64-bit values on the compute stream (via zero_f32_kernel,
    /// whose 0.0f bit pattern is all-zero bytes).
    pub fn zero_i64(&self, x: u64, n: usize) -> EResult<()> {
        if n == 0 {
            return Ok(());
        }
        self.zero_f32(x, n * 2)
    }

    /// Deterministic Q39.24 fixed-point scatter-add of per-wave MoE slots
    /// into a per-token int64 accumulator. 64-bit two's-complement atomicAdd
    /// mod 2^64 is associative/commutative, so the sum is bit-identical for
    /// any slot/wave order.
    pub fn scatter_add_slots_i64(
        &self,
        z_slots: u64,
        tok_ids: u64,
        num_slots: usize,
        z_acc_i64: u64,
        dim: usize,
    ) -> EResult<()> {
        if num_slots == 0 {
            return Ok(());
        }
        if dim == 0 || dim > 4096 {
            return Err("scatter_add_slots_i64: invalid dim".into());
        }
        let mut a = Args::new();
        a.p(z_slots)
            .p(tok_ids)
            .i(num_slots as i32)
            .p(z_acc_i64)
            .i(dim as i32);
        self.go(
            self.k.moe_scatter_add_slots_i64_kernel,
            (num_slots as u32, 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn i64_to_f32_scale(&self, src_i64: u64, dst_f32: u64, n: usize) -> EResult<()> {
        if n == 0 {
            return Ok(());
        }
        let mut a = Args::new();
        a.p(src_i64).p(dst_f32).i(n as i32);
        self.go(
            self.k.i64_to_f32_scale_kernel,
            (ceil_div(n, 256), 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn vec_add_bf16(&self, a_ptr: u64, b_ptr: u64, out: u64, n: usize) -> EResult<()> {
        let mut a = Args::new();
        a.p(a_ptr).p(b_ptr).p(out).i(n as i32);
        self.go(
            self.k.vec_add_bf16_kernel,
            (ceil_div(n, 256), 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn vec_add3_bf16(
        &self,
        a_ptr: u64,
        b_ptr: u64,
        c_ptr: u64,
        out: u64,
        n: usize,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(a_ptr).p(b_ptr).p(c_ptr).p(out).i(n as i32);
        self.go(
            self.k.vec_add3_bf16_kernel,
            (ceil_div(n, 256), 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

}

#[cfg(test)]
mod tests;
