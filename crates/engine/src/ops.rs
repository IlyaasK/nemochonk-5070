//! Raw CUDA kernel launches owned by the engine. All memory is caller-managed
//! static scratch/arenas; no allocations happen in these methods.

use nemochonk_cuda as cuda;
use nemochonk_cuda::{Context, Device, Event, Module, Stream};
use nemochonk_model::codebooks::{ABSVQ4D_U8_K256, ABSVQ8D_U8_K16, ABSVQ8D_U8_K256};
use std::ffi::c_void;

pub type EResult<T> = Result<T, Box<dyn std::error::Error>>;

const NORM_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/norm_resid.cubin"));
const DENSE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dense_int8.cubin"));
const MOE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/moe_absvq.cubin"));
const GDP_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gdp.cubin"));
const DSA_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dsa.cubin"));
const SAMPLE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sample.cubin"));
const OPS_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/engine_ops.cubin"));

fn ceil_div(a: usize, b: usize) -> u32 {
    ((a + b - 1) / b) as u32
}

#[repr(C, align(8))]
struct Args {
    vals: [u64; 24],
    count: usize,
}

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
    ) -> EResult<()> {
        let mut ptrs: [*mut c_void; 24] = [std::ptr::null_mut(); 24];
        for i in 0..self.count {
            ptrs[i] = (&mut self.vals[i] as *mut u64) as *mut c_void;
        }
        func.launch(grid, block, 0, Some(stream), &mut ptrs[..self.count])?;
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

pub struct Gpu {
    m_norm: Module,
    m_dense: Module,
    m_moe: Module,
    m_gdp: Module,
    m_dsa: Module,
    m_sample: Module,
    m_ops: Module,
    pub cb4d: cuda::DeviceBuf,
    pub cb8d16: cuda::DeviceBuf,
    pub cb8d256: cuda::DeviceBuf,
    pub compute: Stream,
    pub dma: Stream,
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
        let m_norm = Module::load_data(NORM_CUBIN)?;
        let m_dense = Module::load_data(DENSE_CUBIN)?;
        let m_moe = Module::load_data(MOE_CUBIN)?;
        let m_gdp = Module::load_data(GDP_CUBIN)?;
        let m_dsa = Module::load_data(DSA_CUBIN)?;
        let m_sample = Module::load_data(SAMPLE_CUBIN)?;
        let m_ops = Module::load_data(OPS_CUBIN)?;
        let cb4d = cuda::DeviceBuf::alloc(ABSVQ4D_U8_K256.len())?;
        cb4d.copy_from_host(&ABSVQ4D_U8_K256)?;
        let cb8d16 = cuda::DeviceBuf::alloc(ABSVQ8D_U8_K16.len())?;
        cb8d16.copy_from_host(&ABSVQ8D_U8_K16)?;
        let cb8d256 = cuda::DeviceBuf::alloc(ABSVQ8D_U8_K256.len())?;
        cb8d256.copy_from_host(&ABSVQ8D_U8_K256)?;
        Ok(Gpu {
            m_norm,
            m_dense,
            m_moe,
            m_gdp,
            m_dsa,
            m_sample,
            m_ops,
            cb4d,
            cb8d16,
            cb8d256,
            compute,
            dma,
            _ctx: ctx,
        })
    }

    fn go(
        &self,
        module: &Module,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        stream: &Stream,
        args: &mut Args,
    ) -> EResult<()> {
        let f = module.function(name)?;
        args.launch(&f, grid, block, stream)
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
            &self.m_norm,
            "rms_norm_bf16_kernel",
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
            &self.m_norm,
            "rms_norm_f32_to_bf16_kernel",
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
            &self.m_norm,
            "layer_norm_bf16_kernel",
            (rows as u32, 1, 1),
            (32, 1, 1),
            &self.compute,
            &mut a,
        )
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
            &self.m_norm,
            "wide_residual_read_norm_f32_kernel",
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
            &self.m_norm,
            "wide_residual_write_f32_kernel",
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
            &self.m_norm,
            "wide_residual_dual_read_norm_f32_kernel",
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
            &self.m_norm,
            "clamped_relu2_inplace_kernel",
            (ceil_div(n, 256), 1, 1),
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
            &self.m_norm,
            "mtp_embed_concat_norm_kernel",
            (rows as u32, 1, 1),
            (32, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    // ------------------------------------------------------------------
    // dense_int8
    // ------------------------------------------------------------------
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
        let mut a = Args::new();
        a.p(w).p(scale).p(x).p(out).i(m as i32).i(n as i32).i(k as i32);
        if m <= 8 {
            let name = if out_f32 {
                "int8_gemv_f32_kernel"
            } else {
                "int8_gemv_bf16_kernel"
            };
            self.go(
                &self.m_dense,
                name,
                (ceil_div(n, 8), 1, 1),
                (256, 1, 1),
                &self.compute,
                &mut a,
            )
        } else {
            let name = if out_f32 {
                "int8_gemm_f32_kernel"
            } else {
                "int8_gemm_bf16_kernel"
            };
            self.go(
                &self.m_dense,
                name,
                (ceil_div(n, 32), ceil_div(m, 32), 1),
                (128, 1, 1),
                &self.compute,
                &mut a,
            )
        }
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
        let mut a = Args::new();
        a.p(w).p(x).p(out).i(m as i32).i(n as i32).i(k as i32);
        if m <= 8 {
            let name = if out_f32 {
                "bf16_gemv_f32_kernel"
            } else {
                "bf16_gemv_bf16_kernel"
            };
            self.go(
                &self.m_dense,
                name,
                (ceil_div(n, 8), 1, 1),
                (256, 1, 1),
                &self.compute,
                &mut a,
            )
        } else if out_f32 && k == 3072 && n <= 96 && (w | x) & 15 == 0 {
            self.go(
                &self.m_dense,
                "bf16_gemm_narrow_f32_kernel",
                (ceil_div(n, 8), ceil_div(m, 16), 1),
                (256, 1, 1),
                &self.compute,
                &mut a,
            )
        } else {
            let name = if out_f32 {
                "bf16_gemm_f32_kernel"
            } else {
                "bf16_gemm_bf16_kernel"
            };
            self.go(
                &self.m_dense,
                name,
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
    pub fn router_select_from_logits(
        &self,
        logits: u64,
        biases: u64,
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
            .p(ids_dev)
            .p(weights_dev)
            .p(counters)
            .i(m as i32)
            .i(layer)
            .f(routed_scale);
        self.go(
            &self.m_ops,
            "router_select_from_logits_kernel",
            (m as u32, 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn zero_f32(&self, x: u64, n: usize) -> EResult<()> {
        let mut a = Args::new();
        a.p(x).i(n as i32);
        self.go(
            &self.m_ops,
            "zero_f32_kernel",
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
            &self.m_ops,
            "add_f32_kernel",
            (ceil_div(n, 256), 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn router_top10(
        &self,
        gate_w: u64,
        biases: u64,
        x_sc: u64,
        ids: u64,
        weights: u64,
        counters: u64,
        m: usize,
        layer: usize,
        routed_scale: f32,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(gate_w)
            .p(biases)
            .p(x_sc)
            .p(ids)
            .p(weights)
            .p(counters)
            .i(m as i32)
            .i(layer as i32)
            .f(routed_scale);
        self.go(
            &self.m_moe,
            "moe_router_top10_kernel",
            (m as u32, 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn fwht_256_vec(&self, x_bf16: u64, out_f32: u64, rows: usize, dim: usize) -> EResult<()> {
        let mut a = Args::new();
        a.p(x_bf16).p(out_f32).i(rows as i32).i(dim as i32);
        self.go(
            &self.m_moe,
            "fwht_256_vec_kernel",
            ((rows * (dim / 256)) as u32, 1, 1),
            (32, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn w1_absvq4d_multi(
        &self,
        z_rot: u64,
        record_addrs: u64,
        out: u64,
        m: usize,
        e: usize,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(z_rot)
            .p(record_addrs)
            .p(self.cb4d.ptr())
            .p(out)
            .i(m as i32)
            .i(e as i32);
        self.go(
            &self.m_moe,
            "moe_w1_absvq4d256_multi_kernel",
            (16, e as u32, m as u32),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn w1_mxfp4_multi(
        &self,
        z_bf16: u64,
        record_addrs: u64,
        out: u64,
        m: usize,
        e: usize,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(z_bf16).p(record_addrs).p(out).i(m as i32).i(e as i32);
        self.go(
            &self.m_moe,
            "moe_w1_mxfp4_multi_kernel",
            (16, e as u32, m as u32),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn w1_absvq8d256_multi(
        &self,
        z_rot: u64,
        record_addrs: u64,
        out: u64,
        m: usize,
        e: usize,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(z_rot)
            .p(record_addrs)
            .p(self.cb8d256.ptr())
            .p(out)
            .i(m as i32)
            .i(e as i32);
        self.go(
            &self.m_moe,
            "moe_w1_absvq8d256_multi_kernel",
            (16, e as u32, m as u32),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn w2_absvq8d16_multi(
        &self,
        h_addrs: u64,
        record_addrs: u64,
        weights: u64,
        e: usize,
        w2_weight_off: usize,
        w2_scale_off: usize,
        z_out: u64,
        add_existing: bool,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(h_addrs)
            .p(record_addrs)
            .p(weights)
            .i(e as i32)
            .i(w2_weight_off as i32)
            .i(w2_scale_off as i32)
            .p(self.cb8d16.ptr())
            .p(z_out)
            .i(if add_existing { 1 } else { 0 });
        self.go(
            &self.m_moe,
            "moe_w2_absvq8d16_accum_multi_kernel",
            (96, 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    /// BF16 pre-rotated input. Use the F32 variant for moe_z_rot.
    pub fn w1_batched_absvq4d(
        &self,
        z_rot_bf16: u64,
        tok_ids: u64,
        batch: &MoeBatch,
        scale_off: u64,
        h_slots: u64,
    ) -> EResult<()> {
        self.batched_w1(
            "moe_w1_absvq4d256_batched_kernel",
            z_rot_bf16,
            tok_ids,
            batch,
            scale_off,
            h_slots,
        )
    }

    pub fn w1_batched_absvq4d_f32(
        &self,
        z_rot: u64,
        tok_ids: u64,
        batch: &MoeBatch,
        scale_off: u64,
        h_slots: u64,
    ) -> EResult<()> {
        self.batched_w1(
            "moe_w1_absvq4d256_batched_f32_kernel",
            z_rot,
            tok_ids,
            batch,
            scale_off,
            h_slots,
        )
    }

    pub fn w1_batched_mxfp4(
        &self,
        z_bf16: u64,
        tok_ids: u64,
        batch: &MoeBatch,
        scale_off: u64,
        h_slots: u64,
    ) -> EResult<()> {
        self.batched_w1(
            "moe_w1_mxfp4_batched_kernel",
            z_bf16,
            tok_ids,
            batch,
            scale_off,
            h_slots,
        )
    }

    fn batched_w1(
        &self,
        name: &str,
        z: u64,
        tok_ids: u64,
        batch: &MoeBatch,
        scale_off: u64,
        h_slots: u64,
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
        self.go(
            &self.m_moe,
            name,
            (16, batch.num_groups as u32, 1),
            (512, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn w2_batched_absvq8d16_slots(
        &self,
        h_slots: u64,
        weights: u64,
        batch: &MoeBatch,
        weight_off: u64,
        scale_off: u64,
        z_slots: u64,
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
            .p(z_slots);
        self.go(
            &self.m_moe,
            "moe_w2_absvq8d16_batched_slots_kernel",
            (6, batch.num_groups as u32, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn w1_grouped_absvq4d(
        &self,
        z_rot_all: u64,
        tok_ids: u64,
        w1_bytes: u64,
        w1_scales: u64,
        h_out: u64,
        t: usize,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(z_rot_all)
            .p(tok_ids)
            .p(w1_bytes)
            .p(w1_scales)
            .p(self.cb4d.ptr())
            .p(h_out)
            .i(t as i32);
        self.go(
            &self.m_moe,
            "moe_w1_absvq4d256_grouped_kernel",
            (16, 1, 1),
            (512, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn w1_grouped_mxfp4(
        &self,
        z_bf16_all: u64,
        tok_ids: u64,
        w1_bytes: u64,
        w1_scales: u64,
        h_out: u64,
        t: usize,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(z_bf16_all)
            .p(tok_ids)
            .p(w1_bytes)
            .p(w1_scales)
            .p(h_out)
            .i(t as i32);
        self.go(
            &self.m_moe,
            "moe_w1_mxfp4_grouped_kernel",
            (16, 1, 1),
            (512, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn w2_grouped_absvq8d16_slots(
        &self,
        h_rot_all: u64,
        slot_ids: u64,
        weights: u64,
        w2_bytes: u64,
        w2_scales: u64,
        z_slots: u64,
        t: usize,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(h_rot_all)
            .p(slot_ids)
            .p(weights)
            .p(w2_bytes)
            .p(w2_scales)
            .p(self.cb8d16.ptr())
            .p(z_slots)
            .i(t as i32);
        self.go(
            &self.m_moe,
            "moe_w2_absvq8d16_grouped_slots_kernel",
            (96, 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    // ------------------------------------------------------------------
    // gdp
    // ------------------------------------------------------------------
    pub fn gdp_conv1d_silu(
        &self,
        x: u64,
        conv_w: u64,
        out: u64,
        state: u64,
        snapshots: u64,
        rows: usize,
        channels: usize,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(x)
            .p(conv_w)
            .p(out)
            .p(state)
            .p(snapshots)
            .i(rows as i32)
            .i(channels as i32);
        self.go(
            &self.m_gdp,
            "gdp_conv1d_silu_kernel",
            (ceil_div(channels, 256), 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn gdp_state_copy(&self, src: u64, dst: u64, n: usize) -> EResult<()> {
        let mut a = Args::new();
        a.p(src).p(dst).i(n as i32);
        self.go(
            &self.m_gdp,
            "gdp_state_copy_kernel",
            (ceil_div(n, 256).max(1), 1, 1),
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
        let mut a = Args::new();
        a.p(q)
            .p(k)
            .p(v)
            .p(gate_raw)
            .p(decay)
            .p(beta)
            .p(a_log)
            .p(dt_bias)
            .p(o_norm)
            .p(state)
            .p(snapshots)
            .p(out)
            .i(rows as i32);
        self.go(
            &self.m_gdp,
            "gdp_delta_h3_gate_norm_kernel",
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
            &self.m_dsa,
            "dsa_kv_append_nvfp4_kernel",
            (rows as u32, 1, 1),
            (64, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn dsa_indexer_k_append(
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
            &self.m_dsa,
            "dsa_indexer_k_append_fp8_kernel",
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
            &self.m_dsa,
            "dsa_indexer_scores_fp8_kernel",
            (ceil_div(n_keys, 32), 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_indexer_scores_batched(
        &self,
        q_idx: u64,
        w_h: u64,
        k_cache: u64,
        n_keys: usize,
        pos0: usize,
        queries: usize,
        stride: usize,
        scores: u64,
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
            &self.m_dsa,
            "dsa_indexer_scores_fp8_batched_kernel",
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
        self.go(
            &self.m_dsa,
            "dsa_indexer_topk2048_kernel",
            (1, 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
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
                &self.m_dsa,
                "dsa_mqa_split_kernel",
                (splits, 1, 1),
                (512, 1, 1),
                &self.compute,
                &mut a,
            )?;
            let mut m = Args::new();
            m.p(partials).i(splits as i32).p(out);
            self.go(
                &self.m_dsa,
                "dsa_mqa_merge_kernel",
                (128, 1, 1),
                (256, 1, 1),
                &self.compute,
                &mut m,
            )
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
                &self.m_dsa,
                "dsa_mqa_attn_nvfp4_kernel",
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
    pub fn argmax_f32(&self, logits: u64, n: usize, out_id: u64, out_max: u64) -> EResult<()> {
        let mut a = Args::new();
        a.p(logits).i(n as i32).p(out_id).p(out_max);
        self.go(
            &self.m_sample,
            "gpu_argmax_f32_kernel",
            (1, 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_top_p(
        &self,
        logits: u64,
        probs: u64,
        n: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        counter: u64,
        out_tok: u64,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(logits)
            .p(probs)
            .i(n as i32)
            .f(temperature)
            .f(top_p)
            .p(seed)
            .p(counter)
            .p(out_tok);
        self.go(
            &self.m_sample,
            "gpu_sample_top_p_kernel",
            (1, 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn normalize_logits(
        &self,
        logits: u64,
        probs: u64,
        n: usize,
        temperature: f32,
        top_p: f32,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(logits).p(probs).i(n as i32).f(temperature).f(top_p);
        self.go(
            &self.m_sample,
            "gpu_logits_to_probs_kernel",
            (1, 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn sample_from_probs(
        &self,
        probs: u64,
        n: usize,
        seed: u64,
        counter: u64,
        out_tok: u64,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(probs).i(n as i32).p(seed).p(counter).p(out_tok);
        self.go(
            &self.m_sample,
            "gpu_sample_from_probs_kernel",
            (1, 1, 1),
            (32, 1, 1),
            &self.compute,
            &mut a,
        )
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
        temperature: f32,
        top_p: f32,
        seed: u64,
        round_counter: u64,
        probs_ws: u64,
        out_result: u64,
    ) -> EResult<()> {
        let mut a = Args::new();
        a.p(logits_rows)
            .p(draft_probs)
            .i(draft0 as i32)
            .i(draft1 as i32)
            .i(draft2 as i32)
            .i(k as i32)
            .i(n as i32)
            .f(temperature)
            .f(top_p)
            .p(seed)
            .p(round_counter)
            .p(probs_ws)
            .p(out_result);
        self.go(
            &self.m_sample,
            "gpu_spec_verify_kernel",
            (1, 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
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
            &self.m_ops,
            "embed_to_streams_f32_kernel",
            (ceil_div(total, 256), 1, 1),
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
            &self.m_ops,
            "moe_combine_slots_kernel",
            (ceil_div(rows * dim, 256), 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn vec_add_bf16(&self, a_ptr: u64, b_ptr: u64, out: u64, n: usize) -> EResult<()> {
        let mut a = Args::new();
        a.p(a_ptr).p(b_ptr).p(out).i(n as i32);
        self.go(
            &self.m_ops,
            "vec_add_bf16_kernel",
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
            &self.m_ops,
            "vec_add3_bf16_kernel",
            (ceil_div(n, 256), 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn concat_132_bf16(&self, wk: u64, wp: u64, out: u64, rows: usize) -> EResult<()> {
        let mut a = Args::new();
        a.p(wk).p(wp).p(out).i(rows as i32);
        self.go(
            &self.m_ops,
            "concat_132_bf16_kernel",
            (rows as u32, 1, 1),
            (256, 1, 1),
            &self.compute,
            &mut a,
        )
    }

    pub fn synchronized_dma_event(&self) -> EResult<Event> {
        let ev = Event::new()?;
        ev.record(&self.dma)?;
        Ok(ev)
    }
}
