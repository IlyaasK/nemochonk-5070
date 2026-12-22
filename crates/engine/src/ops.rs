//! Engine-typed adapters over the canonical `nemochonk_kernels::Gpu` launcher.
//! All cubins are compiled once in `nemochonk-kernels`.

pub use nemochonk_kernels::{DecodeRoutes, EResult, Gpu, MoeBatch, DECODE_ROWS};

use crate::scratch::{Scratch, DIM};
use crate::state::{
    snapshot_layer_bytes, state_bytes, CachePtrs, GdpPtrs, GdpSnapPtrs, CONV_K_ELEMS,
    CONV_Q_ELEMS, CONV_V_ELEMS, GDP_LAYERS, MAX_SNAPS, S_ELEMS,
};
use crate::weights::{
    BlockWeights, GdpWeights, Int8Linear, WideConn, WideNorm, MTP_RECORD_SIZE, MTP_W2_SCALE_OFF,
    MTP_W2_WEIGHT_OFF,
};
use nemochonk_kernels::{
    GdpConvArg, GdpSnapLayout, Int8Mat, KvPtrs, MtpExpertLayout, WideConnPtrs, WideNormPtrs,
};

#[inline]
fn to_mat(w: Int8Linear) -> Int8Mat {
    Int8Mat {
        w: w.w,
        scale: w.scale,
        n: w.n,
        k: w.k,
    }
}

#[inline]
fn to_conn(c: WideConn) -> WideConnPtrs {
    WideConnPtrs {
        read: c.read,
        write: c.write,
        retention: c.retention,
    }
}

#[inline]
fn to_norm(n: WideNorm) -> WideNormPtrs {
    WideNormPtrs {
        conn: to_conn(n.conn),
        norm_w: n.norm_w,
    }
}

#[inline]
fn to_kv(c: CachePtrs) -> KvPtrs {
    KvPtrs {
        k_q: c.k_q,
        k_s: c.k_s,
        v_q: c.v_q,
        v_s: c.v_s,
        idx: c.idx,
    }
}

pub(crate) trait EngineOps {
    #[allow(clippy::too_many_arguments)]
    fn wide_update(
        &self,
        streams: u64,
        conn: WideConn,
        delta: u64,
        extra: u64,
        rows: usize,
        read: WideNorm,
        out: u64,
        dual: Option<(u64, u64, u64)>,
    ) -> EResult<()>;

    fn host_pack_residual(
        &self,
        block: &BlockWeights,
        streams: u64,
        delta: u64,
        x_ffn: u64,
        dst: u64,
        rows: usize,
    ) -> EResult<()>;

    #[allow(clippy::too_many_arguments)]
    fn host_pack_from(
        &self,
        streams: u64,
        conn: WideConn,
        delta: u64,
        ffn: WideNorm,
        x_ffn: u64,
        dst: u64,
        rows: usize,
    ) -> EResult<()>;

    #[allow(clippy::too_many_arguments)]
    fn host_unpack_residual(
        &self,
        src: u64,
        streams: u64,
        conn: WideConn,
        routed: u64,
        shared: u64,
        rows: usize,
        dual: Option<(WideNorm, u64, u64, u64, u64)>,
    ) -> EResult<()>;

    fn attention_residual(
        &self,
        block: &BlockWeights,
        streams: u64,
        delta: u64,
        x_ffn: u64,
        rows: usize,
    ) -> EResult<()>;

    fn attention_decode(
        &self,
        x: u64,
        rows: usize,
        use_mma: bool,
        projections: &[(Int8Linear, u64)],
    ) -> EResult<()>;

    fn ffn_decode(
        &self,
        w: Int8Linear,
        x: u64,
        out: u64,
        rows: usize,
        split_k: bool,
    ) -> EResult<()>;

    fn ffn_imma(&self, w: Int8Linear, x_q: u64, scales: u64, out: u64, rows: usize) -> EResult<()>;

    fn row_gemm(
        &self,
        w: Int8Linear,
        q: u64,
        s: u64,
        out: u64,
        m: usize,
        relu: bool,
    ) -> EResult<()>;

    fn qkv_imma(
        &self,
        p: &[(Int8Linear, u64)],
        q: u64,
        s: u64,
        m: usize,
        row: bool,
    ) -> EResult<()>;

    #[cfg(test)]
    fn row_gemm_legacy(
        &self,
        w: Int8Linear,
        q: u64,
        s: u64,
        out: u64,
        m: usize,
        relu: bool,
    ) -> EResult<()>;

    #[cfg(test)]
    fn qkv_imma_row_legacy(
        &self,
        p: &[(Int8Linear, u64)],
        q: u64,
        s: u64,
        m: usize,
    ) -> EResult<()>;

    #[allow(clippy::too_many_arguments)]
    fn mtp_experts(
        &self,
        z: u64,
        ids: u64,
        weights: u64,
        base: u64,
        records: u64,
        h: u64,
        out: u64,
        rows: usize,
    ) -> EResult<()>;

    fn gdp_decay_beta(
        &self,
        x: u64,
        gdp: &GdpWeights,
        decay: u64,
        beta: u64,
        rows: usize,
    ) -> EResult<()>;

    fn decay_beta(
        &self,
        x: u64,
        gdp: &GdpWeights,
        decay: u64,
        beta: u64,
        rows: usize,
        stable: bool,
    ) -> EResult<()>;

    fn gdp_conv_qkv(
        &self,
        scratch: &Scratch,
        gdp: &GdpWeights,
        gs: GdpPtrs,
        sp: GdpSnapPtrs,
        rows: usize,
    ) -> EResult<()>;

    fn gdp_conv_qkv_tree(
        &self,
        scratch: &Scratch,
        gdp: &GdpWeights,
        gs: GdpPtrs,
        sp: GdpSnapPtrs,
        rows: usize,
        parent_packed: u32,
    ) -> EResult<()>;

    fn gdp_snapshot_restore(
        &self,
        bases: [u64; 3],
        split1: usize,
        split2: usize,
        dst: u64,
        row: usize,
    ) -> EResult<()>;

    fn dsa_stage_visible(&self, src: CachePtrs, dst: CachePtrs, rows: usize) -> EResult<()>;

    #[allow(clippy::too_many_arguments)]
    fn dsa_stage_selected(
        &self,
        src: CachePtrs,
        dst: CachePtrs,
        indices: u64,
        rows: usize,
        tags: u64,
        slots: usize,
        overflow: usize,
    ) -> EResult<()>;

    #[allow(clippy::too_many_arguments)]
    fn dsa_stage_selected_async(
        &self,
        src: CachePtrs,
        dst: CachePtrs,
        indices: u64,
        rows: usize,
        map: u64,
        keys: usize,
        buf_idx: usize,
    ) -> EResult<()>;

    fn dsa_kv_compact_tree(
        &self,
        cp: CachePtrs,
        pos0: usize,
        len: usize,
        nodes_packed: u32,
    ) -> EResult<()>;
}

impl EngineOps for Gpu {
    fn wide_update(
        &self,
        streams: u64,
        conn: WideConn,
        delta: u64,
        extra: u64,
        rows: usize,
        read: WideNorm,
        out: u64,
        dual: Option<(u64, u64, u64)>,
    ) -> EResult<()> {
        self.wide_update_raw(
            streams,
            to_conn(conn),
            delta,
            extra,
            rows,
            to_norm(read),
            out,
            dual,
        )
    }

    fn host_pack_residual(
        &self,
        block: &BlockWeights,
        streams: u64,
        delta: u64,
        x_ffn: u64,
        dst: u64,
        rows: usize,
    ) -> EResult<()> {
        self.host_pack_from(
            streams,
            block.attention.conn,
            delta,
            block.ffn_conn.unwrap(),
            x_ffn,
            dst,
            rows,
        )
    }

    fn host_pack_from(
        &self,
        streams: u64,
        conn: WideConn,
        delta: u64,
        ffn: WideNorm,
        x_ffn: u64,
        dst: u64,
        rows: usize,
    ) -> EResult<()> {
        self.host_pack_from_raw(streams, to_conn(conn), delta, to_norm(ffn), x_ffn, dst, rows)
    }

    fn host_unpack_residual(
        &self,
        src: u64,
        streams: u64,
        conn: WideConn,
        routed: u64,
        shared: u64,
        rows: usize,
        dual: Option<(WideNorm, u64, u64, u64, u64)>,
    ) -> EResult<()> {
        self.host_unpack_residual_raw(
            src,
            streams,
            to_conn(conn),
            routed,
            shared,
            rows,
            dual.map(|(n, o, s, nm, xs)| (to_norm(n), o, s, nm, xs)),
        )
    }

    fn attention_residual(
        &self,
        block: &BlockWeights,
        streams: u64,
        delta: u64,
        x_ffn: u64,
        rows: usize,
    ) -> EResult<()> {
        let a = block.attention.conn;
        if let Some(ffn) = block.ffn_conn {
            self.wide_update(streams, a, delta, 0, rows, ffn, x_ffn, None)
        } else {
            self.wide_write_f32(
                streams, a.write, a.retention, delta, 0, streams, rows, DIM, 0.1,
            )
        }
    }

    fn attention_decode(
        &self,
        x: u64,
        rows: usize,
        use_mma: bool,
        projections: &[(Int8Linear, u64)],
    ) -> EResult<()> {
        let mut mats = smallvec::SmallVec::<[(Int8Mat, u64); 4]>::new();
        for &(w, out) in projections {
            mats.push((to_mat(w), out));
        }
        self.attention_decode_raw(x, rows, use_mma, &mats)
    }

    fn ffn_decode(
        &self,
        w: Int8Linear,
        x: u64,
        out: u64,
        rows: usize,
        split_k: bool,
    ) -> EResult<()> {
        self.ffn_decode_raw(to_mat(w), x, out, rows, split_k)
    }

    fn ffn_imma(&self, w: Int8Linear, x_q: u64, scales: u64, out: u64, rows: usize) -> EResult<()> {
        self.ffn_imma_raw(to_mat(w), x_q, scales, out, rows)
    }

    fn row_gemm(
        &self,
        w: Int8Linear,
        q: u64,
        s: u64,
        out: u64,
        m: usize,
        relu: bool,
    ) -> EResult<()> {
        self.row_gemm_raw(to_mat(w), q, s, out, m, relu)
    }

    fn qkv_imma(
        &self,
        p: &[(Int8Linear, u64)],
        q: u64,
        s: u64,
        m: usize,
        row: bool,
    ) -> EResult<()> {
        let mats: smallvec::SmallVec<[(Int8Mat, u64); 3]> =
            p.iter().map(|&(w, o)| (to_mat(w), o)).collect();
        self.qkv_imma_raw(&mats, q, s, m, row)
    }

    #[cfg(test)]
    fn row_gemm_legacy(
        &self,
        w: Int8Linear,
        q: u64,
        s: u64,
        out: u64,
        m: usize,
        relu: bool,
    ) -> EResult<()> {
        self.row_gemm_legacy_raw(to_mat(w), q, s, out, m, relu)
    }

    #[cfg(test)]
    fn qkv_imma_row_legacy(
        &self,
        p: &[(Int8Linear, u64)],
        q: u64,
        s: u64,
        m: usize,
    ) -> EResult<()> {
        let mats: smallvec::SmallVec<[(Int8Mat, u64); 3]> =
            p.iter().map(|&(w, o)| (to_mat(w), o)).collect();
        self.qkv_imma_row_legacy_raw(&mats, q, s, m)
    }

    fn mtp_experts(
        &self,
        z: u64,
        ids: u64,
        weights: u64,
        base: u64,
        records: u64,
        h: u64,
        out: u64,
        rows: usize,
    ) -> EResult<()> {
        self.mtp_experts_raw(
            z,
            ids,
            weights,
            base,
            records,
            h,
            out,
            rows,
            MtpExpertLayout {
                record_size: MTP_RECORD_SIZE,
                w2_weight_off: MTP_W2_WEIGHT_OFF,
                w2_scale_off: MTP_W2_SCALE_OFF,
            },
        )
    }

    fn gdp_decay_beta(
        &self,
        x: u64,
        gdp: &GdpWeights,
        decay: u64,
        beta: u64,
        rows: usize,
    ) -> EResult<()> {
        self.gdp_decay_beta_raw(x, gdp.w_decay.w, gdp.w_beta.w, decay, beta, rows, false)
    }

    fn decay_beta(
        &self,
        x: u64,
        gdp: &GdpWeights,
        decay: u64,
        beta: u64,
        rows: usize,
        stable: bool,
    ) -> EResult<()> {
        self.gdp_decay_beta_raw(x, gdp.w_decay.w, gdp.w_beta.w, decay, beta, rows, stable)
    }

    fn gdp_conv_qkv(
        &self,
        scratch: &Scratch,
        gdp: &GdpWeights,
        gs: GdpPtrs,
        sp: GdpSnapPtrs,
        rows: usize,
    ) -> EResult<()> {
        let lay = scratch.layout;
        self.gdp_conv_qkv_raw(
            [
                GdpConvArg {
                    input: scratch.p(lay.gdp_q),
                    weight: gdp.q_conv,
                    output: scratch.p(lay.gdp_q_conv),
                    state: gs.q_conv,
                    snap: sp.q_conv,
                },
                GdpConvArg {
                    input: scratch.p(lay.gdp_k),
                    weight: gdp.k_conv,
                    output: scratch.p(lay.gdp_k_conv),
                    state: gs.k_conv,
                    snap: sp.k_conv,
                },
                GdpConvArg {
                    input: scratch.p(lay.gdp_v),
                    weight: gdp.v_conv,
                    output: scratch.p(lay.gdp_v_conv),
                    state: gs.v_conv,
                    snap: sp.v_conv,
                },
            ],
            rows,
        )
    }

    fn gdp_conv_qkv_tree(
        &self,
        scratch: &Scratch,
        gdp: &GdpWeights,
        gs: GdpPtrs,
        sp: GdpSnapPtrs,
        rows: usize,
        parent_packed: u32,
    ) -> EResult<()> {
        let lay = scratch.layout;
        self.gdp_conv_qkv_tree_raw(
            [
                GdpConvArg {
                    input: scratch.p(lay.gdp_q),
                    weight: gdp.q_conv,
                    output: scratch.p(lay.gdp_q_conv),
                    state: gs.q_conv,
                    snap: sp.q_conv,
                },
                GdpConvArg {
                    input: scratch.p(lay.gdp_k),
                    weight: gdp.k_conv,
                    output: scratch.p(lay.gdp_k_conv),
                    state: gs.k_conv,
                    snap: sp.k_conv,
                },
                GdpConvArg {
                    input: scratch.p(lay.gdp_v),
                    weight: gdp.v_conv,
                    output: scratch.p(lay.gdp_v_conv),
                    state: gs.v_conv,
                    snap: sp.v_conv,
                },
            ],
            rows,
            parent_packed,
        )
    }

    fn gdp_snapshot_restore(
        &self,
        bases: [u64; 3],
        split1: usize,
        split2: usize,
        dst: u64,
        row: usize,
    ) -> EResult<()> {
        self.gdp_snapshot_restore_raw(
            bases,
            split1,
            split2,
            dst,
            row,
            GdpSnapLayout {
                gdp_layers: GDP_LAYERS,
                max_snaps: MAX_SNAPS,
                snapshot_layer_bytes: snapshot_layer_bytes(),
                state_layer_bytes: state_bytes() / GDP_LAYERS,
                s_elems: S_ELEMS,
                conv_q_elems: CONV_Q_ELEMS,
                conv_k_elems: CONV_K_ELEMS,
                conv_v_elems: CONV_V_ELEMS,
            },
        )
    }

    fn dsa_stage_visible(&self, src: CachePtrs, dst: CachePtrs, rows: usize) -> EResult<()> {
        self.dsa_stage_visible_raw(to_kv(src), to_kv(dst), rows)
    }

    fn dsa_stage_selected(
        &self,
        src: CachePtrs,
        dst: CachePtrs,
        indices: u64,
        rows: usize,
        tags: u64,
        slots: usize,
        overflow: usize,
    ) -> EResult<()> {
        self.dsa_stage_selected_raw(to_kv(src), to_kv(dst), indices, rows, tags, slots, overflow)
    }

    fn dsa_stage_selected_async(
        &self,
        src: CachePtrs,
        dst: CachePtrs,
        indices: u64,
        rows: usize,
        map: u64,
        keys: usize,
        buf_idx: usize,
    ) -> EResult<()> {
        self.dsa_stage_selected_async_raw(to_kv(src), to_kv(dst), indices, rows, map, keys, buf_idx)
    }

    fn dsa_kv_compact_tree(
        &self,
        cp: CachePtrs,
        pos0: usize,
        len: usize,
        nodes_packed: u32,
    ) -> EResult<()> {
        self.dsa_kv_compact_tree_raw(to_kv(cp), pos0, len, nodes_packed)
    }
}
