#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Adapted from kacper-daftcode/vLLM-Moet `gen_exl3_dense_k7.py` (Apache License 2.0; see ./LICENSE).
"""Generate CUBIT_VERIFY=1 + CUBIT_VERIFY_FLOW=1 SM120 direct pure-SASS L2::evict_first
EXL3 MUL1 K=5 (3-funnel, 20/32 lanes = 320 B) & K=6 (4-funnel, 24/32 lanes = 384 B)
dense HMMA.16816 canons for Qwen4-35B-A3B-EXL3-v3-12GB (250x K=5, 10x K=6, 1x K=6 lm_head).

Architecture (32-byte per-CTA `DenseCtaDesc` at `d_desc[ctaid]`):
  +0x00: uint64_t tr_group_ptr  (shard.trellis + local_group * 2 * TWORDS * 4)
  +0x08: uint64_t a_ptr         (a_had[shard], [M, K] fp16 or interleaved m16)
  +0x10: uint64_t c_group_ptr   (c_out + global_group * 32 * 2)
  +0x18: uint32_t slice_gb      ((shard.out_features / 16) * TWORDS * 4)
  +0x1c: uint32_t out_stride    (total_out * 2)

Bit extraction (verified bit-exact vs `exl3_extract_state16_c` for all 32x8 weights):
  - K=5 (TWORDS=40, NDATA=20/32 lanes, DUPW=48 words):
      i0 = ((40*L + 1255) >> 5) % 40;  sh = ((L & 3) ^ 3) << 3  in {24,16,8,0}
      f_lo = (b:c) >> sh             -> w7(+0), w6(+5), w5(+10), w4(+15)
      mid  = (a:b) >> sh
      f_hi = (mid:f_lo) >> 20        -> w3(+0), w2(+5), w1(+10), w0(+15)
  - K=6 (TWORDS=48, NDATA=24/32 lanes, DUPW=32 words):
      i0 = ((48*L + 1519) >> 5) % 48;  sh = ((L & 1) ^ 1) << 4  in {16,0}
      f3   = (b:c) >> sh             -> w7(+0), w6(+6), w5(+12)
      mid  = (a:b) >> sh
      f2   = (mid:f3) >> 18          -> w4(+0), w3(+6), w2(+12)
      f1   = (a:b) >> (sh + 4)       -> w1(+0), w0(+6)
"""
from __future__ import annotations

import os
import re
import sys

BITS = int(os.environ.get("K56_BITS", "5"))
assert BITS in (5, 6), f"expected K56_BITS in (5, 6), got {BITS}"
M = int(os.environ.get("K56_M", "8"))
assert M in (8, 16)
KDIM = int(os.environ.get("K56_KDIM", "2048"))
WK = int(os.environ.get("K56_WK", "8"))
assert WK in (8, 16)
THREADS = WK * 32
WNT = 2
COLS = WNT * 16
KSLICES = KDIM // 16
CHUNK = KSLICES // WK
assert KSLICES % WK == 0 and CHUNK >= 3
TWORDS = 8 * BITS               # 40 (K=5) or 48 (K=6)
SLICE_B = WNT * TWORDS * 4      # 320 B (K=5) or 384 B (K=6)
SLOT_B = 512                    # ring slot = one LDGSTS.E.BYPASS.128 (32 lanes x 16 B)
NDATA = SLICE_B // 16           # 20 (K=5) or 24 (K=6)
DUPW = (32 - NDATA) * 4         # 48 (K=5) or 32 (K=6) words step-back
RING_DEPTH = 2
WSTRIDE = RING_DEPTH * SLOT_B
M_RED = 8
A_OFF = WK * M_RED * COLS * 4
APAD_W = 2 * 32 * 16
RING_OFF = A_OFF + WK * APAD_W
SMEM = RING_OFF + WK * WSTRIDE
NT = CHUNK * WNT
MUL1 = 0x83DCD12D
U64LAT = int(os.environ.get("K56_U64LAT", "6"))
HS = os.environ.get("K56_HMMA_STALL", "04")
assert len(HS) == 2 and HS.isdigit()
ENTRY = os.environ.get("K56_ENTRY", f"exl3_dense_k{BITS}_m{M}_k{KDIM}")
HOIST_UR = os.environ.get("K56_HOIST_UR", "1") == "1"

_PIECE_STEP = 64 if M == 16 else 32
assert (CHUNK - 1) * _PIECE_STEP + (32 if M == 16 else 16) <= 2047, "LDGSTS gimm12"

# Disjoint register map (strictly R0..R59; R60+ never written; .regcount 64)
LDSA_B, WB_, WA_ = 1, 2, 3
SH_REG, SH4_REG = 4, 19
KINV, KBIAS = 5, 44
ONES, BIAS = 6, 7
F1, F2, F3, MID_R = 8, 9, 22, 23
GDST, LDSB_B = 10, 11
GB, GB1, GB2 = 12, 46, 48
ADV = 45
ABASE = 14
W0_, W1_, W2_, W3_ = 15, 16, 17, 18
WC_, LDSC_B = 20, 21
HD1, HD2 = 24, 26
ACC0 = 28                       # 28..43 (16 regs)
PBASE = 50                      # 50..51
AFRAG = 52                      # 52..55 (aligned to 4 for LDS.128)
_NACC = 16


def ch(t: int, f: int) -> int:
    return ACC0 + (t * 2 + f) * 4


L: list[str] = []


def E(s: str = "") -> None:
    L.append(s)


def I(txt: str, wait: str = "", rb: str = "-", wb: str = "-", y: bool = False, st: int = 1, cmt: str = "") -> None:
    w = "".join(str(i) if str(i) in wait else "-" for i in range(6))
    s = f"    [B{w}:R{rb}:W{wb}:{'Y' if y else '-'}:S{st:02d}] {txt} ;"
    if cmt:
        s += f"  // {cmt}"
    L.append(s)


_cyc = [0]
_wcyc: dict[int, tuple[int, str]] = {}
_LAT_ALU = {"int": 6, "int8": U64LAT, "hadd": 6, "hmma": 16, "mem": 0}
_LAT_HMMA = {"int": 6, "int8": U64LAT, "hadd": 8, "hmma": 6, "mem": 0}


def _need(srcs, ckind, wcyc) -> int:
    tbl = _LAT_HMMA if ckind == "hmma" else _LAT_ALU
    m = 0
    for r in srcs:
        if r in wcyc:
            wc, pk = wcyc[r]
            m = max(m, wc + tbl.get(pk, 6))
    return m


def _pre(items):
    items = [list(x) for x in items]
    for _ in range(100):
        wcyc = dict(_wcyc)
        cyc = _cyc[0]
        moved = False
        for k, (txt, dsts, srcs, kind, wait, rb, wb, st, cmt) in enumerate(items):
            need = _need(srcs, kind, wcyc)
            if need > cyc:
                assert k > 0, f"unsatisfiable dep on item 0: {txt} (need {need} > {cyc})"
                items[k - 1][7] += need - cyc
                moved = True
                break
            for r in dsts:
                wcyc[r] = (cyc, kind)
            cyc += st
        if not moved:
            return [tuple(x) for x in items]
    raise AssertionError("auto-stalls did not converge")


def emit(items) -> None:
    for txt, dsts, srcs, kind, wait, rb, wb, st, cmt in _pre(items):
        need = _need(srcs, kind, _wcyc)
        assert need <= _cyc[0], f"scoreboard: {txt} @ {_cyc[0]} < {need}"
        for r in dsts:
            _wcyc[r] = (_cyc[0], kind)
        I(txt, wait=wait, rb=rb, wb=wb, st=st, cmt=cmt)
        _cyc[0] += st


def it(txt, dsts=(), srcs=(), kind="int", wait="", rb="-", wb="-", minst=1, cmt=""):
    return (txt, tuple(dsts), tuple(srcs), kind, wait, rb, wb, minst, cmt)


def slot_of(i: int) -> int:
    return i % RING_DEPTH


def ring_bar(i: int) -> int:
    return 2 + slot_of(i)


def base_pair(i: int) -> int:
    return (GB, GB1, GB2)[i % 3]


def ldgsts_slice_items(i: int, cmt: str = "", advance: bool = False):
    b = base_pair(i)
    o = []
    if advance:
        o.append(it(f"IMAD.WIDE.U32 R{b}, R{ADV}, 0x1, R{b}",
                    dsts=(b, b + 1), srcs=(b, b + 1, ADV),
                    cmt=f"advance base mod3={i % 3} by 3 slices"))
    o.append(it(f"LDGSTS.E.BYPASS.128 [R{GDST}+{slot_of(i) * SLOT_B:#x}], desc[UR6][R{b}.64]",
                srcs=(b, b + 1), kind="mem", wb=str(ring_bar(i)), minst=1,
                cmt=f"stage slice {i} -> slot {slot_of(i)} (L2EF UR6, W{ring_bar(i)}){cmt}"))
    return o


def aldg_items(i: int):
    return [it(f"LDS.128 R{AFRAG}, [R{ABASE}+{(i & 1) * 512:#x}]",
               kind="mem", wait="01", wb="0", minst=1,
               cmt=f"A-frag slice {i}: region {i & 1}")]


def apieces_items(i: int):
    reg = (i & 1) * 512
    if M == 16:
        return [
            it(f"LDGSTS.E.64 [R{ABASE}+{reg:#x}], desc[UR4][R{PBASE}.64+{i * 64:#x}]",
               srcs=(PBASE, PBASE + 1), kind="mem", wb="1", minst=1),
            it(f"LDGSTS.E.64 [R{ABASE}+{reg + 8:#x}], desc[UR4][R{PBASE}.64+{i * 64 + 32:#x}]",
               srcs=(PBASE, PBASE + 1), kind="mem", wb="0", minst=1),
        ]
    return [
        it(f"LDGSTS.E [R{ABASE}+{reg:#x}], desc[UR4][R{PBASE}.64+{i * 32:#x}]",
           srcs=(PBASE, PBASE + 1), kind="mem", wb="1", minst=1),
        it(f"LDGSTS.E [R{ABASE}+{reg + 8:#x}], desc[UR4][R{PBASE}.64+{i * 32 + 16:#x}]",
           srcs=(PBASE, PBASE + 1), kind="mem", wb="0", minst=1),
    ]


def lds_pair_items(j: int):
    i, t = divmod(j, WNT)
    off = slot_of(i) * SLOT_B + t * TWORDS * 4
    w = str(ring_bar(i)) if t == 0 else ""
    return [
        it(f"LDS R{WB_}, [R{LDSB_B}+{off:#x}]", kind="mem", wait=w, wb="4", minst=1),
        it(f"LDS R{WA_}, [R{LDSA_B}+{off:#x}]", kind="mem", wb="5", minst=1),
    ]


def lds_extra_items(j: int):
    i, t = divmod(j, WNT)
    off = slot_of(i) * SLOT_B + t * TWORDS * 4
    return [it(f"LDS R{WC_}, [R{LDSC_B}+{off:#x}]", kind="mem", wait="4", wb="4", minst=1)]


def funnel_items(j: int):
    if BITS == 5:
        # 3-funnel exact K=5:
        #   F3  = (b:c) >> sh      -> w7(+0), w6(+5), w5(+10), w4(+15)
        #   MID = (a:b) >> sh
        #   F2  = (mid:f3) >> 20   -> w3(+0), w2(+5), w1(+10), w0(+15)
        return [
            it(f"SHF.R.U64 R{F3}, R{WC_}, R{SH_REG}, R{WB_}", dsts=(F3,),
               srcs=(WC_, WB_, SH_REG), kind="int8", wait="45", cmt="f_lo = (b:c)>>sh -> w7..w4"),
            it(f"SHF.R.U64 R{MID_R}, R{WB_}, R{SH_REG}, R{WA_}", dsts=(MID_R,),
               srcs=(WB_, WA_, SH_REG), kind="int8", cmt="mid = (a:b)>>sh"),
            it(f"SHF.R.U64 R{F2}, R{F3}, 0x14, R{MID_R}", dsts=(F2,),
               srcs=(F3, MID_R), kind="int8", cmt="f_hi = (mid:f_lo)>>20 -> w3..w0"),
        ]
    # 4-funnel exact K=6:
    #   F3  = (b:c) >> sh      -> w7(+0), w6(+6), w5(+12)
    #   MID = (a:b) >> sh
    #   F1  = (a:b) >> (sh+4)  -> w1(+0), w0(+6)
    #   F2  = (mid:f3) >> 18   -> w4(+0), w3(+6), w2(+12)
    return [
        it(f"SHF.R.U64 R{F3}, R{WC_}, R{SH_REG}, R{WB_}", dsts=(F3,),
           srcs=(WC_, WB_, SH_REG), kind="int8", wait="45", cmt="f3 = (b:c)>>sh -> w7,w6,w5"),
        it(f"SHF.R.U64 R{MID_R}, R{WB_}, R{SH_REG}, R{WA_}", dsts=(MID_R,),
           srcs=(WB_, WA_, SH_REG), kind="int8", cmt="mid = (a:b)>>sh"),
        it(f"SHF.R.U64 R{F1}, R{WB_}, R{SH4_REG}, R{WA_}", dsts=(F1,),
           srcs=(WB_, WA_, SH4_REG), kind="int8", cmt="f1 = (a:b)>>(sh+4) -> w1,w0"),
        it(f"SHF.R.U64 R{F2}, R{F3}, 0x12, R{MID_R}", dsts=(F2,),
           srcs=(F3, MID_R), kind="int8", cmt="f2 = (mid:f3)>>18 -> w4,w3,w2"),
    ]


def ext_wave_items(wave: int):
    if BITS == 5:
        plan = (
            ((F3, 0, "w7"), (F3, 5, "w6"), (F3, 10, "w5"), (F3, 15, "w4")),
            ((F2, 0, "w3"), (F2, 5, "w2"), (F2, 10, "w1"), (F2, 15, "w0")),
        )[wave]
    else:
        plan = (
            ((F3, 0, "w7"), (F3, 6, "w6"), (F3, 12, "w5"), (F2, 0, "w4")),
            ((F2, 6, "w3"), (F2, 12, "w2"), (F1, 0, "w1"), (F1, 6, "w0")),
        )[wave]
    regs = (W0_, W1_, W2_, W3_)
    o = []
    for r, (f, sh, nm) in zip(regs, plan):
        if sh:
            o.append(it(f"SHF.R.U32.HI R{r}, RZ, {sh:#x}, R{f}", dsts=(r,), srcs=(f,)))
    for r, (f, sh, nm) in zip(regs, plan):
        src = r if sh else f
        o.append(it(f"SGXT.U32 R{r}, R{src}, 0x10", dsts=(r,), srcs=(src,), cmt=nm))
    return o


def dec_wave_items():
    regs = (W0_, W1_, W2_, W3_)
    o = [it(f"IMAD R{r}, R{r}, {MUL1:#x}, RZ", dsts=(r,), srcs=(r,)) for r in regs]
    o += [it(f"IDP.4A.U8.U8 R{r}, R{r}, R{ONES}, R{BIAS}", dsts=(r,), srcs=(r, ONES, BIAS)) for r in regs]
    return o


def pair_wave_items(wave: int):
    quads = (
        ((W1_, W0_, HD2 + 1), (W3_, W2_, HD2)),
        ((W1_, W0_, HD1 + 1), (W3_, W2_, HD1)),
    )[wave]
    o = [it(f"PRMT R{hd}, R{ev}, 0x5410, R{od}", dsts=(hd,), srcs=(ev, od)) for ev, od, hd in quads]
    o += [it(f"HFMA2 R{hd}, R{hd}, R{KINV}, R{KBIAS}", dsts=(hd,), srcs=(hd, KINV, KBIAS), kind="hadd")
          for _, _, hd in quads]
    return o


def stage_c_items(j: int):
    t = j % WNT
    fw = "0" if t == 0 else ""
    hsi = int(HS, 10)
    return [
        it(f"HMMA.16816.F32 R{ch(t, 1)}, R{AFRAG}, R{HD2}, R{ch(t, 1)}",
           dsts=tuple(range(ch(t, 1), ch(t, 1) + 4)),
           srcs=(HD2, HD2 + 1) + tuple(range(ch(t, 1), ch(t, 1) + 4)),
           kind="hmma", wait=fw, minst=hsi),
        it(f"HMMA.16816.F32 R{ch(t, 0)}, R{AFRAG}, R{HD1}, R{ch(t, 0)}",
           dsts=tuple(range(ch(t, 0), ch(t, 0) + 4)),
           srcs=(HD1, HD1 + 1) + tuple(range(ch(t, 0), ch(t, 0) + 4)),
           kind="hmma", minst=hsi),
    ]


# ---------------- emit kernel ----------------
E(f"// {ENTRY} — SM120 pure-SASS L2::evict_first EXL3 MUL1 K={BITS} dense canon (Apache-2.0)")
E(f"// M={M}, K={KDIM}, WK={WK} ({THREADS}t), CHUNK={CHUNK}, NDATA={NDATA}/32, smem={SMEM} B, .regcount 64")
E(f".entry {ENTRY}")
E("    .reg R0-R63")
E("    .regcount 64")
E("    .bar B0-B0")
E("    .param u64 d_desc")
E(f"    .shared .align 16 smem[{SMEM}]")
E()
if HOIST_UR:
    I("S2R R7, SR_TID.X", wb=5, st=1)
    I("S2UR UR10, SR_CTAID.X", wb=0, st=1)
    I("LDCU.64 UR4, c[0x0][0x358]", wb=1, st=1)
    I("LDCU.64 UR8, c[0x0][0x380]", wb=1, st=2)
    I("UMOV UR6, URZ", st=1)
    I("UMOV UR7, 0x12f00000", st=4)
    I("SHF.R.U32.HI R5, RZ, 0x5, R7", wait="5", st=1)
    I("LOP3.LUT R9, R7, 0x1f, RZ, 0xc0, !PT", st=1)
    I("UIMAD.WIDE.U32 UR12, UR10, 0x20, UR8", wait="01", st=6)
    I("MOV.64 R12, UR12", st=6)
    I("LDG.E.128 R32, desc[UR4][R12.64+0x0]", wb=2, st=1)
    I("LDG.E.128 R36, desc[UR4][R12.64+0x10]", wb=3, st=1)
else:
    I("LDCU.64 UR4, c[0x0][0x358]", wb=4, st=1)
    I("UMOV UR6, URZ", st=1)
    I("UMOV UR7, 0x12f00000", st=6)
    I("S2R R7, SR_TID.X", wb=5, st=1)
    I("S2R R0, SR_CTAID.X", wb=0, st=1)
    I("LDC.64 R12, c[0x0][0x380]", wb=1, st=1)
    I("SHF.R.U32.HI R5, RZ, 0x5, R7", wait="5", st=6)
    I("LOP3.LUT R9, R7, 0x1f, RZ, 0xc0, !PT", st=6)
    I("SHF.L.U32 R1, R0, 0x5, RZ", wait="0", st=6)
    I("IMAD.WIDE.U32 R12, R1, 0x1, R12", wait="1", st=6)
    I("LDG.E.128 R32, desc[UR4][R12.64+0x0]", wait="4", wb=2, st=1)
    I("LDG.E.128 R36, desc[UR4][R12.64+0x10]", wb=3, st=1)

# Per-lane K=5 / K=6 constants
idx0_bias = 1255 if BITS == 5 else 1519
I(f"IMAD R10, R9, {TWORDS:#x}, RZ", st=6, cmt=f"{TWORDS}*lane")
I(f"ISETP.LT.AND P4, PT, R9, {NDATA:#x}, PT", st=6, cmt=f"P4: lane<{NDATA}")
I(f"IADD3 R10, PT, PT, R10, {idx0_bias:#x}, RZ", st=6, cmt=f"{TWORDS}*lane + {idx0_bias}")
I("SHF.R.U32.HI R11, RZ, 0x5, R10", st=6, cmt="i0")
I(f"ISETP.GE.AND P3, PT, R11, {TWORDS:#x}, PT", st=6, cmt=f"i0 >= {TWORDS}?")
if BITS == 5:
    # sh = ((~lane) & 3) << 3 in {24, 16, 8, 0}; (~a) & b = ~0xF0 & 0xCC = 0x0c
    I("LOP3.LUT R1, R9, 0x3, RZ, 0x0c, !PT", st=6, cmt="(~lane) & 3")
    I(f"SHF.L.U32 R{SH_REG}, R1, 0x3, RZ", st=6, cmt="sh = ((~lane)&3)<<3")
else:
    # sh = ((~lane) & 1) << 4 in {16, 0}; sh+4 in {20, 4}
    I("LOP3.LUT R1, R9, 0x1, RZ, 0x0c, !PT", st=6, cmt="(~lane) & 1")
    I(f"SHF.L.U32 R{SH_REG}, R1, 0x4, RZ", st=6, cmt="sh = ((~lane)&1)<<4")
    I(f"IADD3 R{SH4_REG}, PT, PT, R{SH_REG}, 0x4, RZ", st=6, cmt="sh + 4")
I(f"@P3 IADD3 R11, PT, PT, R11, {-TWORDS:#x}, RZ", st=6, cmt=f"idx0 = i0 mod {TWORDS}")
I(f"ISETP.EQ.AND P2, PT, R11, {TWORDS - 1:#x}, PT", st=8, cmt=f"idx0 == {TWORDS - 1}? (lane 0 only)")
I("IADD3 R2, PT, PT, R11, 0x1, RZ", st=6, cmt="idx1 = idx0 + 1")
I(f"IADD3 R{LDSC_B}, PT, PT, R11, 0x2, RZ", st=6, cmt="idx2 = idx0 + 2")
I("@P2 MOV R2, RZ", st=6, cmt="lane 0: idx1 = 0")
I(f"@P2 MOV R{LDSC_B}, 0x1", st=6, cmt="lane 0: idx2 = 1")

# Global weight slice bases
I(f"IMAD R0, R5, {CHUNK:#x}, RZ", st=6)
I("IMAD R0, R0, R38, RZ", wait="3", st=6)
I("SHF.L.U32 R1, R9, 0x4, RZ", st=6)
I(f"@!P4 IADD3 R1, PT, PT, R1, {-DUPW * 4:#x}, RZ", st=6, cmt=f"lanes {NDATA}..31 dup in-bounds")
I("IADD3 R0, PT, PT, R0, R1, RZ", st=6)
I("IADD3 R1, PT, PT, R0, R38, RZ", st=6)
I("SHF.L.U32 R15, R38, 0x1, RZ", st=6)
I("IADD3 R15, PT, PT, R0, R15, RZ", st=6)
I(f"IMAD.WIDE.U32 R{GB1}, R1, 0x1, R32", wait="2", st=6)
I(f"IMAD.WIDE.U32 R{GB2}, R15, 0x1, R32", st=6)
I(f"IMAD.WIDE.U32 R{GB}, R0, 0x1, R32", st=6)
I(f"IMAD R{ADV}, R38, 0x3, RZ", st=6)

# SMEM ring bases
I(f"IMAD R0, R5, {WSTRIDE:#x}, RZ", st=6)
I(f"IADD3 R0, PT, PT, R0, {RING_OFF:#x}, RZ", st=6)
I(f"SHF.L.U32 R{LDSA_B}, R11, 0x2, RZ", st=6)
I(f"IADD3 R{LDSA_B}, PT, PT, R{LDSA_B}, R0, RZ", st=6)
I(f"SHF.L.U32 R{LDSB_B}, R2, 0x2, RZ", st=6)
I(f"IADD3 R{LDSB_B}, PT, PT, R{LDSB_B}, R0, RZ", st=6)
I(f"SHF.L.U32 R{LDSC_B}, R{LDSC_B}, 0x2, RZ", st=6)
I(f"IADD3 R{LDSC_B}, PT, PT, R{LDSC_B}, R0, RZ", st=6)
I(f"SHF.L.U32 R{GDST}, R9, 0x4, RZ", st=6)
I(f"IADD3 R{GDST}, PT, PT, R{GDST}, R0, RZ", st=6)

# Global A address
I("SHF.R.U32.HI R18, RZ, 0x2, R9", st=6)
I("LOP3.LUT R16, R9, 0x3, RZ, 0xc0, !PT", st=6)
if M == 8:
    I(f"IMAD R17, R18, {KDIM * 2:#x}, RZ", st=6)
    I(f"IMAD R17, R5, {CHUNK * 32:#x}, R17", st=6)
    I("IMAD R17, R16, 0x4, R17", st=6)
else:
    I(f"IMAD R17, R18, {KDIM * 4:#x}, RZ", st=6)
    I(f"IMAD R17, R5, {CHUNK * 64:#x}, R17", st=6)
    I("IMAD R17, R16, 0x8, R17", st=6)
I(f"IMAD.WIDE.U32 R{PBASE}, R17, 0x1, R34", st=6)

_pre_slices = [ldgsts_slice_items(s, cmt=" PRELOAD") for s in range(RING_DEPTH)]
emit([x for sub in _pre_slices for x in sub])

if M == 8:
    for r in (52, 53, 54, 55):
        I(f"MOV R{r}, RZ", st=2)
I(f"IMAD R{ABASE}, R5, {APAD_W:#x}, RZ", st=6)
I(f"IMAD R{ABASE}, R18, 0x40, R{ABASE}", st=6)
I(f"IMAD R{ABASE}, R16, 0x10, R{ABASE}", st=6)
I(f"IADD3 R{ABASE}, PT, PT, R{ABASE}, {A_OFF:#x}, RZ", st=6)
if M == 8:
    I(f"STS.128 [R{ABASE}+0x0], R52", rb=3, st=1)
    I(f"STS.128 [R{ABASE}+0x200], R52", rb=3, st=1)
    I("MOV R17, RZ", wait="3", st=2)
    I(f"LDS R52, [R{ABASE}+0x0]", wb=1, st=1)
    I(f"LDS R54, [R{ABASE}+0x200]", wait="1", wb=1, st=1)
    I("MOV R17, RZ", wait="1", st=2)
emit(apieces_items(0))

I(f"MOV R{ONES}, 0x01010101", st=2)
I(f"MOV R{BIAS}, 0x6400", st=2)
I(f"MOV R{KINV}, 0x1eee1eee", st=2)
I(f"MOV R{KBIAS}, 0xc931c931", st=2)
if HOIST_UR:
    I("R2UR UR14, R36", st=1)
    I("R2UR UR15, R37", st=1)
    I("R2UR UR16, R39", st=1)
for r in range(ACC0, ACC0 + _NACC):
    I(f"MOV R{r}, RZ", st=1)
E()

_loop0 = _cyc[0]
emit(lds_pair_items(0) + lds_extra_items(0))
E()

for j in range(NT):
    i, t = divmod(j, WNT)
    ald = aldg_items(i) if t == 0 else []
    nxt = lds_pair_items(j + 1) if j + 1 < NT else []
    pre = (ldgsts_slice_items(i + RING_DEPTH, advance=(i + RING_DEPTH >= 3))
           if (t == WNT - 1 and i + RING_DEPTH < CHUNK) else [])
    apc = apieces_items(i + 1) if (t == 0 and i + 1 < CHUNK) else []
    nxt2 = lds_extra_items(j + 1) if j + 1 < NT else []
    emit(ald + funnel_items(j) + nxt + pre +
         ext_wave_items(0) + nxt2 + dec_wave_items() + pair_wave_items(0) +
         ext_wave_items(1) + dec_wave_items() + pair_wave_items(1) +
         stage_c_items(j) + apc)

I("S2R R20, SR_TID.X", wb=1, st=1)
I("SHF.R.U32.HI R21, RZ, 0x5, R20", wait="1", st=6)
I("LOP3.LUT R0, R20, 0x3, RZ, 0xc0, !PT", st=6)
I(f"IMAD R2, R21, {M_RED * COLS * 4:#x}, RZ", st=6)
I("LOP3.LUT R3, R20, 0x1f, RZ, 0xc0, !PT", st=6)
I("SHF.R.U32.HI R3, RZ, 0x2, R3", st=6)
I(f"IMAD R2, R3, {COLS * 4:#x}, R2", st=6)
I("SHF.L.U32 R3, R0, 0x3, RZ", st=6)
I("IADD3 R2, PT, PT, R2, R3, RZ", st=6)
for t in range(WNT):
    for f in range(2):
        I(f"STS.64 [R2+{(t * 16 + f * 8) * 4:#x}], R{ch(t, f)}", rb=3, st=4)
if M == 16:
    for t in range(WNT):
        for f in range(2):
            I(f"STS.64 [R2+{A_OFF + (t * 16 + f * 8) * 4:#x}], R{ch(t, f) + 2}", rb=3, st=4)
_NWR = (M_RED * COLS + 31) // 32
I(f"ISETP.GT.AND P3, PT, R21, {_NWR - 1:#x}, PT", st=6)
I("MOV R0, RZ", wait="3", st=2)
I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6)
I("@P3 EXIT", st=5)

I(f"ISETP.LT.AND P1, PT, R20, {M_RED * COLS:#x}, PT", st=8)
I("SHF.L.U32 R23, R20, 0x2, RZ", st=6)
I("MOV R22, RZ", st=6)
for w in range(WK):
    I(f"@P1 LDS R24, [R23+{w * M_RED * COLS * 4:#x}]", wb=0, st=2)
    I("@P1 FADD R22, R22, R24", wait="0", st=4)

if HOIST_UR:
    I("MOV.64 R16, UR14", st=1)
    I("MOV R19, UR16", st=1)
    I("SHF.R.U32.HI R21, RZ, 0x5, R20", st=6)
    I("LOP3.LUT R25, R20, 0x1f, RZ, 0xc0, !PT", st=6)
    I("SHF.L.U32 R25, R25, 0x1, RZ", st=6)
    I("IMAD R0, R21, R19, R25", st=6)
else:
    I("S2R R18, SR_CTAID.X", wb=5, st=1)
    I("LDC.64 R12, c[0x0][0x380]", wb=4, st=1)
    I("SHF.L.U32 R18, R18, 0x5, RZ", wait="5", st=6)
    I("IMAD.WIDE.U32 R12, R18, 0x1, R12", wait="4", st=6)
    I("LDG.E.128 R16, desc[UR4][R12.64+0x10]", wb=4, st=1)
    I("SHF.R.U32.HI R21, RZ, 0x5, R20", st=6)
    I("LOP3.LUT R25, R20, 0x1f, RZ, 0xc0, !PT", st=6)
    I("SHF.L.U32 R25, R25, 0x1, RZ", st=6)
    I("IMAD R0, R21, R19, R25", wait="4", st=6)
I("IMAD.WIDE.U32 R16, R0, 0x1, R16", st=6)
I("F2F.F16.F32 R22, R22", wb=4, st=6)
I("@P1 STG.E.U16 desc[UR4][R16.64], R22", wait="4", rb=3, st=1)
I("MOV R0, RZ", wait="3", st=2)
if M == 16:
    I("MOV R22, RZ", st=6)
    for w in range(WK):
        I(f"@P1 LDS R24, [R23+{A_OFF + w * M_RED * COLS * 4:#x}]", wb=0, st=2)
        I("@P1 FADD R22, R22, R24", wait="0", st=(6 if w == WK - 1 else 4))
    I("SHF.L.U32 R0, R19, 0x3, RZ", st=6)
    I("IMAD.WIDE.U32 R16, R0, 0x1, R16", st=6)
    I("F2F.F16.F32 R22, R22", wb=4, st=6)
    I("@P1 STG.E.U16 desc[UR4][R16.64], R22", wait="4", rb=3, st=1)
    I("MOV R0, RZ", wait="3", st=2)
I("EXIT", st=5)
I("BRA 0x0", st=5)
E(".endentry")

instr = [s.strip() for s in L if s.strip() and not s.strip().startswith(("//", "."))]
bad = [s for s in instr if not re.match(r"^(?:\w+:\s+)?\[B", s)]
assert not bad, f"unfrozen instructions ({len(bad)}): {bad[:3]}"
for s in instr:
    m = re.match(r"(?:\w+:\s+)?\[[^]]*\]\s+(?:@!?P\d\s+)?(\w[\w.]*)\s+(?:PT,\s*)?R(\d+)", s)
    if m and m.group(1) not in ("EXIT", "BRA", "BAR.SYNC.DEFER_BLOCKING", "STS.64", "STS.128",
                                "STG.E.U16", "LDGSTS.E.64", "LDGSTS.E", "LDGSTS.E.BYPASS.128"):
        assert int(m.group(2)) < 60, f"write to R>=60: {s}"

path = sys.argv[1] if len(sys.argv) > 1 else f"/tmp/pups_sass/{ENTRY}.sass"
open(path, "w").write("\n".join(L) + "\n")
print(f"wrote {path} ({len(instr)} instr, K={BITS} L2EF, M={M}, KDIM={KDIM}, WK={WK}, NDATA={NDATA}/32, "
      f"smem={SMEM}, {(_cyc[0] - _loop0) / NT:.1f} cyc/tile)")
