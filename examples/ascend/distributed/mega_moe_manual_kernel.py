"""Fully manual MegaMoE kernel (prefill FP8 x packed FP4).

This module intentionally contains only :func:`build_kernel`.  The host entry
point in ``mega_moe.py`` can lazy-import it without changing its argument list.
Compile the returned PrimFunc with ``tl.enable_auto_schedule=False``.

Supported configuration: prefill, BF16 output, no shared experts, no RMSNorm,
stage=7, packed FP4 weights, and the default two-AIV launch.  L1A/L1B and
their scale storage use three slots; L0A/L0B and their scales use two.  AIV0
uses eight packed and two expanded UB slots; no buffer-version annotation
participates in correctness.

Manual event protocol (the ID in parentheses is the AIC view of the AIV1 bank):

* AIC initially posts three L1B_FREE events (3/8/13).  For each weight K tile's
  slot, AIV0 waits for FREE, expands GM->UB->L1B, posts L1B_READY(2/7/12), and
  AIC waits for READY before its L1B reads.  AIC posts that slot's FREE after
  the last consumer.  AIV0 drains all three final FREE events after both
  schedulers finish.
* AIV1 initially posts EP(5), i.e. AIC event 21.  Every Linear1/Linear2 tile
  starts with AIC acquiring EP.  Linear1 then has one PIPE_FIX ready/release
  epoch per L0C->AIV1-UB slab (additional slabs acquire EP before Fixpipe);
  AIV1 completes that slab's SwiGLU/quant before returning EP.  Linear2 has one
  epoch per tile: AIC posts EP after direct L0C->GM Fixpipe completion and AIV1
  publishes L2 progress before returning EP.  AIC drains the final EP credit
  after both schedulers finish.
* Counts retain barrier0.  Block 0 alone writes Grouped/Total and one GM
  metadata-ready word.  AIV1 publishes metadata to AIC (event 22); AIC relays
  it to AIV0 (event 6).  The relay is required by the hardware's per-AIV event
  banks: an AIV waits in its own bank and cannot directly wait in its peer's.
* Every dispatch producer posts its own flag.  AIV1 polls only the producers
  intersecting the current Linear1 M tile and then posts INPUT(4), AIC event
  20.  Linear2 similarly polls all Linear1 N tiles of the current M tile.
  AIC never executes a communication DSL wait.
* Before combine, AIV1 performs the delayed all-producer metadata join for
  Meta/RowOf.  This join is after the local Linear2 scheduler and therefore
  cannot hold up Linear1/Linear2 AIC startup.  Combine notifications are
  drained before reduce.  The existing reads_done protocol is unchanged.

The implementation favors conservative synchronization while the per-block pipeline
is tuned. Device correctness results and performance experiments are recorded in
``tmp/MANUAL_SCHEDULE_NOTES.md``.
"""

import os

from tilelang.ascend.language.comm import resolve_wait_timeout

__all__ = ["build_kernel"]

BLOCK_N = 256
_TRACE_SLOTS = 64
# Same normalization as the automatic kernel, so ``MEGA_WAIT_TIMEOUT=0`` means
# the same thing on the CommRW and UB_MEM paths.
_WAIT_TIMEOUT = resolve_wait_timeout(os.environ.get("MEGA_WAIT_TIMEOUT", "0"))
_TWO_AIV = os.environ.get("MEGA_TWO_AIV", "1") != "0"
_W4_ROWS = int(os.environ.get("MEGA_W4_ROWS", "256"))
_W4_KG = int(os.environ.get("MEGA_W4_KG", "1"))
_SILU_ROWS = int(os.environ.get("MEGA_SILU_ROWS", "32"))
_EP_ROWS = int(os.environ.get("MEGA_EP_ROWS", "128"))


class _Config:
    block_m = 256
    block_n = BLOCK_N
    block_k = 256
    mad_m = int(os.environ.get("MEGA_MAD_M", "128"))
    mad_n = BLOCK_N
    mad_k = 128


# Cross-core flag slots.  AIV code uses its local 0..15 ID.  AIC addresses
# AIV0 as id and AIV1 as 16+id.
_EV_W4_READY = 2
_EV_W4_FREE = 3
_EV_INPUT = 4
_EV_EP = 5
_EV_METADATA = 6
_EV_W4_READY_1 = 7
_EV_W4_FREE_1 = 8
_EV_W4_READY_2 = 12
_EV_W4_FREE_2 = 13
_AIC_INPUT = 16 + _EV_INPUT
_AIC_EP = 16 + _EV_EP
_AIC_METADATA = 16 + _EV_METADATA


def build_kernel(
    buf,
    *,
    out_dtype: str = "bfloat16",
    with_shared: bool = False,
    with_rms: bool = False,
    stage: int = 7,
    trace: bool = False,
    w4: bool = True,
):
    """Build the fully manual PrimFunc with the automatic kernel's ABI.

    Unsupported modes fail eagerly so the caller can fall back to its automatic
    implementation.  In particular this is not a decode, one-AIV, FP8-weight,
    shared-expert, RMSNorm, FP32-output, or partial-stage implementation.
    """
    if out_dtype != "bfloat16":
        raise ValueError(f"manual MegaMoE supports only BF16 output, got {out_dtype!r}")
    if with_shared or getattr(buf, "num_shared_experts", 0):
        raise ValueError("manual MegaMoE does not support shared experts")
    if with_rms:
        raise ValueError("manual MegaMoE does not support RMSNorm")
    if stage != 7:
        raise ValueError(f"manual MegaMoE supports only stage=7 (full prefill), got {stage}")
    if not w4:
        raise ValueError("manual MegaMoE supports only packed FP4 weights (w4=True)")
    if not _TWO_AIV:
        raise ValueError("manual MegaMoE requires the default two-AIV configuration (MEGA_TWO_AIV=1)")

    import tilelang.ascend.language as T
    from tilelang.layout import make_ascend_compact_nz_layout

    cfg = _Config()
    world, rank, blocks = buf.world_size, buf.rank, buf._num_blocks
    peers = [p for p in range(world) if p != rank]
    h, i = buf.hidden, buf.intermediate_hidden
    e, t, k = buf.num_local_experts, buf.num_max_tokens_per_rank, buf.num_topk
    h64, i64 = h // 64, i // 64
    e0 = rank * e
    cap = buf.capacity
    rows = getattr(buf, "_token_rows", -(-t // blocks))
    fl = buf._flags_layout
    bm, bn, bk, mm, mn, mk = cfg.block_m, cfg.block_n, cfg.block_k, cfg.mad_m, cfg.mad_n, cfg.mad_k
    if h % bk or i % bk or (2 * i) % bn or h % bn:
        raise ValueError("manual MegaMoE requires hidden/intermediate dimensions divisible by 256")
    if bm % mm or mm % _SILU_ROWS:
        raise ValueError(f"MAD_M={mm} must divide {bm} and be a multiple of {_SILU_ROWS}")
    if mm % _EP_ROWS or _EP_ROWS % _SILU_ROWS or _EP_ROWS % 32:
        raise ValueError(f"MEGA_EP_ROWS ({_EP_ROWS}) must divide {mm} and be a multiple of {_SILU_ROWS} / 32")
    if bn != 256 or bk != 256 or bn != _W4_ROWS or (bk // 32) % _W4_KG:
        raise ValueError(
            "manual MegaMoE needs 256x256 weight tiles, MEGA_W4_ROWS=256, "
            f"and MEGA_W4_KG dividing 8; got {bn}x{bk}, rows={_W4_ROWS}, kg={_W4_KG}"
        )
    if not hasattr(fl, "progress"):
        raise ValueError("manual MegaMoE requires the extended Flags layout with fl.progress")

    pairs = bk // 64
    l1_nblocks = 2 * i // bn
    l2_nblocks = h // bn
    l1_progress = fl.progress
    l2_progress = l1_progress + (cap // bm) * l1_nblocks
    progress_end = l2_progress + (cap // bm) * l2_nblocks
    if fl.numel < progress_end:
        raise ValueError(f"Flags has {fl.numel} words but manual progress requires {progress_end}")

    # Former barrier words are now independent producer/metadata flags.  Only
    # barrier0 remains a logical grid join.
    producer_base = fl.barrier + blocks
    metadata_flag = fl.barrier + 4 * blocks

    # Same reduction tile choice as the automatic BF16/no-shared path.
    ch = 512
    while h % (2 * ch) == 0 and k * 2 * ch * 2 <= 32768:
        ch *= 2
    if h % ch:
        ch = h

    n_waits = [0]

    def nwait():
        n_waits[0] += 1
        return n_waits[0] - 1

    @T.macro
    def wait(Flags, Trace, tr_ub, bx, n, idx, expected, data):
        """A communication wait, emitted exclusively in the AIV1 role."""
        T.wait(idx, expected, data=data, timeout_cycles=_WAIT_TIMEOUT)
        if trace:
            value = T.alloc_var("int32", init=0)
            value = T.min(Trace[bx, n], T.Cast("int32", Flags[idx]))
            tr_ub[n] = value
            tr_ub[_TRACE_SLOTS + n] = idx + 1
            Trace[bx, n] = tr_ub[n]
            Trace[bx, _TRACE_SLOTS + n] = tr_ub[_TRACE_SLOTS + n]

    @T.macro
    def counts_barrier(Flags, Trace, tr_ub, bx, seq, seq_ub, Counts):
        """The sole remaining whole-grid logical join: Counts/barrier0."""
        wait(Flags, Trace, tr_ub, bx, nwait(), fl.barrier + bx, seq - 1, [Counts, Flags])
        Flags[fl.barrier + bx] = seq_ub[0]
        for q in T.serial(blocks):
            wait(Flags, Trace, tr_ub, bx, nwait(), fl.barrier + q, seq, [Counts])

    @T.macro
    def expand_fp4(ub_fp4, ub_fp8, num_bytes: int, packed_slot, expanded_slot):
        """Packed E2M1 to FP8/64 in the exact automatic-kernel bit recipe."""
        with T.SimdVF():
            mask_b8 = T.simd.pset(8)
            shift_left = T.reinterpret(T.simd.vdup(T.uint16(4), "uint16"), "int8x256")
            shift_right = T.simd.vdup(T.int8(2), "int8")
            fp8_mask = T.simd.vdup(T.int8(-100), "int8")
            src = T.view(ub_fp4, (8 * bn * 16 * _W4_KG,), dtype="int8")
            dst = T.view(ub_fp8, (2 * bn * 32 * _W4_KG,), dtype="int8")
            src_base = packed_slot * (bn * 16 * _W4_KG)
            dst_base = expanded_slot * (bn * 32 * _W4_KG)
            for v in T.serial(num_bytes // 256):
                raw = T.simd.vld(src[src_base + v * 256])
                lo_dup, hi_dup = T.simd.vintlv(raw, raw)
                lo_v = T.simd.vshl(lo_dup, shift_left, mask_b8)
                lo_v = T.simd.vshr(lo_v, shift_right, mask_b8)
                lo_v = T.simd.vand(lo_v, fp8_mask, mask_b8)
                T.simd.vsts(dst[dst_base + v * 512], lo_v, mask_b8, dist="NORM_B8")
                hi_v = T.simd.vshl(hi_dup, shift_left, mask_b8)
                hi_v = T.simd.vshr(hi_v, shift_right, mask_b8)
                hi_v = T.simd.vand(hi_v, fp8_mask, mask_b8)
                T.simd.vsts(dst[dst_base + v * 512 + 256], hi_v, mask_b8, dist="NORM_B8")

    @T.macro
    def expand_weight(W, g, n_idx, k_block_idx, l1b, ub_fp4, ub_fp8):
        """AIV0 producer epoch with eight packed and two expanded UB slots."""
        for part in T.serial(bk // 32 // _W4_KG):
            for rpart in T.serial(bn // _W4_ROWS):
                epoch = part * (bn // _W4_ROWS) + rpart
                packed_slot = epoch & 7
                expanded_slot = epoch & 1
                r0 = rpart * _W4_ROWS
                base = part * (_W4_KG * bn * 16) + r0 * 16
                num_bytes = _W4_ROWS * 16 * _W4_KG
                T.ascend_wait_flag("V_MTE2", packed_slot)
                T.copy(
                    W[g, n_idx // bn, k_block_idx, base : base + num_bytes],
                    ub_fp4[packed_slot, 0:num_bytes],
                )
                T.ascend_set_flag("MTE2_V", packed_slot)
                T.ascend_wait_flag("MTE3_V", expanded_slot)
                T.ascend_wait_flag("MTE2_V", packed_slot)
                expand_fp4(ub_fp4, ub_fp8, num_bytes, packed_slot, expanded_slot)
                T.ascend_set_flag("V_MTE3", expanded_slot)
                T.ascend_set_flag("V_MTE2", packed_slot)
                T.ascend_wait_flag("V_MTE3", expanded_slot)
                T.copy(
                    ub_fp8[expanded_slot * bn : expanded_slot * bn + _W4_ROWS, 0 : _W4_KG * 32],
                    l1b[k_block_idx % 3, r0 : r0 + _W4_ROWS, part * (_W4_KG * 32) : (part + 1) * (_W4_KG * 32)],
                )
                T.ascend_set_flag("MTE3_V", expanded_slot)

    @T.macro
    def compute_k_block(l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, k_block_idx, num_k_blocks, actual_m, actual_n):
        """Two-slot L0A/L0B block-scaled MAD, accumulating in one L0C."""
        for m_tile in T.Unroll(bm // mm, explicit=True):
            m_mad = m_tile * mm
            if m_mad < actual_m:
                eff_m = T.min(actual_m - m_mad, mm)
                load_m = (eff_m + 31) // 32 * 32
                for k_tile in T.serial(bk // mk):
                    slot = k_tile & 1
                    kslot = k_block_idx % 3
                    k_idx = k_tile * mk
                    sf_start = k_idx // 64
                    is_first = k_block_idx == 0 and k_idx == 0
                    is_last = k_block_idx + 1 >= num_k_blocks and k_idx + mk >= bk
                    T.ascend_wait_flag("M_MTE1", slot)
                    T.copy(l1a[kslot, m_mad : m_mad + load_m, k_idx : k_idx + mk], l0a[slot, 0:load_m, 0:mk])
                    T.copy(l1b[kslot, 0:actual_n, k_idx : k_idx + mk], l0b[slot, 0:actual_n, 0:mk])
                    T.copy(l1_sfa[kslot, m_mad : m_mad + load_m, sf_start : sf_start + mk // 64], l0_sfa[slot, 0:load_m, 0 : mk // 64])
                    T.copy(l1_sfb[kslot, 0:actual_n, sf_start : sf_start + mk // 64], l0_sfb[slot, 0:actual_n, 0 : mk // 64])
                    T.ascend_set_flag("MTE1_M", slot)
                    T.ascend_wait_flag("MTE1_M", slot)
                    T.gemm_blockscaled(
                        l0a[slot, 0:load_m, 0:mk],
                        l0b[slot, 0:actual_n, 0:mk],
                        l0c[m_tile, 0, 0:load_m, 0:actual_n],
                        transpose_B=True,
                        clear_accum=is_first,
                        unit_flag_ctrl=T.Select(is_last, 3, 2),
                        SFA=l0_sfa[slot, 0:load_m, 0 : mk // 64],
                        SFB=l0_sfb[slot, 0:actual_n, 0 : mk // 64],
                    )
                    T.ascend_set_flag("M_MTE1", slot)

    @T.macro
    def quantize_fp8(values, output, scales, rows_arg, row0=0):
        """Unchanged BF16 -> FP8 UE8M0 quantization (two pairs per 64 cols)."""
        with T.SimdVF():
            T.simd.mem_bar("VST_VLD")
            output_bytes = T.view(output, output.shape, dtype="uint8")
            mask16 = T.simd.pset(16)
            mask64 = T.simd.pset(16, "PAT_VL64")
            mask32 = T.simd.pset(16, "PAT_VL32")
            mask_f32 = T.simd.pset(32)
            mask_fp8 = T.simd.pset(8, "PAT_VL128")
            mask_hi = T.simd.vnot(mask32, mask64)
            indices = T.reinterpret(T.simd.vci(0, "int16"), "uint16x128")
            for m_base in T.serial(T.ceildiv(rows_arg, 128)):
                for row in T.serial(T.min(rows_arg - m_base * 128, 128)):
                    row_mask = T.simd.vcmps(indices, T.uint16(row), mask16, op="eq")
                    for group in T.serial(BLOCK_N // 2 // 64):
                        value = T.simd.vld(values[m_base * 128 + row, group * 64])
                        bits = T.simd.vand(T.reinterpret(value, "uint16x128"), T.simd.vdup(T.uint16(0x7FFF), "uint16"), mask64)
                        lo = T.simd.vcmax(bits, mask32)
                        hi = T.simd.vcmax(bits, mask_hi)
                        exponents, unused = T.simd.vintlv(lo, hi)
                        exponents = T.simd.vmaxs(exponents, T.uint16(14433), mask16)
                        exponents = T.simd.vadds(exponents, T.uint16(65536 - 993), mask16)
                        exponents = T.simd.vshrs(exponents, 7, mask16)
                        packed = T.reinterpret(T.simd.vpack(exponents), "uint16x128")
                        broadcast = T.simd.vdupv(packed)
                        T.simd.vsts(scales[group, row0 + m_base * 128], T.reinterpret(broadcast, "int16x128"), row_mask, "NORM_B16")
            lo_mask = T.simd.vcmps(T.simd.vand(indices, T.simd.vdup(T.uint16(32), "uint16")), T.uint16(0), op="eq")
            T.simd.mem_bar("VST_VLD")
            for row in T.serial(rows_arg):
                for group in T.serial(BLOCK_N // 2 // 128):
                    sf0 = T.reinterpret(T.simd.vld(scales[group * 2, row0 + row], "BRC_B16"), "uint16x128")
                    sf1 = T.reinterpret(T.simd.vld(scales[group * 2 + 1, row0 + row], "BRC_B16"), "uint16x128")
                    packed = T.simd.vsel(sf0, sf1, mask64)
                    exp_hi = T.simd.vshrs(packed, 8)
                    exp_lo = T.simd.vand(packed, T.simd.vdup(T.uint16(255), "uint16"))
                    exponent = T.simd.vsel(exp_lo, exp_hi, lo_mask)
                    inverse = T.simd.vshls(T.simd.vsub(T.simd.vdup(T.uint16(254), "uint16"), exponent), 7)
                    value = T.simd.vmul(T.simd.vld(values[row, group * 128]), T.reinterpret(inverse, "bfloat16x128"))
                    zero = T.simd.vdup(T.bfloat16(0), "bfloat16")
                    f32lo, f32hi = T.simd.vintlv(zero, value)
                    fp8lo = T.simd.vcvt(T.reinterpret(f32lo, "float32x64"), "float8_e4m3fn", mask_f32)
                    fp8hi = T.simd.vcvt(T.reinterpret(f32hi, "float32x64"), "float8_e4m3fn", mask_f32)
                    compact, unused = T.simd.vdintlv(T.reinterpret(fp8lo, "uint16x128"), T.reinterpret(fp8hi, "uint16x128"))
                    T.simd.vsts(output_bytes[row0 + row, group * 128], T.simd.vpack(compact), mask_fp8, "NORM_B8")

    @T.macro
    def swiglu_quant(ep_ub, silu_ub, out_ub, sf_ub, L2X, L2ASF, m_idx, n_idx, actual_m, clamp_value):
        """AIV1-only BF16 UB epilogue; AIC already completed L0C->UB Fixpipe."""
        j = n_idx // bn
        for m_tile in T.Unroll(bm // mm, explicit=True):
            m_mad = m_tile * mm
            if m_mad < actual_m:
                eff_m = T.min(actual_m - m_mad, mm)
                for eh in range(mm // _EP_ROWS):
                    eh_rows = T.min(T.max(eff_m - eh * _EP_ROWS, 0), _EP_ROWS)
                    if eh_rows > 0:
                        # One ready/release epoch per physical ep_ub slab.  The
                        # release also orders this AIV's silu/out/sf staging.
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", _EV_EP)
                        for rh in range(_EP_ROWS // _SILU_ROWS):
                            rh0 = eh * _EP_ROWS + rh * _SILU_ROWS
                            rh_rows = T.min(T.max(eff_m - rh0, 0), _SILU_ROWS)
                            rr0 = rh * _SILU_ROWS
                            with T.SimdVF():
                                cvec_lo = T.simd.vdup(-clamp_value, "float32")
                                cvec_hi = T.simd.vdup(clamp_value, "float32")
                                one = T.simd.vdup(1.0, "float32")
                                for r in T.serial(rh_rows):
                                    for half in range(2):
                                        gate = T.simd.vcvt(T.simd.vld(ep_ub[rr0 + r, half * 64], dist="UNPK_B16"), "float32", part=0)
                                        up = T.simd.vcvt(T.simd.vld(ep_ub[rr0 + r, bn // 2 + half * 64], dist="UNPK_B16"), "float32", part=0)
                                        gate = T.simd.vmin(T.simd.vmax(gate, cvec_lo), cvec_hi)
                                        up = T.simd.vmin(T.simd.vmax(up, cvec_lo), cvec_hi)
                                        silu = T.simd.vdiv(gate, T.simd.vadd(T.simd.vexp(T.simd.vneg(gate)), one))
                                        T.simd.vsts(silu_ub[r, half * 64], T.simd.vcvt(T.simd.vmul(silu, up), "bfloat16"), dist="PK_B32")
                            quantize_fp8(silu_ub, out_ub, sf_ub, rh_rows, row0=rh0)
                        T.ascend_cross_core_set_flag(4, "PIPE_V", _EV_EP)
                T.ascend_pipe_barrier("PIPE_ALL")
                T.copy(out_ub[0:eff_m, 0 : bn // 2], L2X[m_idx + m_mad : m_idx + m_mad + eff_m, j * (bn // 2) : (j + 1) * (bn // 2)])
                T.copy(
                    sf_ub[0 : bn // 2 // 64, 0:eff_m],
                    L2ASF[j * (bn // 2 // 64) : (j + 1) * (bn // 2 // 64), m_idx + m_mad : m_idx + m_mad + eff_m],
                )
                # The next EP epoch reuses out_ub/sf_ub on PIPE_V.  The EP flag
                # covers L0C readiness, not completion of these MTE3 reads.
                T.ascend_pipe_barrier("PIPE_ALL")

    @T.macro
    def aic_linear(
        linear, bx, seq, W, WSF, A, ASF, L2Y, Grouped,
        l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, ep_ub,
    ):
        """AIC scheduler shared by Linear1 and Linear2; no comm T.wait here."""
        shape_n = 2 * i if linear == 1 else h
        kdim = h if linear == 1 else i
        sched = T.AscendMGroupedTileScheduler(
            block_m=bm, block_n=bn, num_cores=blocks, shape_m=cap, shape_n=shape_n,
            grouped_layout=Grouped, num_groups=e, alignment=256,
        )
        sched.init(bx)
        while sched.valid():
            g = sched.group()
            m_idx, n_idx, actual_m, actual_n = sched.tile()
            # Acquire the sole L0C/Fixpipe destination before issuing MAD work.
            T.ascend_cross_core_wait_flag(4, "PIPE_M", _AIC_EP)
            # AIV1 has completed the GM producer/inter-progress polling.
            T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", _AIC_INPUT)
            num_k_blocks = kdim // bk
            for k_block_idx in T.serial(num_k_blocks):
                wslot = k_block_idx % 3
                w4_ready = _EV_W4_READY + wslot * (_EV_W4_READY_1 - _EV_W4_READY)
                w4_free = _EV_W4_FREE + wslot * (_EV_W4_FREE_1 - _EV_W4_FREE)
                T.ascend_wait_flag("MTE1_MTE2", wslot)
                k_idx = k_block_idx * bk
                T.copy(A[m_idx : m_idx + actual_m, k_idx : k_idx + bk], l1a[wslot, 0:actual_m, 0:bk])
                if linear == 1:
                    T.copy(ASF[m_idx : m_idx + actual_m, k_block_idx * pairs : (k_block_idx + 1) * pairs], l1_sfa[wslot, 0:actual_m, 0:pairs])
                else:
                    T.copy(ASF[k_block_idx * pairs : (k_block_idx + 1) * pairs, m_idx : m_idx + actual_m], l1_sfa[wslot, 0:actual_m, 0:pairs], transpose=True)
                T.copy(WSF[g, n_idx : n_idx + actual_n, k_block_idx * pairs : (k_block_idx + 1) * pairs], l1_sfb[wslot, 0:actual_n, 0:pairs])
                T.ascend_set_flag("MTE2_MTE1", wslot)
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", w4_ready)
                T.ascend_wait_flag("MTE2_MTE1", wslot)
                compute_k_block(l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, k_block_idx, num_k_blocks, actual_m, actual_n)
                # MTE1 has finished reading this L1 slot.  The final MAD and
                # L0C drain use UnitFlag mode 3, so no whole-pipe drain is needed.
                T.ascend_set_flag("MTE1_MTE2", wslot)
                T.ascend_cross_core_set_flag(4, "PIPE_MTE1", w4_free)
            for m_tile in T.Unroll(bm // mm, explicit=True):
                m_mad = m_tile * mm
                if m_mad < actual_m:
                    eff_m = T.min(actual_m - m_mad, mm)
                    mad_load_m = (eff_m + 31) // 32 * 32
                    if linear == 1:
                        for eh in range(mm // _EP_ROWS):
                            eh_rows = T.min(T.max(eff_m - eh * _EP_ROWS, 0), _EP_ROWS)
                            if eh_rows > 0:
                                load_m = (eh_rows + 31) // 32 * 32
                                # The tile-entry acquire covers its first slab;
                                # every later slab needs the previous AIV1 release.
                                if m_tile > 0 or eh > 0:
                                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", _AIC_EP)
                                T.copy(
                                    l0c[m_tile, 0, eh * _EP_ROWS : eh * _EP_ROWS + load_m, 0:bn],
                                    ep_ub[0:load_m, 0:bn],
                                    l0_pitch=mad_load_m // 16,
                                    unit_flag_ctrl=3,
                                    sub_blockid=1,
                                )
                                T.ascend_cross_core_set_flag(4, "PIPE_FIX", _AIC_EP)
                    else:
                        T.copy(
                            l0c[m_tile, 0, 0:eff_m, 0:bn],
                            L2Y[m_idx + m_mad : m_idx + m_mad + eff_m, n_idx : n_idx + bn],
                            l0_pitch=mad_load_m // 16,
                            unit_flag_ctrl=3,
                        )
            if linear == 2:
                # Direct L0C->GM completion reaches AIV1 through PIPE_FIX.
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", _AIC_EP)
            sched.next_block()

    @T.macro
    def aiv0_linear(linear, bx, W, Grouped, l1b, ub_fp4, ub_fp8):
        """AIV0 weight-only scheduler; it has no dispatch dependency."""
        shape_n = 2 * i if linear == 1 else h
        kdim = h if linear == 1 else i
        sched = T.AscendMGroupedTileScheduler(
            block_m=bm, block_n=bn, num_cores=blocks, shape_m=cap, shape_n=shape_n,
            grouped_layout=Grouped, num_groups=e, alignment=256,
        )
        sched.init(bx)
        while sched.valid():
            g = sched.group()
            m_idx, n_idx, actual_m, actual_n = sched.tile()
            for k_block_idx in T.serial(kdim // bk):
                wslot = k_block_idx % 3
                w4_ready = _EV_W4_READY + wslot * (_EV_W4_READY_1 - _EV_W4_READY)
                w4_free = _EV_W4_FREE + wslot * (_EV_W4_FREE_1 - _EV_W4_FREE)
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", w4_free)
                expand_weight(W, g, n_idx, k_block_idx, l1b, ub_fp4, ub_fp8)
                T.ascend_cross_core_set_flag(4, "PIPE_MTE3", w4_ready)
            sched.next_block()

    @T.macro
    def aiv1_linear(
        linear, bx, seq, seq_ub, Flags, Trace, tr_ub, Counts, Grouped, Total,
        RecvX, RecvSF, L2X, L2ASF, ep_ub, silu_ub, out_ub, sf_ub, clamp_value,
    ):
        """AIV1 GM polling, AIC release, epilogue, and progress publication."""
        shape_n = 2 * i if linear == 1 else h
        sched = T.AscendMGroupedTileScheduler(
            block_m=bm, block_n=bn, num_cores=blocks, shape_m=cap, shape_n=shape_n,
            grouped_layout=Grouped, num_groups=e, alignment=256,
        )
        sched.init(bx)
        while sched.valid():
            g = sched.group()
            m_idx, n_idx, actual_m, actual_n = sched.tile()
            if linear == 1:
                expert_start = Grouped[g] - Total[g]
                before = T.alloc_var("int32", init=0)
                for b in T.serial(blocks):
                    produced = Counts[b, g]
                    producer_start = expert_start + before
                    if produced > 0 and producer_start < m_idx + actual_m and producer_start + produced > m_idx:
                        wait(Flags, Trace, tr_ub, bx, nwait(), producer_base + b, seq, [RecvX, RecvSF])
                    before += produced
            else:
                for n1 in T.serial(l1_nblocks):
                    wait(Flags, Trace, tr_ub, bx, nwait(), l1_progress + (m_idx // bm) * l1_nblocks + n1, seq, [L2X, L2ASF])
            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", _EV_INPUT)
            if linear == 1:
                # swiglu_quant waits and releases EP once per physical slab.
                swiglu_quant(ep_ub, silu_ub, out_ub, sf_ub, L2X, L2ASF, m_idx, n_idx, actual_m, clamp_value)
                progress_idx = l1_progress + (m_idx // bm) * l1_nblocks + n_idx // bn
            else:
                # The AIC PIPE_FIX event covers direct L0C->GM completion.
                T.ascend_cross_core_wait_flag(4, "PIPE_V", _EV_EP)
                progress_idx = l2_progress + (m_idx // bm) * l2_nblocks + n_idx // bn
            T.ascend_pipe_barrier("PIPE_ALL")
            Flags[progress_idx] = seq_ub[0]
            if linear == 2:
                T.ascend_cross_core_set_flag(4, "PIPE_V", _EV_EP)
            sched.next_block()

    num_tokens = T.dynamic("num_tokens")

    @T.prim_func
    def main(
        X: T.Tensor((world, t, h), "float8_e4m3fn"),
        XSF: T.Tensor((world, t, h64), "int16"),
        TopkIdx: T.Tensor((world, t, k), "int32"),
        TopkW: T.Tensor((world, t, k), "float32"),
        Combine: T.Tensor((t * k, h), "bfloat16"),
        Flags: T.Tensor((fl.numel,), "int64"),
        ctx: T.Tensor((buf._get_ctx().shape[0],), "int64"),
        L1W: T.Tensor((e, 2 * i // bn, h // bk, bn * bk // 2), "int8"),
        L1SF: T.Tensor((e, 2 * i, h64), "int16"),
        L2W: T.Tensor((e, h // bn, i // bk, bn * bk // 2), "int8"),
        L2SF: T.Tensor((e, h, i64), "int16"),
        S1W: None,
        S1SF: None,
        S2W: None,
        S2SF: None,
        RecvX: T.Tensor((cap, h), "float8_e4m3fn"),
        RecvSF: T.Tensor((cap, h64), "int16"),
        L2X: T.Tensor((cap, i), "float8_e4m3fn"),
        L2ASF: T.Tensor((i64, cap), "int16"),
        L2Y: T.Tensor((cap, h), "bfloat16"),
        Counts: T.Tensor((blocks, e), "int32"),
        Grouped: T.Tensor((e,), "int32"),
        GroupedAiv0: T.Tensor((e,), "int32"),
        Total: T.Tensor((e,), "int32"),
        Stats: T.Tensor((e,), "int32"),
        Meta: T.Tensor((cap, 4), "int32"),
        RowOf: T.Tensor((t, k), "int32"),
        TopkStage: T.Tensor((blocks, rows, k), "int32"),
        TopkwStage: T.Tensor((blocks, rows, k), "float32"),
        ZeroH: T.Tensor((h,), "float32"),
        ZeroRow: T.Tensor((h,), "bfloat16"),
        ShX: None,
        ShSF: None,
        ShY: None,
        Y: T.Tensor((num_tokens * h,), out_dtype),
        RmsW: None,
        clamp_value: T.float32,
        rms_eps: T.float32,
        seq: T.int64,
        Trace: T.Tensor((blocks, 2 * _TRACE_SLOTS), "int32") if trace else None,
    ):
        with T.Kernel(blocks) as bx:
            # Common storage is allocated at the root.  There are no automatic
            # versions or hidden rings in this kernel.
            l1a = T.alloc_l1((3, bm, bk), "float8_e4m3fn")
            l1b = T.alloc_l1((3, bn, bk), "float8_e4m3fn")
            l1_sfa = T.alloc_l1((3, bm, pairs), "int16")
            l1_sfb = T.alloc_l1((3, bn, pairs), "int16")
            ub_fp4 = T.alloc_shared((8, bn * 16 * _W4_KG), "int8")
            ub_fp8 = T.alloc_shared((2 * bn, 32 * _W4_KG), "float8_e4m3fn")
            T.annotate_layout({ub_fp8: make_ascend_compact_nz_layout(ub_fp8)})
            ep_ub = T.alloc_shared((_EP_ROWS, mn), "bfloat16")
            silu_ub = T.alloc_shared((_SILU_ROWS, bn // 2), "bfloat16")
            out_ub = T.alloc_shared((mm, bn // 2), "float8_e4m3fn")
            sf_ub = T.alloc_shared((bn // 2 // 64, mm), "int16")
            x_ub = T.alloc_shared((h,), "float8_e4m3fn")
            sf_ub_row = T.alloc_shared((h64,), "int16")
            cnt_ub = T.alloc_shared((e,), "int32")
            cur_ub = T.alloc_shared((e,), "int32")
            counts_row_ub = T.alloc_shared((e,), "int32")
            tot_ub = T.alloc_shared((e,), "int32")
            before_ub = T.alloc_shared((e,), "int32")
            seq_ub = T.alloc_shared((1,), "int64")
            tr_ub = T.alloc_shared((2 * _TRACE_SLOTS,), "int32") if trace else None
            rows_ub = T.alloc_shared((k, ch), "bfloat16")
            out_row = T.alloc_shared((ch,), "bfloat16")

            with T.Cube():
                T.set_mmad_direction("n")
                l0a = T.alloc_l0a((2, mm, mk), "float8_e4m3fn")
                l0b = T.alloc_l0b((2, mn, mk), "float8_e4m3fn")
                l0_sfa = T.alloc_l0a_sf(l0a, sf_dtype="int16")
                l0_sfb = T.alloc_l0b_sf(l0b, sf_dtype="int16")
                l0c = T.alloc_l0c((bm // mm, 1, mm, mn), "float32")
                # Both L0 slots start reusable; each MAD returns its own credit.
                T.ascend_set_flag("M_MTE1", 0)
                T.ascend_set_flag("M_MTE1", 1)
                # GM->L1 has three independent A/scale slots as well.
                T.ascend_set_flag("MTE1_MTE2", 0)
                T.ascend_set_flag("MTE1_MTE2", 1)
                T.ascend_set_flag("MTE1_MTE2", 2)
                # Initial credits for all three AIV0 weight slots.  AIV1 posts EP.
                T.ascend_cross_core_set_flag(4, "PIPE_MTE1", _EV_W4_FREE)
                T.ascend_cross_core_set_flag(4, "PIPE_MTE1", _EV_W4_FREE_1)
                T.ascend_cross_core_set_flag(4, "PIPE_MTE1", _EV_W4_FREE_2)
                # Receive block0's published Grouped/Total view, then relay the
                # local metadata epoch to AIV0's independent weight scheduler.
                T.ascend_cross_core_wait_flag(4, "PIPE_S", _AIC_METADATA)
                T.ascend_cross_core_set_flag(4, "PIPE_S", _EV_METADATA)
                aic_linear(1, bx, seq, L1W, L1SF, RecvX, RecvSF, L2Y, Grouped, l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, ep_ub)
                aic_linear(2, bx, seq, L2W, L2SF, L2X, L2ASF, L2Y, Grouped, l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, ep_ub)
                # Consume the final epilogue/progress credit (or the initial
                # credit for a completely empty launch).
                T.ascend_cross_core_wait_flag(4, "PIPE_M", _AIC_EP)

            with T.Vector() as sid:
                if sid == 0:
                    # Packed UB slots start reusable by MTE2; expanded UB slots
                    # start reusable by SIMD.  Both rings are local to AIV0.
                    for slot in [*range(8)]:
                        T.ascend_set_flag("V_MTE2", slot)
                    for slot in [*range(2)]:
                        T.ascend_set_flag("MTE3_V", slot)
                    # Metadata arrives through the AIC relay because AIV0/AIV1
                    # have distinct local event banks.  No dispatch wait exists
                    # in this role, so packed weights can expand immediately.
                    T.ascend_cross_core_wait_flag(4, "PIPE_S", _EV_METADATA)
                    aiv0_linear(1, bx, L1W, Grouped, l1b, ub_fp4, ub_fp8)
                    aiv0_linear(2, bx, L2W, Grouped, l1b, ub_fp4, ub_fp8)
                    # Final L1B drains, including empty-route initial credits.
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", _EV_W4_FREE)
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", _EV_W4_FREE_1)
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", _EV_W4_FREE_2)
                    # Retire every final local UB credit before kernel exit.
                    for slot in [*range(8)]:
                        T.ascend_wait_flag("V_MTE2", slot)
                    for slot in [*range(2)]:
                        T.ascend_wait_flag("MTE3_V", slot)
                if sid == 1:
                    # Initial single-slot L0C/EP credit.
                    T.ascend_cross_core_set_flag(4, "PIPE_V", _EV_EP)
                    with T.team_scope(
                        ctx,
                        program=bx,
                        peers=peers,
                        channels_per_peer=buf.channels_per_peer,
                        windows={"x": X, "xsf": XSF, "topk": TopkIdx, "topkw": TopkW, "combine": Combine, "flags": Flags},
                    ):
                        t_begin = rows * bx
                        rt = T.alloc_var("int32", init=0)
                        rt = T.max(T.ceildiv(num_tokens, blocks), 1)
                        my_tokens = T.min(rows, T.max(num_tokens - t_begin, 0))
                        seq_ub[0] = seq

                        # Ready and peer routing-table pulls.
                        for p in peers:
                            T.signal(p, fl.ready + rank, seq)
                        for p in peers:
                            wait(Flags, Trace, tr_ub, bx, nwait(), fl.ready + p, seq, None)
                            for tt0 in T.serial(T.ceildiv(my_tokens, 16)):
                                if tt0 * 16 + 16 <= my_tokens:
                                    T.get(p, "topk", (p * t + t_begin + tt0 * 16) * k * 4, TopkStage[bx, tt0 * 16 : tt0 * 16 + 16, :])
                                    T.get(p, "topkw", (p * t + t_begin + tt0 * 16) * k * 4, TopkwStage[bx, tt0 * 16 : tt0 * 16 + 16, :])
                                else:
                                    for tt in T.serial(my_tokens - tt0 * 16):
                                        T.get(p, "topk", (p * t + t_begin + tt0 * 16 + tt) * k * 4, TopkStage[bx, tt0 * 16 + tt, :])
                                        T.get(p, "topkw", (p * t + t_begin + tt0 * 16 + tt) * k * 4, TopkwStage[bx, tt0 * 16 + tt, :])
                            T.drain(p)

                        # Pass 1: local per-block counts, then logical barrier0.
                        for ee in T.serial(e):
                            cnt_ub[ee] = 0
                        for p in range(world):
                            for tt in T.serial(my_tokens):
                                for s in [*range(k)]:
                                    expert = TopkStage[bx, tt, s] if p != rank else TopkIdx[rank, t_begin + tt, s]
                                    if expert >= e0 and expert < e0 + e:
                                        cnt_ub[expert - e0] += 1
                        for ee in T.serial(e):
                            T.ascend_pipe_barrier("PIPE_S")
                            Counts[bx, ee] = cnt_ub[ee]
                        counts_barrier(Flags, Trace, tr_ub, bx, seq, seq_ub, Counts)

                        # Every AIV1 recomputes its dispatch cursors.  Only
                        # block0 writes the public Grouped/Total/Stats metadata.
                        for ee in T.serial(e):
                            tot_ub[ee] = 0
                            before_ub[ee] = 0
                        for b in range(blocks):
                            T.copy(Counts[b, :], counts_row_ub[:])
                            T.ascend_pipe_barrier("PIPE_ALL")
                            for ee in T.serial(e):
                                tot_ub[ee] += counts_row_ub[ee]
                                if b < bx:
                                    before_ub[ee] += counts_row_ub[ee]
                        start = T.alloc_var("int32", init=0)
                        for ee in T.serial(e):
                            tot = tot_ub[ee]
                            cur_ub[ee] = start + before_ub[ee]
                            if bx == 0:
                                Total[ee] = tot
                                Grouped[ee] = start + tot
                                Stats[ee] += tot
                            start = (start + tot + 255) // 256 * 256
                            T.ascend_pipe_barrier("PIPE_S")
                        if bx == 0:
                            T.ascend_pipe_barrier("PIPE_ALL")
                            Flags[metadata_flag] = seq_ub[0]
                        # Data-scoped wait publishes Grouped/Total to every
                        # local AIV1 before it releases the two compute roles.
                        wait(Flags, Trace, tr_ub, bx, nwait(), metadata_flag, seq, [Grouped, Total])
                        T.ascend_cross_core_set_flag(4, "PIPE_S", _EV_METADATA)

                        # Pass 2: dispatch and per-block producer publication.
                        for p in range(world):
                            for tt in T.serial(my_tokens):
                                for s in [*range(k)]:
                                    expert = TopkStage[bx, tt, s] if p != rank else TopkIdx[rank, t_begin + tt, s]
                                    if expert >= e0 and expert < e0 + e:
                                        row = cur_ub[expert - e0]
                                        cur_ub[expert - e0] = row + 1
                                        Meta[row, 0] = p
                                        Meta[row, 1] = t_begin + tt
                                        Meta[row, 2] = s
                                        if p == rank:
                                            RowOf[t_begin + tt, s] = row
                                        if p != rank:
                                            T.get(p, "x", (p * t + t_begin + tt) * h, RecvX[row, :])
                                            T.get(p, "xsf", (p * t + t_begin + tt) * h64 * 2, RecvSF[row, :])
                                        else:
                                            T.copy(X[rank, t_begin + tt, :], x_ub[:])
                                            T.ascend_pipe_barrier("PIPE_ALL")
                                            T.copy(x_ub[:], RecvX[row, :])
                                            T.copy(XSF[rank, t_begin + tt, :], sf_ub_row[:])
                                            T.ascend_pipe_barrier("PIPE_ALL")
                                            T.copy(sf_ub_row[:], RecvSF[row, :])
                        for p in peers:
                            T.drain(p)
                            T.signal(p, fl.reads + rank * blocks + bx, seq)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        Flags[producer_base + bx] = seq_ub[0]

                        # Fine-grained L1/L2 control; no barrier1/2/3 join.
                        aiv1_linear(1, bx, seq, seq_ub, Flags, Trace, tr_ub, Counts, Grouped, Total, RecvX, RecvSF, L2X, L2ASF, ep_ub, silu_ub, out_ub, sf_ub, clamp_value)
                        aiv1_linear(2, bx, seq, seq_ub, Flags, Trace, tr_ub, Counts, Grouped, Total, RecvX, RecvSF, L2X, L2ASF, ep_ub, silu_ub, out_ub, sf_ub, clamp_value)

                        # Delayed dispatch metadata join.  It covers Meta and
                        # RowOf before either combine or reduce can read them,
                        # while leaving all earlier AIC starts independent.
                        for b in T.serial(blocks):
                            wait(Flags, Trace, tr_ub, bx, nwait(), producer_base + b, seq, [Meta, RowOf])

                        # Combine remote rows; local rows remain in L2Y.
                        for ee in T.serial(e):
                            tot = Total[ee]
                            if tot > 0:
                                start_row = Grouped[ee] - tot
                                off = ((bx - start_row) % blocks + blocks) % blocks
                                for rr in T.serial(T.max(T.ceildiv(tot - off, blocks), 0)):
                                    row = start_row + off + rr * blocks
                                    for n2 in T.serial(l2_nblocks):
                                        wait(Flags, Trace, tr_ub, bx, nwait(), l2_progress + (row // bm) * l2_nblocks + n2, seq, [L2Y])
                                    p = Meta[row, 0]
                                    tt = Meta[row, 1]
                                    s = Meta[row, 2]
                                    if p != rank:
                                        T.put_with_notify(p, "combine", (tt * k + s) * h * 2, L2Y[row, :], fl.slot + tt * k + s, seq)
                        for p in peers:
                            T.drain(p)

                        # FP32 reduce with the original per-route topk weight;
                        # only the final result is converted to BF16.
                        for q in T.serial(rt):
                            tt = rt * bx + q
                            if tt < num_tokens:
                                for s in [*range(k)]:
                                    expert = TopkIdx[rank, tt, s]
                                    if expert >= 0 and (expert < e0 or expert >= e0 + e):
                                        wait(Flags, Trace, tr_ub, bx, nwait(), fl.slot + tt * k + s, seq, [Combine[tt * k + s, :]])
                                wts = []
                                for s in [*range(k)]:
                                    w_s = T.alloc_var("float32", init=0)
                                    if TopkIdx[rank, tt, s] >= 0:
                                        w_s = TopkW[rank, tt, s]
                                    wts.append(w_s)
                                for c0 in T.serial(h // ch):
                                    for s in [*range(k)]:
                                        expert = TopkIdx[rank, tt, s]
                                        if expert < 0:
                                            T.copy(ZeroRow[c0 * ch : c0 * ch + ch], rows_ub[s, :])
                                        if expert >= 0:
                                            if expert < e0 or expert >= e0 + e:
                                                T.copy(Combine[tt * k + s, c0 * ch : c0 * ch + ch], rows_ub[s, :])
                                            else:
                                                # The delayed producer join above
                                                # makes RowOf valid before this read.
                                                local_row = RowOf[tt, s]
                                                for n2 in T.serial(l2_nblocks):
                                                    wait(Flags, Trace, tr_ub, bx, nwait(), l2_progress + (local_row // bm) * l2_nblocks + n2, seq, [L2Y])
                                                T.copy(L2Y[local_row, c0 * ch : c0 * ch + ch], rows_ub[s, :])
                                    T.ascend_pipe_barrier("PIPE_ALL")
                                    with T.SimdVF():
                                        T.simd.mem_bar("VST_VLD")
                                        cvt = T.simd.pset(32)
                                        for c in range(ch // 64):
                                            acc = T.simd.vmuls(T.simd.vcvt(T.simd.vld(rows_ub[0, c * 64], dist="UNPK_B16"), "float32", part=0), wts[0])
                                            for s in [*range(1, k)]:
                                                acc = T.simd.vadd(
                                                    acc,
                                                    T.simd.vmuls(T.simd.vcvt(T.simd.vld(rows_ub[s, c * 64], dist="UNPK_B16"), "float32", part=0), wts[s]),
                                                )
                                            T.simd.vsts(out_row[c * 64], T.simd.vcvt(acc, "bfloat16"), cvt, dist="PK_B32")
                                    # Publish completed SIMD reads/writes before
                                    # the output store; the following chunk's
                                    # full barrier still covers storage reuse.
                                    T.ascend_set_flag("V_MTE3", 0)
                                    T.ascend_wait_flag("V_MTE3", 0)
                                    T.copy(out_row[:], Y[tt * h + c0 * ch : tt * h + c0 * ch + ch])

                        # Drain the final UB->GM output write before the peer protocol
                        # and kernel exit; earlier chunks are also covered by the
                        # PIPE_ALL barrier at the start of the following chunk.
                        T.ascend_pipe_barrier("PIPE_ALL")
                        # Preserve the original end-of-call peer read protocol.
                        for p in peers:
                            for q in T.serial(blocks):
                                wait(Flags, Trace, tr_ub, bx, nwait(), fl.reads + p * blocks + q, seq, [RecvX, RecvSF, TopkStage, TopkwStage])

    if trace and n_waits[0] > _TRACE_SLOTS:
        raise ValueError(f"manual MegaMoE trace needs {n_waits[0]} slots, but the ABI provides {_TRACE_SLOTS}")
    return main
