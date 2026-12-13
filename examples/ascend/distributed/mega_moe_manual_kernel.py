"""Manual distributed FP4 MegaMoE prefill for Ascend.

AIC evaluates both linear layers and AIV0 expands their packed weights.
On dense grids AIV1 pulls the next wave's inputs and quantizes
the preceding wave's SwiGLU output. Other schedules run the epilogue on AIV0.
AIV1 pushes completed waves and both AIVs reduce disjoint output tokens.
"""

import os

from mega_moe import _routing_align_tokens
from tilelang.ascend.language.comm import resolve_wait_timeout

__all__ = ["build_kernel"]

BLOCK_N = 256
_TRACE_SLOTS = 64
# Same normalization as the automatic kernel, so ``MEGA_WAIT_TIMEOUT=0`` means
# the same thing on both schedules.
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
_EV_LINEAR1_READY = 9
_EV_REMAINING_INPUT = 11
_EV_REDUCE_READY = 14
_EV_REDUCE_DONE = 15
_AIC_INPUT = 16 + _EV_INPUT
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
    schedule: str = "stream",
    blocked_scales: bool = False,
):
    """Build the fully manual PrimFunc with the automatic kernel's ABI.

    Unsupported modes fail eagerly so the caller can fall back to its automatic
    implementation.  In particular this is not a decode, one-AIV, FP8-weight,
    RMSNorm, FP32-output, or partial-stage implementation.
    """
    if out_dtype != "bfloat16":
        raise ValueError(f"manual MegaMoE supports only BF16 output, got {out_dtype!r}")
    if with_shared != bool(getattr(buf, "num_shared_experts", 0)):
        raise ValueError("shared-expert weights and buffer configuration must agree")
    if with_shared and buf.num_shared_experts != 1:
        raise ValueError("the manual schedule supports one shared expert")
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

    from contextlib import nullcontext

    commrw = getattr(buf, "_ctx_transport", "ubmem_direct") == "commrw"

    def phase_scope(ctx, program, windows, *, remote):
        if commrw:
            if remote:
                return T.team_scope(ctx, program=program, peers=peers, channels_per_peer=buf.channels_per_peer, windows=windows)
            return nullcontext()
        return T.symm.scope(ctx, peers=peers, windows=windows)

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
    padded_experts = (e + 63) // 64 * 64
    cache_order = world * rows <= mm * bn // 8
    sf_pitch = (h64 + 15) // 16 * 16  # 32-byte aligned DMA slots
    defer_shared_linear2 = with_shared and schedule == "paired_wide"
    pairs = bk // 64
    metadata_flag = fl.barrier + 4 * blocks
    # Pack the source rank and its token/slot index into one signed GM word.
    row_bits = max(1, (t * k - 1).bit_length())
    row_mask = (1 << row_bits) - 1
    route_pitch = ((rows + 15) // 16) * 16 * k
    # AIV1 can keep routing IDs in the epilogue workspace until dispatch completes.
    # For larger windows, read the routing ID from its registered window on demand.
    cache_routes = world * route_pitch <= bn * bk // 2
    row_align = _routing_align_tokens(k)
    bulk_routing = t % row_align == 0
    # Each peer receives one completion word per sending block.
    # Each sender owns a disjoint completion bank on the destination rank.
    push_done = fl.push_done
    split_weights = schedule == "split_weights"
    short_grid = defer_shared_linear2 and t == bm // 4 and 2 * i // bn >= e and h // bn >= blocks and blocks % 7 == 0
    short_columns = (
        defer_shared_linear2 and (t == bm // 4 or (not commrw and t == bm))
        and 2 * i // bn < e and h // bn < e and blocks % 7 == 0
    )
    # AIV1 keeps the two Fixpipe slabs in its FP8 workspace. In the
    # packed workspace the routing table and wave lists stay live while
    # the histogram, pull, quantization and push reuse the same prefix.
    packed_words = 3 * bn * bk // 8
    # Short shared launches keep the dedicated output slab above the lists.
    dispatch_limit = packed_words - (mm * bn // 8 if defer_shared_linear2 else 0)
    map_words = world * (route_pitch + rows)
    available_bytes = max(0, dispatch_limit - map_words) * 4
    input_stages = min(3, available_bytes // h)
    output_stages = min(3, available_bytes // (2 * h))
    dispatch_words = max(
        input_stages * h // 4, output_stages * h // 2,
        (blocks - 1) * e + padded_experts, mm * bn // 8,
    )
    # UB_MEM stages remote rows in UB. Only switch large shared grids
    # when all three push slots fit alongside the cached routing lists.
    direct_prefill = commrw or (h // bn >= blocks and output_stages == 3)
    direct_grid = (
        defer_shared_linear2
        or (with_shared and schedule == "expert_quads" and direct_prefill)
        or (not with_shared and schedule == "stream" and blocks // 7 <= e < blocks)
    )
    direct_epilogue = (
        direct_grid and h >= 2 * i and bulk_routing and not trace
        and blocks % 7 == 0 and h % 512 == 0 and h <= blocks * bn
        and (bm, mm, mk, _EP_ROWS, _SILU_ROWS) == (256, 128, 128, 128, 32)
        and cache_order and cache_routes and e <= mm and e % 8 == 0
        and output_stages >= 1 and dispatch_words + map_words <= dispatch_limit
    )
    pull_stages = input_stages if direct_epilogue else 3
    push_stages = output_stages if direct_epilogue else 3
    dense_grid = direct_epilogue or schedule in ("expert_quads", "paired_wide")
    grouped_cores = dense_grid or schedule == "paired_cores"
    split_columns = direct_epilogue or (with_shared and dense_grid and h >= 2 * i)
    activation_cache = "NORMAL_LV" if dense_grid else None
    # When the mean load is close to one tile, a second tile often has
    # only a few rows. Share those rows across both tiles.
    balance_rows = commrw and direct_epilogue and with_shared and schedule == "expert_quads" and t * k <= bm * e
    # On a full-width prefill grid, adjacent row tiles of one expert can
    # reuse the same packed weights in L2. Replay the order on all three roles.
    full_prefill = (
        with_shared and schedule == "expert_quads" and blocks == 28
        and h == blocks * bn and t * k >= 4 * bm * e
    )
    # Keep the GM epilogue when the routing lists leave less than three
    # remote push slots. Its four-core groups can still reuse columns.
    ubmem_prefill = (
        full_prefill and not commrw and not direct_epilogue and not trace
        and bulk_routing and cache_order and cache_routes and h >= 2 * i
        and map_words <= bn * bk // 2 and 16 % row_align == 0
    )
    column_first = (full_prefill and commrw and direct_epilogue) or ubmem_prefill
    # Before AIV0 starts expanding routed weights its FP8 workspace
    # can hold both 128-row shared Fixpipe slabs.
    shared_slabs = column_first and direct_epilogue
    wait_before_expand = schedule == "stream" and not direct_epilogue

    # Each 32 KiB L0A slot can hold 128x256 or 256x128. With a full
    # shared tile, select the routed MAD depth from each expert's actual M.
    wide_rows = split_columns and (t > mm if direct_epilogue else (defer_shared_linear2 or t * k > bm * e))
    dynamic_m = direct_epilogue and wide_rows
    mad_rows = bm if wide_rows else mm
    mad_cols = bn // 2 if split_columns else bn
    mad_depth = bk if split_columns and not wide_rows else mk
    row_granule = 16 if split_columns else 32
    sf_tiles = 8 if wide_rows or direct_epilogue else 4
    scale_stages = 4 if wide_rows or direct_epilogue else 2
    share_experts = direct_epilogue or (
        defer_shared_linear2 and commrw and (short_grid or 2 * i // bn < e) and blocks % 7 == 0
    )
    group_width = 7 if share_experts else 4 if schedule == "expert_quads" else 2 if grouped_cores else blocks
    experts_per_group = 3 if share_experts else 1
    if column_first and direct_epilogue:
        # Four seven-core groups can advance independently. Keep the wave
        # at eight experts so a slow group delays fewer Linear2 consumers.
        experts_per_group = min(2, max(1, e // (2 * (blocks // group_width))))
    elif direct_epilogue:
        # Minimise the peak number of K steps while keeping at least two waves.
        # For a tie, prefer fewer waves and fewer inter-group messages.
        def work_per_wave(chunk):
            n1 = (chunk * (2 * i // bn) + group_width - 1) // group_width
            n2 = (chunk * (h // bn) + group_width - 1) // group_width
            count = blocks // group_width * chunk
            waves = (e + count - 1) // count
            return (waves * (n1 * (h // bk) + n2 * (i // bk)), waves)
        max_chunk = max(1, min(4, e // (blocks // group_width * 2)))
        experts_per_group = min(range(1, max_chunk + 1), key=work_per_wave)
    wave_size = e if split_weights else blocks // group_width * experts_per_group if grouped_cores else 14
    weight_stages = 4 if split_weights else 3
    nwaves = (e + wave_size - 1) // wave_size
    wave_dispatch = grouped_cores and cache_order
    dispatch_parts = nwaves if wave_dispatch else 2
    # Linear1 can stage a tile in the same expert's Linear2 output rows until Linear2 starts.
    # AIV1 keeps its dispatch lists above the cached routes while its output UB serves the epilogue.
    cooperative_ep = (
        dense_grid and wave_dispatch and cache_routes and not trace and h >= 2 * i
        and world * (route_pitch + rows) <= bn * bk // 2
    )
    # When the output column grid spans the machine and routed blocks use
    # the short-M MAD, each dispatch wave reuses its cached routing IDs.
    group_flag_acquire = (direct_epilogue and not commrw) or (
        with_shared and schedule == "paired_wide" and not commrw and not trace
        and t == bm // 4 and h == blocks * bn and 2 * i == e * bn
    )
    cache_dispatch_rows = with_shared and cooperative_ep and not wide_rows and h // bn >= blocks
    short_shared_routes = (short_grid or short_columns) and not commrw and wave_dispatch and cache_routes
    # Each block reads only its assigned routing rows. One aligned
    # transfer also covers the last partial window without per-index loads.
    aligned_window = direct_epilogue or ubmem_prefill
    copy_route_window = bulk_routing and (
        (aligned_window and 16 % row_align == 0) or (cache_dispatch_rows and commrw) or short_shared_routes
    )
    compact_routes = (
        aligned_window or ((cache_dispatch_rows or short_shared_routes) and not commrw)
    ) and e * k <= 65536 and k < 32768
    pull_order = [(rank + p) % world for p in range(world)] if aligned_window else list(range(world))
    # Grouped routing IDs and the wave list occupy disjoint windows.
    route_base = dispatch_words if direct_epilogue else 0
    order_offset = (dispatch_limit if direct_epilogue else bn * bk // 2) - world * rows if cooperative_ep else 0
    ep_ready = fl.reads + rank * blocks
    ep_done = push_done + rank * blocks
    compact_metadata = direct_epilogue and t > bm and (world << row_bits) <= (1 << 31)
    packed_stages = 3 if direct_epilogue else 2
    nz_stages = 2

    # One additional local BF16 row participates in the shared-expert reduction.
    reduce_slots = k + int(with_shared)
    # With a narrow output, AIV0 owns the whole routed epilogue. On small
    # unaligned windows dispatch also needs its scalar path. Drain routed
    # weight/epilogue credits before using the same L1/UB for shared GEMMs.
    shared_first = h >= 2 * i and (bulk_routing or t > bm)
    prefetch_shared = shared_first and (t > bm or grouped_cores)
    # A full prefill tile with enough output columns uses all cores without
    # reloading shared weights for a second set of M tiles.
    full_shared_tile = (
        defer_shared_linear2 and t == bm
        and h // bn >= blocks and 2 * i // bn >= e
    )
    shared_tile_m = min(t, mad_rows) if direct_epilogue or ubmem_prefill or short_shared_routes or full_shared_tile else mm if shared_first and t > bm else 32
    shared_barrier = fl.barrier + blocks
    # On direct grids AIV0 runs the shared second layer during dispatch.
    defer_shared = defer_shared_linear2 and not direct_epilogue
    grouped_shared = with_shared and shared_first and (not wide_rows or defer_shared_linear2) and grouped_cores
    ch = 512
    while h % (2 * ch) == 0 and reduce_slots * 2 * ch * 2 <= 32768:
        ch *= 2
    if reduce_slots * h <= bn * bk:
        ch = h
    if h % ch:
        ch = h

    # Each AIV reduces a contiguous token interval. Allow up to one
    # alignment quantum of leading padding when rounding its start down.
    rows_per_aiv = (t + 2 * blocks - 1) // (2 * blocks)
    reduce_rows = min(t, (rows_per_aiv + 2 * row_align - 2) // row_align * row_align)
    reduce_words = reduce_rows * k
    output_end = (ch + 15) // 16 * 8  # aligned BF16 output size in int32 words
    cache_reduce = direct_epilogue and t > bm and output_end + 3 * reduce_words <= packed_stages * bn * bk // 8

    # The automatic kernel's per-route flags are unused in this schedule.
    # Small CommRW launches can coalesce four remote completions into one.
    grouped_push = (
        commrw and defer_shared_linear2 and not trace
        and (short_columns or t == bm) and t * k >= blocks
    )
    # On long, narrow grids AIV0 can reduce rows whose routed experts are
    # all complete while AIV1 pushes the last two waves. Reserve one flag
    # per sender and core, disjoint from the input and final push epochs.
    early_reduce = (
        not direct_epilogue and commrw and with_shared and schedule == "expert_quads" and wave_dispatch
        and shared_first and not trace and nwaves >= 4 and h // bn < blocks
        and t * k > bm * e and t * k >= world * blocks
    )
    prefix_wave = nwaves - 3
    prefix_experts = (prefix_wave + 1) * wave_size

    n_waits = [0]

    def nwait():
        n_waits[0] += 1
        return n_waits[0] - 1

    @T.macro
    def store_flag(Flags, idx, expected, data):
        if commrw:
            Flags[idx] = expected
        else:
            T.symm.store(Flags[idx], expected, order="release", data=data)

    @T.macro
    def wait_flag(Flags, idx, expected, data):
        if commrw:
            T.comm.wait_flag(Flags, idx, expected, data=data, timeout_cycles=_WAIT_TIMEOUT)
        else:
            T.symm.wait_until(Flags[idx], cmp="ge", value=expected, order="acquire", data=data, timeout_cycles=_WAIT_TIMEOUT)

    @T.macro
    def wait(Flags, Trace, tr_ub, bx, n, idx, expected, data):
        """Acquire a per-block flag on the vector core that owns this phase."""
        wait_flag(Flags, idx, expected, data)
        if trace:
            value = T.alloc_var("int32", init=0)
            value = T.min(Trace[bx, n], T.Cast("int32", Flags[idx]))
            tr_ub[n] = value
            tr_ub[_TRACE_SLOTS + n] = idx + 1
            Trace[bx, n] = tr_ub[n]
            Trace[bx, _TRACE_SLOTS + n] = tr_ub[_TRACE_SLOTS + n]

    @T.macro
    def wait_group(Flags, Trace, tr_ub, bx, base, count, epoch, data):
        if group_flag_acquire:
            # All groups contain at least one producer. Consume their payloads
            # after the final acquire orders every preceding flag observation.
            for off in T.serial(count - 1):
                if Flags[base + off] < epoch:
                    T.symm.wait_until(Flags[base + off], cmp="ge", value=epoch, order="relaxed", data=data, timeout_cycles=_WAIT_TIMEOUT)
            T.symm.wait_until(Flags[base + count - 1], cmp="ge", value=epoch, order="acquire", data=data, timeout_cycles=_WAIT_TIMEOUT)
        else:
            for off in T.serial(count):
                wait(Flags, Trace, tr_ub, bx, nwait(), base + off, epoch, data)

    @T.macro
    def join(Flags, Trace, tr_ub, bx, seq, base, data):
        T.ascend_pipe_barrier("PIPE_ALL")
        store_flag(Flags, base + bx, seq, data)
        wait_group(Flags, Trace, tr_ub, bx, base, blocks, seq, data)

    @T.macro
    def publish_shared(Flags, Trace, tr_ub, bx, epoch, data):
        # The first core in each group publishes a single completion to the rank.
        T.ascend_pipe_barrier("PIPE_ALL")
        store_flag(Flags, shared_barrier + bx, epoch, data)
        if bx % 4 == 0:
            wait_group(Flags, Trace, tr_ub, bx, shared_barrier + bx, T.min(4, blocks - bx), epoch, data)
            T.ascend_pipe_barrier("PIPE_ALL")
            store_flag(Flags, shared_barrier + blocks + bx // 4, epoch, data)

    @T.macro
    def acquire_shared(Flags, Trace, tr_ub, bx, epoch, data):
        wait_group(Flags, Trace, tr_ub, bx, shared_barrier + blocks, (blocks + 3) // 4, epoch, data)

    @T.macro
    def expand_fp4(ub_fp4, ub_fp8, num_bytes: int, packed_slot, expanded_slot):
        """Packed E2M1 to FP8/64 in the exact automatic-kernel bit recipe."""
        with T.SimdVF():
            mask_b8 = T.simd.pset(8)
            shift_left = T.reinterpret(T.simd.vdup(T.uint16(4), "uint16"), "int8x256")
            shift_right = T.simd.vdup(T.int8(2), "int8")
            fp8_mask = T.simd.vdup(T.int8(-100), "int8")
            src = T.view(ub_fp4, (packed_stages * bn * bk // 2,), dtype="int8")
            dst = T.view(ub_fp8, (2 * bn * bk,), dtype="int8")
            src_base = packed_slot * (bn * bk // 2)
            dst_base = expanded_slot * (bn * bk)
            if direct_epilogue:
                src_ptr = T.simd.make_ubuf_ptr(T.access_ptr(src[src_base], "r", extent=num_bytes), "int8")
                # Each upsample load consumes 128 packed bytes. Write eight
                # contiguous 32-byte blocks and advance the destination by 8.
                dst_ptr = T.simd.make_ubuf_ptr(T.access_ptr(dst[dst_base], "w", extent=2 * num_bytes), "int8")
                for _batch in T.serial(num_bytes // (8 * 128)):
                    for _lane in T.Unroll(8, explicit=True):
                        raw, src_ptr = T.simd.vld(src_ptr, dist="US_B8", post_inc=128)
                        value = T.simd.vand(T.simd.vshr(T.simd.vshl(raw, shift_left, mask_b8), shift_right, mask_b8), fp8_mask, mask_b8)
                        dst_ptr = T.simd.vsstb(value, dst_ptr, T.int32((1 << 16) | 8), mask_b8, update=True)
            else:
                for batch in T.serial(num_bytes // (8 * 128)):
                    for lane in T.Unroll(8, explicit=True):
                        off = (batch * 8 + lane) * 128
                        raw = T.simd.vld(src[src_base + off], dist="US_B8")
                        value = T.simd.vand(T.simd.vshr(T.simd.vshl(raw, shift_left, mask_b8), shift_right, mask_b8), fp8_mask, mask_b8)
                        T.simd.vsts(dst[dst_base + 2 * off], value, mask_b8, dist="NORM_B8")

    @T.macro
    def expand_weight(W, g, n_idx, k_block_idx, l1b, ub_fp4, ub_fp8, w4_free, weight_reused, last_use):
        """Expand one packed tile into contiguous NZ bytes, then publish its L1 slot."""
        if direct_epilogue:
            step = k_block_idx
            slot = step % packed_stages
            outslot = step % nz_stages
        else:
            slot = (k_block_idx // 2 if split_weights else k_block_idx) % 2
            outslot = slot
        packed_bytes = bn * bk // 2
        T.ascend_wait_flag("V_MTE2", slot)
        if dense_grid and not weight_reused:
            T.copy(W[g, n_idx // bn, k_block_idx, :], ub_fp4[slot, :], l2_cache_ctrl="NOTALLOC_KEEP")
        elif column_first and last_use:
            # Match DeepGEMM's eviction hint on the final M tile of this
            # column. Single-tile experts already bypass allocation above.
            T.copy(W[g, n_idx // bn, k_block_idx, :], ub_fp4[slot, :], l2_cache_ctrl="NORMAL_FV")
        else:
            T.copy(W[g, n_idx // bn, k_block_idx, :], ub_fp4[slot, :], l2_cache_ctrl=activation_cache)
        T.ascend_set_flag("MTE2_V", slot)
        T.ascend_wait_flag("MTE2_V", slot)
        T.ascend_wait_flag("MTE3_V", outslot)
        expand_fp4(ub_fp4, ub_fp8, packed_bytes, slot, outslot)
        T.ascend_set_flag("V_MTE2", slot)
        T.ascend_set_flag("V_MTE3", outslot)
        T.ascend_wait_flag("V_MTE3", outslot)
        if not wait_before_expand:
            T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", w4_free)
        T.copy(ub_fp8[outslot, :, :], l1b[k_block_idx % weight_stages, :, :])
        T.ascend_set_flag("MTE3_V", outslot)

    @T.macro
    def compute_k_block(l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, k_block_idx, num_k_blocks, actual_m, actual_n, shared_mad=False):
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
                    T.copy(l1b[k_block_idx % (3 if shared_mad else weight_stages), 0:actual_n, k_idx : k_idx + mk], l0b[slot, 0:actual_n, 0:mk])
                    T.copy(
                        l1_sfa[
                            (k_block_idx // sf_tiles) % scale_stages,
                            m_mad : m_mad + load_m,
                            (k_block_idx % sf_tiles) * pairs + sf_start : (k_block_idx % sf_tiles) * pairs + sf_start + mk // 64,
                        ],
                        l0_sfa[slot, 0:load_m, 0 : mk // 64],
                    )
                    T.copy(l1_sfb[(k_block_idx // sf_tiles) % scale_stages, 0:actual_n, (k_block_idx % sf_tiles) * pairs + sf_start : (k_block_idx % sf_tiles) * pairs + sf_start + mk // 64], l0_sfb[slot, 0:actual_n, 0 : mk // 64])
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
    def mad_two_columns_deep_k(
        l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, k_block_idx, num_k_blocks, actual_m, actual_n, shared_mad=False
    ):
        """Feed two 128-column weight tiles from the same activation tile."""
        kslot = k_block_idx % 3
        sfslot = (k_block_idx // sf_tiles) % scale_stages
        s0 = (k_block_idx % sf_tiles) * pairs
        for m_tile in T.Unroll(bm // mm, explicit=True):
            m0 = m_tile * mm
            if m0 < actual_m:
                mlen = T.min(mm, actual_m - m0)
                a_slot = T.Select(actual_m > mm, m_tile, k_block_idx % 2)
                for sn in T.Unroll(2, explicit=True):
                    n0 = sn * (bn // 2)
                    if not direct_epilogue:
                        T.ascend_wait_flag("M_MTE1", sn)
                    if sn == 0:
                        T.copy(l1a[kslot, m0 : m0 + mlen, 0:bk], l0a[a_slot, 0:mlen, 0:bk])
                        T.copy(l1_sfa[sfslot, m0 : m0 + mlen, s0 : s0 + pairs], l0_sfa[a_slot, 0:mlen, 0:pairs])
                    if direct_epilogue:
                        T.ascend_wait_flag("M_MTE1", sn)
                    T.copy(l1b[k_block_idx % (3 if shared_mad else weight_stages), n0 : n0 + bn // 2, 0:bk], l0b[sn, 0 : bn // 2, 0:bk])
                    T.copy(l1_sfb[sfslot, n0 : n0 + bn // 2, s0 : s0 + pairs], l0_sfb[sn, 0 : bn // 2, 0:pairs])
                    T.ascend_set_flag("MTE1_M", sn)
                    T.ascend_wait_flag("MTE1_M", sn)
                    T.gemm_blockscaled(
                        l0a[a_slot, 0:mlen, 0:bk],
                        l0b[sn, 0 : bn // 2, 0:bk],
                        l0c[m_tile, sn, 0:mlen, 0 : bn // 2],
                        transpose_B=True,
                        clear_accum=k_block_idx == 0,
                        unit_flag_ctrl=T.Select(k_block_idx + 1 == num_k_blocks, 3, 2),
                        SFA=l0_sfa[a_slot, 0:mlen, 0:pairs],
                        SFB=l0_sfb[sn, 0 : bn // 2, 0:pairs],
                    )
                    T.ascend_set_flag("M_MTE1", sn)

    @T.macro
    def mad_two_columns_full_m(
        l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, k_block_idx, num_k_blocks, actual_m, actual_n, shared_mad=False
    ):
        """Feed two 128-column weight tiles from the same activation tile."""
        kslot = k_block_idx % 3
        sfslot = (k_block_idx // sf_tiles) % scale_stages
        for kt in T.serial(bk // mk):
            k0 = kt * mk
            so = (k_block_idx % sf_tiles) * pairs + k0 // 64
            for sn in T.Unroll(2, explicit=True):
                n0 = sn * (bn // 2)
                # With two N halves both consumers of the previous L0A
                # slot have retired by the next use of this K stage.
                if not direct_epilogue:
                    T.ascend_wait_flag("M_MTE1", sn)
                if sn == 0:
                    T.copy(l1a[kslot, 0:actual_m, k0 : k0 + mk], l0a[kt, 0:actual_m, :])
                    T.copy(l1_sfa[sfslot, 0:actual_m, so : so + mk // 64], l0_sfa[kt, 0:actual_m, :])
                if direct_epilogue:
                    T.ascend_wait_flag("M_MTE1", sn)
                T.copy(l1b[k_block_idx % (3 if shared_mad else weight_stages), n0 : n0 + bn // 2, k0 : k0 + mk], l0b[sn, :, 0:mk])
                T.copy(l1_sfb[sfslot, n0 : n0 + bn // 2, so : so + mk // 64], l0_sfb[sn, :, 0:mk // 64])
                T.ascend_set_flag("MTE1_M", sn)
                T.ascend_wait_flag("MTE1_M", sn)
                T.gemm_blockscaled(
                    l0a[kt, 0:actual_m, :],
                    l0b[sn, :, 0:mk],
                    l0c[0, sn, 0:actual_m, :],
                    transpose_B=True,
                    clear_accum=k_block_idx == 0 and kt == 0,
                    unit_flag_ctrl=T.Select(k_block_idx + 1 == num_k_blocks and kt + 1 == bk // mk, 3, 2),
                    SFA=l0_sfa[kt, 0:actual_m, :],
                    SFB=l0_sfb[sn, :, 0:mk // 64],
                )
                T.ascend_set_flag("M_MTE1", sn)

    if wide_rows:
        mad_block = mad_two_columns_full_m
    elif split_columns:
        mad_block = mad_two_columns_deep_k
    else:
        mad_block = compute_k_block

    @T.macro
    def quantize_fp8(values, output, scales, rows_arg, row0=0, quant_offset=0):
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
                    T.simd.vsts(output_bytes[quant_offset + row0 + row, group * 128], T.simd.vpack(compact), mask_fp8, "NORM_B8")

    @T.macro
    def swiglu_quant(L2Y, ep_ub, silu_ub, out_ub, sf_ub, L2X, L2ASF, m_idx, n_idx, actual_m, valid_m, clamp_value, shared_phase=False):
        """Quantize BF16 Fixpipe output and publish the Linear2 input tile."""
        staged_ep = direct_epilogue and (not shared_phase or shared_slabs)
        # Keep shared quantization above the single-slab BF16 window.
        # Routed SwiGLU runs on AIV1 between DMA phases.
        if direct_epilogue and defer_shared_linear2:
            quant_offset = dispatch_limit * 4 // (bn // 2)
        elif direct_epilogue and shared_phase:
            quant_offset = 4 * _EP_ROWS
        else:
            quant_offset = 0
        j = n_idx // bn
        for m_tile in T.Unroll(bm // mm, explicit=True):
            m_mad = m_tile * mm
            if m_mad < actual_m:
                eff_m = T.min(actual_m - m_mad, mm)
                if staged_ep:
                    T.ascend_wait_flag("MTE3_V", 4)
                for eh in range(mm // _EP_ROWS):
                    eh_rows = T.min(T.max(eff_m - eh * _EP_ROWS, 0), _EP_ROWS)
                    if eh_rows > 0:
                        ep_offset = m_tile * mm if staged_ep else 0
                        event = _EV_EP + m_tile * 2 if staged_ep else _EV_EP
                        # One ready/release epoch per physical ep_ub slab.  The
                        # release also orders this AIV's silu/out/sf staging.
                        if cooperative_ep and not shared_phase and not direct_epilogue:
                            # The last weight transfer can still be reading this shared UB slot.
                            T.ascend_pipe_barrier("PIPE_ALL")
                            src = m_idx + m_mad + eh * _EP_ROWS
                            T.copy(L2Y[src : src + eh_rows, n_idx : n_idx + bn], ep_ub[0:eh_rows, 0:bn],
                                   l2_cache_ctrl="NORMAL_LV")
                            T.ascend_set_flag("MTE2_V", 6)
                            T.ascend_wait_flag("MTE2_V", 6)
                        else:
                            T.ascend_cross_core_wait_flag(4, "PIPE_V", event)
                        for rh in range(_EP_ROWS // _SILU_ROWS):
                            rh0 = eh * _EP_ROWS + rh * _SILU_ROWS
                            rh_rows = T.min(T.max(T.min(valid_m - m_mad, eff_m) - rh0, 0), _SILU_ROWS)
                            rr0 = rh * _SILU_ROWS
                            with T.SimdVF():
                                cvec_lo = T.simd.vdup(-clamp_value, "float32")
                                cvec_hi = T.simd.vdup(clamp_value, "float32")
                                one = T.simd.vdup(1.0, "float32")
                                for r in T.serial(rh_rows):
                                    for half in range(2):
                                        gate = T.simd.vcvt(T.simd.vld(ep_ub[ep_offset + rr0 + r, half * 64], dist="UNPK_B16"), "float32", part=0)
                                        up = T.simd.vcvt(T.simd.vld(ep_ub[ep_offset + rr0 + r, bn // 2 + half * 64], dist="UNPK_B16"), "float32", part=0)
                                        gate = T.simd.vmin(T.simd.vmax(gate, cvec_lo), cvec_hi)
                                        up = T.simd.vmin(T.simd.vmax(up, cvec_lo), cvec_hi)
                                        silu = T.simd.vdiv(gate, T.simd.vadd(T.simd.vexp(T.simd.vneg(gate)), one))
                                        T.simd.vsts(silu_ub[r, half * 64], T.simd.vcvt(T.simd.vmul(silu, up), "bfloat16"), dist="PK_B32")
                            quantize_fp8(silu_ub, out_ub, sf_ub, rh_rows, row0=rh0, quant_offset=quant_offset)
                        if staged_ep or not cooperative_ep or shared_phase:
                            T.ascend_cross_core_set_flag(4, "PIPE_V", event)
                if staged_ep:
                    T.ascend_set_flag("V_MTE3", 4)
                    T.ascend_wait_flag("V_MTE3", 4)
                else:
                    T.ascend_pipe_barrier("PIPE_ALL")
                T.copy(out_ub[quant_offset:quant_offset + eff_m, 0 : bn // 2], L2X[m_idx + m_mad : m_idx + m_mad + eff_m, j * (bn // 2) : (j + 1) * (bn // 2)])
                T.copy(
                    sf_ub[0 : bn // 2 // 64, 0:eff_m],
                    L2ASF[j * (bn // 2 // 64) : (j + 1) * (bn // 2 // 64), m_idx + m_mad : m_idx + m_mad + eff_m],
                )
                if staged_ep:
                    T.ascend_set_flag("MTE3_V", 4)
                else:
                    T.ascend_pipe_barrier("PIPE_ALL")

    @T.macro
    def shared_cube(linear, bx, num_tokens, A, ASF, W, WSF, ShY, l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, ep_ub):
        """Accumulate one local FP8 shared layer using the routed MAD and its L0 buffers."""
        ntiles = (2 * i if linear == 1 else h) // bn
        kblocks = (h if linear == 1 else i) // bk
        for tile in T.serial(bx, T.ceildiv(num_tokens, shared_tile_m) * ntiles, blocks):
            m0 = tile // ntiles * shared_tile_m
            n0 = tile % ntiles * bn
            valid = T.min(num_tokens - m0, shared_tile_m)
            aligned_m = T.max(T.min(T.ceildiv(valid, 32) * 32, bm), 32) if direct_epilogue else T.ceildiv(valid, 32) * 32
            for kb in T.serial(kblocks):
                k_start = kb * bk
                slot = kb % 3
                scale_slot = (kb // sf_tiles) % scale_stages
                if prefetch_shared:
                    T.ascend_wait_flag("MTE1_MTE2", slot)
                    if linear == 1:
                        T.copy(A[rank, m0 : m0 + valid, k_start : k_start + bk], l1a[slot, 0:valid, 0:bk])
                    else:
                        T.copy(A[m0 : m0 + valid, k_start : k_start + bk], l1a[slot, 0:valid, 0:bk])
                    if kb % sf_tiles == 0:
                        T.ascend_wait_flag("MTE1_MTE2", 3 + scale_slot)
                        chunk = T.min(sf_tiles, kblocks - kb) * pairs
                        if linear == 1:
                            T.copy(ASF[rank, m0 : m0 + valid, kb * pairs : kb * pairs + chunk], l1_sfa[scale_slot, 0:valid, 0:chunk])
                        else:
                            T.copy(ASF[kb * pairs : kb * pairs + chunk, m0 : m0 + valid], l1_sfa[scale_slot, 0:valid, 0:chunk], transpose=True)
                        if blocked_scales:
                            T.copy(WSF[n0 // bn, kb * pairs : kb * pairs + chunk, :], l1_sfb[scale_slot, 0:bn, 0:chunk], transpose=True, l2_cache_ctrl="NORMAL_LV")
                        else:
                            T.copy(WSF[n0 : n0 + bn, kb * pairs : kb * pairs + chunk], l1_sfb[scale_slot, 0:bn, 0:chunk], l2_cache_ctrl="NORMAL_LV")
                    T.copy(W[n0 : n0 + bn, k_start : k_start + bk], l1b[slot, 0:bn, 0:bk], l2_cache_ctrl="NORMAL_LV")
                    T.ascend_set_flag("MTE2_MTE1", slot)
                    T.ascend_wait_flag("MTE2_MTE1", slot)
                    mad_block(l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, kb, kblocks, aligned_m, bn, shared_mad=True)
                    if kb % sf_tiles == sf_tiles - 1 or kb + 1 == kblocks:
                        T.ascend_set_flag("MTE1_MTE2", 3 + scale_slot)
                    T.ascend_set_flag("MTE1_MTE2", slot)
                else:
                    scale_offset = kb % sf_tiles * pairs
                    if linear == 1:
                        T.copy(A[rank, m0 : m0 + valid, k_start : k_start + bk], l1a[slot, 0:valid, 0:bk])
                        T.copy(
                            ASF[rank, m0 : m0 + valid, kb * pairs : (kb + 1) * pairs],
                            l1_sfa[scale_slot, 0:valid, scale_offset : scale_offset + pairs],
                        )
                    else:
                        T.copy(A[m0 : m0 + valid, k_start : k_start + bk], l1a[slot, 0:valid, 0:bk])
                        T.copy(
                            ASF[kb * pairs : (kb + 1) * pairs, m0 : m0 + valid],
                            l1_sfa[scale_slot, 0:valid, scale_offset : scale_offset + pairs],
                            transpose=True,
                        )
                    T.copy(W[n0 : n0 + bn, k_start : k_start + bk], l1b[kb % weight_stages, 0:bn, 0:bk])
                    if blocked_scales:
                        T.copy(WSF[n0 // bn, kb * pairs : (kb + 1) * pairs, :], l1_sfb[scale_slot, 0:bn, scale_offset : scale_offset + pairs], transpose=True)
                    else:
                        T.copy(WSF[n0 : n0 + bn, kb * pairs : (kb + 1) * pairs], l1_sfb[scale_slot, 0:bn, scale_offset : scale_offset + pairs])
                    T.ascend_set_flag("MTE2_MTE1", 6)
                    T.ascend_wait_flag("MTE2_MTE1", 6)
                    mad_block(l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, kb, kblocks, aligned_m, bn)
                    T.ascend_set_flag("MTE1_MTE2", 6)
                    T.ascend_wait_flag("MTE1_MTE2", 6)
            if direct_epilogue and not wide_rows and kblocks % 2 == 1:
                T.ascend_set_flag("M_MTE1", 2)
                T.ascend_wait_flag("M_MTE1", 2)
            if linear == 1:
                for slab in T.serial(T.ceildiv(valid, _EP_ROWS)):
                    event = _EV_EP + 2 * slab if shared_slabs else _EV_EP
                    offset = slab * _EP_ROWS if shared_slabs else 0
                    m = slab * _EP_ROWS
                    length = T.min(_EP_ROWS, aligned_m - m)
                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", event)
                    for nt in T.Unroll(bn // mad_cols, explicit=True):
                        col = nt * mad_cols
                        T.copy(
                            l0c[0, nt, m : m + length, 0:mad_cols],
                            ep_ub[offset:offset + length, col : col + mad_cols],
                            l0_pitch=aligned_m // 16,
                            unit_flag_ctrl=3,
                            sub_blockid=0,
                        )
                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", event)
            else:
                for nt in T.Unroll(bn // mad_cols, explicit=True):
                    col = n0 + nt * mad_cols
                    T.copy(
                        l0c[0, nt, 0:valid, 0:mad_cols],
                        ShY[m0 : m0 + valid, col : col + mad_cols],
                        l0_pitch=aligned_m // 16,
                        unit_flag_ctrl=3,
                    )
            T.ascend_set_flag("FIX_M", 0)
            T.ascend_wait_flag("FIX_M", 0)


    @T.macro
    def finish_shared_linear2(bx, num_tokens, ShX, ShSF, S2W, S2SF, ShY, l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, ep_ub):
        """Acquire quantized shared activations and return the FP8 weight stages."""
        T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", _EV_LINEAR1_READY)
        shared_cube(2, bx, num_tokens, ShX, ShSF, S2W, S2SF, ShY, l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, ep_ub)
        T.ascend_cross_core_set_flag(4, "PIPE_FIX", _EV_EP)

    @T.macro
    def run_shared_gemms(
        bx, num_tokens, X, XSF, S1W, S1SF, S2W, S2SF, ShX, ShSF, ShY, l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, ep_ub
    ):
        """Hand L1B to the two FP8 GEMMs and wait for their SwiGLU epilogue."""
        T.ascend_cross_core_set_flag(4, "PIPE_S", _EV_METADATA)
        shared_cube(1, bx, num_tokens, X, XSF, S1W, S1SF, ShY, l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, ep_ub)
        T.ascend_cross_core_wait_flag(4, "PIPE_S", _EV_EP)
        if shared_slabs:
            # Drain event 7 before the routed weight pipeline reuses it.
            T.ascend_cross_core_wait_flag(4, "PIPE_S", _EV_EP + 2)
        if not defer_shared:
            finish_shared_linear2(bx, num_tokens, ShX, ShSF, S2W, S2SF, ShY, l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, ep_ub)


    @T.macro
    def finish_shared_epilogue(Flags, Trace, tr_ub, bx, seq, ShX, ShSF, ShY):
        if grouped_shared and not direct_epilogue:
            acquire_shared(Flags, Trace, tr_ub, bx, 2 * seq - 1, [ShX, ShSF])
        T.ascend_cross_core_set_flag(4, "PIPE_S", _EV_LINEAR1_READY)
        T.ascend_cross_core_wait_flag(4, "PIPE_S", _EV_EP)
        if not direct_epilogue:
            if grouped_shared:
                publish_shared(Flags, Trace, tr_ub, bx, 2 * seq, [ShY])
            else:
                join(Flags, Trace, tr_ub, bx, 2 * seq, shared_barrier, [ShY])

    @T.macro
    def run_shared_epilogue(
        bx,
        num_tokens,
        seq,
        ctx,
        Flags,
        Trace,
        tr_ub,
        X,
        XSF,
        TopkIdx,
        TopkW,
        Combine,
        ShX,
        ShSF,
        ShY,
        ep_ub,
        silu_ub,
        out_ub,
        sf_ub,
        clamp_value,
    ):
        """Publish shared activations before Linear2 and its output before reduction."""
        T.ascend_cross_core_wait_flag(4, "PIPE_S", _EV_METADATA)
        T.ascend_cross_core_set_flag(4, "PIPE_V", _EV_EP)
        if shared_slabs:
            T.ascend_cross_core_set_flag(4, "PIPE_V", _EV_EP + 2)
            T.ascend_set_flag("MTE3_V", 4)
        ntiles = 2 * i // bn
        for tile in T.serial(bx, T.ceildiv(num_tokens, shared_tile_m) * ntiles, blocks):
            m0 = tile // ntiles * shared_tile_m
            valid = T.min(num_tokens - m0, shared_tile_m)
            swiglu_quant(ShY, ep_ub, silu_ub, out_ub, sf_ub, ShX, ShSF, m0, tile % ntiles * bn, valid, valid, clamp_value, shared_phase=True)
        if shared_slabs:
            T.ascend_wait_flag("MTE3_V", 4)
        if direct_epilogue:
            with phase_scope(
                ctx, bx, remote=False, windows={"x": X, "xsf": XSF, "topk": TopkIdx, "topkw": TopkW, "combine": Combine, "flags": Flags}
            ):
                shared_producers = min(blocks, ((t + shared_tile_m - 1) // shared_tile_m) * ntiles)
                T.ascend_pipe_barrier("PIPE_ALL")
                if bx < shared_producers:
                    store_flag(Flags, shared_barrier + bx, 2 * seq - 1, [ShX, ShSF])
                wait_group(Flags, Trace, tr_ub, bx, shared_barrier, shared_producers, 2 * seq - 1, [ShX, ShSF])
            finish_shared_epilogue(Flags, Trace, tr_ub, bx, seq, ShX, ShSF, ShY)
        else:
            with phase_scope(
                ctx, bx, remote=False, windows={"x": X, "xsf": XSF, "topk": TopkIdx, "topkw": TopkW, "combine": Combine, "flags": Flags}
            ):
                if grouped_shared:
                    publish_shared(Flags, Trace, tr_ub, bx, 2 * seq - 1, [ShX, ShSF])
                else:
                    join(Flags, Trace, tr_ub, bx, 2 * seq - 1, shared_barrier, [ShX, ShSF])
                if not defer_shared:
                    finish_shared_epilogue(Flags, Trace, tr_ub, bx, seq, ShX, ShSF, ShY)

    @T.macro
    def mad_narrow(
        l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, k_block_idx, num_k_blocks, actual_m
    ):
        """Feed two 128-column weight tiles from the same activation tile."""
        kslot = k_block_idx % 3
        sfslot = (k_block_idx // sf_tiles) % scale_stages
        s0 = (k_block_idx % sf_tiles) * pairs
        a_slot = k_block_idx % 2
        for sn in T.Unroll(2, explicit=True):
            n0 = sn * (bn // 2)
            if sn == 0:
                T.copy(l1a[kslot, 0:actual_m, 0:bk], l0a[a_slot, 0:actual_m, 0:bk])
                T.copy(l1_sfa[sfslot, 0:actual_m, s0 : s0 + pairs], l0_sfa[a_slot, 0:actual_m, 0:pairs])
            T.ascend_wait_flag("M_MTE1", sn)
            T.copy(l1b[k_block_idx % weight_stages, n0 : n0 + bn // 2, 0:bk], l0b[sn, 0 : bn // 2, 0:bk])
            T.copy(l1_sfb[sfslot, n0 : n0 + bn // 2, s0 : s0 + pairs], l0_sfb[sn, 0 : bn // 2, 0:pairs])
            T.ascend_set_flag("MTE1_M", sn)
            T.ascend_wait_flag("MTE1_M", sn)
            T.gemm_blockscaled(
                l0a[a_slot, 0:actual_m, 0:bk],
                l0b[sn, 0 : bn // 2, 0:bk],
                l0c[0, sn, 0:actual_m, 0 : bn // 2],
                transpose_B=True,
                clear_accum=k_block_idx == 0,
                unit_flag_ctrl=T.Select(k_block_idx + 1 == num_k_blocks, 3, 2),
                SFA=l0_sfa[a_slot, 0:actual_m, 0:pairs],
                SFB=l0_sfb[sn, 0 : bn // 2, 0:pairs],
            )
            T.ascend_set_flag("M_MTE1", sn)

    @T.macro
    def routed_k_loop(small, linear, W, WSF, A, ASF, m_idx, n_idx, g, num_k_blocks, actual_m, actual_n, l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c):
        for k_block_idx in T.serial(num_k_blocks):
            wslot = k_block_idx % 3
            weight_slot = (k_block_idx // 2) % 2 if split_weights else wslot
            bank = (k_block_idx % 2) * 16 if split_weights else 0
            w4_ready = _EV_W4_READY + bank + weight_slot * (_EV_W4_READY_1 - _EV_W4_READY)
            w4_free = _EV_W4_FREE + bank + weight_slot * (_EV_W4_FREE_1 - _EV_W4_FREE)
            T.ascend_wait_flag("MTE1_MTE2", wslot)
            k_idx = k_block_idx * bk
            T.copy(A[m_idx : m_idx + actual_m, k_idx : k_idx + bk], l1a[wslot, 0:actual_m, 0:bk], l2_cache_ctrl=activation_cache)
            sfs = (k_block_idx // sf_tiles) % scale_stages
            if k_block_idx % sf_tiles == 0:
                T.ascend_wait_flag("MTE1_MTE2", 3 + sfs)
                chunk = T.min(sf_tiles, num_k_blocks - k_block_idx) * pairs
                if linear == 1:
                    T.copy(ASF[m_idx : m_idx + actual_m, k_block_idx * pairs : k_block_idx * pairs + chunk], l1_sfa[sfs, 0:actual_m, 0:chunk], l2_cache_ctrl=activation_cache)
                else:
                    T.copy(ASF[k_block_idx * pairs : k_block_idx * pairs + chunk, m_idx : m_idx + actual_m], l1_sfa[sfs, 0:actual_m, 0:chunk], transpose=True, l2_cache_ctrl=activation_cache)
                if blocked_scales:
                    T.copy(WSF[g, n_idx // bn, k_block_idx * pairs : k_block_idx * pairs + chunk, :], l1_sfb[sfs, 0:actual_n, 0:chunk], transpose=True)
                else:
                    T.copy(WSF[g, n_idx : n_idx + actual_n, k_block_idx * pairs : k_block_idx * pairs + chunk], l1_sfb[sfs, 0:actual_n, 0:chunk])
            T.ascend_set_flag("MTE2_MTE1", wslot)
            T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", w4_ready)
            T.ascend_wait_flag("MTE2_MTE1", wslot)
            if small:
                mad_narrow(l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, k_block_idx, num_k_blocks, actual_m)
            else:
                mad_block(l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, k_block_idx, num_k_blocks, actual_m, actual_n)
            # MTE1 has finished reading this L1 slot.  The final MAD and
            # L0C drain use UnitFlag mode 3, so no whole-pipe drain is needed.
            if k_block_idx % sf_tiles == sf_tiles - 1 or k_block_idx == num_k_blocks - 1:
                T.ascend_set_flag("MTE1_MTE2", 3 + sfs)
            T.ascend_set_flag("MTE1_MTE2", wslot)
            T.ascend_cross_core_set_flag(4, "PIPE_MTE1", w4_free)

    def column_tile(work, row_base, end_row):
        mtiles = T.ceildiv(end_row - row_base, bm)
        return work % mtiles, work // mtiles * bn

    @T.macro
    def balanced_tile(m_tile, row_base, end_row):
        """Use the same aligned split for Cube, weight supply and SwiGLU."""
        stride_m = T.alloc_var("int32", init=bm)
        rows_in_expert = end_row - row_base
        # Distribute whole 16-row groups across the existing tiles. The
        # first extra tiles get one additional group, so the aligned
        # lengths differ by at most one group even with many M tiles.
        if column_first:
            mtiles = T.max(T.ceildiv(rows_in_expert, bm), 1)
            quanta = T.ceildiv(rows_in_expert, row_granule)
            full = quanta // mtiles
            extra = quanta % mtiles
            stride_m = (full + T.Cast("int32", m_tile < extra)) * row_granule
            m_idx = row_base + (m_tile * full + T.min(m_tile, extra)) * row_granule
        else:
            if rows_in_expert > bm and rows_in_expert < 2 * bm:
                stride_m = T.ceildiv(rows_in_expert, 2 * row_granule) * row_granule
            m_idx = row_base + m_tile * stride_m
        groups = T.ceildiv(T.min(end_row - m_idx, stride_m), row_granule)
        actual_m = T.min(T.max(groups, 1), bm // row_granule) * row_granule
        return m_idx, actual_m

    @T.macro
    def aic_linear(
        linear, wave, bx, seq, W, WSF, A, ASF, L2Y, Grouped,
        l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, ep_ub, a128, sf128,
    ):
        """AIC scheduler shared by Linear1 and Linear2; no comm T.wait here."""
        shape_n = 2 * i if linear == 1 else h
        kdim = h if linear == 1 else i
        ntiles = shape_n // bn
        tile = T.alloc_var("int32", init=bx % group_width if grouped_cores else bx)
        first = wave * wave_size + (bx // group_width * experts_per_group if grouped_cores else 0)
        row_base = T.alloc_var("int32", init=0)
        if first > 0 and first < e:
            row_base = T.ceildiv(Grouped[first - 1], bm) * bm
        for group_idx in T.serial(T.max(T.min(e - first, experts_per_group if grouped_cores else wave_size), 0)):
            g = first + group_idx
            end_row = Grouped[g]
            tiles = T.ceildiv(end_row - row_base, bm) * ntiles
            while tile < tiles:
                if column_first:
                    m_tile_idx, n_idx = column_tile(tile, row_base, end_row)
                    m_idx, actual_m = balanced_tile(m_tile_idx, row_base, end_row)
                elif balance_rows:
                    m_idx, actual_m = balanced_tile(tile // ntiles, row_base, end_row)
                    n_idx = tile % ntiles * bn
                else:
                    m_idx = row_base + tile // ntiles * bm
                    n_idx = tile % ntiles * bn
                    actual_m = T.min(T.ceildiv(end_row - m_idx, row_granule) * row_granule, bm)
                    if direct_epilogue:
                        actual_m = T.max(actual_m, row_granule)
                actual_n = bn
                # Acquire the sole L0C/Fixpipe destination before issuing MAD work.
                if linear == 1 and not cooperative_ep:
                    T.ascend_cross_core_wait_flag(4, "PIPE_M", _EV_EP)
                num_k_blocks = kdim // bk
                if dynamic_m and actual_m <= mm:
                    routed_k_loop(True, linear, W, WSF, A, ASF, m_idx, n_idx, g, num_k_blocks, actual_m, actual_n, l1a, l1b, l1_sfa, l1_sfb, a128, l0b, sf128, l0_sfb, l0c)
                else:
                    routed_k_loop(False, linear, W, WSF, A, ASF, m_idx, n_idx, g, num_k_blocks, actual_m, actual_n, l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c)
                if direct_epilogue and kdim // bk % 2 == 1 and (not wide_rows or actual_m <= mm):
                    # On an odd K tail the next tile also starts on L0A0.
                    # M_MTE1[0] covers only the first N half of its last use.
                    T.ascend_set_flag("M_MTE1", 2)
                    T.ascend_wait_flag("M_MTE1", 2)
                for m_tile in T.Unroll(bm // mm, explicit=True):
                    m_mad = m_tile * mm
                    if m_mad < actual_m:
                        eff_m = T.min(actual_m - m_mad, mm)
                        mad_load_m = T.ceildiv(eff_m, row_granule) * row_granule
                        if linear == 1 and direct_epilogue:
                            # The AIV1 flag bank is offset by 16. Each M half
                            # gets its own empty/full handshake, including the tail.
                            block_m0 = m_mad if wide_rows else 0
                            event = 16 + _EV_EP + m_tile * 2
                            T.ascend_cross_core_wait_flag(4, "PIPE_FIX", event)
                            for nt in T.Unroll(bn // mad_cols, explicit=True):
                                col = nt * mad_cols
                                T.copy(
                                    l0c[0 if wide_rows else m_tile, nt, block_m0 : block_m0 + mad_load_m, 0:mad_cols],
                                    ep_ub[m_mad : m_mad + mad_load_m, col : col + mad_cols],
                                    l0_pitch=(actual_m if wide_rows else mad_load_m) // 16,
                                    unit_flag_ctrl=3,
                                    sub_blockid=1,
                                )
                            T.ascend_cross_core_set_flag(4, "PIPE_FIX", event)
                        elif linear == 1 and not cooperative_ep:
                            for eh in range(mm // _EP_ROWS):
                                eh_rows = T.min(T.max(eff_m - eh * _EP_ROWS, 0), _EP_ROWS)
                                if eh_rows > 0:
                                    load_m = T.ceildiv(eh_rows, row_granule) * row_granule
                                    # The tile-entry acquire covers its first slab;
                                    # every later slab needs the previous epilogue release.
                                    if m_tile > 0 or eh > 0:
                                        T.ascend_cross_core_wait_flag(4, "PIPE_FIX", _EV_EP)
                                    for nt in T.Unroll(bn // mad_cols, explicit=True):
                                        col = nt * mad_cols
                                        m0 = (m_mad if wide_rows else 0) + eh * _EP_ROWS
                                        T.copy(
                                            l0c[0 if wide_rows else m_tile, nt, m0 : m0 + load_m, 0:mad_cols],
                                            ep_ub[0:load_m, col : col + mad_cols],
                                            l0_pitch=(actual_m if wide_rows else mad_load_m) // 16,
                                            unit_flag_ctrl=3,
                                            sub_blockid=0,
                                        )
                                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", _EV_EP)
                        else:
                            if not wide_rows or m_tile == 0:
                                length = actual_m if wide_rows else eff_m
                                for nt in T.Unroll(bn // mad_cols, explicit=True):
                                    col = n_idx + nt * mad_cols
                                    T.copy(
                                        l0c[0 if wide_rows else m_tile, nt, 0:length, 0:mad_cols],
                                        L2Y[m_idx + m_mad : m_idx + m_mad + length, col : col + mad_cols],
                                        l0_pitch=(actual_m if wide_rows else mad_load_m) // 16,
                                        unit_flag_ctrl=3,
                                    )
                if cooperative_ep and linear == 1 and not direct_epilogue:
                    # Alternate events 5 and 15 so AIV0 can supply the next tile before retiring this one.
                    # Reduction reuses event 15 after all epilogue events have been consumed.
                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", _EV_EP + 10 * ((tile // group_width) % 2))
                if dense_grid:
                    # A GM drain must finish before MAD reuses L0C. The UB path uses slab credits.
                    if cooperative_ep or linear == 2:
                        T.ascend_set_flag("FIX_M", 0)
                        T.ascend_wait_flag("FIX_M", 0)
                else:
                    T.ascend_pipe_barrier("PIPE_ALL")
                tile += group_width
            tile -= tiles
            row_base = T.ceildiv(end_row, bm) * bm

    @T.macro
    def retire_ep_tile(side, work, row_base, end_row, ntiles, wave, bx, seq, Flags, L2Y,
                       ep_ub, silu_ub, out_ub, sf_ub, L2X, L2ASF, clamp_value):
        step = work // group_width
        epoch = (seq * (e + 1) + wave) * (cap // bm + 1) * ntiles + (row_base // bm * ntiles if share_experts else 0) + step + 1
        if side == 0:
            # Wait on the scalar pipe before publishing Fixpipe completion to the other AIV.
            T.ascend_cross_core_wait_flag(4, "PIPE_S", _EV_EP + 10 * (step % 2))
            store_flag(Flags, ep_ready + bx, epoch, [L2Y])
        else:
            if not direct_epilogue:
                wait_flag(Flags, ep_ready + bx, epoch, [L2Y])
            if column_first:
                m_tile_idx, n_idx = column_tile(work, row_base, end_row)
                m_idx, actual_m = balanced_tile(m_tile_idx, row_base, end_row)
            elif balance_rows:
                m_idx, actual_m = balanced_tile(work // ntiles, row_base, end_row)
                n_idx = work % ntiles * bn
            else:
                m_idx = row_base + work // ntiles * bm
                n_idx = work % ntiles * bn
                actual_m = T.min(T.ceildiv(end_row - m_idx, row_granule) * row_granule, bm)
                if direct_epilogue:
                    actual_m = T.max(actual_m, row_granule)
            swiglu_quant(L2Y, ep_ub, silu_ub, out_ub, sf_ub, L2X, L2ASF, m_idx, n_idx,
                         actual_m, end_row - m_idx, clamp_value)

    @T.macro
    def vector_linear(Flags, seq, L2Y, side, linear, wave, bx, W, Grouped, l1b, ub_fp4, ub_fp8, L2X, L2ASF, ep_ub, silu_ub, out_ub, sf_ub, clamp_value):
        """Supply weights and retire the epilogue for the same tiles as AIC."""
        shape_n = 2 * i if linear == 1 else h
        kdim = h if linear == 1 else i
        ntiles = shape_n // bn
        tile = T.alloc_var("int32", init=bx % group_width if grouped_cores else bx)
        first = wave * wave_size + (bx // group_width * experts_per_group if grouped_cores else 0)
        row_base = T.alloc_var("int32", init=0)
        if first > 0 and first < e:
            row_base = T.ceildiv(Grouped[first - 1], bm) * bm
        for group_idx in T.serial(T.max(T.min(e - first, experts_per_group if grouped_cores else wave_size), 0)):
            g = first + group_idx
            end_row = Grouped[g]
            tiles = T.ceildiv(end_row - row_base, bm) * ntiles
            while tile < tiles:
                if column_first:
                    m_tile_idx, n_idx = column_tile(tile, row_base, end_row)
                    m_idx, actual_m = balanced_tile(m_tile_idx, row_base, end_row)
                elif balance_rows:
                    m_idx, actual_m = balanced_tile(tile // ntiles, row_base, end_row)
                    n_idx = tile % ntiles * bn
                else:
                    m_idx = row_base + tile // ntiles * bm
                    n_idx = tile % ntiles * bn
                    actual_m = T.min(T.ceildiv(end_row - m_idx, row_granule) * row_granule, bm)
                    if direct_epilogue:
                        actual_m = T.max(actual_m, row_granule)
                count = (kdim // bk + 1 - side) // 2 if split_weights else kdim // bk
                for j in T.serial(0 if cooperative_ep and side == 1 else count):
                    k_block_idx = 2 * j + side if split_weights else j
                    wslot = j % 2 if split_weights else j % 3
                    w4_ready = _EV_W4_READY + wslot * (_EV_W4_READY_1 - _EV_W4_READY)
                    w4_free = _EV_W4_FREE + wslot * (_EV_W4_FREE_1 - _EV_W4_FREE)
                    if wait_before_expand:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", w4_free)
                    expand_weight(
                        W, g, n_idx, k_block_idx, l1b, ub_fp4, ub_fp8, w4_free,
                        end_row - row_base > bm if dense_grid else False,
                        m_tile_idx + 1 == T.ceildiv(end_row - row_base, bm) if column_first else False,
                    )
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", w4_ready)
                if linear == 1 and cooperative_ep:
                    if side == 1:
                        retire_ep_tile(side, tile, row_base, end_row, ntiles, wave, bx, seq, Flags, L2Y,
                                       ep_ub, silu_ub, out_ub, sf_ub, L2X, L2ASF, clamp_value)
                    elif not direct_epilogue:
                        if tile >= group_width:
                            retire_ep_tile(side, tile - group_width, row_base, end_row, ntiles, wave, bx, seq, Flags, L2Y,
                                           ep_ub, silu_ub, out_ub, sf_ub, L2X, L2ASF, clamp_value)
                        if tile + group_width >= tiles:
                            retire_ep_tile(side, tile, row_base, end_row, ntiles, wave, bx, seq, Flags, L2Y,
                                           ep_ub, silu_ub, out_ub, sf_ub, L2X, L2ASF, clamp_value)
                elif linear == 1 and side == 0:
                    # swiglu_quant waits and releases EP once per physical slab.
                    swiglu_quant(L2Y, ep_ub, silu_ub, out_ub, sf_ub, L2X, L2ASF, m_idx, n_idx, actual_m, end_row - m_idx, clamp_value)
                    T.ascend_pipe_barrier("PIPE_ALL")
                tile += group_width
            tile -= tiles
            row_base = T.ceildiv(end_row, bm) * bm

    @T.macro
    def finish_peer_ep(wave, bx, seq, Flags, L1W, Grouped, l1b, ub_fp4, ub_fp8, L2Y, L2X, L2ASF,
                       ep_ub, silu_ub, out_ub, sf_ub, clamp_value):
        if direct_epilogue:
            T.ascend_set_flag("MTE3_V", 4)
        vector_linear(Flags, seq, L2Y, 1, 1, wave, bx, L1W, Grouped, l1b, ub_fp4, ub_fp8, L2X, L2ASF,
                      ep_ub, silu_ub, out_ub, sf_ub, clamp_value)
        if direct_epilogue:
            T.ascend_wait_flag("MTE3_V", 4)
        T.ascend_pipe_barrier("PIPE_ALL")
        if direct_epilogue:
            epoch = seq * (e + 1) + wave
            store_flag(Flags, fl.numel + blocks + bx, epoch, [L2X, L2ASF])
            for q in T.serial(group_width):
                wait_flag(Flags, fl.numel + blocks + bx // group_width * group_width + q, epoch, [L2X, L2ASF])
            T.ascend_cross_core_set_flag(4, "PIPE_S", _EV_LINEAR1_READY)
        else:
            store_flag(Flags, ep_done + bx, seq * (e + 1) + wave, [L2X, L2ASF])

    @T.macro
    def dispatch_route(p, src, s, local_expert, slot, RecvX, RecvSF, Meta, RowOf, x_ub, sf_ub_row, cur_ub):
        row = cur_ub[local_expert]
        cur_ub[local_expert] = row + 1
        if compact_metadata:
            Meta[row // 4, row % 4] = (p << row_bits) + src * k + s
        else:
            Meta[row, 0] = p
            Meta[row, 1] = src * k + s
        if p == rank:
            RowOf[src, s] = row
        T.copy(x_ub[slot * h : (slot + 1) * h], RecvX[row, :])
        T.copy(sf_ub_row[slot * sf_pitch : slot * sf_pitch + h64], RecvSF[row, :])

    @T.macro
    def dispatch_token(p, tt, slot, t_begin, X, XSF, TopkIdx, RecvX, RecvSF, Meta, RowOf, x_ub, sf_ub_row, routes, cur_ub):
        src = t_begin + tt
        T.ascend_wait_flag("MTE3_MTE2", slot)
        if commrw or p == rank:
            T.copy(X[p, src, :], x_ub[slot * h : (slot + 1) * h])
            T.copy(XSF[p, src, :], sf_ub_row[slot * sf_pitch : slot * sf_pitch + h64])
        else:
            xoff = (p * t + src) * h
            soff = (p * t + src) * h64
            T.symm.get(x_ub[slot * h : (slot + 1) * h], T.peer("x", p)[xoff : xoff + h], sync=False)
            if h64 * 2 % 32 == 0:
                T.symm.get(sf_ub_row[slot * sf_pitch : slot * sf_pitch + h64], T.peer("xsf", p)[soff : soff + h64], sync=False)
            else:
                T.ascend_pipe_barrier("PIPE_ALL")
                for c in range(h64):
                    sf_ub_row[slot * sf_pitch + c] = T.symm.load(T.peer("xsf", p)[soff + c])
                T.ascend_pipe_barrier("PIPE_ALL")
        T.ascend_set_flag("MTE2_MTE3", slot)
        T.ascend_wait_flag("MTE2_MTE3", slot)
        if compact_routes:
            offset = route_base + p * route_pitch + tt * k
            local_count = routes[offset] >> 16
            for j in T.serial(local_count):
                entry = routes[offset + j] & 65535
                dispatch_route(p, src, entry % k, entry // k, slot, RecvX, RecvSF, Meta, RowOf, x_ub, sf_ub_row, cur_ub)
        else:
            for s in [*range(k)]:
                if cache_routes:
                    expert = routes[route_base + p * route_pitch + tt * k + s]
                elif commrw or p == rank:
                    expert = TopkIdx[p, t_begin + tt, s]
                else:
                    expert = T.symm.load(T.peer("topk", p)[(p * t + t_begin + tt) * k + s])
                if expert >= e0 and expert < e0 + e:
                    dispatch_route(p, src, s, expert - e0, slot, RecvX, RecvSF, Meta, RowOf, x_ub, sf_ub_row, cur_ub)
        T.ascend_set_flag("MTE3_MTE2", slot)

    @T.macro
    def push_wave(wave, bx, seq, Flags, Trace, tr_ub, Total, Grouped, Meta, L2Y, combine_ub):
        epoch = seq * (e + 1) + wave
        producer = bx // group_width * group_width if grouped_cores else 0
        wait_group(Flags, Trace, tr_ub, bx, fl.numel + 2 * blocks + producer, group_width, epoch, [L2Y])
        if not commrw:
            for slot in [*range(push_stages)]:
                T.ascend_set_flag("MTE3_MTE2", slot)
        # Combine remote rows; local rows remain in L2Y.
        first_expert = wave * wave_size + (bx // group_width * experts_per_group if grouped_cores else 0)
        last_expert = T.min(first_expert + (experts_per_group if grouped_cores else wave_size), e)
        for ee in T.serial(first_expert, T.max(first_expert, last_expert)):
            tot = Total[ee]
            if tot > 0:
                start_row = Grouped[ee] - tot
                row_offset = bx % group_width if grouped_cores else ((bx - start_row) % blocks + blocks) % blocks
                for rr in T.serial(T.max(T.ceildiv(tot - row_offset, group_width), 0)):
                    row = start_row + row_offset + rr * group_width
                    if compact_metadata:
                        owner = Meta[row // 4, row % 4]
                        p = owner >> row_bits
                    else:
                        p = Meta[row, 0]
                    if p != rank:
                        if compact_metadata:
                            dst = (owner & row_mask) * h
                        else:
                            dst = Meta[row, 1] * h
                        if not commrw:
                            slot = rr % push_stages
                            T.ascend_wait_flag("MTE3_MTE2", slot)
                            T.copy(L2Y[row, :], combine_ub[slot * h : (slot + 1) * h], l2_cache_ctrl="NOTALLOC_DROP" if dense_grid else None)
                            T.ascend_set_flag("MTE2_MTE3", slot)
                            T.ascend_wait_flag("MTE2_MTE3", slot)
                            for peer in peers:
                                if p == peer:
                                    T.symm.put(T.peer("combine", peer)[dst : dst + h], combine_ub[slot * h : (slot + 1) * h], sync=False, cache=4 if dense_grid else None)
                            T.ascend_set_flag("MTE3_MTE2", slot)
                        else:
                            T.put(p, "combine", dst * 2, L2Y[row, :])
        if not commrw:
            for slot in [*range(push_stages)]:
                T.ascend_wait_flag("MTE3_MTE2", slot)
        T.ascend_pipe_barrier("PIPE_ALL")
        if early_reduce and wave == prefix_wave:
            store_flag(Flags, fl.slot + rank * blocks + bx, seq, [L2Y])
            for peer in peers:
                T.signal(peer, fl.slot + rank * blocks + bx, seq)
                T.drain(peer)

    @T.macro
    def reduce_part(bx, side, num_tokens, TopkIdx, TopkW, RowOf, ZeroRow, L2Y, Combine, ShY, rows_ub, out_row, Y, prefix=False):
        rt = T.ceildiv(num_tokens, 2 * blocks)
        if cache_reduce:
            # The packed workspace is idle after the final push. Leave
            # the output row intact and fetch all three routing arrays.
            ids = T.view(out_row, (packed_stages * bn * bk // 8,), dtype="int32")
            coeffs = T.view(out_row, (packed_stages * bn * bk // 8,), dtype="float32")
            top_i = T.view(TopkIdx, (world * t * k,), dtype="int32")
            top_w = T.view(TopkW, (world * t * k,), dtype="float32")
            top_r = T.view(RowOf, (t * k,), dtype="int32")
            rb = T.min((rt * (2 * bx + side)) // row_align * row_align, t - reduce_rows)
            ib = (rank * t + rb) * k
            T.copy(top_i[ib : ib + reduce_words], ids[output_end : output_end + reduce_words])
            T.copy(top_w[ib : ib + reduce_words], coeffs[output_end + reduce_words : output_end + 2 * reduce_words])
            T.copy(top_r[rb * k : rb * k + reduce_words], ids[output_end + 2 * reduce_words : output_end + 3 * reduce_words])
            T.ascend_set_flag("MTE2_S", 6)
            T.ascend_wait_flag("MTE2_S", 6)
        T.ascend_set_flag("V_MTE2", 0)
        T.ascend_set_flag("MTE3_V", 0)
        # FP32 reduce with the original per-route topk weight;
        # only the final result is converted to BF16.
        for q in T.serial(rt):
            tt = rt * (2 * bx + side) + q
            if tt < num_tokens:
                # Both passes use the same predicate, including ignored routes.
                # AIV1 always reduces its own tokens once, after the last wave.
                eligible = T.alloc_var("bool", init=True)
                if early_reduce and side == 0:
                    for route_slot in T.Unroll(k, explicit=True):
                        route_id = TopkIdx[rank, tt, route_slot]
                        if route_id >= 0 and route_id % e >= prefix_experts:
                            eligible = False
                if not early_reduce or side == 1 or (eligible if prefix else not eligible):
                    wts = []
                    for s in [*range(k)]:
                        w_s = T.alloc_var("float32", init=0)
                        if cache_reduce:
                            if ids[output_end + (tt - rb) * k + s] >= 0:
                                w_s = coeffs[output_end + reduce_words + (tt - rb) * k + s]
                        else:
                            if TopkIdx[rank, tt, s] >= 0:
                                w_s = TopkW[rank, tt, s]
                        wts.append(w_s)
                    for c0 in T.serial(h // ch):
                        T.ascend_wait_flag("V_MTE2", 0)
                        for s in [*range(k)]:
                            expert = ids[output_end + (tt - rb) * k + s] if cache_reduce else TopkIdx[rank, tt, s]
                            if expert < 0:
                                T.copy(ZeroRow[c0 * ch : c0 * ch + ch], rows_ub[s * ch : (s + 1) * ch])
                            if expert >= 0:
                                if expert < e0 or expert >= e0 + e:
                                    T.copy(Combine[tt * k + s, c0 * ch : c0 * ch + ch], rows_ub[s * ch : (s + 1) * ch])
                                else:
                                    local_row = ids[output_end + 2 * reduce_words + (tt - rb) * k + s] if cache_reduce else RowOf[tt, s]
                                    T.copy(L2Y[local_row, c0 * ch : c0 * ch + ch], rows_ub[s * ch : (s + 1) * ch])
                        if with_shared:
                            T.copy(ShY[tt, c0 * ch:(c0 + 1) * ch], rows_ub[k * ch:(k + 1) * ch])
                        T.ascend_set_flag("MTE2_V", 0)
                        T.ascend_wait_flag("MTE2_V", 0)
                        T.ascend_wait_flag("MTE3_V", 0)
                        with T.SimdVF():
                            T.simd.mem_bar("VST_VLD")
                            cvt = T.simd.pset(32)
                            for c in range(ch // 64):
                                acc = T.simd.vmuls(T.simd.vcvt(T.simd.vld(rows_ub[c * 64], dist="UNPK_B16"), "float32", part=0), wts[0])
                                for s in [*range(1, k)]:
                                    acc = T.simd.vadd(
                                        acc,
                                        T.simd.vmuls(T.simd.vcvt(T.simd.vld(rows_ub[s * ch + c * 64], dist="UNPK_B16"), "float32", part=0), wts[s]),
                                    )
                                if with_shared:
                                    local = T.simd.vld(rows_ub[k * ch + c * 64], dist="UNPK_B16")
                                    acc = T.simd.vadd(acc, T.simd.vcvt(local, "float32", part=0))
                                T.simd.vsts(out_row[c * 64], T.simd.vcvt(acc, "bfloat16"), cvt, dist="PK_B32")
                        T.ascend_set_flag("V_MTE2", 0)
                        T.ascend_set_flag("V_MTE3", 0)
                        T.ascend_wait_flag("V_MTE3", 0)
                        T.copy(out_row[0:ch], Y[tt * h + c0 * ch : tt * h + c0 * ch + ch])

                        T.ascend_set_flag("MTE3_V", 0)
        T.ascend_wait_flag("V_MTE2", 0)
        T.ascend_wait_flag("MTE3_V", 0)
        T.ascend_pipe_barrier("PIPE_ALL")

    num_tokens = T.dynamic("num_tokens")

    @T.prim_func
    def main(
        X: T.Tensor((world, t, h), "float8_e4m3fn"),
        XSF: T.Tensor((world, t, h64), "int16"),
        TopkIdx: T.Tensor((world, t, k), "int32"),
        TopkW: T.Tensor((world, t, k), "float32"),
        Combine: T.Tensor((T.int64(t * k), h), "bfloat16"),
        Flags: T.Tensor((fl.manual_numel,), "int64"),
        ctx: T.Tensor((buf._get_ctx().shape[0],), "int64"),
        L1W: T.Tensor((e, 2 * i // bn, h // bk, bn * bk // 2), "int8"),
        L1SF: T.Tensor((e, 2 * i // bn, h64, bn) if blocked_scales else (e, 2 * i, h64), "int16"),
        L2W: T.Tensor((e, h // bn, i // bk, bn * bk // 2), "int8"),
        L2SF: T.Tensor((e, h // bn, i64, bn) if blocked_scales else (e, h, i64), "int16"),
        S1W: T.Tensor((2 * i, h), "float8_e4m3fn") if with_shared else None,
        S1SF: T.Tensor((2 * i // bn, h64, bn) if blocked_scales else (2 * i, h64), "int16") if with_shared else None,
        S2W: T.Tensor((h, i), "float8_e4m3fn") if with_shared else None,
        S2SF: T.Tensor((h // bn, i64, bn) if blocked_scales else (h, i64), "int16") if with_shared else None,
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
        TopkStage: T.Tensor((blocks, max(world - 1, 1) * rows, k), "int32"),
        TopkwStage: T.Tensor((blocks, max(world - 1, 1) * rows, k), "float32"),
        ZeroH: T.Tensor((h,), "float32"),
        ZeroRow: T.Tensor((h,), "bfloat16"),
        ShX: T.Tensor((t, i), "float8_e4m3fn") if with_shared else None,
        ShSF: T.Tensor((i64, t), "int16") if with_shared else None,
        ShY: T.Tensor((t, h), "bfloat16") if with_shared else None,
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
            l1b = T.alloc_l1((weight_stages, bn, bk), "float8_e4m3fn")
            l1_sfa = T.alloc_l1((scale_stages, bm, sf_tiles * pairs), "int16")
            l1_sfb = T.alloc_l1((scale_stages, bn, sf_tiles * pairs), "int16")
            ub_fp4 = T.alloc_shared((packed_stages, bn * bk // 2), "int8")
            ub_fp8 = T.alloc_shared((2, bn, bk), "float8_e4m3fn")
            T.annotate_layout({ub_fp8: make_ascend_compact_nz_layout(ub_fp8)})
            # On AIV0 the packed weight slots can be reused by Fixpipe after
            # the final MAD consumes the tile. AIV1 has its own private UB.
            if shared_slabs:
                ep_ub = T.view(ub_fp8, (bm, mn), dtype="bfloat16")
            else:
                ep_ub = T.view(ub_fp4, (packed_stages * bn * bk // (4 * mn), mn), dtype="bfloat16")
            silu_ub = T.alloc_shared((_SILU_ROWS, bn // 2), "bfloat16")
            if direct_epilogue:
                out_ub = T.view(ub_fp4, (packed_stages * bk, bn // 2), dtype="float8_e4m3fn")
            else:
                out_ub = T.alloc_shared((mm, bn // 2), "float8_e4m3fn")
            sf_ub = T.alloc_shared((bn // 2 // 64, mm), "int16")
            if pull_stages * h <= bn * bk:
                x_ub = T.view(ub_fp4, (packed_stages * bn * bk // 2,), dtype="float8_e4m3fn")
            else:
                x_ub = T.alloc_shared((pull_stages * h,), "float8_e4m3fn")
            sf_ub_row = T.alloc_shared((pull_stages * sf_pitch,), "int16")
            if push_stages * h <= bn * bk // 2:
                combine_ub = T.view(ub_fp4, (packed_stages * bn * bk // 4,), dtype="bfloat16")
            else:
                combine_ub = T.alloc_shared((push_stages * h,), "bfloat16")
            deferred_ub = T.alloc_shared((world,), "int32")
            wave_head = T.alloc_shared((world, nwaves), "int32") if wave_dispatch else None
            first_ub = T.alloc_shared((world,), "int32")
            if direct_epilogue:
                order_ub = T.view(ub_fp4, (packed_stages * bn * bk // 8,), dtype="int32")
                routes = T.view(ub_fp4, (packed_stages * bn * bk // 8,), dtype="int32")
                direct_ep = T.view(ub_fp8, (bk, bn), dtype="bfloat16")
            else:
                order_ub = (T.view(ub_fp8, (bn * bk // 2,), dtype="int32") if cooperative_ep
                            else T.view(out_ub, (mm * bn // 8,), dtype="int32"))
                routes = T.view(ub_fp8, (bn * bk // 2,), dtype="int32")
                direct_ep = ep_ub
            cnt_ub = T.alloc_shared((e,), "int32")
            cur_ub = T.alloc_shared((e,), "int32")
            counts_row_ub = T.alloc_shared((padded_experts,), "int32")
            tot_ub = T.alloc_shared((padded_experts,), "int32")
            before_ub = T.alloc_shared((padded_experts,), "int32")
            tr_ub = T.alloc_shared((2 * _TRACE_SLOTS,), "int32") if trace else None
            rows_ub = T.view(ub_fp8, (bn * bk,), dtype="bfloat16") if reduce_slots * ch <= bn * bk else T.alloc_shared((reduce_slots * ch,), "bfloat16")
            if direct_epilogue:
                out_row = T.view(ub_fp4, (packed_stages * bn * bk // 4,), dtype="bfloat16")
            else:
                out_row = T.alloc_shared((ch,), "bfloat16")

            with T.Cube():
                T.set_mmad_direction("n")
                l0a = T.alloc_l0a((2, mad_rows, mad_depth), "float8_e4m3fn")
                l0b = T.alloc_l0b((2, mad_cols, bk if dynamic_m else mad_depth), "float8_e4m3fn")
                l0_sfa = T.alloc_l0a_sf(l0a, sf_dtype="int16")
                l0_sfb = T.alloc_l0b_sf(l0b, sf_dtype="int16")
                l0c = T.alloc_l0c((bm // mad_rows, bn // mad_cols, mad_rows, mad_cols), "float32")
                a128 = T.make_tensor_from_addr(
                    T.access_ptr(l0a[0, 0, 0], "rw", extent=2 * mm * bk),
                    (2, mm, bk), "float8_e4m3fn", storage_scope="shared.l0a",
                ) if dynamic_m else None
                sf128 = T.alloc_l0a_sf(a128, sf_dtype="int16") if dynamic_m else None
                # Both L0 slots start reusable; each MAD returns its own credit.
                T.ascend_set_flag("M_MTE1", 0)
                T.ascend_set_flag("M_MTE1", 1)
                # GM->L1 has three independent A/scale slots as well.
                T.ascend_set_flag("MTE1_MTE2", 0)
                T.ascend_set_flag("MTE1_MTE2", 1)
                T.ascend_set_flag("MTE1_MTE2", 2)
                T.ascend_set_flag("MTE1_MTE2", 3)
                T.ascend_set_flag("MTE1_MTE2", 4)
                if scale_stages == 4:
                    T.ascend_set_flag("MTE1_MTE2", 5)
                    T.ascend_set_flag("MTE1_MTE2", 6)
                if with_shared and shared_first:
                    run_shared_gemms(
                        bx, num_tokens, X, XSF, S1W, S1SF, S2W, S2SF, ShX, ShSF, ShY, l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, ep_ub
                    )

                # Initial credits for all three weight slots. AIV0 posts the epilogue credit.
                T.ascend_cross_core_set_flag(4, "PIPE_MTE1", _EV_W4_FREE)
                T.ascend_cross_core_set_flag(4, "PIPE_MTE1", _EV_W4_FREE_1)
                if split_weights:
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE1", 16 + _EV_W4_FREE)
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE1", 16 + _EV_W4_FREE_1)
                else:
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE1", _EV_W4_FREE_2)
                # Receive block0's published Grouped/Total view, then relay the
                # local metadata epoch to AIV0's independent weight scheduler.
                T.ascend_cross_core_wait_flag(4, "PIPE_S", _AIC_METADATA)
                T.ascend_cross_core_set_flag(4, "PIPE_S", _EV_METADATA)
                if not wave_dispatch:
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", _AIC_INPUT)
                for wave in T.serial(nwaves):
                    if wave_dispatch:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", _AIC_INPUT)
                        if direct_epilogue or wave + 1 < nwaves:
                            T.ascend_cross_core_set_flag(4, "PIPE_S", _AIC_INPUT)
                    elif wave == 1:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 16 + _EV_REMAINING_INPUT)
                    aic_linear(1, wave, bx, seq, L1W, L1SF, RecvX, RecvSF, L2Y, Grouped, l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, direct_ep, a128, sf128)
                    T.ascend_cross_core_wait_flag(4, "PIPE_S", _EV_LINEAR1_READY)
                    if direct_epilogue:
                        T.ascend_cross_core_wait_flag(4, "PIPE_S", 16 + _EV_LINEAR1_READY)
                    else:
                        T.ascend_cross_core_set_flag(4, "PIPE_S", _EV_INPUT)
                    aic_linear(2, wave, bx, seq, L2W, L2SF, L2X, L2ASF, L2Y, Grouped, l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, direct_ep, a128, sf128)
                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", 10)
                if nwaves == 1 and not wave_dispatch:
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 16 + _EV_REMAINING_INPUT)
                # Consume the final epilogue/progress credit (or the initial
                # credit for a completely empty launch).
                if not cooperative_ep:
                    T.ascend_cross_core_wait_flag(4, "PIPE_M", _EV_EP)

                if with_shared and not shared_first:
                    run_shared_gemms(
                        bx, num_tokens, X, XSF, S1W, S1SF, S2W, S2SF, ShX, ShSF, ShY, l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, ep_ub
                    )

                if defer_shared:
                    finish_shared_linear2(bx, num_tokens, ShX, ShSF, S2W, S2SF, ShY, l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, ep_ub)
                if direct_epilogue:
                    for stage in [*range(2)]:
                        T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 16 + _EV_EP + stage * 2)
                else:
                    T.ascend_cross_core_wait_flag(4, "PIPE_S", 16 + _EV_REDUCE_READY)
                    T.ascend_cross_core_set_flag(4, "PIPE_S", _EV_REDUCE_READY)
                    T.ascend_cross_core_wait_flag(4, "PIPE_S", _EV_REDUCE_DONE)
                    T.ascend_cross_core_set_flag(4, "PIPE_S", 16 + _EV_REDUCE_DONE)

            with T.Vector() as sid:
                if sid == 0:
                    # Packed UB slots start reusable by MTE2; expanded UB slots
                    # start reusable by SIMD.  Both rings are local to AIV0.
                    for slot in [*range(packed_stages)]:
                        T.ascend_set_flag("V_MTE2", slot)
                    for slot in [*range(nz_stages)]:
                        T.ascend_set_flag("MTE3_V", slot)
                    if with_shared and shared_first:
                        run_shared_epilogue(
                            bx, num_tokens, seq, ctx, Flags, Trace, tr_ub, X, XSF, TopkIdx,
                            TopkW, Combine, ShX, ShSF, ShY, ep_ub, silu_ub, out_ub, sf_ub, clamp_value,
                        )
                    # Metadata arrives through the AIC relay because AIV0/AIV1
                    # have distinct local event banks.  No dispatch wait exists
                    # in this role, so packed weights can expand immediately.
                    T.ascend_cross_core_wait_flag(4, "PIPE_S", _EV_METADATA)
                    if not cooperative_ep:
                        T.ascend_cross_core_set_flag(4, "PIPE_V", _EV_EP)
                    with phase_scope(ctx, bx, remote=False, windows={"x": X, "xsf": XSF, "topk": TopkIdx, "topkw": TopkW, "combine": Combine, "flags": Flags}):
                        for wave in T.serial(nwaves):
                            vector_linear(Flags, seq, L2Y, 0, 1, wave, bx, L1W, Grouped, l1b, ub_fp4, ub_fp8, L2X, L2ASF, ep_ub, silu_ub, out_ub, sf_ub, clamp_value)
                            epoch = seq * (e + 1) + wave
                            if direct_epilogue:
                                T.ascend_cross_core_set_flag(4, "PIPE_S", _EV_LINEAR1_READY)
                            else:
                                if cooperative_ep:
                                    wait(Flags, Trace, tr_ub, bx, nwait(), ep_done + bx, epoch, [L2X, L2ASF])
                                if grouped_cores:
                                    # Only the blocks assigned to this expert write its activations.
                                    T.ascend_pipe_barrier("PIPE_ALL")
                                    store_flag(Flags, fl.numel + blocks + bx, epoch, [L2X, L2ASF])
                                    wait_group(Flags, Trace, tr_ub, bx, fl.numel + blocks + bx // group_width * group_width, group_width, epoch, [L2X, L2ASF])
                                else:
                                    join(Flags, Trace, tr_ub, bx, epoch, fl.numel + blocks, [L2X, L2ASF])
                                T.ascend_cross_core_set_flag(4, "PIPE_MTE3", _EV_LINEAR1_READY)
                                T.ascend_cross_core_wait_flag(4, "PIPE_S", _EV_INPUT)
                            vector_linear(Flags, seq, L2Y, 0, 2, wave, bx, L2W, Grouped, l1b, ub_fp4, ub_fp8, L2X, L2ASF, ep_ub, silu_ub, out_ub, sf_ub, clamp_value)
                            T.ascend_cross_core_wait_flag(4, "PIPE_S", 10)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            store_flag(Flags, fl.numel + 2 * blocks + bx, epoch, [L2Y])
                    # Final L1B drains, including empty-route initial credits.
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", _EV_W4_FREE)
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", _EV_W4_FREE_1)
                    if not split_weights:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", _EV_W4_FREE_2)
                    # Retire every final local UB credit before kernel exit.
                    for slot in [*range(packed_stages)]:
                        T.ascend_wait_flag("V_MTE2", slot)
                    for slot in [*range(nz_stages)]:
                        T.ascend_wait_flag("MTE3_V", slot)
                    if with_shared and not shared_first:
                        run_shared_epilogue(
                            bx, num_tokens, seq, ctx, Flags, Trace, tr_ub, X, XSF, TopkIdx,
                            TopkW, Combine, ShX, ShSF, ShY, ep_ub, silu_ub, out_ub, sf_ub, clamp_value,
                        )
                    if defer_shared:
                        with phase_scope(ctx, bx, remote=False, windows={"x": X, "xsf": XSF, "topk": TopkIdx, "topkw": TopkW, "combine": Combine, "flags": Flags}):
                            finish_shared_epilogue(Flags, Trace, tr_ub, bx, seq, ShX, ShSF, ShY)
                    if direct_epilogue:
                        # Wait for local output and then for the remote writes.
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.ascend_sync_inter_arrive("PIPE_MTE3", 1)
                        T.ascend_sync_inter_wait("PIPE_S", 1)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.ascend_sync_inter_arrive("PIPE_MTE3", 0)
                        T.ascend_sync_inter_wait("PIPE_S", 0)
                    else:
                        if early_reduce:
                            with phase_scope(
                                ctx,
                                bx,
                                remote=False,
                                windows={"x": X, "xsf": XSF, "topk": TopkIdx, "topkw": TopkW, "combine": Combine, "flags": Flags},
                            ):
                                for src in T.serial(world):
                                    wait_group(Flags, Trace, tr_ub, bx, fl.slot + src * blocks, blocks, seq, [Combine, L2Y])
                                if grouped_shared:
                                    acquire_shared(Flags, Trace, tr_ub, bx, 2 * seq, [ShY])
                                else:
                                    wait_group(Flags, Trace, tr_ub, bx, shared_barrier, blocks, 2 * seq, [ShY])
                            reduce_part(bx, 0, num_tokens, TopkIdx, TopkW, RowOf, ZeroRow, L2Y, Combine, ShY, rows_ub, out_row, Y, prefix=True)
                        T.ascend_cross_core_wait_flag(4, "PIPE_S", _EV_REDUCE_READY)
                        if grouped_shared:
                            with phase_scope(
                                ctx,
                                bx,
                                remote=False,
                                windows={"x": X, "xsf": XSF, "topk": TopkIdx, "topkw": TopkW, "combine": Combine, "flags": Flags},
                            ):
                                acquire_shared(Flags, Trace, tr_ub, bx, 2 * seq, [ShY])
                    reduce_part(bx, 0, num_tokens, TopkIdx, TopkW, RowOf, ZeroRow, L2Y, Combine, ShY, rows_ub, out_row, Y)
                    if direct_epilogue:
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.ascend_sync_inter_arrive("PIPE_MTE3", 1)
                        T.ascend_sync_inter_wait("PIPE_S", 1)
                    else:
                        T.ascend_cross_core_set_flag(4, "PIPE_S", _EV_REDUCE_DONE)
                if sid == 1:
                    if direct_epilogue:
                        for stage in [*range(2)]:
                            T.ascend_cross_core_set_flag(4, "PIPE_V", _EV_EP + stage * 2)
                    x_window = T.view(X, (world * t * h,), dtype="float8_e4m3fn")
                    xsf_window = T.view(XSF, (world * t * h64,), dtype="int16")
                    topk_window = T.view(TopkIdx, (world * t * k,), dtype="int32")
                    topkw_window = T.view(TopkW, (world * t * k,), dtype="float32")
                    combine_window = T.view(Combine, (T.int64(t * k * h),), dtype="bfloat16")
                    with phase_scope(
                        ctx, bx, remote=True,
                        windows={"x": x_window, "xsf": xsf_window, "topk": topk_window, "topkw": topkw_window, "combine": combine_window, "flags": Flags},
                    ):
                        token_rows = T.ceildiv(num_tokens, blocks)
                        span = T.ceildiv(token_rows, row_align) * row_align if bulk_routing else token_rows
                        t_begin = span * bx
                        my_tokens = T.min(span, T.max(num_tokens - t_begin, 0))

                        if not commrw:
                            # Ready and peer routing-table pulls.
                            # All blocks observe the same input epoch. The preceding
                            # stream work retired before any block started this launch.
                            if not aligned_window or bx == 0:
                                for p in peers:
                                    T.symm.store(
                                        T.peer("flags", p)[fl.ready + rank],
                                        seq,
                                        order="release",
                                        data=[X, XSF, TopkIdx, TopkW],
                                    )
                            for p in peers:
                                wait(Flags, Trace, tr_ub, bx, nwait(), fl.ready + p, seq, None)
                        else:
                            # Send this block's routing and input rows to the matching slice on each peer.
                            # Odd epochs announce inputs. Even epochs release combine and window reuse.
                            src = rank * t + t_begin
                            for p in peers:
                                if my_tokens > 0:
                                    T.put_with_notify(p, "topk", src * k * 4, topk_window[src * k : (src + my_tokens) * k], fl.reads + rank * blocks + bx, 2 * seq - 1)
                                    T.flush(p)
                                    T.put(p, "x", src * h, x_window[src * h : (src + my_tokens) * h])
                                    T.put_with_notify(p, "xsf", src * h64 * 2, xsf_window[src * h64 : (src + my_tokens) * h64], push_done + rank * blocks + bx, 2 * seq - 1)
                                else:
                                    T.signal(p, fl.reads + rank * blocks + bx, 2 * seq - 1)
                                    T.signal(p, push_done + rank * blocks + bx, 2 * seq - 1)
                                T.flush(p)
                            for p in peers:
                                wait(Flags, Trace, tr_ub, bx, nwait(), fl.reads + p * blocks + bx, 2 * seq - 1, [TopkIdx])
                        # Keep the source ranks' routing tables in UB for counting and dispatch.
                        if cache_routes:
                            for p in pull_order:
                                if copy_route_window:
                                    if my_tokens > 0:
                                        # Both ends of the registered rank window are DMA aligned.
                                        # Only the final quantum can contain unused routing entries.
                                        read_rows = T.ceildiv(my_tokens, row_align) * row_align
                                        off = (p * t + t_begin) * k
                                        dst = route_base + p * route_pitch
                                        words = read_rows * k
                                        if commrw or p == rank:
                                            T.copy(topk_window[off : off + words], routes[dst : dst + words])
                                        else:
                                            T.symm.get(routes[dst : dst + words], T.peer("topk", p)[off : off + words], sync=False)
                                else:
                                    for piece in T.serial(T.ceildiv(my_tokens, 16)):
                                        src = t_begin + piece * 16
                                        dst = route_base + p * route_pitch + piece * 16 * k
                                        if bulk_routing and src + 16 <= t:
                                            off = (p * t + src) * k
                                            if commrw or p == rank:
                                                T.copy(topk_window[off : off + 16 * k], routes[dst : dst + 16 * k])
                                            else:
                                                T.symm.get(routes[dst : dst + 16 * k], T.peer("topk", p)[off : off + 16 * k], sync=False)
                                        else:
                                            for j in T.serial(T.min(16, my_tokens - piece * 16) * k):
                                                off = (p * t + src) * k + j
                                                if commrw or p == rank:
                                                    routes[dst + j] = topk_window[off]
                                                else:
                                                    routes[dst + j] = T.symm.load(T.peer("topk", p)[off])
                            T.ascend_set_flag("MTE2_S", 0)
                            T.ascend_wait_flag("MTE2_S", 0)

                        # Pass 1: local per-block counts, then logical barrier0.
                        for ee in T.serial(e):
                            cnt_ub[ee] = 0
                        for p in pull_order:
                            if wave_dispatch:
                                for w in T.serial(nwaves):
                                    wave_head[p, w] = -1
                            first_ub[p] = 0
                            deferred_ub[p] = 0
                            for tt in T.serial(my_tokens):
                                earliest = T.alloc_var("int32", init=dispatch_parts)
                                if compact_routes:
                                    local_count = T.alloc_var("int32", init=0)
                                    offset = route_base + p * route_pitch + tt * k
                                for s in [*range(k)]:
                                    if cache_routes:
                                        expert = routes[route_base + p * route_pitch + tt * k + s]
                                    elif commrw or p == rank:
                                        expert = TopkIdx[p, t_begin + tt, s]
                                    else:
                                        expert = T.symm.load(T.peer("topk", p)[(p * t + t_begin + tt) * k + s])
                                    if expert >= e0 and expert < e0 + e:
                                        cnt_ub[expert - e0] += 1
                                        if wave_dispatch:
                                            earliest = T.min(earliest, (expert - e0) // wave_size)
                                        else:
                                            earliest = T.min(earliest, T.Cast("int32", expert >= e0 + wave_size))
                                        if compact_routes:
                                            # The write cursor never passes the slot being inspected.
                                            routes[offset + local_count] = (expert - e0) * k + s
                                            local_count += 1
                                if compact_routes:
                                    routes[offset] = (local_count << 16) | (routes[offset] & 65535)
                                if wave_dispatch:
                                    if earliest < nwaves:
                                        if ubmem_prefill:
                                            # Pull two waves ahead so the last two dispatch
                                            # rounds can drain SwiGLU and remote results.
                                            earliest = T.max(earliest - 2, 0)
                                        order_ub[order_offset + p * rows + tt] = wave_head[p, earliest]
                                        wave_head[p, earliest] = tt
                                elif cache_order:
                                    if earliest == 0:
                                        order_ub[order_offset + p * rows + first_ub[p]] = tt
                                        first_ub[p] += 1
                                    elif earliest == 1:
                                        order_ub[order_offset + p * rows + rows - 1 - deferred_ub[p]] = tt
                                        deferred_ub[p] += 1
                            if not cache_order:
                                first_ub[p] = my_tokens
                        T.ascend_set_flag("S_MTE3", 0)
                        T.ascend_wait_flag("S_MTE3", 0)
                        T.copy(cnt_ub[:], Counts[bx, :])
                        join(Flags, Trace, tr_ub, bx, seq, fl.barrier, [Counts])

                        if direct_epilogue:
                            # A single aligned DMA fetches the complete short histogram.
                            local_counts = T.view(ub_fp4, (packed_stages * bn * bk // 8,), dtype="int32")
                            global_counts = T.view(Counts, (blocks * e,), dtype="int32")
                            T.copy(global_counts[0:blocks * e], local_counts[0:blocks * e])
                            T.ascend_set_flag("MTE2_V", 6)
                            T.ascend_wait_flag("MTE2_V", 6)
                            with T.SimdVF():
                                for j in T.serial(padded_experts // 64):
                                    subtotal = T.alloc_var("int32x64", init=T.simd.vdup(T.int32(0), "int32"))
                                    for b in T.serial(bx):
                                        subtotal = T.simd.vadd(subtotal, T.simd.vld(local_counts[b * e + j * 64]))
                                    T.simd.vsts(before_ub[j * 64], subtotal)
                                    for b in T.serial(bx, blocks):
                                        subtotal = T.simd.vadd(subtotal, T.simd.vld(local_counts[b * e + j * 64]))
                                    T.simd.vsts(tot_ub[j * 64], subtotal)
                            T.ascend_set_flag("V_S", 6)
                            T.ascend_wait_flag("V_S", 6)
                        else:
                            # Every AIV1 recomputes its dispatch cursors.  Only
                            # block0 writes the public Grouped/Total/Stats metadata.
                            for ee in T.serial(e, padded_experts):
                                counts_row_ub[ee] = 0
                            for ee in T.serial(padded_experts):
                                tot_ub[ee] = 0
                                before_ub[ee] = 0
                            for b in range(blocks):
                                T.ascend_pipe_barrier("PIPE_ALL")
                                T.copy(Counts[b, :], counts_row_ub[0:e])
                                T.ascend_pipe_barrier("PIPE_ALL")
                                with T.SimdVF():
                                    for j in T.serial(padded_experts // 64):
                                        counts = T.simd.vld(counts_row_ub[j * 64])
                                        current = T.simd.vld(tot_ub[j * 64])
                                        T.simd.vsts(tot_ub[j * 64], T.simd.vadd(current, counts))
                                if b < bx:
                                    with T.SimdVF():
                                        for j in T.serial(padded_experts // 64):
                                            counts = T.simd.vld(counts_row_ub[j * 64])
                                            current = T.simd.vld(before_ub[j * 64])
                                            T.simd.vsts(before_ub[j * 64], T.simd.vadd(current, counts))
                            T.ascend_pipe_barrier("PIPE_ALL")
                        start = T.alloc_var("int32", init=0)
                        for ee in T.serial(e):
                            tot = tot_ub[ee]
                            cur_ub[ee] = start + before_ub[ee]
                            if bx == 0:
                                Total[ee] = tot
                                Grouped[ee] = start + tot
                                Stats[ee] += tot
                            start = (start + tot + 255) // 256 * 256
                        if bx == 0:
                            T.ascend_pipe_barrier("PIPE_ALL")
                            store_flag(Flags, metadata_flag, seq, [Grouped, Total])
                        # Data-scoped wait publishes Grouped/Total to every
                        # local AIV1 before it releases the two compute roles.
                        wait(Flags, Trace, tr_ub, bx, nwait(), metadata_flag, seq, [Grouped, Total])
                        T.ascend_cross_core_set_flag(4, "PIPE_S", _EV_METADATA)

                        if commrw:
                            for p in peers:
                                wait(Flags, Trace, tr_ub, bx, nwait(), push_done + p * blocks + bx, 2 * seq - 1, [X, XSF])
                        # Each UB slot holds a token while all its local routes fan out.
                        # Every token is fetched at most once. The grouped schedule
                        # puts it in the list for its earliest consumer wave. AIC acknowledges
                        # each ready event before AIV1 reuses the event slot.
                        for part in (T.serial(dispatch_parts) if wave_dispatch else [*range(2)]):
                            for slot in [*range(pull_stages)]:
                                T.ascend_set_flag("MTE3_MTE2", slot)
                            for p in pull_order:
                                if wave_dispatch:
                                    tt = T.alloc_var("int32", init=-1)
                                    ti = T.alloc_var("int32", init=0)
                                    tt = wave_head[p, part]
                                    while tt >= 0:
                                        dispatch_token(p, tt, ti % pull_stages, t_begin, X, XSF, TopkIdx, RecvX, RecvSF, Meta, RowOf, x_ub, sf_ub_row, routes, cur_ub)
                                        tt = order_ub[order_offset + p * rows + tt]
                                        ti += 1
                                else:
                                    for ti in T.serial(first_ub[p] if part == 0 else deferred_ub[p]):
                                        tt = order_ub[order_offset + p * rows + (ti if part == 0 else rows - 1 - ti)] if cache_order else ti
                                        dispatch_token(p, tt, ti % pull_stages, t_begin, X, XSF, TopkIdx, RecvX, RecvSF, Meta, RowOf, x_ub, sf_ub_row, routes, cur_ub)
                            for slot in [*range(pull_stages)]:
                                T.ascend_wait_flag("MTE3_MTE2", slot)
                            input_epoch = seq * (e + 1) + part
                            if ubmem_prefill:
                                # Publish this block's input rows first. The preceding
                                # wave can finish SwiGLU while the other blocks pull.
                                T.ascend_pipe_barrier("PIPE_ALL")
                                store_flag(Flags, fl.numel + bx, input_epoch, [RecvX, RecvSF, Meta, RowOf])
                                if part > 0:
                                    finish_peer_ep(part - 1, bx, seq, Flags, L1W, Grouped, l1b, ub_fp4, ub_fp8, L2Y, L2X, L2ASF,
                                                   direct_ep, silu_ub, out_ub, sf_ub, clamp_value)
                                wait_group(Flags, Trace, tr_ub, bx, fl.numel, blocks, input_epoch, [RecvX, RecvSF, Meta, RowOf])
                            else:
                                join(Flags, Trace, tr_ub, bx, input_epoch, fl.numel, [RecvX, RecvSF, Meta, RowOf])
                            if wave_dispatch:
                                if part > 0:
                                    T.ascend_cross_core_wait_flag(4, "PIPE_S", _EV_INPUT)
                                T.ascend_cross_core_set_flag(4, "PIPE_S", _EV_INPUT)
                            else:
                                T.ascend_cross_core_set_flag(4, "PIPE_S", _EV_INPUT if part == 0 else _EV_REMAINING_INPUT)
                            if cooperative_ep and not ubmem_prefill and part > 0:
                                finish_peer_ep(part - 1, bx, seq, Flags, L1W, Grouped, l1b, ub_fp4, ub_fp8, L2Y, L2X, L2ASF,
                                               direct_ep, silu_ub, out_ub, sf_ub, clamp_value)
                            # AIV0 publishes each completed wave once Fixpipe drains.
                            if wave_dispatch and part >= 2:
                                push_wave(part - 2, bx, seq, Flags, Trace, tr_ub, Total, Grouped, Meta, L2Y, combine_ub)
                        if cooperative_ep:
                            if direct_epilogue:
                                T.ascend_cross_core_wait_flag(4, "PIPE_S", _EV_INPUT)
                            finish_peer_ep(nwaves - 1, bx, seq, Flags, L1W, Grouped, l1b, ub_fp4, ub_fp8, L2Y, L2X, L2ASF,
                                           direct_ep, silu_ub, out_ub, sf_ub, clamp_value)
                        if split_weights:
                            for slot in [*range(2)]:
                                T.ascend_set_flag("V_MTE2", slot)
                                T.ascend_set_flag("MTE3_V", slot)
                        # Two dispatched waves allow combine writes to overlap later computation.
                        for wave in T.serial(max(nwaves - 2, 0) if wave_dispatch else 0, nwaves):
                            if split_weights:
                                vector_linear(Flags, seq, L2Y, 1, 1, wave, bx, L1W, Grouped, l1b, ub_fp4, ub_fp8, L2X, L2ASF, ep_ub, silu_ub, out_ub, sf_ub, clamp_value)
                                vector_linear(Flags, seq, L2Y, 1, 2, wave, bx, L2W, Grouped, l1b, ub_fp4, ub_fp8, L2X, L2ASF, ep_ub, silu_ub, out_ub, sf_ub, clamp_value)
                            push_wave(wave, bx, seq, Flags, Trace, tr_ub, Total, Grouped, Meta, L2Y, combine_ub)
                        if split_weights:
                            T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", _EV_W4_FREE)
                            T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", _EV_W4_FREE_1)
                            for slot in [*range(2)]:
                                T.ascend_wait_flag("V_MTE2", slot)
                                T.ascend_wait_flag("MTE3_V", slot)
                        if direct_epilogue:
                            # All producers drain before the leader publishes the completion epoch.
                            if commrw:
                                for peer in peers:
                                    T.drain(peer)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.ascend_sync_inter_arrive("PIPE_MTE3", 1)
                            T.ascend_sync_inter_wait("PIPE_S", 1)
                            if bx == 0:
                                for peer in peers:
                                    if commrw:
                                        T.signal(peer, push_done + rank * blocks, 2 * seq)
                                        T.flush(peer)
                                    else:
                                        T.symm.store(T.peer("flags", peer)[push_done + rank * blocks], seq, order="release")
                                if commrw:
                                    for peer in peers:
                                        T.drain(peer)
                                for peer in peers:
                                    wait(Flags, Trace, tr_ub, bx, nwait(), push_done + peer * blocks, 2 * seq if commrw else seq, [Combine])
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.ascend_sync_inter_arrive("PIPE_MTE3", 0)
                            T.ascend_sync_inter_wait("PIPE_S", 0)
                        else:
                            if grouped_push:
                                # Complete each producer's remote writes before a group
                                # leader publishes the even push epoch for all of them.
                                for peer in peers:
                                    T.drain(peer)
                                T.ascend_pipe_barrier("PIPE_ALL")
                                store_flag(Flags, fl.slot + bx, seq, [Combine])
                                if bx % 4 == 0:
                                    for q in T.serial(bx, T.min(bx + 4, blocks)):
                                        wait(Flags, Trace, tr_ub, bx, nwait(), fl.slot + q, seq, [Combine])
                                    T.ascend_pipe_barrier("PIPE_ALL")
                                    for peer in peers:
                                        T.signal(peer, push_done + rank * blocks + bx, 2 * seq)
                                        T.drain(peer)
                            else:
                                for peer in peers:
                                    if commrw:
                                        T.drain(peer)
                                        T.signal(peer, push_done + rank * blocks + bx, 2 * seq)
                                        T.drain(peer)
                                    else:
                                        T.symm.store(T.peer("flags", peer)[push_done + rank * blocks + bx], seq, order="release")
                            if short_columns and short_shared_routes:
                                # Four source blocks share a local completion word. The leader acquires
                                # every producer for its slice before publishing both output regions.
                                if bx % 4 == 0:
                                    for q in T.serial(bx, T.min(bx + 4, blocks)):
                                        if grouped_cores:
                                            final_epoch = seq * (e + 1) + nwaves - 1
                                            wait(Flags, Trace, tr_ub, bx, nwait(), fl.numel + 2 * blocks + q, final_epoch, [L2Y])
                                        for peer in peers:
                                            wait(Flags, Trace, tr_ub, bx, nwait(), push_done + peer * blocks + q, 2 * seq if commrw else seq, [Combine])
                                    T.ascend_pipe_barrier("PIPE_ALL")
                                    store_flag(Flags, fl.barrier + 3 * blocks + bx // 4, seq, [Combine,L2Y])
                                wait_group(Flags, Trace, tr_ub, bx, fl.barrier + 3 * blocks, (blocks + 3) // 4, seq, [Combine,L2Y])
                            else:
                                if grouped_cores:
                                    # Final reduction reads local experts owned by other core groups.
                                    final_epoch = seq * (e + 1) + nwaves - 1
                                    wait_group(Flags, Trace, tr_ub, bx, fl.numel + 2 * blocks, blocks, final_epoch, [L2Y])
                                for peer in peers:
                                    if grouped_push:
                                        for group in T.serial(T.ceildiv(blocks, 4)):
                                            wait(Flags, Trace, tr_ub, bx, nwait(), push_done + peer * blocks + group * 4, 2 * seq, [Combine])
                                    else:
                                        wait_group(Flags, Trace, tr_ub, bx, push_done + peer * blocks, blocks, 2 * seq if commrw else seq, [Combine])

                            T.ascend_cross_core_set_flag(4, "PIPE_S", _EV_REDUCE_READY)
                            if with_shared:
                                if grouped_shared:
                                    acquire_shared(Flags, Trace, tr_ub, bx, 2 * seq, [ShY])
                                else:
                                    wait_group(Flags, Trace, tr_ub, bx, shared_barrier, blocks, 2 * seq, [ShY])
                                T.ascend_pipe_barrier("PIPE_ALL")
                        reduce_part(bx, 1, num_tokens, TopkIdx, TopkW, RowOf, ZeroRow, L2Y, Combine, ShY, rows_ub, out_row, Y)
                        if direct_epilogue:
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.ascend_sync_inter_arrive("PIPE_MTE3", 1)
                            T.ascend_sync_inter_wait("PIPE_S", 1)
                        else:
                            T.ascend_cross_core_wait_flag(4, "PIPE_S", _EV_REDUCE_DONE)
                        if direct_epilogue:
                            # All local readers have joined. One block can now
                            # acknowledge the whole combine window on each peer.
                            if bx == 0:
                                for peer in peers:
                                    if commrw:
                                        T.signal(peer, fl.reads + rank * blocks + bx, 2 * seq)
                                        T.flush(peer)
                                    else:
                                        T.symm.store(T.peer("flags", peer)[fl.reads + rank * blocks + bx], seq, order="release")
                                if commrw:
                                    for peer in peers:
                                        T.drain(peer)
                                for peer in peers:
                                    wait(Flags, Trace, tr_ub, bx, nwait(), fl.reads + peer * blocks + bx, 2 * seq if commrw else seq, [Combine])
                        else:
                            # All blocks on the peer finished reading our inputs before
                            # publishing push_done. Serialize combine-window reuse as well.
                            for peer in peers:
                                if commrw:
                                    T.signal(peer, fl.reads + rank * blocks + bx, 2 * seq)
                                    T.drain(peer)
                                else:
                                    T.symm.store(T.peer("flags", peer)[fl.reads + rank * blocks + bx], seq, order="release")
                            if grouped_push or (short_columns and short_shared_routes):
                                # Completion of all local blocks covers every remote reader.
                                for peer in peers:
                                    wait(Flags, Trace, tr_ub, bx, nwait(), fl.reads + peer * blocks + bx, 2 * seq if commrw else seq, [Combine])
                            else:
                                for peer in peers:
                                    wait_group(Flags, Trace, tr_ub, bx, fl.reads + peer * blocks, blocks, 2 * seq if commrw else seq, [Combine])

    if trace and n_waits[0] > _TRACE_SLOTS:
        raise ValueError(f"manual MegaMoE trace needs {n_waits[0]} slots, but the ABI provides {_TRACE_SLOTS}")
    return main
