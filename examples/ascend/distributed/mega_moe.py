"""MegaMoE on the communication DSL: one launch per call, ``fp8xfp4`` recipe.

This is a TileLang counterpart of ``deep_gemm.fp8_fp4_mega_moe`` (DeepGEMM-Ascend):
same Python interface, same function, a different implementation. Every rank
launches one persistent kernel that does the whole MoE layer for its tokens::

    x (fp8, per-rank)  --dispatch-->  Linear1 (fp8 x fp4)  ->  SwiGLU + fp8 quant
                        ->  Linear2 (fp8 x fp4)  --combine-->  y (bf16 / fp32)

Routed experts are split evenly over the ranks (expert ``e`` lives on rank
``e // (num_experts // world)``). Inside the kernel, every block walks these
phases:

1. ``ready``: release this rank's input windows to the peers; pull the peers'
   routing tables (``topk_idx`` / ``topk_weights``) for this block's token share
   through local UB with ``T.symm.get``.
2. Count, per local expert, the routes that land in this rank's expert range
   (two passes over the routing tables, no atomics: pass 1 counts per block,
   pass 2 places each row).
3. Dispatch: pull the fp8 row and its scale row of every routed token from its
   source rank through local UB with ``T.symm.get`` into the expert's rows (a
   compact 256-aligned slot per local expert, the row order inside it is arbitrary).
4. Linear1 as an m-grouped block-scaled GEMM over the local experts, with a
   SwiGLU + fp8 (UE8M0) quantization epilogue: gate and up weights are
   interleaved per 128 columns so that one 256-wide output tile holds both.
5. Linear2, the same GEMM shape, epilogue bf16, into ``L2Y``.
6. Combine: every row of ``L2Y`` belongs to one (source rank, token, slot); the
   block that owns the row stages it in UB, pushes it with ``T.symm.put`` to the
   source rank's ``combine`` window. The manual pipeline announces completion
   after the sending blocks drain their writes.
   Rows of local experts stay in ``L2Y``.
7. Reduce: for every local token, sum the ``topk`` combine rows (weighted by
   ``topk_weights``) in fp32, optionally add the shared experts and apply
   RMSNorm, and store ``y``.

The communication data plane uses UB_MEM direct (``T.symm``) for DMA between
local UB and peer GM. The default routed FP4/BF16 prefill pipeline
uses explicit DMA events and release/acquire flags. Set ``MEGA_MANUAL=0`` to
select the automatic schedule. Every flag carries the per-launch sequence number (``seq``),
so every rank must launch the same sequence of calls. Cross-block barriers
inside the kernel use the same local flag protocol (block ``bx`` posts ``seq``
and every block waits for all of them).

The manual schedule overlaps dispatch, GEMMs and combine across waves of
experts. On grids with enough UB space, Fixpipe delivers Linear1 tiles
directly to AIV1 for SwiGLU while AIV0 supplies packed weights.
"""

import functools
import math
import os
import time

import torch

from tilelang.ascend.language.comm import resolve_wait_timeout

__all__ = [
    "BLOCK_N",
    "SymmBuffer",
    "transform_weights_for_mega_moe",
    "fp8_fp4_mega_moe",
]

BLOCK_N = 256  # Linear1 output tile: 128 gate + 128 up columns

# Debug aid (``MEGA_TRACE=1``): every wait records the flag value it returned with and
# its flag index into ``Trace[block, 128]``.
# UB_MEM waits require a finite cycle budget, so ``MEGA_WAIT_TIMEOUT=0`` resolves to the
# same effectively unbounded count the old CommRW path means by it: ranks can finish a
# cache-miss compilation minutes apart, and timing out a ``ready`` wait would otherwise let
# a rank consume the previous call's windows. Set ``MEGA_WAIT_TIMEOUT`` to a smaller
# positive value for bounded debugging.
_TRACE = bool(os.environ.get("MEGA_TRACE"))
_WAIT_TIMEOUT = resolve_wait_timeout(os.environ.get("MEGA_WAIT_TIMEOUT", "0"))
_TRACE_SLOTS = 64
# FP4 weights expanded to FP8 inside the kernel (the default): the routed weights stay packed (half the
# device memory and half the weight traffic) and the vector core of every block expands each tile on its
# way from global memory to L1. ``MEGA_FP4=0`` unpacks them to FP8 on the host instead. The in-kernel
# hand-scheduled path also accepts a single local FP8 shared expert.
_KERNEL_FP4 = os.environ.get("MEGA_FP4", "1") != "0"
# DeepGEMM-style role split for the routed FP4 path.
_TWO_AIV = os.environ.get("MEGA_TWO_AIV", "1") != "0"
# Fully manual FP4 prefill pipeline.  Unsupported configurations keep using
# the validated automatic-schedule kernel below.
_MANUAL = os.environ.get("MEGA_MANUAL", "1") != "0"
# rows of a packed weight tile expanded per GM -> UB -> L1 step (at most the 256 rows of a tile)
_W4_ROWS = int(os.environ.get("MEGA_W4_ROWS", "256"))
# K groups (32 elements) of those rows per step. Hardware A/B at 5120/2304, 384 experts, 4096/4096, two AIV:
# 1 K group (4 KiB packed, 8 KiB expanded) x 8 packed versions 11.73 ms, 4 K groups (16 KiB) x 4 versions
# 12.04 ms. More bytes in flight beat larger single steps, so the narrow default stays. Must divide 8 (a
# 256-wide K block).
_W4_KG = int(os.environ.get("MEGA_W4_KG", "1"))
# Versions of the two expansion buffers, i.e. how many GM -> UB copies can be in flight: every extra version
# prefetches one more step ahead. 8 versions of the packed buffer need 25 of the 32 mutex slots (16 versions
# overflow the pool) and still fit the UB budget; the expanded buffer is twice as large, so it keeps 2.
_W4_DB = int(os.environ.get("MEGA_W4_DB", "8"))
_W4_ESTAGES = int(os.environ.get("MEGA_W4_ESTAGES", "2"))
_FP4_EXP_BIAS = 6
# rows of one Linear1 MAD tile (128) whose SwiGLU output is staged in UB at a time
_SILU_ROWS = int(os.environ.get("MEGA_SILU_ROWS", "32"))
# rows of a MAD tile staged in UB for the epilogue. 128 matches one L0C -> UB copy per MAD tile (64 KiB as bf16
# after the FIX conversion). 64 halves it and frees 32 KiB for more weight versions, but it measured slower
# (7.86 ms vs 7.28 ms) with the old fp32 staging: the extra MAD tiles and L0C -> UB copies cost more than the
# deeper prefetch gains.
_EP_ROWS = int(os.environ.get("MEGA_EP_ROWS", "128"))
# Rows one combine push group stages and publishes together. Batching alone measured flat (13484 ->
# 13439 us at 4096 tokens): the AutoSchedule keeps an MTE3 -> scalar dependency around every row's DMA
# whatever the transport does, so removing the wrapper's own pipe barrier buys nothing. What a group
# does remove is one release fence per row -- see _GROUP_FENCE -- and it keeps the row's staging
# buffer from being re-read per transfer. 4 rows cost 40 KiB of UB at H=5120; 1 restores the
# one-row-per-transfer sequence. Destinations stay scattered (token * k + slot).
_COMBINE_ROWS = int(os.environ.get("MEGA_COMBINE_ROWS", "4"))
# 0 keeps one release fence (DSB_DDR) per flag store; 1 hoists it so a whole push group publishes
# its flags after a single barrier. The payload DMA of every row is already drained by the group's
# pipe barrier, so the flags stay ordered after their data either way.
_GROUP_FENCE = int(os.environ.get("MEGA_GROUP_FENCE", "1"))
# The transport parameters the reference differs on were both measured away. An
# ``asc_load_l2_cache_mode`` hint for the dispatch pull's GM -> UB leg (1, 4) and a 64-cycle backoff
# between flag polls (``comm::backoff()`` in the reference) each changed nothing within +-1%: the
# wait is not the critical path, and the L2 hint cannot speed an in-flight DMA. The bottleneck is
# that AutoSchedule chains every row through the scalar pipe, not the transport settings (see
# tmp/UBMEM_PERF_NOTES.md). The example therefore keeps the wrapper defaults; ``symm.py`` still
# exposes ``cache=`` and ``backoff=`` as DSL capability.
# the in-kernel expansion yields value / 64 (measured on hardware)
WINDOWS = ("x", "xsf", "topk", "topkw", "combine", "flags")  # symmetric windows, in ctx order


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


class _Config:
    """Tile geometry of the two grouped GEMMs (fp8, block-scaled, K-major operands)."""

    block_m = 256
    block_n = BLOCK_N
    block_k = 256
    mad_m = int(os.environ.get("MEGA_MAD_M", "128"))  # halves the epilogue's fp32 staging when 64
    mad_n = BLOCK_N
    mad_k = 128
    num_l1_stages = int(os.environ.get("MEGA_L1_STAGES", "3"))  # A/B tests of the prefetch depth
    num_l0_stages = int(os.environ.get("MEGA_L0_STAGES", "2"))
    num_epilogue_stages = 1
    num_l1_sf_stages = 2
    l2_ctrl_store_cd = 4


class SymmBuffer:
    """Shared storage for the mega kernel, built on ``CommGroup``.

    ``x`` / ``x_sf`` / ``topk_idx`` / ``topk_weights`` are the views of this
    rank's inputs: fill ``[:num_tokens]`` of them before every call. Every
    view borrows memory owned by the ``CommGroup`` and stays valid as long as
    the group lives. ``base`` is accepted for interface compatibility and
    ignored (this implementation keeps one allocation per configuration).

    Each ``topk_idx`` entry is an expert in ``[0, num_experts)`` or ``-1`` for
    an ignored route. ``x_sf`` holds one int16 per token per 64 channels: two
    UE8M0 exponents (``2 ** (exponent - 127)``), the first 32 channels in the
    low byte.

    The routed rows of all local experts together must fit ``capacity`` rows
    (``num_max_tokens_per_rank * world * num_topk`` plus one 256-row
    alignment gap per local expert), which every routing satisfies.
    """

    def __init__(
        self,
        group,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        num_shared_experts: int = 0,
        mma_type: str = "fp8xfp4",
        activation: str = "swiglu",
        base: "SymmBuffer | None" = None,
        *,
        transport: str = "ubmem_direct",
    ):
        if mma_type != "fp8xfp4":
            raise AssertionError("Ascend MegaMoE currently supports only fp8xfp4")
        if activation != "swiglu":
            raise AssertionError("Ascend MegaMoE currently supports only swiglu")
        world = group.world_size
        if num_experts % world:
            raise ValueError(f"num_experts={num_experts} must be divisible by the {world} ranks")
        if hidden % 256 or intermediate_hidden % 256:
            raise ValueError("hidden and intermediate_hidden must be multiples of 256")
        if num_topk < 1 or num_topk > 32:
            raise ValueError(f"num_topk must be in 1..32, got {num_topk}")
        if num_max_tokens_per_rank < 1:
            raise ValueError("num_max_tokens_per_rank must be positive")
        self.group = group
        self.num_experts = num_experts
        self.num_local_experts = num_experts // world
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.num_shared_experts = num_shared_experts
        self.mma_type = mma_type
        self.activation = activation
        # Rows of one rank's experts at most: every route of every rank lands here,
        # plus the 256-row alignment gap of every local expert.
        self.capacity = num_max_tokens_per_rank * world * num_topk + 256 * self.num_local_experts
        if transport not in ("commrw", "ubmem_direct"):
            raise ValueError(f"unknown MegaMoE transport {transport!r}")
        if transport == "commrw" and group.channels_per_peer < _num_blocks(num_max_tokens_per_rank):
            raise ValueError("CommRW prefill requires one channel per persistent block on each peer")
        self.ctx = None
        self._ctx_transport = transport
        self._scratch = None
        self._kernel = None

        tokens, topk, hidden = num_max_tokens_per_rank, num_topk, hidden
        # [p]: rank p's inputs; combine: [token, slot, hidden] rows pushed by the expert owners.
        self.x = group.zeros((world, tokens, hidden), torch.float8_e4m3fn, tag="x")
        self.x_sf = group.zeros((world, tokens, hidden // 64), torch.int16, tag="xsf")
        self.topk_idx = group.zeros((world, tokens, topk), torch.int32, tag="topk")
        self.topk_weights = group.zeros((world, tokens, topk), torch.float32, tag="topkw")
        self._combine = group.zeros((tokens * topk, hidden), torch.bfloat16, tag="combine")
        # flag words: ready[world], reads_done[world * blocks], barrier[NB * blocks], slot[tokens * topk]
        self._num_blocks = _num_blocks(tokens)
        self._token_rows = _token_window_rows(tokens, self._num_blocks, topk)
        self.channels_per_peer = group.channels_per_peer
        self._flags_layout = _FlagLayout(world, self._num_blocks, tokens, topk)
        self._flags = group.zeros((self._flags_layout.manual_numel,), torch.int64, tag="flags")
        self._auto_flags = self._flags.tensor[: self._flags_layout.numel]
        self._regs = {t.tag: t for t in group._registered}
        # Views of this rank's own inputs (what the caller fills).
        self.x = self.x.tensor[group.rank]
        self.x_sf = self.x_sf.tensor[group.rank]
        self.topk_idx = self.topk_idx.tensor[group.rank]
        self.topk_weights = self.topk_weights.tensor[group.rank]

    @property
    def rank(self) -> int:
        return self.group.rank

    @property
    def world_size(self) -> int:
        return self.group.world_size

    @property
    def expert_recv_count(self) -> torch.Tensor:
        """Per-call receive counts of the local experts (int32, one entry per local expert)."""
        return self._get_scratch()["total"]

    @property
    def num_bytes(self) -> int:
        return sum(t.tensor.nbytes for t in self._regs.values())

    def destroy(self) -> None:
        """Drop this owner's references; the group keeps the registered memory."""
        self.group = None
        self.ctx = None
        self._kernel = None
        self._scratch = None

    def _get_scratch(self):
        if self._scratch is None:
            self._scratch = _allocate_scratch(self)
        return self._scratch

    def _get_ctx(self) -> torch.Tensor:
        """Build the address table for the selected communication transport."""
        if self.ctx is None:
            windows = {name: self._regs[name] for name in WINDOWS}
            self.ctx = self.group.make_ctx(windows, transport=self._ctx_transport)
        return self.ctx


def _num_blocks(num_max_tokens_per_rank: int) -> int:
    """Persistent blocks: one per AI core, at most one per token row.

    The token windows of the blocks are ``_token_window_rows`` rows; the last
    windows are shorter (or empty): ``MEGA_BLOCKS`` overrides the count.
    """
    cores = torch.npu.get_device_properties(torch.npu.current_device()).cube_core_num
    override = int(os.environ.get("MEGA_BLOCKS", "0"))  # A/B tests
    return override or min(int(cores), max(num_max_tokens_per_rank, 1))


def _routing_align_tokens(topk: int) -> int:
    """Tokens whose ``4 * topk``-byte routing rows make one 32-byte DMA quantum.

    ``ubmem_direct`` bulk transfers must start on a 32-byte boundary. A piece of
    ``n`` tokens starting at token ``q`` therefore needs ``q * 4 * topk % 32 == 0``
    for every ``q`` a block may use, i.e. ``q`` a multiple of this value.
    """
    row_bytes = 4 * max(int(topk), 1)
    return 32 // math.gcd(32, row_bytes)


def _token_window_rows(t: int, blocks: int, topk: int) -> int:
    """Static rows of one block's token window, DMA-aligned when the capacity allows.

    The result is always at least ``ceil(t / blocks)``, so the windows still cover
    every token. When ``t`` itself is not a multiple of the alignment, a window
    start cannot be aligned for a dynamic block id; the kernel then uses the
    scalar (unaligned) UB_MEM reads instead.
    """
    rows = -(-max(int(t), 1) // max(int(blocks), 1))
    align = _routing_align_tokens(topk)
    return -(-rows // align) * align if t % align == 0 else rows


class _FlagLayout:
    def __init__(
        self,
        world: int,
        blocks: int,
        tokens: int,
        topk: int,
        barriers: int = 6,
        progress: int = 0,
    ):
        self.ready = 0
        self.reads = world
        self.barrier = self.reads + world * blocks
        self.barriers = barriers
        self.slot = self.barrier + barriers * blocks
        # Manual-only local progress, after the symmetric combine slots.  These
        # words use the same monotonically increasing launch sequence as slots.
        self.progress = self.slot + tokens * topk
        self.progress_words = progress
        self.numel = self.progress + progress
        # Private per-block dispatch and expert-wave epochs are independent of
        # the automatic schedule's per-launch flags on the same buffer.
        # Each sender owns one completion word per block. The local
        # sender's bank is private scratch for the AIV0/AIV1 handoff.
        self.push_done = self.numel + 3 * blocks
        self.manual_numel = self.push_done + world * blocks


def _use_manual_kernel(
    buf: SymmBuffer,
    *,
    out_dtype: str,
    with_shared: bool,
    with_rms: bool,
    stage: int,
    w4: bool,
    low_latency: bool,
) -> bool:
    """Select the distributed FP4 prefill pipeline for its supported configuration."""
    return (
        _MANUAL
        and _KERNEL_FP4
        and _TWO_AIV
        and w4
        and out_dtype == "bfloat16"
        and (not with_shared or buf.num_shared_experts == 1)
        and not with_rms
        and stage == 7
        and not low_latency
        and (_W4_ROWS, _W4_KG, _W4_DB, _W4_ESTAGES) == (256, 1, 8, 2)
        and _Config.mad_m == 128
    )


def _select_manual_schedule(buf: SymmBuffer, num_tokens: int, with_shared: bool) -> str:
    """Choose a pipeline from local expert work and the available tile grid."""
    blocks = buf._num_blocks
    experts = buf.num_local_experts
    if not num_tokens:
        return "stream"

    # A full, aligned short window can share the compute grid with the
    # local FP8 expert. This also applies when experts outnumber cores.
    if (
        with_shared
        and blocks % 2 == 0
        and 2 * experts >= blocks
        and buf.hidden >= 2 * buf.intermediate_hidden
        and num_tokens == buf.num_max_tokens_per_rank
        and num_tokens <= _Config.block_m
        and num_tokens % _routing_align_tokens(buf.num_topk) == 0
    ):
        input_tiles = 2 * buf.intermediate_hidden // _Config.block_n
        output_tiles = buf.hidden // _Config.block_n
        # Groups of seven can spread several experts over a narrow grid.
        if num_tokens == _Config.block_m and (
            input_tiles >= experts or (blocks % 7 == 0 and (buf._ctx_transport == "commrw" or output_tiles < experts))
        ):
            return "paired_wide"
        if num_tokens == _Config.block_m // 4 and blocks % 7 == 0:
            full_grid = input_tiles >= experts and output_tiles >= blocks
            narrow_grid = input_tiles < experts and output_tiles < experts
            if full_grid or narrow_grid:
                return "paired_wide"
        if experts < blocks:
            return "paired_cores"

    if experts < blocks:
        return "stream"
    # For uniform routing, each local expert receives this rank's route
    # count divided by the number of local experts, in expectation.
    routes = num_tokens * buf.num_topk
    if routes <= 4 * experts:
        return "split_weights"
    if routes >= _Config.mad_m * experts and blocks % 4 == 0:
        return "expert_quads"
    return "paired_cores" if blocks % 2 == 0 else "stream"


def _allocate_scratch(buf: SymmBuffer):
    """Local (unregistered) scratch of one configuration."""
    e, h, i = buf.num_local_experts, buf.hidden, buf.intermediate_hidden
    t, k, blocks = buf.num_max_tokens_per_rank, buf.num_topk, buf._num_blocks
    cap = buf.capacity
    rows = buf._token_rows
    npu = torch.device("npu", torch.npu.current_device())
    shared = buf.num_shared_experts
    si = shared * i
    zeros = lambda *shape, dtype=torch.int32: torch.zeros(shape, dtype=dtype, device=npu)  # noqa: E731
    scratch = {
        "counts": zeros(blocks, e),
        "grouped": zeros(e),
        # AIC-relayed copy of ``grouped``: AIV1 writes ``grouped``, AIC
        # copies it here, and the tile schedulers read this copy.
        "grouped_aiv0": zeros(e),
        "total": zeros(e),
        "stats": zeros(e),
        "meta": zeros(cap, 4),
        "rowof": zeros(t, k),
        "recv_x": torch.empty((cap, h), dtype=torch.float8_e4m3fn, device=npu),
        "recv_sf": torch.empty((cap, h // 64), dtype=torch.int16, device=npu),
        "l2_x": torch.empty((cap, i), dtype=torch.float8_e4m3fn, device=npu),
        "l2_sf": torch.empty((i // 64, cap), dtype=torch.int16, device=npu),
        "l2_y": torch.empty((cap, h), dtype=torch.bfloat16, device=npu),
        "topk_stage": torch.empty((blocks, max(buf.world_size - 1, 1) * rows, k), dtype=torch.int32, device=npu),
        "topkw_stage": torch.empty((blocks, max(buf.world_size - 1, 1) * rows, k), dtype=torch.float32, device=npu),
        "zero_h": zeros(h, dtype=torch.float32),
        "zero_row": zeros(h, dtype=torch.bfloat16),
        "topk_local": None,
        "weights_local": None,
    }
    scratch["sh_x"] = torch.empty((t, si), dtype=torch.float8_e4m3fn, device=npu) if shared else None
    scratch["sh_sf"] = torch.empty((si // 64, t), dtype=torch.int16, device=npu) if shared else None  # [scale pair, row]
    scratch["sh_y"] = torch.empty((t, h), dtype=torch.bfloat16, device=npu) if shared else None
    return scratch


# ----------------------------------------------------------------------------
# Weight transform (host, once per model)
# ----------------------------------------------------------------------------

_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _fp4_lut(dtype) -> torch.Tensor:
    """E2M1 nibble -> value, low nibble first: ``value = m * (e ? 2 ** (e - 1) : 0.5)``."""
    values = torch.empty(16, dtype=torch.float32)
    for nibble in range(16):
        sign = -1.0 if nibble & 8 else 1.0
        e, m = (nibble >> 1) & 3, nibble & 1
        values[nibble] = sign * (0.5 if e == 0 else 2.0 ** (e - 1)) * (m if e == 0 else 1.0 + 0.5 * m)
    return values.to(dtype)


def _unpack_fp4(w: torch.Tensor) -> torch.Tensor:
    """(..., N, K / 2) int8 -> (..., N, K) fp8: every E2M1 value is exact in E4M3."""
    shape = w.shape
    lut = _fp4_lut(torch.float32).to(torch.float8_e4m3fn).view(torch.uint8)  # FP8 bit patterns
    _t = time.perf_counter()
    out = torch.empty((*shape[:-1], shape[-1] * 2), dtype=torch.uint8, device=w.device)
    if os.environ.get("MEGA_PREP_TIMING"):
        print(f"alloc {tuple(out.shape)} uint8: {time.perf_counter() - _t:.2f} s", flush=True)
    flat, oflat = w.view(-1, shape[-1]), out.view(-1, shape[-1] * 2)
    # 64 MiB of packed weights per chunk, unpacked on the host: the temporaries stay small and the
    # table lookups need only CPU support (the chunks move to the device when ``w`` lives there).
    step = max(1, (1 << 26) // max(shape[-1], 1))
    timing = os.environ.get("MEGA_PREP_TIMING")  # debug aid: where the unpack spends its time
    acc = [0.0, 0.0, 0.0]
    for s in range(0, flat.size(0), step):
        if timing and w.is_npu:
            torch.npu.synchronize()
        t0 = time.perf_counter()
        b = flat[s : s + step].view(torch.uint8).cpu()
        t1 = time.perf_counter()
        oflat[s : s + step, 0::2].copy_(lut[(b & 15).long()])
        oflat[s : s + step, 1::2].copy_(lut[(b >> 4).long()])
        if timing:
            torch.npu.synchronize()
            t2 = time.perf_counter()
            acc[0] += t1 - t0
            acc[1] += t2 - t1
            acc[2] = max(acc[2], t2 - t1)
    if timing:
        print(
            f"unpack {tuple(shape)}: {math.ceil(flat.size(0) / step)} chunks, D2H {acc[0]:.1f} s, "
            f"index + copy {acc[1]:.1f} s (slowest chunk {acc[2]:.2f} s)",
            flush=True,
        )
    return out.view(torch.float8_e4m3fn)


def _pack_fp4_tiles(w: torch.Tensor, n: int) -> torch.Tensor:
    """``(..., N, K / 2)`` int8 -> ``(..., N // 256, K // 256, 32768)`` int8.

    One (256 x 256) GEMM weight tile as the kernel's vector core reads it: for
    every 32 K elements, the 16 packed bytes of the tile's 256 rows in a row
    (the kernel expands 256 such bytes at a time straight into the block
    format of the matrix core's input buffer). ``n`` is the row count.
    """
    bn, bk = BLOCK_N, _Config.block_k
    kg = bk // 32
    nbytes = bn * bk // 2
    if n % bn or w.size(-1) * 2 % bk:
        raise AssertionError(f"weights must be a multiple of {bn} rows x {bk} K elements")
    items = w.numel() // (n * w.size(-1))
    v = w.reshape(items, n // bn, bn, w.size(-1) * 2 // bk, kg, 16)
    return v.permute(0, 1, 3, 4, 2, 5).contiguous().view(*w.shape[:-2], n // bn, w.size(-1) * 2 // bk, nbytes)


def _add_scale_exponent(sf: torch.Tensor, add: int) -> torch.Tensor:
    """``add`` to each of the two UE8M0 exponents of an int16 scale pair."""
    u8 = sf.view(torch.uint8)
    return (u8.to(torch.int16) + add).clamp_(max=254).to(torch.uint8).view(torch.int16)


def _interleave_weights(w: torch.Tensor, n: int) -> torch.Tensor:
    """(..., 2I, K) with gate rows first: -> blocks of 128 gate rows then 128 up rows."""
    half = n // 2
    blocks = half // 128
    _t = time.perf_counter()
    out = torch.empty(w.shape, dtype=w.dtype, device=w.device)
    if os.environ.get("MEGA_PREP_TIMING"):
        print(f"alloc {tuple(out.shape)} {w.dtype}: {time.perf_counter() - _t:.2f} s", flush=True)
    items = w.numel() // (n * w.size(-1))  # leading items (experts)
    src, dst = w.view(items, 2, blocks, 128, -1), out.view(items, n, -1)
    # about 1 GiB of weights per chunk of leading items (experts): [all gate | all up] rows
    # become [128 gate, 128 up] blocks, which is a dimension shuffle followed by a copy
    step = max(1, (1 << 30) // (n * max(w.size(-1), 1)))
    timing = os.environ.get("MEGA_PREP_TIMING")  # debug aid
    acc = [0.0, 0.0]
    for s in range(0, items, step):
        e = min(s + step, items)
        if timing and w.is_npu:
            torch.npu.synchronize()
        t0 = time.perf_counter()
        dst[s:e] = src[s:e].transpose(1, 2).contiguous().view(e - s, n, -1)
        if timing:
            torch.npu.synchronize()
            acc[0] = max(acc[0], time.perf_counter() - t0)
            acc[1] += time.perf_counter() - t0
    if timing:
        print(
            f"interleave {tuple(w.shape)} {w.dtype}: {math.ceil(items / step)} chunks, {acc[1]:.1f} s (slowest chunk {acc[0]:.2f} s)",
            flush=True,
        )
    return out


def _prepare_scale_layout(scale: torch.Tensor, buf: SymmBuffer | None) -> torch.Tensor:
    # Each core covers one output column tile. Reorder scale pairs once for a
    # full routed M block per local expert, so the Cube can read each chunk contiguously.
    if not (
        _MANUAL and _KERNEL_FP4 and buf is not None
        and buf.num_shared_experts == 1 and buf._ctx_transport == "commrw"
        and buf.hidden == BLOCK_N * buf._num_blocks
        and buf.num_max_tokens_per_rank * buf.num_topk == _Config.block_m * buf.num_local_experts
        and scale.shape[-2] % BLOCK_N == 0
    ):
        return scale
    *leading, columns, pairs = scale.shape
    return scale.reshape(*leading, columns // BLOCK_N, BLOCK_N, pairs).transpose(-1, -2).contiguous()


def _plain_weight_scale(pair, plain_ndim):
    weight, scale = pair
    if scale.ndim != plain_ndim + 1:
        return pair
    return weight, scale.transpose(-1, -2).flatten(-3, -2).contiguous()


def transform_weights_for_mega_moe(
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
    activation: str = "swiglu",
    *,
    sym_buffer: SymmBuffer | None = None,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Transform routed FP4 (int8 packed) or shared FP8 (weight, scale) pairs.

    The scales are int16 tensors of UE8M0 exponent pairs covering 64 K
    elements (the first 32 in the low byte), shape ``(..., N, K // 64)``.

    FP4 weights (int8) stay 4-bit: every (256 x 256) tile is stored in the
    order in which the kernel's vector core expands it to FP8 (a shift and
    mask per byte, which yields ``value / 64``; the scales get +6 exponents
    to compensate, so the result is the same as with FP8 weights). The
    expansion is exact: every E2M1 value is representable in E4M3. Linear1's
    gate and up rows are interleaved per 128 rows so that a 256-wide output
    tile of the kernel holds the gate and up columns side by side.

    Passing the target buffer also prepares its preferred scale layout once per model.
    FP8 weights (weight, scale) pairs pass through with that interleaving.
    By default the kernel expands the packed routed FP4 tiles on device.
    ``MEGA_FP4=0`` expands them here and doubles the routed weight storage.
    """
    if activation != "swiglu":
        raise AssertionError(f"Only `swiglu` activation is supported, got `{activation}`")
    if not isinstance(l1_weights, tuple) or not isinstance(l2_weights, tuple):
        raise AssertionError("Ascend MegaMoE requires FP4/FP8 weight-scale pairs")
    if len(l1_weights) != 2 or len(l2_weights) != 2:
        raise AssertionError("Ascend MegaMoE requires FP4/FP8 weight-scale pairs")
    l1_w, l1_sf = l1_weights
    l2_w, l2_sf = l2_weights
    if not (l1_w.shape[:-2] == l1_sf.shape[:-2] and l1_w.size(-2) == l1_sf.size(-2)):
        raise AssertionError("l1 weight and scale shapes disagree")
    if not (l2_w.shape[:-2] == l2_sf.shape[:-2] and l2_w.size(-2) == l2_sf.size(-2)):
        raise AssertionError("l2 weight and scale shapes disagree")
    if l1_w.dtype != l2_w.dtype or l1_w.dtype not in (torch.int8, torch.float8_e4m3fn):
        raise AssertionError("weights must be packed FP4 (int8) or FP8")
    if l1_sf.dtype != l2_sf.dtype or l1_sf.dtype != torch.int16:
        raise AssertionError("scales must be int16 exponent pairs")
    packed = 2 if l1_w.dtype == torch.int8 else 1
    if l1_w.size(-1) * packed != l1_sf.size(-1) * 64 or l2_w.size(-1) * packed != l2_sf.size(-1) * 64:
        raise AssertionError("each int16 scale pair must cover 64 K elements")
    n1 = l1_w.size(-2)
    if n1 % BLOCK_N:
        raise AssertionError(f"2 * intermediate_hidden must be a multiple of {BLOCK_N}")
    if l1_w.dtype == torch.int8 and _KERNEL_FP4:
        # The kernel expands the tiles itself (see ``expand_fp4``): the weights stay 4-bit, and
        # their scales get +6 exponents because the expansion yields value / 64.
        l1_w = _pack_fp4_tiles(_interleave_weights(l1_w, n1), n1)
        l2_w = _pack_fp4_tiles(l2_w, l2_w.size(-2))
        l1_sf = _add_scale_exponent(_interleave_weights(l1_sf, n1), _FP4_EXP_BIAS)
        l2_sf = _add_scale_exponent(l2_sf, _FP4_EXP_BIAS)
    else:
        if l1_w.dtype == torch.int8:
            l1_w, l2_w = _unpack_fp4(l1_w), _unpack_fp4(l2_w)
        l1_w = _interleave_weights(l1_w, n1)
        l1_sf = _interleave_weights(l1_sf, n1)
    return (l1_w, _prepare_scale_layout(l1_sf, sym_buffer)), (l2_w, _prepare_scale_layout(l2_sf, sym_buffer))


# ----------------------------------------------------------------------------
# Kernel
# ----------------------------------------------------------------------------


def build_kernel(
    buf: SymmBuffer,
    *,
    out_dtype: str = "bfloat16",
    with_shared: bool = False,
    with_rms: bool = False,
    stage: int = 7,
    trace: bool = _TRACE,
    w4: bool = False,
):
    """The persistent kernel of one configuration. ``stage`` runs only the first
    ``stage`` phases (bring-up aid, see the module docstring)."""
    import tilelang.ascend.language as T
    from tilelang.layout import make_ascend_compact_nz_layout

    @T.macro
    def expand_fp4(ub_fp4, ub_fp8, num_bytes: int):
        """Packed FP4 (int8) in ``ub_fp4`` -> FP8 / 64 in ``ub_fp8`` (twice the size).

        Every 256 input bytes are one K group of 32 elements: the 16 packed
        bytes of 16 rows. They become the 32 FP8 bytes of the same 16 rows. A
        nibble is moved into the sign and exponent fields of FP8 with one shift
        left, one arithmetic shift right and a mask, which gives ``value / 64``
        (``_FP4_EXP_BIAS``); the element order is the block format of the
        matrix core's input buffer.
        """
        with T.SimdVF():
            mask_b8 = T.simd.pset(8)
            shift_left = T.reinterpret(T.simd.vdup(T.uint16(4), "uint16"), "int8x256")
            shift_right = T.simd.vdup(T.int8(2), "int8")
            fp8_mask = T.simd.vdup(T.int8(-100), "int8")  # 0x9c
            src = T.view(ub_fp4, (num_bytes,), dtype="int8")
            dst = T.view(ub_fp8, (num_bytes * 2,), dtype="int8")
            for i in T.serial(num_bytes // 256):
                raw = T.simd.vld(src[i * 256])
                lo_dup, hi_dup = T.simd.vintlv(raw, raw)
                lo_v = T.simd.vshl(lo_dup, shift_left, mask_b8)
                lo_v = T.simd.vshr(lo_v, shift_right, mask_b8)
                lo_v = T.simd.vand(lo_v, fp8_mask, mask_b8)
                T.simd.vsts(dst[i * 512], lo_v, mask_b8, dist="NORM_B8")
                hi_v = T.simd.vshl(hi_dup, shift_left, mask_b8)
                hi_v = T.simd.vshr(hi_v, shift_right, mask_b8)
                hi_v = T.simd.vand(hi_v, fp8_mask, mask_b8)
                T.simd.vsts(dst[i * 512 + 256], hi_v, mask_b8, dist="NORM_B8")

    cfg = _Config()
    world, rank, blocks = buf.world_size, buf.rank, buf._num_blocks
    peers = [p for p in range(world) if p != rank]
    h, i, e, t, k = buf.hidden, buf.intermediate_hidden, buf.num_local_experts, buf.num_max_tokens_per_rank, buf.num_topk
    h64, i64 = h // 64, i // 64
    e0 = rank * e
    cap = buf.capacity
    rows = buf._token_rows  # every block's token window (last ones are shorter)
    # Bulk routing reads are legal only when every window start is 32-byte aligned.
    bulk_routing = t % _routing_align_tokens(k) == 0 and 16 % _routing_align_tokens(k) == 0
    fl = buf._flags_layout
    bm, bn, bk, mm, mn, mk = cfg.block_m, cfg.block_n, cfg.block_k, cfg.mad_m, cfg.mad_n, cfg.mad_k
    two_aiv = _TWO_AIV and w4 and not with_shared
    if w4 and (bn != 256 or bk != 256 or bn != _W4_ROWS or (bk // 32) % _W4_KG):
        # A step is the whole K group range of a whole weight tile: the expanded bytes then leave UB in one
        # contiguous transfer (both the compact-NZ and the L1 block orders are [K group][row block][16][32]).
        raise ValueError(
            f"the in-kernel FP4 path needs 256 x 256 tiles with MEGA_W4_ROWS={bn} and MEGA_W4_KG "
            f"dividing {bk // 32}, got {bn} x {bk} with {_W4_ROWS} / {_W4_KG}"
        )
    pairs = bk // 64  # scale pairs per K block
    shared = buf.num_shared_experts if with_shared else 0
    cr = 32  # rows per fp32 -> bf16 conversion piece in the shared experts' fallback epilogue
    si = shared * i  # intermediate columns of all shared experts together
    si64 = si // 64
    fp32_out = out_dtype == "float32"
    if bm % mm or mm % _SILU_ROWS:
        raise ValueError(f"MAD_M={mm} must divide {bm} and be a multiple of {_SILU_ROWS}")
    if mm % _EP_ROWS or _EP_ROWS % _SILU_ROWS or _EP_ROWS % 32:
        raise ValueError(f"MEGA_EP_ROWS ({_EP_ROWS}) must divide {mm} and be a multiple of {_SILU_ROWS} / 32")
    # columns per row piece in the reduce phase: as wide as the slot pieces of one row fit in 32 KiB of UB
    ch = 512
    while h % (2 * ch) == 0 and (k + shared) * 2 * ch * 2 <= 32768:
        ch *= 2
    if h % ch:
        ch = h

    n_waits = [0]  # trace slot of the next wait (one per wait statement)

    def nwait():
        n_waits[0] += 1
        return n_waits[0] - 1

    @T.macro
    def wait(Flags, Trace, tr_ub, bx, n, idx, expected, data):
        """Acquire a local UB_MEM flag; optionally record what the tracer observed."""
        T.symm.wait_until(
            Flags[idx], cmp="ge", value=expected, order="acquire", timeout_cycles=_WAIT_TIMEOUT,
            data=data,
        )
        if trace:  # through UB so that the stores stay on the AIV (no cross-core events)
            value = T.alloc_var("int32", init=0)
            value = T.min(Trace[bx, n], T.Cast("int32", Flags[idx]))
            tr_ub[n] = value
            tr_ub[_TRACE_SLOTS + n] = idx + 1
            Trace[bx, n] = tr_ub[n]
            Trace[bx, _TRACE_SLOTS + n] = tr_ub[_TRACE_SLOTS + n]

    @T.macro
    def barrier(idx, Flags, Trace, tr_ub, bx, seq, seq_ub, produced, consumed):
        """Cross-block barrier ``idx`` (0 .. barriers - 1) inside the launch.

        The scheduler orders ops by the buffers they access only, so the
        barrier is tied to the phases it separates with its regions: an
        always-satisfied wait on the barrier word (it holds ``seq - 1``) that
        ``produced`` orders after this block's writes, the flag store, then one
        wait per block that ``consumed`` orders before the next reads. The
        store reads ``seq`` from UB so that it stays on the AIV (a statement
        on global memory only is replayed by the AIC too, which costs three
        cross-core event ids per barrier instead of one). The explicit release
        and acquire fences replace CommRW's flag protocol.
        """
        wait(Flags, Trace, tr_ub, bx, nwait(), fl.barrier + idx * blocks + bx, seq - 1, [*produced, Flags])
        T.symm.store(Flags[fl.barrier + idx * blocks + bx], seq_ub[0], order="release", data=Flags)
        for q in range(blocks):
            wait(Flags, Trace, tr_ub, bx, nwait(), fl.barrier + idx * blocks + q, seq, consumed)

    @T.macro
    def compute_k_block(l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, k_block_idx, num_k_blocks, actual_m, actual_n, actual_k):
        with T.Stage(0):
            for m_tile in T.Unroll(bm // mm, explicit=True):
                m_idx = m_tile * mm
                if m_idx < actual_m:
                    eff_m = T.min(actual_m - m_idx, mm)
                    load_m = (eff_m + 31) // 32 * 32  # the scale load rounds M up to 32 rows
                    for k_tile in T.serial(T.ceildiv(actual_k, mk), annotations={"multi_buffer_eligible": [l0a, l0b, l0_sfa, l0_sfb]}):
                        with T.Stage(0):
                            k_idx = k_tile * mk
                            eff_k = T.min(actual_k - k_idx, mk)
                            sf_start = k_idx // 64
                            is_first = k_block_idx == 0 and k_idx == 0
                            is_last = k_block_idx + 1 >= num_k_blocks and k_idx + mk >= actual_k
                            T.copy(l1a[m_idx : m_idx + load_m, k_idx : k_idx + eff_k], l0a[0:load_m, 0:eff_k])
                            T.copy(l1b[0:actual_n, k_idx : k_idx + eff_k], l0b[0:actual_n, 0:eff_k])
                            T.copy(l1_sfa[m_idx : m_idx + load_m, sf_start : sf_start + eff_k // 64], l0_sfa[0:load_m, 0 : eff_k // 64])
                            T.copy(l1_sfb[0:actual_n, sf_start : sf_start + eff_k // 64], l0_sfb[0:actual_n, 0 : eff_k // 64])
                            T.gemm_blockscaled(
                                l0a[0:load_m, 0:eff_k],
                                l0b[0:actual_n, 0:eff_k],
                                l0c[m_tile, 0, 0:load_m, 0:actual_n],
                                transpose_B=True,
                                clear_accum=is_first,
                                unit_flag_ctrl=T.Select(is_last, 3, 2),
                                SFA=l0_sfa[0:load_m, 0 : eff_k // 64],
                                SFB=l0_sfb[0:actual_n, 0 : eff_k // 64],
                            )

    @T.macro
    def quantize_fp8(values, output, scales, rows, row0=0):
        """BF16 values -> fp8 with UE8M0 scales per 32 columns (two per int16).

        ``row0`` is the first row of ``output`` / ``scales`` written.

        Follows the DeepGEMM recipe: the scale exponent is derived from the
        BF16 bits of the row maximum, ``scales[pair, row]``.
        """
        with T.SimdVF():
            T.simd.mem_bar("VST_VLD")  # the values were stored by another SIMD block
            output_bytes = T.view(output, output.shape, dtype="uint8")
            mask16 = T.simd.pset(16)
            mask64 = T.simd.pset(16, "PAT_VL64")
            mask32 = T.simd.pset(16, "PAT_VL32")
            mask_f32 = T.simd.pset(32)
            mask_fp8 = T.simd.pset(8, "PAT_VL128")
            mask_hi = T.simd.vnot(mask32, mask64)
            indices = T.reinterpret(T.simd.vci(0, "int16"), "uint16x128")
            for m_base in T.serial(T.ceildiv(rows, 128)):
                for row in T.serial(T.min(rows - m_base * 128, 128)):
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
            for row in T.serial(rows):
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
    def swiglu_body(l0c, ep_ub, silu_ub, out_ub, sf_ub, L2X, L2ASF, g, m_idx, n_idx, actual_m, actual_n, clamp_value, sid):
        """Epilogue of one Linear1 tile: SwiGLU over the 128 gate / 128 up columns, fp8 quant."""
        with T.Stage(0):
            j = n_idx // bn  # this tile's 128 intermediate columns
            # ``_EP_ROWS`` rows per L0C -> UB copy. Each copy costs a cross-core flag pair,
            # and the 16-slot pool bounds how many pieces an epilogue can use.
            for m_tile in T.Unroll(bm // mm, explicit=True):
                m_mad = m_tile * mm
                if m_mad < actual_m:  # one AIV per block (sids=1): the MAD tiles in turn
                    eff_m = T.min(actual_m - m_mad, mm)
                    mad_load_m = (eff_m + 31) // 32 * 32
                    # ``_EP_ROWS`` rows of the MAD tile at a time (``ep_ub`` holds that many)
                    for eh in range(mm // _EP_ROWS):
                        eh_rows = T.min(T.max(eff_m - eh * _EP_ROWS, 0), _EP_ROWS)
                        if eh_rows > 0:
                            load_m = (eh_rows + 31) // 32 * 32  # 32-row aligned, like the L0 loads; the extra rows are ignored
                            T.copy(
                                l0c[m_tile, 0, eh * _EP_ROWS : eh * _EP_ROWS + load_m, 0:bn],
                                ep_ub[0:load_m, 0:bn],
                                l0_pitch=mad_load_m // 16,
                                unit_flag_ctrl=3,
                            )
                            # ``_SILU_ROWS`` rows at a time: ``silu_ub`` holds that many rows
                            for rh in range(_EP_ROWS // _SILU_ROWS):
                                rh0 = eh * _EP_ROWS + rh * _SILU_ROWS
                                rh_rows = T.min(T.max(eff_m - rh0, 0), _SILU_ROWS)
                                rr0 = rh * _SILU_ROWS  # rows of the staged slab
                                with T.SimdVF():
                                    cvec_lo = T.simd.vdup(-clamp_value, "float32")
                                    cvec_hi = T.simd.vdup(clamp_value, "float32")
                                    one = T.simd.vdup(1.0, "float32")
                                    for r in T.serial(rh_rows):
                                        for half in range(2):
                                            if shared:
                                                gate = T.simd.vld(ep_ub[rr0 + r, half * 64])
                                                up = T.simd.vld(ep_ub[rr0 + r, bn // 2 + half * 64])
                                            else:
                                                gate = T.simd.vcvt(T.simd.vld(ep_ub[rr0 + r, half * 64], dist="UNPK_B16"), "float32", part=0)
                                                up = T.simd.vcvt(T.simd.vld(ep_ub[rr0 + r, bn // 2 + half * 64], dist="UNPK_B16"), "float32", part=0)
                                            gate = T.simd.vmin(T.simd.vmax(gate, cvec_lo), cvec_hi)
                                            up = T.simd.vmin(T.simd.vmax(up, cvec_lo), cvec_hi)
                                            silu = T.simd.vdiv(gate, T.simd.vadd(T.simd.vexp(T.simd.vneg(gate)), one))
                                            T.simd.vsts(
                                                silu_ub[r, half * 64], T.simd.vcvt(T.simd.vmul(silu, up), "bfloat16"), dist="PK_B32"
                                            )
                                quantize_fp8(silu_ub, out_ub, sf_ub, rh_rows, row0=rh0)
                    T.copy(out_ub[0:eff_m, 0 : bn // 2], L2X[m_idx + m_mad : m_idx + m_mad + eff_m, j * (bn // 2) : (j + 1) * (bn // 2)])
                    # ``sf_ub`` is [pair, row]; keep that order in GM (a transposing UB -> GM store of
                    # int16 wrote a wrong row) and let Linear2 transpose on load, like DeepGEMM.
                    T.copy(
                        sf_ub[0 : bn // 2 // 64, 0:eff_m],
                        L2ASF[j * (bn // 2 // 64) : (j + 1) * (bn // 2 // 64), m_idx + m_mad : m_idx + m_mad + eff_m],
                    )

    @T.macro
    def l2_body(l0c, L2Y, g, m_idx, n_idx, actual_m, actual_n, sid):
        """Store Linear2 directly from L0C to GM, converting to BF16 in FIX.

        This follows DeepGEMM/Stage4 and avoids the old fp32 UB -> AIV -> BF16
        round trip. It also leaves AIV1 available for communication work.
        """
        with T.Stage(0):
            for m_tile in T.Unroll(bm // mm, explicit=True):
                m_mad = m_tile * mm
                if m_mad < actual_m:
                    eff_m = T.min(actual_m - m_mad, mm)
                    mad_load_m = (eff_m + 31) // 32 * 32
                    T.copy(
                        l0c[m_tile, 0, 0:eff_m, 0:bn],
                        L2Y[m_idx + m_mad : m_idx + m_mad + eff_m, n_idx : n_idx + bn],
                        l0_pitch=mad_load_m // 16,
                        unit_flag_ctrl=3,
                    )

    @T.macro
    def l2_body_shared(l0c, ep_ub, ep_bf, ShY, m_idx, n_idx, actual_m):
        """Keep the proven UB epilogue on the shared-expert path.

        The direct L0C -> GM version hangs even without RMSNorm/fp32 on this
        path, so shared experts retain the previous numerics and schedule.
        """
        with T.Stage(0):
            for m_tile in T.Unroll(bm // mm, explicit=True):
                m_mad = m_tile * mm
                if m_mad < actual_m:
                    eff_m = T.min(actual_m - m_mad, mm)
                    mad_load_m = (eff_m + 31) // 32 * 32
                    for eh in range(mm // _EP_ROWS):
                        eh_rows = T.min(T.max(eff_m - eh * _EP_ROWS, 0), _EP_ROWS)
                        if eh_rows > 0:
                            load_m = (eh_rows + 31) // 32 * 32
                            T.copy(
                                l0c[m_tile, 0, eh * _EP_ROWS : eh * _EP_ROWS + load_m, 0:bn],
                                ep_ub[0:load_m, 0:bn],
                                l0_pitch=mad_load_m // 16,
                                unit_flag_ctrl=3,
                            )
                            for r0 in T.serial(_EP_ROWS // cr):
                                out0 = eh * _EP_ROWS + r0 * cr
                                if out0 < eff_m:
                                    eff_cr = T.min(eff_m - out0, cr)
                                    with T.SimdVF():
                                        mask = T.simd.pset(32)
                                        for r in T.serial(eff_cr):
                                            for c in range(bn // 64):
                                                T.simd.vsts(
                                                    ep_bf[r, c * 64],
                                                    T.simd.vcvt(T.simd.vld(ep_ub[r0 * cr + r, c * 64]), "bfloat16"),
                                                    mask,
                                                    dist="PK_B32",
                                                )
                                    T.copy(
                                        ep_bf[0:eff_cr, 0:bn],
                                        ShY[m_idx + m_mad + out0 : m_idx + m_mad + out0 + eff_cr, n_idx : n_idx + bn],
                                    )

    num_tokens = T.dynamic("num_tokens")  # the number of rows of ``Y`` the caller passes (<= ``t``)

    @T.prim_func
    def main(
        X: T.Tensor((world, t, h), "float8_e4m3fn"),
        XSF: T.Tensor((world, t, h64), "int16"),
        TopkIdx: T.Tensor((world, t, k), "int32"),
        TopkW: T.Tensor((world, t, k), "float32"),
        Combine: T.Tensor((t * k, h), "bfloat16"),
        Flags: T.Tensor((fl.numel,), "int64"),
        ctx: T.Tensor((buf._get_ctx().shape[0],), "int64"),
        # packed FP4: one int8 tile per (N block, K block); FP8: K-major rows
        L1W: T.Tensor((e, 2 * i // bn, h // bk, bn * bk // 2), "int8") if w4 else T.Tensor((e, 2 * i, h), "float8_e4m3fn"),
        L1SF: T.Tensor((e, 2 * i, h64), "int16"),
        L2W: T.Tensor((e, h // bn, i // bk, bn * bk // 2), "int8") if w4 else T.Tensor((e, h, i), "float8_e4m3fn"),
        L2SF: T.Tensor((e, h, i64), "int16"),
        S1W: T.Tensor((2 * si, h), "float8_e4m3fn") if shared else None,
        S1SF: T.Tensor((2 * si, h64), "int16") if shared else None,
        S2W: T.Tensor((h, si), "float8_e4m3fn") if shared else None,
        S2SF: T.Tensor((h, si64), "int16") if shared else None,
        RecvX: T.Tensor((cap, h), "float8_e4m3fn"),
        RecvSF: T.Tensor((cap, h64), "int16"),
        L2X: T.Tensor((cap, i), "float8_e4m3fn"),
        L2ASF: T.Tensor((i64, cap), "int16"),  # [scale pair, row]: the epilogue writes, the GEMM transposes on load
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
        ZeroRow: T.Tensor((h,), "bfloat16"),  # the slot piece of an ignored route
        ShX: T.Tensor((t, si), "float8_e4m3fn") if shared else None,
        ShSF: T.Tensor((si64, t), "int16") if shared else None,  # [scale pair, row], like L2ASF
        ShY: T.Tensor((t, h), "bfloat16") if shared else None,
        Y: T.Tensor((num_tokens * h,), out_dtype),  # flat: ``num_tokens`` rows (a dynamic size solved from ``y``)
        RmsW: T.Tensor((h,), out_dtype) if with_rms else None,  # same dtype as y, like the reference
        clamp_value: T.float32,
        rms_eps: T.float32,
        seq: T.int64,
        Trace: T.Tensor((blocks, 2 * _TRACE_SLOTS), "int32") if trace else None,
    ):
        with T.MixedKernel(blocks, sids=2 if two_aiv else 1) as (bx, sid):
            T.set_mmad_direction("n")
            # DeepGEMM role split: AIV0 expands routed FP4 weights into L1B,
            # AIV1 owns routing, dispatch, epilogues, and combine/reduce.
            aiv0_guard = (sid == 0) if two_aiv else True
            aiv1_guard = (sid == 1) if two_aiv else True
            grouped_sched = GroupedAiv0 if two_aiv else Grouped
            # Flat full-allocation views make every remote payload region a single
            # contiguous dimension. They alias the registered tensors exactly;
            # only the transport view changes, not the compute/scratch layout.
            x_window = T.view(X, (world * t * h,), dtype="float8_e4m3fn")
            xsf_window = T.view(XSF, (world * t * h64,), dtype="int16")
            topk_window = T.view(TopkIdx, (world * t * k,), dtype="int32")
            topkw_window = T.view(TopkW, (world * t * k,), dtype="float32")
            combine_window = T.view(Combine, (t * k * h,), dtype="bfloat16")
            with T.symm.scope(
                ctx,
                peers=peers,
                windows={"x": x_window, "xsf": xsf_window, "topk": topk_window, "topkw": topkw_window, "combine": combine_window, "flags": Flags},
            ):
                # ---- phase 1: ready + routing tables of the peers -------------------
                t_begin = rows * bx
                rt = T.alloc_var("int32", init=0)
                rt = T.max(T.ceildiv(num_tokens, blocks), 1)  # this block's token share (>= 1 keeps the loops simple)
                my_tokens = T.min(rows, T.max(num_tokens - t_begin, 0))  # tokens of this block's window ``[t_begin, t_begin + rows)``
                # UB_MEM bulk DMA is local-UB <-> remote-GM. These buffers stage
                # dispatch rows, routing pieces and outgoing combine rows;
                # their GM destinations/sources remain the original scratch ABI.
                # UB staging rows stay 32-byte aligned only when the row pitch is;
                # otherwise keep one row per group (the put would trap on device).
                cr = _COMBINE_ROWS if (2 * h) % 32 == 0 else 1
                combine_meta = T.alloc_shared((cr * 3,), "int32")  # (p, tt, s) of one group, so Meta is read once per row
                x_ub = T.alloc_shared((h,), "float8_e4m3fn")
                sf_ub_row = T.alloc_shared((h64,), "int16")
                combine_ub = T.alloc_shared((cr * h,), "bfloat16")  # flat: each row slices to the remote [h] shape
                topk_ub = T.alloc_shared((16, k), "int32")
                topkw_ub = T.alloc_shared((16, k), "float32")
                topk_ub_remote = T.view(topk_ub, (16 * k,), dtype="int32")
                topkw_ub_remote = T.view(topkw_ub, (16 * k,), dtype="float32")
                # Per-expert scalar state lives in UB: a scalar read-modify-write on
                # global memory (``Counts[bx, e] += 1``) loses updates on this chip.
                cnt_ub = T.alloc_shared((e,), "int32")
                cur_ub = T.alloc_shared((e,), "int32")
                counts_row_ub = T.alloc_shared((e,), "int32")  # one block's counts (a (blocks x e) staging would not fit)
                tot_ub = T.alloc_shared((e,), "int32")
                before_ub = T.alloc_shared((e,), "int32")
                seq_ub = T.alloc_shared((1,), "int64")
                tr_ub = T.alloc_shared((2 * _TRACE_SLOTS,), "int32") if trace else None
                if aiv1_guard:
                    seq_ub[0] = seq
                    for p in peers:
                        T.symm.store(
                            T.peer("flags", p)[fl.ready + rank],
                            seq,
                            order="release",
                            data=[X, XSF, TopkIdx, TopkW],
                        )
                    for p in peers:
                        wait(Flags, Trace, tr_ub, bx, nwait(), fl.ready + p, seq, None)
                        stage_row = ((p + world - rank - 1) % world) * rows
                        # Read 16-token pieces through UB. A piece may include stale rows past
                        # num_tokens, but never past the registered capacity; only valid_topk rows
                        # reach TopkStage. ``bulk_routing`` proves both the piece start and length
                        # 32-byte aligned. The capacity tail, and unalignable configurations, use
                        # scalar UB_MEM loads instead of an out-of-bounds or unaligned DMA.
                        for tt0 in T.serial(T.ceildiv(my_tokens, 16)):
                            valid_topk = T.min(16, my_tokens - tt0 * 16)
                            if bulk_routing and t_begin + tt0 * 16 + 16 <= t:
                                src0 = t_begin + tt0 * 16
                                remote0 = (p * t + src0) * k
                                T.symm.get(topk_ub_remote, T.peer("topk", p)[remote0 : remote0 + 16 * k])
                                T.symm.get(topkw_ub_remote, T.peer("topkw", p)[remote0 : remote0 + 16 * k])
                                T.copy(topk_ub[0:valid_topk, :], TopkStage[bx, stage_row + tt0 * 16 : stage_row + tt0 * 16 + valid_topk, :])
                                T.copy(topkw_ub[0:valid_topk, :], TopkwStage[bx, stage_row + tt0 * 16 : stage_row + tt0 * 16 + valid_topk, :])
                            else:
                                for tt in T.serial(valid_topk):
                                    src = t_begin + tt0 * 16 + tt
                                    dst = tt0 * 16 + tt
                                    for s in range(k):
                                        remote = (p * t + src) * k + s
                                        TopkStage[bx, stage_row + dst, s] = T.symm.load(T.peer("topk", p)[remote])
                                        TopkwStage[bx, stage_row + dst, s] = T.symm.load(T.peer("topkw", p)[remote])
                if aiv1_guard:
                    # ---- phase 2: counts per local expert (pass 1) -----------------------
                    for ee in T.serial(e):
                        cnt_ub[ee] = 0
                    for p in range(world):
                        stage_row = ((p + world - rank - 1) % world) * rows
                        for tt in T.serial(my_tokens):  # only the caller's tokens, not the stale tail of the capacity
                            for s in [*range(k)]:
                                expert = TopkStage[bx, stage_row + tt, s] if p != rank else TopkIdx[rank, t_begin + tt, s]
                                if expert >= e0 and expert < e0 + e:
                                    cnt_ub[expert - e0] += 1
                    for ee in T.serial(e):
                        T.ascend_pipe_barrier("PIPE_S")  # keeps the loop scalar (no vector stores to GM)
                        Counts[bx, ee] = cnt_ub[ee]
                if aiv1_guard:
                    barrier(0, Flags, Trace, tr_ub, bx, seq, seq_ub, produced=(Counts,), consumed=(Counts,))
                if aiv1_guard:
                    # ---- phase 3: row offsets (every block recomputes them) --------------
                    # The counts come back through UB: a scalar statement that only
                    # touches global memory is recomputed on the AIC of the pair too,
                    # which must not happen to the ``Stats`` update below.
                    # Sum the per-block counts a block at a time: the running totals live in UB.
                    for ee in T.serial(e):
                        tot_ub[ee] = 0
                        before_ub[ee] = 0
                    for b in range(blocks):
                        T.copy(Counts[b, :], counts_row_ub[:])
                        for ee in T.serial(e):
                            tot_ub[ee] += counts_row_ub[ee]
                            if b < bx:
                                before_ub[ee] += counts_row_ub[ee]
                    # Compact m-grouped layout: expert ``ee`` owns ``tot`` rows from
                    # ``start`` (256-aligned, what the tile scheduler assumes).
                    start = T.alloc_var("int32", init=0)
                    for ee in T.serial(e):
                        tot = tot_ub[ee]
                        cur_ub[ee] = start + before_ub[ee]
                        Total[ee] = tot
                        if bx == 0:
                            Grouped[ee] = start + tot
                            Stats[ee] += tot
                        start = (start + tot + 255) // 256 * 256
                        T.ascend_pipe_barrier("PIPE_S")
                if aiv1_guard:
                    # ---- phase 4: dispatch (pass 2): pull fp8 rows and scale rows --------
                    # Unrolled per source rank (``[*range]``, not a TIR loop): a static peer resolves the
                    # window offset from the value bound at scope entry. A dynamic ``p`` re-reads ctx -- a
                    # dcache-bypass GM load plus a guard -- on every one of the ~9k pulled rows.
                    pulled = T.alloc_var("int32", init=0)
                    for p in [*range(world)]:
                        stage_row = ((p + world - rank - 1) % world) * rows
                        for tt in T.serial(my_tokens):  # only the caller's tokens, not the stale tail of the capacity
                            # One token's row is identical for all its slots, so the window pull happens once
                            # per (source rank, token): a token routed to several local experts would otherwise
                            # repeat a 5 KiB remote transfer (and its MTE2 leg) per slot.
                            pulled = 0
                            for s in [*range(k)]:
                                expert = TopkStage[bx, stage_row + tt, s] if p != rank else TopkIdx[rank, t_begin + tt, s]
                                if expert >= e0 and expert < e0 + e:
                                    row = cur_ub[expert - e0]
                                    cur_ub[expert - e0] = row + 1
                                    Meta[row, 0] = p
                                    Meta[row, 1] = t_begin + tt
                                    Meta[row, 2] = s
                                    if p == rank:
                                        RowOf[t_begin + tt, s] = row
                                    if pulled == 0:
                                        if p != rank:
                                            src = t_begin + tt
                                            remote_x = (p * t + src) * h
                                            T.symm.get(x_ub, T.peer("x", p)[remote_x : remote_x + h])
                                            if (h64 * 2) % 32 == 0:
                                                remote_sf = (p * t + src) * h64
                                                T.symm.get(sf_ub_row, T.peer("xsf", p)[remote_sf : remote_sf + h64])
                                            else:
                                                # Small hidden sizes can make one scale row smaller than
                                                # the 32-byte DMA quantum; retain them via scalar UB_MEM.
                                                for c in range(h64):
                                                    sf_ub_row[c] = T.symm.load(T.peer("xsf", p)[(p * t + src) * h64 + c])
                                        else:
                                            T.copy(X[rank, t_begin + tt, :], x_ub[:])
                                            T.copy(XSF[rank, t_begin + tt, :], sf_ub_row[:])
                                        pulled = 1
                                    T.copy(x_ub[:], RecvX[row, :])
                                    T.copy(sf_ub_row[:], RecvSF[row, :])
                    for p in peers:
                        T.symm.store(T.peer("flags", p)[fl.reads + rank * blocks + bx], seq, order="release")
                if stage >= 2:
                    if aiv1_guard:
                        barrier(
                            1, Flags, Trace, tr_ub, bx, seq, seq_ub, produced=(RecvX, RecvSF, Meta, RowOf), consumed=(RecvX, RecvSF, Grouped)
                    )
                    if two_aiv:
                        # AIC relay: AIV1 publishes ``Grouped``, AIC copies it
                        # into the schedulers' region. Distinct destination, so
                        # AIV0 never reads a buffer AIV1 writes; the copies are
                        # scalar GM work, which lands on AIC.
                        for ee in T.serial(e):
                            GroupedAiv0[ee] = Grouped[ee]
                    # ---- phase 5: Linear1 with SwiGLU + fp8 quant epilogue ----------------
                    l1a = T.alloc_l1((bm, bk), "float8_e4m3fn")
                    l1b = T.alloc_l1((bn, bk), "float8_e4m3fn")
                    # The shared experts load FP8 weights straight from GM. With ``w4`` the writer of ``l1b`` is the
                    # vector core (the expanded tiles), so they get their own single-version L1B: L1 is 512 KiB and
                    # ``l1a`` + ``l1b`` already take 3 x 64 KiB each. Without ``w4`` both phases load it with MTE2.
                    l1b_sh = T.alloc_l1((bn, bk), "float8_e4m3fn") if shared and w4 else None
                    l1_sfa = T.alloc_l1((bm, pairs), "int16")
                    l1_sfb = T.alloc_l1((bn, pairs), "int16")
                    l0a = T.alloc_l0a((mm, mk), "float8_e4m3fn")
                    l0b = T.alloc_l0b((mn, mk), "float8_e4m3fn")
                    l0_sfa = T.alloc_l0a_sf(l0a, sf_dtype="int16")
                    l0_sfb = T.alloc_l0b_sf(l0b, sf_dtype="int16")
                    l0c = T.alloc_l0c((bm // mm, 1, mm, mn), "float32")
                    # One step of the weight pipeline: _W4_KG K group(s) of a whole weight tile, packed in UB
                    # and expanded into the FP8 block layout of L1. Both buffers are versioned (``_W4_DB`` and
                    # ``_W4_ESTAGES``): with the epilogue's ``_EP_ROWS`` x 256 bf16 staging the total must stay
                    # under the 248 KiB dynamic UB limit (measured: 131,584 bytes at the two-AIV defaults).
                    if w4:
                        ub_fp4 = T.alloc_shared((bn * 16 * _W4_KG,), "int8")
                        ub_fp8 = T.alloc_shared((bn, 32 * _W4_KG), "float8_e4m3fn")
                        T.annotate_layout({ub_fp8: make_ascend_compact_nz_layout(ub_fp8)})
                    # Routed experts use BF16 FIX output in both epilogues. The shared path retains the
                    # previous fp32 staging and explicit conversion: its direct-GM variant hangs on device.
                    ep_ub = T.alloc_shared((_EP_ROWS, mn), "float32" if shared else "bfloat16")
                    ep_bf = T.alloc_shared((cr, mn), "bfloat16") if shared else None
                    silu_ub = T.alloc_shared((_SILU_ROWS, bn // 2), "bfloat16")
                    out_ub = T.alloc_shared((mm, bn // 2), "float8_e4m3fn")
                    sf_ub = T.alloc_shared((bn // 2 // 64, mm), "int16")
                    T.annotate_buffer_versions(
                        {
                            l1a: cfg.num_l1_stages,
                            l1b: cfg.num_l1_stages,
                            **({l1b_sh: 1} if l1b_sh is not None else {}),
                            l1_sfa: (cfg.num_l1_sf_stages, "write_counter"),
                            l1_sfb: (cfg.num_l1_sf_stages, "write_counter"),
                            l0a: cfg.num_l0_stages,
                            l0b: cfg.num_l0_stages,
                            **({ub_fp4: _W4_DB, ub_fp8: _W4_ESTAGES} if w4 else {}),
                            ep_ub: (cfg.num_epilogue_stages, "auto"),
                            **({ep_bf: cfg.num_epilogue_stages} if shared else {}),
                            silu_ub: cfg.num_epilogue_stages,
                            out_ub: cfg.num_epilogue_stages,
                            sf_ub: cfg.num_epilogue_stages,
                        }
                    )

                    sched1 = T.AscendMGroupedTileScheduler(
                        block_m=bm,
                        block_n=bn,
                        num_cores=blocks,
                        shape_m=cap,
                        shape_n=2 * i,
                        grouped_layout=grouped_sched,
                        num_groups=e,
                        alignment=256,
                    )
                    sched1.init(bx)
                    while sched1.valid():
                        g = sched1.group()
                        m_idx, n_idx, actual_m, actual_n = sched1.tile()
                        num_k_blocks = T.ceildiv(h, bk)
                        for k_block_idx in T.serial(num_k_blocks):
                            if w4 and aiv0_guard:  # DeepGEMM: AIV0 expands routed FP4 weights
                                for part in T.serial(
                                    bk // 32 // _W4_KG
                                ):  # _W4_KG groups (32 elements each) of _W4_ROWS tile rows at a time
                                    for rpart in T.serial(bn // _W4_ROWS):
                                        r0 = rpart * _W4_ROWS
                                        base = part * (_W4_KG * bn * 16) + r0 * 16  # the tile is [K group, row, 16 bytes]
                                        T.copy(
                                            L1W[g, n_idx // bn, k_block_idx, base : base + _W4_ROWS * 16 * _W4_KG],
                                            ub_fp4[0 : _W4_ROWS * 16 * _W4_KG],
                                        )
                                        expand_fp4(ub_fp4, ub_fp8, _W4_ROWS * 16 * _W4_KG)
                                        # Both sides are packed NZ in the same block order ([K group][row block][16][32]),
                                        # so all _W4_KG K groups leave in one contiguous transfer.
                                        T.copy(
                                            ub_fp8[0:_W4_ROWS, 0 : _W4_KG * 32],
                                            l1b[r0 : r0 + _W4_ROWS, part * (_W4_KG * 32) : (part + 1) * (_W4_KG * 32)],
                                        )
                            with T.Task():
                                k_idx = k_block_idx * bk
                                T.copy(RecvX[m_idx : m_idx + actual_m, k_idx : k_idx + bk], l1a[0:actual_m, 0:bk])
                                if not w4:
                                    T.copy(L1W[g, n_idx : n_idx + actual_n, k_idx : k_idx + bk], l1b[0:actual_n, 0:bk])
                                T.copy(
                                    RecvSF[m_idx : m_idx + actual_m, k_block_idx * pairs : (k_block_idx + 1) * pairs],
                                    l1_sfa[0:actual_m, 0:pairs],
                                )
                                T.copy(
                                    L1SF[g, n_idx : n_idx + actual_n, k_block_idx * pairs : (k_block_idx + 1) * pairs],
                                    l1_sfb[0:actual_n, 0:pairs],
                                )
                            compute_k_block(
                                l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, k_block_idx, num_k_blocks, actual_m, actual_n, bk
                            )
                        if aiv1_guard:
                            swiglu_body(l0c, ep_ub, silu_ub, out_ub, sf_ub, L2X, L2ASF, g, m_idx, n_idx, actual_m, actual_n, clamp_value, sid)
                        sched1.next_block()
                if stage >= 3:
                    if aiv1_guard:
                        barrier(2, Flags, Trace, tr_ub, bx, seq, seq_ub, produced=(L2X, L2ASF), consumed=(L2X, L2ASF))
                    # ---- phase 6: Linear2 -> L2Y (bf16) -----------------------------------
                    sched2 = T.AscendMGroupedTileScheduler(
                        block_m=bm,
                        block_n=bn,
                        num_cores=blocks,
                        shape_m=cap,
                        shape_n=h,
                        grouped_layout=grouped_sched,
                        num_groups=e,
                        alignment=256,
                    )
                    sched2.init(bx)
                    while sched2.valid():
                        g = sched2.group()
                        m_idx, n_idx, actual_m, actual_n = sched2.tile()
                        num_k_blocks = T.ceildiv(i, bk)
                        for k_block_idx in T.serial(num_k_blocks):
                            if w4 and aiv0_guard:  # DeepGEMM: AIV0 expands routed FP4 weights
                                for part in T.serial(
                                    bk // 32 // _W4_KG
                                ):  # _W4_KG groups (32 elements each) of _W4_ROWS tile rows at a time
                                    for rpart in T.serial(bn // _W4_ROWS):
                                        r0 = rpart * _W4_ROWS
                                        base = part * (_W4_KG * bn * 16) + r0 * 16  # the tile is [K group, row, 16 bytes]
                                        T.copy(
                                            L2W[g, n_idx // bn, k_block_idx, base : base + _W4_ROWS * 16 * _W4_KG],
                                            ub_fp4[0 : _W4_ROWS * 16 * _W4_KG],
                                        )
                                        expand_fp4(ub_fp4, ub_fp8, _W4_ROWS * 16 * _W4_KG)
                                        # Both sides are packed NZ in the same block order ([K group][row block][16][32]),
                                        # so all _W4_KG K groups leave in one contiguous transfer.
                                        T.copy(
                                            ub_fp8[0:_W4_ROWS, 0 : _W4_KG * 32],
                                            l1b[r0 : r0 + _W4_ROWS, part * (_W4_KG * 32) : (part + 1) * (_W4_KG * 32)],
                                        )
                            with T.Task():
                                k_idx = k_block_idx * bk
                                T.copy(L2X[m_idx : m_idx + actual_m, k_idx : k_idx + bk], l1a[0:actual_m, 0:bk])
                                if not w4:
                                    T.copy(L2W[g, n_idx : n_idx + actual_n, k_idx : k_idx + bk], l1b[0:actual_n, 0:bk])
                                T.copy(
                                    L2ASF[k_block_idx * pairs : (k_block_idx + 1) * pairs, m_idx : m_idx + actual_m],
                                    l1_sfa[0:actual_m, 0:pairs],
                                    transpose=True,
                                )
                                T.copy(
                                    L2SF[g, n_idx : n_idx + actual_n, k_block_idx * pairs : (k_block_idx + 1) * pairs],
                                    l1_sfb[0:actual_n, 0:pairs],
                                )
                            compute_k_block(
                                l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0_sfa, l0_sfb, l0c, k_block_idx, num_k_blocks, actual_m, actual_n, bk
                            )
                        if aiv1_guard:
                            l2_body(l0c, L2Y, g, m_idx, n_idx, actual_m, actual_n, sid)
                        sched2.next_block()
                if stage >= 4:
                    if aiv1_guard:
                        barrier(3, Flags, Trace, tr_ub, bx, seq, seq_ub, produced=(L2Y,), consumed=(L2Y, Total, Meta))
                    if aiv1_guard:
                        # ---- phase 7: combine push -------------------------------------------
                        # Walk only this block's own rows instead of scanning the expert's whole range and
                        # skipping the others: the first row with ``row % blocks == bx`` is ``start + off``
                        # and the rest are ``blocks`` apart. At 4096 tokens every rank has ~24k routed rows,
                        # so the scan version ran ~24k mostly-empty iterations per block (2.778 ms for the
                        # whole phase); striding leaves ~tot / blocks iterations plus the real pushes.
                        for ee in T.serial(e):
                            tot = Total[ee]
                            if tot > 0:
                                start = Grouped[ee] - tot
                                off = ((bx - start) % blocks + blocks) % blocks
                                nrows = T.max(T.ceildiv(tot - off, blocks), 0)
                                # Group ``cr`` rows per push. Their destinations (tt * k + s) are
                                # scattered, so each row still needs its own DMA, but the group
                                # shares one MTE3 pipe barrier: the writes go out asynchronously
                                # and only the release stores below wait for their completion.
                                for base in T.serial(T.ceildiv(nrows, cr)):
                                    cnt = T.min(cr, nrows - base * cr)
                                    for j in [*range(cr)]:
                                        if j < cnt:
                                            row = start + off + (base * cr + j) * blocks
                                            combine_meta[j * 3] = Meta[row, 0]
                                            combine_meta[j * 3 + 1] = Meta[row, 1]
                                            combine_meta[j * 3 + 2] = Meta[row, 2]
                                            if Meta[row, 0] != rank:
                                                T.copy(L2Y[row, :], combine_ub[j * h : (j + 1) * h])
                                    for j in [*range(cr)]:
                                        if j < cnt:
                                            p = combine_meta[j * 3]
                                            if p != rank:
                                                tt = combine_meta[j * 3 + 1]
                                                s = combine_meta[j * 3 + 2]
                                                remote = (tt * k + s) * h
                                                # One branch per declared peer: with a static peer rank the DSL
                                                # uses the window offset bound at scope entry instead of re-reading
                                                # ctx (a dcache-bypass GM load) and re-validating the peer per row.
                                                for peer in peers:
                                                    if p == peer:
                                                        T.symm.put(
                                                            T.peer("combine", peer)[remote : remote + h],
                                                            combine_ub[j * h : (j + 1) * h],
                                                            sync=cr == 1,
                                                        )
                                    if cr > 1:
                                        T.symm.sync_pipe("put")
                                        if _GROUP_FENCE:
                                            # One release fence publishes the whole drained group; every
                                            # per-row release store below would repeat a full data barrier
                                            # that nothing orders against.
                                            T.symm.fence()
                                    for j in [*range(cr)]:
                                        if j < cnt:
                                            p = combine_meta[j * 3]
                                            if p != rank:
                                                tt = combine_meta[j * 3 + 1]
                                                s = combine_meta[j * 3 + 2]
                                                for peer in peers:
                                                    if p == peer:
                                                        T.symm.store(
                                                            T.peer("flags", peer)[fl.slot + tt * k + s],
                                                            seq,
                                                            order="relaxed" if (cr > 1 and _GROUP_FENCE) else "release",
                                                            data=combine_ub[j * h : (j + 1) * h],
                                                        )
                if shared:
                    # ---- shared experts: every block owns its token rows outright ---------
                    # Block ``bx`` runs Linear1 + SwiGLU + quant + Linear2 over its own rows
                    # phase below gives it), so this needs no barrier: it reads only this
                    # rank's inputs and writes only what the same block reads back.
                    # Token shares: block ``bx`` owns ``[bx * rt, min((bx + 1) * rt, num_tokens))`` with the
                    # runtime chunk ``rt = ceil(num_tokens / blocks)`` -- the same share the reduce phase reduces.
                    my_rows = T.min(rt, T.max(num_tokens - rt * bx, 0))
                    for m_blk in T.serial(T.ceildiv(rows, bm)):
                        m_idx = rt * bx + m_blk * bm
                        if m_idx < num_tokens:
                            actual_m = T.min(my_rows - m_blk * bm, bm)
                            pad_m = T.min((actual_m + 31) // 32 * 32, t - m_idx)  # GM rows to load: 32-row aligned, inside the storage
                            # Linear1 over the 2 * si interleaved gate / up rows
                            for n_blk in T.serial(T.ceildiv(2 * si, bn)):
                                n_idx = n_blk * bn
                                actual_n = T.min(2 * si - n_idx, bn)
                                for k_block_idx in T.serial(T.ceildiv(h, bk)):
                                    with T.Task():
                                        k_idx = k_block_idx * bk
                                        T.copy(X[rank, m_idx : m_idx + pad_m, k_idx : k_idx + bk], l1a[0:pad_m, 0:bk])
                                        T.copy(S1W[n_idx : n_idx + actual_n, k_idx : k_idx + bk], l1b[0:actual_n, 0:bk])
                                        T.copy(
                                            XSF[rank, m_idx : m_idx + pad_m, k_block_idx * pairs : (k_block_idx + 1) * pairs],
                                            l1_sfa[0:pad_m, 0:pairs],
                                        )
                                        T.copy(
                                            S1SF[n_idx : n_idx + actual_n, k_block_idx * pairs : (k_block_idx + 1) * pairs],
                                            l1_sfb[0:actual_n, 0:pairs],
                                        )
                                    compute_k_block(
                                        l1a,
                                        l1b,
                                        l1_sfa,
                                        l1_sfb,
                                        l0a,
                                        l0b,
                                        l0_sfa,
                                        l0_sfb,
                                        l0c,
                                        k_block_idx,
                                        T.ceildiv(h, bk),
                                        actual_m,
                                        actual_n,
                                        bk,
                                    )
                                swiglu_body(
                                    l0c, ep_ub, silu_ub, out_ub, sf_ub, ShX, ShSF, 0, m_idx, n_idx, actual_m, actual_n, clamp_value, sid
                                )
                            # Linear2 over the hidden columns
                            for n_blk in T.serial(T.ceildiv(h, bn)):
                                n_idx = n_blk * bn
                                actual_n = T.min(h - n_idx, bn)
                                for k_block_idx in T.serial(T.ceildiv(si, bk)):
                                    with T.Task():
                                        k_idx = k_block_idx * bk
                                        T.copy(ShX[m_idx : m_idx + pad_m, k_idx : k_idx + bk], l1a[0:pad_m, 0:bk])
                                        T.copy(S2W[n_idx : n_idx + actual_n, k_idx : k_idx + bk], l1b[0:actual_n, 0:bk])
                                        T.copy(
                                            ShSF[k_block_idx * pairs : (k_block_idx + 1) * pairs, m_idx : m_idx + pad_m],
                                            l1_sfa[0:pad_m, 0:pairs],
                                            transpose=True,
                                        )
                                        T.copy(
                                            S2SF[n_idx : n_idx + actual_n, k_block_idx * pairs : (k_block_idx + 1) * pairs],
                                            l1_sfb[0:actual_n, 0:pairs],
                                        )
                                    compute_k_block(
                                        l1a,
                                        l1b,
                                        l1_sfa,
                                        l1_sfb,
                                        l0a,
                                        l0b,
                                        l0_sfa,
                                        l0_sfb,
                                        l0c,
                                        k_block_idx,
                                        T.ceildiv(si, bk),
                                        actual_m,
                                        actual_n,
                                        bk,
                                    )
                                l2_body_shared(l0c, ep_ub, ep_bf, ShY, m_idx, n_idx, actual_m)
                if stage >= 5:
                    if aiv1_guard:
                        # ---- phase 8: reduce the slots of every local token -------------------
                        # A row is processed in ``ch``-column pieces. The pieces of the row's slots (and
                        # of the shared experts) are copied next to each other into UB and one vector
                        # program accumulates them in registers (fp32): a piece has one load / accumulate
                        # / store sequence instead of one per slot (every sequence costs a sync). With
                        # RMSNorm the fp32 sum of squares is taken in a first pass over the row and the
                        # row is accumulated again, scaled, in a second one.
                        rows_ub = T.alloc_shared((k + shared, ch), "bfloat16")
                        out_row = T.alloc_shared((ch,), out_dtype)
                        rms_ub = T.alloc_shared((ch,), out_dtype) if with_rms else None
                        sq_ub = T.alloc_shared((256,), "float32") if with_rms else None
                        for q in T.serial(rt):  # the block's own token share, see the shared-expert phase
                            tt = rt * bx + q
                            if tt < num_tokens:
                                for s in [*range(k)]:
                                    expert = TopkIdx[rank, tt, s]
                                    if expert >= 0 and (expert < e0 or expert >= e0 + e):  # a remote expert: its owner pushed the row
                                        wait(Flags, Trace, tr_ub, bx, nwait(), fl.slot + tt * k + s, seq, [Combine[tt * k + s, :]])
                                wts = []  # the route weights (0 for an ignored route: its slot piece is a zero row)
                                for s in [*range(k)]:  # unrolled: ``wts`` is indexed statically
                                    w_s = T.alloc_var("float32", init=0)
                                    if TopkIdx[rank, tt, s] >= 0:
                                        w_s = TopkW[rank, tt, s]
                                    wts.append(w_s)
                                if with_rms:
                                    T.copy(ZeroH[:64], sq_ub[:64])
                                inv = T.alloc_var("float32", init=0)  # rsqrt(mean(acc ** 2) + eps)
                                for pass_idx in [0, 1] if with_rms else [0]:
                                    for c0 in T.serial(h // ch):
                                        for s in [*range(k)]:
                                            expert = TopkIdx[rank, tt, s]
                                            if expert < 0:
                                                T.copy(ZeroRow[c0 * ch : c0 * ch + ch], rows_ub[s, :])
                                            if expert >= 0:
                                                if expert < e0 or expert >= e0 + e:
                                                    T.copy(Combine[tt * k + s, c0 * ch : c0 * ch + ch], rows_ub[s, :])
                                                else:  # a local expert: the row still sits in L2Y
                                                    T.copy(L2Y[RowOf[tt, s], c0 * ch : c0 * ch + ch], rows_ub[s, :])
                                        if shared:
                                            T.copy(ShY[tt, c0 * ch : c0 * ch + ch], rows_ub[k, :])
                                        if pass_idx == 1:
                                            T.copy(RmsW[c0 * ch : c0 * ch + ch], rms_ub[:])
                                        with T.SimdVF():
                                            T.simd.mem_bar("VST_VLD")  # the piece copies (and the running sum of squares)
                                            cvt = T.simd.pset(32)
                                            if pass_idx == 0 and with_rms:
                                                ss = T.alloc_local((1,), "float32x64")
                                                ss[0] = T.simd.vld(sq_ub[0])
                                            # every ``lane`` is 64 fp32 values of one slot's piece of this row
                                            for c in range(ch // 64):
                                                acc = T.simd.vmuls(
                                                    T.simd.vcvt(T.simd.vld(rows_ub[0, c * 64], dist="UNPK_B16"), "float32", part=0), wts[0]
                                                )
                                                for s in [*range(1, k)]:  # unrolled: ``wts`` is indexed statically
                                                    acc = T.simd.vadd(
                                                        acc,
                                                        T.simd.vmuls(
                                                            T.simd.vcvt(T.simd.vld(rows_ub[s, c * 64], dist="UNPK_B16"), "float32", part=0),
                                                            wts[s],
                                                        ),
                                                    )
                                                if shared:  # the shared experts' rows, added with weight 1
                                                    acc = T.simd.vadd(
                                                        acc, T.simd.vcvt(T.simd.vld(rows_ub[k, c * 64], dist="UNPK_B16"), "float32", part=0)
                                                    )
                                                if pass_idx == 0 and with_rms:
                                                    ss[0] = T.simd.vadd(ss[0], T.simd.vmul(acc, acc))
                                                if pass_idx == 1 or not with_rms:
                                                    if with_rms:  # y = acc * rsqrt(mean(acc ** 2) + eps) * w
                                                        w = (
                                                            T.simd.vld(rms_ub[c * 64])
                                                            if fp32_out
                                                            else T.simd.vcvt(T.simd.vld(rms_ub[c * 64], dist="UNPK_B16"), "float32", part=0)
                                                        )
                                                        acc = T.simd.vmuls(T.simd.vmul(acc, w), inv)
                                                    if fp32_out:
                                                        T.simd.vsts(out_row[c * 64], acc)
                                                    else:
                                                        T.simd.vsts(out_row[c * 64], T.simd.vcvt(acc, "bfloat16"), cvt, dist="PK_B32")
                                            if pass_idx == 0 and with_rms:
                                                T.simd.vsts(sq_ub[0], ss[0])
                                        if pass_idx == 1 or not with_rms:  # pass 0 only takes the sum of squares
                                            T.copy(out_row[:], Y[tt * h + c0 * ch : tt * h + c0 * ch + ch])
                                    if with_rms and pass_idx == 0:
                                        # Halve the 64-lane sum of squares with 32-byte aligned loads only
                                        # (64 -> 32 -> 16 -> 8 lanes); the masked add keeps the low lanes.
                                        for src, dst, width in ((0, 64, 32), (64, 128, 16), (128, 192, 8)):
                                            with T.SimdVF():
                                                T.simd.mem_bar("VST_VLD")
                                                half = T.simd.pset(32, f"PAT_VL{width}")
                                                T.simd.vsts(
                                                    sq_ub[dst], T.simd.vadd(T.simd.vld(sq_ub[src]), T.simd.vld(sq_ub[src + width]), half)
                                                )
                                        ss_total = T.alloc_var("float32", init=0)
                                        for c in range(8):  # the 8 lanes left
                                            ss_total = ss_total + sq_ub[192 + c]
                                        inv = T.math.rsqrt(ss_total / h + rms_eps)

                    if aiv1_guard:
                        # ---- phase 9: the peers finished reading this rank's windows ----------
                        for p in peers:
                            for q in range(blocks):
                                wait(Flags, Trace, tr_ub, bx, nwait(), fl.reads + p * blocks + q, seq, [RecvX, RecvSF, TopkStage, TopkwStage])

    return main


# ----------------------------------------------------------------------------
# Host entry
# ----------------------------------------------------------------------------


@functools.lru_cache(maxsize=16)
def _as_bf16_clamp(value: float) -> float:
    """Round a scalar on the host once when a model reuses its activation clamp."""
    return torch.tensor(value, dtype=torch.bfloat16, device="cpu").item()


def fp8_fp4_mega_moe(
    y: torch.Tensor,
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
    sym_buffer: SymmBuffer,
    shared_l1_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
    shared_l2_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
    cumulative_local_expert_recv_stats: torch.Tensor | None = None,
    recipe: tuple[int, int, int] = (1, 1, 32),
    activation: str = "swiglu",
    activation_clamp: float | None = None,
    fast_math: bool = True,
    rms_weight: torch.Tensor | None = None,
    *,
    rms_eps: float | None = None,
    low_latency: bool | None = None,
) -> None:
    """Combine into BF16/FP32 ``y``, optionally applying FP32 RMSNorm with matching ``rms_weight``.

    ``l1_weights`` / ``l2_weights`` (and the shared pairs) are the output of
    :func:`transform_weights_for_mega_moe`. ``cumulative_local_expert_recv_stats``
    (int32, one entry per local expert) is incremented by this call's receive
    counts. If `low_latency` is specified, all ranks in the group must pass the
    same value; `low_latency=True` requires `y.size(0) <= 4096` (both modes
    run the same kernel here). Every rank must call this in lockstep with the
    same inputs' shapes; the call is asynchronous like any kernel launch.
    """
    buf = sym_buffer
    if buf.group is None:
        raise RuntimeError("sym_buffer was destroyed")
    if tuple(recipe) != (1, 1, 32):
        raise RuntimeError(f"recipe {recipe} is not supported, use (1, 1, 32)")
    if activation != "swiglu":
        raise RuntimeError(f"activation {activation!r} is not supported, use 'swiglu'")
    num_tokens = y.shape[0]
    if y.dim() != 2 or y.shape[1] != buf.hidden:
        raise RuntimeError(f"y must have shape (num_tokens, {buf.hidden}), got {tuple(y.shape)}")
    if not y.is_contiguous():
        raise RuntimeError("y must be contiguous")
    if num_tokens > buf.num_max_tokens_per_rank:
        raise RuntimeError(f"num_tokens={num_tokens} exceeds num_max_tokens_per_rank={buf.num_max_tokens_per_rank}")
    if low_latency and num_tokens > 4096:
        raise RuntimeError("low_latency=True requires num_tokens <= 4096")
    hidden = buf.hidden
    if rms_weight is not None:
        if y.dtype not in (torch.bfloat16, torch.float32):
            raise RuntimeError("rms_weight requires a bfloat16 or float32 y")
        valid = (
            isinstance(rms_eps, float)
            and math.isfinite(rms_eps)
            and rms_eps > 0
            and isinstance(rms_weight, torch.Tensor)
            and rms_weight.dtype == y.dtype
            and rms_weight.dim() == 1
            and rms_weight.numel() == hidden
            and rms_weight.is_contiguous()
            and rms_weight.is_npu
        )
        if not valid:
            raise RuntimeError("rms_weight must be a contiguous 1-D NPU tensor of y.dtype with `hidden` elements")
    elif rms_eps is not None:
        raise RuntimeError("rms_eps is given without rms_weight")
    if buf.num_shared_experts:
        if shared_l1_weights is None or shared_l2_weights is None:
            raise RuntimeError("the buffer has shared experts: pass shared_l1_weights and shared_l2_weights")
        s1_w, s1_sf = shared_l1_weights
        s2_w, s2_sf = shared_l2_weights
        si = buf.num_shared_experts * buf.intermediate_hidden
        shared_ok = (
            s1_w.shape == (2 * si, hidden)
            and s1_sf.shape in ((2 * si, hidden // 64), (2 * si // BLOCK_N, hidden // 64, BLOCK_N))
            and s2_w.shape == (hidden, si)
            and s2_sf.shape in ((hidden, si // 64), (hidden // BLOCK_N, si // 64, BLOCK_N))
        )
        if not shared_ok:
            raise RuntimeError("shared_l1_weights / shared_l2_weights must be the output of transform_weights_for_mega_moe")
    if activation_clamp is None:
        activation_clamp = float("inf")
    if isinstance(activation_clamp, (int, float)):
        clamp_value = _as_bf16_clamp(float(activation_clamp))
    else:
        clamp_value = torch.tensor(activation_clamp, dtype=torch.bfloat16).item()
    scratch = buf._get_scratch()
    if cumulative_local_expert_recv_stats is None:
        stats = scratch["stats"]
    else:
        stats = cumulative_local_expert_recv_stats
        if stats.dtype != torch.int32 or tuple(stats.shape) != (buf.num_local_experts,):
            raise RuntimeError("cumulative_local_expert_recv_stats must be int32 with one entry per local expert")
    with_rms = rms_weight is not None
    with_shared = buf.num_shared_experts > 0
    w4 = l1_weights[0].dtype == torch.int8  # packed FP4: the kernel expands the tiles
    out_dtype = "bfloat16" if y.dtype == torch.bfloat16 else str(y.dtype).replace("torch.", "")
    stage = getattr(buf, "stage", 7)
    manual = _use_manual_kernel(
        buf,
        out_dtype=out_dtype,
        with_shared=with_shared,
        with_rms=with_rms,
        stage=stage,
        w4=w4,
        low_latency=bool(low_latency),
    )
    if buf._ctx_transport == "commrw" and not manual:
        raise ValueError("CommRW requires the manual FP4 prefill schedule")
    routed_blocked = l1_weights[1].ndim == 4 and l2_weights[1].ndim == 4
    shared_blocked = not with_shared or (shared_l1_weights[1].ndim == 3 and shared_l2_weights[1].ndim == 3)
    blocked_scales = manual and routed_blocked and shared_blocked
    if not blocked_scales and (
        l1_weights[1].ndim == 4 or l2_weights[1].ndim == 4
        or (with_shared and (shared_l1_weights[1].ndim == 3 or shared_l2_weights[1].ndim == 3))
    ):
        l1_weights = _plain_weight_scale(l1_weights, 3)
        l2_weights = _plain_weight_scale(l2_weights, 3)
        if with_shared:
            shared_l1_weights = _plain_weight_scale(shared_l1_weights, 2)
            shared_l2_weights = _plain_weight_scale(shared_l2_weights, 2)
    schedule = _select_manual_schedule(buf, num_tokens, with_shared) if manual else "stream"
    key = (
        out_dtype,
        with_rms,
        with_shared,
        _TRACE,
        w4,
        _TWO_AIV and w4 and not with_shared,
        (_W4_ROWS, _W4_KG, _W4_DB, _W4_ESTAGES) if w4 else None,
        _SILU_ROWS,
        _EP_ROWS,
        _COMBINE_ROWS,
        _GROUP_FENCE,
        _Config.mad_m,
        manual,
        schedule,
        blocked_scales,
    )
    if buf._kernel is None:
        buf._kernel = {}
    if key not in buf._kernel:
        import tilelang

        builder = build_kernel
        pass_configs = None
        if manual:
            from mega_moe_manual_kernel import build_kernel as builder

            pass_configs = {"tl.enable_auto_schedule": False}
            if buf._ctx_transport == "commrw" or with_shared:
                # CommRW retains its UB workspace until the final drain. In the four-core
                # expert schedule the AIV1 dispatch lists also remain live across epilogues.
                pass_configs["tl.disable_shared_memory_reuse"] = True
        buf._kernel[key] = tilelang.compile(
            builder(
                buf,
                out_dtype=out_dtype,
                with_shared=with_shared,
                with_rms=with_rms,
                trace=_TRACE,
                w4=w4,
                stage=stage,
                **({"schedule": schedule} if manual else {}),
                **({"blocked_scales": True} if blocked_scales else {}),
            ),
            out_idx=None,
            target="ascend",
            pass_configs=pass_configs,
        )
    if os.environ.get("MEGA_DUMP_ASC"):  # debug aid: the compiled device source per rank
        path = f"/tmp/opencode/mm/mega_{os.environ['MEGA_DUMP_ASC']}_{buf.rank}.asc"
        if not os.path.exists(path):
            with open(path, "w") as f:
                f.write(buf._kernel[key].get_kernel_source())
    seq = getattr(buf, "_seq", 0) + 1
    buf._seq = seq
    kernel = buf._kernel[key]
    regs = buf._regs
    args = [
        regs["x"].tensor,
        regs["xsf"].tensor,
        regs["topk"].tensor,
        regs["topkw"].tensor,
        regs["combine"].tensor,
        regs["flags"].tensor if manual else buf._auto_flags,
        buf._get_ctx(),
        l1_weights[0],
        l1_weights[1],
        l2_weights[0],
        l2_weights[1],
        *(shared_l1_weights if with_shared else ()),
        *(shared_l2_weights if with_shared else ()),
        scratch["recv_x"],
        scratch["recv_sf"],
        scratch["l2_x"],
        scratch["l2_sf"],
        scratch["l2_y"],
        scratch["counts"],
        scratch["grouped"],
        scratch["grouped_aiv0"],
        scratch["total"],
        stats,
        scratch["meta"],
        scratch["rowof"],
        scratch["topk_stage"],
        scratch["topkw_stage"],
        scratch["zero_h"],
        scratch["zero_row"],
        *([scratch["sh_x"], scratch["sh_sf"], scratch["sh_y"]] if with_shared else []),
        y.view(-1),  # sizes ``num_tokens``; ``num_tokens == 0`` gives an empty (null) tensor: nothing is written
    ]
    if with_rms:
        args.append(rms_weight)
    args += [float(clamp_value), float(rms_eps if with_rms else 0.0), seq]
    if _TRACE:
        if "trace" not in scratch:
            scratch["trace"] = torch.empty((buf._num_blocks, 2 * _TRACE_SLOTS), dtype=torch.int32, device=stats.device)
        trace = scratch["trace"]
        trace.fill_(1 << 30)
        args.append(trace)
    if os.environ.get("MEGA_DEBUG_ARGS"):  # debug aid: the kernel's parameters next to the arguments
        for param, arg in zip(kernel.params, args):
            shape = tuple(arg.shape) if isinstance(arg, torch.Tensor) else arg
            print(
                f"[rank {buf.rank}] {str(param.dtype):14s} kernel {tuple(param.shape) if hasattr(param, 'shape') else '?'} arg {shape}",
                flush=True,
            )
    kernel(*args)
    if _TRACE:
        torch.npu.synchronize()
        tr = trace.cpu()
        reached = int((tr[:, _TRACE_SLOTS:] != (1 << 30)).sum(1).max())
        print(f"[rank {buf.rank}] wait tracer: {reached} wait statements reached; timed out (block: value<seq [flag index]):", flush=True)
        for b in range(tr.shape[0]):
            bad = [
                (n, int(tr[b, n]), int(tr[b, _TRACE_SLOTS + n]) - 1)
                for n in range(_TRACE_SLOTS)
                if tr[b, _TRACE_SLOTS + n] != (1 << 30) and tr[b, n] < seq
            ]
            if bad:
                print(f"  block {b}: {bad}", flush=True)
        print(
            f"[rank {buf.rank}] flags: ready {regs['flags'].tensor[buf._flags_layout.ready : buf._flags_layout.ready + buf.world_size].tolist()} "
            f"reads>=seq {int((regs['flags'].tensor[buf._flags_layout.reads : buf._flags_layout.slot] >= seq).sum())} "
            f"slots>=seq {int((regs['flags'].tensor[buf._flags_layout.slot : buf._flags_layout.progress] >= seq).sum())}",
            flush=True,
        )
    if os.environ.get("MEGA_DEBUG_SCRATCH") == "dump":
        torch.save(y.cpu(), f"/tmp/opencode/mm/mega_y_{buf.rank}.pt")
    if os.environ.get("MEGA_DEBUG_SCRATCH"):  # debug aid
        torch.npu.synchronize()
        print(f"[rank {buf.rank}] stats arg = {stats.tolist()} seq={seq}", flush=True)
        for name in ("counts", "total", "grouped", "stats", "meta", "rowof", "topk_stage"):
            print(f"[rank {buf.rank}] {name} = {scratch[name].flatten()[:12].tolist()} ...", flush=True)
        if os.environ.get("MEGA_DEBUG_SCRATCH") == "dump":  # the intermediate tensors of the call
            torch.save(
                {
                    **{
                        k: scratch[k].cpu()
                        for k in ("counts", "total", "grouped", "meta", "rowof", "recv_x", "recv_sf", "l2_x", "l2_sf", "l2_y")
                    },
                    "topk_stage": scratch["topk_stage"].cpu(),
                    "combine": regs["combine"].tensor.cpu(),
                    "flags": regs["flags"].tensor.cpu(),
                },
                f"/tmp/opencode/mm/mega_dbg_{buf.rank}{'_seq' + str(seq) if os.environ.get('MEGA_DUMP_CALL') == str(seq) else '_last'}.pt",
            )  # ``MEGA_DUMP_CALL`` keeps that call
