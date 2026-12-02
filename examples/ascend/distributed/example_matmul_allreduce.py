"""Fused matmul + allreduce on ``world`` NPUs: ``Out = sum_r A_r @ B_r.T`` on every rank.

Every rank computes the full product of its own inputs in 128x128 tiles and
splits the output columns with the others (rank ``r`` owns the ``r``-th of
``world`` equal parts). Each AIC/AIV block walks its tiles in three phases
inside one kernel launch:

1. For the tiles every peer owns, send the bf16 partial tile to the peer's
   ``Slot`` with a notification carrying the call's sequence number.
2. For the tiles this rank owns, wait for every peer's partial, add them to
   the local one in fp32, store the tile into ``Out`` and push it to every
   peer's receive side of the ``Stage`` buffer (``Stage[rank]`` holds the
   tiles a rank sends, ``Stage[p]`` the tiles it receives from rank ``p``).
3. After a peer's block signalled ``done`` (all of its phase-2 pushes have
   landed), copy the received tiles into ``Out`` and post ``consumed``.

Flags live in this rank's memory and carry the launch's sequence number
(``seq``): a wait for ``seq`` passes once the word is ``>= seq``. ``done``
guards the ``Slot`` buffer (a peer may overwrite it again only after this
block consumed the previous launch) and ``consumed`` guards ``Stage`` (this
block may push new tiles only after the peer copied the previous ones out).
Every rank owns a range of flag words per kind. Every rank must launch the
same sequence of kernels, so the sequence numbers stay in lockstep.

Any world size works (cards are chosen through ``ASCEND_RT_VISIBLE_DEVICES``)::

    torchrun --nproc_per_node=2 examples/ascend/distributed/example_matmul_allreduce.py
    torchrun --nproc_per_node=4 examples/ascend/distributed/example_matmul_allreduce.py

Use ``--no-bench`` to only check correctness. ``--variant cube`` / ``--variant comm``
run the same kernel without the communication / without the GEMMs; comparing their
times with the fused kernel's shows how much compute and communication overlap.
``--partial-bufs`` keeps several tiles in flight per block before a ``drain`` and
``--split`` spreads every tile over several channels (both change the protocol's
flag layout, so neither combines with ``--stamps``, which is 2-rank only).
``--stamps`` compiles the same kernel with a cycle-counter stamp before and after
every ``T.comm`` call (``PassConfigKey.TL_ASCEND_COMM_PROFILE``, inserted by the
compiler) and prints how the AIV of a block spends its time.
"""

import argparse
import os
import time

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import tilelang
import tilelang.ascend.language as T
from tilelang.transform import PassConfigKey
from tilelang.ascend.distributed import CommGroup
from tilelang.ascend.language import comm

BLOCKS = 16  # one AIC + one issuing AIV per block
COMM_SITES = 10  # T.comm calls in matmul_allreduce; --stamps keeps 2 words per site and loop iteration
TILE_M = 128
TILE_N = 128
TILE_K = 256


def matmul_allreduce(
    M: int,
    N: int,
    K: int,
    *,
    slots: int,
    ctx_numel: int,
    blocks: int = BLOCKS,
    dtype: str = "bfloat16",
    variant: str = "full",
    partial_bufs: int = 1,
    world: int = 2,
    rank: int = 0,
    split: int = 1,
):
    """Kernel factory. ``slots`` is the number of tiles a block handles per phase.

    ``split`` (``--split``) is the number of channels a block spreads every tile
    over: the tile's rows go to the peer in ``split`` pieces on channels
    ``bx * split + c``, each piece with its own flag word, because one channel
    moves about 2.7 GB/s whatever is drained around it.

    ``world`` ranks split the output columns into ``world`` equal parts, rank ``r``
    owns part ``r``. Every rank computes the tiles of the other ranks' columns
    (phase 1) and pushes them to the owner, the owner adds the ``world - 1``
    received partials to its own and stores the reduced tile (phase 2), then
    pushes it to every other rank (phase 3). ``rank`` is baked into the kernel:
    every torchrun process compiles its own.

    ``partial_bufs`` (``--partial-bufs``) is how many tiles a block keeps in its
    ``Partial`` buffers: a block sends ``partial_bufs`` tiles back to back and drains
    the channel once, so that many messages are in flight per block and the next tile's
    fixpipe does not wait for the previous tile's transfer (with one buffer it must:
    the communication engine reads ``Partial`` straight from GM).

    ``variant`` selects what the kernel does, all with the same signature:
    ``"full"`` is the fused operator, ``"cube"`` only the GEMMs plus the stores
    of this rank's tiles (no communication), ``"comm"`` everything but the GEMMs,
    which shrink to a single K-step because the fixpipe needs an L0C source (so
    its time includes 1 / (K / TILE_K) of the cube work). Timing the three
    separates the compute and communication time and shows how much the fused
    kernel overlaps them.

    ``Stamp`` receives the AIV cycle-counter stamps of ``--stamps``; the kernel
    body never touches it (the compiler inserts them, see ``COMM_SITES``).
    """
    itemsize = 2
    tile_numel = TILE_M * TILE_N
    tile_bytes = tile_numel * itemsize
    part = N // TILE_N // world  # column tiles every rank owns
    owned = part * (M // TILE_M)  # tiles per owner: each rank sends that many to every peer and reduces as many
    per_block = -(-owned // blocks)  # tiles per block: what it pushes to each peer in phase 1, and reduces in phase 2
    peers = [p for p in range(world) if p != rank]
    rows = TILE_M // split  # rows of a tile per channel
    chunk_bytes = rows * TILE_N * itemsize
    slot_flags = blocks * split * slots  # flag words per writer: (bx * split + c) * slots + w
    done_base = world * slot_flags  # flag index of the per-writer, per-block ``done`` words
    consumed_base = done_base + world * blocks  # ... and of the per-writer, per-block ``consumed`` words
    gemm_steps = {"full": K // TILE_K, "cube": K // TILE_K, "comm": 1}[variant]
    waves = -(-per_block // partial_bufs)  # groups of partial_bufs tiles per block and peer; block bx runs tile q = w * blocks + bx

    def channels(block):  # a block's channels, one per piece of a tile
        return [block * split + c for c in range(split)]

    @T.macro
    def gemm_tile(A, B, m_tile, n_tile, x_l1, w_l1, acc, steps):
        for kt in T.Pipelined(steps, num_stages=2):
            T.copy(
                A[
                    m_tile * TILE_M : (m_tile + 1) * TILE_M,
                    kt * TILE_K : (kt + 1) * TILE_K,
                ],
                x_l1,
            )
            T.copy(
                B[
                    n_tile * TILE_N : (n_tile + 1) * TILE_N,
                    kt * TILE_K : (kt + 1) * TILE_K,
                ],
                w_l1,
            )
            T.gemm(x_l1, w_l1, acc, transpose_B=True, clear_accum=kt == 0)

    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((N, K), dtype),
        Partial: T.Tensor((blocks, partial_bufs, TILE_M, TILE_N), dtype),
        Slot: T.Tensor((world, blocks, slots, TILE_M, TILE_N), dtype),  # [p]: the partials rank p pushed here
        Stage: T.Tensor((world, blocks, slots, TILE_M, TILE_N), dtype),  # [p]: reduced tiles of rank p's columns
        Out: T.Tensor((M, N), dtype),
        Flags: T.Tensor((consumed_base + world * blocks,), "int64"),
        Stamp: T.Tensor((blocks, 2 * COMM_SITES * slots), "int64"),  # profiling only, see COMM_SITES
        ctx: T.Tensor((ctx_numel,), "int64"),
        seq: T.int64,
    ):
        # One AIC and one AIV per block: the scheduler runs T.gemm and the
        # L1 copies on the AIC, everything else (copies through UB, the SIMD
        # add, the T.comm calls) on the block's first AIV.
        with T.MixedKernel(blocks, sids=1) as (bx, sid):
            x_l1 = T.alloc_l1((TILE_M, TILE_K), dtype)
            w_l1 = T.alloc_l1((TILE_N, TILE_K), dtype)
            acc = T.alloc_l0c((TILE_M, TILE_N), "float32")
            # Tiles keep their 2-D shape everywhere: the fixpipe that stores
            # ``acc`` needs a (rows x columns) region, not a flat one.
            ub_a = T.alloc_shared((TILE_M, TILE_N), dtype)  # local partial, then the sum
            ub_b = T.alloc_shared((TILE_M, TILE_N), dtype)  # the peer's partial

            # Every peer's block finished its phase 2 last launch: Slot[rank] there
            # (which phase 1 below overwrites) has been consumed.
            if variant != "cube":
                for p in peers:
                    T.comm.wait_flag(ctx, Flags, done_base + p * blocks + bx, seq - 1)
            for p in peers:  # phase 1: the tiles of p's columns, pushed to p
                for Q in T.Persistent([waves * blocks], blocks, bx):  # Q = W * blocks + bx
                    Wv: T.int32 = Q // blocks
                    for pb in [*range(partial_bufs)]:  # unrolled at trace time: one fixpipe and sync per tile
                        q: T.int32 = (Wv * partial_bufs + pb) * blocks + bx
                        if q < owned:
                            w: T.int32 = q // blocks  # this block's tile index for p
                            m_tile: T.int32 = q // part
                            h: T.int32 = q % part
                            gemm_tile(A, B, m_tile, p * part + h, x_l1, w_l1, acc, gemm_steps)
                            T.copy(acc, Partial[bx, pb, :, :])
                            if variant != "cube":
                                for c in [*range(split)]:  # unrolled at trace time: one push per piece
                                    T.comm.write_notify_nbi(
                                        ctx,
                                        p,
                                        T.comm.remote(
                                            ctx, p, "slot", (rank * blocks * slots + bx * slots + w) * tile_bytes + c * chunk_bytes
                                        ),
                                        Partial[bx, pb, c * rows : (c + 1) * rows, :],
                                        T.comm.remote(ctx, p, "flags", (rank * slot_flags + (bx * split + c) * slots + w) * 8),
                                        seq,
                                        ch=bx * split + c,
                                    )
                    if variant != "cube":
                        for ch in channels(bx):
                            T.comm.drain(ctx, p, ch=ch)  # Partial[bx, *] is reused by the next wave
            if variant != "cube":
                # Every peer's block finished its phase 3 last launch: Stage[rank] there
                # (which phase 2 below overwrites remotely) has been copied out.
                for p in peers:
                    T.comm.wait_flag(
                        ctx,
                        Flags,
                        consumed_base + p * blocks + bx,
                        seq - 1,
                        data=Stage[rank, bx, :, :, :],
                    )
            for Q in T.Persistent([waves * blocks], blocks, bx):  # Q = W * blocks + bx
                W: T.int32 = Q // blocks
                for pb in [*range(partial_bufs)]:  # unrolled at trace time: one fixpipe and sync per tile
                    q: T.int32 = (W * partial_bufs + pb) * blocks + bx
                    if q < owned:
                        w: T.int32 = q // blocks
                        m_tile: T.int32 = q // part
                        h: T.int32 = q % part
                        n_tile: T.int32 = rank * part + h  # a tile this rank owns
                        gemm_tile(A, B, m_tile, n_tile, x_l1, w_l1, acc, gemm_steps)
                        T.copy(acc, Partial[bx, pb, :, :])
                        T.copy(Partial[bx, pb, :, :], ub_a)
                        out_tile = Out[
                            m_tile * TILE_M : (m_tile + 1) * TILE_M,
                            n_tile * TILE_N : (n_tile + 1) * TILE_N,
                        ]
                        if variant != "cube":
                            # Add the peers' partials as they land, one after the other.
                            for p in peers:
                                for c in [*range(split)]:  # every piece of the peer's tile has its own flag
                                    T.comm.wait_flag(
                                        ctx, Flags, p * slot_flags + (bx * split + c) * slots + w, seq, data=Slot[p, bx, w, c * rows :, :]
                                    )
                                T.copy(Slot[p, bx, w, :, :], ub_b)
                                with T.SimdVF():
                                    # 64 lanes per step: bf16 -> fp32, add, round back to bf16.
                                    for i in range(TILE_M):
                                        for k in range(TILE_N // 64):
                                            a = T.simd.vld(ub_a[i, k * 64], dist="UNPK_B16")
                                            b = T.simd.vld(ub_b[i, k * 64], dist="UNPK_B16")
                                            a32 = T.simd.vcvt(a, "float32", part=0)
                                            b32 = T.simd.vcvt(b, "float32", part=0)
                                            T.simd.vsts(
                                                ub_a[i, k * 64],
                                                T.simd.vcvt(T.simd.vadd(a32, b32), dtype),
                                                dist="PK_B32",
                                            )
                            T.copy(ub_a, Stage[rank, bx, w, :, :])
                        T.copy(ub_a, out_tile)
                        if variant != "cube":
                            for p in peers:  # lands in the peer's Stage[rank]
                                for c in [*range(split)]:  # unrolled at trace time: one push per piece
                                    T.comm.write_nbi(
                                        ctx,
                                        p,
                                        T.comm.remote(
                                            ctx, p, "out", (rank * blocks * slots + bx * slots + w) * tile_bytes + c * chunk_bytes
                                        ),
                                        Stage[rank, bx, w, c * rows : (c + 1) * rows, :],
                                        ch=bx * split + c,
                                    )
            if variant != "cube":
                for p in peers:
                    for ch in channels(bx):
                        T.comm.drain(ctx, p, ch=ch)
                    T.comm.notify(ctx, p, T.comm.remote(ctx, p, "flags", (done_base + rank * blocks + bx) * 8), seq, ch=bx * split)
                for p in peers:
                    # data= keeps the staged tiles' readers after the wait: the flag
                    # and the tiles are different buffers, so they otherwise look independent.
                    T.comm.wait_flag(ctx, Flags, done_base + p * blocks + bx, seq, data=Stage[p, bx, :, :, :])
                    for q in T.Persistent([owned], blocks, bx):
                        m_tile: T.int32 = q // part
                        h: T.int32 = q % part
                        n_tile: T.int32 = p * part + h
                        T.copy(Stage[p, bx, q // blocks, :, :], ub_a)
                        T.copy(ub_a, Out[m_tile * TILE_M : (m_tile + 1) * TILE_M, n_tile * TILE_N : (n_tile + 1) * TILE_N])
                    T.comm.notify(
                        ctx,
                        p,
                        T.comm.remote(ctx, p, "flags", (consumed_base + rank * blocks + bx) * 8),
                        seq,
                        ch=bx * split,
                        data=Stage[p, bx, :, :, :],
                    )

    return main


def check_shape(M: int, N: int, K: int, blocks: int, world: int = 2) -> int:
    """Tiles per block and phase (a block's ``T.Persistent`` loop may end early), or a
    ValueError for a shape this kernel cannot tile: every rank must own a whole
    number of column tiles and send at least one tile per wave to every peer."""
    for name, extent, tile in (("M", M, TILE_M), ("N", N, TILE_N), ("K", K, TILE_K)):
        if extent % tile:
            raise ValueError(f"{name}={extent} must be a multiple of {tile}")
    if (N // TILE_N) % world:
        raise ValueError(f"N={N} gives {N // TILE_N} column tiles, not divisible by {world} ranks")
    tiles = (N // TILE_N // world) * (M // TILE_M)
    return -(-tiles // blocks)


# The T.comm calls of matmul_allreduce in program order (``--stamps`` brackets
# each with two stamps); ``None`` stands for the per-tile loop, whose extent is
# ``slots``. The compiler checks the count: the Stamp parameter must hold
# ``2 * COMM_SITES * slots`` words per block.
SITES = [
    ("wait_flag", []),  # the peer consumed last launch's received tiles
    ("write_notify_nbi", None),  # phase 1: push a tile of the peer's columns
    ("drain", None),
    ("wait_flag", []),  # the peer consumed last launch's reduced tiles
    ("wait_flag", None),  # phase 2: a tile of this rank's columns landed
    ("write_nbi", None),  # push the reduced tile
    ("drain", []),  # tail
    ("notify", []),  # done
    ("wait_flag", []),  # the peer's done
    ("notify", []),  # consumed
]
assert len(SITES) == COMM_SITES


def stamp_report(snapshots, *, slots: int, tiles_per_half: int, blocks: int) -> dict:
    """How the AIV of a block spends a launch, in AIV cycles.

    ``snapshots`` holds the ``Stamp`` tensors of consecutive launches, shape
    ``(launches, blocks, 2 * COMM_SITES * slots)``: word ``2 * (site + COMM_SITES * w) + k``
    of a block is the AIV cycle counter before (``k = 0``) or after (``k = 1``)
    ``SITES[site]`` in iteration ``w`` of the loop around it (sites outside the
    loops have only ``w = 0``). Every step is the median over launches and
    blocks of its total per block and, for per-tile steps, of its duration per
    tile; the phases are medians of a block's time in them.
    """
    launches = snapshots.shape[0]
    words = snapshots.view(launches, blocks, slots, COMM_SITES, 2)  # int64: the counter is ~1e14, far beyond float32's resolution

    def t(site, k):  # (launches, blocks, loop iteration); one iteration for the sites outside the loops
        return words[:, :, :, site, k]

    live = torch.tensor([[(w * blocks + bx < tiles_per_half) for w in range(slots)] for bx in range(blocks)])  # block bx runs wave w
    again = live[:, :-1] & live[:, 1:]  # ... and wave w + 1
    tiles_per_block = live.sum(dim=1)  # a block's T.Persistent loop ends early when the tiles do not divide
    active = (tiles_per_block > 0).expand(launches, blocks)  # ... or never starts when tiles_per_half < blocks
    nan = float("nan")
    steps = {}

    def step(name: str, start, end, mask) -> None:
        durations = end - start  # (launches, blocks, slots), exact in int64
        assert ((durations >= 0) | ~mask).all(), f"stamps of '{name}' are not monotonic"
        durations = durations.float().masked_fill(~mask, nan)
        steps[name] = (
            durations.nansum(dim=2).median().item(),
            durations.nanmedian().item(),
        )

    def span(name: str, start, end) -> None:
        durations = end - start  # (launches, blocks), exact in int64; idle blocks never stamp
        assert ((durations >= 0) | ~active).all(), f"stamps of '{name}' are not monotonic"
        steps[name] = (
            durations.float().masked_fill(~active, nan).nanmedian().item(),
            nan,
        )

    started = t(0, 1)[:, :, 0]  # after the first wait_flag
    last = (tiles_per_block - 1).clamp(min=0).view(1, blocks, 1).expand(launches, blocks, 1)  # a block's last phase-1 iteration
    p1_end = t(2, 1).gather(2, last).squeeze(2)  # after its last phase-1 drain
    p2_start = t(4, 0)[:, :, 0]
    tail_start, end = t(6, 0)[:, :, 0], t(9, 1)[:, :, 0]
    step(
        "wait for the fixpipe (the tile's GEMM)",
        torch.cat([started.unsqueeze(2), t(2, 1)[:, :, :-1]], dim=2),
        t(1, 0),
        live,
    )
    step("send + drain", t(1, 0), t(2, 1), live)
    step("wait for the peer's tile", t(4, 0), t(4, 1), live)
    step("add + store", t(4, 1), t(5, 0), live)
    step("push", t(5, 0), t(5, 1), live)
    step("between tiles", t(5, 1)[:, :, :-1], t(4, 0)[:, :, 1:], again)
    phases = {
        "phase 1": (t(0, 0)[:, :, 0], p1_end),
        "phase 1 -> 2": (p1_end, p2_start),  # includes the wait for ``consumed``
        "phase 2": (p2_start, tail_start),
        "tail": (tail_start, end),
    }
    for name, (start, end) in phases.items():
        span(name, start, end)
    tail_steps = (  # drain, post done, wait for the peer's done, copy the received tiles, post consumed
        ("drain", t(6, 0), t(6, 1)),
        ("post done", t(7, 0), t(7, 1)),
        ("wait for the peer's done", t(8, 0), t(8, 1)),
        ("copy the received tiles", t(8, 1), t(9, 0)),
        ("post consumed", t(9, 0), t(9, 1)),
    )
    for name, start, end in tail_steps:
        span("tail: " + name, start[:, :, 0], end[:, :, 0])
    return {
        "tiles": int(tiles_per_block[tiles_per_block > 0].float().median().item()),
        "span": sum(steps[name][0] for name in phases),
        "phases": list(phases),
        "steps": steps,
    }


def print_stamp_report(report: dict, *, label: str, us_per_call: float | None) -> None:
    span = report["span"]
    ghz = f" (about {span / us_per_call / 1e3:.2f} GHz, from the measured {us_per_call:.0f} us per call)" if us_per_call else ""
    print(f"{label} AIV of a block, medians over launches and blocks, {report['tiles']} tiles per phase, span {span:.0f} cycles{ghz}")
    steps = report["steps"]
    for phase in report["phases"]:
        print(f"{label}   {phase}: {steps[phase][0]:.0f} cycles ({steps[phase][0] / span:.0%} of the span)")
    for name, (total, per_tile) in steps.items():
        if name in report["phases"]:
            continue
        per = f", {per_tile:.0f} per tile" if per_tile == per_tile else ""
        print(f"{label}     {name}: {total:.0f}{per} ({total / span:.0%})")


def run_shape(
    group,
    ctx,
    partial,
    slot,
    stage,
    flags,
    stamp,
    M,
    N,
    K,
    *,
    slots,
    blocks,
    world,
    rank,
    args,
    sequence,
    stamps,
):
    """Compile, check and benchmark one shape.

    ``calls`` sequential launches rotate through ``input_sets`` input pairs, so the
    peer-written ``Slot`` and ``Stage`` tiles change from call to call; the output is
    checked after each of the first ``input_sets`` calls and after the last one.
    ``sequence`` is the process-wide launch counter: flag values must keep growing
    across shapes because the flags buffer is shared by every launch.
    ``stamps`` (``--stamps``) compiles with AIV cycle-counter stamps around the
    ``T.comm`` calls and reports them from the ``stamp`` tensor.
    """
    if stamps and (args.partial_bufs != 1 or world != 2 or args.split != 1):
        raise SystemExit("--stamps counts the T.comm calls of the plain 2-rank kernel; --partial-bufs, --split and more ranks change them")
    peers = [p for p in range(world) if p != rank]
    kernel = tilelang.compile(
        matmul_allreduce(
            M,
            N,
            K,
            slots=slots,
            ctx_numel=comm.ctx_layout()["numel"],
            blocks=blocks,
            variant=args.variant,
            partial_bufs=args.partial_bufs,
            world=world,
            rank=rank,
            split=args.split,
        ),
        out_idx=None,
        target="ascend",
        pass_configs={PassConfigKey.TL_ASCEND_COMM_PROFILE: "Stamp"} if stamps else None,
    )
    dist.barrier()  # the first launch waits for the peer's tiles with a bounded timeout: no rank may start while another still compiles
    sets = []
    for set_idx in range(args.input_sets):
        torch.manual_seed(42 + set_idx)  # every rank generates every rank's inputs identically (on CPU)
        inputs_cpu = [torch.randn(M, K).to(torch.bfloat16) for _ in range(world)]
        weights_cpu = [torch.randn(N, K).to(torch.bfloat16) for _ in range(world)]
        # fp32 products on the CPU (torch_npu's fp32 matmul truncates to HF32), rounded to bf16 like the kernel's partials
        partials = [(inputs_cpu[r].float() @ weights_cpu[r].float().T).to(torch.bfloat16).float() for r in range(world)]
        # bf16 partials summed in fp32 and rounded back after every add, in the kernel's order
        ref = partials[rank].to(torch.bfloat16).float()
        for p in peers:
            ref = (ref + partials[p]).to(torch.bfloat16).float()
        ref = ref.to(torch.bfloat16)
        if args.variant == "cube":  # no communication: only this rank's own columns, holding its own partial
            ref, columns = (
                partials[rank].to(torch.bfloat16),
                slice(rank * N // world, (rank + 1) * N // world),
            )
        else:
            columns = slice(None)
        # The cube and the CPU accumulate in different orders, so a partial can sit on the
        # other side of a bf16 rounding boundary; allow two ulps of the partials' magnitude.
        atol = 2 * torch.finfo(torch.bfloat16).eps * max(p.abs().max().item() for p in partials)
        sets.append((inputs_cpu[rank].npu(), weights_cpu[rank].npu(), ref, atol, columns))
    out = torch.empty((M, N), dtype=torch.bfloat16, device="npu")
    call_idx = [0]

    def call():
        mine = sets[call_idx[0] % len(sets)]
        call_idx[0] += 1
        sequence[0] += 1
        kernel(mine[0], mine[1], partial, slot, stage, out, flags, stamp, ctx, sequence[0])

    def check():
        mine = sets[(call_idx[0] - 1) % len(sets)]
        group.check_status(ctx)
        if args.variant != "comm":  # the comm variant sends uncomputed tiles
            torch.testing.assert_close(out.cpu()[:, mine[4]], mine[2][:, mine[4]], rtol=1e-2, atol=mine[3])
        print(f"[rank {rank}] M={M} N={N} K={K}: call {call_idx[0]} (input set {(call_idx[0] - 1) % len(sets)}) OK")

    label = f"[rank {rank}] M={M} N={N} K={K}:"
    for _ in range(args.calls):
        call()
        if call_idx[0] < len(sets):
            check()
    check()
    tiles_per_half = (M // TILE_M) * (N // TILE_N // world)  # tiles every rank pushes to each peer and reduces
    mine, cols = sets[(call_idx[0] - 1) % len(sets)], sets[0][4]
    err = (out.cpu().float()[:, cols] - mine[2][:, cols]).abs().max().item()
    print(f"{label} {args.calls} sequential calls over {len(sets)} input set(s) OK (max |err| {err:.3f})")

    us = None
    if args.bench:
        us, host_us = bench_collective(call, warmup=args.warmup, iters=args.iters)
        print(
            f"{label} {us:.0f} us per call on the stream, {host_us:.0f} us to enqueue, {args.variant} ({args.iters} calls, max over ranks)"
        )

    if stamps and args.variant != "cube":  # the cube variant has no T.comm call to stamp
        snapshots = []
        for _ in range(args.stamp_calls):
            stamp.zero_()  # a launch that aborts early (bounded wait) must show zeros, not stale words
            call()
            torch.npu.synchronize()
            snapshots.append(stamp.cpu())
        report = stamp_report(
            torch.stack(snapshots),
            slots=slots,
            tiles_per_half=tiles_per_half,
            blocks=blocks,
        )
        print_stamp_report(report, label=label, us_per_call=us)

    # Flag audit, after the last launch of this shape (the stamps loop has no barrier between the
    # ranks, so a rank checking earlier would see the flags of the peer's next calls). Slot flags
    # this shape's T.Persistent loops reach (block bx runs wave w only if w * blocks + bx < tiles),
    # plus the per-block done and consumed flags. The peer's last done/consumed notifies are
    # posted at the very end of its kernel, outside this rank's stream: poll until they landed.
    slot_flags = blocks * args.split * slots
    used = [
        p * slot_flags + (bx * args.split + c) * slots + w
        for p in peers
        for bx in range(blocks)
        for c in range(args.split)
        for w in range(slots)
        if w * blocks + bx < tiles_per_half
    ]
    used += [world * slot_flags + kind * world * blocks + p * blocks + bx for p in peers for kind in range(2) for bx in range(blocks)]
    deadline = time.time() + 10
    while True:
        flags_ok = flags.cpu().tolist()
        if args.variant == "cube" or all(flags_ok[i] == sequence[0] for i in used):
            break
        assert time.time() < deadline, f"flags {flags_ok} for sequence {sequence[0]}"
        time.sleep(0.02)


def bench_collective(call, *, warmup: int, iters: int) -> tuple[float, float]:
    """Microseconds per ``call()`` on the device's stream and on the host, the max over
    all ranks.

    Every rank runs exactly ``warmup + iters`` calls: a per-rank adaptive loop (as in
    ``do_bench``) would desynchronise the ranks' sequence numbers. The device figure is
    the mean time between an event pair recorded around each launch, the host figure
    the time to enqueue a call. They agree while the device is the bottleneck; a host
    figure close to the device one means the launches, not the kernel, set the pace
    (machine load), and the device figure is then an upper bound on the kernel's time.
    """
    for _ in range(warmup):
        call()
    torch.npu.synchronize()
    dist.barrier()
    starts = [torch.npu.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.npu.Event(enable_timing=True) for _ in range(iters)]
    start = time.perf_counter()
    for i in range(iters):
        starts[i].record()
        call()
        ends[i].record()
    host_us = (time.perf_counter() - start) / iters * 1e6
    torch.npu.synchronize()
    device_us = sum(s.elapsed_time(e) for s, e in zip(starts, ends)) / iters * 1e3
    us = torch.tensor([device_us, host_us], dtype=torch.float64)
    dist.all_reduce(us, op=dist.ReduceOp.MAX)
    return us[0].item(), us[1].item()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m", type=int, action="append", help="M (repeatable; default 256, 1024, 4096)")
    parser.add_argument("--n", type=int, default=2048, help="N")
    parser.add_argument("--k", type=int, default=2048, help="K")
    parser.add_argument("--blocks", type=int, default=BLOCKS, help="AIC/AIV blocks")
    parser.add_argument("--calls", type=int, default=100, help="sequential kernel calls per shape")
    parser.add_argument(
        "--bench",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="benchmark after correctness checks",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="untimed calls before the benchmark (same on every rank)",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=200,
        help="timed calls in the benchmark (same on every rank)",
    )
    parser.add_argument(
        "--input-sets",
        type=int,
        default=2,
        help="input pairs the sequential calls rotate through",
    )
    parser.add_argument(
        "--variant",
        choices=("full", "cube", "comm"),
        default="full",
        help="what the kernel does (see matmul_allreduce)",
    )
    parser.add_argument(
        "--stamps",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="stamp every T.comm call with the AIV cycle counter and report it",
    )
    parser.add_argument(
        "--stamp-calls",
        type=int,
        default=10,
        help="launches to average the stamps over",
    )
    parser.add_argument(
        "--split",
        type=int,
        default=1,
        help="channels every block spreads a tile over (TILE_M must be divisible; more channels, more flag words)",
    )
    parser.add_argument(
        "--partial-bufs",
        type=int,
        default=1,
        help="Partial buffers per block: that many tiles are in flight before the channel is drained",
    )
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.npu.set_device(local_rank)
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    world = dist.get_world_size()
    if world < 2:
        raise SystemExit("this example needs at least 2 ranks")

    blocks = args.blocks
    channels = blocks * args.split  # `split` channels per block, all issued by the block's AIV
    comm.configure(max_peers=world, channels_per_peer=channels)
    shapes = [(m, args.n, args.k) for m in args.m or [256, 1024, 4096]]
    slots = max(check_shape(m, n, k, blocks, world) for m, n, k in shapes)
    with CommGroup.from_process_group(channels_per_peer=channels) as group:
        print(f"[rank {rank}] {group.describe()}")
        # [p]: written by rank p (slot: its partials of this rank's columns; stage: its reduced tiles)
        slot = group.zeros((world, blocks, slots, TILE_M, TILE_N), torch.bfloat16, tag="slot")
        stage = group.zeros((world, blocks, slots, TILE_M, TILE_N), torch.bfloat16, tag="out")
        flags = group.zeros((world * channels * slots + 2 * world * blocks,), torch.int64, tag="flags")  # per writer: slot, done, consumed
        dist.barrier()  # every rank has registered before the channels exchange them
        ctx = group.make_ctx(
            {"slot": slot, "out": stage, "flags": flags},
            flags_local=flags,
            flag_count=flags.tensor.numel(),
        )
        partial = torch.empty(
            (blocks, args.partial_bufs, TILE_M, TILE_N),
            dtype=torch.bfloat16,
            device="npu",
        )
        stamp = torch.zeros((blocks, 2 * COMM_SITES * slots), dtype=torch.int64, device="npu")
        for p in range(world):
            if p != rank:
                print(f"[rank {rank}] {channels} channel(s) per peer, remote mems of rank {p}: {group.remote_tags(p)}")

        sequence = [0]  # sequence number of the last launch, shared by all shapes
        for M, N, K in shapes:
            run_shape(
                group,
                ctx,
                partial,
                slot.tensor,
                stage.tensor,
                flags.tensor,
                stamp,
                M,
                N,
                K,
                slots=slots,
                blocks=blocks,
                world=world,
                rank=rank,
                args=args,
                sequence=sequence,
                stamps=args.stamps,
            )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
