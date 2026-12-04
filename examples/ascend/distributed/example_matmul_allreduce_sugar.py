"""Fused matmul + allreduce on ``world`` NPUs, written with the communication DSL.

``Out = sum_r A_r @ B_r.T`` on every rank. This is the algorithm of
``example_matmul_allreduce.py`` on branch ``feat/ascend-commrw-matmul-allreduce``
(hand-written CommRW calls); here the communication is the Rank layer of the
DSL, ``T.put`` / ``T.wait`` ... inside ``with T.team_scope(...)``::

    with T.team_scope(ctx, program=bx, peers=peers,
                      windows={"slot": Slot, "out": Stage, "flags": Flags}, stride=split):
        T.put_with_notify(p, "slot", off, Partial[bx, 0, :, :], flag_index, seq, c=c)
        T.drain(p, c=c)
        T.wait(flag_index, seq, data=Slot[p, bx, 0, :, :])
        T.signal(p, done_index, seq, data=Stage[rank, bx, :, :, :])

The kernel addresses peers and symmetric windows; the compiler makes the
channel-level decisions before scheduling:

- ``commit``: a transfer is queued, and one doorbell per channel is rung at the
  end of the loop iteration (or before the next ``T.wait`` / ``T.drain`` /
  at an explicit ``T.flush``);
- ``lock`` / ``unlock``: none here, every block drives its own channels
  (``program=bx`` with ``stride=split`` channels per peer);
- addresses: the channel handles and the peers' window bases are bound once at
  the entry of the scope; the calls only add offsets.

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

    torchrun --nproc_per_node=2 examples/ascend/distributed/example_matmul_allreduce_sugar.py
    torchrun --nproc_per_node=4 examples/ascend/distributed/example_matmul_allreduce_sugar.py

Use ``--no-bench`` to only check correctness. ``--variant cube`` / ``--variant comm``
run the same kernel without the communication / without the GEMMs; comparing their
times with the fused kernel's shows how much compute and communication overlap.
``--partial-bufs`` keeps several tiles in flight per block before a ``T.drain`` and
``--split`` spreads every tile over several channels (both change the protocol's
flag layout).
"""

import argparse
import os
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.distributed import CommGroup
from tilelang.ascend.language import comm_sugar

BLOCKS = 16  # one AIC + one issuing AIV per block
TILE_M = 128
TILE_N = 128
TILE_K = 256

__all__ = ["BLOCKS", "TILE_K", "TILE_M", "TILE_N", "check_shape", "matmul_allreduce", "main"]
WINDOWS = ("slot", "out", "flags")  # the symmetric windows, in the order of ctx


def matmul_allreduce(
    M: int,
    N: int,
    K: int,
    *,
    slots: int,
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
    channels = blocks * split  # `split` channels per block, all issued by the block's AIV
    slot_flags = blocks * split * slots  # flag words per writer: (bx * split + c) * slots + w
    done_base = world * slot_flags  # flag index of the per-writer, per-block ``done`` words
    consumed_base = done_base + world * blocks  # ... and of the per-writer, per-block ``consumed`` words
    gemm_steps = {"full": K // TILE_K, "cube": K // TILE_K, "comm": 1}[variant]
    waves = -(-per_block // partial_bufs)  # groups of partial_bufs tiles per block and peer; block bx runs tile q = w * blocks + bx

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
        ctx: T.Tensor((comm_sugar.ctx_layout(max_peers=world, channels_per_peer=channels, windows=WINDOWS)["numel"],), "int64"),
        seq: T.int64,
    ):
        # One AIC and one AIV per block: the scheduler runs T.gemm and the
        # L1 copies on the AIC, everything else (copies through UB, the SIMD
        # add, the comm calls) on the block's first AIV.
        with T.MixedKernel(blocks, sids=1) as (bx, sid):
            x_l1 = T.alloc_l1((TILE_M, TILE_K), dtype)
            w_l1 = T.alloc_l1((TILE_N, TILE_K), dtype)
            acc = T.alloc_l0c((TILE_M, TILE_N), "float32")
            # Tiles keep their 2-D shape everywhere: the fixpipe that stores
            # ``acc`` needs a (rows x columns) region, not a flat one.
            ub_a = T.alloc_shared((TILE_M, TILE_N), dtype)  # local partial, then the sum
            ub_b = T.alloc_shared((TILE_M, TILE_N), dtype)  # the peer's partial

            # This block's view of the team: block bx drives channels bx * split + c to
            # every peer; the symmetric windows are addressed by name.
            # cube variant: no communication, so no scope.
            team_scope = (
                T.team_scope(
                    ctx,
                    program=bx,
                    peers=peers,
                    windows={"slot": Slot, "out": Stage, "flags": Flags},
                    stride=split,
                    channels_per_peer=channels,
                )
                if variant != "cube"
                else nullcontext()
            )
            with team_scope:
                # Every peer's block finished its phase 2 last launch: Slot[rank] there
                # (which phase 1 below overwrites) has been consumed.
                if variant != "cube":
                    for p in peers:
                        T.wait(done_base + p * blocks + bx, seq - 1)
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
                                        T.put_with_notify(
                                            p,
                                            "slot",
                                            (rank * blocks * slots + bx * slots + w) * tile_bytes + c * chunk_bytes,
                                            Partial[bx, pb, c * rows : (c + 1) * rows, :],
                                            rank * slot_flags + (bx * split + c) * slots + w,
                                            seq,
                                            c=c,
                                        )
                        if variant != "cube":
                            for c in [*range(split)]:
                                T.drain(p, c=c)  # Partial[bx, *] is reused by the next wave
                if variant != "cube":
                    # Every peer's block finished its phase 3 last launch: Stage[rank] there
                    # (which phase 2 below overwrites remotely) has been copied out.
                    for p in peers:
                        T.wait(consumed_base + p * blocks + bx, seq - 1, data=Stage[rank, bx, :, :, :])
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
                                        T.wait(p * slot_flags + (bx * split + c) * slots + w, seq, data=Slot[p, bx, w, c * rows :, :])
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
                                        T.put(
                                            p,
                                            "out",
                                            (rank * blocks * slots + bx * slots + w) * tile_bytes + c * chunk_bytes,
                                            Stage[rank, bx, w, c * rows : (c + 1) * rows, :],
                                            c=c,
                                        )
                if variant != "cube":
                    for p in peers:
                        for c in [*range(split)]:
                            T.drain(p, c=c)
                        T.signal(p, done_base + rank * blocks + bx, seq)
                    for p in peers:
                        # data= keeps the staged tiles' readers after the wait: the flag
                        # and the tiles are different buffers, so they otherwise look independent.
                        T.wait(done_base + p * blocks + bx, seq, data=Stage[p, bx, :, :, :])
                        for q in T.Persistent([owned], blocks, bx):
                            m_tile: T.int32 = q // part
                            h: T.int32 = q % part
                            n_tile: T.int32 = p * part + h
                            T.copy(Stage[p, bx, q // blocks, :, :], ub_a)
                            T.copy(ub_a, Out[m_tile * TILE_M : (m_tile + 1) * TILE_M, n_tile * TILE_N : (n_tile + 1) * TILE_N])
                        T.signal(p, consumed_base + rank * blocks + bx, seq, data=Stage[p, bx, :, :, :])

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


def run_shape(
    group,
    ctx,
    partial,
    slot,
    stage,
    flags,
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
):
    """Compile, check and benchmark one shape.

    ``calls`` sequential launches rotate through ``input_sets`` input pairs, so the
    peer-written ``Slot`` and ``Stage`` tiles change from call to call; the output is
    checked after each of the first ``input_sets`` calls and after the last one.
    ``sequence`` is the process-wide launch counter: flag values must keep growing
    across shapes because the flags buffer is shared by every launch.
    """
    peers = [p for p in range(world) if p != rank]
    kernel = tilelang.compile(
        matmul_allreduce(
            M,
            N,
            K,
            slots=slots,
            blocks=blocks,
            variant=args.variant,
            partial_bufs=args.partial_bufs,
            world=world,
            rank=rank,
            split=args.split,
        ),
        out_idx=None,
        target="ascend",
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
        kernel(mine[0], mine[1], partial, slot, stage, out, flags, ctx, sequence[0])

    def check():
        mine = sets[(call_idx[0] - 1) % len(sets)]
        torch.npu.synchronize()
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

    if args.bench:
        us, host_us = bench_collective(call, warmup=args.warmup, iters=args.iters)
        print(
            f"{label} {us:.0f} us per call on the stream, {host_us:.0f} us to enqueue, {args.variant} ({args.iters} calls, max over ranks)"
        )

    # The peers' notifications for the calls above must have landed before this rank
    # goes on (the next shape waits for the peer's next sequence numbers, so a rank
    # checking earlier would see the flags of the peer's next calls). Slot flags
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
    shapes = [(m, args.n, args.k) for m in args.m or [256, 1024, 4096]]
    slots = max(check_shape(m, n, k, blocks, world) for m, n, k in shapes)
    with CommGroup.from_process_group(channels_per_peer=channels, max_peers=world) as group:
        # [p]: written by rank p (slot: its partials of this rank's columns; stage: its reduced tiles)
        slot = group.zeros((world, blocks, slots, TILE_M, TILE_N), torch.bfloat16, tag="slot")
        stage = group.zeros((world, blocks, slots, TILE_M, TILE_N), torch.bfloat16, tag="out")
        flags = group.zeros((world * channels * slots + 2 * world * blocks,), torch.int64, tag="flags")  # per writer: slot, done, consumed
        dist.barrier()  # every rank has registered before the channels exchange them
        ctx = group.make_ctx({"slot": slot, "out": stage, "flags": flags})
        partial = torch.empty(
            (blocks, args.partial_bufs, TILE_M, TILE_N),
            dtype=torch.bfloat16,
            device="npu",
        )
        print(f"[rank {rank}] {channels} channel(s) per peer")

        sequence = [0]  # sequence number of the last launch, shared by all shapes
        for M, N, K in shapes:
            run_shape(
                group,
                ctx,
                partial,
                slot.tensor,
                stage.tensor,
                flags.tensor,
                M,
                N,
                K,
                slots=slots,
                blocks=blocks,
                world=world,
                rank=rank,
                args=args,
                sequence=sequence,
            )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
