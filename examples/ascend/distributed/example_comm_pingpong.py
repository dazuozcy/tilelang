"""Ping-pong between every pair of ranks with the CommRW primitives (``T.comm.*``).

Every rank fills ``Out`` with a rank-specific pattern. Each AIV block writes
its ``Out`` row to every peer's ``Slot`` buffer with a notification (row ``rank``
of the peer's ``Slot``, flag word ``rank * blocks + bx`` of its ``Flags``), waits
for every peer's write to land, then pulls every peer's ``Out`` row into the
local ``Dst`` buffer with one-sided reads. Each block owns one channel per peer
and issues from one AIV (``T.Vector(vector=1)``). The host verifies every copy
and the device status words after every round.

Any world size >= 2 works (cards are chosen through ``ASCEND_RT_VISIBLE_DEVICES``)::

    torchrun --nproc_per_node=2 examples/ascend/distributed/example_comm_pingpong.py
    torchrun --nproc_per_node=4 examples/ascend/distributed/example_comm_pingpong.py

Use ``--no-bench`` to only check correctness.
"""

import argparse
import os

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.distributed import CommGroup
from tilelang.ascend.language import comm
from tilelang.profiler import do_bench

ROW_BYTES = 512  # per block, both for the data rows and one flag word


def pingpong(blocks: int, ctx_numel: int, world: int, rank: int):
    """The kernel of ``rank`` in a ``world``-rank group. ``rank`` is baked in
    (every torchrun process compiles its own kernel), so the peer loop is a
    Python loop over the other ranks."""
    cols = ROW_BYTES // 2  # bfloat16 elements per row
    peers = [p for p in range(world) if p != rank]
    flag_count = blocks  # one flag word per block and per writer

    @T.prim_func
    def main(
        Out: T.Tensor((blocks, cols), "bfloat16"),
        Slot: T.Tensor((world, blocks, cols), "bfloat16"),  # [p]: rank p's copy of its Out
        Dst: T.Tensor((len(peers), blocks, cols), "bfloat16"),  # [j]: peers[j]'s Out
        Flags: T.Tensor((world * flag_count,), "int64"),  # [p * flag_count + i]: written by rank p
        ctx: T.Tensor((ctx_numel,), "int64"),
        seq: T.int64,
    ):
        with T.Kernel(blocks) as bx:  # noqa: SIM117
            with T.Vector(vector=1):
                # Push to every peer first, then collect: the pushes of all
                # ranks are in flight while the first flag is waited for.
                for p in peers:
                    T.comm.write_notify_nbi(
                        ctx,
                        p,
                        T.comm.remote(ctx, p, "slot", (rank * blocks + bx) * ROW_BYTES),
                        Out[bx, :],
                        T.comm.remote(ctx, p, "flags", (rank * flag_count + bx) * 8),
                        seq,
                        ch=bx,
                    )
                    T.comm.drain(ctx, p, ch=bx)
                for j, p in enumerate(peers):
                    T.comm.wait_flag(ctx, Flags, p * flag_count + bx, seq)
                    T.comm.read_nbi(ctx, p, Dst[j, bx, :], T.comm.remote(ctx, p, "out", bx * ROW_BYTES), ch=bx)
                    T.comm.drain(ctx, p, ch=bx)

    return main


def fill(rank: int, blocks: int) -> torch.Tensor:
    """Rank-specific exact-in-bfloat16 pattern: (rank + 1) * 100 + row."""
    rows = torch.arange(blocks, dtype=torch.float32).view(blocks, 1)
    return ((rank + 1) * 100 + rows).expand(blocks, ROW_BYTES // 2).contiguous()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=8, help="AIV blocks (rows of 512 B each)")
    parser.add_argument("--rounds", type=int, default=20, help="ping-pong rounds")
    parser.add_argument("--bench", action=argparse.BooleanOptionalAction, default=True, help="benchmark after correctness checks")
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.npu.set_device(local_rank)
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    world = dist.get_world_size()
    peers = [p for p in range(world) if p != rank]
    if world < 2:
        raise SystemExit("this example needs at least 2 ranks")

    blocks = args.blocks
    # One channel per AIV block so the blocks transfer in parallel (every
    # T.comm primitive takes the channel's cross-AI-Core lock, so sharing a
    # channel would only serialise them); the Ctx then stores `blocks` handles
    # per peer.
    comm.configure(channels_per_peer=blocks)
    with CommGroup.from_process_group(channels_per_peer=blocks) as group:
        print(f"[rank {rank}] {group.describe()}")
        out = group.register(fill(rank, blocks).to(torch.bfloat16).npu(), tag="out")  # static, read by the peer
        dst_tensor = torch.zeros((len(peers), blocks, ROW_BYTES // 2), dtype=torch.bfloat16, device="npu")
        flags_tensor = torch.zeros((world * blocks,), dtype=torch.int64, device="npu")
        slot = group.register(
            torch.zeros((world, blocks, ROW_BYTES // 2), dtype=torch.bfloat16, device="npu"), tag="slot"
        )  # [p]: written by rank p
        flags = group.register(flags_tensor, tag="flags")
        dist.barrier()  # every rank has registered before the channels exchange them
        ctx = group.make_ctx({"slot": slot, "out": out, "flags": flags}, flags_local=flags, flag_count=blocks)
        layout = comm.ctx_layout()
        for p in peers:
            print(f"[rank {rank}] {blocks} channel(s) per peer, remote mems of rank {p}: {group.remote_tags(p)}")

        kernel = tilelang.compile(pingpong(blocks, layout["numel"], world, rank), out_idx=None, target="ascend")
        peer_out = [fill(p, blocks).to(torch.bfloat16) for p in peers]

        for seq in range(1, args.rounds + 1):
            kernel(out.tensor, slot.tensor, dst_tensor, flags.tensor, ctx, seq)
            group.check_status(ctx)
            for j, p in enumerate(peers):
                torch.testing.assert_close(slot.tensor[p].cpu(), peer_out[j], rtol=0, atol=0)
                torch.testing.assert_close(dst_tensor[j].cpu(), peer_out[j], rtol=0, atol=0)
            got = flags.tensor.cpu().view(world, blocks).tolist()
            for p in peers:
                assert got[p] == [seq] * blocks, f"round {seq}: flags of rank {p} {got[p]} != {seq}"
            # The flag values are round numbers: keep the ranks in step so a
            # fast rank cannot start the next round before the others have checked.
            dist.barrier()
        print(
            f"[rank {rank}] {args.rounds} rounds OK with {len(peers)} peer(s): write_notify_nbi, wait_flag and read_nbi "
            f"all verified on {blocks} AIV block(s)"
        )

        if args.bench:
            nbytes = 2 * len(peers) * blocks * ROW_BYTES  # one write and one read per peer per round
            latency_ms = do_bench(
                lambda: kernel(out.tensor, slot.tensor, dst_tensor, flags.tensor, ctx, 1), backend="wall", warmup=10, rep=50
            )
            print(
                f"[rank {rank}] round latency {latency_ms * 1e3:.1f} us, "
                f"{nbytes / (latency_ms * 1e-3) / 1e9:.3f} GB/s ({nbytes} B moved per rank)"
            )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
