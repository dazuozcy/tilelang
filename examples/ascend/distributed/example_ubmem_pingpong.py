"""Minimal UB_MEM direct transport round trip on two NPUs.

Each rank pushes its own payload into the peer's registered window and pulls
the peer's payload back, synchronizing through remote ``release`` stores and
local ``acquire`` waits::

    push:  tile -> T.peer("slot", peer)[0:32]; T.peer("flags", peer)[PUSH] = PUSH_SEQ
    pull:  wait_until(Flags[PULL] >= PULL_SEQ); T.peer("slot", peer)[32:64] -> tile

This exercises the whole ``ubmem_direct`` stack on real hardware: HCCL UB_MEM
channel acquisition, per-peer/per-window signed offsets, the device ABI of
``T.symm.*``, release/acquire fences, the local ``wait_until`` timeout budget,
and the Host-visible ``check_ctx`` status word::

    torchrun --nproc_per_node=2 examples/ascend/distributed/example_ubmem_pingpong.py

It does NOT stress memory-ordering under contention, concurrent window
traffic, or timeout/trap paths; those need a dedicated protocol harness.
"""

import os

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.distributed import CommError, CommGroup

WORLD = 2
WINDOW_NUMEL = 64  # "slot" window: [0:32] the peer pushes here, [32:64] this rank's pull source
PAYLOAD_NUMEL = 32  # 64 bytes: the smallest bfloat16 transfer the DMA requires (32-byte multiple)
PUSH_FLAG, PULL_FLAG = 0, 1  # flag words of the peer's "flags" window
PUSH_SEQ, PULL_SEQ = 42, 7  # values those words carry
TIMEOUT_CYCLES = 20_000_000


def pingpong_kernel(rank: int, peer: int, max_peers: int = WORLD):
    """One launch performs both directions once; ``rank`` is baked in per process."""
    ctx_numel = 8 + max_peers * 2  # ubmem_direct ctx layout: header + peer * windows

    @T.prim_func
    def main(
        Slot: T.Tensor((WINDOW_NUMEL,), "bfloat16"),
        Flags: T.Tensor((8,), "int64"),
        Payload: T.Tensor((PAYLOAD_NUMEL,), "bfloat16"),
        Got: T.Tensor((WINDOW_NUMEL,), "bfloat16"),
        ctx: T.Tensor((ctx_numel,), "int64"),
    ):
        with T.MixedKernel(1, sids=1) as (bx, sid):
            tile = T.alloc_shared((PAYLOAD_NUMEL,), "bfloat16")
            T.copy(Payload[0:PAYLOAD_NUMEL], tile)
            with T.symm.scope(ctx, peers=[peer], max_peers=max_peers, windows={"slot": Slot, "flags": Flags}):
                # Publish this rank's payload in its own window, then release it.
                T.copy(tile, Slot[PAYLOAD_NUMEL : 2 * PAYLOAD_NUMEL])
                T.symm.store(T.peer("flags", peer)[PULL_FLAG], PULL_SEQ, order="release", data=Slot)
                # Push the payload into the peer's window, then release it.
                T.symm.put(T.peer("slot", peer)[0:PAYLOAD_NUMEL], tile)
                T.symm.store(T.peer("flags", peer)[PUSH_FLAG], PUSH_SEQ, order="release", data=tile)
                # Pull the peer's published payload once its release is visible.
                T.symm.wait_until(Flags[PULL_FLAG], value=PULL_SEQ, order="acquire", timeout_cycles=TIMEOUT_CYCLES, data=Flags)
                T.symm.get(tile, T.peer("slot", peer)[PAYLOAD_NUMEL : 2 * PAYLOAD_NUMEL])
                T.copy(tile, Got[0:PAYLOAD_NUMEL])
                # Receive the peer's push into this rank's window, then read it.
                # Read it back through UB: a direct GM->GM T.copy is not the DMA
                # path this transport defines.
                T.symm.wait_until(Flags[PUSH_FLAG], value=PUSH_SEQ, order="acquire", timeout_cycles=TIMEOUT_CYCLES, data=Flags)
                T.copy(Slot[0:PAYLOAD_NUMEL], tile)
                T.copy(tile, Got[PAYLOAD_NUMEL : 2 * PAYLOAD_NUMEL])

    return main


def main():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.npu.set_device(local_rank)
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != WORLD:
        raise SystemExit(f"this example needs exactly {WORLD} ranks, got {world}")
    peer = 1 - rank

    with CommGroup.from_process_group(channels_per_peer=1, max_peers=world) as group:
        slot = group.zeros((WINDOW_NUMEL,), torch.bfloat16, tag="slot")
        flags = group.zeros((8,), torch.int64, tag="flags")
        # A per-rank size mismatch must be visible through the real HCCL
        # exchange; register it before channels acquire the tag list.
        mismatched = group.zeros((WINDOW_NUMEL + 32 * rank,), torch.bfloat16, tag="slot_bad")
        dist.barrier()  # every rank has registered before the channels resolve addresses
        ctx = group.make_ctx({"slot": slot, "flags": flags}, transport="ubmem_direct")

        # The device ABI: a signed per-peer/per-window offset from the local base.
        offset = group.remote_addr(peer, "slot", transport="ubmem_direct") - slot.tensor.data_ptr()
        assert int(ctx[8 + peer * 2]) == offset, (int(ctx[8 + peer * 2]), offset)
        assert int(ctx[8 + peer * 2 + 1]) == group.remote_addr(peer, "flags", transport="ubmem_direct") - flags.tensor.data_ptr()

        payload = torch.arange(PAYLOAD_NUMEL, dtype=torch.float32).add(100 + rank * 10).to(torch.bfloat16).npu()
        got = torch.empty((WINDOW_NUMEL,), dtype=torch.bfloat16, device="npu")
        kernel = tilelang.compile(pingpong_kernel(rank=rank, peer=peer), out_idx=None, target="ascend")
        dist.barrier()  # the waits are bounded, so no rank may start while another still compiles
        kernel(slot.tensor, flags.tensor, payload, got, ctx)
        torch.npu.synchronize()
        group.check_ctx(ctx)  # raises if the device published a failure status

        expected = (torch.arange(PAYLOAD_NUMEL, dtype=torch.float32) + 100 + peer * 10).to(torch.bfloat16)
        got_host = got.cpu().float()  # D2H first: this CANN install lacks the Cast/InplaceCopy JSON for on-device casts
        error = max(
            (got_host[0:PAYLOAD_NUMEL] - expected).abs().max().item(),  # pull path: remote -> UB -> GM
            (got_host[PAYLOAD_NUMEL:] - expected).abs().max().item(),  # push path: remote UB -> my GM
        )
        worst = torch.tensor(error, dtype=torch.float64)
        dist.all_reduce(worst, op=dist.ReduceOp.MAX)
        if worst.item() != 0.0:
            raise SystemExit(f"[rank {rank}] payload mismatch, max error {worst.item()}")
        print(f"[rank {rank}] ubmem_direct put/get round trip OK (max |err| {worst.item():.1f})")

        # Real HCCL address resolution also reports the peer's window size: a
        # disagreement between ranks is rejected before any device work starts.
        try:
            group.make_ctx({"slot_bad": mismatched, "flags": flags}, transport="ubmem_direct")
        except CommError as error:
            assert "remote size" in str(error) and "!= local size" in str(error)
            print(f"[rank {rank}] window size mismatch rejected: {error}")
        else:
            raise SystemExit("make_ctx accepted a remote window size mismatch")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
