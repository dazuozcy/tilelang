"""MegaMoE (``fp8_fp4_mega_moe``) on Ascend NPUs, checked against a torch reference.

Every rank owns ``num_experts // world`` routed experts and runs one persistent
kernel per call: dispatch (pull), Linear1, SwiGLU + fp8 quant, Linear2, combine
(push) and the weighted reduction. Start it with torchrun on directly connected cards, for example::

    TL_COMM_CARDS=0,1 source ascend-commrw-activate.sh
    torchrun --nproc_per_node=2 examples/ascend/distributed/example_mega_moe.py
    TL_COMM_CARDS=0,1,2,3 source ascend-commrw-activate.sh
    torchrun --nproc_per_node=4 examples/ascend/distributed/example_mega_moe.py --tokens 64 1024 4096

``--no-bench`` skips the timing. ``--routing skew`` concentrates the routes on
a few experts (they must still fit in the per-expert slot, see ``SymmBuffer``).
"""

import argparse
import importlib
import os
import sys
import time

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from tilelang.ascend.distributed import CommGroup

# Keep one launch entry point for all kernel variants. The default is the
# checked-in implementation; experimental modules live under ``tmp/``.
_mega_module = os.environ.get("MEGA_MODULE", "mega_moe")
if _mega_module != "mega_moe":
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "tmp"))
_mega = importlib.import_module(_mega_module)
SymmBuffer = _mega.SymmBuffer
_num_blocks = _mega._num_blocks
_unpack_fp4 = _mega._unpack_fp4
fp8_fp4_mega_moe = _mega.fp8_fp4_mega_moe
transform_weights_for_mega_moe = _mega.transform_weights_for_mega_moe


def quant_sim(values: torch.Tensor) -> torch.Tensor:
    """The kernel's fp8 quantization: UE8M0 scale per 32 columns from the BF16 bits of the row max."""
    rows, cols = values.shape
    groups = values.abs().reshape(rows, cols // 32, 32).amax(dim=-1)
    bits = groups.to(torch.bfloat16).view(torch.int16) & 0x7FFF
    exponent = ((bits.clamp_min(14433) - 993) >> 7) & 0xFF
    scale = torch.pow(2.0, exponent.float() - 127)
    scaled = (values.reshape(rows, cols // 32, 32) / scale.unsqueeze(-1)).reshape(rows, cols)
    return (scaled.to(torch.float8_e4m3fn).float().reshape(rows, cols // 32, 32) * scale.unsqueeze(-1)).reshape(rows, cols)


def dequant(data: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """fp8 values times ``2 ** (exponent - 127)`` per 32 columns (two exponents per int16)."""
    shape = data.shape
    exponent = scales.view(torch.uint8).reshape(*shape[:-1], shape[-1] // 32).float()
    scale = torch.pow(2.0, exponent - 127).reshape(*shape[:-1], shape[-1] // 32, 1).expand(*shape[:-1], shape[-1] // 32, 32)
    return (data.float().reshape(*shape[:-1], shape[-1] // 32, 32) * scale).reshape(shape)


def reference_routes(src_x, src_sf, src_idx, src_w, expert_w, expert_base, clamp):
    """The rows of one source rank routed to this rank's experts, in fp32 on the CPU.

    ``expert_w(local)`` returns the CPU (w1, w1_sf, w2, w2_sf) of one expert. The
    intermediate follows the kernel: SwiGLU -> BF16 -> fp8 (quant_sim) -> Linear2 -> BF16;
    the topk weights are applied in the fp32 reduction.
    """
    tokens, hidden = src_x.shape
    out = torch.zeros((tokens, hidden), dtype=torch.float32)
    x_dq = dequant(src_x, src_sf).reshape(tokens, hidden)
    for local in range(expert_w.num_experts):
        tok, slot = (src_idx == expert_base + local).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        w1, w1_sf, w2, w2_sf = expert_w(local)
        w1, w2 = _unpack_fp4(w1).float(), _unpack_fp4(w2).float()
        h = x_dq[tok] @ dequant(w1, w1_sf).t()
        half = h.shape[1] // 2
        gate, up = h[:, :half].clamp(-clamp, clamp), h[:, half:].clamp(-clamp, clamp)
        act = torch.nn.functional.silu(gate) * up
        l2_in = quant_sim(act.to(torch.bfloat16).float())
        l2_out = (l2_in @ dequant(w2, w2_sf).t()).to(torch.bfloat16).float()
        out.index_add_(0, tok, l2_out * src_w[tok, slot].unsqueeze(1))
    return out


def calc_diff(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--intermediate-hidden", type=int, default=512)
    parser.add_argument("--num-experts", type=int, default=32)
    parser.add_argument("--num-topk", type=int, default=4)
    parser.add_argument("--num-max-tokens-per-rank", type=int, default=None, help="default: the largest token count")
    parser.add_argument("--tokens", type=int, nargs="+", default=[256, 0, 64, 4096])
    parser.add_argument("--routing", choices=("uniform", "skew"), default="uniform")
    parser.add_argument("--activation-clamp", type=float, default=7.0)
    parser.add_argument("--out-dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--shared-experts", type=int, default=0)
    parser.add_argument("--rms-eps", type=float, default=None, help="apply RMSNorm with this epsilon")
    parser.add_argument("--calls", type=int, default=5, help="sequential calls per token count")
    parser.add_argument("--stage", type=int, default=7, help="run only the first N kernel phases (bring-up aid)")
    parser.add_argument("--bench", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--low-latency", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--transport", choices=("ubmem_direct", "commrw"), default="ubmem_direct",
                        help="communication transport for the built-in kernel; commrw uses manual FP4 prefill")
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.npu.set_device(local_rank)
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    if world < 2:
        raise SystemExit("this example needs at least 2 ranks")
    tokens_cap = args.num_max_tokens_per_rank or max(args.tokens)
    e_local = args.num_experts // world
    npu = torch.device("npu", torch.npu.current_device())
    clamp = torch.tensor(args.activation_clamp, dtype=torch.bfloat16).item()

    # UB_MEM resolves peer windows with one channel. CommRW selects a
    # separate channel for each persistent block on every peer.
    channels = _num_blocks(tokens_cap) if args.transport == "commrw" or _mega_module != "mega_moe" else 1
    import time
    t0 = time.time()
    mark = lambda what: print(f"[rank {rank}] {time.time() - t0:7.1f}s {what}", flush=True)
    mark("before CommGroup init")
    with CommGroup.from_process_group(channels_per_peer=channels, max_peers=world) as group:
        mark("CommGroup ready")
        buf = SymmBuffer(
            group,
            args.num_experts,
            tokens_cap,
            args.num_topk,
            args.hidden,
            args.intermediate_hidden,
            num_shared_experts=args.shared_experts,
            **({"transport": args.transport} if _mega_module == "mega_moe" else {}),
        )
        mark("SymmBuffer allocated (registered windows)")
        buf.stage = args.stage
        out_dtype = getattr(torch, args.out_dtype)
        # The raw FP4 weights and their UE8M0 scales of one expert, generated on the NPU from the
        # global expert index: every rank regenerates any expert it needs for its reference, so
        # nothing large is exchanged between the ranks or kept on the host.
        def raw_expert(owner, local):
            base = 20000 + (owner * e_local + local) * 4

            def gen(seed):
                return torch.Generator(device=npu).manual_seed(seed)

            w1 = torch.randint(-128, 128, (2 * args.intermediate_hidden, args.hidden // 2), dtype=torch.int8, device=npu, generator=gen(base))
            # (N, K // 32) UE8M0 exponents, viewed as the (N, K // 64) int16 pairs of the interface
            w1_sf = torch.randint(123, 131, (2 * args.intermediate_hidden, args.hidden // 32), dtype=torch.uint8, device=npu, generator=gen(base + 1)).view(torch.int16)
            w2 = torch.randint(-128, 128, (args.hidden, args.intermediate_hidden // 2), dtype=torch.int8, device=npu, generator=gen(base + 2))
            w2_sf = torch.randint(123, 131, (args.hidden, args.intermediate_hidden // 32), dtype=torch.uint8, device=npu, generator=gen(base + 3)).view(torch.int16)
            return w1, w1_sf, w2, w2_sf

        w = [torch.stack([raw_expert(rank, local)[i] for local in range(e_local)]) for i in range(4)]
        if os.environ.get("MEGA_PREP_TIMING"):
            for i in range(4):
                mark(f"stacked tensor {i}: {tuple(w[i].shape)} {w[i].dtype}")
        mark("raw FP4 experts generated")
        prepare_options = {"sym_buffer": buf} if _mega_module == "mega_moe" else {}
        l1, l2 = transform_weights_for_mega_moe((w[0], w[1]), (w[2], w[3]), **prepare_options)
        mark(f"weights transformed (l1 {l1[0].dtype}: {'expanded in the kernel' if l1[0].dtype == torch.int8 else 'unpacked to FP8'})")
        wf = os.environ.get("MEGA_WFILL")  # debug aid: MEGA_WFILL=<byte> overwrites the routed weights (timing only)
        if wf:
            byte = int(wf, 0)
            for t in (l1[0], l2[0]):
                t.view(torch.uint8).fill_(byte)
            mark(f"routed weights filled with byte 0x{byte:02x}")
        if os.environ.get("MEGA_PREP_ONLY"):  # diagnose the weight preparation alone
            raise SystemExit(0)
        del w
        gen = torch.Generator().manual_seed(20000 + rank)  # the small CPU tensors below
        pair = lambda *shape, g=gen: torch.randint(123, 131, shape, dtype=torch.uint8, generator=g).view(torch.int16)  # noqa: E731
        # Shared experts: FP8 weights with the same UE8M0 scale pairs (the gate rows of all
        # shared experts first, then the up rows), also computed on the CPU for the reference.
        si = args.shared_experts * args.intermediate_hidden
        s1 = s1_sf = s2 = s2_sf = None
        shared_l1 = shared_l2 = None
        if si:
            s1 = (torch.randn((2 * si, args.hidden), dtype=torch.bfloat16, generator=gen) * 0.05).to(torch.float8_e4m3fn)
            s1_sf = pair(2 * si, args.hidden // 32)
            s2 = (torch.randn((args.hidden, si), dtype=torch.bfloat16, generator=gen) * 0.05).to(torch.float8_e4m3fn)
            s2_sf = pair(args.hidden, si // 32)
            shared_l1, shared_l2 = transform_weights_for_mega_moe((s1, s1_sf), (s2, s2_sf), **prepare_options)
            shared_l1 = (shared_l1[0].to(npu), shared_l1[1].to(npu))
            shared_l2 = (shared_l2[0].to(npu), shared_l2[1].to(npu))
        rms_w = torch.randn((args.hidden,), dtype=out_dtype, generator=gen).to(npu) if args.rms_eps is not None else None
        mark("SymmBuffer + weight transform done")
        mark("weights uploaded")
        stats = torch.zeros((e_local,), dtype=torch.int32, device=npu)
        expected_stats = torch.zeros((e_local,), dtype=torch.int32)
        expected_slot_load = torch.zeros((e_local,), dtype=torch.int64)
        if rank == 0:
            print(f"capacity={buf.capacity} rows for {e_local} experts, {buf._num_blocks} blocks", flush=True)
        # The first call acquires the AIV channels (a rendezvous with the peer) before it compiles:
        # all ranks must finish setting up weights before the first peer wait (HcclResult 9).
        dist.barrier()

        def make_inputs(num_tokens, seed):
            g = torch.Generator(device="npu").manual_seed(23000 + seed + rank)
            x = (torch.randn((num_tokens, args.hidden), dtype=torch.bfloat16, device="npu", generator=g) * 32).to(torch.float8_e4m3fn)
            x_sf = torch.randint(123, 131, (num_tokens, args.hidden // 32), dtype=torch.uint8, device="npu", generator=g).view(torch.bfloat16).view(torch.int16)
            scores = torch.randn((num_tokens, args.num_experts), dtype=torch.float32, device="npu", generator=g)
            if args.routing == "skew" and num_tokens:
                # A few experts (spread over the ranks) attract most routes, within the slot capacity.
                pop = torch.full((args.num_experts,), 1e-6, device="npu")
                hot = [r * e_local + (r * 7) % e_local for r in range(world)]
                pop[hot] = 1.0
                scores = scores * 0.01 + pop.log()
            topk_scores, topk_idx = torch.topk(scores, args.num_topk, dim=-1, sorted=False)
            if num_tokens:
                topk_idx[0, 0] = -1  # an ignored route
            topk_weights = torch.softmax(topk_scores, dim=-1)
            return x, x_sf, topk_idx.to(torch.int32), topk_weights

        def invoke(y):  # the timed call: no host work around it
            fp8_fp4_mega_moe(
                y, l1, l2, buf,
                shared_l1_weights=shared_l1, shared_l2_weights=shared_l2,
                cumulative_local_expert_recv_stats=stats, activation_clamp=clamp,
                rms_weight=rms_w, rms_eps=args.rms_eps,
                low_latency=args.low_latency,
            )

        def run(num_tokens, seed):
            x, x_sf, topk_idx, topk_weights = make_inputs(num_tokens, seed)
            buf.x[:num_tokens].copy_(x)
            buf.x_sf[:num_tokens].copy_(x_sf)
            buf.topk_idx[:num_tokens].copy_(topk_idx)
            buf.topk_weights[:num_tokens].copy_(topk_weights)
            y = torch.empty((num_tokens, args.hidden), dtype=getattr(torch, args.out_dtype), device=npu)
            invoke(y)
            # Receive counts of this call (every rank sums the routing of all ranks).
            cnt = torch.bincount(topk_idx.flatten().clamp(0, args.num_experts - 1).cpu(), minlength=args.num_experts)
            torch.npu.synchronize()
            if getattr(buf, "_ctx_transport", "commrw") == "ubmem_direct":
                group.check_ctx(buf.ctx)
            cnt = cnt - int((topk_idx < 0).sum()) * torch.eye(1, args.num_experts, dtype=torch.int64)[0]
            all_cnt = torch.zeros((world, args.num_experts), dtype=torch.int64)
            dist.all_gather(list(all_cnt.unbind(0)), cnt)
            return y, (x, x_sf, topk_idx, topk_weights), all_cnt.sum(0)

        first = True
        for num_tokens in args.tokens:
            torch.manual_seed(0)
            outputs = []
            for call in range(args.calls):
                seed = 7 + (call % 2)  # alternate two inputs
                t_call = time.perf_counter()
                y, inputs, recv = run(num_tokens, seed)
                if os.environ.get("MEGA_DEBUG_TIMING"):
                    print(f"[rank {rank}] tokens={num_tokens} call {call}: {(time.perf_counter() - t_call) * 1e3:.2f} ms (kernel + count gather)", flush=True)
                local_recv = recv[rank * e_local : (rank + 1) * e_local]
                if call == 0:
                    torch.npu.synchronize()
                    outputs.append(y.clone())
                    inputs0, load0 = inputs, local_recv
                expected_stats += local_recv.to(torch.int32)
                load_last = local_recv  # ``expert_recv_count`` describes the last call
            torch.npu.synchronize()
            # Routing tables of every rank (the reference walks them), gathered on the CPU.
            routing = [None] * world
            # (the fp8 tensor travels as raw bytes: pickle does not know torch.float8_e4m3fn)
            dist.all_gather_object(routing, (inputs0[2].cpu(), inputs0[3].cpu(), inputs0[0].cpu().view(torch.uint8), inputs0[1].cpu()))
            torch.npu.synchronize()
            assert torch.equal(buf.expert_recv_count.cpu(), load_last.cpu().to(torch.int32)), f"expert_recv_count: {buf.expert_recv_count.cpu().tolist()} vs {load_last.cpu().tolist()}"
            if os.environ.get("MEGA_DEBUG_SCRATCH") == "dump":
                torch.save(routing, f"/tmp/opencode/mm/mega_routing_{rank}.pt")
            expected_slot_load += load0
            assert torch.equal(stats.cpu(), expected_stats), f"expert counts: {stats.cpu()} vs {expected_stats}"
            # ``y`` holds this rank's tokens: only their routes (to experts on any rank) count.
            ref = torch.zeros((num_tokens, args.hidden), dtype=torch.float32)
            if args.stage >= 7:  # the reference (slow on the host); a partial run has no output to compare
                src_idx, src_w, src_x, src_sf = routing[rank]
                for owner in range(world):  # the routes of this rank's tokens to the experts of every rank
                    owner_w = lambda local, owner=owner: tuple(t.cpu() for t in raw_expert(owner, local))  # noqa: E731
                    owner_w.num_experts = e_local
                    ref += reference_routes(src_x.view(torch.float8_e4m3fn), src_sf, src_idx, src_w, owner_w, owner * e_local, clamp)
                if si:  # the shared experts see every token, added with weight 1 (fp32, like DeepEP's bias)
                    x_dq = dequant(src_x.view(torch.float8_e4m3fn), src_sf).reshape(num_tokens, args.hidden)
                    shared = torch.zeros_like(ref)
                    for s_ in range(args.shared_experts):
                        hs = x_dq @ dequant(s1[s_ * args.intermediate_hidden : (s_ + 1) * args.intermediate_hidden].float(), s1_sf[s_ * args.intermediate_hidden : (s_ + 1) * args.intermediate_hidden]).t()
                        us = x_dq @ dequant(s1[si + s_ * args.intermediate_hidden : si + (s_ + 1) * args.intermediate_hidden].float(), s1_sf[si + s_ * args.intermediate_hidden : si + (s_ + 1) * args.intermediate_hidden]).t()
                        act = torch.nn.functional.silu(hs.clamp(-clamp, clamp)) * us.clamp(-clamp, clamp)
                        cols = slice(s_ * args.intermediate_hidden, (s_ + 1) * args.intermediate_hidden)
                        shared += (quant_sim(act.to(torch.bfloat16).float()) @ dequant(s2[:, cols].float(), s2_sf[:, cols]).t()).to(torch.bfloat16).float()
                    ref += shared
                if rms_w is not None:  # FP32 RMSNorm over the combined row
                    ref = (ref * torch.rsqrt(ref.square().mean(dim=-1, keepdim=True) + args.rms_eps) * rms_w.cpu().float()).to(out_dtype).float()
                ref = ref.to(out_dtype).float()
            got = outputs[0].cpu().float()
            if os.environ.get("MEGA_DEBUG_SCRATCH") == "dump":
                torch.save((ref, got), f"/tmp/opencode/mm/mega_ref_{rank}.pt")
                torch.save((inputs[2].cpu(), inputs[3].cpu()), f"/tmp/opencode/mm/mega_routing_last_{rank}.pt")  # the last call's routes
            diff = calc_diff(got, ref) if num_tokens else 0.0
            max_err = (got - ref).abs().max().item() if num_tokens else 0.0
            ok = num_tokens == 0 or args.stage < 7 or diff < 2e-3  # a partial run (``--stage < 7``) writes no output
            print(
                f"[rank {rank}] tokens={num_tokens:5d}: {'OK' if ok else 'FAIL'} diff={diff:.2e} max|err|={max_err:.3e} "
                f"(|ref| max {ref.abs().max().item() if num_tokens else 0:.1f}), {args.calls} calls, "
                f"stats sum {int(stats.sum())} == {int(expected_stats.sum())}, max rows per expert {int(expected_slot_load.max())}",
                flush=True,
            )
            if not ok:
                raise SystemExit(f"rank {rank}: output differs at tokens={num_tokens}")
            def flag_dump(tag):  # the kernel's flag words, read on a side stream while a kernel may still be running
                fl, nb, world = buf._flags_layout, buf._num_blocks, buf.world_size
                seq = getattr(buf, "_seq", 0)
                side = torch.npu.Stream()
                with torch.npu.stream(side):
                    f = buf._flags.cpu()
                side.synchronize()
                reads = f[fl.reads:fl.barrier].view(world, nb)
                bars = f[fl.barrier:fl.slot].view(fl.barriers, nb)
                slots = f[fl.slot:getattr(fl, "progress", fl.numel)]
                missing = (slots < seq).nonzero().flatten()[:24].tolist()
                print(f"[rank {rank}] WATCHDOG {tag} after {time.perf_counter() - t_wait:.0f} s, seq {seq}: "
                      f"ready {f[fl.ready:fl.ready + world].tolist()} (peer's signal to me), "
                      f"reads>=seq per peer block {reads.ge(seq).sum(1).tolist()} of {nb}, "
                      f"barriers>=seq {[int(bars[i].ge(seq).sum()) for i in range(fl.barriers)]} of {nb}, "
                      f"slots<seq {int((slots < seq).sum())} of {slots.numel()}, e.g. {[(m // args.num_topk, m % args.num_topk) for m in missing]}", flush=True)

            if args.bench and num_tokens:
                # The host reference can finish minutes apart across ranks.
                # Do not let the faster rank spend its finite UB_MEM ready-wait
                # budget before the slower rank has even entered warmup.
                dist.barrier()
                for _ in range(args.warmup):
                    run(num_tokens, 7)
                torch.npu.synchronize()
                dist.barrier()
                starts = [torch.npu.Event(enable_timing=True) for _ in range(args.iters)]
                ends = [torch.npu.Event(enable_timing=True) for _ in range(args.iters)]
                host0 = time.perf_counter()
                prof = None  # debug aid: MEGA_PROFILE=<dir> records the timed calls with the NPU profiler
                if os.environ.get("MEGA_PROFILE"):
                    import torch_npu.profiler as npu_prof

                    from torch_npu.profiler.experimental_config import _ExperimentalConfig

                    cfg = _ExperimentalConfig(profiler_level=1, aic_metrics=npu_prof.AiCMetrics.PipeUtilization, data_simplification=False)
                    prof = npu_prof.profile(
                        activities=[npu_prof.ProfilerActivity.CPU, npu_prof.ProfilerActivity.NPU],
                        experimental_config=cfg,
                        on_trace_ready=npu_prof.tensorboard_trace_handler(os.environ["MEGA_PROFILE"]),
                    )
                    prof.__enter__()
                for it in range(args.iters):
                    starts[it].record()
                    invoke(y)
                    ends[it].record()
                    if prof is not None:
                        prof.step()
                host_us = (time.perf_counter() - host0) / args.iters * 1e6
                expected_stats += load0.to(torch.int32) * (args.warmup + args.iters)  # the timed calls use the first input
                # Poll instead of blocking: ``MEGA_WATCHDOG=<s>`` dumps the flags every <s> s while the last call is pending
                watchdog = float(os.environ.get("MEGA_WATCHDOG", "0"))
                t_wait, n_dump = time.perf_counter(), 0
                while not ends[-1].query():
                    time.sleep(0.05)
                    if watchdog and time.perf_counter() - t_wait > watchdog * (n_dump + 1):
                        n_dump += 1
                        flag_dump(f"#{n_dump}")
                        if n_dump >= 6:
                            raise SystemExit(f"rank {rank}: the last call did not finish within {watchdog * 6:.0f} s")
                if getattr(buf, "_ctx_transport", "commrw") == "ubmem_direct":
                    group.check_ctx(buf.ctx)
                if prof is not None:
                    prof.__exit__(None, None, None)
                    mark(f"profile written for {args.tokens} tokens")
                calls = [s.elapsed_time(e) * 1e3 for s, e in zip(starts, ends)]
                us = sum(calls) / args.iters
                print(
                    f"[rank {rank}] tokens={num_tokens:5d}: {us:.0f} us per call on the stream, {host_us:.0f} us to enqueue, "
                    f"min {min(calls):.0f} max {max(calls):.0f}",
                    flush=True,
                )
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
