"""Two-rank verification of the direct, original Stage4 Mega-MoE port.

Run from the repository root after selecting two linked NPUs, for example::

    TL_COMM_CARDS=0,1 source ascend-commrw-activate.sh
    torchrun --standalone --nproc_per_node=2 \
      examples/ascend/distributed/copy/example_mega_moe_stage4.py \
      --tokens 63 64 --no-bench

The test uses a 28-core resident launch with the original scheduler/ring/progress/retirement and
streaming reduction.  It checks two-run bitwise determinism, cumulative expert
counts, NaN/Inf, a cross-rank FP32 reference, and NPU Event steady-state timing.
No ``deep_gemm`` installation is used.
"""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from mega_moe_stage4 import Stage4SymmBuffer, fp8_fp4_mega_moe, transform_weights_stage4


def make_fp8(shape, seed):
    gen = torch.Generator(device="npu").manual_seed(seed)
    data = (torch.randn(shape, dtype=torch.bfloat16, device="npu", generator=gen) * 32).to(torch.float8_e4m3fn)
    scales = torch.randint(123, 131, (shape[0], shape[1] // 32), dtype=torch.uint8, device="npu", generator=gen)
    return data, scales.view(torch.int16)


def make_fp4(shape, seed):
    gen = torch.Generator(device="npu").manual_seed(seed)
    data = torch.randint(-128, 128, (*shape[:-1], shape[-1] // 2), dtype=torch.int8, device="npu", generator=gen)
    scales = torch.randint(123, 131, (*shape[:-1], shape[-1] // 32), dtype=torch.uint8, device="npu", generator=gen)
    return data, scales.view(torch.int16)


def make_topk(tokens, topk, experts, rank, routing):
    gen = torch.Generator(device="npu").manual_seed(23000 + rank)
    if routing == "balanced_exact":
        rows = torch.arange(tokens, device="npu", dtype=torch.int64).unsqueeze(1)
        cols = torch.arange(topk, device="npu", dtype=torch.int64).unsqueeze(0)
        idx = (rows * topk + cols + rank * 7) % experts
        weights = torch.full((tokens, topk), 1.0 / topk, dtype=torch.float32, device="npu")
        return idx, weights
    scores = torch.randn((tokens, experts), dtype=torch.float32, device="npu", generator=gen)
    topk_scores, idx = torch.topk(scores, topk, dim=-1, sorted=False)
    return idx, torch.softmax(topk_scores, dim=-1)


def dequant_fp8(data, scales):
    scale = torch.pow(2.0, scales.view(torch.uint8).float() - 127.0)
    values = data.float().view(*data.shape[:-1], data.shape[-1] // 32, 32)
    return (values * scale.unsqueeze(-1)).reshape(data.shape)


def dequant_fp4(data, scales):
    # The installed OPP has no uint8 BitwiseAndScalar binary.  Decode packed
    # nibbles on CPU, but keep all reference GEMMs and reductions in NPU FP32.
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    )
    raw = data.view(torch.uint8).cpu()
    values = torch.stack((lut[(raw & 15).long()], lut[((raw >> 4) & 15).long()]), dim=-1)
    values = values.reshape(*data.shape[:-1], data.shape[-1] * 2).to(data.device)
    scale = torch.pow(2.0, scales.view(torch.uint8).float() - 127.0)
    return (values.view(*values.shape[:-1], values.shape[-1] // 32, 32) * scale.unsqueeze(-1)).reshape(values.shape)


def sampled_reference(rank, x, x_sf, idx, weights, raw_l1, raw_l2, clamp, actual):
    """Rank 0's first tokens; each rank evaluates its owned experts in FP32."""
    samples = min(64, x.shape[0])
    if rank == 0:
        host_payload = (dequant_fp8(x, x_sf).cpu(), idx.cpu(), weights.cpu())
    else:
        host_payload = None
    objects = [host_payload]
    dist.broadcast_object_list(objects, src=0)
    sx, sidx, sw = (tensor.to("npu") for tensor in objects[0])
    experts_local = raw_l1[0].shape[0]
    intermediate = raw_l2[0].shape[-1] * 2
    partial = torch.zeros((samples, x.shape[1]), dtype=torch.float32, device="npu")
    start = rank * experts_local
    # This runtime's OPP package lacks the dynamic Unique2 NPU configuration.
    for ge in torch.unique(sidx.cpu()).tolist():
        if not start <= ge < start + experts_local:
            continue
        le = ge - start
        w1 = dequant_fp4(raw_l1[0][le], raw_l1[1][le])
        w2 = dequant_fp4(raw_l2[0][le], raw_l2[1][le])
        tokens, slots = torch.where(sidx == ge)
        h1 = sx[tokens] @ w1.t()
        gate = h1[:, :intermediate].clamp(max=clamp)
        up = h1[:, intermediate:].clamp(min=-clamp, max=clamp)
        act = gate * torch.sigmoid(gate) * up * sw[tokens, slots].unsqueeze(-1)
        partial.index_add_(0, tokens, act @ w2.t())
    gathered = [torch.zeros_like(partial.cpu()) for _ in range(2)] if rank == 0 else None
    dist.gather(partial.cpu(), gathered, dst=0)
    if rank != 0:
        return 0.0
    ref = sum(gathered)
    got = actual[:samples].cpu().float()
    rel_l2 = ((got - ref).norm() / ref.norm().clamp_min(1e-12)).item()
    cosine = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
    print(f"[rank 0] FP32 reference tokens={samples}: cosine={cosine:.6f}", flush=True)
    return rel_l2


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--intermediate", type=int, default=512)
    parser.add_argument("--experts", type=int, default=16)
    parser.add_argument("--topk", type=int, default=4)
    parser.add_argument("--tokens", type=int, nargs="+", default=[0, 63, 64, 4096])
    parser.add_argument("--routing", choices=("uniform", "balanced_exact"), default="uniform")
    parser.add_argument("--clamp", type=float, default=7.0)
    parser.add_argument("--low-latency", action="store_true")
    parser.add_argument("--check-intermediates", action="store_true", help="run read-only routed-row diagnostics")
    parser.add_argument(
        "--allow-numerical-fail",
        action="store_true",
        help="keep benchmarking after a failed numerical/determinism check (results stay flagged as failing)",
    )
    parser.add_argument("--samples-json", default=None, help="per-rank JSON file for raw perf samples")
    parser.add_argument("--bench", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != 2:
        raise RuntimeError(f"the direct Stage4 adaptation requires exactly two ranks, got {world}")
    if args.experts % 2 or args.topk > args.experts:
        raise ValueError("experts must be even and topk must not exceed experts")
    if args.low_latency and max(args.tokens) > 4096:
        raise ValueError("original Stage4 low_latency supports at most 4096 tokens per rank")
    # Gloo is used for control-plane collectives.  The separate HCCL group only
    # supplies the UBMEM communicator; no HCCL AICPU collective is required.
    hccl_group = dist.new_group([0, 1], backend="hccl")
    clamp = torch.tensor(args.clamp, dtype=torch.bfloat16).item()
    started = time.perf_counter()

    def mark(message):
        print(f"[rank {rank}] {time.perf_counter() - started:7.1f}s {message}", flush=True)

    buf = Stage4SymmBuffer(hccl_group, args.experts, max(args.tokens), args.topk, args.hidden, args.intermediate)
    raw_l1 = make_fp4((args.experts // 2, 2 * args.intermediate, args.hidden), 20000 + rank)
    raw_l2 = make_fp4((args.experts // 2, args.hidden, args.intermediate), 21000 + rank)
    l1, l2 = transform_weights_stage4(raw_l1, raw_l2)
    l1 = tuple(t.reshape(-1, t.shape[-2], t.shape[-1]).contiguous() for t in l1)
    l2 = tuple(t.reshape(-1, t.shape[-2], t.shape[-1]).contiguous() for t in l2)
    # No shared experts: the original ABI still requires valid FP8 dummy pointers.
    shared_l1, shared_l2 = transform_weights_stage4(
        make_fp8((2 * args.intermediate, args.hidden), 24000),
        make_fp8((args.hidden, args.intermediate), 25000),
    )
    mark(f"original Stage4 workspace={buf.buffer.numel()} bytes, cards={os.environ.get('ASCEND_RT_VISIBLE_DEVICES')}")
    dist.barrier()

    samples_path = None
    if args.samples_json:
        from pathlib import Path

        samples_path = Path(args.samples_json.replace("{rank}", str(rank)))
        samples_path.parent.mkdir(parents=True, exist_ok=True)
        samples_path.write_text("{\"records\": [], \"incomplete\": true}\n")

    def dump_samples(record):
        if samples_path is None:
            return
        import json

        records = json.loads(samples_path.read_text())["records"]
        records.append(record)
        samples_path.write_text(json.dumps({"records": records, "incomplete": True}, indent=2) + "\n")

    def finalize_samples():
        if samples_path is None:
            return
        import json

        payload = json.loads(samples_path.read_text())
        payload["incomplete"] = False
        samples_path.write_text(json.dumps(payload, indent=2) + "\n")

    for tokens in args.tokens:
        layout = buf.layout_for(tokens)
        buf.buffer.zero_()
        torch.npu.synchronize()
        dist.barrier()
        x, x_sf = make_fp8((tokens, args.hidden), 22000 + rank)
        idx, topk_w = make_topk(tokens, args.topk, args.experts, rank, args.routing)
        views = layout.slice_views(buf.buffer)
        views["in_x"][:tokens].copy_(x)
        views["in_x_sf"][:tokens].copy_(x_sf.view(torch.uint16))
        views["topk_idx"][:tokens].copy_(idx)
        views["topk_weights"][:tokens].copy_(topk_w)
        stats = torch.zeros((args.experts // 2,), dtype=torch.int32, device="npu")
        outputs = [torch.full((tokens, args.hidden), float("nan"), dtype=torch.bfloat16, device="npu") for _ in range(2)]
        torch.npu.synchronize()
        dist.barrier()

        def invoke(out):
            fp8_fp4_mega_moe(
                out, l1, l2, buf,
                shared_l1_weights=shared_l1, shared_l2_weights=shared_l2,
                cumulative_local_expert_recv_stats=stats,
                activation_clamp=clamp, rms_weight=None, rms_eps=None,
                low_latency=args.low_latency,
            )

        invoke(outputs[0])
        torch.npu.synchronize()
        dist.barrier()
        invoke(outputs[1])
        torch.npu.synchronize()
        dist.barrier()
        counts = torch.bincount(idx.flatten().cpu(), minlength=args.experts)
        dist.all_reduce(counts)
        expected = counts[rank * args.experts // 2 : (rank + 1) * args.experts // 2].to(torch.int32)
        deterministic = torch.equal(outputs[0], outputs[1])
        stats_exact = torch.equal(stats.cpu(), expected * 2)
        finite = not tokens or torch.isfinite(outputs[0]).all().item()
        if args.check_intermediates and tokens:
            from tmp.stage4_diagnose import diagnose_intermediates

            diagnose_intermediates(
                rank, layout, views, x, x_sf, idx, topk_w, raw_l1, raw_l2, clamp, outputs[0]
            )
        rel_l2 = sampled_reference(rank, x, x_sf, idx, topk_w, raw_l1, raw_l2, clamp, outputs[0]) if tokens else 0.0
        passed = deterministic and stats_exact and finite and (not tokens or rank != 0 or rel_l2 < 0.03)
        print(
            f"[rank {rank}] ORIGINAL_STAGE4 tokens={tokens}: {'OK' if passed else 'FAIL'} "
            f"deterministic={deterministic} stats={stats_exact} finite={finite} rel_l2={rel_l2:.3e}",
            flush=True,
        )
        if not passed and not args.allow_numerical_fail:
            raise RuntimeError(f"original Stage4 verification failed at tokens={tokens}")

        if args.bench and tokens:
            mark(f"tokens={tokens}: warmup {args.warmup} + timed {args.iters}")
            warmup_us = []
            for _ in range(args.warmup):
                t0 = time.perf_counter()
                invoke(outputs[0])
                torch.npu.synchronize()
                dist.barrier()
                warmup_us.append((time.perf_counter() - t0) * 1e6)
            starts = [torch.npu.Event(enable_timing=True) for _ in range(args.iters)]
            ends = [torch.npu.Event(enable_timing=True) for _ in range(args.iters)]
            samples = []
            host_us = []
            for start, end in zip(starts, ends):
                t0 = time.perf_counter()
                start.record()
                invoke(outputs[0])
                end.record()
                end.synchronize()
                dist.barrier()
                host_us.append((time.perf_counter() - t0) * 1e6)
                samples.append(start.elapsed_time(end) * 1000)
            import statistics

            ordered = sorted(samples)
            mean = sum(samples) / len(samples)
            median = statistics.median(samples)
            print(
                f"[rank {rank}] ORIGINAL_STAGE4 tokens={tokens}: mean={mean:.2f} us "
                f"median={median:.2f} min={min(samples):.2f} max={max(samples):.2f} "
                f"stdev={statistics.pstdev(samples):.2f} tok/s/card={tokens / median * 1e6:.0f}",
                flush=True,
            )
            dump_samples(
                {
                    "impl": "original_stage4",
                    "tokens": tokens,
                    "routing": args.routing,
                    "low_latency": args.low_latency,
                    "hidden": args.hidden,
                    "intermediate": args.intermediate,
                    "experts": args.experts,
                    "topk": args.topk,
                    "num_ranks": 2,
                    "warmup": args.warmup,
                    "iters": args.iters,
                    "correctness_passed": passed,
                    "deterministic": deterministic,
                    "stats_exact": stats_exact,
                    "finite": finite,
                    "rel_l2": rel_l2,
                    "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
                    "device": "Ascend950PR",
                    "warmup_host_us": warmup_us,
                    "event_us": samples,
                    "host_wall_us_incl_barrier": host_us,
                }
            )
        dist.barrier()
    finalize_samples()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
