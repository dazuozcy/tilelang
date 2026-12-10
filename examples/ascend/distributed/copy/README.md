# Direct Stage4 Mega-MoE adaptation

## Source of truth

- `mega_moe_stage4_kernel.py` is the original `tilelang_mega_moe_stage4.py`.
  Its imports and HPP path were made checkout-relative; the builder, scheduler,
  ring, progress/retirement protocol, FP4 expansion, GEMMs, epilogue, and
  streaming reduce remain the original implementation.  The only execution
  geometry change is a 28-core resident grid for this server (the original
  950DT target has 32 AICores); a nonresident 32-block grid deadlocks when its
  second wave is awaited by the first wave.
- `mega_moe_stage4_comm.hpp` is the original Stage4 helper source, with the
  matching 28-core progress/scheduler constants.
- The repository's `mega_moe_manual_kernel.py` is **not** imported or used.

## Host adaptation

`mega_moe_stage4.py` replaces `deep_gemm._C.SymmBuffer` with the self-contained
`stage4_hccl.cpp` control-plane helper.  It follows the original allocation
protocol: `ACL_MEM_MALLOC_HUGE_FIRST`, HCCL registration, and
`COMM_PROTOCOL_UB_MEM` channels.  The original `ws_u8` and typed zero-copy views
are preserved.  Signed `peer_offsets` are formed from the mapped peer addresses;
the original 27-argument kernel ABI is otherwise unchanged.  There is no import
or link dependency on DeepGEMM and no dependency on `/home/dyw/tilelang`.

The validation entry point is fixed at two ranks and checks two-run bitwise
determinism, cumulative receive counts, finite outputs, cross-rank FP32
reference error, and NPU Event timing.

## Commands

From the repository root:

```bash
TL_COMM_CARDS=0,1 source ascend-commrw-activate.sh
# Avoid the default NPU HCCL port 16666, which is used by another tenant.
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
torchrun --standalone --nproc_per_node=2 \
  examples/ascend/distributed/copy/example_mega_moe_stage4.py \
  --tokens 64 --no-bench
```

Physical 4/5 currently report `UB Link Establishment Failure Major Alarm`, so
initial bring-up uses physical 0/1.  Other processes are present on 0/1;
performance measured there is not an uncontended benchmark.

## DeepGEMM performance comparison

The benchmark harness is `tmp/bench_stage4_vs_deepgemm.py`.  It uses the actual
AscendC implementation in `/home/l00970450/zuo/DeepInfer/vendor/DeepGEMM-Ascend`
(0.1.6, built for 28 AICores), not the repository's TileLang counterpart.  Both
implementations receive identical inputs/weights and share one HCCL UBMEM
allocation.  The benchmark-only DeepGEMM import does not add a dependency to
the Stage4 deliverable.

The balanced-prefill scan covered 64--4096 tokens/rank with two A/B rounds,
5 warmups and 20 NPU Event samples per round, reversing implementation order
in round 1.  Latencies below align iteration `i` across ranks by taking the
slower rank, then report the median across both rounds:

| Tokens/rank | Stage4 (us) | DeepGEMM (us) | Stage4 / DeepGEMM |
|---:|---:|---:|---:|
| 64 | 177.69 | 72.52 | 2.450x |
| 128 | 182.32 | 97.47 | 1.871x |
| 240 | 226.10 | 144.39 | 1.566x |
| 256 | 206.87 | 151.51 | 1.365x |
| 512 | 320.85 | 259.23 | 1.238x |
| 1024 | 545.82 | 476.98 | 1.144x |
| 2048 | 983.09 | 920.30 | 1.068x |
| 4096 | 1953.52 | 1836.51 | 1.064x |

Stage4 is slower throughout, with the largest relative gap at small token
counts and about 6.4% at 4096 tokens/rank.  All A/B execution checks passed,
and Stage4/DeepGEMM outputs were bitwise equal at every measured shape.  This
does **not** resolve the separate pre-existing FP32-reference failures.  Card
0 had competing work, and the raw samples contain outliers; these are contended
performance results, not a final isolated benchmark.

See `tmp/ab_balanced_report.md`, `tmp/ab_balanced_rank0.json`,
`tmp/ab_balanced_rank1.json`, and `tmp/ab_balanced_aic28.log` for per-round
statistics and every raw sample.

## Current verification status

- Original Stage4 host/device compilation: **passed** in 5.33 s for two ranks,
  E=16, T=64, K=4, H=2048, I=512, no shared experts/RMSNorm, prefill.  The
  generated 28-core source is `tmp/original_stage4_aic28_t64.asc`.
- Raw remote-store control-plane probe: **passed** with huge-page UB_MEM memory
  on two ranks.  Both ranks observed the peer's value, and the mapped peer
  address differs from the local address.  Log:
  `tmp/raw_p2p_probe_ubmem_gloo_control.log`.
- The 28-core, two-rank, 64-token Stage4 smoke passed: two-run bitwise
  determinism, exact cumulative counts, finite outputs, and cross-rank FP32
  `rel_l2=2.930e-02` (threshold `3e-02`).  Log:
  `tmp/original_stage4_smoke64_aic28_v3.log`.  The initial 32-core launch
  deadlocked because this server has only 28 AICores.
- The earlier ordinary-allocation attempt failed in the original metadata
  builder because `COMM_PROTOCOL_UB_CTP` returned the same local/remote address
  and therefore produced zero peer offsets.

This is a direct port in bring-up, not a completed correctness/performance
validation and not the earlier manual-baseline adaptation.
