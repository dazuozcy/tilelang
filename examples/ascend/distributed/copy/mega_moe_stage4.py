"""Direct two-rank adaptation of the original TileLang Stage4 Mega-MoE.

The device implementation is ``mega_moe_stage4_kernel.py``, copied from the
original Stage4 builder, together with its original communication/helper HPP.
It retains the resident launch, interleaved scheduler, unified ring, four-shard
progress, retirement, and early/final streaming reduction.  The repository's
existing manual kernel is not used here.

Only the control plane changes: a small self-contained HCCL UBMEM allocator
replaces ``deep_gemm._C.SymmBuffer``.  It uses huge-page GM and
``COMM_PROTOCOL_UB_MEM``, then supplies mapped peer bases for the original
signed byte-offset ABI.  No external TileLang checkout or ``deep_gemm`` package
is required.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import torch

_COPY_DIR = Path(__file__).resolve().parent
_KERNEL_PATH = _COPY_DIR / "mega_moe_stage4_kernel.py"


def _load_kernel():
    spec = importlib.util.spec_from_file_location("_direct_original_mega_moe_stage4", _KERNEL_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the original Stage4 builder from {_KERNEL_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_kernel = _load_kernel()
Stage4WorkspaceLayout = _kernel.Stage4WorkspaceLayout
build_mega_moe_stage4 = _kernel.build_mega_moe_stage4
transform_weights_stage4 = _kernel.transform_weights_stage4


def _load_hccl_allocator(rank: int):
    from torch.utils.cpp_extension import load

    toolkit = Path(os.environ["ASCEND_TOOLKIT_HOME"]).resolve()
    runtime_lib = Path(os.environ.get("ASCEND_RUNTIME_LIBRARY_PATH", "/usr/local/Ascend/cann-9.1.0/lib64"))
    build_dir = _COPY_DIR / "tmp" / f"hccl_allocator_rank{rank}"
    build_dir.mkdir(parents=True, exist_ok=True)
    return load(
        name="tilelang_stage4_hccl_allocator",
        sources=[str(_COPY_DIR / "stage4_hccl.cpp")],
        build_directory=str(build_dir),
        extra_include_paths=[str(toolkit / "x86_64-linux" / "include")],
        extra_cflags=["-O2"],
        extra_ldflags=[f"-L{runtime_lib}", "-lhccl", "-lascendcl", "-lc_sec"],
        verbose=False,
    )


class Stage4SymmBuffer:
    """One zero-initialized, contiguous HCCL UBMEM Stage4 workspace."""

    def __init__(
        self,
        group,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        *,
        num_shared_experts: int = 0,
    ):
        if group.size() != 2:
            raise ValueError(f"this adaptation requires exactly two ranks, got {group.size()}")
        self.group = group
        self.rank = group.rank()
        self.world_size = group.size()
        self.max_layout = Stage4WorkspaceLayout(
            self.world_size,
            num_experts,
            num_shared_experts,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            intermediate_hidden,
        )
        backend = group._get_backend(torch.device("npu", torch.npu.current_device()))
        comm_name = backend.get_hccl_comm_name(self.rank)
        self.buffer, self.peer_ptrs = _load_hccl_allocator(self.rank).make_workspace(
            comm_name,
            self.rank,
            self.world_size,
            self.max_layout.num_aligned_bytes,
            torch.npu.current_device(),
        )
        local = self.buffer.data_ptr()
        self.peer_offsets = torch.tensor(
            [addr - local for addr in self.peer_ptrs], dtype=torch.int64, device=self.buffer.device
        )
        self._rms_dummy = torch.zeros((hidden,), dtype=torch.bfloat16, device=self.buffer.device)
        self._kernels = {}

    def layout_for(self, num_tokens: int) -> Stage4WorkspaceLayout:
        return Stage4WorkspaceLayout(
            self.world_size,
            self.max_layout.num_experts,
            self.max_layout.num_shared_experts,
            num_tokens,
            self.max_layout.num_topk,
            self.max_layout.hidden,
            self.max_layout.intermediate_hidden,
        )

    def kernel_for(self, num_tokens: int, *, has_rms_norm: bool, low_latency: bool):
        key = (num_tokens, has_rms_norm, low_latency)
        if key not in self._kernels:
            layout = self.layout_for(num_tokens)
            self._kernels[key] = (
                build_mega_moe_stage4(
                    self.world_size,
                    layout.num_experts,
                    layout.num_shared_experts,
                    num_tokens,
                    layout.num_topk,
                    layout.hidden,
                    layout.intermediate_hidden,
                    has_rms_norm=has_rms_norm,
                    low_latency=low_latency,
                )[0],
                layout,
            )
        return self._kernels[key]


def fp8_fp4_mega_moe(
    output: torch.Tensor,
    l1_weights,
    l2_weights,
    buf: Stage4SymmBuffer,
    *,
    shared_l1_weights,
    shared_l2_weights,
    cumulative_local_expert_recv_stats: torch.Tensor,
    activation_clamp: float,
    rms_weight: torch.Tensor,
    rms_eps: float | None,
    low_latency: bool = False,
):
    """Invoke the original 27-argument Stage4 kernel ABI for one token count."""
    num_tokens = output.shape[0]
    has_rms_norm = rms_weight is not None
    kernel, layout = buf.kernel_for(num_tokens, has_rms_norm=has_rms_norm, low_latency=low_latency)
    views = layout.slice_views(buf.buffer)
    # The persistent workspace is allocated for the largest requested shape,
    # while each specialized kernel declares its exact layout in the packed ABI.
    workspace = buf.buffer[: layout.num_aligned_bytes]
    kernel(
        workspace,
        buf.peer_offsets,
        views["in_x"],
        views["in_x_sf"],
        views["r_l1_x"],
        views["r_l1_sf"],
        views["r_l2_x"],
        views["r_l2_sf"],
        views["r_out"],
        views["sh_l2_x"],
        views["sh_l2_sf"],
        views["sh_out"],
        l1_weights[0],
        l1_weights[1],
        l2_weights[0],
        l2_weights[1],
        shared_l1_weights[0],
        shared_l1_weights[1],
        shared_l2_weights[0],
        shared_l2_weights[1],
        buf._rms_dummy if rms_weight is None else rms_weight,
        output,
        cumulative_local_expert_recv_stats,
        num_tokens,
        buf.rank,
        activation_clamp,
        0.0 if rms_eps is None else rms_eps,
    )


__all__ = [
    "Stage4SymmBuffer",
    "Stage4WorkspaceLayout",
    "build_mega_moe_stage4",
    "fp8_fp4_mega_moe",
    "transform_weights_stage4",
]
