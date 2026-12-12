"""Host-side checks for the distributed MegaMoE schedule and sender banks."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import tilelang
from tilelang import tvm

torch = pytest.importorskip("torch")

EXAMPLES = Path(__file__).resolve().parents[3] / "examples" / "ascend" / "distributed"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def moe(monkeypatch):
    monkeypatch.setenv("MEGA_MANUAL", "1")
    module = _load("mega_moe")
    monkeypatch.setattr(module, "_num_blocks", lambda tokens: 28)
    monkeypatch.setitem(sys.modules, "mega_moe", module)
    return module


def _buffer(moe, world, local_experts, tokens, transport, shared=1, hidden=7168, intermediate=3072):
    registered = []

    def zeros(shape, dtype, *, tag):
        window = SimpleNamespace(tensor=torch.empty(shape, dtype=dtype, device="meta"), tag=tag)
        registered.append(window)
        return window

    group = SimpleNamespace(
        world_size=world,
        rank=world - 1,
        channels_per_peer=28 if transport == "commrw" else 1,
        zeros=zeros,
        _registered=registered,
    )
    return moe.SymmBuffer(group, world * local_experts, tokens, 6, hidden, intermediate, num_shared_experts=shared, transport=transport)


@pytest.mark.parametrize("transport", ["commrw", "ubmem_direct"])
@pytest.mark.parametrize("tokens,experts,shared", [(64, 32, 1), (256, 24, 1), (4096, 96, 1), (4096, 96, 0)])
def test_schedule_depends_on_local_work(moe, transport, tokens, experts, shared):
    schedules = set()
    layouts = set()
    for world in (2, 3, 4, 5, 8):
        buf = _buffer(moe, world, experts, tokens, transport, shared)
        enabled = moe._use_manual_kernel(
            buf, out_dtype="bfloat16", with_shared=bool(shared), with_rms=False, stage=7, w4=True, low_latency=False
        )
        assert enabled
        schedules.add(moe._select_manual_schedule(buf, tokens, bool(shared)))
        layouts.add(moe._prepare_scale_layout(torch.zeros((256, 8), dtype=torch.int16), buf).shape)
        flags = buf._flags_layout
        # The three per-block progress banks must not overlap any sender,
        # including the local sender whose bank is used by the two AIVs.
        assert flags.push_done >= flags.numel + 3 * buf._num_blocks
        assert flags.push_done + world * buf._num_blocks <= buf._flags.tensor.numel()
        assert buf._auto_flags.numel() == flags.numel
    assert len(schedules) == len(layouts) == 1


@pytest.mark.parametrize("transport", ["commrw", "ubmem_direct"])
def test_three_rank_lowering(moe, transport):
    buf = _buffer(moe, 3, 32, 64, transport)
    buf.ctx = torch.empty(8 + buf.world_size * (buf.channels_per_peer + 6 if transport == "commrw" else 6), dtype=torch.int64)
    schedule = moe._select_manual_schedule(buf, 64, True)
    kernel = _load("mega_moe_manual_kernel").build_kernel(buf, with_shared=True, schedule=schedule)
    with tvm.transform.PassContext(opt_level=3, config={"tl.enable_auto_schedule": False, "tl.disable_shared_memory_reuse": True}):
        source = tilelang.lower(kernel, target="ascend", enable_device_compile=False).kernel_source
    header = "commrw.h" if transport == "commrw" else "ubmem_direct.h"
    assert "tl_templates/ascend/" + header in source


@pytest.mark.parametrize("transport", ["commrw", "ubmem_direct"])
@pytest.mark.parametrize("tokens", [64, 256])
def test_shared_fixpipe_credits(moe, transport, tokens):
    # The second GEMM consumes nine K blocks. Both N halves must finish
    # reading the last activation before a new tile can overwrite L0A0.
    buf = _buffer(moe, 4, 24, tokens, transport, hidden=5120, intermediate=2304)
    width = buf.channels_per_peer + 6 if transport == "commrw" else 6
    buf.ctx = torch.empty(8 + buf.world_size * width, dtype=torch.int64)
    schedule = moe._select_manual_schedule(buf, tokens, True)
    kernel = _load("mega_moe_manual_kernel").build_kernel(buf, with_shared=True, schedule=schedule)
    with tvm.transform.PassContext(opt_level=3, config={"tl.enable_auto_schedule": False, "tl.disable_shared_memory_reuse": True}):
        source = tilelang.lower(kernel, target="ascend", enable_device_compile=False).kernel_source
    assert "asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(2))" in source
    assert "asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(2))" in source
    # AIV1 consumes two independent 128-row slabs. Its flag bank is
    # offset by 16 on the AIC side, including the final credit drain.
    for event in (5, 7):
        publish = f"asc_sync_intra_arrive(PIPE_FIX, {16 + event})"
        assert publish in source
        assert source.count(f"asc_sync_intra_wait(PIPE_FIX, {16 + event})") > source.count(publish)
        assert f"asc_sync_intra_wait(PIPE_V, {event})" in source
