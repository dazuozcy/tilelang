"""Host-side checks for the distributed MegaMoE schedule and sender banks."""

import importlib.util
import re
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
@pytest.mark.parametrize("tokens,experts,hidden,intermediate", [
    (64, 24, 5120, 2304),
    (256, 24, 5120, 2304),
    (64, 96, 5120, 2304),
    (256, 96, 7168, 3072),
    (4096, 96, 5120, 2304),
    (4096, 96, 7168, 3072),
    (16384, 96, 5120, 2304),
    (16384, 96, 7168, 3072),
])
def test_shared_fixpipe_credits(moe, transport, tokens, experts, hidden, intermediate):
    buf = _buffer(moe, 4, experts, tokens, transport, hidden=hidden, intermediate=intermediate)
    width = buf.channels_per_peer + 6 if transport == "commrw" else 6
    buf.ctx = torch.empty(8 + buf.world_size * width, dtype=torch.int64)
    schedule = moe._select_manual_schedule(buf, tokens, True)
    kernel = _load("mega_moe_manual_kernel").build_kernel(buf, with_shared=True, schedule=schedule)
    with tvm.transform.PassContext(opt_level=3, config={"tl.enable_auto_schedule": False, "tl.disable_shared_memory_reuse": True}):
        source = tilelang.lower(kernel, target="ascend", enable_device_compile=False).kernel_source
    # The balanced grids require Cube and both
    # vector roles to replay the same aligned row split.
    column_first = hidden == 7168 and tokens == 16384
    balanced = column_first or (transport == "commrw" and tokens == 4096)
    assert ("stride_m" in source) == balanced
    # A column-first walk takes the remainder by the expert's dynamic M count
    # in both the routed GEMMs and their vector epilogue.
    for index in ("tile", "work"):
        pattern = rf"\b{index}(?:_\d+)? % \(\(\(end_row"
        assert bool(re.search(pattern, source)) == column_first
    if column_first and transport == "ubmem_direct":
        # The GM epilogue keeps one expert per four-core group.
        assert "tile = (tile + 4)" in source
        assert "part < 14;" in source
        assert "earliest = max((earliest - 2), 0);" in source
    if column_first and transport == "commrw":
        # Four independent groups of seven cores, two experts per group.
        assert "tile = (tile + 7)" in source
        assert "group_idx < 2;" in source
        assert "part < 12;" in source
        # Reused FP4 weights switch from last to first victim on the last M tile.
        for weight in ("L1W", "L2W"):
            loads = [line for line in source.splitlines() if "asc_copy_gm2ub" in line and f"{weight}[" in line]
            for hint in (0, 1, 4):
                assert any(f"static_cast<asc_load_l2_cache_mode>({hint})" in line for line in loads)
        # The second shared slab returns AIV0 event 7 before routed FP4
        # weights can publish their first ready notification on that event.
        assert "asc_sync_intra_wait(PIPE_S, 7)" in source
    if transport == "ubmem_direct" and tokens > 256 and (hidden == 5120 or tokens == 16384):
        # Retain the original grid for narrow output or insufficient UB for three push slots.
        assert "asc_sync_intra_arrive(PIPE_FIX, 21)" not in source
        return
    if intermediate // 256 % 2:
        # Both N halves must finish reading the last activation of an odd
        # number of K blocks before the next tile can overwrite L0A0.
        assert "asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(2))" in source
        assert "asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(2))" in source
    # AIV1 consumes two independent 128-row slabs. Its flag bank is
    # offset by 16 on the AIC side, including the final credit drain.
    for event in (5, 7):
        publish = f"asc_sync_intra_arrive(PIPE_FIX, {16 + event})"
        assert publish in source
        assert source.count(f"asc_sync_intra_wait(PIPE_FIX, {16 + event})") > source.count(publish)
        assert f"asc_sync_intra_wait(PIPE_V, {event})" in source
