"""The fused matmul + allreduce example written with the communication DSL
(``examples/ascend/distributed/example_matmul_allreduce_sugar.py``).

The kernel is lowered on the host and its CommRW calls are read back from the
generated source: the compiler's channel-level decisions (where the doorbell
is rung, no lock for a block's own channels, addresses bound once) must give
the protocol of the hand-written kernel. The device run is the example itself.
"""

import importlib.util
import re
from pathlib import Path

import pytest
import tilelang
from tilelang import tvm
from tilelang.ascend import language as T
from tilelang.contrib import bisheng
from tilelang.transform import PassConfigKey

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "ascend" / "distributed" / "example_matmul_allreduce_sugar.py"


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("example_matmul_allreduce_sugar", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _source(example, **kwargs) -> str:
    M = N = K = 2048
    blocks = 16
    kwargs.setdefault("slots", example.check_shape(M, N, K, blocks, kwargs.get("world", 2)))
    kernel = example.matmul_allreduce(M, N, K, blocks=blocks, **kwargs)
    with tvm.transform.PassContext(opt_level=3, config={PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: True}):
        return tilelang.lower(kernel, target="ascend", enable_device_compile=False).kernel_source


_SHORT = {"write_with_notify": "put_with_notify", "write": "put", "write_value": "signal", "wait_flag": "wait"}


def _calls(source):
    """The CommRW calls as ``name@peer.channel`` (``channel_<peer>_<c>`` of the
    scope), in program order."""
    calls = []
    for line in source.splitlines():
        match = re.search(r"tl_commrw::(?!cfg<)(\w+)", line)
        if match is None:
            continue
        name = _SHORT.get(match.group(1), match.group(1))
        channel = re.search(r"\(uint64_t\)channel_(\d+)_(\d+)", line)
        calls.append(f"{name}@{channel.group(1)}.{channel.group(2)}" if channel else name)
    return calls


def test_each_call_is_one_node(example):
    kernel = example.matmul_allreduce(2048, 2048, 2048, slots=8, world=2, rank=1)
    kinds = re.findall(r"T\.ascend_team_(\w+)\(", kernel.script())
    # per peer: phase 1, the tail (drain x1, done, wait done, consumed), phase 2
    assert {name: kinds.count(name) for name in set(kinds)} == {
        "put_with_notify": 1,
        "drain": 2,
        "put": 1,
        "signal": 2,
        "wait": 4,
    }


@pytest.mark.parametrize("split", [1, 2])
def test_protocol_of_the_hand_written_kernel(example, split):
    """One queue per channel and loop iteration; the doorbell before every
    drain, and before every wait; the tail's signals after the drains."""
    calls = _calls(_source(example, split=split, world=2, rank=1, partial_bufs=2))
    waits = ["wait"] * split  # a tile's pieces have one flag word each
    channels = range(split)
    phase_1 = (
        [f"put_with_notify@0.{c}" for _ in range(2) for c in channels]  # both tiles of a wave queued
        + [f"{op}@0.{c}" for c in channels for op in ("commit", "drain")]  # the doorbell before each drain
    )
    assert calls[: 1 + 1] == ["init", "wait"]  # the peer consumed last launch's tiles
    assert calls[2 : 2 + len(phase_1)] == phase_1
    rest = calls[2 + len(phase_1) :]
    assert rest == (
        ["wait"]  # the peer consumed last launch's reduced tiles
        + waits
        + [f"put@0.{c}" for c in channels]
        + [f"commit@0.{c}" for c in channels]  # the next tile's wait rings the doorbell first
        + waits
        + [f"put@0.{c}" for c in channels]
        + [f"commit@0.{c}" for c in channels]
        + [f"drain@0.{c}" for c in channels]
        + ["signal@0.0", "commit@0.0", "wait", "signal@0.0", "commit@0.0"]  # done, the peer's done, consumed
    )
    assert "lock" not in calls and "unlock" not in calls


def test_addresses_are_bound_once_at_the_entry(example):
    source = _source(example, split=2, world=2, rank=0)
    binds = re.findall(r"int64_t ((?:channel|remote)_\w+) = ctx\[", source)
    assert sorted(binds) == sorted(["channel_1_0", "channel_1_1", "remote_slot_1", "remote_out_1", "remote_flags_1"])
    assert len(re.findall(r"ctx\[", source)) == 5  # no later ctx load


def test_cube_variant_has_no_communication(example):
    assert _calls(_source(example, variant="cube")) == []


def test_ctx_layout_agrees_with_the_host(example):
    """The kernel sizes ``ctx`` with the layout the host's ``CommGroup`` fills,
    and reads the remote bases where the host puts them for that layout."""
    world, blocks, split = 4, 16, 2
    layout = T.ctx_layout(max_peers=world, channels_per_peer=blocks * split, windows=dict.fromkeys(example.WINDOWS))
    assert layout == {
        "channel_base": 8,
        "channels_per_peer": 32,
        "remote_base": 8 + 4 * 32,
        "windows": {"slot": 0, "out": 1, "flags": 2},
        "numel": 8 + 4 * 32 + 4 * 3,
    }
    source = _source(example, split=split, world=world, rank=world - 1)
    kernel = example.matmul_allreduce(1024, 2048, 2048, slots=4, world=world, rank=0, split=split)
    assert int(next(b for b in kernel.buffer_map.values() if b.name == "ctx").shape[0]) == layout["numel"]
    binds = dict(re.findall(r"int64_t ((?:remote|channel)_\w+) = ctx\[([^\]]*)\];", source))
    for peer in range(world - 1):
        base = layout["remote_base"] + peer * len(example.WINDOWS)
        assert {name: int(binds[f"remote_{name}_{peer}"]) for name in example.WINDOWS} == {
            name: base + index for name, index in layout["windows"].items()
        }
        # channel = program * stride + c, offset by the peer's row of the table
        assert (
            int(re.search(r"\+(\d+)\)+$", binds[f"channel_{peer}_0"].replace(" ", "")).group(1))
            == layout["channel_base"] + peer * layout["channels_per_peer"]
        )


def _bisheng_available():
    try:
        return bool(bisheng.find_bisheng_path())
    except Exception:
        return False


@pytest.mark.skipif(not _bisheng_available(), reason="bisheng is not installed")
def test_compiles_with_bisheng(example):
    kernel = example.matmul_allreduce(1024, 2048, 2048, slots=4, world=2, rank=0, split=2)
    with tvm.transform.PassContext(opt_level=3, config={PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: True}):
        tilelang.compile(kernel, out_idx=None, target="ascend")
