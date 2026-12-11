"""Host-side lowering checks for the UB_MEM direct pingpong example
(``examples/ascend/distributed/example_ubmem_pingpong.py``).

The device run is the example itself under ``torchrun --nproc_per_node=2``;
here the generated source must show the independent transport: no CommRW
state, signed per-window offsets, and no redundant guards on static regions.
"""

import importlib.util
from pathlib import Path

import pytest
import tilelang
from tilelang import tvm
from tilelang.transform import PassConfigKey

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "ascend" / "distributed" / "example_ubmem_pingpong.py"


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("example_ubmem_pingpong", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _source(example, rank=0) -> str:
    kernel = example.pingpong_kernel(rank=rank, peer=1 - rank)
    with tvm.transform.PassContext(opt_level=3, config={PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: True}):
        return tilelang.lower(kernel, target="ascend", enable_device_compile=False).kernel_source


def test_pingpong_uses_ubmem_direct_not_commrw(example):
    source = _source(example)
    assert "tl_templates/ascend/ubmem_direct.h" in source
    assert "commrw.h" not in source and "tl_commrw::" not in source
    assert "tl_ubmem::put(" in source and "tl_ubmem::get(" in source
    # Release/acquire ordering for the payload/flag protocol.
    assert "tl_ubmem::store<int64_t, true>" in source
    assert "tl_ubmem::wait_until_local<int64_t, 2, true>" in source


def test_static_regions_have_only_ctx_and_offset_guards(example):
    source = _source(example)
    guards = [line for line in source.splitlines() if "tl_ubmem::fail_status" in line]
    assert guards
    assert all("(bool)1" not in line for line in guards), "static regions must not emit device guards"
    assert any("ctx[0] ==" in line and "(uint64_t)2" in line for line in guards)
    assert all(
        "ctx[0] ==" in line or "-9223372036854775808" in line for line in guards
    ), "static pingpong only checks the ctx header and the offset sentinels"


def test_remote_addresses_use_signed_per_window_offsets(example):
    source = _source(example, rank=1)
    assert "int64_t ubmem_offset_slot_0 = ctx[8]" in source
    assert "int64_t ubmem_offset_flags_0 = ctx[9]" in source
    assert "(uint64_t)ubmem_offset_slot_0" in source
