"""A CommRW channel is driven by one AIV at a time: T.comm calls in a T.Vector block."""

import importlib.util
import textwrap

import pytest
import tilelang
from tilelang import tvm
from tilelang.ascend.analysis import VFChecker

CTX_NUMEL = 32


def _kernel(tmp_path, vector: int, body: str, name: str, blocks: int = 8):
    """Build ``main`` from a ``T.comm`` statement list written under the T.Vector block.

    The eager ``@T.prim_func`` tracer reads the function's source file, so the
    program is written to a module of its own.
    """
    source = f"""
import tilelang.ascend.language as T


@T.prim_func
def {name}(ctx: T.Tensor(({CTX_NUMEL},), "int64"), Flags: T.Tensor((8,), "int64"), peer: T.int32, seq: T.int64):
    with T.Kernel({blocks}) as bx:
        with T.Vector(vector={vector}) as sid:
{textwrap.indent(textwrap.dedent(body).strip(), " " * 12)}
"""
    path = tmp_path / f"{name}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


NOTIFY = "T.comm.notify(ctx, peer, T.comm.remote(ctx, peer, 'flags', 8), seq)"


def _accepted_by_checker(func) -> bool:
    try:
        VFChecker()(tvm.IRModule({"main": func}))
    except ValueError as error:
        assert "would run on both AIVs" in str(error), error
        return False
    return True


@pytest.mark.parametrize("vector", [1, 2])
def test_channel_index_may_depend_on_the_sub_block_id(tmp_path, vector):
    func = _kernel(
        tmp_path, vector, "T.comm.notify(ctx, peer, T.comm.remote(ctx, peer, 'flags', 8), seq, ch=bx * 2 + sid)", f"dep_{vector}"
    )
    assert _accepted_by_checker(func)


def test_multi_aiv_block_rejects_an_unguarded_comm_call(tmp_path):
    assert not _accepted_by_checker(_kernel(tmp_path, 2, NOTIFY, "unguarded"))


def test_multi_aiv_block_accepts_a_guarded_comm_call(tmp_path):
    assert _accepted_by_checker(_kernel(tmp_path, 2, "if sid == 0:\n    " + NOTIFY, "guarded"))


@pytest.mark.parametrize("guard", ["sid > 0", "bx == 0", "sid == bx"])
def test_multi_aiv_block_rejects_other_guards(tmp_path, guard):
    assert not _accepted_by_checker(_kernel(tmp_path, 2, f"if {guard}:\n    " + NOTIFY, "other_guard"))


def test_waiting_on_a_flag_needs_no_channel(tmp_path):
    assert _accepted_by_checker(_kernel(tmp_path, 2, "T.comm.wait_flag(ctx, Flags, 0, seq)", "wait_only"))


def test_single_aiv_block_accepts_an_unguarded_comm_call(tmp_path):
    assert _accepted_by_checker(_kernel(tmp_path, 1, NOTIFY, "single"))


def test_plain_kernel_body_accepts_an_unguarded_comm_call(tmp_path):
    # No T.Vector block at all: the comm call runs once per block.
    path = tmp_path / "plain.py"
    path.write_text(f"""
import tilelang.ascend.language as T


@T.prim_func
def main(ctx: T.Tensor(({CTX_NUMEL},), "int64"), peer: T.int32, seq: T.int64):
    with T.Kernel(8) as bx:
        {NOTIFY}
""")
    spec = importlib.util.spec_from_file_location("plain", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert _accepted_by_checker(module.main)


@pytest.mark.parametrize("vector, guard, accepted", [(1, False, True), (2, False, False), (2, True, True)])
def test_rule_applies_through_the_compile_pipeline(tmp_path, vector, guard, accepted):
    body = NOTIFY
    if guard:
        body = "if sid == 0:\n    " + body
    func = _kernel(tmp_path, vector, body, f"pipeline_{vector}_{guard}")
    if accepted:
        tilelang.lower(func, target="ascend")
    else:
        with pytest.raises(ValueError, match="would run on both AIVs"):
            tilelang.lower(func, target="ascend")
