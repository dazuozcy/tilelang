"""T.comm.* frontend contracts: Ctx addressing, lowered CommRW calls and device code.

These are host-only lowering checks (no NPU). The device-compiler acceptance
test runs only when a CANN toolkit with the CommRW headers is available.
"""

import importlib.util
import re
from pathlib import Path

import pytest
import tilelang
import tilelang.ascend.language as T
from tilelang import tvm
from tilelang.ascend import transform as ascend_transform
from tilelang.ascend.analysis import VFChecker
from tilelang.ascend.language import comm
from tilelang.contrib import comm_sdk
from tilelang.env import TILELANG_TEMPLATE_PATH
from tilelang.transform import PassConfigKey

M, N = 16, 256
CTX_NUMEL = 64


@pytest.fixture(autouse=True)
def _default_ctx_geometry():
    """comm.configure() is module state; keep every test on the default geometry."""
    configure = comm.configure
    configure(max_peers=8, channels_per_peer=1)
    yield
    configure(max_peers=8, channels_per_peer=1)


def _comm_kernel(seq_value: int = 7):
    @T.prim_func
    def main(
        P: T.Tensor((M, N), "bfloat16"),
        Out: T.Tensor((M, N), "bfloat16"),
        Flags: T.Tensor((64,), "int64"),
        ctx: T.Tensor((CTX_NUMEL,), "int64"),
        seq: T.int64,
    ):
        with T.Kernel(M) as bx:  # noqa: SIM117
            with T.Vector(vector=1):
                peer = 1
                T.comm.write_notify_nbi(
                    ctx,
                    peer,
                    T.comm.remote(ctx, peer, "slot", bx * 512),
                    P[bx, 0:128],
                    T.comm.remote(ctx, peer, "flags", 0),
                    seq,
                )
                T.comm.wait_flag(ctx, Flags, 0, seq)
                T.comm.read_nbi(ctx, peer, Out[bx, 0:128], T.comm.remote(ctx, peer, "out", bx * 512))
                T.comm.notify(ctx, peer, T.comm.remote(ctx, peer, "flags", 8), seq_value)
                T.comm.write_nbi(ctx, peer, T.comm.remote(ctx, peer, "out", 4096), P, commit=False)
                T.comm.commit(ctx, peer)
                T.comm.drain(ctx, peer)

    return main


def _lower_source(func, *, compile_device: bool = False, auto_schedule: bool = False, profile: str | None = None):
    config = {PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: auto_schedule}
    if profile is not None:
        config[PassConfigKey.TL_ASCEND_COMM_PROFILE] = profile
    with tvm.transform.PassContext(opt_level=3, config=config):
        artifact = tilelang.lower(func, target="ascend", enable_device_compile=compile_device)
    return artifact.kernel_source


def _lower_body(source: str) -> list[str]:
    """Lines of the device kernel body (after the ``__global__`` signature)."""
    return source[source.index('extern "C" __global__') :].splitlines()


def _norm(args: str) -> str:
    """Drop spacing and parentheses, and replace the generated merged
    shared-memory base (e.g. ``buf_dyn_shmem``) with ``<base>`` so only the
    contract -- operands, offsets and order -- is compared."""
    args = re.sub(r"&\((?!(?:ctx|P|Out|Flags|G)\[)[A-Za-z_]\w*\[(\d+)\]\)", r"<base[\1]>", args)
    return re.sub(r"[()\s]", "", args)


def _call_args(source: str, name: str) -> str:
    """The normalized argument text of the single ``tl_commrw::<name>(...)`` call."""
    marker = f"tl_commrw::{name}("
    assert source.count(marker) == 1, f"expected one {name} call in\n{source}"
    start = source.index(marker) + len(marker)
    depth, index = 1, start
    while depth:
        depth += {"(": 1, ")": -1}.get(source[index], 0)
        index += 1
    return _norm(source[start : index - 1])


def _enclosing_guards(lines: list[str], needle: str) -> list[list[str]]:
    """For each line holding ``needle``, the ``if (...)`` guards open around it."""
    opened, depth, result = [], 0, []
    for line in lines:
        if needle in line:
            result.append([guard for d, guard in opened if d < depth])
        match = re.match(r"\s*(if\s+\w+)\s*\{\s*$", line)
        if match:
            opened.append((depth, match.group(1)))
        depth += line.count("{") - line.count("}")
        opened = [entry for entry in opened if entry[0] < depth]
    return result


def test_ctx_layout_matches_field_table():
    layout = comm.ctx_layout()
    assert layout["channel_base"] == 8
    # 8 header words, then channel[peer][idx], then out/slot/flags per peer.
    assert layout["remote_base"] == 8 + layout["max_peers"] * layout["channels_per_peer"]
    assert layout["numel"] == layout["remote_base"] + layout["max_peers"] * 3
    assert layout["remote_kinds"] == {"out": 0, "slot": 1, "flags": 2}


def test_configure_reserves_channel_table_and_remote_rows():
    comm.configure(max_peers=2, channels_per_peer=2)
    layout = comm.ctx_layout()
    assert layout["remote_base"] == 8 + 2 * 2
    assert layout["numel"] == 12 + 2 * 3

    @T.prim_func
    def main(ctx: T.Tensor((18,), "int64")):
        with T.Kernel(1):  # noqa: SIM117
            with T.Vector(vector=1):
                # peer 1, channel 1 -> ctx[8 + 1 * 2 + 1]; peer 0 flags -> ctx[12 + 2]
                T.comm.notify(ctx, 1, T.comm.remote(ctx, 0, "flags", 16), 1, ch=1)

    args = _call_args(_lower_source(main), "notify")
    assert args == "uint64_tctx[11],uint64_tctx[14]+uint64_t16,uint64_t1,&ctx[0],<base[0]>"

    with pytest.raises(ValueError, match="max_peers"):
        comm.configure(max_peers=0)
    with pytest.raises(ValueError, match="channels_per_peer"):
        comm.configure(channels_per_peer=0)


def test_comm_arguments_are_validated():
    @T.prim_func
    def main(P: T.Tensor((M, N), "float16"), Flags: T.Tensor((64,), "int32"), ctx: T.Tensor((16,), "int64")):
        with T.Kernel(1) as bx:  # noqa: SIM117
            with T.Vector(vector=1):
                with pytest.raises(ValueError, match="kind must be one of"):
                    T.comm.remote(ctx, 0, "scratch", 0)
                with pytest.raises(ValueError, match="channel idx"):
                    T.comm.channel(ctx, 0, 1)
                with pytest.raises(TypeError, match="bytes="):
                    T.comm.write_nbi(ctx, 0, 0, P[bx, 0])
                with pytest.raises(TypeError, match="T.access_ptr expects"):
                    T.comm.write_nbi(ctx, 0, 0, 5)
                with pytest.raises(TypeError, match="1-D int64 Buffer"):
                    T.comm.notify(Flags, 0, 0, 1)
                with pytest.raises(ValueError, match="byte-aligned"):
                    T.comm.write_nbi(ctx, 0, 0, T.alloc_fragment((4, 4), "float4_e2m1fn"))

    with tvm.transform.PassContext(opt_level=3, config={PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False}):
        tilelang.lower(main, target="ascend")


def test_comm_kernel_lowers_to_commrw_calls():
    source = _lower_source(_comm_kernel())
    assert "#include <tl_templates/ascend/commrw.h>" in source

    # channel[peer 1] = ctx[9]; remote bases for peer 1 are ctx[19] (out),
    # ctx[20] (slot) and ctx[21] (flags); bx * 512 is the per-block byte offset.
    assert _call_args(source, "write_notify_nbi") == (
        "uint64_tctx[9],uint64_tctx[20]+uint64_tint32_tblock_idx*512,"
        "&P[int32_tblock_idx*256],uint64_t256,uint64_tctx[21],uint64_tseq,&ctx[0],<base[0]>"
    )
    # One 512-byte scratch is shared by every call of the kernel.
    # 128 bf16 = 256 bytes; the default spin budget is 2^32 cycles.
    assert source.count("&(") >= 7
    assert _call_args(source, "wait_flag") == "&Flags[0],0,seq,uint64_t4294967296,&ctx[0]"
    assert _call_args(source, "read_nbi") == (
        "uint64_tctx[9],&Out[int32_tblock_idx*256],uint64_tctx[19]+uint64_tint32_tblock_idx*512,uint64_t256,1,&ctx[0],<base[0]>"
    )
    assert _call_args(source, "notify") == ("uint64_tctx[9],uint64_tctx[21]+uint64_t8,uint64_t7,&ctx[0],<base[0]>")
    # The whole of P (16 * 256 * 2 bytes) is posted without ringing the doorbell.
    assert _call_args(source, "write_nbi") == ("uint64_tctx[9],uint64_tctx[19]+uint64_t4096,&P[0],uint64_t8192,0,&ctx[0],<base[0]>")
    assert _call_args(source, "commit") == "uint64_tctx[9],&ctx[0],<base[0]>"
    assert _call_args(source, "drain") == "uint64_tctx[9],&ctx[0],<base[0]>"
    assert source.count("tl_commrw::") == 7


def test_calls_share_one_scratch_per_vector_block():
    source = _lower_source(_comm_kernel())
    # All six scratch-taking wrappers address the same merged shared.dyn slice.
    for name in ("write_notify_nbi", "read_nbi", "notify", "write_nbi", "commit", "drain"):
        assert _call_args(source, name).endswith(",&ctx[0],<base[0]>"), name


def test_auto_schedule_runs_comm_on_the_vector_core():
    source = _lower_source(_comm_kernel(), auto_schedule=True)
    assert "__mix__(1, 2) void main_kernel" in source
    lines = _lower_body(source)
    comm_lines = [line for line in lines if "tl_commrw::" in line]
    assert len(comm_lines) == 7
    # Every call stays inside the AIV branch, in program order.
    for guards, name in zip(
        _enclosing_guards(lines, "tl_commrw::"),
        ["write_notify_nbi", "wait_flag", "read_nbi", "notify", "write_nbi", "commit", "drain"],
    ):
        assert any("ASC_IS_AIV" in guard for guard in guards), guards
        assert f"tl_commrw::{name}(" in comm_lines.pop(0)


def test_auto_schedule_mixed_kernel_keeps_comm_on_the_aiv():
    @T.prim_func
    def main(
        A: T.Tensor((2, 32), "float16"),
        O: T.Tensor((2, 32), "float16"),
        ctx: T.Tensor((CTX_NUMEL,), "int64"),
    ):
        with T.MixedKernel(1, sids=1) as (bx, sid):
            storage = T.alloc_shared((2, 32), "float16")
            a = T.alloc_l1((32, 32), "float16")
            b = T.alloc_l1((32, 32), "float16")
            acc = T.alloc_l0c((32, 32), "float32")
            T.gemm(a, b, acc, transpose_B=True)
            T.copy(A, storage)
            T.copy(storage, O)
            T.comm.notify(ctx, 1, T.comm.remote(ctx, 1, "flags", 8), 7)

    source = _lower_source(main, auto_schedule=True)
    assert "__mix__" in source
    lines = _lower_body(source)
    guards = _enclosing_guards(lines, "tl_commrw::notify")
    assert len(guards) == 1 and any("ASC_IS_AIV" in guard for guard in guards[0]), guards
    # The Cube work keeps its own core.
    assert any("ASC_IS_AIC" in line for line in lines), source


def _comm_calls(func) -> list[tuple[str, int]]:
    """(callee, nargs) of every call to a tl.ascend_comm_* / tl_commrw:: wrapper."""
    from tvm import tirx

    calls = []
    extern = tirx.call_extern("void", "probe").op

    def visit(node):
        if isinstance(node, tirx.Call):
            if isinstance(node.op, tirx.op.Op) and node.op.name.startswith("tl.ascend_comm_"):
                calls.append((node.op.name, len(node.args)))
            elif node.op.same_as(extern):
                calls.append((node.args[0].value, len(node.args) - 1))

    tirx.stmt_functor.post_order_visit(func.body, visit)
    return calls


def _gemm_comm_kernel():
    """AIC: GEMM -> GM. AIV: post that GM region to the peer and drain."""

    @T.prim_func
    def main(
        A: T.Tensor((32, 32), "float16"),
        B: T.Tensor((16, 32), "float16"),
        G: T.Tensor((32, 16), "float32"),
        ctx: T.Tensor((CTX_NUMEL,), "int64"),
    ):
        with T.MixedKernel(1, sids=1) as (bx, sid):
            a = T.alloc_l1((32, 32), "float16")
            b = T.alloc_l1((16, 32), "float16")
            acc = T.alloc_l0c((32, 16), "float32")
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, G)
            T.comm.write_nbi(ctx, 1, T.comm.remote(ctx, 1, "slot", 0), G)
            T.comm.drain(ctx, 1)

    return main


def test_auto_schedule_syncs_aic_output_with_the_comm_call():
    """The scheduler sees that the comm task reads the region the AIC's
    Fixpipe copy writes, and inserts the cross-core flag between them."""
    source = _lower_source(_gemm_comm_kernel(), auto_schedule=True)
    lines = _lower_body(source)

    def index(needle, *, after=0):
        hits = [i for i, line in enumerate(lines) if needle in line and i > after]
        assert hits, f"{needle!r} missing from\n{source}"
        return hits[0]

    aic = index("if ASC_IS_AIC")
    aiv = index("if ASC_IS_AIV")
    store = index("asc_copy_l0c2gm", after=aic)
    arrive = index("asc_sync_intra_arrive(PIPE_FIX", after=store)
    wait = index("asc_sync_intra_wait(PIPE_S", after=aiv)
    write = index("tl_commrw::write_nbi", after=wait)
    assert aic < store < arrive < aiv < wait < write
    assert _call_args(source, "write_nbi") == "uint64_tctx[9],uint64_tctx[20],&G[0],uint64_t2048,1,&ctx[0],<base[0]>"


def test_lowered_comm_functions_are_marked():
    """AscendLowerComm drops the scheduler-only regions and tags the kernel."""
    from tilelang.ascend import transform as ascend_transform

    # Traced: write_notify_nbi(channel, dst, src, bytes, flag_remote, value, ctx, scratch),
    # where src, ctx and scratch are tl.access_ptr expressions.
    traced = _comm_calls(_comm_kernel())
    assert traced[0] == ("tl.ascend_comm_write_notify_nbi", 8)
    # drain(channel, ctx, scratch) plus one region per transfer posted on the channel.
    assert traced[-1] == ("tl.ascend_comm_drain", 6)
    module = tvm.IRModule({"main": _comm_kernel()})
    lowered = next(iter(ascend_transform.AscendLowerComm()(module).functions.values()))
    assert lowered.attrs["tl.ascend_comm"] == 1
    names = [name for name, _ in _comm_calls(lowered)]
    assert names == [
        "tl_commrw::write_notify_nbi",
        "tl_commrw::wait_flag",
        "tl_commrw::read_nbi",
        "tl_commrw::notify",
        "tl_commrw::write_nbi",
        "tl_commrw::commit",
        "tl_commrw::drain",
    ]
    # Only the device arguments survive: write_notify_nbi(channel, dst, src, bytes,
    # flag_remote, value, ctx, scratch), wait_flag(flags, index, expected, timeout, ctx),
    # and drain(channel, ctx, scratch) without its scheduler-only regions.
    assert [nargs for _, nargs in _comm_calls(lowered)] == [8, 5, 7, 5, 7, 3, 3]


def test_drain_carries_the_in_flight_regions(monkeypatch):
    """``drain`` takes rw regions for everything posted on its channel since the
    previous drain, so the scheduler keeps them live up to it; other channels
    and an already drained transfer are not included."""
    emitted = []
    original = comm._call

    def recording(name, *args, **kwargs):
        emitted.append((name, args))
        return original(name, *args, **kwargs)

    monkeypatch.setattr(comm, "_call", recording)

    @T.prim_func
    def main(P: T.Tensor((M, N), "bfloat16"), ctx: T.Tensor((CTX_NUMEL,), "int64")):
        with T.Kernel(1) as bx:  # noqa: SIM117
            with T.Vector(vector=1):
                T.comm.write_nbi(ctx, 0, 0, P[bx, 0:128])
                T.comm.write_nbi(ctx, 1, 0, P[bx, 0:64])
                T.comm.drain(ctx, 0)
                T.comm.drain(ctx, 0)
                T.comm.write_nbi(ctx, 0, 0, P, commit=False)

    calls = _comm_calls(main)
    # channel, ctx, scratch, then one access_ptr per in-flight region.
    assert [nargs for name, nargs in calls if name == "tl.ascend_comm_drain"] == [4, 3]
    in_flight = {key[1]: len(regions) for key, regions in comm._in_flight[0][1]}
    assert in_flight == {0: 1, 1: 1}, "channel 1 was never drained; channel 0 got a new post"
    assert len(emitted) == 5


def test_comm_call_inside_simd_vf_is_rejected():
    @T.prim_func
    def main(ctx: T.Tensor((CTX_NUMEL,), "int64")):
        with T.Kernel(1):  # noqa: SIM117
            with T.Vector(vector=1):
                with T.SimdVF():
                    T.comm.notify(ctx, 1, T.comm.remote(ctx, 1, "flags", 8), 7)

    with pytest.raises(ValueError, match="T.comm call 'tl.ascend_comm_notify' inside a SIMD_VF block"):
        VFChecker()(tvm.IRModule({"main": main}))


def test_commrw_header_matches_dsl_constants():
    header = Path(TILELANG_TEMPLATE_PATH) / "tl_templates/ascend/commrw.h"
    text = header.read_text()

    def constexpr(name):
        match = re.search(rf"constexpr \w+ k{name} =\s*([^;]+);", text)
        assert match, f"k{name} missing from {header}"
        value = match.group(1).strip()
        if value.isdigit():
            return int(value, 0)
        # An expression over other constants, e.g. (kCtxAbiVersion << 32) | kCtxMagic.
        expression = re.sub(r"\bk(\w+)\b", lambda m: str(constexpr(m.group(1))), value)
        return eval(expression, {"__builtins__": {}})  # noqa: S307 - header constants only

    layout = comm.ctx_layout()
    assert constexpr("CtxMagicAbi") == layout["magic_abi"]
    assert constexpr("CtxMagicAbiValue") == layout["magic_abi_value"]
    assert constexpr("CtxStatus") == layout["status"]
    assert constexpr("CtxStatusWhere") == layout["status_where"]
    assert constexpr("ScratchBytes") == comm.SCRATCH_BYTES
    for name, value in (
        ("OpFailed", comm.ERR_OP_FAILED),
        ("DrainTimeout", comm.ERR_DRAIN_TIMEOUT),
        ("DrainFailed", comm.ERR_DRAIN_FAILED),
        ("WaitTimeout", comm.ERR_WAIT_TIMEOUT),
        ("BadCtx", comm.ERR_BAD_CTX),
    ):
        assert constexpr(f"Err{name}") == value
    for header_name, op_id in (
        ("Write", comm.OP_WRITE_NBI),
        ("Read", comm.OP_READ_NBI),
        ("Notify", comm.OP_NOTIFY),
        ("WriteNotify", comm.OP_WRITE_NOTIFY_NBI),
        ("Commit", comm.OP_COMMIT),
        ("Drain", comm.OP_DRAIN),
        ("Wait", comm.OP_WAIT_FLAG),
    ):
        assert constexpr(f"Op{header_name}") == op_id
    # ctx_ok() guards every wrapper.
    assert text.count("if (!ctx_ok(ctx, kOp") == 7


def test_kernel_without_comm_does_not_include_commrw():
    @T.prim_func
    def main(A: T.Tensor((64, 64), "float16"), C: T.Tensor((64, 64), "float16")):
        with T.Kernel(1):  # noqa: SIM117
            with T.Vector(vector=1):
                local = T.alloc_shared((64, 64), "float16")
                T.copy(A, local)
                T.copy(local, C)

    source = _lower_source(main)
    assert "commrw" not in source


def test_missing_sdk_is_reported_actionably(monkeypatch):
    monkeypatch.setattr(comm_sdk, "find_sdk_root", lambda: None)
    assert not comm_sdk.is_available()
    with pytest.raises(FileNotFoundError, match="TL_ASCEND_COMM_SDK"):
        comm_sdk.compile_options()
    assert "asccomm/asccomm.h" in comm_sdk.missing_sdk_message()


@pytest.mark.skipif(not comm_sdk.is_available(), reason="no CANN toolkit with CommRW headers")
@pytest.mark.parametrize("auto_schedule", [False, True])
def test_comm_kernel_is_accepted_by_bisheng(auto_schedule, tmp_path):
    """Compile with bisheng directly: the binary cache keys on the generated
    source only, so a tilelang.compile() run would not exercise commrw.h."""
    from tilelang.contrib import bisheng

    source = _lower_source(_comm_kernel(), auto_schedule=auto_schedule)
    assert "#include <tl_templates/ascend/commrw.h>" in source
    arch = bisheng.get_target_npu_arch(tvm.target.Target("ascend"))
    options = ["-I" + TILELANG_TEMPLATE_PATH, *comm_sdk.compile_options()]
    obj = bisheng.compile_ascend(source, target_format="o", npu_arch=arch, options=options, path_target=str(tmp_path / "comm.o"))
    assert obj


if __name__ == "__main__":
    tilelang.testing.main()


def _flag_handshake_kernel(*, data: bool):
    """Phase-2/3 idiom of the fused matmul + allreduce: a consumer copies a
    peer-written ``Slot`` into ``Stage`` and posts a flag, then waits for the peer's
    flag before reading ``Slot`` again."""

    @T.prim_func
    def with_data(
        Slot: T.Tensor((16, 128), "bfloat16"),
        Stage: T.Tensor((16, 128), "bfloat16"),
        Flags: T.Tensor((64,), "int64"),
        ctx: T.Tensor((CTX_NUMEL,), "int64"),
    ):
        with T.MixedKernel(16, sids=1) as (bx, sid):
            ub = T.alloc_shared((128,), "bfloat16")
            T.copy(Slot[bx, :], ub)
            T.copy(ub, Stage[bx, :])
            T.comm.notify(ctx, 1, T.comm.remote(ctx, 1, "flags", 8), 7, ch=bx, data=Stage[bx, :])
            T.comm.wait_flag(ctx, Flags, bx, 7, data=Slot[bx, :])
            T.copy(Slot[bx, :], ub)
            T.copy(ub, Stage[bx, :])

    @T.prim_func
    def without_data(
        Slot: T.Tensor((16, 128), "bfloat16"),
        Stage: T.Tensor((16, 128), "bfloat16"),
        Flags: T.Tensor((64,), "int64"),
        ctx: T.Tensor((CTX_NUMEL,), "int64"),
    ):
        with T.MixedKernel(16, sids=1) as (bx, sid):
            ub = T.alloc_shared((128,), "bfloat16")
            T.copy(Slot[bx, :], ub)
            T.copy(ub, Stage[bx, :])
            T.comm.notify(ctx, 1, T.comm.remote(ctx, 1, "flags", 8), 7, ch=bx)
            T.comm.wait_flag(ctx, Flags, bx, 7)
            T.copy(Slot[bx, :], ub)
            T.copy(ub, Stage[bx, :])

    return with_data if data else without_data


def test_data_regions_are_scheduler_only():
    func = _flag_handshake_kernel(data=True)
    traced = _comm_calls(func)
    # notify(channel, dst, value, ctx, scratch) + 1 region; wait_flag(flags, index,
    # expected, timeout, ctx, scratch) + 1 region: the scratch keeps the wait in
    # program order with the other comm calls, and is dropped at lowering.
    assert [(name, nargs) for name, nargs in traced if name.endswith(("notify", "wait_flag"))] == [
        ("tl.ascend_comm_notify", 6),
        ("tl.ascend_comm_wait_flag", 7),
    ]
    from tilelang.ascend import transform as ascend_transform

    lowered = next(iter(ascend_transform.AscendLowerComm()(tvm.IRModule({"main": func})).functions.values()))
    assert [(name, nargs) for name, nargs in _comm_calls(lowered)] == [
        ("tl_commrw::notify", 5),
        ("tl_commrw::wait_flag", 5),
    ]


def test_data_regions_order_other_pipes_around_the_flag_ops():
    def lowered(data: bool) -> list[str]:
        return _lower_body(_lower_source(_flag_handshake_kernel(data=data), auto_schedule=True))

    def positions(lines: list[str], needle: str) -> list[int]:
        return [i for i, line in enumerate(lines) if needle in line]

    def syncs(lines: list[str]) -> set[tuple[str, str]]:
        text = "\n".join(lines)
        return set(re.findall(r"asc_sync_(?:notify|wait)\(PIPE_(\w+), PIPE_(\w+)", text))

    lines = lowered(data=True)
    # The S pipe posts the notification only after MTE3 stored Stage, and the MTE2
    # reload of Slot (whose previous reader the wait must follow) starts after the wait.
    assert ("MTE3", "S") in syncs(lines) and ("S", "MTE2") in syncs(lines)
    store, notify, wait, reload = (
        positions(lines, "asc_copy_ub2gm_align")[0],
        positions(lines, "tl_commrw::notify")[0],
        positions(lines, "tl_commrw::wait_flag")[0],
        positions(lines, "asc_copy_gm2ub_align")[1],
    )
    assert store < notify < wait < reload, lines

    # Without the regions the flag ops look independent of the copies: nothing ties
    # them to the other pipes and the scheduler is free to move them.
    lines = lowered(data=False)
    assert ("MTE3", "S") not in syncs(lines) and ("S", "MTE2") not in syncs(lines)


def _load_matmul_allreduce_example():
    source = Path(__file__).resolve().parents[3] / "examples/ascend/distributed/example_matmul_allreduce.py"
    try:
        import torch_npu  # noqa: F401
    except ImportError:  # pragma: no cover - the example needs an NPU build of torch
        pytest.skip("torch_npu is not installed")
    spec = importlib.util.spec_from_file_location("example_matmul_allreduce", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_matmul_allreduce_example_lowers():
    """The fused matmul + allreduce example: Fixpipe stores 2-D tiles, every comm
    op sits in the AIV branch in program order, and the three flag kinds are
    addressed at ``index * 8`` bytes (slot, done, consumed)."""
    example = _load_matmul_allreduce_example()
    comm.configure(max_peers=2, channels_per_peer=16)
    slots, blocks = 16, 16
    func = example.matmul_allreduce(1024, 2048, 2048, slots=slots, ctx_numel=comm.ctx_layout()["numel"], blocks=blocks)
    with tvm.target.Target("ascend"):
        source = _lower_source(func, auto_schedule=True)
    lines = _lower_body(source)

    # Tiles keep their (128, 128) shape: nSize = mSize = 128, not a flat 16384 x 1.
    fixpipes = [line for line in lines if "asc_copy_l0c2gm((" in line]
    assert len(fixpipes) == 2  # phase 1 and phase 2
    for line in fixpipes:
        assert "(&(" in line and re.search(r"acc\), 128, 128, 128, 128,", line), line

    # phase 0: done >= seq - 1 | phase 1: slot push | phase 2: consumed >= seq - 1,
    # slot wait, tile push, done | phase 3: done >= seq, consumed.
    order = [
        "wait_flag",
        "write_notify_nbi",
        "drain",
        "wait_flag",
        "wait_flag",
        "write_nbi",
        "drain",
        "notify",
        "wait_flag",
        "notify",
    ]
    comm_lines = [line for line in lines if "tl_commrw::" in line]
    for line, guards, name in zip(comm_lines, _enclosing_guards(lines, "tl_commrw::"), order, strict=True):
        assert f"tl_commrw::{name}(" in line and any("ASC_IS_AIV" in guard for guard in guards), (line, guards)

    flags_base = comm.ctx_layout()["remote_base"] + 1 * 3 + 2  # peer 1's row, kind "flags"
    peer_flags = f"uint64_tctx[{flags_base}]+"  # peer 1's flags base, ctx[45] (the kernel is rank 0's)
    slot_flag = peer_flags + "uint64_tint32_tblock_idx*128+w_2*8"  # (bx * slots + w) * 8
    write_notify, notify, wait_flag = (
        re.findall(rf"tl_commrw::{name}\((.*?)\);", source) for name in ("write_notify_nbi", "notify", "wait_flag")
    )
    # Remote flag words are byte addressed: slot (bx * slots + w) * 8, done * 8, consumed * 8.
    # Rank 0's own done and consumed words sit after the 2 * 16 * 16 slot words, 16
    # words per writer each; rank 1's (which rank 0 waits for) are one writer row on.
    done, consumed = 2 * blocks * slots, 2 * blocks * slots + 2 * blocks
    assert _norm(write_notify[0]).count(slot_flag) == 1, write_notify
    assert _norm(notify[0]).count(peer_flags + f"uint64_tint32_tblock_idx*8+{done * 8}") == 1, notify[0]
    assert _norm(notify[1]).count(peer_flags + f"uint64_tint32_tblock_idx*8+{consumed * 8}") == 1, notify[1]
    # Local flag indices and the sequence numbers they are compared against.
    # Rank 0 reads rank 1's words: the slot words of writer 1 start at blocks * slots.
    assert [_norm(args).split(",")[1] for args in wait_flag] == [
        f"int32_tblock_idx+{done + blocks}",
        f"int32_tblock_idx+{consumed + blocks}",
        f"int32_tblock_idx*16+w_3+{blocks * slots}",
        f"int32_tblock_idx+{done + blocks}",
    ], wait_flag
    assert [_norm(args).split(",")[2] for args in wait_flag] == ["seq-int64_t1", "seq-int64_t1", "seq", "seq"]


def test_matmul_allreduce_example_world4_lowers():
    """With ``world=4`` every peer gets its own channel rows, slot/stage range and
    flag words, and the kernel of rank 1 talks to ranks 0, 2 and 3 only."""
    example = _load_matmul_allreduce_example()
    world, rank, blocks, slots = 4, 1, 16, 8
    comm.configure(max_peers=world, channels_per_peer=blocks)
    # M=1024: every rank owns 4 column tiles x 8 row tiles = 32 tiles, two per block
    func = example.matmul_allreduce(
        1024,
        2048,
        2048,
        slots=slots,
        ctx_numel=comm.ctx_layout()["numel"],
        blocks=blocks,
        world=world,
        rank=rank,
    )
    with tvm.target.Target("ascend"):
        lines = _lower_body(_lower_source(func, auto_schedule=True))
    comm_lines = [line for line in lines if "tl_commrw::" in line]
    kinds = [line.split("tl_commrw::", 1)[1].split("(", 1)[0] for line in comm_lines]
    assert kinds == (
        ["wait_flag"] * 3  # phase 0: every peer consumed last launch's Slot[1]
        + ["write_notify_nbi", "drain"] * 3  # phase 1: one peer's tiles at a time
        + ["wait_flag"] * 3  # phase 2: every peer consumed last launch's Stage[1]
        + ["wait_flag"] * 3  # ... and pushed this tile
        + ["write_nbi"] * 3  # the reduced tile goes to every peer
        + ["drain", "notify"] * 3  # done, to every peer
        + ["wait_flag", "notify"] * 3  # every peer's done, then consumed back
    )

    def norm(
        line,
    ):  # the arguments of one call, whitespace-free, loop variables all called ``w``
        return re.sub(r"w_\d+", "w", _norm(re.search(r"tl_commrw::\w+\((.*)\);", line).group(1)))

    calls = [(kind, norm(line).split(",")) for kind, line in zip(kinds, comm_lines, strict=True)]
    channel_base, remote_base = (
        comm.ctx_layout()["channel_base"],
        comm.ctx_layout()["remote_base"],
    )
    peers = (0, 2, 3)
    # Channel handles: ctx[channel_base + peer * blocks + block_idx] with peer 0, 2 or 3 (never 1, the rank itself).
    handles = {int(re.fullmatch(r"uint64_tctx\[int32_tblock_idx\+(\d+)\]", a[0]).group(1)) for kind, a in calls if kind != "wait_flag"}
    assert handles == {channel_base + peer * blocks for peer in peers}, handles
    # Flag words by writer: `blocks * slots` slot words each, then `world * blocks` done and as many consumed words.
    slot_flags, done, consumed = (
        blocks * slots,
        world * blocks * slots,
        world * blocks * slots + world * blocks,
    )
    tile_bytes = 128 * 128 * 2
    writes = [a for kind, a in calls if kind == "write_notify_nbi"]
    for peer, a in zip(peers, writes, strict=True):
        # Tile (bx, w) of rank 1's range in the peer's Slot (kind 1), which starts after rank 0's `blocks * slots` tiles;
        # writer 1's slot flag (kind 2) of that tile.
        assert (
            a[1]
            == f"uint64_tctx[{remote_base + peer * 3 + 1}]+uint64_tint32_tblock_idx*{slots * tile_bytes}+w*{tile_bytes}+{blocks * slots * tile_bytes}"
        ), a
        assert a[4] == f"uint64_tctx[{remote_base + peer * 3 + 2}]+uint64_tint32_tblock_idx*{slots * 8}+w*8+{blocks * slots * 8}", a
    waits = [a for kind, a in calls if kind == "wait_flag"]
    assert [a[1] for a in waits] == (
        [f"int32_tblock_idx+{done + p * blocks}" for p in peers]  # phase 0: their done
        + [f"int32_tblock_idx+{consumed + p * blocks}" for p in peers]  # phase 2: their consumed
        + [f"int32_tblock_idx*{slots}+w" + f"+{p * slot_flags}" * (p > 0) for p in peers]  # their slot tiles
        + [f"int32_tblock_idx+{done + p * blocks}" for p in peers]  # phase 3: their done
    )
    assert [a[2] for a in waits] == ["seq-int64_t1"] * 6 + ["seq"] * 6
    tail = [a[1] for kind, a in calls if kind == "notify"]
    assert tail == [f"uint64_tctx[{remote_base + p * 3 + 2}]+uint64_tint32_tblock_idx*8+{(done + rank * blocks) * 8}" for p in peers] + [
        f"uint64_tctx[{remote_base + p * 3 + 2}]+uint64_tint32_tblock_idx*8+{(consumed + rank * blocks) * 8}" for p in peers
    ], tail


# ---------------------------------------------------------------------------
# AscendCommProfile: stamps around every tl_commrw:: call, inserted by the
# compiler on the scheduled program order.
# ---------------------------------------------------------------------------

_COMM_ORDER = ["wait_flag", "write_notify_nbi", "drain", "wait_flag", "wait_flag", "write_nbi", "drain", "notify", "wait_flag", "notify"]
_IN_LOOPS = [False, True, True, False, True, True, False, False, False, False]  # site sits in the per-tile loop (extent ``slots``)
_LOOP_VARS = [None, "w_2", "w_2", None, "w_3", "w_3", None, None, None, None]  # ... over this loop variable


def _stamp_index(slots: int, site: int, k: int, loop_var: str | None) -> str:
    """``block * words + 2 * (site + num_sites * w) + k`` as the C printer spells it."""
    words = 2 * len(_COMM_ORDER) * slots
    expr = f"(((int32_t)block_idx) * {words})"
    if loop_var is not None:
        expr = f"({expr} + ({loop_var} * {2 * len(_COMM_ORDER)}))"
    offset = 2 * site + k
    return expr if offset == 0 else f"({expr} + {offset})"


def _profiled_example(slots: int):
    """The example lowered with and without stamps, plus the IR right after
    AscendLowerComm (the input of AscendCommProfile)."""
    example = _load_matmul_allreduce_example()
    comm.configure(max_peers=2, channels_per_peer=16)
    captured = {}
    original = ascend_transform.AscendLowerComm

    def capture():  # AscendPassPipelineBody looks the pass up by name on every run
        lower_comm = original()
        return lambda mod: captured.setdefault("mod", lower_comm(mod))

    ascend_transform.AscendLowerComm = capture
    try:
        func = example.matmul_allreduce(1024, 2048, 2048, slots=slots, ctx_numel=comm.ctx_layout()["numel"], blocks=16)
        with tvm.target.Target("ascend"):
            stamped = _lower_source(func, auto_schedule=True, profile="Stamp")
            plain = _lower_source(func, auto_schedule=True)
    finally:
        ascend_transform.AscendLowerComm = original
    return plain, stamped, captured["mod"]


def test_comm_profile_brackets_every_comm_call_and_nothing_else():
    """With ``TL_ASCEND_COMM_PROFILE`` every ``tl_commrw::`` call of the example is,
    in program order, immediately preceded and followed by a stamp of the same
    block, loop iteration and site, all on the AIV; the rest of the kernel is
    unchanged. (Later passes wrap some calls in always-true bounds predicates;
    the stamps sit outside those.)"""
    slots = 4
    plain, stamped, _ = _profiled_example(slots)
    lines = _lower_body(stamped)
    comm_lines = [line for line in lines if "tl_commrw::" in line]
    assert len(comm_lines) == 3 * len(_COMM_ORDER)

    for site, (name, loop_var) in enumerate(zip(_COMM_ORDER, _LOOP_VARS, strict=True)):
        before, call, after = comm_lines[3 * site : 3 * site + 3]
        assert f"tl_commrw::{name}(" in call, call
        for k, stamp in enumerate((before, after)):
            expected = _stamp_index(slots, site, k, loop_var)
            assert stamp.endswith(f"tl_commrw::stamp((&(Stamp[0])), {expected});"), (site, k, stamp, expected)
    assert all(any("ASC_IS_AIV" in guard for guard in guards) for guards in _enclosing_guards(lines, "tl_commrw::"))

    # Without the stamps ``Stamp`` is an unused parameter and gets pruned from
    # the signature; the body must be identical otherwise.
    unstamped = "\n".join(line for line in lines[1:] if "tl_commrw::stamp" not in line)
    assert unstamped == "\n".join(_lower_body(plain)[1:])


def test_comm_profile_records_the_layout():
    """The pass output carries ``tl.ascend_comm_profile``: the sites in program
    order with their loop extents, and the stamp size."""
    _, _, mod = _profiled_example(slots=4)
    config = {PassConfigKey.TL_ASCEND_COMM_PROFILE: "Stamp"}
    with tvm.transform.PassContext(opt_level=3, config=config):
        func = ascend_transform.AscendCommProfile()(mod)["main"]
    layout = func.attrs["tl.ascend_comm_profile"]
    assert layout["param"] == "Stamp"
    assert (int(layout["num_sites"]), int(layout["iterations"]), int(layout["words"])) == (10, 4, 80)
    sites = [(str(name), [int(e) for e in extents]) for name, extents in layout["sites"]]
    assert sites == [(name, [4] if in_loop else []) for name, in_loop in zip(_COMM_ORDER, _IN_LOOPS, strict=True)]


def test_comm_profile_is_off_by_default():
    """Without the config the pass leaves the kernel alone, stamps included."""
    example = _load_matmul_allreduce_example()
    comm.configure(max_peers=2, channels_per_peer=16)
    func = example.matmul_allreduce(1024, 2048, 2048, slots=4, ctx_numel=comm.ctx_layout()["numel"], blocks=16)
    with tvm.target.Target("ascend"):
        source = _lower_source(func, auto_schedule=True)
    assert "tl_commrw::stamp" not in source and source.count("tl_commrw::") == len(_COMM_ORDER)


def test_comm_profile_checks_the_stamp_parameter():
    """The named parameter must exist, and hold two words per site and loop
    iteration for every block; the error says how much is needed."""
    comm.configure(max_peers=2, channels_per_peer=1)

    @T.prim_func
    def main(P: T.Tensor((16, 128), "bfloat16"), Stamp: T.Tensor((16, 5), "int64"), ctx: T.Tensor((CTX_NUMEL,), "int64")):
        with T.Kernel(16) as bx:  # noqa: SIM117
            ub = T.alloc_shared((128,), "bfloat16")
            for w in T.serial(3):
                T.copy(P[bx, :], ub)
                T.comm.notify(ctx, 1, T.comm.remote(ctx, 1, "flags", 8), 7, ch=bx)
            T.copy(ub, P[bx, :])

    with tvm.target.Target("ascend"):
        with pytest.raises(tvm.error.InternalError, match="needs 16 x 6 int64 words.*has 80"):
            _lower_source(main, auto_schedule=True, profile="Stamp")
        with pytest.raises(tvm.error.InternalError, match="no parameter named 'Stamps'"):
            _lower_source(main, auto_schedule=True, profile="Stamps")
        assert "tl_commrw::stamp" not in _lower_source(main, auto_schedule=True)
