"""The Rank layer of the communication DSL: T.put / T.get ... inside
``with T.team_scope(...)``.

Each call is one ``tl.ascend_team_*`` node; AscendExpandTeamOps turns the nodes
into CommRW narrow-waist ops before the scheduler runs and makes the
compile-time decisions of the design there: where the doorbell (commit) is
rung, when a channel is locked, and which regions a drain keeps live. These
tests lower kernels on the host and read the CommRW calls back from the
generated source, in program order.
"""

import re

import pytest
import tilelang
from tilelang import tvm, transform as tl_transform
from tilelang.ascend import language as T, transform
from tilelang.contrib import bisheng
from tilelang.transform import PassConfigKey
from tvm import tirx
from tvm.tirx.stmt_functor import post_order_visit

# The kernel of most tests: two peers, a queue to each, a branch inside a loop.
PEERS = [0, 1]


def _team_kernel(shared=False):
    @T.prim_func
    def main(
        Src: T.Tensor((4, 2, 128), "bfloat16"),
        Flags: T.Tensor((64,), "int64"),
        ctx: T.Tensor((56,), "int64"),
        seq: T.int64,
    ):
        with T.MixedKernel(4, sids=1) as (bx, sid):  # noqa: SIM117
            with T.team_scope(
                ctx,
                program=bx,
                peers=PEERS,
                windows={"slot": Src, "flags": Flags},
                channels_per_peer=4,
                channels=2 if shared else None,
            ):
                for w in T.serial(2):
                    for p in PEERS:  # unrolled when the kernel is traced
                        T.put_with_notify(p, "slot", 256 * w, Src[bx, w, :], bx * 2 + w, seq)
                    if w == 1:
                        T.put(1, "slot", 1024, Src[bx, 0, :])
                T.drain(0)
                T.put(1, "slot", 0, Src[bx, 1, :])
                T.flush(1)
                T.wait(bx, seq, data=Src[0, :, :])
                T.drain(1)

    return main


def _lower(func, *, auto_schedule=True):
    """The generated source, without the device compiler."""
    config = {PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: auto_schedule}
    with tvm.transform.PassContext(opt_level=3, config=config):
        return tilelang.lower(func, target="ascend", enable_device_compile=False).kernel_source


def _expanded(func):
    """The IR right after AscendExpandTeamOps, before the scheduler: the
    narrow-waist ops with their scheduler regions."""
    mod = tvm.IRModule({"main": func})
    mod = tvm.tirx.transform.BindTarget(tvm.target.Target("ascend"))(mod)
    mod = tl_transform.MaterializeKernelLaunch(
        lower_grid_binding=True,
        lower_thread_binding=False,
        default_threads=None,
        unsupported_annotations=["cluster_dims"],
        launch_dim_tags=["cthread"],
    )(mod)
    return transform.AscendExpandTeamOps()(mod)


def _op_args(mod, name):
    """The argument lists of the ``tl.ascend_comm_<name>`` ops of a module, in
    program order."""
    found = []

    def visit(node):
        if isinstance(node, tirx.Call) and isinstance(node.op, tvm.ir.Op) and node.op.name == "tl.ascend_comm_" + name:
            found.append([str(arg) for arg in node.args])

    post_order_visit(mod["main"].body, visit)
    return found


_CALL = re.compile(r"tl_commrw::(\w+)(<.*?>)?\((.*?)\);", re.S)


def _calls(source):
    """The CommRW calls of a kernel source: (name, template arguments,
    arguments) in order."""
    return [(m.group(1), m.group(2) or "", m.group(3)) for m in _CALL.finditer(source)]


def _names(source):
    return [name for name, _, _ in _calls(source)]


def _channel_of(call):
    """The channel argument of a call on a channel: ``((uint64_t)channel_p_c)``."""
    match = re.search(r"\(uint64_t\)(channel_\d+_\d+)", call[2])
    return match.group(1) if match else None


def _binds(source):
    return [line.strip() for line in source.splitlines() if re.match(r"\s+int64_t (channel_\w+|remote_\w+) = ctx\[", line)]


def test_each_call_is_one_node():
    """The trace holds one node per call; nothing is expanded at trace time."""
    script = _team_kernel().script()
    assert re.findall(r"T\.ascend_team_(\w+)\(", script) == [
        "put_with_notify",
        "put_with_notify",
        "put",
        "drain",
        "put",
        "flush",
        "wait",
        "drain",
    ]
    assert [name for name in re.findall(r"T\.(ascend_\w+)\(", script) if name.startswith("ascend_comm_")] == ["ascend_comm_init"]


def test_exclusive_channel_is_never_locked():
    """A channel driven by one program only is queued and rung, without lock."""
    source = _lower(_team_kernel())
    assert "tl_commrw::lock" not in source and "tl_commrw::unlock" not in source


def test_shared_channel_is_locked_around_its_queue():
    """Several programs drive the channel: lock before its first transfer of a
    queue, unlock after the doorbell."""
    order = [(call[0], _channel_of(call)) for call in _calls(_lower(_team_kernel(shared=True)))]
    queue = lambda c: [("lock", c), ("write_with_notify", c)]  # noqa: E731
    doorbell = lambda c: [("commit", c), ("unlock", c)]  # noqa: E731
    # The generated source holds one copy of the loop body.
    assert order == [
        ("init", None),
        # the loop body: a queue per channel, the branch's transfer joins
        # channel 1's queue, the iteration ends with both doorbells
        *queue("channel_0_0"),
        *queue("channel_1_0"),
        ("write", "channel_1_0"),
        *doorbell("channel_0_0"),
        *doorbell("channel_1_0"),
        ("drain", "channel_0_0"),
        ("lock", "channel_1_0"),
        ("write", "channel_1_0"),
        *doorbell("channel_1_0"),  # T.flush
        ("wait_flag", None),
        ("drain", "channel_1_0"),
    ]


def test_one_doorbell_per_queue():
    """Transfers are queued with commit = false; one doorbell per channel ends
    the loop iteration, after the transfer of the branch."""
    source = _lower(_team_kernel(), auto_schedule=False)
    names = _names(source)
    assert names == [
        "init",
        "write_with_notify",
        "write_with_notify",
        "write",
        "commit",
        "commit",
        "drain",
        "write",
        "commit",
        "wait_flag",
        "drain",
    ]
    transfers = ("write", "write_with_notify", "write_reduce")
    templates = [re.sub(r"\s+", "", template) for name, template, _ in _calls(source) if name in transfers]
    assert len(templates) == 4  # two write, two write_with_notify
    assert all("<false,tl_commrw::cfg<" in template for template in templates)


def test_flush_wait_and_drain_ring_the_doorbell_first():
    """Nothing may sit in a queue behind a flush, a wait or a drain: the peers
    cannot answer transfers that were not started."""
    names = _names(_lower(_team_kernel()))
    wait = names.index("wait_flag")
    assert names[wait - 1] == "commit" and "commit" not in names[wait:]


def test_entry_binds_once():
    """Channel handles and remote bases are loaded once, at the entry."""
    source = _lower(_team_kernel())
    assert _binds(source) == [
        "int64_t remote_slot_0 = ctx[40];",
        "int64_t remote_flags_0 = ctx[41];",
        "int64_t channel_0_0 = ctx[(((int32_t)block_idx) + 8)];",
        "int64_t remote_slot_1 = ctx[42];",
        "int64_t remote_flags_1 = ctx[43];",
        "int64_t channel_1_0 = ctx[(((int32_t)block_idx) + 12)];",
    ]
    assert source.count("ctx[") == 6


def test_drain_keeps_posted_regions_in_flight():
    """A drain names the regions posted to its channel since its previous
    drain, so the scheduler keeps them live until then."""
    expanded = _expanded(_team_kernel())
    drains = _op_args(expanded, "drain")
    posted = _op_args(expanded, "write") + _op_args(expanded, "write_with_notify")
    overhead = 4  # comm, the channel handle, the workspace region and the tag
    # channel 0: the loop's put_with_notify to peer 0 per iteration
    to_0 = [args for args in posted if "channel_0_0" in args[1]]
    assert len(to_0) == 1 and len(drains[0]) == len(to_0) + overhead
    # channel 1: the loop's put_with_notify and the transfer of the branch,
    # then the write after the loop
    to_1 = [args for args in posted if "channel_1_0" in args[1]]
    assert len(to_1) == 3 and len(drains[1]) == len(to_1) + overhead


def test_wait_flag_is_ordered_by_the_workspace():
    """The wait has no data dependency on the commits before it; the comm
    workspace region keeps the scheduler from hoisting it above them."""
    (args,) = _op_args(_expanded(_team_kernel()), "wait_flag")
    assert len(args) == 4 + 2 + 1  # arguments, flags and data regions, workspace


def test_wait_flag_takes_four_arguments():
    """``T.wait`` is the narrow waist's ``wait_flag``: flag pointer, index,
    expected value, timeout. Its scheduler regions are dropped."""

    @T.prim_func
    def main(Flags: T.Tensor((48,), "int64"), ctx: T.Tensor((48,), "int64")):
        with T.MixedKernel(4, sids=1) as (bx, sid):  # noqa: SIM117
            with T.team_scope(ctx, program=bx, peers=[0], windows={"flags": Flags}, channels_per_peer=4):
                T.wait(bx, 7)

    ((_, _, args),) = [call for call in _calls(_lower(main)) if call[0] == "wait_flag"]
    assert len(args.split(",")) == 4


def test_every_sugar_op_reaches_its_narrow_waist_primitive():
    @T.prim_func
    def main(
        Src: T.Tensor((2, 128), "bfloat16"),
        Val: T.Tensor((2, 128), "float32"),
        Flags: T.Tensor((64,), "int64"),
        ctx: T.Tensor((64,), "int64"),
    ):
        with T.MixedKernel(1, sids=1) as (bx, sid):  # noqa: SIM117
            with T.team_scope(ctx, program=0, peers=[1], windows={"slot": Src, "val": Val, "flags": Flags}, channels_per_peer=4):
                T.put(1, "slot", 0, Src[0, :])
                T.get(1, "slot", 0, Src[1, :])
                T.put_reduce(1, "slot", 0, Src[0, :])
                T.atomic_add(1, "val", 0, Val[1, :], Val[0, 0])
                T.atomic_cas(1, "val", 0, Val[1, :], 0.0, 1.0)
                T.signal(1, 3, 1)
                T.flush(1)
                T.drain(1)

    assert _names(_lower(main)) == [
        "init",
        "write",
        "read",
        "write_reduce",
        "atomic_faa",
        "atomic_cas",
        "write_value",
        "commit",
        "drain",
    ]


def test_flush_of_an_empty_queue_is_a_noop():
    @T.prim_func
    def main(Flags: T.Tensor((64,), "int64"), ctx: T.Tensor((48,), "int64")):
        with T.MixedKernel(1, sids=1) as (bx, sid):  # noqa: SIM117
            with T.team_scope(ctx, program=0, peers=[1], windows={"flags": Flags}, channels_per_peer=4):
                T.flush(1)
                T.drain(1)

    assert _names(_lower(main)) == ["init", "drain"]


def test_ctx_layout():
    layout = T.ctx_layout(max_peers=8, channels_per_peer=4, windows={"slot": None, "flags": None})
    assert layout == {
        "channel_base": 8,  # + peer * 4 + channel
        "channels_per_peer": 4,
        "remote_base": 40,  # + peer * 2 + window index
        "windows": {"slot": 0, "flags": 1},
        "numel": 56,
    }


def _ctx_kernel(ctx_words, **kwargs):
    @T.prim_func
    def main(Src: T.Tensor((4, 128), "bfloat16"), Flags: T.Tensor((64,), "int64"), ctx: T.Tensor((ctx_words,), "int64")):
        with T.team_scope(ctx, program=0, peers=[1], windows={"slot": Src, "flags": Flags}, **kwargs):
            T.put(1, "slot", 0, Src[0, :])
            T.wait(0, 5)

    return main


def test_team_scope_reads_the_layout_of_its_ctx():
    """``max_peers`` comes from the length of ctx: the kernel binds the remote
    bases where the host's ``ctx_layout(max_peers=...)`` puts them."""
    for max_peers in (2, 4, 8):
        layout = T.ctx_layout(max_peers=max_peers, channels_per_peer=4, windows={"slot": None, "flags": None})
        script = _ctx_kernel(layout["numel"], channels_per_peer=4).script()
        slot, flags = layout["remote_base"] + 1 * 2, layout["remote_base"] + 1 * 2 + 1
        assert f"remote_slot_1: T.int64 = ctx[T.int64({slot})]" in script
        assert f"remote_flags_1: T.int64 = ctx[T.int64({flags})]" in script
        assert "channel_1_0: T.int64 = ctx[T.int64(12)]" in script  # 8 + peer * 4 + c


def test_team_scope_rejects_a_ctx_of_another_layout():
    """A ctx the host filled for another geometry is refused when the kernel is
    traced, not read past its end on the device."""
    with pytest.raises(ValueError, match="ctx holds 46 words, which is not RESERVED"):
        _ctx_kernel(46, channels_per_peer=4)
    with pytest.raises(ValueError, match="ctx holds 56 words but its layout needs 104"):
        _ctx_kernel(56, channels_per_peer=4, max_peers=16)


def _while_team_kernel():
    """A transfer inside a ``while`` body, the shape of the grouped-tile
    schedulers' ``while valid()`` loops."""

    @T.prim_func
    def main(
        Src: T.Tensor((4, 2, 128), "bfloat16"),
        Flags: T.Tensor((64,), "int64"),
        ctx: T.Tensor((56,), "int64"),
        seq: T.int64,
    ):
        with T.MixedKernel(4, sids=1) as (bx, sid):  # noqa: SIM117
            with T.team_scope(
                ctx,
                program=bx,
                peers=PEERS,
                windows={"slot": Src, "flags": Flags},
                channels_per_peer=4,
            ):
                w = T.alloc_var("int32")
                w = 0
                while w < 2:
                    T.put_with_notify(1, "slot", 256 * w, Src[bx, 0, :], bx * 2 + w, seq)
                    w = w + 1
                T.drain(1)

    return main


def test_team_ops_inside_a_while_loop():
    """The Rank layer is expanded inside ``while`` bodies too, with one
    doorbell at the end of every iteration, exactly like a ``for`` body."""
    names = _names(_lower(_while_team_kernel(), auto_schedule=False))
    assert names == ["init", "write_with_notify", "commit", "drain"]


def _bisheng_available():
    try:
        return bool(bisheng.find_bisheng_path())
    except Exception:
        return False


@pytest.mark.skipif(not _bisheng_available(), reason="bisheng is not installed")
def test_compiles_with_bisheng():
    """The lowered kernel compiles."""
    with tvm.transform.PassContext(opt_level=3, config={PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: True}):
        tilelang.lower(_team_kernel(), target="ascend", enable_device_compile=True)
