"""Host-side tests for :mod:`tilelang.ascend.distributed` (``CommGroup``).

The native control plane is replaced by a fake ``_ffi_api`` that records the
calls, and the tensors by CPU tensors that report ``is_npu``. These tests need
no NPU; the two-rank device check is
``examples/ascend/distributed/example_comm_pingpong.py``.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import tilelang.ascend.language as T  # noqa: E402
from tilelang.ascend.distributed import CommError, CommGroup, comm_group  # noqa: E402
from tilelang.ascend.language import comm  # noqa: E402


class FakeNpuTensor(torch.Tensor):
    """A CPU tensor that passes CommGroup's device checks."""

    dev = torch.device("npu", 0)

    @property
    def is_npu(self):
        return True

    @property
    def device(self):
        return FakeNpuTensor.dev


def npu_tensor(*shape, dtype=torch.int64):
    return torch.zeros(shape, dtype=dtype).as_subclass(FakeNpuTensor)


class FakeComm:
    """Stands in for src/ascend/runtime/ascend_comm.cc.

    Remote addresses are derived from the tag so tests can predict them:
    ``remote_addr(peer, tag) = peer * 10**12 + hash(tag) % 1000``.
    """

    def __init__(self):
        self.calls = []
        self.registrations = {}
        self.destroyed = False

    # FFI entry points --------------------------------------------------
    def available(self):
        return True

    def library_info(self):
        return "fake libhccl.so"

    def root_info(self):
        return bytes(range(8))

    def create(self, rank, world, root_infos):
        self.calls.append(("create", rank, world, [bytes(r) for r in root_infos]))
        return 0x1234

    def destroy(self, handle):
        self.calls.append(("destroy", handle))
        self.destroyed = True

    def register_mem(self, handle, tag, addr, size):
        self.calls.append(("register_mem", tag, addr, size))
        assert tag not in self.registrations, "double registration"
        self.registrations[tag] = (addr, size)

    def acquire_channels(self, handle, peer, num, tags):
        self.calls.append(("acquire_channels", peer, num, list(tags)))
        return [peer * 100 + index + 1 for index in range(num)]

    def remote_addrs(self, handle, channel, tags):
        self.calls.append(("remote_addrs", channel, list(tags)))
        peer = channel // 100
        return [peer * 10**12 + sum(map(ord, tag)) % 1000 for tag in tags]

    def remote_tags(self, handle, channel):
        return [f"{tag}@0x{peer * 10**12:x}" for tag in ("", "m0", "m1") for peer in (channel // 100,)]

    def links(self, handle, peer):
        return ["layer=1 protocol=6 src=6@dev5 dst=6@dev7", "layer=0 no links"]

    def describe(self, handle):
        if handle == 0:
            raise RuntimeError("invalid (closed) HCCL communicator handle")
        return "fake comm"


@pytest.fixture
def fake_comm(monkeypatch):
    fake = FakeComm()
    monkeypatch.setattr(comm_group, "_ffi_api", fake)
    monkeypatch.setattr(torch.npu, "synchronize", lambda: None, raising=False)
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0, raising=False)
    # Allocations stay on the CPU; the fixture wraps them as FakeNpuTensor.
    monkeypatch.setattr(CommGroup, "_alloc", lambda self, shape, dtype, zero: npu_tensor(*shape, dtype=dtype), raising=False)
    yield fake
    T.comm.configure(max_peers=8, channels_per_peer=1)


def make_group(fake_comm, rank=1, world=3, **kwargs):
    fake_comm.calls.clear()
    return CommGroup(fake_comm.create(rank, world, [bytes(8)] * world), rank, world, device="npu:0", **kwargs)


def test_register_is_idempotent_with_sequential_tags(fake_comm):
    group = make_group(fake_comm)
    buffer = npu_tensor(4, 2, dtype=torch.bfloat16)
    first = group.register(buffer)
    assert first.tag == "m0" and first.addr == buffer.data_ptr() and first.nbytes == buffer.nbytes
    assert group.register(buffer) is first  # same memory: no second registration
    assert group.register(buffer, tag="m0") is first
    with pytest.raises(ValueError, match="already registered as `m0`"):
        group.register(buffer, tag="other")
    second = npu_tensor(8)
    assert group.register(second).tag == "m1"
    with pytest.raises(ValueError, match="already registered"):
        group.register(npu_tensor(8), tag="m1")
    assert group.tags == ["m0", "m1"]
    assert [call[:2] for call in fake_comm.calls if call[0] == "register_mem"] == [
        ("register_mem", "m0"),
        ("register_mem", "m1"),
    ]


def test_register_rejects_non_npu_tensors(fake_comm):
    group = make_group(fake_comm)
    with pytest.raises(TypeError, match="torch_npu tensor"):
        group.register(torch.zeros(4))
    with pytest.raises(ValueError, match="empty memory range"):
        group.register(npu_tensor(0))


def test_empty_and_zeros_register_the_allocation(fake_comm):
    group = make_group(fake_comm)
    buffer = group.zeros((3, 3), torch.float32, tag="out")
    assert buffer.tag == "out" and buffer.tensor.shape == (3, 3)
    assert buffer.nbytes == 36
    assert group.empty((2,), torch.int32).tag == "m1"


def test_make_ctx_fills_the_ctx_layout(fake_comm):
    group = make_group(fake_comm)
    out = group.register(npu_tensor(64), tag="out")
    slot = group.register(npu_tensor(64), tag="slot")
    flags = group.register(npu_tensor(8), tag="flags")
    ctx = group.make_ctx({"out": out, "slot": slot, "flags": flags}, flags_local=flags, flag_count=8, slot_count=64, device="cpu")
    layout = comm.ctx_layout()
    words = ctx.numpy().view(np.uint64)
    assert ctx.dtype == torch.int64 and ctx.shape == (layout["numel"],)
    assert words[layout["magic_abi"]] == comm.magic_abi()
    assert words[layout["rank"]] == 1 and words[layout["world_size"]] == 3
    assert words[layout["status"]] == 0 and words[layout["status_where"]] == 0
    assert words[layout["flags_local"]] == flags.addr
    assert words[layout["sizes"]] == (64 << 32) | 8
    base, remote_base = layout["channel_base"], layout["remote_base"]
    assert words[base + 1] == 0  # own row stays unused
    for peer in (0, 2):
        assert words[base + peer] == peer * 100 + 1
        for kind, buffer in (("out", out), ("slot", slot), ("flags", flags)):
            assert words[remote_base + peer * 3 + comm.REMOTE_KINDS[kind]] == peer * 10**12 + sum(map(ord, buffer.tag)) % 1000
    acquired = [call for call in fake_comm.calls if call[0] == "acquire_channels"]
    assert [(call[1], call[2], call[3]) for call in acquired] == [(0, 1, ["out", "slot", "flags"])] + [(2, 1, ["out", "slot", "flags"])]


def test_make_ctx_multichannel_rows(fake_comm):
    T.comm.configure(max_peers=2, channels_per_peer=2)
    group = make_group(fake_comm, rank=0, world=2, channels_per_peer=2)
    flags = group.register(npu_tensor(8), tag="flags")
    ctx = group.make_ctx({"flags": flags}, device="cpu")
    layout = comm.ctx_layout()
    assert layout["remote_base"] == layout["channel_base"] + 2 * 2
    words = ctx.numpy().view(np.uint64)
    base = layout["channel_base"]
    assert [int(words[base + i]) for i in range(2)] == [0, 0]  # own row
    assert [int(words[base + 2 + i]) for i in range(2)] == [101, 102]  # peer 1's two channels
    assert int(words[layout["remote_base"] + 3 + comm.REMOTE_KINDS["flags"]]) != 0
    assert group.acquire_channels(1) == [101, 102]  # acquired once, then cached
    assert sum(call[0] == "acquire_channels" for call in fake_comm.calls) == 1


def test_make_ctx_rejects_geometry_and_kind_errors(fake_comm):
    T.comm.configure(max_peers=1, channels_per_peer=1)
    group = make_group(fake_comm, rank=1, world=2)
    flags = group.register(npu_tensor(8), tag="flags")
    with pytest.raises(CommError, match="reserves 1 peer row"):
        group.make_ctx({"flags": flags}, device="cpu")
    T.comm.configure(max_peers=8, channels_per_peer=2)
    with pytest.raises(CommError, match="channels_per_peer"):
        group.make_ctx({"flags": flags}, device="cpu")
    T.comm.configure(max_peers=8, channels_per_peer=1)
    with pytest.raises(ValueError, match="unknown remote kinds"):
        group.make_ctx({"scratch": flags}, device="cpu")
    with pytest.raises(ValueError, match="peer must be a rank"):
        group.acquire_channels(1)
    with pytest.raises(ValueError, match="peer must be a rank"):
        group.acquire_channels(3)


def test_check_status_decodes_and_clears_device_errors(fake_comm):
    group = make_group(fake_comm)
    ctx = torch.zeros(comm.ctx_layout()["numel"], dtype=torch.int64)
    group.check_status(ctx)
    ctx[comm.CTX_STATUS] = comm.ERR_WAIT_TIMEOUT
    ctx[comm.CTX_STATUS_WHERE] = (comm.OP_WAIT_FLAG << 16) | 3
    with pytest.raises(CommError, match=r"rank 1: T.comm.wait_flag failed with ERR_WAIT_TIMEOUT \(detail 3\)") as info:
        group.check_status(ctx)
    assert info.value.code == comm.ERR_WAIT_TIMEOUT and info.value.where == (7 << 16) | 3
    assert info.value.rank == 1
    assert ctx[comm.CTX_STATUS : comm.CTX_STATUS_WHERE + 1].tolist() == [0, 0]


def test_from_process_group_creates_the_communicator(fake_comm, monkeypatch):
    import torch.distributed as dist

    monkeypatch.setattr(torch.npu, "is_available", lambda: True, raising=False)
    if dist.is_initialized():
        dist.destroy_process_group()
    dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29611", rank=0, world_size=1)
    try:
        group = CommGroup.from_process_group()
        assert group.rank == 0 and group.world_size == 1 and group.peers == []
        create = [call for call in fake_comm.calls if call[0] == "create"]
        assert create == [("create", 0, 1, [bytes(range(8))])]
        ctx = group.make_ctx({}, device="cpu")  # no peers: no channel acquired
        assert int(ctx.numpy().view(np.uint64)[comm.CTX_WORLD_SIZE]) == 1
        assert not any(call[0] == "acquire_channels" for call in fake_comm.calls)
        assert group.describe() == "fake comm"
        assert group.describe_links(0) == ["layer=1 protocol=6 src=6@dev5 dst=6@dev7", "layer=0 no links"]
        group.close()
        assert fake_comm.destroyed
        group.close()  # idempotent
    finally:
        dist.destroy_process_group()


def test_close_destroys_the_communicator(fake_comm):
    group = make_group(fake_comm)
    with group as entered:
        assert entered is group
    assert fake_comm.destroyed and fake_comm.calls[-1] == ("destroy", 0x1234)
    with pytest.raises(RuntimeError, match="closed"):
        group.describe()  # closed handle: the native side refuses it
