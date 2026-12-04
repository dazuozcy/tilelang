"""Host-side tests for :mod:`tilelang.ascend.distributed` (``CommGroup``).

The native control plane is replaced by a fake ``_ffi_api`` that records the
calls, and the tensors by CPU tensors that report ``is_npu``. These tests need
no NPU; the two-rank device check is
``examples/ascend/distributed/example_matmul_allreduce.py``.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import tilelang.ascend.language as T  # noqa: E402
from tilelang.ascend.distributed import CommError, CommGroup, comm_group  # noqa: E402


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
    ``remote_addr(peer, tag) = peer * 10**12 + hash(tag) % 1000``; the handles
    of peer ``p`` are ``p * 100 + index + 1``.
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


@pytest.fixture
def fake_comm(monkeypatch):
    fake = FakeComm()
    monkeypatch.setattr(comm_group, "_ffi_api", fake)
    monkeypatch.setattr(torch.npu, "synchronize", lambda: None, raising=False)
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0, raising=False)
    # Allocations stay on the CPU; the fixture wraps them as FakeNpuTensor.
    monkeypatch.setattr(CommGroup, "_alloc", lambda self, shape, dtype, zero: npu_tensor(*shape, dtype=dtype), raising=False)
    return fake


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
    assert buffer.tag == "out" and buffer.tensor.shape == (3, 3) and buffer.nbytes == 36
    assert group.empty((2,), torch.int32).tag == "m1"


def test_make_ctx_fills_the_layout_of_the_kernels(fake_comm):
    """``ctx`` is what ``T.team_scope`` binds at the entry: the channel
    handles of every peer, then the peers' window bases by window index."""
    group = make_group(fake_comm, channels_per_peer=16)
    windows = {name: group.register(npu_tensor(64), tag=name) for name in ("slot", "out", "flags")}
    ctx = group.make_ctx(windows, device="cpu")
    layout = T.ctx_layout(max_peers=8, channels_per_peer=16, windows=windows)
    words = ctx.numpy().view(np.uint64)
    assert ctx.dtype == torch.int64 and ctx.shape == (layout["numel"],)
    assert not words[: T.comm_sugar.RESERVED].any()  # reserved: left zero
    base, remote_base = layout["channel_base"], layout["remote_base"]
    assert not words[base + 1 * 16 : base + 2 * 16].any()  # own row stays unused
    for peer in (0, 2):
        assert [int(words[base + peer * 16 + i]) for i in range(16)] == [peer * 100 + i + 1 for i in range(16)]
        for name, buffer in windows.items():
            index = layout["windows"][name]
            assert words[remote_base + peer * 3 + index] == peer * 10**12 + sum(map(ord, buffer.tag)) % 1000
    acquired = [call for call in fake_comm.calls if call[0] == "acquire_channels"]
    # the channels of a peer exchange every registered memory, by tag
    assert [(call[1], call[2], call[3]) for call in acquired] == [(0, 16, ["slot", "out", "flags"])] + [(2, 16, ["slot", "out", "flags"])]
    # ... once: later look-ups reuse them
    assert group.remote_addr(0, "out") == 0 * 10**12 + sum(map(ord, "out")) % 1000
    assert sum(call[0] == "acquire_channels" for call in fake_comm.calls) == 2


def test_ctx_layout_matches_the_kernel_side(fake_comm):
    """The host builds ``ctx`` for the geometry the kernels declare."""
    group = make_group(fake_comm, channels_per_peer=16, max_peers=4)
    assert group.ctx_numel({"slot": None, "flags": None}) == 8 + 4 * 16 + 4 * 2
    with pytest.raises(ValueError, match="max_peers must be >= world_size"):
        make_group(fake_comm, max_peers=2)
    with pytest.raises(ValueError, match="channels_per_peer must be >= 1"):
        make_group(fake_comm, channels_per_peer=0)


def test_acquire_channels_rejects_bad_peers(fake_comm):
    group = make_group(fake_comm)
    with pytest.raises(ValueError, match="peer must be a rank"):
        group.acquire_channels(1)
    with pytest.raises(ValueError, match="peer must be a rank"):
        group.acquire_channels(3)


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
        assert ctx.shape == (T.ctx_layout(max_peers=8, channels_per_peer=1, windows={})["numel"],)
        assert not any(call[0] == "acquire_channels" for call in fake_comm.calls)
        group.close()
        assert fake_comm.destroyed
        group.close()  # idempotent
    finally:
        dist.destroy_process_group()


def test_from_process_group_without_an_npu(fake_comm, monkeypatch):
    monkeypatch.setattr(torch.npu, "is_available", lambda: False, raising=False)
    with pytest.raises(CommError, match="needs an Ascend NPU"):
        CommGroup.from_process_group()


def test_close_destroys_the_communicator(fake_comm):
    group = make_group(fake_comm)
    with group as entered:
        assert entered is group
    assert fake_comm.destroyed and fake_comm.calls[-1] == ("destroy", 0x1234)
    group.close()  # idempotent
