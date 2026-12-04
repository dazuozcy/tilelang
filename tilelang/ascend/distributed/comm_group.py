"""Host-side management for communication DSL kernels: :class:`CommGroup`.

A :class:`CommGroup` owns, per process, one HCCL communicator, the device
memories registered on it and the AIV channels to every peer. It is control
plane only: everything here runs once between kernel launches, never inside the
launch path. The device side only sees the results, packed into the int64 ``ctx``
tensor that :meth:`CommGroup.make_ctx` builds with the layout of
:func:`tilelang.ascend.language.ctx_layout`: the channel handles and the peers'
remote window bases that ``with T.team_scope(ctx, ...)`` binds once at the entry.

Typical use (two ranks started with ``torchrun --nproc_per_node=2``)::

    torch.distributed.init_process_group("gloo")          # control plane only
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = CommGroup.from_process_group(channels_per_peer=16)
    out = group.zeros((M, N), dtype=torch.bfloat16, tag="out")   # registered
    flags = group.zeros((64,), dtype=torch.int64, tag="flags")
    ctx = group.make_ctx({"out": out, "flags": flags})    # channels + ctx
    kernel(a, out, flags, ctx)                            # plain T.Tensor args

Two rules keep the peers' views consistent:

1. Every buffer a peer reads or writes must be registered on **every** rank
   before the channels are acquired, and a buffer must carry the same tag on
   every rank: the tag is the key the remote address is looked up by.
2. :meth:`CommGroup.make_ctx` must therefore be called by all ranks, with the
   same window names in the same order.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from tilelang.ascend.language import comm_sugar

from . import _ffi_api

__all__ = ["CommError", "CommGroup", "RegisteredBuffer"]


class CommError(RuntimeError):
    """The control plane (communicator, registration, channels) failed."""

    def __init__(self, message: str, *, rank: int = -1):
        super().__init__(message)
        self.rank = rank


@dataclass(frozen=True)
class RegisteredBuffer:
    """A device memory range registered on the communicator.

    ``tensor`` is kept alive by the :class:`CommGroup` that registered it:
    HCCL 9.3.0-beta.1 has no deregistration, so the memory must outlive the
    communicator.
    """

    tensor: torch.Tensor
    tag: str
    addr: int
    nbytes: int


class CommGroup:
    """HCCL communicator plus registered memory and AIV channels.

    Create it with :meth:`from_process_group`; the constructor takes the native
    handle returned by ``tl.ascend.comm.create``.

    ``channels_per_peer`` is the number of channels acquired per peer; it must
    be what the kernels' ``T.team_scope(..., channels_per_peer=...)`` reads.
    ``device`` is the NPU the communicator lives on (the current one when
    omitted); :meth:`empty`, :meth:`zeros` and :meth:`make_ctx` allocate there.
    """

    def __init__(
        self,
        handle: int,
        rank: int,
        world_size: int,
        *,
        channels_per_peer: int = 1,
        max_peers: int = 8,
        device: str | torch.device = "npu",
    ):
        if channels_per_peer < 1:
            raise ValueError(f"channels_per_peer must be >= 1, got {channels_per_peer}")
        if max_peers < world_size:
            raise ValueError(f"max_peers must be >= world_size={world_size}, got {max_peers}")
        self.device = torch.device(device)
        if self.device.type != "npu":
            raise ValueError(f"CommGroup device must be an NPU, got {self.device}")
        if self.device.index is None:
            self.device = torch.device("npu", torch.npu.current_device())
        self._handle = int(handle)
        self._rank = int(rank)
        self._world_size = int(world_size)
        self._channels_per_peer = int(channels_per_peer)
        self._max_peers = int(max_peers)
        self._registered: list[RegisteredBuffer] = []
        self._by_tag: dict[str, RegisteredBuffer] = {}
        self._by_ptr: dict[tuple[int, int], RegisteredBuffer] = {}
        self._channels: dict[int, list[int]] = {}

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @classmethod
    def from_process_group(cls, pg=None, *, channels_per_peer: int = 1, max_peers: int = 8) -> CommGroup:
        """Build the group that spans ``pg`` (default: the world).

        ``pg`` is only used to exchange the HCCL root infos and for barriers;
        it may be any torch.distributed backend (``gloo`` is enough). The
        current NPU must already be set (``torch.npu.set_device``): the HCCL
        communicator is created on it.
        """
        import torch.distributed as dist

        if not torch.npu.is_available():
            raise CommError("CommGroup needs an Ascend NPU (torch_npu)")
        if not _ffi_api.available():
            raise CommError(f"CommGroup needs the HCCL library: {_ffi_api.library_info()}")
        if not dist.is_available():
            raise CommError("CommGroup needs torch.distributed (control plane)")
        if not dist.is_initialized():
            dist.init_process_group("gloo")
        rank, world_size = dist.get_rank(pg), dist.get_world_size(pg)
        try:
            root = bytes(_ffi_api.root_info())
        except RuntimeError as error:
            raise CommError(
                f"HcclGetRootInfo failed on rank {rank}; is the current NPU set "
                f"(torch.npu.set_device({os.environ.get('LOCAL_RANK', '<local rank>')}))? cause: {error}",
                rank=rank,
            ) from error
        root_infos: list[object] = [None] * world_size
        dist.all_gather_object(root_infos, root, group=pg)
        return cls(
            _ffi_api.create(rank, world_size, root_infos),
            rank,
            world_size,
            channels_per_peer=channels_per_peer,
            max_peers=max_peers,
        )

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def peers(self) -> list[int]:
        return [peer for peer in range(self._world_size) if peer != self._rank]

    @property
    def channels_per_peer(self) -> int:
        return self._channels_per_peer

    @property
    def max_peers(self) -> int:
        return self._max_peers

    @property
    def tags(self) -> list[str]:
        """Registered tags, in registration order."""
        return [reg.tag for reg in self._registered]

    def ctx_numel(self, windows) -> int:
        """Words of the ``ctx`` tensor for these window names."""
        return self.ctx_layout(windows)["numel"]

    def ctx_layout(self, windows) -> dict:
        """The :func:`tilelang.ascend.language.ctx_layout` of :meth:`make_ctx`."""
        return comm_sugar.ctx_layout(max_peers=self._max_peers, channels_per_peer=self._channels_per_peer, windows=windows)

    # ------------------------------------------------------------------
    # Memory
    # ------------------------------------------------------------------
    def register(self, tensor: torch.Tensor, *, tag: str | None = None) -> RegisteredBuffer:
        """Register ``tensor``'s device memory so peers can read and write it.

        Idempotent per memory range. ``tag`` defaults to ``m<count>``, so
        ranks that allocate the same buffers in the same order agree on it
        automatically; pass it explicitly when they do not.
        """
        if not isinstance(tensor, torch.Tensor) or not tensor.is_npu:
            raise TypeError(f"CommGroup.register expects a torch_npu tensor, got {type(tensor).__name__}")
        if tensor.device.index != self.device.index:
            raise ValueError(f"CommGroup.register: tensor lives on {tensor.device}, the communicator on {self.device}")
        if tensor.nbytes == 0:
            raise ValueError(f"CommGroup.register({tag or ''}): empty memory range")
        key = (tensor.data_ptr(), tensor.nbytes)
        cached = self._by_ptr.get(key)
        if cached is not None:
            if tag is not None and tag != cached.tag:
                raise ValueError(f"memory already registered as `{cached.tag}`, not `{tag}`")
            return cached
        if tag is None:
            tag = f"m{len(self._registered)}"
        if tag in self._by_tag:
            raise ValueError(f"tag `{tag}` is already registered")
        _ffi_api.register_mem(self._handle, tag, tensor.data_ptr(), tensor.nbytes)
        registered = RegisteredBuffer(tensor, tag, tensor.data_ptr(), tensor.nbytes)
        self._registered.append(registered)
        self._by_tag[tag] = registered
        self._by_ptr[key] = registered
        return registered

    def empty(self, shape: Sequence[int], dtype, *, tag: str | None = None) -> RegisteredBuffer:
        """Allocate an uninitialised registered NPU tensor of ``shape``/``dtype``."""
        return self.register(self._alloc(shape, dtype, zero=False), tag=tag)

    def zeros(self, shape: Sequence[int], dtype, *, tag: str | None = None) -> RegisteredBuffer:
        """Allocate a zero-filled registered NPU tensor of ``shape``/``dtype``."""
        return self.register(self._alloc(shape, dtype, zero=True), tag=tag)

    def _alloc(self, shape: Sequence[int], dtype, *, zero: bool) -> torch.Tensor:
        tensor = torch.empty(tuple(shape), dtype=dtype, device=self.device)
        return tensor.zero_() if zero else tensor

    # ------------------------------------------------------------------
    # Channels and remote addresses
    # ------------------------------------------------------------------
    def acquire_channels(self, peer: int) -> list[int]:
        """The ``channels_per_peer`` AIV channel handles to ``peer`` (acquired on
        use).

        The channels exchange the memories registered so far, so every rank
        must have registered its buffers before the first call. Channels
        cannot be released individually; they live until :meth:`close`.
        """
        if peer == self._rank or not 0 <= peer < self._world_size:
            raise ValueError(f"peer must be a rank other than {self._rank} in [0, {self._world_size})")
        if peer not in self._channels:
            self._channels[peer] = [int(h) for h in _ffi_api.acquire_channels(self._handle, peer, self._channels_per_peer, self.tags)]
        return list(self._channels[peer])

    def remote_addr(self, peer: int, tag: str) -> int:
        """Device address of ``peer``'s memory registered under ``tag``."""
        return int(_ffi_api.remote_addrs(self._handle, self.acquire_channels(peer)[0], [tag])[0])

    # ------------------------------------------------------------------
    # ctx
    # ------------------------------------------------------------------
    def make_ctx(self, windows: Mapping[str, RegisteredBuffer], *, device: str | torch.device | None = None) -> torch.Tensor:
        """Build the int64 ``ctx`` tensor the kernels take as ``ctx``.

        Acquires the channels to every peer (collective: call it on all ranks
        once every buffer is registered) and fills the layout of
        :func:`tilelang.ascend.language.ctx_layout` for the same ``windows``:
        the name of each symmetric window maps to this rank's registered copy,
        whose tag is the key to the peers' copies.

        The words ``[0, RESERVED)`` of ``ctx`` are left zero: they are reserved.
        """
        layout = self.ctx_layout(windows)
        words = np.zeros(layout["numel"], dtype=np.uint64)
        channel_base, remote_base = layout["channel_base"], layout["remote_base"]
        per_peer = self._channels_per_peer
        n_windows = len(windows)
        for peer in self.peers:
            for index, handle in enumerate(self.acquire_channels(peer)):
                words[channel_base + peer * per_peer + index] = np.uint64(handle)
            for name, index in layout["windows"].items():
                words[remote_base + peer * n_windows + index] = np.uint64(self.remote_addr(peer, windows[name].tag))
        return torch.from_numpy(words.view(np.int64)).to(self.device if device is None else device)

    # ------------------------------------------------------------------
    # Control plane
    # ------------------------------------------------------------------
    def barrier(self) -> None:
        """Control-plane barrier across the group (not an NPU operation)."""
        import torch.distributed as dist

        torch.npu.synchronize()
        if dist.is_initialized():
            dist.barrier()

    def close(self) -> None:
        """Destroy the communicator; releases channels and registrations."""
        if self._handle != 0:
            _ffi_api.destroy(self._handle)
            self._handle = 0
            self._channels.clear()
            self._registered.clear()
            self._by_tag.clear()
            self._by_ptr.clear()

    def __enter__(self) -> CommGroup:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
