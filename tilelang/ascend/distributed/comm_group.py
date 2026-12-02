"""Host-side management for ``T.comm`` kernels: :class:`CommGroup`.

A :class:`CommGroup` owns, per process, one HCCL communicator, the device
memories registered on it and the AIV channels to every peer. It is control
plane only: everything here runs once between kernel launches, never inside
the launch path. The device side only sees the results, packed into the int64
``Ctx`` tensor that :meth:`CommGroup.make_ctx` builds (layout:
:func:`tilelang.ascend.language.comm.ctx_layout`).

Typical use (two ranks started with ``torchrun --nproc_per_node=2``)::

    torch.distributed.init_process_group("gloo")          # control plane only
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = CommGroup.from_process_group()
    out = group.zeros((M, N), dtype=torch.bfloat16, tag="out")   # registered
    flags = group.zeros((64,), dtype=torch.int64, tag="flags")
    ctx = group.make_ctx({"out": out, "flags": flags})    # channels + Ctx
    kernel(a, out, flags, ctx, seq)                       # plain T.Tensor args
    group.check_status(ctx)

Two rules keep the peers' views consistent:

1. Every buffer a peer reads or writes must be registered on **every** rank
   before the channels are acquired, and a buffer must carry the same tag on
   every rank: the tag is the key the remote address is looked up by.
2. :meth:`CommGroup.make_ctx` must therefore be called by all ranks, in the
   same order of tags.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from tilelang.ascend.language import comm
from tilelang.ascend.language.comm import OP_NAMES, REMOTE_KINDS

from . import _ffi_api

__all__ = ["CommError", "CommGroup", "RegisteredBuffer"]


class CommError(RuntimeError):
    """A ``T.comm`` kernel failed on the device, or the control plane did."""

    def __init__(self, message: str, *, code: int = 0, where: int = 0, rank: int = -1):
        super().__init__(message)
        self.code = code
        self.where = where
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


def _code_name(code: int) -> str:
    names = {
        comm.ERR_OP_FAILED: "ERR_OP_FAILED",
        comm.ERR_DRAIN_TIMEOUT: "ERR_DRAIN_TIMEOUT",
        comm.ERR_DRAIN_FAILED: "ERR_DRAIN_FAILED",
        comm.ERR_WAIT_TIMEOUT: "ERR_WAIT_TIMEOUT",
        comm.ERR_BAD_CTX: "ERR_BAD_CTX",
        comm.ERR_CHANNEL_LOCK: "ERR_CHANNEL_LOCK",
    }
    return names.get(code, f"code {code}")


class CommGroup:
    """HCCL communicator plus registered memory and AIV channels for ``T.comm``.

    Create it with :meth:`from_process_group`; the constructor takes the
    native handle returned by ``tl.ascend.comm.create``.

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
        device: str | torch.device = "npu",
    ):
        if channels_per_peer < 1:
            raise ValueError(f"channels_per_peer must be >= 1, got {channels_per_peer}")
        self.device = torch.device(device)
        if self.device.type != "npu":
            raise ValueError(f"CommGroup device must be an NPU, got {self.device}")
        if self.device.index is None:
            self.device = torch.device("npu", torch.npu.current_device())
        self._handle = int(handle)
        self._rank = int(rank)
        self._world_size = int(world_size)
        self._channels_per_peer = int(channels_per_peer)
        self._registered: list[RegisteredBuffer] = []
        self._by_tag: dict[str, RegisteredBuffer] = {}
        self._by_ptr: dict[tuple[int, int], RegisteredBuffer] = {}
        self._channels: dict[int, list[int]] = {}

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @classmethod
    def from_process_group(cls, pg=None, *, channels_per_peer: int = 1) -> CommGroup:
        """Build the group that spans ``pg`` (default: the world).

        ``pg`` is only used to exchange the HCCL root infos and for barriers;
        it may be any torch.distributed backend (``gloo`` is enough). The
        current NPU must already be set (``torch.npu.set_device``): the HCCL
        communicator is created on it.

        Parameters
        ----------
        pg : torch.distributed.ProcessGroup, optional
            Process group; the world group when omitted.
        channels_per_peer : int
            AIV channels acquired per peer. Must match
            ``T.comm.configure(channels_per_peer=...)`` used by the kernels.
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
        root_infos: list[Any] = [None] * world_size
        dist.all_gather_object(root_infos, root, group=pg)
        return cls(_ffi_api.create(rank, world_size, root_infos), rank, world_size, channels_per_peer=channels_per_peer)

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
    def tags(self) -> list[str]:
        """Registered tags, in registration order."""
        return [reg.tag for reg in self._registered]

    def describe(self) -> str:
        """Native state (loaded library, registrations, channels) for logs."""
        return str(_ffi_api.describe(self._handle))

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
    def acquire_channels(self, peer: int, num: int | None = None) -> list[int]:
        """AIV channel handles to ``peer`` (acquired on first use).

        The channels exchange the memories registered so far, so every rank
        must have registered its buffers before the first call. Channels
        cannot be released individually; they live until :meth:`close`.
        """
        if peer == self._rank or not 0 <= peer < self._world_size:
            raise ValueError(f"peer must be a rank other than {self._rank} in [0, {self._world_size})")
        if peer not in self._channels:
            count = self._channels_per_peer if num is None else int(num)
            self._channels[peer] = [int(h) for h in _ffi_api.acquire_channels(self._handle, peer, count, self.tags)]
        return list(self._channels[peer])

    def describe_links(self, peer: int) -> list[str]:
        """Links the rank graph knows from this rank to ``peer`` (for logs)."""
        return [str(item) for item in _ffi_api.links(self._handle, peer)]

    def remote_addr(self, peer: int, tag: str, *, ch: int = 0) -> int:
        """Device address of the peer's memory registered under ``tag``."""
        handles = self.acquire_channels(peer)
        if not 0 <= ch < len(handles):
            raise ValueError(f"channel index {ch} out of range for {len(handles)} channel(s)")
        return int(_ffi_api.remote_addrs(self._handle, handles[ch], [tag])[0])

    def remote_tags(self, peer: int, *, ch: int = 0) -> list[str]:
        """What the peer exchanged on the channel, as ``tag@0xaddr`` strings."""
        handles = self.acquire_channels(peer)
        return [str(item) for item in _ffi_api.remote_tags(self._handle, handles[ch])]

    # ------------------------------------------------------------------
    # Ctx
    # ------------------------------------------------------------------
    def make_ctx(
        self,
        remotes: Mapping[str, RegisteredBuffer | None],
        *,
        flags_local: torch.Tensor | RegisteredBuffer | None = None,
        flag_count: int = 0,
        slot_count: int = 0,
        device: str | torch.device | None = None,
    ) -> torch.Tensor:
        """Build the int64 ``Ctx`` tensor the kernels take as ``ctx``.

        Acquires the channels to every peer (collective: call it on all ranks
        once every buffer is registered) and fills the layout of
        :func:`tilelang.ascend.language.comm.ctx_layout`.

        Parameters
        ----------
        remotes : mapping of kind to the local buffer of that kind
            Kinds are ``"out"``, ``"slot"`` and ``"flags"``; the entry gives
            the tag each peer's base address is looked up by. Omit or pass
            ``None`` for kinds the kernels do not use.
        flags_local : local flag region, optional
            Stored as ``ctx[CTX_FLAGS_LOCAL]`` for ``T.comm.local_flags``.
        flag_count, slot_count : int
            Region sizes stored in ``ctx[CTX_SIZES]`` (low and high 32 bits).
        device : optional
            Where the Ctx lives; defaults to the group's NPU.
        """
        layout = comm.ctx_layout()
        kinds = len(REMOTE_KINDS)
        if layout["max_peers"] < self._world_size:
            raise CommError(
                f"Ctx reserves {layout['max_peers']} peer row(s) but the group has {self._world_size} ranks; "
                "call T.comm.configure(max_peers=...) before defining the kernels"
            )
        if layout["channels_per_peer"] != self._channels_per_peer:
            raise CommError(
                f"CommGroup has channels_per_peer={self._channels_per_peer} but the kernels were built for {layout['channels_per_peer']}"
            )
        unknown = set(remotes) - set(REMOTE_KINDS)
        if unknown:
            raise ValueError(f"unknown remote kinds {sorted(unknown)}; expected subsets of {sorted(REMOTE_KINDS)}")

        words = np.zeros(layout["numel"], dtype=np.uint64)
        words[layout["magic_abi"]] = np.uint64(layout["magic_abi_value"])
        words[layout["rank"]] = np.uint64(self._rank)
        words[layout["world_size"]] = np.uint64(self._world_size)
        if flags_local is not None:
            local = flags_local.tensor if isinstance(flags_local, RegisteredBuffer) else flags_local
            words[layout["flags_local"]] = np.uint64(local.data_ptr())
        words[layout["sizes"]] = np.uint64((int(slot_count) & 0xFFFFFFFF) << 32 | (int(flag_count) & 0xFFFFFFFF))
        channel_base, remote_base = layout["channel_base"], layout["remote_base"]
        per_peer = self._channels_per_peer
        for peer in self.peers:
            for index, handle in enumerate(self.acquire_channels(peer)):
                words[channel_base + peer * per_peer + index] = np.uint64(handle)
            for kind, buffer in remotes.items():
                if buffer is None:
                    continue
                words[remote_base + peer * kinds + REMOTE_KINDS[kind]] = np.uint64(self.remote_addr(peer, buffer.tag))
        return torch.from_numpy(words.view(np.int64)).to(self.device if device is None else device)

    def check_status(self, ctx: torch.Tensor) -> None:
        """Wait for the current stream, then raise :class:`CommError` if a
        ``T.comm`` call recorded an error in ``ctx``. The status is cleared."""
        torch.npu.synchronize()
        layout = comm.ctx_layout()
        status, where = [int(v) for v in ctx[layout["status"] : layout["status"] + 2].cpu().tolist()]
        if status == 0:
            return
        ctx[layout["status"]] = 0
        ctx[layout["status_where"]] = 0
        op = OP_NAMES.get(where >> 16, f"op {where >> 16}")
        raise CommError(
            f"rank {self._rank}: T.comm.{op} failed with {_code_name(status)} (detail {where & 0xFFFF})",
            code=status,
            where=where,
            rank=self._rank,
        )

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
