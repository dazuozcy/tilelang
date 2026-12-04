"""Rank layer of the communication DSL: ``T.team_scope`` and the flat ``T.put`` family.

The communication DSL has three layers (after the "DSL API 设计" sheet of
``communication_panorama.svg``):

=============  =======================================================  =====================================
layer          what it is                                               where
=============  =======================================================  =====================================
Rank layer     intent addressed by *peer* and *symmetric window*:       this file (``T.put``, ``T.get`` ...)
(front end)    ``T.put(peer, "slot", off, src)`` inside ``with          one ``tl.ascend_team_*`` node per call
               T.team_scope(...)``; like ``T.copy`` it only emits one
               node and leaves the primitive selection to a pass
Channel layer  one function per CommRW interface, explicit addresses     ``tilelang.ascend.language.comm``
(narrow waist)                                                       (``T.comm.*``)
instantiation  ``tl_commrw::write<commit, cfg, protocol>`` ->          ``src/tl_templates/ascend/commrw.h``
               ``asc::asccomm<protocol>::write_nbi<commit, ..., cfg>``
=============  =======================================================  =====================================

Following the ``T.copy`` pattern, ``T.put`` and the other calls below emit one
``tl.ascend_team_<name>`` node each; ``AscendExpandTeamOps`` (run before the
scheduler) turns every node into the narrow-waist primitives, and makes the
compile-time decisions of the design there:

- ``commit``: a transfer is queued (``commit=False``) and one doorbell is rung
  at the end of the enclosing loop iteration, by ``T.flush``, or before the
  next ``T.wait`` / ``T.drain`` on the channel, whichever comes first;
- ``lock`` / ``unlock``: only inserted when the program -> channel mapping
  shares a channel between programs (``channels=`` of :func:`team_scope`);
- addresses: the channel handles and remote bases of the declared peers are
  resolved once at the scope entry; the calls then only add offsets.

Typical shape (the fused matmul + allreduce)::

    with T.MixedKernel(blocks, sids=1) as (bx, sid):
        with T.team_scope(ctx, program=bx, peers=peers,
                          windows={"slot": Slot, "out": Stage, "flags": Flags}):
            T.put_with_notify(p, "slot", off, Partial[bx, 0, :, :], flag_index, seq)
            T.wait(flag_index, seq, data=Slot[p, bx, 0, :, :])
            T.put(p, "out", off, Stage[rank, bx, 0, :, :])
            T.drain(p)

The ``with`` block only tells the calls which team (ctx, program, windows) to
address; it emits the CommRW object (``T.comm.init`` on a UB workspace) and
the entry-time address bindings, and nothing else.
"""

from __future__ import annotations

from tvm import tirx
from tvm.script.ir_builder import IRBuilder
from tvm.script.ir_builder import tirx as _tirx

import tilelang.ascend.language.comm as narrow
from tilelang.language.builtin import access_ptr

__all__ = [
    "CHANNEL_BASE",
    "RESERVED",
    "TeamScope",
    "atomic_add",
    "atomic_cas",
    "ctx_layout",
    "drain",
    "flush",
    "get",
    "put",
    "put_reduce",
    "put_with_notify",
    "signal",
    "team_scope",
    "wait",
]

# Ctx words [0, RESERVED) are the host's / device status words.
RESERVED = 8
# First channel-handle word of the per-peer channel table.
CHANNEL_BASE = RESERVED


def ctx_layout(*, max_peers: int, channels_per_peer: int, windows) -> dict:
    """The int64 Ctx layout :func:`team_scope` reads, for the host that builds it.

    ``ctx[CHANNEL_BASE + peer * channels_per_peer + channel]`` is the handle of
    ``channel`` (``program * stride + c``) to ``peer``; the remote window bases
    follow the table: ``ctx[remote_base + peer * n_windows + window]`` is the
    address of ``peer``'s copy of the window, in the order of ``windows``.
    """
    names = list(windows)
    remote_base = CHANNEL_BASE + int(max_peers) * int(channels_per_peer)
    return {
        "channel_base": CHANNEL_BASE,
        "channels_per_peer": int(channels_per_peer),
        "remote_base": remote_base,
        "windows": {name: index for index, name in enumerate(names)},
        "numel": remote_base + int(max_peers) * len(names),
    }


def _static_numel(buffer) -> int | None:
    """The number of elements of ``buffer`` when its shape is known at trace time."""
    try:
        shape = [int(extent) for extent in buffer.shape]
    except (TypeError, ValueError):
        return None
    numel = 1
    for extent in shape:
        numel *= extent
    return numel


def _data_regions(data) -> list:
    """``data=`` accepts one buffer / slice or a sequence of them."""
    if data is None:
        return []
    return list(data) if isinstance(data, (list, tuple)) else [data]


def _peer_int(peer):
    """The peer as a Python int when it is known at trace time, else ``None``."""
    return peer if isinstance(peer, int) else None


def _u64(value) -> tirx.PrimExpr:
    return narrow._u64(value)


class TeamScope:
    """One ``with T.team_scope(...)`` block: this program's view of the team."""

    def __init__(
        self,
        ctx,
        *,
        program,
        peers=(),
        windows=None,
        stride: int = 1,
        flags: str = "flags",
        channels: int | None = None,
        channels_per_peer: int | None = None,
        max_peers: int | None = None,
        protocol: str = "ub_ctp",
    ):
        if windows is None or not windows:
            raise ValueError("T.team_scope needs windows={name: tensor}")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        if flags not in windows:
            raise ValueError(f"the flags window {flags!r} is not among the windows {sorted(windows)}")
        if channels is not None and channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}")
        self._program_int = _peer_int(program)
        if channels_per_peer is None:
            # The channel table must hold this program's channels.
            if self._program_int is None:
                raise ValueError("pass channels_per_peer when program is not a Python int")
            channels_per_peer = (self._program_int + 1) * stride
        if channels is not None and channels > channels_per_peer:
            raise ValueError(f"channels={channels} exceeds channels_per_peer={channels_per_peer}")

        self.ctx = narrow._resolve(ctx)
        self.program = program
        self.peers = list(peers)
        self.windows = dict(windows)
        self.stride = int(stride)
        self.flags = flags
        self.channels = channels
        self.channels_per_peer = int(channels_per_peer)
        # The host builds ctx for max_peers ranks. Derive it from the length of
        # ctx when it is known, so the kernel cannot read another layout than
        # the host filled (an explicit max_peers is checked against the length).
        numel = _static_numel(self.ctx)
        words_per_peer = self.channels_per_peer + len(self.windows)
        if max_peers is None:
            if numel is None:
                raise ValueError("pass max_peers when the length of ctx is not a Python int")
            if numel < RESERVED + words_per_peer or (numel - RESERVED) % words_per_peer:
                raise ValueError(
                    f"ctx holds {numel} words, which is not RESERVED + peers * (channels_per_peer + windows) "
                    f"= {RESERVED} + peers * {words_per_peer} for channels_per_peer={self.channels_per_peer}, "
                    f"windows={sorted(self.windows)}"
                )
            max_peers = (numel - RESERVED) // words_per_peer
        layout = ctx_layout(max_peers=max_peers, channels_per_peer=channels_per_peer, windows=windows)
        if numel is not None and layout["numel"] != numel:
            raise ValueError(
                f"ctx holds {numel} words but its layout needs {layout['numel']}: max_peers={max_peers}, "
                f"channels_per_peer={self.channels_per_peer}, windows={sorted(self.windows)}"
            )
        self.max_peers = int(max_peers)
        self._layout = layout
        self._protocol = narrow.PROTOCOLS[protocol]
        # A channel driven by several programs needs the cross-AI-Core lock;
        # with one channel per program (the default) no lock is emitted.
        self._shared = channels is not None
        self._handles: dict[tuple[int, int], tirx.PrimExpr] = {}
        self._bases: dict[tuple[int, str], tirx.PrimExpr] = {}

    # ------------------------------------------------------------------
    # Entry: the CommRW object and the addresses resolved once
    # ------------------------------------------------------------------
    def __enter__(self) -> TeamScope:
        # The CommRW workspace is reserved with the scope, at compile time.
        self.comm = narrow.init(narrow.workspace())
        for peer in self.peers:
            if _peer_int(peer) is None:
                continue  # resolved per call
            for window in self.windows:
                self._bases[(peer, window)] = self._bind(f"remote_{window}_{peer}", self.ctx[self._remote_slot(peer, window)])
            for c in range(self.stride):
                self._handles[(peer, c)] = self._bind(f"channel_{peer}_{c}", self.ctx[self._channel_slot(peer, c)])
        _scopes.append(self)
        return self

    def __exit__(self, *exc) -> None:
        if _scopes and _scopes[-1] is self:
            _scopes.pop()
        else:
            _scopes.remove(self)

    @staticmethod
    def _bind(name: str, value):
        var = _tirx.bind(value)
        IRBuilder.name(name, var)
        return var

    # ------------------------------------------------------------------
    # Addressing
    # ------------------------------------------------------------------
    def _channel_index(self, c: int):
        """The program's ``c``-th channel: ``program * stride + c``, or
        ``program % channels`` when the programs share ``channels`` channels."""
        self._check_channel(c)
        if self.channels is None:
            return self.program * self.stride + c
        return self.program % self.channels

    def _channel_slot(self, peer, c: int):
        return CHANNEL_BASE + narrow._i64(peer) * self.channels_per_peer + narrow._i64(self._channel_index(c))

    def _check_channel(self, c: int) -> None:
        if c >= self.stride:
            raise ValueError(f"channel c={c} is out of range: T.team_scope(stride={self.stride}) gives channels 0..{self.stride - 1}")

    def _check_peer(self, peer, window: str) -> None:
        if _peer_int(peer) is not None and peer not in self.peers:
            raise KeyError(f"peer {peer} was not declared to T.team_scope(peers=...); declared: {self.peers}")
        if window not in self.windows:
            raise ValueError(f"unknown window {window!r}; declared: {sorted(self.windows)}")

    def _remote_slot(self, peer, window: str):
        return self._layout["remote_base"] + narrow._i64(peer) * len(self.windows) + self._layout["windows"][window]

    def channel(self, peer, c: int = 0) -> tirx.PrimExpr:
        """The ``uint64`` handle of this program's channel ``c`` to ``peer``."""
        self._check_peer(peer, self.flags)
        if (peer, c) in self._handles:
            return _u64(self._handles[(peer, c)])
        return _u64(self.ctx[self._channel_slot(peer, c)])

    def remote(self, peer, window: str, byte_offset=0) -> tirx.PrimExpr:
        """Remote address of ``byte_offset`` in ``peer``'s copy of ``window``."""
        self._check_peer(peer, window)
        if (peer, window) in self._bases:
            return _u64(self._bases[(peer, window)]) + _u64(byte_offset)
        return _u64(self.ctx[self._remote_slot(peer, window)]) + _u64(byte_offset)

    def local(self, window: str):
        """This rank's tensor of ``window`` (the symmetric buffer's local side)."""
        if window not in self.windows:
            raise ValueError(f"unknown window {window!r}; declared: {sorted(self.windows)}")
        return self.windows[window]

    # ------------------------------------------------------------------
    # Node emission
    # ------------------------------------------------------------------
    def _emit(self, kind: str, *args, regions=(), inflight: int = -1, tags: tuple[str, str] = ("", "")):
        """One ``tl.ascend_team_<kind>(<wrapper arguments>, <regions>)`` node.

        The wrapper arguments are those of the narrow-waist op the node becomes
        (``comm`` first); ``regions`` are extra scheduler dependencies,
        ``inflight`` indexes the argument whose region stays in flight until
        the channel drains, and ``tags`` are the template arguments of the
        queued and the committed form (``("", "")`` when there is none).
        """
        tag, tag_commit = tags
        ann = {
            "tl.team.tag": tirx.StringImm(tag),
            "tl.team.tag_commit": tirx.StringImm(tag_commit),
            "tl.team.protocol": tirx.StringImm(self._protocol),
            "tl.team.nargs": tirx.IntImm("int32", len(args)),
            "tl.team.inflight": tirx.IntImm("int32", inflight),
            "tl.team.shared": tirx.IntImm("int32", int(self._shared)),
        }
        return tirx.call_intrin(
            "void",
            tirx.op.Op.get("tl.ascend_team_" + kind),
            *args,
            *[access_ptr(narrow._resolve(region), "rw") for region in _data_regions(regions)],
            annotations=ann,
        )

    def _tags(self, cfg, elem: str | None = None, reduce_op: str | None = None):
        """Template arguments of the queued (``commit=false``) and the
        committed form of a transfer."""
        parts = [p for p in (elem, reduce_op) if p is not None]
        cfg_tag = narrow._check_cfg(cfg)
        head = "".join(f"{p}, " for p in parts)
        return (
            f"{head}false, {cfg_tag}, {self._protocol}",
            f"{head}true, {cfg_tag}, {self._protocol}",
        )

    def put(self, peer, window: str, byte_offset, src, *, c: int = 0, cfg=narrow.DEFAULT_CFG):
        """Write local GM ``src`` to ``byte_offset`` in ``peer``'s ``window``."""
        return self._emit(
            "put",
            self.comm.var,
            self.channel(peer, c),
            self.remote(peer, window, byte_offset),
            access_ptr(narrow._resolve(src), "r"),
            narrow._transfer_bytes(narrow._resolve(src), None),
            inflight=3,
            tags=self._tags(cfg),
        )

    def get(self, peer, window: str, byte_offset, dst, *, c: int = 0, cfg=narrow.DEFAULT_CFG):
        """Read ``byte_offset`` of ``peer``'s ``window`` into local GM ``dst``
        (valid after the next :func:`drain` of the channel)."""
        dst = narrow._resolve(dst)
        return self._emit(
            "get",
            self.comm.var,
            self.channel(peer, c),
            access_ptr(dst, "w"),
            self.remote(peer, window, byte_offset),
            narrow._transfer_bytes(dst, None),
            inflight=2,
            tags=self._tags(cfg),
        )

    def put_with_notify(self, peer, window: str, byte_offset, src, flag_index, value, *, c: int = 0, cfg=narrow.DEFAULT_CFG):
        """Write ``src`` to ``peer``'s ``window`` and post ``value`` to the
        peer's flag word ``flag_index`` in one task (the tile-level ``ready``
        handshake)."""
        return self._emit(
            "put_with_notify",
            self.comm.var,
            self.channel(peer, c),
            self.remote(peer, window, byte_offset),
            access_ptr(narrow._resolve(src), "r"),
            narrow._transfer_bytes(narrow._resolve(src), None),
            self.remote(peer, self.flags, flag_index * 8),
            _u64(value),
            inflight=3,
            tags=self._tags(cfg),
        )

    def put_reduce(self, peer, window: str, byte_offset, src, op: str = "sum", *, c: int = 0, cfg=narrow.DEFAULT_CFG):
        """Reduce-write ``src`` into ``peer``'s ``window`` (``op``: sum / max / min)."""
        if op not in narrow.REDUCE_OPS:
            raise ValueError(f"op must be one of {sorted(narrow.REDUCE_OPS)}, got {op!r}")
        src = narrow._resolve(src)
        return self._emit(
            "put_reduce",
            self.comm.var,
            self.channel(peer, c),
            self.remote(peer, window, byte_offset),
            access_ptr(src, "r"),
            narrow._transfer_bytes(src, None) // narrow._itemsize(src.buffer.dtype),
            inflight=3,
            tags=self._tags(cfg, reduce_op=narrow.REDUCE_OPS[op]),
        )

    def atomic_add(self, peer, window: str, byte_offset, fetch, value, *, c: int = 0, cfg=narrow.DEFAULT_CFG):
        """Remote ``+= value`` at ``peer``'s ``window``; the old value lands in
        the local word ``fetch``."""
        fetch = narrow._resolve(fetch)
        elem = narrow._elem_type(str(fetch.buffer.dtype), "atomic_add")
        return self._emit(
            "atomic_add",
            self.comm.var,
            self.channel(peer, c),
            self.remote(peer, window, byte_offset),
            access_ptr(fetch, "w"),
            value,
            inflight=3,
            tags=self._tags(cfg, elem),
        )

    def atomic_cas(self, peer, window: str, byte_offset, fetch, compare, swap, *, c: int = 0, cfg=narrow.DEFAULT_CFG):
        """Remote compare-and-swap at ``peer``'s ``window``; the old value lands
        in ``fetch``."""
        fetch = narrow._resolve(fetch)
        elem = narrow._elem_type(str(fetch.buffer.dtype), "atomic_cas")
        return self._emit(
            "atomic_cas",
            self.comm.var,
            self.channel(peer, c),
            self.remote(peer, window, byte_offset),
            access_ptr(fetch, "w"),
            compare,
            swap,
            inflight=3,
            tags=self._tags(cfg, elem),
        )

    def signal(self, peer, flag_index, value, *, c: int = 0, data=None):
        """Post ``value`` to ``peer``'s flag word ``flag_index``.

        ``data`` names the local region(s) the peer may touch once it sees the
        flag, so they are not reused before the signal.
        """
        return self._emit(
            "signal",
            self.comm.var,
            self.channel(peer, c),
            self.remote(peer, self.flags, flag_index * 8),
            _u64(value),
            regions=data,
            tags=self._tags(narrow.INLINE_CFG, "uint64_t"),
        )

    def wait(self, flag_index, expected, *, data=None, timeout_cycles: int = narrow.DEFAULT_TIMEOUT_CYCLES, window: str | None = None):
        """Spin until this rank's flag word ``flag_index`` is ``>= expected``.

        ``data`` names the local region(s) the peer filled before it posted
        the flag, so every later reader is ordered after the wait.
        """
        return self._emit(
            "wait",
            self.comm.var,
            access_ptr(narrow._resolve(self.local(window or self.flags)), "r"),
            narrow._i64(flag_index),
            narrow._i64(expected),
            _u64(timeout_cycles),
            regions=data,
        )

    def flush(self, peer, *, c: int = 0):
        """Ring the doorbell: the transfers queued to ``peer`` start."""
        return self._emit("flush", self.comm.var, self.channel(peer, c))

    def drain(self, peer, *, c: int = 0):
        """Wait until the transfers posted to the channel completed; the
        regions they read or filled are reusable afterwards."""
        return self._emit("drain", self.comm.var, self.channel(peer, c))


# Scopes whose ``with T.team_scope(...)`` block is being traced, innermost last.
_scopes: list[TeamScope] = []


def team_scope(ctx, **kwargs) -> TeamScope:
    """Open the Rank layer for a block: ``with T.team_scope(...) as team:``.

    Parameters
    ----------
    ctx : Buffer
        The int64 tensor holding the channel handles and the peers' remote
        window bases the host resolved (see :func:`ctx_layout`).
    program : int or PrimExpr
        This program's id. It drives channels ``program * stride + c`` to
        every peer, or ``program % channels`` when ``channels`` is given.
    peers : sequence of int
        The peers the program talks to. Their channel handles and remote
        bases are loaded once, here at the entry.
    windows : mapping of str to Buffer
        The symmetric windows by name; the value is this rank's tensor.
    stride : int
        Channels this program owns per peer (``c`` in the calls selects one).
    flags : str
        The window holding the 64-bit flag words.
    channels : int, optional
        The programs share this many channels per peer instead of one each;
        the compiler then locks a channel around the transfers queued to it.
    channels_per_peer : int
        Channel words per peer in ``ctx`` (default: what this program needs).
    max_peers : int, optional
        Largest world size the host builds ``ctx`` for. Derived from the
        length of ``ctx`` when it is not given; an explicit value must agree
        with that length.
    protocol : {"ub_ctp", "urce"}
        The CommRW protocol of every call.
    """
    return TeamScope(ctx, **kwargs)


def _current() -> TeamScope:
    """The scope of the innermost ``with T.team_scope(...)`` being traced."""
    if not _scopes:
        raise RuntimeError("T.put / T.get / ... must be traced inside a `with T.team_scope(...)` block")
    return _scopes[-1]


def put(peer, window: str, byte_offset, src, *, c: int = 0, cfg=narrow.DEFAULT_CFG):
    """Write local GM ``src`` to ``byte_offset`` in ``peer``'s ``window``."""
    return _current().put(peer, window, byte_offset, src, c=c, cfg=cfg)


def get(peer, window: str, byte_offset, dst, *, c: int = 0, cfg=narrow.DEFAULT_CFG):
    """Read ``byte_offset`` of ``peer``'s ``window`` into local GM ``dst``."""
    return _current().get(peer, window, byte_offset, dst, c=c, cfg=cfg)


def put_with_notify(peer, window: str, byte_offset, src, flag_index, value, *, c: int = 0, cfg=narrow.DEFAULT_CFG):
    """Write ``src`` to ``peer``'s ``window`` and post ``value`` to the peer's
    flag word ``flag_index`` in one task."""
    return _current().put_with_notify(peer, window, byte_offset, src, flag_index, value, c=c, cfg=cfg)


def put_reduce(peer, window: str, byte_offset, src, op: str = "sum", *, c: int = 0, cfg=narrow.DEFAULT_CFG):
    """Reduce-write ``src`` into ``peer``'s ``window`` (``op``: sum / max / min)."""
    return _current().put_reduce(peer, window, byte_offset, src, op, c=c, cfg=cfg)


def atomic_add(peer, window: str, byte_offset, fetch, value, *, c: int = 0, cfg=narrow.DEFAULT_CFG):
    """Remote ``+= value`` at ``peer``'s ``window``; the old value lands in ``fetch``."""
    return _current().atomic_add(peer, window, byte_offset, fetch, value, c=c, cfg=cfg)


def atomic_cas(peer, window: str, byte_offset, fetch, compare, swap, *, c: int = 0, cfg=narrow.DEFAULT_CFG):
    """Remote compare-and-swap at ``peer``'s ``window``; the old value lands in ``fetch``."""
    return _current().atomic_cas(peer, window, byte_offset, fetch, compare, swap, c=c, cfg=cfg)


def signal(peer, flag_index, value, *, c: int = 0, data=None):
    """Post ``value`` to ``peer``'s flag word ``flag_index``."""
    return _current().signal(peer, flag_index, value, c=c, data=data)


def wait(flag_index, expected, *, data=None, timeout_cycles: int = narrow.DEFAULT_TIMEOUT_CYCLES, window: str | None = None):
    """Spin until this rank's flag word ``flag_index`` is ``>= expected``."""
    return _current().wait(flag_index, expected, data=data, timeout_cycles=timeout_cycles, window=window)


def flush(peer, *, c: int = 0):
    """Ring the doorbell: the transfers queued to ``peer`` start."""
    return _current().flush(peer, c=c)


def drain(peer, *, c: int = 0):
    """Wait until the transfers posted to the channel completed."""
    return _current().drain(peer, c=c)
