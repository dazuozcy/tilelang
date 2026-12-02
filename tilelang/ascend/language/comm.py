"""Ascend CommRW (AIV direct-drive) communication primitives: ``T.comm.*``.

These wrap the CANN CommRW device API (``asc::asccomm``, UB_CTP) for
rank-to-rank one-sided reads/writes issued directly from AIV cores. They must
not be used inside ``T.SimdVF()``: that region executes on the vector pipe and
cannot touch GM. The scheduler pins every ``T.comm`` call to the Vector core,
so they may be written directly in a ``T.Vector(vector=1)`` block, in a
plain ``T.Kernel`` body, or in a ``T.MixedKernel`` body (without a nested
``T.Vector()``).

Recommended shape for a kernel that mixes Cube work and communication (the
fused matmul + allreduce in ``examples/ascend/distributed``): put the whole
block body in ``T.MixedKernel(blocks, sids=1) as (bx, sid)`` and call
``T.comm`` directly in it. The scheduler runs ``T.gemm`` and the L1 copies on
the block's AIC, the copies through UB and the SIMD vector code on its single
AIV, and the ``T.comm`` calls as Scalar-pipe tasks on that AIV in program
order; the AIC/AIV hand-offs (Fixpipe store, then a comm read of the stored
region) are inserted automatically from the regions.

Flags and buffers: :func:`wait_flag` and :func:`notify` address words, not
the data they guard. When a flag says "you may overwrite / I have read"
region ``R``, pass ``data=R`` so the scheduler orders the op after (wait) or
before (notify) the other pipes' users of ``R``; without it the flag op is
free-floating and can be moved across the very copies it synchronises.

Channels and AIVs: a channel moves one AIV's work at a time. The wrappers
take the channel's cross-AI-Core lock around every call, so sharing a channel
between AIVs is safe but serialises them; for bandwidth give each issuing AIV
its own channel (``channels_per_peer`` equal to the number of issuing AIVs,
``ch=<aiv id>``). A ``T.Vector(vector=2)`` block runs its body on both AIVs
of the block with the same ``block_idx``: a ``T.comm`` call there must either
be guarded by the sub-block id (``if sid == 0:``) or use a channel index that
depends on ``sid``; the frontend rejects anything in between because it would
post the same transfer twice on one channel. ``T.Vector(vector=1)``, a plain
``T.Kernel`` body and a ``T.MixedKernel`` body all issue from one AIV.

The rank context ``ctx`` is a 1-D ``int64`` GM tensor filled by the host (see
``tilelang.ascend.distributed``, :data:`CTX_*`). It carries the channel
handles, the peers' remote base addresses and the device-written status words.

Local buffers are passed as TileLang buffers (or slices) and are lowered
through ``T.access_ptr``, which is how the scheduler learns which regions a
call reads or writes. Remote addresses are plain ``uint64`` expressions built
with :func:`remote`.

On the TIR level each call is a ``tl.ascend_comm_<name>`` op. The auto-scheduler
sees it as a Scalar-pipe task pinned to Vector with dependencies taken from
its regions; ``AscendLowerComm`` turns it into a ``tl_commrw::<name>`` extern
call after scheduling.
"""

from __future__ import annotations

from tvm import DataType, tirx
from tvm.script.ir_builder import IRBuilder
from tvm.tirx import Buffer, BufferLoad, BufferRegion

from tilelang.ascend.language.allocate import alloc_shared
from tilelang.language.builtin import access_ptr
from tilelang.language.frame import get_let_value, has_let_value
from tilelang.language.utils import get_buffer_region_from_load

# TIR op prefix of the primitives; AscendLowerComm maps tl.ascend_comm_<name>
# to the wrapper tl_commrw::<name> in src/tl_templates/ascend/commrw.h.
_OP_PREFIX = "tl.ascend_comm_"

# asccomm::init needs a 32-byte aligned UB workspace of at least 512 bytes.
SCRATCH_BYTES = 512

# Default spin budget for T.comm.wait_flag, in AIV cycles (a few seconds at
# ~1.8 GHz). Bounded so a lost notification surfaces as an error, not a hang.
DEFAULT_TIMEOUT_CYCLES = 1 << 32

# ---------------------------------------------------------------------------
# Ctx layout (int64 element indices). The host builds Ctx from these and the
# device reads through the same constants, so they must stay in sync.
# ---------------------------------------------------------------------------
CTX_MAGIC_ABI = 0  # CTX_MAGIC_ABI_INDEX word: low 32 bits magic, high 32 bits layout version
CTX_MAGIC = 0x544C434D  # "TLCM"
CTX_ABI_VERSION = 1
CTX_RANK = 1
CTX_WORLD_SIZE = 2
CTX_STATUS = 3  # device-written: 0 ok, else an error code
CTX_STATUS_WHERE = 4  # device-written: op id << 16 | detail
CTX_FLAGS_LOCAL = 5  # local flag region base (GM address)
CTX_SIZES = 6  # flag_count in low 32 bits, slot_count in high 32 bits
CTX_CHANNEL_BASE = 8  # channel[peer * channels_per_peer + idx]
# remote bases follow the channel table: CTX_REMOTE_BASE + peer * 3 + kind
REMOTE_KINDS = {"out": 0, "slot": 1, "flags": 2}

# Ctx geometry. Max peers bounds the fixed-size channel table; it only has to
# cover the largest world size the host will build Ctx for.
_MAX_PEERS = 8
_CHANNELS_PER_PEER = 1


def configure(*, max_peers: int | None = None, channels_per_peer: int | None = None) -> None:
    """Set the Ctx geometry used by :func:`channel` and :func:`remote`.

    Must match the geometry the host used to build ``ctx``. Call it before the
    kernel definition; the values are baked into the kernel as constants.

    Parameters
    ----------
    max_peers : int
        Number of peers the Ctx channel table reserves rows for (>= world size).
    channels_per_peer : int
        Number of channel handles stored per peer (>= 1). A channel keeps
        its queue state in GM without atomic updates, so one AIV must own it
        at a time: give every AIV block that issues ``T.comm`` calls its own
        channel (``channels_per_peer=blocks``, ``ch=block_id``).
    """
    global _MAX_PEERS, _CHANNELS_PER_PEER
    if max_peers is not None:
        if int(max_peers) < 1:
            raise ValueError(f"max_peers must be >= 1, got {max_peers}")
        _MAX_PEERS = int(max_peers)
    if channels_per_peer is not None:
        if int(channels_per_peer) < 1:
            raise ValueError(f"channels_per_peer must be >= 1, got {channels_per_peer}")
        _CHANNELS_PER_PEER = int(channels_per_peer)


def magic_abi() -> int:
    """Value the host stores in ``ctx[0]`` and every wrapper checks on the device."""
    return (CTX_ABI_VERSION << 32) | CTX_MAGIC


def ctx_layout() -> dict:
    """Current Ctx geometry: field offsets and sizes, in int64 elements."""
    remote_base = CTX_CHANNEL_BASE + _MAX_PEERS * _CHANNELS_PER_PEER
    return {
        "magic_abi": CTX_MAGIC_ABI,
        "magic_abi_value": magic_abi(),
        "abi_version": CTX_ABI_VERSION,
        "rank": CTX_RANK,
        "world_size": CTX_WORLD_SIZE,
        "status": CTX_STATUS,
        "status_where": CTX_STATUS_WHERE,
        "flags_local": CTX_FLAGS_LOCAL,
        "sizes": CTX_SIZES,
        "channel_base": CTX_CHANNEL_BASE,
        "channels_per_peer": _CHANNELS_PER_PEER,
        "max_peers": _MAX_PEERS,
        "remote_base": remote_base,
        "remote_kinds": dict(REMOTE_KINDS),
        "numel": remote_base + _MAX_PEERS * len(REMOTE_KINDS),
    }


# Device error codes, mirroring commrw.h.
ERR_OP_FAILED = 1
ERR_DRAIN_TIMEOUT = 2
ERR_DRAIN_FAILED = 3
ERR_WAIT_TIMEOUT = 4
ERR_BAD_CTX = 5  # ctx[0] is not magic_abi(): the kernel was built for another Ctx layout
ERR_CHANNEL_LOCK = 6  # the channel's cross-AI-Core lock could not be taken or released

# Operation ids the device packs into the high half of ctx[CTX_STATUS_WHERE];
# the host decodes them for error messages.
OP_WRITE_NBI = 1
OP_READ_NBI = 2
OP_NOTIFY = 3
OP_WRITE_NOTIFY_NBI = 4
OP_COMMIT = 5
OP_DRAIN = 6
OP_WAIT_FLAG = 7
OP_NAMES = {
    OP_WRITE_NBI: "write_nbi",
    OP_READ_NBI: "read_nbi",
    OP_NOTIFY: "notify",
    OP_WRITE_NOTIFY_NBI: "write_notify_nbi",
    OP_COMMIT: "commit",
    OP_DRAIN: "drain",
    OP_WAIT_FLAG: "wait_flag",
}


# ---------------------------------------------------------------------------
# Argument helpers
# ---------------------------------------------------------------------------
def _resolve(region):
    """Follow the eager builder's let-binding to the underlying buffer object."""
    if isinstance(region, tirx.Var) and has_let_value(region):
        return get_let_value(region)
    return region


def _itemsize(dtype) -> int:
    bits = DataType(dtype).bits
    if bits % 8 != 0 or bits == 0:
        raise ValueError(f"T.comm only supports byte-aligned buffers, got dtype {dtype}")
    return bits // 8


def _region_bytes(region) -> tirx.PrimExpr:
    """Byte size of the buffer region a call transfers."""
    region = _resolve(region)
    if isinstance(region, BufferRegion):
        extents, dtype = [r.extent for r in region.region], region.buffer.dtype
    elif isinstance(region, Buffer):
        extents, dtype = list(region.shape), region.dtype
    elif isinstance(region, BufferLoad):
        buffer_region = get_buffer_region_from_load(region)
        if buffer_region is None:
            raise TypeError(f"T.comm cannot infer the size of this slice; pass bytes= explicitly (indices={region.indices}).")
        extents, dtype = [r.extent for r in buffer_region.region], region.buffer.dtype
    else:
        raise TypeError(f"T.comm expects a Buffer, BufferRegion or BufferLoad, got {type(region).__name__}.")
    nbytes = tirx.IntImm("int64", _itemsize(dtype))
    for extent in extents:
        nbytes = nbytes * tirx.Cast("int64", extent)
    return nbytes


def _u64(value) -> tirx.PrimExpr:
    if isinstance(value, int):
        return tirx.IntImm("uint64", value)
    return tirx.Cast("uint64", value)


def _i32(value) -> tirx.PrimExpr:
    if isinstance(value, int):
        return tirx.IntImm("int32", value)
    return tirx.Cast("int32", value)


def _i64(value) -> tirx.PrimExpr:
    if isinstance(value, int):
        return tirx.IntImm("int64", value)
    return tirx.Cast("int64", value)


def _check_ctx(ctx) -> Buffer:
    ctx = _resolve(ctx)
    if not isinstance(ctx, Buffer) or str(ctx.dtype) != "int64" or len(ctx.shape) != 1:
        raise TypeError(f"ctx must be a 1-D int64 Buffer, got {ctx}")
    return ctx


def _transfer_bytes(region, bytes_override) -> tirx.PrimExpr:
    nbytes = _region_bytes(region) if bytes_override is None else _u64(bytes_override)
    return _u64(nbytes)


def _call(name: str, *args, ret_dtype: str = "void") -> tirx.Call:
    """Emit one ``tl.ascend_comm_<name>`` op; AscendLowerComm picks the wrapper."""
    return tirx.call_intrin(ret_dtype, tirx.op.Op.get(_OP_PREFIX + name), *args)


# One asccomm scratch per enclosing scope. Keyed by the innermost T.Vector
# frame, or by the eager builder when the call is written outside any T.Vector
# block (T.Kernel / T.MixedKernel bodies): UB is core-private and the wrappers
# re-init the scratch on every call, so sharing only serializes the calls,
# which the scheduler already does through the scratch's rw dependency.
_scratch_cache: list[tuple[object, Buffer]] = []


def _is_vector_frame(frame) -> bool:
    from tilelang.ascend.language.frame import VectorFrame

    return isinstance(frame, VectorFrame)


def _scratch_scope():
    from tilelang.language.eager.builder import Builder

    if IRBuilder.is_in_scope():
        for frame in reversed(IRBuilder.current().frames):
            if _is_vector_frame(frame):
                return frame
    return Builder.current()


def _scope_is_current(scope) -> bool:
    from tilelang.language.eager.builder import Builder

    if scope is None:
        return False
    if _is_vector_frame(scope):
        return IRBuilder.is_in_scope() and any(scope.same_as(f) for f in IRBuilder.current().frames)
    return Builder.current() is scope


def _scratch() -> tirx.PrimExpr:
    scope = _scratch_scope()
    if scope is not None:
        for cached_scope, buffer in _scratch_cache:
            if buffer is not None and _same_scope(cached_scope, scope):
                return access_ptr(buffer, "rw")
    buffer = alloc_shared((SCRATCH_BYTES,), "uint8")
    if scope is not None:
        _scratch_cache[:] = [(s, b) for s, b in _scratch_cache if _scope_is_current(s)]
        _scratch_cache.append((scope, buffer))
    return access_ptr(buffer, "rw")


def _same_scope(cached_scope, scope) -> bool:
    if _is_vector_frame(cached_scope) != _is_vector_frame(scope):
        return False
    if _is_vector_frame(scope):
        return cached_scope.same_as(scope)
    return cached_scope is scope


# Regions posted on a channel since its last drain, as (channel key, regions)
# in trace order. Keyed by the eager builder running the trace, so a kernel
# that never drains cannot leak into the next one.
_in_flight: list[tuple[object, list]] = []


def _channel_key(ctx: Buffer, peer, ch) -> tuple:
    peer_key = peer if isinstance(peer, int) else str(_i64(peer))
    ch_key = ch if isinstance(ch, int) else str(_i64(ch))
    return (ctx.data, peer_key, ch_key)


def _live_in_flight(builder) -> list:
    """In-flight table of ``builder``, dropping the one of any finished trace."""
    if not _in_flight or _in_flight[0][0] is not builder:
        _in_flight[:] = [(builder, [])]
    return _in_flight[0][1]


def _record_in_flight(ctx: Buffer, peer, ch: int, region) -> None:
    """A write reads ``region`` and a read fills it until the channel drains."""
    from tilelang.language.eager.builder import Builder

    builder = Builder.current()
    if builder is None:
        return
    key = _channel_key(_check_ctx(ctx), peer, ch)
    for entry in _live_in_flight(builder):
        if entry[0] == key:
            entry[1].append(region)
            return
    _in_flight[0][1].append((key, [region]))


def _take_in_flight(ctx: Buffer, peer, ch: int) -> list:
    """In-flight regions of the channel; forgets them (the drain covers them)."""
    from tilelang.language.eager.builder import Builder

    key = _channel_key(_check_ctx(ctx), peer, ch)
    regions = []
    for entry in _live_in_flight(Builder.current()):
        if entry[0] == key:
            regions = entry[1]
    _in_flight[0][1][:] = [entry for entry in _in_flight[0][1] if entry[0] != key]
    return regions


def _ctx_ptr(ctx):
    return access_ptr(_check_ctx(ctx), "rw")


# ---------------------------------------------------------------------------
# Ctx accessors (expressions)
# ---------------------------------------------------------------------------
def _channel_index(idx) -> tirx.PrimExpr:
    """Per-peer channel index as an int64 expression; a constant is range-checked."""
    if isinstance(idx, int):
        if not 0 <= idx < _CHANNELS_PER_PEER:
            raise ValueError(f"channel idx must be an int in [0, {_CHANNELS_PER_PEER}), got {idx!r}")
        return tirx.IntImm("int64", idx)
    return tirx.Cast("int64", idx)


def channel(ctx, peer, idx=0) -> tirx.PrimExpr:
    """Channel handle to ``peer`` (``uint64`` expression).

    Parameters
    ----------
    ctx : Buffer
        The int64 Ctx tensor.
    peer : int or PrimExpr
        Peer rank id.
    idx : int or PrimExpr
        Index into the per-peer channel list, e.g. the block id when every
        AIV owns one channel (0 for a single channel per peer).
    """
    _check_ctx(ctx)
    return tirx.Cast("uint64", ctx[CTX_CHANNEL_BASE + _i64(peer) * _CHANNELS_PER_PEER + _channel_index(idx)])


def remote(ctx, peer, kind: str, offset=0) -> tirx.PrimExpr:
    """Remote address ``base[peer][kind] + offset`` as a ``uint64`` expression.

    Parameters
    ----------
    kind : str
        Which remote region: ``"out"``, ``"slot"`` or ``"flags"``.
    offset : int or PrimExpr
        Byte offset into the remote region.
    """
    _check_ctx(ctx)
    if kind not in REMOTE_KINDS:
        raise ValueError(f"kind must be one of {sorted(REMOTE_KINDS)}, got {kind!r}")
    base = ctx_layout()["remote_base"]
    slot = base + _i64(peer) * len(REMOTE_KINDS) + REMOTE_KINDS[kind]
    return tirx.Cast("uint64", ctx[slot]) + _u64(offset)


def local_flags(ctx, index) -> tirx.PrimExpr:
    """Local flag address ``ctx.flags_local + index`` as a ``uint64`` expression."""
    _check_ctx(ctx)
    return tirx.Cast("uint64", ctx[CTX_FLAGS_LOCAL]) + _u64(_i64(index) * 8)


# ---------------------------------------------------------------------------
# Communication primitives
# ---------------------------------------------------------------------------
def write_nbi(ctx, peer, dst_remote, src, *, commit: bool = True, bytes=None, ch: int = 0):
    """Non-blocking write: copy local GM ``src`` to remote address ``dst_remote``.

    The data must not be modified until the transfer is covered by a later
    :func:`drain` on the same channel.

    Parameters
    ----------
    dst_remote : PrimExpr
        Remote address, from :func:`remote`.
    src : Buffer or slice
        Local GM source region (must be registered with the comm on the host).
    commit : bool
        Ring the doorbell right away. With ``commit=False`` the task waits for
        an explicit :func:`commit`.
    bytes : int, optional
        Transfer size; defaults to the full size of ``src``.
    ch : int or PrimExpr
        Per-peer channel index, see :func:`channel`.
    """
    _record_in_flight(_check_ctx(ctx), peer, ch, _resolve(src))
    return _call(
        "write_nbi",
        channel(ctx, peer, ch),
        _u64(dst_remote),
        access_ptr(src, "r"),
        _transfer_bytes(src, bytes),
        _i32(int(commit)),
        _ctx_ptr(ctx),
        _scratch(),
    )


def read_nbi(ctx, peer, dst, src_remote, *, commit: bool = True, bytes=None, ch: int = 0):
    """Non-blocking read: copy remote address ``src_remote`` into local GM ``dst``.

    ``dst`` is only valid after a later :func:`drain` on the same channel.

    Parameters
    ----------
    dst : Buffer or slice
        Local GM destination region (must be registered with the comm on the host).
    src_remote : PrimExpr
        Remote address, from :func:`remote`.
    """
    _record_in_flight(_check_ctx(ctx), peer, ch, _resolve(dst))
    return _call(
        "read_nbi",
        channel(ctx, peer, ch),
        access_ptr(dst, "w"),
        _u64(src_remote),
        _transfer_bytes(dst, bytes),
        _i32(int(commit)),
        _ctx_ptr(ctx),
        _scratch(),
    )


def notify(ctx, peer, dst_remote, value, *, ch: int = 0, data=None):
    """Post a 64-bit ``value`` to the remote flag word at ``dst_remote``.

    Parameters
    ----------
    data : Buffer, slice or sequence of them, optional
        Local region(s) that must be out of use before the peer acts on the
        flag (typically what the peer is allowed to overwrite next). Pass
        them so the scheduler posts the notification after their last user.
    """
    return _call(
        "notify",
        channel(ctx, peer, ch),
        _u64(dst_remote),
        _u64(value),
        _ctx_ptr(ctx),
        _scratch(),
        *[access_ptr(region, "rw") for region in _data_regions(data)],
    )


def write_notify_nbi(ctx, peer, dst_remote, src, flag_remote, value, *, bytes=None, ch: int = 0):
    """Write ``src`` to ``dst_remote`` and post ``value`` to ``flag_remote`` in one task.

    ``flag_remote`` must lie in the same remote registered memory as
    ``dst_remote``. The notification becomes visible only after the data has
    landed, so the peer can act on the flag without a separate fence.

    Parameters
    ----------
    src : Buffer or slice
        Local GM source region.
    flag_remote : PrimExpr
        Remote address of the 64-bit flag word.
    value : int or PrimExpr
        Flag value, typically a sequence number the peer waits for.
    """
    _record_in_flight(_check_ctx(ctx), peer, ch, _resolve(src))
    return _call(
        "write_notify_nbi",
        channel(ctx, peer, ch),
        _u64(dst_remote),
        access_ptr(src, "r"),
        _transfer_bytes(src, bytes),
        _u64(flag_remote),
        _u64(value),
        _ctx_ptr(ctx),
        _scratch(),
    )


def commit(ctx, peer, *, ch: int = 0):
    """Ring the doorbell so tasks posted with ``commit=False`` start executing."""
    return _call("commit", channel(ctx, peer, ch), _ctx_ptr(ctx), _scratch())


def drain(ctx, peer, *, ch: int = 0):
    """Block until every CQE-producing task posted on the channel completed.

    The communication engine reads a :func:`write_nbi`/:func:`write_notify_nbi`
    source and fills a :func:`read_nbi` destination asynchronously, so those
    regions are not reusable before the drain. The DSL records, per channel,
    every region posted since the previous drain and passes them to this call
    as read-write regions: the scheduler then keeps each region live up to the
    drain and orders later users after it. Tracking follows trace order, so a
    drain must be traced after the transfers it covers.

    With the auto-scheduler off (``TL_ENABLE_AUTO_SCHEDULE=False``) the
    ordering is the kernel author's responsibility.
    """
    regions = _take_in_flight(_check_ctx(ctx), peer, ch)
    return _call(
        "drain",
        channel(ctx, peer, ch),
        _ctx_ptr(ctx),
        _scratch(),
        *[access_ptr(region, "rw") for region in regions],
    )


def _data_regions(data) -> list:
    """Scheduler-only read-write regions for a ``data=`` argument."""
    if data is None:
        return []
    return list(data) if isinstance(data, (list, tuple)) else [data]


def wait_flag(ctx, flags, index, expected, *, timeout_cycles: int = DEFAULT_TIMEOUT_CYCLES, data=None):
    """Spin until ``flags[index] >= expected``.

    The comparison is ``>=`` so monotonically increasing sequence numbers can
    be used as flags. On timeout the call returns with ``ctx.status`` set to
    :data:`ERR_WAIT_TIMEOUT` instead of hanging.

    Parameters
    ----------
    flags : Buffer
        Local GM flag region (must be registered with the comm on the host).
    index : int or PrimExpr
        Flag slot to poll.
    expected : int or PrimExpr
        Sequence number to wait for.
    timeout_cycles : int
        Spin budget in AIV cycles; 0 waits forever.
    data : Buffer, slice or sequence of them, optional
        Local GM region(s) the peer's transfer filled before it posted the
        flag. Pass them so the scheduler orders every later reader after the
        wait: the flag word and the data are different buffers, so without
        this the wait and the readers look independent to it.

    Notes
    -----
    The wait takes the scope's comm scratch as a scheduler-only region, like
    every other ``T.comm`` call, so the scheduler keeps it in program order
    between them: without it the wait would float past its neighbours, and a
    marker placed right before it would measure the wait plus whatever the
    scheduler moved in front of it.
    """
    return _call(
        "wait_flag",
        access_ptr(_resolve(flags), "r"),
        _i32(index),
        _i64(expected),
        _u64(int(timeout_cycles)),
        _ctx_ptr(ctx),
        _scratch(),
        *[access_ptr(region, "rw") for region in _data_regions(data)],
    )


__all__ = [
    "CTX_ABI_VERSION",
    "CTX_CHANNEL_BASE",
    "CTX_FLAGS_LOCAL",
    "CTX_MAGIC",
    "CTX_MAGIC_ABI",
    "CTX_RANK",
    "CTX_SIZES",
    "CTX_STATUS",
    "CTX_STATUS_WHERE",
    "CTX_WORLD_SIZE",
    "DEFAULT_TIMEOUT_CYCLES",
    "ERR_DRAIN_FAILED",
    "ERR_BAD_CTX",
    "ERR_CHANNEL_LOCK",
    "ERR_DRAIN_TIMEOUT",
    "ERR_OP_FAILED",
    "ERR_WAIT_TIMEOUT",
    "OP_NAMES",
    "OP_COMMIT",
    "OP_DRAIN",
    "OP_NOTIFY",
    "OP_READ_NBI",
    "OP_WAIT_FLAG",
    "OP_WRITE_NBI",
    "OP_WRITE_NOTIFY_NBI",
    "REMOTE_KINDS",
    "SCRATCH_BYTES",
    "channel",
    "commit",
    "configure",
    "ctx_layout",
    "drain",
    "local_flags",
    "magic_abi",
    "notify",
    "read_nbi",
    "remote",
    "wait_flag",
    "write_nbi",
    "write_notify_nbi",
]
