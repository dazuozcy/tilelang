"""The CommRW narrow waist, exposed as ``T.comm``.

The communication DSL has three layers (``design-comm-sugar.md``, after the
"DSL API 设计" sheet of ``communication_panorama.svg``):

=============  =========================================================  =====================================
layer          what it is                                                 where
=============  =========================================================  =====================================
Rank layer     intent addressed by *peer* and *symmetric window*; a        ``tilelang.ascend.language.comm_sugar``
(front end)     compile-time selector over this module                    (``T.team``)
Channel layer  one function per CommRW interface, explicit addresses;     this file (``T.comm``)
(narrow waist) every call is one template instantiation of the CANN
               wrapper in ``src/tl_templates/ascend/commrw.h``
instantiation  ``tl_commrw::write<commit, cfg, protocol>`` ->
               ``asc::asccomm<protocol>::write_nbi<commit, PIPE_S, PIPE_MTE3, cfg>``
=============  =========================================================  =====================================

The narrow waist mirrors the 15 CommRW interfaces (``asc::asccomm``) one to
one and does not merge, split or wrap them: ``commit`` / ``cfg`` /
``protocol`` are compile-time template arguments, channels and remote
addresses are explicit ``uint64`` expressions, and ``lock`` / ``unlock`` /
``init`` are interfaces like the others. It therefore adds nothing to the
device code around a call; where a channel is shared and when to wait is
decided by the layer above it.

Typical shape::

    ws = T.comm.workspace()                 # 512 B of UB, allocated at trace time
    comm = T.comm.init(ws)                  # AIV entry: tl_commrw::init(ws), once
    chan = comm.channel(ctx[8 + peer])      # an explicit channel handle
    chan.write(remote_base + off, Partial[bx, 0, :, :], commit=False)
    chan.write_value(flag_remote, seq)      # or chan.commit() to ring the doorbell
    chan.drain()                            # the regions written are reusable again

Local data regions are passed as buffers or slices; the scheduler sees them
as dependencies (a write reads its source until the channel drains, a read
fills its destination), which is what orders the calls against the compute.
``T.comm.wait_flag`` is not a CommRW interface: it polls a local 64-bit flag
word that a peer wrote with ``write_value``.
"""

from __future__ import annotations

from tvm import DataType, tirx
from tvm.script.ir_builder import IRBuilder
from tvm.script.ir_builder import tirx as _tirx
from tvm.tirx import Buffer, BufferLoad, BufferRegion
from tvm.tirx.stmt_functor import post_order_visit

from tilelang.ascend.language.allocate import alloc_shared
from tilelang.language.builtin import access_ptr
from tilelang.language.frame import get_let_value, has_let_value
from tilelang.language.utils import get_buffer_region_from_load

__all__ = [
    "BATCH_WORKSPACE_BYTES",
    "DEFAULT_CFG",
    "INLINE_CFG",
    "PROTOCOLS",
    "REDUCE_OPS",
    "WORKSPACE_BYTES",
    "Batch",
    "Channel",
    "Comm",
    "init",
    "wait_flag",
    "workspace",
]

# TIR op prefix of the primitives; AscendLowerComm maps tl.ascend_comm_<name>
# to the wrapper tl_commrw::<name> in src/tl_templates/ascend/commrw.h.
_OP_PREFIX = "tl.ascend_comm_"

# UB the URMA back end needs: asccomm::init's workspace, and one batch handle's.
WORKSPACE_BYTES = 512
BATCH_WORKSPACE_BYTES = 256

# WQE control fields of a task: (odr, fence, se, cqe, inline_en), the CANN default.
DEFAULT_CFG = (5, 1, 0, 1, 0)
# write_value carries its value in the WQE, which CommRW requires inline data for.
INLINE_CFG = (5, 1, 0, 1, 1)

PROTOCOLS = {"ub_ctp": "asc::COMM_PROTOCOL_UB_CTP", "urce": "asc::COMM_PROTOCOL_URCE"}
REDUCE_OPS = {"max": "asc::asccomm_reduce_op::MAX", "min": "asc::asccomm_reduce_op::MIN", "sum": "asc::asccomm_reduce_op::SUM"}

# Element types of the value / atomic / reduce interfaces.
ELEM_TYPES = {
    "uint64": "uint64_t",
    "int64": "int64_t",
    "uint32": "uint32_t",
    "int32": "int32_t",
    "float16": "half",
    "bfloat16": "bfloat16_t",
    "float32": "float",
}

# Default spin budget for T.comm.wait_flag, in AIV cycles. Bounded so a lost
# notification ends the spin instead of hanging the kernel.
DEFAULT_TIMEOUT_CYCLES = 1 << 32

# ``MEGA_WAIT_TIMEOUT=0`` means "do not bound the wait" on either transport. The
# ubmem_direct wrappers require a finite budget, so zero resolves to a cycle
# count no correct run can reach (~88 years at 1.65 GHz) instead of to the
# device's "no bound" encoding, and both paths then behave identically.
EFFECTIVE_UNBOUNDED_TIMEOUT_CYCLES = 1 << 62


def resolve_wait_timeout(cycles) -> int:
    """Normalize a requested wait budget for the commrw and ubmem_direct paths.

    Zero, empty or ``None`` selects :data:`EFFECTIVE_UNBOUNDED_TIMEOUT_CYCLES`.
    A negative value is rejected: it would fail the device-side budget check on
    the first poll rather than wait.
    """
    # An explicit ``None``/empty test rather than ``cycles or 0``: inside a traced
    # ``T.prim_func`` the eager builder folds a truthiness test to a boolean node, so
    # ``x or 0`` would deliver ``True`` and every non-zero budget would collapse to 1.
    if isinstance(cycles, str):
        cycles = cycles.strip()
        value = int(cycles) if cycles else 0
    else:
        value = 0 if cycles is None else int(cycles)
    if value < 0:
        raise ValueError(f"wait timeout must not be negative, got {value}")
    return value if value else EFFECTIVE_UNBOUNDED_TIMEOUT_CYCLES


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


def _i64(value) -> tirx.PrimExpr:
    if isinstance(value, int):
        return tirx.IntImm("int64", value)
    return tirx.Cast("int64", value)


def _transfer_bytes(region, bytes_override) -> tirx.PrimExpr:
    nbytes = _region_bytes(region) if bytes_override is None else _u64(bytes_override)
    return _u64(nbytes)


def _check_protocol(protocol: str) -> str:
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {sorted(PROTOCOLS)}, got {protocol!r}")
    return PROTOCOLS[protocol]


def _check_cfg(cfg) -> str:
    """``tl_commrw::cfg<odr, fence, se, cqe, inline_en>`` for a WQE control tuple."""
    if len(cfg) != 5:
        raise ValueError(f"cfg must be (odr, fence, se, cqe, inline_en), got {cfg!r}")
    odr, fence, se, cqe, inline_en = cfg
    for name, flag in (("fence", fence), ("se", se), ("cqe", cqe), ("inline_en", inline_en)):
        if flag not in (0, 1):
            raise ValueError(f"cfg.{name} must be 0 or 1, got {flag!r}")
    if not 0 <= int(odr) <= 7:
        raise ValueError(f"cfg.odr must be in [0, 7], got {odr!r}")
    flags = ", ".join("true" if f else "false" for f in (fence, se, cqe, inline_en))
    return f"tl_commrw::cfg<{int(odr)}, {flags}>"


def _elem_type(dtype, where: str) -> str:
    name = str(dtype) if not isinstance(dtype, str) else dtype
    if name not in ELEM_TYPES:
        raise ValueError(f"{where} supports element types {sorted(ELEM_TYPES)}, got {name!r}")
    return ELEM_TYPES[name]


def _call(name: str, *args, regions=(), ret: bool = False, dtype: str | None = None) -> tirx.Call:
    """Emit one ``tl.ascend_comm_<name>`` op; AscendLowerComm picks the wrapper.

    ``args`` are the wrapper's arguments ending in its template tag. The op
    stores them as ``<wrapper arguments>, <regions>, <tag>``: ``regions`` are
    ``(buffer region, "r" | "w" | "rw")`` pairs that only tell the scheduler
    which local memory the call reads or fills, and AscendLowerComm drops them.

    ``ret=False`` (default) drops the CommRW return code: the op is a void
    statement. ``ret=True`` keeps it as a value the kernel may store (``bool``
    for ``wait_flag``, ``int32`` otherwise). ``dtype`` overrides both, e.g.
    ``"handle"`` for the ops that return an object.
    """
    if dtype is None:
        dtype = "bool" if ret and name == "wait_flag" else "int32" if ret else "void"
    regions = [access_ptr(_resolve(region), mode) for region, mode in regions]
    return tirx.call_intrin(dtype, tirx.op.Op.get(_OP_PREFIX + name), *args[:-1], *regions, args[-1])


def _bind(name: str, value):
    """Bind ``value`` to a named variable of the kernel, like ``auto name = value;``."""
    var = _tirx.bind(value)
    IRBuilder.name(name, var)
    return var


# ---------------------------------------------------------------------------
# Scheduler dependencies
# ---------------------------------------------------------------------------
# Regions posted on a channel since its last drain, as (channel key, regions)
# in trace order. Keyed by the eager builder running the trace, so a kernel
# that never drains cannot leak into the next one.
_in_flight: list[tuple[object, list]] = []


def _channel_key(channel: Channel):
    return (channel._comm.var.id_, _expr_key(channel.handle))


def _expr_key(expr):
    """Identity of a channel handle that survives variable renames."""
    if isinstance(expr, int):
        return expr
    while isinstance(expr, tirx.Var) and has_let_value(expr):
        expr = get_let_value(expr)
    if isinstance(expr, int):
        return expr
    if isinstance(expr, tirx.Var):
        return ("var", expr.id_)
    parts: list = []

    def visit(node):
        if isinstance(node, tirx.Var):
            parts.append(_expr_key(node))
        elif isinstance(node, tirx.IntImm):
            parts.append(int(node))
        else:
            parts.append(type(node).__name__)

    post_order_visit(expr, visit)
    return tuple(parts)


def _live_in_flight(builder) -> list:
    """In-flight table of ``builder``, dropping the one of any finished trace."""
    if not _in_flight or _in_flight[0][0] is not builder:
        _in_flight[:] = [(builder, [])]
    return _in_flight[0][1]


def _record_in_flight(channel: Channel, region) -> None:
    """A write reads ``region`` and a read fills it until the channel drains."""
    from tilelang.language.eager.builder import Builder

    builder = Builder.current()
    if builder is None:
        return
    key = _channel_key(channel)
    for entry in _live_in_flight(builder):
        if entry[0] == key:
            entry[1].append(region)
            return
    _in_flight[0][1].append((key, [region]))


def _take_in_flight(channel: Channel) -> list:
    """In-flight regions of the channel; forgets them (the drain covers them)."""
    from tilelang.language.eager.builder import Builder

    key = _channel_key(channel)
    regions = []
    for entry in _live_in_flight(Builder.current()):
        if entry[0] == key:
            regions = entry[1]
    _in_flight[0][1][:] = [entry for entry in _in_flight[0][1] if entry[0] != key]
    return regions


# ---------------------------------------------------------------------------
# Objects
# ---------------------------------------------------------------------------
class Channel:
    """A CommRW channel: an explicit ``uint64`` handle of a queue to one peer.

    Every method is one CommRW interface with its parameters, and lowers to one
    template instantiation of the CANN wrapper. ``dst`` / ``src`` remote
    addresses are ``uint64`` expressions; local regions are buffers or slices.
    """

    def __init__(self, comm: Comm, handle):
        self._comm = comm
        self.handle = _u64(handle)

    # -- queue ownership -------------------------------------------------------------------
    def lock(self, *, ret: bool = False):
        """Take the channel's cross-AI-Core lock: needed only when several AI
        cores drive this channel."""
        return self._comm._call("lock", self.handle, self._comm._protocol, ret=ret)

    def unlock(self, *, ret: bool = False):
        """Release the lock; this also publishes the queue indices."""
        return self._comm._call("unlock", self.handle, self._comm._protocol, ret=ret)

    # -- data movement ---------------------------------------------------------------------
    def write(self, dst, src, *, bytes=None, commit: bool = False, cfg=DEFAULT_CFG, ret: bool = False):
        """Non-blocking write of local GM ``src`` to remote address ``dst``.

        ``commit=False`` (default) queues the task for a later :func:`commit`.
        ``src`` must stay untouched until the channel drains.
        """
        src = _resolve(src)
        _record_in_flight(self, src)
        return self._comm._call(
            "write",
            self.handle,
            _u64(dst),
            access_ptr(src, "r"),
            _transfer_bytes(src, bytes),
            f"{_bool(commit)}, {_check_cfg(cfg)}, {self._comm._protocol}",
            regions=[(src, "r")],
            ret=ret,
        )

    def read(self, dst, src, *, bytes=None, commit: bool = False, cfg=DEFAULT_CFG, ret: bool = False):
        """Non-blocking read of remote address ``src`` into local GM ``dst``,
        valid once the channel drains."""
        dst = _resolve(dst)
        _record_in_flight(self, dst)
        return self._comm._call(
            "read",
            self.handle,
            access_ptr(dst, "w"),
            _u64(src),
            _transfer_bytes(dst, bytes),
            f"{_bool(commit)}, {_check_cfg(cfg)}, {self._comm._protocol}",
            regions=[(dst, "w")],
            ret=ret,
        )

    def write_value(self, dst, value, *, dtype="uint64", commit: bool = False, cfg=INLINE_CFG, ret: bool = False):
        """Write the scalar ``value`` (element type ``dtype``) to remote address ``dst``."""
        tag = f"{_elem_type(dtype, 'write_value')}, {_bool(commit)}, {_check_cfg(cfg)}, {self._comm._protocol}"
        return self._comm._call("write_value", self.handle, _u64(dst), value, tag, ret=ret)

    def write_with_notify(
        self,
        dst,
        src,
        notify_dst,
        notify_value,
        *,
        bytes=None,
        commit: bool = False,
        cfg=DEFAULT_CFG,
        ret: bool = False,
    ):
        """Write ``src`` to ``dst`` and post ``notify_value`` to ``notify_dst``
        in one task: the peer may act on the notification as soon as it sees it."""
        src = _resolve(src)
        _record_in_flight(self, src)
        return self._comm._call(
            "write_with_notify",
            self.handle,
            _u64(dst),
            access_ptr(src, "r"),
            _transfer_bytes(src, bytes),
            _u64(notify_dst),
            _u64(notify_value),
            f"{_bool(commit)}, {_check_cfg(cfg)}, {self._comm._protocol}",
            regions=[(src, "r")],
            ret=ret,
        )

    def write_reduce(self, dst, src, *, op="sum", bytes=None, commit: bool = False, cfg=DEFAULT_CFG, ret: bool = False):
        """Reduce-write ``src`` into remote ``dst`` (``op``: sum / max / min)."""
        if op not in REDUCE_OPS:
            raise ValueError(f"op must be one of {sorted(REDUCE_OPS)}, got {op!r}")
        src = _resolve(src)
        _record_in_flight(self, src)
        tag = f"{REDUCE_OPS[op]}, {_bool(commit)}, {_check_cfg(cfg)}, {self._comm._protocol}"
        return self._comm._call(
            "write_reduce",
            self.handle,
            _u64(dst),
            access_ptr(src, "r"),
            _u64(bytes) if bytes is not None else _transfer_bytes(src, None) // _itemsize(src.buffer.dtype),
            tag,
            regions=[(src, "r")],
            ret=ret,
        )

    def atomic_faa(self, dst, fetch, value, *, dtype=None, commit: bool = False, cfg=DEFAULT_CFG, ret: bool = False):
        """Remote fetch-and-add of ``value`` at ``dst``; the old value lands in
        the local word ``fetch`` (its dtype is the element type unless given)."""
        fetch = _resolve(fetch)
        elem = _elem_type(dtype or str(fetch.buffer.dtype), "atomic_faa")
        tag = f"{elem}, {_bool(commit)}, {_check_cfg(cfg)}, {self._comm._protocol}"
        return self._comm._call("atomic_faa", self.handle, _u64(dst), access_ptr(fetch, "w"), value, tag, regions=[(fetch, "w")], ret=ret)

    def atomic_cas(self, dst, fetch, compare, swap, *, dtype=None, commit: bool = False, cfg=DEFAULT_CFG, ret: bool = False):
        """Remote compare-and-swap at ``dst``; the old value lands in ``fetch``."""
        fetch = _resolve(fetch)
        elem = _elem_type(dtype or str(fetch.buffer.dtype), "atomic_cas")
        tag = f"{elem}, {_bool(commit)}, {_check_cfg(cfg)}, {self._comm._protocol}"
        return self._comm._call(
            "atomic_cas",
            self.handle,
            _u64(dst),
            access_ptr(fetch, "w"),
            compare,
            swap,
            tag,
            regions=[(fetch, "w")],
            ret=ret,
        )

    # -- submission and completion ---------------------------------------------------------
    def commit(self, *, ret: bool = False):
        """Ring the doorbell: the tasks queued with ``commit=False`` start."""
        return self._comm._call("commit", self.handle, self._comm._protocol, ret=ret)

    def drain(self, *, ret: bool = False):
        """Wait until the tasks posted to the channel completed; the regions
        they read or filled are reusable afterwards."""
        regions = [(region, "rw") for region in _take_in_flight(self)]
        return self._comm._call("drain", self.handle, self._comm._protocol, regions=regions, ret=ret)


class Batch:
    """A batch handle: one doorbell for tasks queued on it, see :meth:`Comm.make_batch_handle`."""

    def __init__(self, comm: Comm, var):
        self._comm = comm
        self.var = var

    def write(self, dst, src, *, bytes=None, cfg=DEFAULT_CFG, ret: bool = False):
        """Queue a write on the batch; it starts with :meth:`commit`."""
        src = _resolve(src)
        _record_in_flight(self._as_channel(), src)
        return self._comm._call(
            "write",
            self.var,
            _u64(dst),
            access_ptr(src, "r"),
            _transfer_bytes(src, bytes),
            f"{_check_cfg(cfg)}, {self._comm._protocol}",
            regions=[(src, "r")],
            ret=ret,
        )

    def read(self, dst, src, *, bytes=None, cfg=DEFAULT_CFG, ret: bool = False):
        """Queue a read on the batch; the data is valid once the batch drains."""
        dst = _resolve(dst)
        _record_in_flight(self._as_channel(), dst)
        return self._comm._call(
            "read",
            self.var,
            access_ptr(dst, "w"),
            _u64(src),
            _transfer_bytes(dst, bytes),
            f"{_check_cfg(cfg)}, {self._comm._protocol}",
            regions=[(dst, "w")],
            ret=ret,
        )

    def _as_channel(self) -> Channel:
        """A stand-in whose key groups the batch's in-flight regions."""
        channel = Channel.__new__(Channel)
        channel._comm = self._comm
        channel.handle = self.var
        return channel

    def commit(self, *, ret: bool = False):
        """Ring the doorbell of every task queued on the batch."""
        return self._comm._call("batch_commit", self.var, self._comm._protocol, ret=ret)

    def drain(self, *, ret: bool = False):
        """Wait until the batch's tasks completed."""
        regions = [(region, "rw") for region in _take_in_flight(self._as_channel())]
        return self._comm._call("drain", self.var, self._comm._protocol, regions=regions, ret=ret)


def _bool(value: bool) -> str:
    return "true" if value else "false"


class Comm:
    """The CommRW object, bound once to a UB workspace by :func:`init`."""

    def __init__(self, ws, protocol: str = "ub_ctp", name: str = "comm"):
        self._protocol = _check_protocol(protocol)
        self.protocol = protocol
        self._ws = _resolve(ws)
        self.var = _bind(name, _call("init", access_ptr(_resolve(ws), "rw"), self._protocol, dtype="handle"))

    def _call(self, name: str, *args, regions=(), **kwargs):
        # Calls on a channel are ordered by program order, not only by data
        # dependencies (a drain must not move above the writes it covers). The
        # scheduler sees every call as read-writing the comm object's
        # workspace, a dependency AscendLowerComm drops with the other regions.
        return _call(name, self.var, *args, regions=[(self._ws, "rw"), *regions], **kwargs)

    def wait_flag(self, flags, index, expected, **kwargs):
        """Local polling of a flag word, in program order with the channel
        calls; see :func:`wait_flag`."""
        return wait_flag(flags, index, expected, comm=self, **kwargs)

    def channel(self, handle) -> Channel:
        """A channel object for the explicit handle ``handle`` (``uint64``)."""
        return Channel(self, handle)

    def make_batch_handle(self, channel, ws, remote_addr=0, local_addr=0, name: str = "batch") -> Batch:
        """A batch handle on ``channel`` with the UB workspace ``ws``
        (:func:`workspace` of :data:`BATCH_WORKSPACE_BYTES`), for the remote
        registered memory that contains ``remote_addr``."""
        var = _bind(
            name,
            _call(
                "make_batch_handle",
                self.var,
                _u64(channel.handle if isinstance(channel, Channel) else channel),
                access_ptr(_resolve(ws), "rw"),
                _u64(remote_addr),
                _u64(local_addr),
                self._protocol,
                dtype="handle",
            ),
        )
        return Batch(self, var)

    def get_handle_ref(self, batch: Batch, channel_idx=0, remote_addr=0, name: str = "batch_ref") -> Batch:
        """Select logical channel ``channel_idx`` and the remote registered
        memory of ``remote_addr`` on ``batch``.

        For a batch made from a single channel handle (the only kind
        :meth:`make_batch_handle` builds) CommRW returns the handle itself, so
        the result aliases ``batch``; no call is emitted.
        """
        return batch

    def batch_commit(self, batch: Batch, *, ret: bool = False):
        """See :meth:`Batch.commit`."""
        return self._call("batch_commit", batch.var, self._protocol, ret=ret)


# ---------------------------------------------------------------------------
# Module-level entry points
# ---------------------------------------------------------------------------
def workspace(bytes: int = WORKSPACE_BYTES):
    """UB workspace for :func:`init`, allocated where the call is traced."""
    return alloc_shared((bytes,), "uint8")


def init(ws, protocol: str = "ub_ctp", name: str = "comm") -> Comm:
    """Bind the CommRW object to the UB workspace ``ws`` (:func:`workspace`).

    Write it once, at the AIV entry of the kernel: it lowers to the single
    ``tl_commrw::init(ws)`` every later call refers to.
    """
    return Comm(ws, protocol=protocol, name=name)


def wait_flag(
    flags,
    index,
    expected,
    *,
    comm: Comm | None = None,
    timeout_cycles: int = DEFAULT_TIMEOUT_CYCLES,
    data=None,
    ret: bool = False,
):
    """Spin until the local 64-bit flag word ``flags[index]`` is ``>= expected``.

    ``flags`` is a local int64 buffer a peer fills with ``write_value``.
    ``data`` names the local region(s) the peer wrote before it posted the
    flag, so every later reader is ordered after the wait. ``comm`` keeps the
    wait in program order against the calls on its channels. ``ret=True``
    yields a bool that is false once ``timeout_cycles`` elapsed (0: unbounded).
    """
    regions = [(region, "rw") for region in (data if isinstance(data, (list, tuple)) else [data]) if region is not None]
    args = (access_ptr(_resolve(flags), "r"), _i64(index), _i64(expected), _u64(timeout_cycles), "")
    # `comm` adds no argument: the wait only read-writes the comm object's
    # workspace, a scheduler dependency dropped by AscendLowerComm, so the
    # scheduler keeps it after the commits queued before it.
    if comm is not None:
        regions = [(comm._ws, "rw"), *regions]
    return _call("wait_flag", *args, regions=regions, ret=ret)
