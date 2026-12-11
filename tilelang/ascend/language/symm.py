"""Typed symmetric windows and the ``ubmem_direct`` communication DSL.

``T.comm`` remains the CommRW narrow waist.  This module is the independent
UB_MEM direct transport: remote VAs name peer GM, bulk operations copy between
that GM and local UB, and completion is expressed to AutoSchedule through local
buffer regions and MTE pipe dependencies.  No channel state, doorbell or drain
is emitted.
"""

from __future__ import annotations

import operator

from tvm import DataType, ir, tirx
from tvm.script.ir_builder import IRBuilder
from tvm.script.ir_builder import tirx as _tirx
from tvm.tirx import Buffer, BufferLoad, BufferRegion

from tilelang.ascend.language.comm import DEFAULT_TIMEOUT_CYCLES, _resolve, _u64
from tilelang.language.builtin import access_ptr
from tilelang.language.utils import get_buffer_region_from_load
from tilelang.utils.language import prim_expr_equal, retrieve_buffer_and_offset

__all__ = [
    "RemoteRef",
    "SymmScope",
    "ctx_layout",
    "get",
    "load",
    "peer",
    "put",
    "scope",
    "store",
    "sync_pipe",
    "test",
    "wait_until",
]

_RESERVED = 8
_OP_PREFIX = "tl.ascend_ubmem_"
# Reserved ctx[6] status codes published by tl_ubmem::fail_status before a
# device trap; Host check_ctx reports them verbatim.
_STATUS_TIMEOUT = 1
_STATUS_BAD_CTX = 2
_STATUS_BAD_PEER = 3
_STATUS_BAD_OFFSET = 4
_STATUS_BAD_REGION = 5
_STATUS_BAD_TIMEOUT = 6
_SCALAR_TYPES = {
    "uint8": "uint8_t",
    "int8": "int8_t",
    "uint16": "uint16_t",
    "int16": "int16_t",
    "uint32": "uint32_t",
    "int32": "int32_t",
    "uint64": "uint64_t",
    "int64": "int64_t",
    "float16": "half",
    "bfloat16": "bfloat16_t",
    "float32": "float",
}
_CMP = {"eq": 0, "ne": 1, "ge": 2, "gt": 3, "le": 4, "lt": 5}


def ctx_layout(*, max_peers: int, windows) -> dict:
    """Signed per-peer/per-window offset ``ctx`` ABI used by :func:`scope`.

    Unlike CommRW's layout there is no device channel table. Host channels are
    only used to resolve remote addresses and sizes during setup.
    """
    names = list(windows)
    return {
        "offset_base": _RESERVED,
        "windows": {name: index for index, name in enumerate(names)},
        "numel": _RESERVED + int(max_peers) * len(names),
    }


def _static_numel(buffer) -> int | None:
    try:
        shape = [int(extent) for extent in buffer.shape]
    except (TypeError, ValueError):
        return None
    numel = 1
    for extent in shape:
        numel *= extent
    return numel


def _static_region_numel(region: BufferRegion) -> int | None:
    """Number of elements when every extent is a constant integer."""
    numel = 1
    for dim in region.region:
        extent = _static_int(dim.extent)
        if extent is None:
            return None
        numel *= extent
    return numel


def _static_int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _region(value) -> BufferRegion:
    value = _resolve(value)
    if isinstance(value, Buffer):
        return BufferRegion(value, [ir.Range(0, extent) for extent in value.shape])
    if isinstance(value, BufferRegion):
        return value
    if isinstance(value, BufferLoad):
        region = get_buffer_region_from_load(value)
        if region is not None:
            return region
        return BufferRegion(value.buffer, [ir.Range.from_min_extent(index, 1) for index in value.indices])
    raise TypeError(f"expected a Buffer, BufferRegion or BufferLoad, got {type(value).__name__}")


def _itemsize(dtype) -> int:
    data_type = DataType(dtype)
    bits = data_type.bits
    if data_type.lanes != 1:
        raise ValueError(f"symmetric operations require scalar element dtypes, got {dtype}")
    if bits == 0 or bits % 8:
        raise ValueError(f"symmetric buffers must have byte-aligned elements, got {dtype}")
    return bits // 8


def _region_numel(region: BufferRegion):
    result = tirx.IntImm("int64", 1)
    for dim in region.region:
        result = result * tirx.Cast("int64", dim.extent)
    return result


def _buffer_numel(buffer: Buffer):
    result = tirx.IntImm("int64", 1)
    for extent in buffer.shape:
        result = result * tirx.Cast("int64", extent)
    return result


def _region_bytes(region: BufferRegion):
    return _u64(_region_numel(region) * _itemsize(region.buffer.dtype))


def _check_contiguous(value) -> BufferRegion:
    region = _region(value)
    for dim, extent in zip(region.region, region.buffer.shape):
        minimum, length, bound = _static_int(dim.min), _static_int(dim.extent), _static_int(extent)
        if minimum is not None and length is not None and bound is not None and (minimum < 0 or length <= 0 or minimum + length > bound):
            raise ValueError("symmetric region is empty or outside its registered allocation")
    # A single element is contiguous regardless of its logical indices. For a
    # larger region, permit one partial dimension only when no preceding
    # non-unit extent would replicate its strided block. This is deliberately
    # conservative: some contiguous unit-leading views can use explicit staging.
    if _static_int(_region_numel(region)) == 1:
        return region
    partial = [
        index
        for index, (dim, extent) in enumerate(zip(region.region, region.buffer.shape))
        if not (prim_expr_equal(dim.min, 0) and prim_expr_equal(dim.extent, extent))
    ]
    if len(partial) > 1 or (partial and any(not prim_expr_equal(dim.extent, 1) for dim in region.region[: partial[0]])):
        raise ValueError("ubmem_direct phase 1 requires one contiguous region; split the transfer or add an explicit staging copy")
    return region


def _emit_dynamic_region_bounds(region: BufferRegion, ctx) -> None:
    """Emit bounds checks that static region validation could not prove."""
    valid = None

    def require(condition) -> None:
        nonlocal valid
        valid = condition if valid is None else valid & condition

    for dim, extent in zip(region.region, region.buffer.shape):
        minimum, length, bound = _static_int(dim.min), _static_int(dim.extent), _static_int(extent)
        if minimum is not None and length is not None and bound is not None:
            continue
        minimum_expr = tirx.Cast("int64", dim.min)
        length_expr = tirx.Cast("int64", dim.extent)
        bound_expr = tirx.Cast("int64", extent)
        require((minimum_expr >= 0) & (length_expr > 0) & (minimum_expr + length_expr <= bound_expr))

    _, offset = retrieve_buffer_and_offset(region)
    offset_value = _static_int(offset)
    region_numel = _region_numel(region)
    buffer_numel = _buffer_numel(region.buffer)
    region_size = _static_region_numel(region)
    buffer_size = _static_numel(region.buffer)
    if (
        offset_value is None
        or region_size is None
        or buffer_size is None
        or not (offset_value >= 0 and region_size >= 0 and offset_value + region_size <= buffer_size)
    ):
        offset_expr = tirx.Cast("int64", offset)
        require((offset_expr >= 0) & (region_numel >= 0) & (region_numel <= buffer_numel) & (offset_expr <= buffer_numel - region_numel))
    if valid is not None:
        _fail_if(tirx.Not(valid), _STATUS_BAD_REGION, ctx)


def _fail_if(condition, code: int, ctx) -> None:
    """Publish ``code`` to reserved ctx word 6, then trap, when ``condition`` holds.

    The guard travels as a condition argument of one opaque builtin, so it is
    an Evaluate like ``tl.device_assert`` and survives AutoSchedule regions.
    """
    _tirx.evaluate(
        tirx.call_intrin(
            "void",
            tirx.op.Op.get(_OP_PREFIX + "fail_status"),
            condition,
            access_ptr(ctx, "rw"),
            tirx.IntImm("uint64", code),
            tirx.StringImm(""),
        )
    )


def _emit_dynamic_dma_alignment(regions, ctx, code: int) -> None:
    """Check dynamic DMA offsets; the wrapper checks the final VA as well."""
    for region in regions:
        offset = retrieve_buffer_and_offset(region)[1]
        if _static_int(offset) is None:
            byte_offset = tirx.Cast("int64", offset) * _itemsize(region.buffer.dtype)
            _fail_if(byte_offset % 32 != 0, code, ctx)


def _check_same_region(remote: RemoteRef, local) -> BufferRegion:
    local_region = _check_contiguous(local)
    _emit_dynamic_region_bounds(local_region, remote.owner.ctx)
    remote_region = remote.region
    _emit_dynamic_dma_alignment((local_region, remote_region), remote.owner.ctx, _STATUS_BAD_REGION)
    if str(local_region.buffer.dtype) != str(remote_region.buffer.dtype):
        raise TypeError(f"transport dtype mismatch: local {local_region.buffer.dtype}, remote {remote_region.buffer.dtype}")
    local_shape = [dim.extent for dim in local_region.region]
    remote_shape = [dim.extent for dim in remote_region.region]
    if len(local_shape) != len(remote_shape) or any(not prim_expr_equal(a, b) for a, b in zip(local_shape, remote_shape)):
        raise ValueError(f"transport region mismatch: local shape {local_shape}, remote shape {remote_shape}")
    scope = local_region.buffer.scope()
    if scope not in ("shared", "shared.dyn"):
        raise ValueError(f"ubmem_direct phase 1 bulk transfers require local UB, got scope {scope!r}")
    nbytes = _static_int(_region_bytes(local_region))
    if nbytes is not None and (nbytes <= 0 or nbytes > (1 << 32) - 1 or nbytes % 32 != 0):
        raise ValueError(f"ubmem_direct phase 1 static DMA size must be a positive 32-byte multiple <= UINT32_MAX, got {nbytes}")
    for region in (local_region, remote_region):
        offset = _static_int(retrieve_buffer_and_offset(region)[1])
        if offset is not None and offset * _itemsize(region.buffer.dtype) % 32 != 0:
            raise ValueError("ubmem_direct phase 1 static DMA offsets must be 32-byte aligned")
    return local_region


def _scalar_type(value) -> str:
    dtype = str(value.dtype if isinstance(value, RemoteRef) else _region(value).buffer.dtype)
    if dtype not in _SCALAR_TYPES:
        raise TypeError(f"scalar symmetric access does not support dtype {dtype}")
    if not isinstance(value, RemoteRef):
        # A BufferLoad names exactly one element even when the eager builder
        # derives a symbolic BufferRegion range for a dynamic index.
        if not isinstance(value, BufferLoad):
            region = _region(value)
            for dim in region.region:
                if not prim_expr_equal(dim.extent, 1):
                    raise ValueError("scalar symmetric access requires a single-element region")
    else:
        for dim in value.region.region:
            if not prim_expr_equal(dim.extent, 1):
                raise ValueError("scalar symmetric access requires a single-element region")
    return _SCALAR_TYPES[dtype]


def _order(order: str) -> bool:
    if order not in ("relaxed", "acquire", "release"):
        raise ValueError(f"order must be relaxed, acquire or release, got {order!r}")
    return order != "relaxed"


def _tag_value(name: str, value, allowed) -> str:
    """Validate an integer template argument chosen at trace time.

    Rejects booleans and traced expressions: inside ``T.prim_func`` the eager tracer
    rewrites ``value or None`` into a boolean node, so ``4 or None`` arrives as
    ``True`` and would silently select hint ``1``. A template argument is baked into
    the source text, so it must be a python integer, not an IR expression.
    """
    if isinstance(value, bool):
        raise TypeError(
            f"{name} must be a python int, not a bool; a traced 'x or None' collapses to a boolean, so pass the integer (or None) directly"
        )
    try:
        number = operator.index(value)
    except TypeError:
        raise TypeError(
            f"{name} must be a compile-time python int, got {value!r} of type "
            f"{type(value).__name__}; a traced expression cannot select a template argument"
        ) from None
    if number not in allowed:
        raise ValueError(f"{name} must be one of {tuple(allowed)}, got {value!r}")
    return str(number)


def _python_bool(name: str, value) -> bool:
    """Return ``value`` as a python bool, rejecting anything trace-dependent."""
    if isinstance(value, bool):
        return value
    raise TypeError(
        f"{name} must be a python bool chosen at trace time, got {value!r} of type "
        f"{type(value).__name__}; a traced expression cannot select a template argument"
    )


def _dma_tag(sync: bool, cache, allowed) -> str:
    """Build the ``put``/``get`` template argument list.

    The lowering pass appends this string verbatim, so optional arguments need no
    C++ change. ``None`` keeps the wrapper's own default and emits nothing.
    """
    args = [] if _python_bool("sync", sync) else ["false"]
    if cache is not None:
        args += ["true"] * (not args) + [_tag_value("L2 cache hint", cache, allowed)]
    return ", ".join(args)


def _wait_backoff(backoff: bool) -> str:
    # ``wait_until``/``test`` already end with the acquire argument, so the pacing
    # knob is appended as one more template argument after it.
    return ", true" if _python_bool("backoff", backoff) else ""


class RemoteRef:
    """A typed region in one peer's symmetric window; not a local Tensor."""

    def __init__(self, owner: SymmScope, peer_rank, window: str, region):
        self.owner = owner
        self.peer_rank = peer_rank
        self.window = window
        self.region = _check_contiguous(region)
        self.dtype = self.region.buffer.dtype

    def __getitem__(self, index) -> RemoteRef:
        if (
            not isinstance(self.region.buffer, Buffer)
            or len(self.region.region) != len(self.region.buffer.shape)
            or any(
                not prim_expr_equal(dim.min, 0) or not prim_expr_equal(dim.extent, shape)
                for dim, shape in zip(self.region.region, self.region.buffer.shape)
            )
        ):
            raise TypeError("slice the full T.peer(window, peer) view before making a subview")
        indices = index if isinstance(index, tuple) else (index,)
        if all(not isinstance(i, slice) for i in indices):
            # The eager Buffer operator represents `buf[i]` as an empty slice;
            # construct the scalar region explicitly to preserve extent == 1.
            region = BufferRegion(
                self.region.buffer,
                [ir.Range.from_min_extent(i, 1) for i in indices],
            )
        else:
            region = self.region.buffer[index]
        return RemoteRef(self.owner, self.peer_rank, self.window, region)

    @property
    def address(self):
        _emit_dynamic_region_bounds(self.region, self.owner.ctx)
        _, offset = retrieve_buffer_and_offset(self.region)
        return self.owner.remote(self.peer_rank, self.window, _u64(offset) * _itemsize(self.dtype))


class SymmScope:
    """One UB_MEM direct transport scope traced inside a kernel block."""

    def __init__(self, ctx, *, peers=(), windows=None, max_peers: int | None = None):
        if windows is None or not windows:
            raise ValueError("T.symm.scope needs windows={name: tensor}")
        self.ctx = _resolve(ctx)
        self.peers = list(peers)
        self.windows = dict(windows)
        if any(not isinstance(window, Buffer) for window in self.windows.values()):
            raise TypeError("ubmem_direct phase 1 windows must be full registered Buffer allocations")
        # The address table doubles as a scheduler-only ordering token for
        # remote effects that otherwise have no local BufferRegion.
        self.workspace = self.ctx
        numel = _static_numel(self.ctx)
        n_windows = len(self.windows)
        if max_peers is None:
            if numel is None:
                raise ValueError("pass max_peers when the length of ctx is not static")
            if numel < _RESERVED + n_windows or (numel - _RESERVED) % n_windows:
                raise ValueError(f"ctx length {numel} is not RESERVED + peers * {n_windows} windows")
            max_peers = (numel - _RESERVED) // n_windows
        self.max_peers = int(max_peers)
        self._layout = ctx_layout(max_peers=self.max_peers, windows=self.windows)
        if numel is not None and numel != self._layout["numel"]:
            raise ValueError(f"ctx holds {numel} words, ubmem_direct layout needs {self._layout['numel']}")
        self._offsets = {}
        self._local_bases = {}

    def __enter__(self) -> SymmScope:
        valid_header = (
            (self.ctx[0] == 0x544C55424D454D31) & (self.ctx[1] == 1) & (self.ctx[4] == len(self.windows)) & (self.ctx[5] == self.max_peers)
        )
        _fail_if(tirx.Not(valid_header), _STATUS_BAD_CTX, self.ctx)
        for window, buffer in self.windows.items():
            value = _tirx.bind(tirx.call_pure_extern("uint64", "tl_ubmem::local_base", access_ptr(buffer, "r")))
            IRBuilder.name(f"ubmem_local_{window}", value)
            self._local_bases[window] = value
        for peer_rank in self.peers:
            if not isinstance(peer_rank, int):
                continue
            for window in self.windows:
                value = _tirx.bind(self.ctx[self._slot(peer_rank, window)])
                IRBuilder.name(f"ubmem_offset_{window}_{peer_rank}", value)
                self._offsets[(peer_rank, window)] = value
        _scopes.append(self)
        return self

    def __exit__(self, *exc) -> None:
        if _scopes and _scopes[-1] is self:
            _scopes.pop()
        else:
            _scopes.remove(self)

    def _slot(self, peer_rank, window):
        self._check(peer_rank, window)
        return _RESERVED + tirx.Cast("int64", peer_rank) * len(self.windows) + self._layout["windows"][window]

    def _check(self, peer_rank, window):
        if isinstance(peer_rank, int) and peer_rank not in self.peers:
            raise KeyError(f"peer {peer_rank} was not declared; declared: {self.peers}")
        if isinstance(peer_rank, int) and not 0 <= peer_rank < self.max_peers:
            raise ValueError(f"peer {peer_rank} is outside [0, {self.max_peers})")
        if window not in self.windows:
            raise ValueError(f"unknown window {window!r}; declared: {sorted(self.windows)}")

    def remote(self, peer_rank, window, byte_offset=0):
        self._check(peer_rank, window)
        if not isinstance(peer_rank, int):
            valid_peer = (peer_rank >= 0) & (peer_rank < self.ctx[3])
            if self.peers:
                declared = None
                for declared_peer in self.peers:
                    condition = peer_rank == declared_peer
                    declared = condition if declared is None else declared | condition
                valid_peer = valid_peer & declared
            _fail_if(tirx.Not(valid_peer), _STATUS_BAD_PEER, self.ctx)
        offset = self._offsets.get((peer_rank, window))
        if offset is None:
            offset = self.ctx[self._slot(peer_rank, window)]
        _fail_if(offset == -(1 << 63), _STATUS_BAD_OFFSET, self.ctx)
        return self._local_bases[window] + _u64(offset) + _u64(byte_offset)

    def peer(self, window: str, peer_rank) -> RemoteRef:
        self._check(peer_rank, window)
        return RemoteRef(self, peer_rank, window, self.windows[window])

    def _call(self, name: str, *args, regions=(), dtype="void", tag=""):
        deps = [access_ptr(self.workspace, "rw"), *(access_ptr(_resolve(region), "rw") for region in regions)]
        return tirx.call_intrin(dtype, tirx.op.Op.get(_OP_PREFIX + name), *args, *deps, tirx.StringImm(tag))

    def put(self, dst: RemoteRef, src, *, sync: bool = True, cache: int | None = None):
        if not isinstance(dst, RemoteRef) or dst.owner is not self:
            raise TypeError("T.symm.put destination must be a RemoteRef from this scope")
        local = _check_same_region(dst, src)
        # The wrapper's template tag selects deferred completion; the default
        # stays synchronous so existing callers keep their per-call barrier.
        return self._call(
            "put", dst.address, access_ptr(local, "r"), _region_bytes(local), regions=[local], tag=_dma_tag(sync, cache, (0, 1, 2, 4))
        )

    def get(self, dst, src: RemoteRef, *, sync: bool = True, cache: int | None = None):
        if not isinstance(src, RemoteRef) or src.owner is not self:
            raise TypeError("T.symm.get source must be a RemoteRef from this scope")
        local = _check_same_region(src, dst)
        return self._call(
            "get", access_ptr(local, "w"), src.address, _region_bytes(local), regions=[local], tag=_dma_tag(sync, cache, (0, 1, 2, 4, 5, 6))
        )

    def sync_pipe(self, pipe: str = "put"):
        """Drain one MTE pipe once for a group of ``sync=False`` transfers."""
        if pipe not in ("put", "get"):
            raise ValueError('pipe must be "put" or "get"')
        # A plain extern call keeps the wrapper arity (and the C++ pass) unchanged;
        # the ctx access is the scope's usual scheduler ordering token.
        return tirx.call_extern("void", f"tl_ubmem::sync_{pipe}", access_ptr(self.ctx, "rw"))

    def fence(self):
        """One release fence for a group of ``order="relaxed"`` flag stores.

        Only valid once the group's payload transfers are complete (``sync_pipe``): the fence then
        publishes all of them, so each per-row ``release`` store would repeat a barrier nothing
        orders anything against.
        """
        return tirx.call_extern("void", "tl_ubmem::fence", access_ptr(self.ctx, "rw"))

    def _address(self, ref, prefix: str):
        if isinstance(ref, RemoteRef):
            if ref.owner is not self:
                raise ValueError("RemoteRef belongs to a different symmetric scope")
            return ref.address, ""
        region = _region(ref)
        if isinstance(ref, BufferLoad):
            region = BufferRegion(region.buffer, [ir.Range.from_min_extent(index, 1) for index in ref.indices])
        if region.buffer.scope() != "global":
            raise ValueError("scalar local symmetric access requires GM")
        _emit_dynamic_region_bounds(region, self.ctx)
        return access_ptr(region, "rw"), "_local"

    def load(self, ref, *, order="relaxed"):
        elem = _scalar_type(ref)
        if order not in ("relaxed", "acquire"):
            raise ValueError("load order must be relaxed or acquire")
        address, suffix = self._address(ref, "load")
        dtype = str(ref.dtype if isinstance(ref, RemoteRef) else _region(ref).buffer.dtype)
        return self._call("load" + suffix, address, dtype=dtype, tag=f"{elem}, {str(_order(order)).lower()}")

    def store(self, ref, value, *, order="relaxed", data=None):
        elem = _scalar_type(ref)
        if order not in ("relaxed", "release"):
            raise ValueError("store order must be relaxed or release")
        address, suffix = self._address(ref, "store")
        dtype = str(ref.dtype if isinstance(ref, RemoteRef) else _region(ref).buffer.dtype)
        regions = data if isinstance(data, (list, tuple)) else ([] if data is None else [data])
        return self._call("store" + suffix, address, tirx.Cast(dtype, value), regions=regions, tag=f"{elem}, {str(_order(order)).lower()}")

    def wait_until(self, ref, *, cmp="ge", value, order="acquire", timeout_cycles=DEFAULT_TIMEOUT_CYCLES, data=None, backoff: bool = False):
        return self._wait_or_test(ref, cmp, value, order, timeout_cycles, data, wait=True, backoff=backoff)

    def test(self, ref, *, cmp="ge", value, order="acquire", data=None):
        return self._wait_or_test(ref, cmp, value, order, 0, data, wait=False)

    def _wait_or_test(self, ref, cmp, value, order, timeout_cycles, data, *, wait, backoff=False):
        elem = _scalar_type(ref)
        if cmp not in _CMP:
            raise ValueError(f"cmp must be one of {sorted(_CMP)}, got {cmp!r}")
        if order not in ("relaxed", "acquire"):
            raise ValueError("wait/test order must be relaxed or acquire")
        if wait and isinstance(timeout_cycles, int) and timeout_cycles <= 0:
            raise ValueError("ubmem_direct phase 1 requires a finite positive timeout_cycles")
        if backoff and isinstance(timeout_cycles, int) and timeout_cycles < 64:
            # A pacing knob lengthens every poll iteration, so a budget shorter
            # than one step would let the wait time out before it polls again.
            raise ValueError("ubmem_direct backoff needs a timeout of at least one 64-cycle step")
        address, suffix = self._address(ref, "wait")
        dtype = str(ref.dtype if isinstance(ref, RemoteRef) else _region(ref).buffer.dtype)
        regions = data if isinstance(data, (list, tuple)) else ([] if data is None else [data])
        tag = f"{elem}, {_CMP[cmp]}, {str(_order(order)).lower()}" + _wait_backoff(backoff)
        if wait:
            if not isinstance(timeout_cycles, int):
                # A non-positive dynamic budget would spin forever before the
                # status write, so reject it on device like a static timeout.
                _fail_if(
                    tirx.Cast("int64", timeout_cycles) <= 0,
                    _STATUS_BAD_TIMEOUT,
                    self.ctx,
                )
            return self._call(
                "wait_until" + suffix,
                address,
                tirx.Cast(dtype, value),
                _u64(timeout_cycles),
                access_ptr(self.ctx, "rw"),
                regions=regions,
                tag=tag,
            )
        return self._call("test" + suffix, address, tirx.Cast(dtype, value), regions=regions, dtype="bool", tag=tag)


_scopes: list[SymmScope] = []


def scope(ctx, **kwargs) -> SymmScope:
    return SymmScope(ctx, **kwargs)


def _current() -> SymmScope:
    if not _scopes:
        raise RuntimeError("T.symm operations must be traced inside `with T.symm.scope(...)`")
    return _scopes[-1]


def peer(window: str, peer_rank) -> RemoteRef:
    return _current().peer(window, peer_rank)


def put(dst, src, *, sync: bool = True, cache: int | None = None):
    return _current().put(dst, src, sync=sync, cache=cache)


def get(dst, src, *, sync: bool = True, cache: int | None = None):
    return _current().get(dst, src, sync=sync, cache=cache)


def sync_pipe(pipe: str = "put"):
    return _current().sync_pipe(pipe)


def fence():
    return _current().fence()


def load(ref, *, order="relaxed"):
    return _current().load(ref, order=order)


def store(ref, value, *, order="relaxed", data=None):
    return _current().store(ref, value, order=order, data=data)


def wait_until(ref, **kwargs):
    return _current().wait_until(ref, **kwargs)


def test(ref, **kwargs):
    return _current().test(ref, **kwargs)
