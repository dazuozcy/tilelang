"""Host-only structure tests for the independent UB_MEM direct transport."""

import pytest

import tilelang
from tilelang import tvm
from tilelang.ascend import language as T
from tilelang.contrib import bisheng
from tilelang.transform import PassConfigKey


def _kernel():
    @T.prim_func
    def main(
        Slot: T.Tensor((64,), "bfloat16"),
        Flags: T.Tensor((8,), "int64"),
        LocalFlags: T.Tensor((8,), "int64"),
        ctx: T.Tensor((12,), "int64"),
    ):
        with T.MixedKernel(1, sids=1) as (bx, sid):
            tile = T.alloc_shared((32,), "bfloat16")
            T.copy(Slot[0:32], tile)
            with T.symm.scope(ctx, peers=[0, 1], windows={"slot": Slot, "flags": Flags}):
                T.symm.put(T.peer("slot", 1)[0:32], tile)
                T.symm.get(tile, T.peer("slot", 1)[32:64])
                T.symm.store(T.peer("flags", 1)[0], 7, order="release", data=tile)
                observed = T.symm.load(T.peer("flags", 1)[1], order="acquire")
                T.symm.wait_until(T.peer("flags", 1)[2], value=observed, timeout_cycles=1000, data=tile)
                ready = T.symm.test(LocalFlags[0], value=1)
                T.symm.store(LocalFlags[1], T.cast(ready, "int64"))

    return main


def _lower(func, *, auto_schedule=False):
    with tvm.transform.PassContext(opt_level=3, config={PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: auto_schedule}):
        return tilelang.lower(func, target="ascend", enable_device_compile=False).kernel_source


@pytest.mark.parametrize("auto_schedule", [False, True])
def test_ubmem_direct_lowers_without_commrw_channel_state(auto_schedule):
    source = _lower(_kernel(), auto_schedule=auto_schedule)
    assert "#include <tl_templates/ascend/ubmem_direct.h>" in source
    assert "commrw.h" not in source and "tl_commrw::" not in source
    assert "uint64_t ubmem_local_slot" in source and "int64_t ubmem_offset_slot_1 = ctx[10]" in source
    assert "tl_ubmem::put((ubmem_local_slot + ((uint64_t)ubmem_offset_slot_1))" in source
    assert "tl_ubmem::get((&(tile[0])), ((ubmem_local_slot + ((uint64_t)ubmem_offset_slot_1)) + (uint64_t)64)" in source
    assert "tl_ubmem::store<int64_t, true>" in source
    assert "tl_ubmem::load<int64_t, true>" in source
    assert "tl_ubmem::wait_until<int64_t, 2, true>" in source
    assert "tl_ubmem::test_local<int64_t, 2, true>" in source
    assert "tl_ubmem::store_local<int64_t, false>" in source
    # The ctx header guard publishes a status before trapping.
    assert "tl_ubmem::fail_status(!((((ctx[0] ==" in source and "(uint64_t)2);" in source


@pytest.mark.parametrize("auto_schedule", [False, True])
def test_deferred_transfers_drain_with_one_explicit_pipe_barrier(auto_schedule):
    """``sync=False`` drops the wrapper's own pipe barrier; ``sync_pipe`` adds it back once."""

    @T.prim_func
    def main(
        Slot: T.Tensor((64,), "bfloat16"),
        Flags: T.Tensor((8,), "int64"),
        ctx: T.Tensor((12,), "int64"),
    ):
        with T.MixedKernel(1, sids=1) as (bx, sid):
            tile = T.alloc_shared((32,), "bfloat16")
            with T.symm.scope(ctx, peers=[0, 1], windows={"slot": Slot, "flags": Flags}):
                T.symm.put(T.peer("slot", 1)[0:32], tile, sync=False)
                T.symm.get(tile, T.peer("slot", 1)[32:64], sync=False)
                T.symm.sync_pipe("put")
                T.symm.sync_pipe("get")

    source = _lower(main, auto_schedule=auto_schedule)
    assert "tl_ubmem::put<false>(" in source
    assert "tl_ubmem::get<false>(" in source
    assert "tl_ubmem::sync_put(" in source
    assert "tl_ubmem::sync_get(" in source
    # A synchronous call keeps the default template argument (no tag emitted).
    assert "tl_ubmem::put<true>" not in source and "tl_ubmem::get<true>" not in source


def test_group_fence_publishes_relaxed_flag_stores():
    """``fence`` is the standalone release barrier that lets a group share one."""

    @T.prim_func
    def main(
        Slot: T.Tensor((64,), "bfloat16"),
        Flags: T.Tensor((8,), "int64"),
        ctx: T.Tensor((12,), "int64"),
    ):
        with T.MixedKernel(1, sids=1) as (bx, sid):
            tile = T.alloc_shared((32,), "bfloat16")
            with T.symm.scope(ctx, peers=[0, 1], windows={"slot": Slot, "flags": Flags}):
                T.symm.put(T.peer("slot", 1)[0:32], tile, sync=False)
                T.symm.sync_pipe("put")
                T.symm.fence()
                T.symm.store(T.peer("flags", 1)[0], 7, order="relaxed", data=tile)

    source = _lower(main, auto_schedule=True)
    assert "tl_ubmem::fence(" in source
    # The hoisted fence is the only data barrier; the flag store itself adds none.
    assert "tl_ubmem::store<int64_t, false>" in source
    assert "tl_ubmem::store<int64_t, true>" not in source


def _bisheng_available():
    try:
        return bool(bisheng.find_bisheng_path())
    except Exception:
        return False


@pytest.mark.skipif(not _bisheng_available(), reason="bisheng is not installed")
def test_compiles_with_bisheng():
    with tvm.transform.PassContext(opt_level=3, config={PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: True}):
        tilelang.lower(_kernel(), target="ascend", enable_device_compile=True)


def test_remote_view_rejects_dtype_region_and_local_space_mismatch():
    with pytest.raises(TypeError, match="dtype mismatch"):

        @T.prim_func
        def bad_dtype(
            Slot: T.Tensor((32,), "bfloat16"),
            Flags: T.Tensor((8,), "int64"),
            ctx: T.Tensor((12,), "int64"),
        ):
            with T.MixedKernel(1, sids=1) as (bx, sid):
                tile = T.alloc_shared((32,), "float16")
                with T.symm.scope(ctx, peers=[1], windows={"slot": Slot, "flags": Flags}):
                    T.symm.put(T.peer("slot", 1), tile)

    with pytest.raises(ValueError, match="require local UB"):

        @T.prim_func
        def bad_local_scope(
            Slot: T.Tensor((32,), "bfloat16"),
            Flags: T.Tensor((8,), "int64"),
            ctx: T.Tensor((12,), "int64"),
        ):
            with T.MixedKernel(1, sids=1) as (bx, sid), T.symm.scope(ctx, peers=[1], windows={"slot": Slot, "flags": Flags}):
                T.symm.get(Slot, T.peer("slot", 1))


def test_scope_validates_transport_ctx_and_peer_declaration():
    with pytest.raises(KeyError, match="was not declared"):

        @T.prim_func
        def bad_peer(Slot: T.Tensor((32,), "bfloat16"), ctx: T.Tensor((10,), "int64")):
            with T.MixedKernel(1, sids=1) as (bx, sid), T.symm.scope(ctx, peers=[0], max_peers=2, windows={"slot": Slot}):
                T.symm.load(T.peer("slot", 1)[0])


def _scope_kernel(body, slot_shape=(64,), slot_dtype="bfloat16"):
    @T.prim_func
    def main(Slot: T.Tensor(slot_shape, slot_dtype), ctx: T.Tensor((10,), "int64")):
        with T.MixedKernel(1, sids=1) as (bx, sid), T.symm.scope(ctx, peers=[1], max_peers=2, windows={"slot": Slot}):
            body(Slot)

    return main


def test_static_regions_reject_strided_empty_oob_and_unaligned_dma():
    with pytest.raises(ValueError, match="one contiguous region"):

        @T.prim_func
        def strided_column(Slot: T.Tensor((8, 32), "float32"), ctx: T.Tensor((10,), "int64")):
            with T.MixedKernel(1, sids=1) as (bx, sid):
                tile = T.alloc_shared((8, 1), "float32")
                with T.symm.scope(ctx, peers=[1], max_peers=2, windows={"slot": Slot}):
                    T.symm.put(T.peer("slot", 1)[:, 1:2], tile)

    for cut in (slice(50, 70), slice(10, 10)):
        with pytest.raises(ValueError, match="outside its registered allocation|contiguous"):
            if cut.start == 30:

                @T.prim_func
                def oob(Slot: T.Tensor((64,), "bfloat16"), ctx: T.Tensor((10,), "int64")):
                    with T.MixedKernel(1, sids=1) as (bx, sid):
                        tile = T.alloc_shared((32,), "bfloat16")
                        with T.symm.scope(ctx, peers=[1], max_peers=2, windows={"slot": Slot}):
                            T.symm.put(T.peer("slot", 1)[50:70], tile)
            else:

                @T.prim_func
                def empty(Slot: T.Tensor((64,), "bfloat16"), ctx: T.Tensor((10,), "int64")):
                    with T.MixedKernel(1, sids=1) as (bx, sid):
                        tile = T.alloc_shared((32,), "bfloat16")
                        with T.symm.scope(ctx, peers=[1], max_peers=2, windows={"slot": Slot}):
                            T.symm.put(T.peer("slot", 1)[10:10], tile)

    with pytest.raises(ValueError, match="static DMA offsets must be 32-byte aligned"):

        @T.prim_func
        def unaligned(Slot: T.Tensor((64,), "bfloat16"), ctx: T.Tensor((10,), "int64")):
            with T.MixedKernel(1, sids=1) as (bx, sid):
                tile = T.alloc_shared((16,), "bfloat16")
                with T.symm.scope(ctx, peers=[1], max_peers=2, windows={"slot": Slot}):
                    T.symm.put(T.peer("slot", 1)[1:17], tile)


def test_scalar_local_symmetric_access_requires_gm():
    with pytest.raises(ValueError, match="scalar local symmetric access requires GM"):

        @T.prim_func
        def bad_local_space(Slot: T.Tensor((32,), "bfloat16"), ctx: T.Tensor((10,), "int64")):
            with T.MixedKernel(1, sids=1) as (bx, sid):
                tile = T.alloc_shared((32,), "bfloat16")
                with T.symm.scope(ctx, peers=[1], max_peers=2, windows={"slot": Slot}):
                    T.symm.test(tile[0], value=0)


@pytest.mark.parametrize("auto_schedule", [False, True])
def test_dynamic_regions_peers_scalars_and_timeouts_get_device_checks(auto_schedule):
    @T.prim_func
    def dynamic(
        Slot: T.Tensor((128,), "bfloat16"),
        Flags: T.Tensor((8,), "int64"),
        LocalFlags: T.Tensor((8,), "int64"),
        Base: T.Tensor((1,), "int32"),
        Rank: T.Tensor((1,), "int32"),
        Budget: T.Tensor((1,), "int64"),
        ctx: T.Tensor((12,), "int64"),
    ):
        with T.MixedKernel(1, sids=1) as (bx, sid):
            tile = T.alloc_shared((32,), "bfloat16")
            with T.symm.scope(ctx, peers=[0, 1], windows={"slot": Slot, "flags": Flags}):
                T.symm.put(T.peer("slot", 1)[Base[0] : Base[0] + 32], tile)
                T.symm.get(tile, T.peer("slot", 1)[Base[0] : Base[0] + 32])
                observed = T.symm.load(T.peer("flags", Rank[0])[0])
                T.symm.wait_until(T.peer("flags", 1)[Base[0]], value=observed, timeout_cycles=Budget[0])
                ready = T.symm.test(LocalFlags[Base[0]], value=1)
                T.symm.store(LocalFlags[1], T.cast(ready, "int64"))

    source = _lower(dynamic, auto_schedule=auto_schedule)
    # Every dynamic guard lowers to one guarded fail_status call, so the Host
    # sees which transport invariant failed instead of a bare trap.
    assert "tl_ubmem::fail_status(" in source
    # Logical bounds for every dynamic dimension and the linear allocation.
    assert "(((0 <= Base[0]) & (bool)1) & (Base[0] <= 96))" in source
    # A declared peer set is enforced on device, in addition to ctx coverage.
    assert "((0 <= Rank[0]) & (((int64_t)Rank[0]) < ctx[3]))" in source
    assert "((Rank[0] == 0) | (Rank[0] == 1))" in source
    # The per-peer/per-window offset slot cannot be the invalid sentinel.
    assert "ctx[((((" in source and "== (int64_t)-9223372036854775808)" in source
    # Dynamic scalar regions and timeouts cannot spin or address outside GM.
    # Both the remote wait and local test must use extent=1. Passing ``1`` as
    # ir.Range's end instead would turn the local extent into ``1 - Base[0]``.
    assert source.count("Base[0] <= 7") == 4
    assert "Base[0] < 1" not in source
    assert "tl_ubmem::fail_status((Budget[0] <= (int64_t)0), (&(ctx[0])), (uint64_t)6)" in source


def test_transfer_cache_hint_and_wait_pacing_are_template_arguments():
    """``cache`` and ``backoff`` ride the existing tag string, so no C++ arity changes.

    Both default to what the port first measured: an omitted argument must keep
    emitting the original wrapper text.
    """

    @T.prim_func
    def main(
        Slot: T.Tensor((64,), "bfloat16"),
        Flags: T.Tensor((8,), "int64"),
        ctx: T.Tensor((12,), "int64"),
    ):
        with T.MixedKernel(1, sids=1) as (bx, sid):
            tile = T.alloc_shared((32,), "bfloat16")
            with T.symm.scope(ctx, peers=[0, 1], windows={"slot": Slot, "flags": Flags}):
                T.symm.get(tile, T.peer("slot", 1)[0:32], sync=False, cache=4)
                T.symm.put(T.peer("slot", 1)[32:64], tile, cache=2)
                T.symm.wait_until(T.peer("flags", 1)[0], value=1, timeout_cycles=4096, backoff=True)
                T.symm.wait_until(T.peer("flags", 1)[1], value=1, timeout_cycles=4096)

    source = _lower(main)
    assert "tl_ubmem::get<false, 4>(" in source
    assert "tl_ubmem::put<true, 2>(" in source
    assert "tl_ubmem::wait_until<int64_t, 2, true, true>(" in source
    # The untagged calls keep the wrapper's own defaults.
    assert "tl_ubmem::wait_until<int64_t, 2, true>(" in source


def test_cache_hint_and_backoff_reject_unusable_arguments():
    """Only modes the compiled enum defines, and never a pacer without a bound."""
    from tilelang.ascend.language import symm as symm_module

    # asc_store_l2_cache_mode has no 5/6 on 9.3, so a put must not accept them.
    with pytest.raises(ValueError, match="L2 cache hint"):
        symm_module._dma_tag(True, 7, (0, 1, 2, 4))

    # The eager builder runs the body at decoration time, so the call site is
    # where the error surfaces.
    def too_short():
        @T.prim_func
        def main(
            Slot: T.Tensor((64,), "bfloat16"),
            Flags: T.Tensor((8,), "int64"),
            ctx: T.Tensor((12,), "int64"),
        ):
            with T.MixedKernel(1, sids=1) as (bx, sid), T.symm.scope(ctx, peers=[0, 1], windows={"slot": Slot, "flags": Flags}):
                T.symm.wait_until(Flags[0], value=1, timeout_cycles=8, backoff=True)

        return main

    with pytest.raises(ValueError, match="backoff"):
        too_short()

    def paced_poll():
        @T.prim_func
        def main(
            Slot: T.Tensor((64,), "bfloat16"),
            Flags: T.Tensor((8,), "int64"),
            ctx: T.Tensor((12,), "int64"),
        ):
            with T.MixedKernel(1, sids=1) as (bx, sid), T.symm.scope(ctx, peers=[0, 1], windows={"slot": Slot, "flags": Flags}):
                return T.symm.test(Flags[0], value=1, backoff=True)

        return main

    with pytest.raises(TypeError, match="backoff"):
        paced_poll()


def test_a_traced_expression_cannot_select_a_template_argument():
    """``value or None`` inside a trace collapses to a bool and must be rejected.

    The eager builder rewrites the ``or`` into a boolean node, so ``4 or None`` reaches
    the helper as ``True``; without a guard that silently emits hint ``1`` instead of the
    requested mode. A knob that changes generated code has to be a python constant that
    is known while the function is traced.
    """
    cache = 4

    def call_site():
        @T.prim_func
        def main(
            Slot: T.Tensor((64,), "bfloat16"),
            Flags: T.Tensor((8,), "int64"),
            ctx: T.Tensor((12,), "int64"),
        ):
            with T.MixedKernel(1, sids=1) as (bx, sid):
                tile = T.alloc_shared((32,), "bfloat16")
                with T.symm.scope(ctx, peers=[0, 1], windows={"slot": Slot, "flags": Flags}):
                    T.symm.get(tile, T.peer("slot", 1)[0:32], cache=cache or None)

        return main

    with pytest.raises(TypeError, match="python int"):
        call_site()
