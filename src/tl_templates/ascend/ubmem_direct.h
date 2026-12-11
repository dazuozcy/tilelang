#pragma once

#include <cstdint>
#include <type_traits>

#include "basic_api/kernel_operator_scalar_intf.h"
#include "c_api/asc_simd.h"
#include "tl_templates/ascend/dcache_bypass.h"

// UB_MEM direct transport. Remote addresses are peer GM VAs resolved by the
// Host through UB_MEM channels; no channel handle is needed on device.
namespace tl_ubmem {

template <typename T> __aicore__ inline uint64_t local_base(__gm__ T *address) {
  return reinterpret_cast<uint64_t>(address);
}

// Host-visible status codes published to reserved ctx word 6 before any
// device trap. 1 is the wait timeout; the other codes name the guard that
// detected an invalid transport state. The DSL emits one guarded call per
// check that static analysis cannot prove; the Host reads the word back
// through CommGroup.check_ctx.
__aicore__ inline void fail_status(bool violated, __gm__ int64_t *ctx,
                                   uint64_t code) {
  if (violated) {
    asc_store_dev(ctx + 6, static_cast<int64_t>(code));
    // Not ``device_assert``: that expands to ``assert``, which disappears under
    // NDEBUG and would let a guard failure run on with a wild address. Trap the
    // core so the launch fails; the Host still reads the code from word 6.
    AscendC::Trap();
  }
}

namespace detail {

__aicore__ inline void release_fence() { asc_sync_data_barrier(DSB_DDR); }
__aicore__ inline void acquire_fence() { asc_sync_data_barrier(DSB_DDR); }

// Idle the core for ``cycles`` before the next poll. A producer's write reaches
// the pollers faster when they are not all re-reading the line back-to-back.
__aicore__ inline void backoff(uint64_t cycles = 64u) {
  const uint64_t until = static_cast<uint64_t>(asc_get_system_cycle()) + cycles;
  while (static_cast<uint64_t>(asc_get_system_cycle()) < until) {
  }
}

template <typename T>
__aicore__ inline T load(__gm__ T *address, bool acquire) {
  T value = tl::read_gm_bypass_dcache(address);
  if (acquire) {
    acquire_fence();
  }
  return value;
}

template <typename T>
__aicore__ inline void store(__gm__ T *address, T value, bool release) {
  if (release) {
    release_fence();
  }
  // asc_stcg is SIMT-only on some CANN versions. The scalar AIV path uses the
  // DCache-bypass device store for both local and remote GM.
  tl::write_gm_bypass_dcache(address, value);
}

template <typename T>
__aicore__ inline bool compare(T actual, int cmp, T expected) {
  if constexpr (std::is_same_v<T, bfloat16_t>) {
    // The native bf16 -> f32 scalar cast is not selectable in all dav-3510
    // inlined contexts. Use the public CANN conversion instead.
    float actual_float = AscendC::Cast<T, float>(actual);
    float expected_float = AscendC::Cast<T, float>(expected);
    return compare(actual_float, cmp, expected_float);
  } else if constexpr (std::is_same_v<T, half>) {
    // Compare in f32 because dav-3510 has no scalar f16 setcc selection.
    float actual_float = static_cast<float>(actual);
    float expected_float = static_cast<float>(expected);
    return compare(actual_float, cmp, expected_float);
  } else {
    switch (cmp) {
    case 0:
      return actual == expected;
    case 1:
      return actual != expected;
    case 2:
      return actual >= expected;
    case 3:
      return actual > expected;
    case 4:
      return actual <= expected;
    default:
      return actual < expected;
    }
  }
}

__aicore__ inline void timeout(__gm__ int64_t *ctx) {
  fail_status(true, ctx, 1);
}

// ``Backoff`` paces the poll loop. Without it a waiting core issues bypass loads
// as fast as the scalar pipe allows, and those keep hammering a line the producing
// core still has to write.
template <typename T, int cmp, bool Backoff = false>
__aicore__ inline void wait(__gm__ T *address, T expected,
                            uint64_t timeout_cycles, __gm__ int64_t *ctx) {
  uint64_t start = asc_get_system_cycle();
  while (!compare(load(address, false), cmp, expected)) {
    if (asc_get_system_cycle() - start >= timeout_cycles) {
      timeout(ctx);
      return;
    }
    if (Backoff) {
      backoff();
    }
  }
}

} // namespace detail

// One contiguous local UB <-> remote GM transfer. A pipe barrier owns local
// synchronous completion and does not consume scheduler-managed event IDs.
//
// ``Sync=false`` only issues the DMA: a group of transfers can then share one
// ``sync_put``/``sync_get`` instead of paying a full pipe barrier per row. The
// caller must drain the pipe before reusing the staging buffer or publishing
// the matching flag, which is what the default keeps doing for every call.
//
// ``Cache`` is the direction's L2 hint (``asc_store_l2_cache_mode`` for the
// UB -> GM leg, ``asc_load_l2_cache_mode`` for GM -> UB). The defaults are the
// modes this port measured first; a row that is written once and never re-read
// locally is the case a no-allocate hint is meant for.
template <bool Sync = true, uint8_t Cache = 4>
__aicore__ inline void put(uint64_t remote, __ubuf__ void *local,
                           uint64_t bytes) {
  device_assert(bytes > 0 && bytes <= UINT32_MAX && bytes % 32 == 0 &&
                remote % 32 == 0);
  device_assert(reinterpret_cast<uintptr_t>(local) % 32 == 0);
  asc_copy_ub2gm_align(
      reinterpret_cast<__gm__ uint8_t *>(remote),
      reinterpret_cast<__ubuf__ uint8_t *>(local), 1,
      static_cast<uint32_t>(bytes), static_cast<asc_store_l2_cache_mode>(Cache),
      static_cast<uint32_t>(bytes), static_cast<uint32_t>(bytes));
  if (Sync) {
    asc_sync_pipe(PIPE_MTE3);
  }
}

template <bool Sync = true, uint8_t Cache = 0>
__aicore__ inline void get(__ubuf__ void *local, uint64_t remote,
                           uint64_t bytes) {
  device_assert(bytes > 0 && bytes <= UINT32_MAX && bytes % 32 == 0 &&
                remote % 32 == 0);
  device_assert(reinterpret_cast<uintptr_t>(local) % 32 == 0);
  asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t *>(local),
                       reinterpret_cast<__gm__ uint8_t *>(remote), 1,
                       static_cast<uint32_t>(bytes), 0, 0, 0,
                       static_cast<asc_load_l2_cache_mode>(Cache),
                       static_cast<uint32_t>(bytes),
                       static_cast<uint32_t>(bytes));
  if (Sync) {
    asc_sync_pipe(PIPE_MTE2);
  }
}

// Standalone completion for a group of asynchronous transfers. The ctx pointer
// is unused on device; it carries the scope's ordering token so the scheduler
// keeps the barrier between the transfers and the flag stores.
__aicore__ inline void sync_put(__gm__ int64_t *ctx) {
  (void)ctx;
  asc_sync_pipe(PIPE_MTE3);
}

__aicore__ inline void sync_get(__gm__ int64_t *ctx) {
  (void)ctx;
  asc_sync_pipe(PIPE_MTE2);
}

// Standalone release fence, for publishing a group of flag stores whose payload
// transfers were already drained by sync_put. The ctx pointer only carries the
// scope's ordering token.
__aicore__ inline void fence(__gm__ int64_t *ctx) {
  (void)ctx;
  detail::release_fence();
}

template <typename T, bool acquire> __aicore__ inline T load(uint64_t remote) {
  return detail::load(reinterpret_cast<__gm__ T *>(remote), acquire);
}

template <typename T, bool acquire>
__aicore__ inline T load_local(__gm__ T *local) {
  return detail::load(local, acquire);
}

template <typename T, bool release>
__aicore__ inline void store(uint64_t remote, T value) {
  detail::store(reinterpret_cast<__gm__ T *>(remote), value, release);
}

template <typename T, bool release>
__aicore__ inline void store_local(__gm__ T *local, T value) {
  detail::store(local, value, release);
}

template <typename T, int cmp, bool acquire, bool Backoff = false>
__aicore__ inline void wait_until(uint64_t remote, T expected,
                                  uint64_t timeout_cycles,
                                  __gm__ int64_t *ctx) {
  detail::wait<T, cmp, Backoff>(reinterpret_cast<__gm__ T *>(remote), expected,
                                timeout_cycles, ctx);
  if (acquire) {
    detail::acquire_fence();
  }
}

template <typename T, int cmp, bool acquire, bool Backoff = false>
__aicore__ inline void wait_until_local(__gm__ T *address, T expected,
                                        uint64_t timeout_cycles,
                                        __gm__ int64_t *ctx) {
  detail::wait<T, cmp, Backoff>(address, expected, timeout_cycles, ctx);
  if (acquire) {
    detail::acquire_fence();
  }
}

template <typename T, int cmp, bool acquire>
__aicore__ inline bool test(uint64_t remote, T expected) {
  bool result = detail::compare(
      detail::load(reinterpret_cast<__gm__ T *>(remote), false), cmp, expected);
  if (result && acquire) {
    detail::acquire_fence();
  }
  return result;
}

template <typename T, int cmp, bool acquire>
__aicore__ inline bool test_local(__gm__ T *address, T expected) {
  bool result = detail::compare(detail::load(address, false), cmp, expected);
  if (result && acquire) {
    detail::acquire_fence();
  }
  return result;
}

} // namespace tl_ubmem
