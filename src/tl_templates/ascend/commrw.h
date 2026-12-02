/**
 * Copyright (c) 2026 TileLang contributors.
 *
 * Stateless AscendC wrappers over the CANN CommRW device API (``asc::asccomm``,
 * UB_CTP protocol) backing TileLang's ``T.comm.*`` primitives.
 *
 * Emission contract (see tilelang/ascend/language/comm.py):
 *   - every function runs on an AIV (inside ``T.Vector``) on the scalar stream;
 *   - channel handles and remote addresses arrive as ``uint64_t`` scalars that
 *     the DSL computed from the int64 ``Ctx`` tensor;
 *   - local data/flag buffers arrive as GM pointers from ``tl.access_ptr``;
 *   - a channel's queue indices live in GM behind the AIV data cache: every
 *     wrapper takes the channel's cross-AI-Core lock before it touches them
 *     and releases it afterwards (the release also publishes the indices for
 *     the next kernel launch), so any AIV may use any channel;
 *   - the trailing ``__gm__ int64_t* ctx`` records the first error in
 *     ``Ctx.status`` / ``Ctx.status_where`` so the host can read it back;
 *   - the 512-byte UB scratch is a caller-owned ``shared.dyn`` buffer.
 */

#pragma once

#include <cstdint>

#include "asccomm/asccomm.h"
#include "kernel_operator.h"
#include "tl_templates/ascend/dcache_bypass.h"

namespace tl_commrw {

// asccomm::init workspace requirement: >= 512 bytes, 32-byte aligned.
constexpr uint32_t kScratchBytes = 512;

// Ctx field indices in int64 elements; mirrors CTX_* in comm.py.
// ctx[0]: low 32 bits magic, high 32 bits layout version.
constexpr int32_t kCtxMagicAbi = 0;
constexpr int32_t kCtxStatus = 3;
constexpr int32_t kCtxStatusWhere = 4;
constexpr int64_t kCtxMagic = 0x544C434D; // "TLCM"
constexpr int64_t kCtxAbiVersion = 1;
constexpr int64_t kCtxMagicAbiValue = (kCtxAbiVersion << 32) | kCtxMagic;

// Error codes written to Ctx.status (0 means success).
constexpr int64_t kErrOpFailed = 1;     // a CommRW submission returned non-zero
constexpr int64_t kErrDrainTimeout = 2; // drain polled past its budget
constexpr int64_t kErrDrainFailed = 3;  // drain returned a CQE error
constexpr int64_t kErrWaitTimeout = 4;  // wait_flag timed out
// ctx[0] != kCtxMagicAbiValue: the kernel was built for another Ctx layout.
constexpr int64_t kErrBadCtx = 5;
constexpr int64_t kErrChannelLock = 6; // the channel's cross-AI-Core lock/unlock failed

// Detail codes in the low half of Ctx.status_where; op-specific details (a
// flag index, a CQE status) are small, so these cannot collide with them.
constexpr int32_t kDetailLockFailed = 0xFFFE;
constexpr int32_t kDetailUnlockFailed = 0xFFFF;

// Operation ids packed into the high half of Ctx.status_where.
constexpr int32_t kOpWrite = 1;
constexpr int32_t kOpRead = 2;
constexpr int32_t kOpNotify = 3;
constexpr int32_t kOpWriteNotify = 4;
constexpr int32_t kOpCommit = 5;
constexpr int32_t kOpDrain = 6;
constexpr int32_t kOpWait = 7;

// asccomm::drain uses this value to report a poll timeout.
constexpr int32_t kDrainTimeout = 0xFF;

__aicore__ inline void record_status(__gm__ int64_t *ctx, int64_t code,
                                     int32_t where) {
  // Keep the first error. Concurrent writers race benignly: any non-zero code
  // sticks, and the host only needs to know that something failed and where.
  if (tl::read_gm_bypass_dcache<int64_t>(ctx + kCtxStatus) == 0) {
    tl::write_gm_bypass_dcache<int64_t>(ctx + kCtxStatusWhere,
                                        static_cast<int64_t>(where));
    tl::write_gm_bypass_dcache<int64_t>(ctx + kCtxStatus, code);
  }
}

// A kernel compiled for another Ctx layout (or given a tensor that is not a
// Ctx) must not post CommRW work with garbage channels. Record the mismatch
// and skip the operation.
__aicore__ inline bool ctx_ok(__gm__ int64_t *ctx, int32_t where) {
  if (tl::read_gm_bypass_dcache<int64_t>(ctx + kCtxMagicAbi) ==
      kCtxMagicAbiValue) {
    return true;
  }
  record_status(ctx, kErrBadCtx, where);
  return false;
}

__aicore__ inline __gm__ uint8_t *to_gm(uint64_t addr) {
  return reinterpret_cast<__gm__ uint8_t *>(static_cast<uintptr_t>(addr));
}

// Scalar load of a Ctx word. The host writes Ctx before launch; the bypass
// keeps this on the same path as the status words.
__aicore__ inline uint64_t load_u64(__gm__ int64_t *ctx, int32_t index) {
  return static_cast<uint64_t>(tl::read_gm_bypass_dcache<int64_t>(ctx + index));
}

// Byte view of a typed GM pointer (the DSL passes the buffer's element type).
template <typename T>
__aicore__ inline __gm__ uint8_t *to_bytes(__gm__ T *ptr) {
  return reinterpret_cast<__gm__ uint8_t *>(ptr);
}

// Take the channel's cross-AI-Core lock. asccomm keeps the SQ/CQ indices in
// a GM ``ChannelEntity`` and updates them with plain loads and stores, so two
// AIVs must not interleave on one channel; ``unlock`` then writes the four
// counters through the data cache, which is what makes them visible to the
// next kernel launch (it may run on another core).
__aicore__ inline bool lock_channel(asc::asccomm<> &comm, uint64_t channel,
                                    __gm__ int64_t *ctx, int32_t where) {
  if (comm.lock(channel) == asc::HCOMM_SUCCESS) {
    return true;
  }
  record_status(ctx, kErrChannelLock, where | kDetailLockFailed);
  return false;
}

__aicore__ inline void unlock_channel(asc::asccomm<> &comm, uint64_t channel,
                                      __gm__ int64_t *ctx, int32_t where) {
  if (comm.unlock(channel) != asc::HCOMM_SUCCESS) {
    record_status(ctx, kErrChannelLock, where | kDetailUnlockFailed);
  }
}

// Copy ``len`` bytes from local GM ``src`` to remote address ``dst``.
template <typename T>
__aicore__ inline void write_nbi(uint64_t channel, uint64_t dst, __gm__ T *src,
                                 uint64_t len, bool commit, __gm__ int64_t *ctx,
                                 __ubuf__ uint8_t *scratch) {
  if (!ctx_ok(ctx, kOpWrite << 16)) {
    return;
  }
  asc::asccomm<> comm;
  comm.init(scratch, kScratchBytes);
  if (!lock_channel(comm, channel, ctx, kOpWrite << 16)) {
    return;
  }
  int32_t ret =
      commit ? comm.write_nbi<true>(channel, to_gm(dst), to_bytes(src), len)
             : comm.write_nbi<false>(channel, to_gm(dst), to_bytes(src), len);
  unlock_channel(comm, channel, ctx, kOpWrite << 16);
  if (ret != asc::HCOMM_SUCCESS) {
    record_status(ctx, kErrOpFailed, kOpWrite << 16);
  }
}

// Copy ``len`` bytes from remote address ``src`` into local GM ``dst``.
template <typename T>
__aicore__ inline void read_nbi(uint64_t channel, __gm__ T *dst, uint64_t src,
                                uint64_t len, bool commit, __gm__ int64_t *ctx,
                                __ubuf__ uint8_t *scratch) {
  if (!ctx_ok(ctx, kOpRead << 16)) {
    return;
  }
  asc::asccomm<> comm;
  comm.init(scratch, kScratchBytes);
  if (!lock_channel(comm, channel, ctx, kOpRead << 16)) {
    return;
  }
  int32_t ret =
      commit ? comm.read_nbi<true>(channel, to_bytes(dst), to_gm(src), len)
             : comm.read_nbi<false>(channel, to_bytes(dst), to_gm(src), len);
  unlock_channel(comm, channel, ctx, kOpRead << 16);
  if (ret != asc::HCOMM_SUCCESS) {
    record_status(ctx, kErrOpFailed, kOpRead << 16);
  }
}

// Post a 64-bit value to a remote flag word.
__aicore__ inline void notify(uint64_t channel, uint64_t dst, uint64_t value,
                              __gm__ int64_t *ctx, __ubuf__ uint8_t *scratch) {
  if (!ctx_ok(ctx, kOpNotify << 16)) {
    return;
  }
  asc::asccomm<> comm;
  comm.init(scratch, kScratchBytes);
  if (!lock_channel(comm, channel, ctx, kOpNotify << 16)) {
    return;
  }
  int32_t ret = comm.write_value_nbi<uint64_t>(channel, to_gm(dst), value);
  unlock_channel(comm, channel, ctx, kOpNotify << 16);
  if (ret != asc::HCOMM_SUCCESS) {
    record_status(ctx, kErrOpFailed, kOpNotify << 16);
  }
}

// Data write plus a 64-bit flag post in one submission. ``flag_dst`` must lie
// in the same remote registered memory as ``dst`` (asccomm requirement).
template <typename T>
__aicore__ inline void
write_notify_nbi(uint64_t channel, uint64_t dst, __gm__ T *src, uint64_t len,
                 uint64_t flag_dst, uint64_t value, __gm__ int64_t *ctx,
                 __ubuf__ uint8_t *scratch) {
  if (!ctx_ok(ctx, kOpWriteNotify << 16)) {
    return;
  }
  asc::asccomm<> comm;
  comm.init(scratch, kScratchBytes);
  if (!lock_channel(comm, channel, ctx, kOpWriteNotify << 16)) {
    return;
  }
  int32_t ret = comm.write_with_notify_nbi(channel, to_gm(dst), to_bytes(src), len, to_gm(flag_dst), value);
  unlock_channel(comm, channel, ctx, kOpWriteNotify << 16);
  if (ret != asc::HCOMM_SUCCESS) {
    record_status(ctx, kErrOpFailed, kOpWriteNotify << 16);
  }
}

// Ring the doorbell of ``channel`` so tasks posted with commit=false execute.
__aicore__ inline void commit(uint64_t channel, __gm__ int64_t *ctx,
                              __ubuf__ uint8_t *scratch) {
  if (!ctx_ok(ctx, kOpCommit << 16)) {
    return;
  }
  asc::asccomm<> comm;
  comm.init(scratch, kScratchBytes);
  if (!lock_channel(comm, channel, ctx, kOpCommit << 16)) {
    return;
  }
  int32_t ret = comm.commit(channel);
  unlock_channel(comm, channel, ctx, kOpCommit << 16);
  if (ret != asc::HCOMM_SUCCESS) {
    record_status(ctx, kErrOpFailed, kOpCommit << 16);
  }
}

// Block until every CQE-generating task posted on ``channel`` has completed.
// Like the posting wrappers this runs under the channel lock, so the CQ tail
// it advances is published as well.
__aicore__ inline void drain(uint64_t channel, __gm__ int64_t *ctx,
                             __ubuf__ uint8_t *scratch) {
  if (!ctx_ok(ctx, kOpDrain << 16)) {
    return;
  }
  asc::asccomm<> comm;
  comm.init(scratch, kScratchBytes);
  if (!lock_channel(comm, channel, ctx, kOpDrain << 16)) {
    return;
  }
  int32_t ret = comm.drain(channel);
  unlock_channel(comm, channel, ctx, kOpDrain << 16);
  if (ret == kDrainTimeout) {
    record_status(ctx, kErrDrainTimeout, kOpDrain << 16);
  } else if (ret != asc::HCOMM_SUCCESS) {
    record_status(ctx, kErrDrainFailed, (kOpDrain << 16) | (ret & 0xFFFF));
  }
}

// Form without the scratch, emitted by the AscendCommProfile pass once the
// kernel is scheduled and nothing has to be ordered any more.
__aicore__ inline void stamp(__gm__ int64_t *out, int32_t index) {
  out[index] = static_cast<int64_t>(AscendC::GetSystemCycle());
}

// Spin until ``flags[index] >= expected`` or ``timeout_cycles`` elapse (0
// disables the timeout). Flag reads bypass the dcache because the peer's
// communication engine writes the flag, not this core.
template <typename T>
__aicore__ inline void wait_flag(__gm__ T *flags, int32_t index,
                                 int64_t expected, uint64_t timeout_cycles,
                                 __gm__ int64_t *ctx) {
  if (!ctx_ok(ctx, kOpWait << 16)) {
    return;
  }
  static_assert(sizeof(T) == 8, "T.comm flags must be 64-bit elements");
  __gm__ int64_t *flag = reinterpret_cast<__gm__ int64_t *>(
      to_bytes(flags) + static_cast<int64_t>(index) * 8);
  uint64_t start = AscendC::GetSystemCycle();
  while (tl::read_gm_bypass_dcache<int64_t>(flag) < expected) {
    if (timeout_cycles != 0 &&
        (AscendC::GetSystemCycle() - start) > timeout_cycles) {
      record_status(ctx, kErrWaitTimeout, (kOpWait << 16) | (index & 0xFFFF));
      return;
    }
  }
}

} // namespace tl_commrw
