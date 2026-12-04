/**
 * Copyright (c) 2026 TileLang contributors.
 *
 * The CommRW narrow waist: one stateless wrapper per interface of the CANN
 * CommRW device API (``asc::asccomm``), with the same parameters.
 *
 * Contract with ``tilelang/ascend/language/comm.py`` (``T.comm.*``):
 *   - every wrapper runs on an AIV on the scalar stream;
 *   - ``comm`` is the object ``tl_commrw::init`` returned at the AIV entry,
 *     bound once to the kernel's UB workspace;
 *   - a channel is a ``uint64_t`` handle, a remote address a ``uint64_t``, and
 *     local data arrives as GM pointers from ``tl.access_ptr``;
 *   - every template argument is a compile-time constant spelled out by
 *     AscendLowerComm, so one wrapper call is exactly one CommRW template
 *     instantiation and nothing else is generated around it.
 *
 * The wrappers add no lock, check or state of their own: ``lock`` / ``unlock``
 * are interfaces like the others and the compiler emits them where a channel
 * is shared, and a return code is only looked at when the kernel stores it.
 */
#pragma once
#include "asccomm/asccomm.h"
#include "kernel_operator.h"
#include "tl_templates/ascend/dcache_bypass.h"
#include <cstdint>
namespace tl_commrw {

// UB bytes the URMA back end needs for its workspace (asccomm::init).
constexpr uint32_t kWorkspaceBytes = 512;
// UB bytes one batch handle needs (asccomm::make_batch_handle).
constexpr uint32_t kBatchWorkspaceBytes = 256;

using BatchHandle = asc::batch_handle<uint64_t>;

// WQE control fields of one task, as a compile-time value:
// tl_commrw::cfg<odr, fence, se, cqe, inline_en>.
template <uint32_t odr, bool fence, bool se, bool cqe, bool inline_en>
inline constexpr asc::wqe_entry cfg{odr, fence, se, cqe, inline_en};

__aicore__ inline GM_ADDR to_gm(uint64_t addr) {
  return reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(addr));
}

template <typename T> __aicore__ inline GM_ADDR to_bytes(__gm__ T *ptr) {
  return reinterpret_cast<GM_ADDR>(ptr);
}

// -------------------------------------------------------------------------------------------
// Comm object
// -------------------------------------------------------------------------------------------

// Bind the workspace once, at the AIV entry. Every later call takes the result.
template <asc::CommProtocol protocol = asc::COMM_PROTOCOL_UB_CTP>
__aicore__ inline asc::asccomm<protocol> init(__ubuf__ uint8_t *workspace) {
  asc::asccomm<protocol> comm;
  comm.init(workspace, kWorkspaceBytes);
  return comm;
}

// -------------------------------------------------------------------------------------------
// Channel: one wrapper per CommRW interface, same parameters
// -------------------------------------------------------------------------------------------

template <asc::CommProtocol protocol>
__aicore__ inline int32_t lock(asc::asccomm<protocol> &comm, uint64_t channel) {
  return comm.lock(channel);
}

template <asc::CommProtocol protocol>
__aicore__ inline int32_t unlock(asc::asccomm<protocol> &comm,
                                 uint64_t channel) {
  return comm.unlock(channel);
}

template <bool commit, auto const &config, asc::CommProtocol protocol,
          typename T>
__aicore__ inline int32_t write(asc::asccomm<protocol> &comm, uint64_t channel,
                                uint64_t dst, __gm__ T *src, uint64_t len) {
  return comm.template write_nbi<commit, PIPE_S, PIPE_MTE3, config>(
      channel, to_gm(dst), to_bytes(src), len);
}

template <bool commit, auto const &config, asc::CommProtocol protocol,
          typename T>
__aicore__ inline int32_t read(asc::asccomm<protocol> &comm, uint64_t channel,
                               __gm__ T *dst, uint64_t src, uint64_t len) {
  return comm.template read_nbi<commit, PIPE_S, PIPE_MTE3, config>(
      channel, to_bytes(dst), to_gm(src), len);
}

// The value travels in the WQE, so CommRW requires inline data for this
// interface.
template <typename T, bool commit, auto const &config,
          asc::CommProtocol protocol>
__aicore__ inline int32_t write_value(asc::asccomm<protocol> &comm,
                                      uint64_t channel, uint64_t dst, T value) {
  return comm.template write_value_nbi<T, commit, PIPE_S, PIPE_MTE3, config>(
      channel, to_gm(dst), value);
}

template <bool commit, auto const &config, asc::CommProtocol protocol,
          typename T>
__aicore__ inline int32_t
write_with_notify(asc::asccomm<protocol> &comm, uint64_t channel, uint64_t dst,
                  __gm__ T *src, uint64_t len, uint64_t notify_dst,
                  uint64_t notify_value) {
  return comm.template write_with_notify_nbi<commit, PIPE_S, PIPE_MTE3, config>(
      channel, to_gm(dst), to_bytes(src), len, to_gm(notify_dst), notify_value);
}

template <asc::asccomm_reduce_op reduce_op, bool commit, auto const &config,
          asc::CommProtocol protocol, typename T>
__aicore__ inline int32_t write_reduce(asc::asccomm<protocol> &comm,
                                       uint64_t channel, uint64_t dst,
                                       __gm__ T *src, uint64_t count) {
  return comm.template write_reduce_nbi<T, reduce_op, commit, PIPE_S, PIPE_MTE3,
                                        config>(channel, to_gm(dst),
                                                to_bytes(src), count);
}

template <typename T, bool commit, auto const &config,
          asc::CommProtocol protocol, typename F>
__aicore__ inline int32_t atomic_faa(asc::asccomm<protocol> &comm,
                                     uint64_t channel, uint64_t dst,
                                     __gm__ F *fetch, T value) {
  return comm.template atomic_faa_nbi<T, commit, PIPE_S, PIPE_MTE3, config>(
      channel, to_gm(dst), to_bytes(fetch), value);
}

template <typename T, bool commit, auto const &config,
          asc::CommProtocol protocol, typename F>
__aicore__ inline int32_t atomic_cas(asc::asccomm<protocol> &comm,
                                     uint64_t channel, uint64_t dst,
                                     __gm__ F *fetch, T compare, T swap) {
  return comm.template atomic_cas_nbi<T, commit, PIPE_S, PIPE_MTE3, config>(
      channel, to_gm(dst), to_bytes(fetch), compare, swap);
}

template <asc::CommProtocol protocol>
__aicore__ inline int32_t commit(asc::asccomm<protocol> &comm,
                                 uint64_t channel) {
  return comm.commit(channel);
}

template <asc::CommProtocol protocol>
__aicore__ inline int32_t drain(asc::asccomm<protocol> &comm,
                                uint64_t channel) {
  return comm.drain(channel);
}

// -------------------------------------------------------------------------------------------
// Batch handle: the same interfaces through a batch handle
// -------------------------------------------------------------------------------------------

template <asc::CommProtocol protocol>
__aicore__ inline BatchHandle
make_batch_handle(asc::asccomm<protocol> &comm, uint64_t channel,
                  __ubuf__ uint8_t *workspace, uint64_t remote_addr,
                  uint64_t local_addr) {
  return comm.make_batch_handle(channel, workspace, kBatchWorkspaceBytes,
                                to_gm(remote_addr), to_gm(local_addr));
}

// For a single-channel batch handle CommRW's get_handle_ref returns the handle
// itself; the selection only matters for multi-channel handles.
template <asc::CommProtocol protocol>
__aicore__ inline BatchHandle &
get_handle_ref(asc::asccomm<protocol> &comm, BatchHandle &batch,
               uint32_t channel_idx, uint64_t remote_addr) {
  return comm.template get_handle_ref(batch, channel_idx, to_gm(remote_addr));
}

template <auto const &config, asc::CommProtocol protocol, typename T>
__aicore__ inline int32_t write(asc::asccomm<protocol> &comm,
                                BatchHandle &batch, uint64_t dst, __gm__ T *src,
                                uint64_t len) {
  return comm.template write_nbi<config>(batch, to_gm(dst), to_bytes(src),
                                         static_cast<uint32_t>(len));
}

template <auto const &config, asc::CommProtocol protocol, typename T>
__aicore__ inline int32_t read(asc::asccomm<protocol> &comm, BatchHandle &batch,
                               __gm__ T *dst, uint64_t src, uint64_t len) {
  return comm.template read_nbi<config>(batch, to_bytes(dst), to_gm(src),
                                        static_cast<uint32_t>(len));
}

template <asc::CommProtocol protocol>
__aicore__ inline int32_t batch_commit(asc::asccomm<protocol> &comm,
                                       BatchHandle &batch) {
  return comm.batch_commit(batch);
}

template <asc::CommProtocol protocol>
__aicore__ inline int32_t drain(asc::asccomm<protocol> &comm,
                                BatchHandle &batch) {
  return comm.drain(batch);
}

// -------------------------------------------------------------------------------------------
// Not a CommRW interface: local polling of a 64-bit flag word a peer wrote
// -------------------------------------------------------------------------------------------

// Spin until ``flags[index] >= expected``; false once ``timeout_cycles``
// elapsed (0: no bound). The flag must be read behind the AIV data cache.
template <typename T>
__aicore__ inline bool wait_flag(__gm__ T *flags, int64_t index,
                                 int64_t expected, uint64_t timeout_cycles) {
  static_assert(sizeof(T) == 8, "T.comm flags must be 64-bit elements");
  __gm__ int64_t *flag = reinterpret_cast<__gm__ int64_t *>(flags) + index;
  uint64_t start = AscendC::GetSystemCycle();
  while (tl::read_gm_bypass_dcache<int64_t>(flag) < expected) {
    if (timeout_cycles != 0 &&
        (AscendC::GetSystemCycle() - start) > timeout_cycles) {
      return false;
    }
  }
  return true;
}

} // namespace tl_commrw
