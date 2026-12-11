/**
 * \file hccl.h
 * \brief Lazy symbol table for the HCCL host library (libhccl.so).
 *
 * TileLang's CommRW path (``T.comm.*``) needs a handful of HCCL host entry
 * points to build the communicator, register device memory and acquire AIV
 * channels. libtilelang must not carry a hard DT_NEEDED on libhccl.so (so it
 * still imports on machines without CANN), so the symbols are resolved with
 * dlopen()/dlsym() on first use, like src/ascend/stubs/ascendcl.{h,cc}.
 *
 * The struct layouts handed to libhccl (HcclCommConfig, HcclChannelDesc,
 * CommMem, ...) are taken from the toolkit headers of the same CANN the
 * library is loaded from. The build looks for ``hccl/hccl_channel.h`` and defines
 * TILELANG_HAS_HCCL when it finds it; without it the table is empty and
 * every call reports that tilelang was built without the HCCL headers.
 */

#pragma once

#include <cstdint>
#include <string>

#if defined(TILELANG_HAS_HCCL)
// The inline HcclChannelDescInit() in the HCCL headers fills the descriptor
// with memset_s, which lives in libsecurec.so. libtilelang must not need that
// library at load time, so every user of these headers routes that one call to
// the local bounded memset implemented in hccl.cc.
#define memset_s tl_hccl_memset_s
#include <hccl/hccl_comm.h>
#include <hccl/hccl_channel.h>
#include <hccl/hccl_rank_graph.h>
#undef memset_s
#endif

namespace tvm::tl::hccl {

/**
 * \brief Resolved libhccl.so entry points.
 *
 * Function pointer members have a trailing underscore to avoid collisions
 * with the libhccl exports of the same name.
 */
struct HcclAPI {
#if defined(TILELANG_HAS_HCCL)
  HcclResult (*HcclGetRootInfo_)(HcclRootInfo *rootInfo);
  HcclResult (*HcclCommInitRootInfoConfig_)(uint32_t nRanks,
                                            const HcclRootInfo *rootInfo,
                                            uint32_t rank,
                                            const HcclCommConfig *config,
                                            HcclComm *comm);
  HcclResult (*HcclGetRankId_)(HcclComm comm, uint32_t *rank);
  HcclResult (*HcclGetRankSize_)(HcclComm comm, uint32_t *rankSize);
  HcclResult (*HcclCommDestroy_)(HcclComm comm);
  HcclResult (*HcclCommMemReg_)(HcclComm comm, const char *memTag,
                                const CommMem *mem, HcclMemHandle *memHandle);
  HcclResult (*HcclRankGraphGetLayers_)(HcclComm comm, uint32_t **netLayers,
                                        uint32_t *netLayerNum);
  HcclResult (*HcclRankGraphGetLinks_)(HcclComm comm, uint32_t netLayer,
                                       uint32_t srcRank, uint32_t dstRank,
                                       CommLink **links, uint32_t *linkNum);
  HcclResult (*HcclChannelAcquire_)(HcclComm comm, CommEngine engine,
                                    const HcclChannelDesc *channelDescs,
                                    uint32_t channelNum,
                                    ChannelHandle *channels);
  HcclResult (*HcclChannelGetRemoteMems_)(HcclComm comm, ChannelHandle channel,
                                          uint32_t *memNum,
                                          CommMem **remoteMems,
                                          char ***memTags);
#endif

  /// Throws std::runtime_error naming the missing library, symbol or build
  /// option when the API cannot be used.
  static HcclAPI *get();
  /// Never throws.
  static bool is_available();
  /// Path of the loaded libhccl.so, or the reason it is unavailable.
  static std::string library_info();
};

} // namespace tvm::tl::hccl
