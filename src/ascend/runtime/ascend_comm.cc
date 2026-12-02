/**
 * \file ascend_comm.cc
 * \brief Host side of the CommRW path: HCCL communicator, device memory
 * registration and AIV channel acquisition for ``T.comm.*`` kernels.
 *
 * Everything here is control-plane setup that runs once per process, never on
 * the launch path. The device side only ever sees the results: channel handles
 * (uint64) and the peers' device addresses, which the Python side packs into
 * the int64 ``Ctx`` tensor that the kernel reads (see
 * tilelang/ascend/language/comm.py::ctx_layout).
 *
 * The HCCL entry points are resolved lazily through
 * src/ascend/stubs/hccl.{h,cc}; libhccl itself is never linked.
 */

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ffi/string.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ascend/stubs/hccl.h"

namespace tvm {
namespace tl {
namespace ascend_comm {

using tvm::ffi::Array;
using tvm::ffi::Bytes;
using tvm::ffi::String;
using HcclAPI = tvm::tl::hccl::HcclAPI;

#if !defined(TILELANG_HAS_HCCL)

// Without the toolkit headers the struct layouts are unknown, so nothing can
// be handed to libhccl. The FFI surface stays so the Python side gets one
// clear message instead of a missing symbol; every entry point raises through
// HcclAPI::get().
Bytes RootInfo() {
  HcclAPI::get();
  return Bytes();
}
int64_t Create(int64_t rank, int64_t world, Array<Bytes> root_infos) {
  HcclAPI::get();
  return 0;
}
void Destroy(int64_t comm) {
  HcclAPI::get();
}
void RegisterMem(int64_t comm, String tag, int64_t addr, int64_t size) {
  HcclAPI::get();
}
Array<int64_t> AcquireChannels(int64_t comm, int64_t peer, int64_t num, Array<String> mem_tags) {
  HcclAPI::get();
  return {};
}
Array<int64_t> RemoteAddrs(int64_t comm, int64_t channel, Array<String> tags) {
  HcclAPI::get();
  return {};
}
Array<String> RemoteTags(int64_t comm, int64_t channel) {
  HcclAPI::get();
  return {};
}
String Describe(int64_t comm) {
  HcclAPI::get();
  return "";
}
Array<String> Links(int64_t comm, int64_t peer) {
  HcclAPI::get();
  return {};
}

#else // TILELANG_HAS_HCCL

// Opaque handle handed to Python as an int64.
struct CommState {
  HcclComm comm = nullptr;
  uint32_t rank = 0;
  uint32_t world = 0;

  struct Registration {
    std::string tag;
    void *addr = nullptr;
    size_t size = 0;
    HcclMemHandle handle = nullptr;
  };
  // In registration order; the tag is the exchange key on every rank.
  std::vector<Registration> registrations;
  // Every channel acquired so far. HcclChannelDestroy is not supported for the
  // AIV engine, so channels live until HcclCommDestroy.
  std::vector<ChannelHandle> channels;

  ~CommState() {
    if (comm != nullptr) {
      HcclAPI::get()->HcclCommDestroy_(comm);
    }
  }

  HcclMemHandle FindHandle(const std::string &tag) const {
    for (const Registration &reg : registrations) {
      if (reg.tag == tag) {
        return reg.handle;
      }
    }
    return nullptr;
  }
};

std::string HcclError(const char *api, HcclResult code) {
  std::ostringstream oss;
  oss << api << " failed with HcclResult " << static_cast<int>(code);
  switch (code) {
  case HCCL_E_PARA: oss << " (HCCL_E_PARA)"; break;
  case HCCL_E_PTR: oss << " (HCCL_E_PTR)"; break;
  case HCCL_E_MEMORY: oss << " (HCCL_E_MEMORY)"; break;
  case HCCL_E_INTERNAL: oss << " (HCCL_E_INTERNAL)"; break;
  case HCCL_E_NOT_SUPPORT: oss << " (HCCL_E_NOT_SUPPORT)"; break;
  case HCCL_E_NOT_FOUND: oss << " (HCCL_E_NOT_FOUND)"; break;
  case HCCL_E_UNAVAIL: oss << " (HCCL_E_UNAVAIL)"; break;
  case HCCL_E_RUNTIME: oss << " (HCCL_E_RUNTIME)"; break;
  case HCCL_E_DRV: oss << " (HCCL_E_DRV)"; break;
  case HCCL_E_NETWORK: oss << " (HCCL_E_NETWORK)"; break;
  default: break;
  }
  return oss.str();
}

#define HCCL_CHECK(expr)                                                       \
  do {                                                                         \
    HcclResult _ret = (expr);                                                  \
    if (_ret != HCCL_SUCCESS) {                                                \
      throw std::runtime_error(HcclError(#expr, _ret));                        \
    }                                                                          \
  } while (0)

CommState *FromHandle(int64_t handle) {
  auto *state = reinterpret_cast<CommState *>(static_cast<uintptr_t>(handle));
  if (state == nullptr) {
    throw std::runtime_error("invalid (closed) HCCL communicator handle");
  }
  return state;
}

Bytes RootInfo() {
  HcclRootInfo info{};
  HCCL_CHECK(HcclAPI::get()->HcclGetRootInfo_(&info));
  return Bytes(info.internal, sizeof(info.internal));
}

int64_t Create(int64_t rank, int64_t world, Array<Bytes> root_infos) {
  if (world < 1 || rank < 0 || rank >= world || static_cast<size_t>(world) != root_infos.size()) {
    throw std::runtime_error("CommGroup.create: rank/world/root_infos are inconsistent");
  }
  std::vector<HcclRootInfo> infos(static_cast<size_t>(world));
  for (int64_t i = 0; i < world; ++i) {
    const Bytes &src = root_infos[i];
    if (src.size() != sizeof(HcclRootInfo::internal)) {
      throw std::runtime_error("CommGroup.create: root info has an unexpected size");
    }
    // Through std::string: the small-bytes store confuses the overread check.
    const std::string raw(src);
    std::memcpy(infos[static_cast<size_t>(i)].internal, raw.data(), raw.size());
  }
  HcclCommConfig config{};
  HcclCommConfigInit(&config);
  config.hcclWorldRankID = static_cast<uint32_t>(rank);

  auto state = std::make_unique<CommState>();
  state->rank = static_cast<uint32_t>(rank);
  state->world = static_cast<uint32_t>(world);
  HcclAPI *api = HcclAPI::get();
  // Every rank must initialise from rank 0's root info (it names the server
  // all ranks meet at); the other entries are only sanity-checked above.
  HCCL_CHECK(api->HcclCommInitRootInfoConfig_(state->world, &infos[0], state->rank, &config, &state->comm));
  if (state->comm == nullptr) {
    throw std::runtime_error("HcclCommInitRootInfoConfig returned a null communicator");
  }
  uint32_t comm_rank = 0, comm_size = 0;
  HCCL_CHECK(api->HcclGetRankId_(state->comm, &comm_rank));
  HCCL_CHECK(api->HcclGetRankSize_(state->comm, &comm_size));
  if (comm_rank != state->rank || comm_size != state->world) {
    throw std::runtime_error("HCCL communicator has rank " + std::to_string(comm_rank) + " of " +
                             std::to_string(comm_size) + ", expected " + std::to_string(state->rank) + " of " +
                             std::to_string(state->world));
  }
  return reinterpret_cast<int64_t>(state.release());
}

void Destroy(int64_t comm) {
  if (comm != 0) {
    delete FromHandle(comm);
  }
}

void RegisterMem(int64_t comm, String tag, int64_t addr, int64_t size) {
  CommState *state = FromHandle(comm);
  if (tag.empty() || tag.size() > HCCL_RES_TAG_MAX_LEN) {
    throw std::runtime_error("CommGroup.register: tag must be 1..255 characters");
  }
  if (addr == 0 || size <= 0) {
    throw std::runtime_error("CommGroup.register(" + std::string(tag) + "): empty memory range");
  }
  if (state->FindHandle(tag) != nullptr) {
    throw std::runtime_error("CommGroup.register: tag `" + std::string(tag) + "` is already registered");
  }
  CommMem mem{};
  mem.type = COMM_MEM_TYPE_DEVICE;
  mem.addr = reinterpret_cast<void *>(static_cast<uintptr_t>(addr));
  mem.size = static_cast<uint64_t>(size);
  CommState::Registration reg;
  reg.tag = tag;
  reg.addr = mem.addr;
  reg.size = static_cast<size_t>(size);
  HCCL_CHECK(HcclAPI::get()->HcclCommMemReg_(state->comm, reg.tag.c_str(), &mem, &reg.handle));
  state->registrations.push_back(std::move(reg));
}

// Find the endpoint pair this rank uses to reach ``peer`` over ``protocol``.
// The returned link arrays are owned by the library and must be copied out.
bool FindLink(HcclComm comm, uint32_t rank, uint32_t peer, CommProtocol protocol, EndpointDesc &local,
              EndpointDesc &remote) {
  HcclAPI *api = HcclAPI::get();
  uint32_t *layers = nullptr, layer_num = 0;
  HCCL_CHECK(api->HcclRankGraphGetLayers_(comm, &layers, &layer_num));
  std::vector<uint32_t> layer_ids(layers, layers + layer_num);
  for (uint32_t layer : layer_ids) {
    CommLink *links = nullptr;
    uint32_t link_num = 0;
    HCCL_CHECK(api->HcclRankGraphGetLinks_(comm, layer, rank, peer, &links, &link_num));
    for (uint32_t i = 0; i < link_num; ++i) {
      if (links[i].linkAttr.linkProtocol == protocol) {
        local = links[i].srcEndpointDesc;
        remote = links[i].dstEndpointDesc;
        return true;
      }
    }
  }
  return false;
}

// One line per link the rank graph knows from ``rank`` to ``peer``, over
// every layer: "layer=<l> protocol=<p> hop=<h> src=<protocol>@<loc> dst=<...>".
std::vector<std::string> LinkLines(HcclAPI *api, HcclComm comm, uint32_t rank, uint32_t peer) {
  uint32_t *layers = nullptr, layer_num = 0;
  HCCL_CHECK(api->HcclRankGraphGetLayers_(comm, &layers, &layer_num));
  std::vector<std::string> result;
  auto describe_endpoint = [](const EndpointDesc &ep) {
    std::ostringstream oss;
    oss << static_cast<int>(ep.protocol) << "@";
    if (ep.loc.locType == ENDPOINT_LOC_TYPE_DEVICE) {
      oss << "dev" << ep.loc.device.devPhyId;
    } else if (ep.loc.locType == ENDPOINT_LOC_TYPE_HOST) {
      oss << "host" << ep.loc.host.id;
    } else {
      oss << "?" << static_cast<int>(ep.loc.locType);
    }
    return oss.str();
  };
  for (uint32_t l = 0; l < layer_num; ++l) {
    CommLink *links = nullptr;
    uint32_t link_num = 0;
    HcclResult ret = api->HcclRankGraphGetLinks_(comm, layers[l], rank, peer, &links, &link_num);
    if (ret != HCCL_SUCCESS) {
      result.push_back("layer=" + std::to_string(layers[l]) + " error=" + std::to_string(static_cast<int>(ret)));
      continue;
    }
    if (link_num == 0) {
      result.push_back("layer=" + std::to_string(layers[l]) + " no links");
    }
    for (uint32_t i = 0; i < link_num; ++i) {
      std::ostringstream oss;
      oss << "layer=" << layers[l] << " protocol=" << static_cast<int>(links[i].linkAttr.linkProtocol)
          << " hop=" << static_cast<int>(links[i].linkAttr.hop) << " src=" << describe_endpoint(links[i].srcEndpointDesc)
          << " dst=" << describe_endpoint(links[i].dstEndpointDesc);
      result.push_back(oss.str());
    }
  }
  return result;
}

Array<String> Links(int64_t comm, int64_t peer) {
  CommState *state = FromHandle(comm);
  Array<String> result;
  for (std::string &line : LinkLines(HcclAPI::get(), state->comm, state->rank, static_cast<uint32_t>(peer))) {
    result.push_back(std::move(line));
  }
  return result;
}

Array<int64_t> AcquireChannels(int64_t comm, int64_t peer, int64_t num, Array<String> mem_tags) {
  CommState *state = FromHandle(comm);
  if (num < 1 || peer < 0 || peer == state->rank || peer >= state->world) {
    throw std::runtime_error("CommGroup.acquire_channels: need num >= 1 and a peer in [0, world)");
  }
  HcclAPI *api = HcclAPI::get();

  // Memory exchanged with the peer when the channel is built. The handles
  // must outlive the HcclChannelAcquire call: the descriptors point here.
  std::vector<HcclMemHandle> handles;
  for (const String &tag : mem_tags) {
    HcclMemHandle handle = state->FindHandle(tag);
    if (handle == nullptr) {
      throw std::runtime_error("CommGroup.acquire_channels: tag `" + std::string(tag) + "` is not registered");
    }
    handles.push_back(handle);
  }

  const CommProtocol protocol = COMM_PROTOCOL_UB_CTP;
  EndpointDesc local{}, remote{};
  if (!FindLink(state->comm, state->rank, static_cast<uint32_t>(peer), protocol, local, remote)) {
    // Typically the two cards are not in the same UB domain (only PCIe between them).
    std::string lines;
    for (const std::string &line : LinkLines(api, state->comm, state->rank, static_cast<uint32_t>(peer))) {
      lines += " [" + line + "]";
    }
    throw std::runtime_error("CommGroup.acquire_channels: no UB_CTP link from rank " + std::to_string(state->rank) +
                             " to peer " + std::to_string(peer) + "; links:" + lines);
  }

  std::vector<HcclChannelDesc> descs(static_cast<size_t>(num));
  for (int64_t i = 0; i < num; ++i) {
    HcclChannelDesc &desc = descs[static_cast<size_t>(i)];
    HCCL_CHECK(HcclChannelDescInit(&desc, 1));
    desc.remoteRank = static_cast<uint32_t>(peer);
    desc.channelProtocol = protocol;
    desc.localEndpoint = local;
    desc.remoteEndpoint = remote;
    // Notification slots on the channel, as the toolkit's own AIV users do.
    desc.notifyNum = 3;
    desc.memHandles = handles.data();
    desc.memHandleNum = static_cast<uint32_t>(handles.size());
    desc.ubMemAttr.pathMode = 0;
  }

  std::vector<ChannelHandle> acquired(static_cast<size_t>(num), 0);
  HCCL_CHECK(api->HcclChannelAcquire_(state->comm, COMM_ENGINE_AIV, descs.data(), static_cast<uint32_t>(num),
                                      acquired.data()));
  Array<int64_t> result;
  for (ChannelHandle channel : acquired) {
    if (channel == 0) {
      throw std::runtime_error("CommGroup.acquire_channels: HcclChannelAcquire returned a null channel");
    }
    state->channels.push_back(channel);
    result.push_back(static_cast<int64_t>(channel));
  }
  return result;
}

// The (tag, address) list the peer exchanged on ``channel``. Index 0 is the
// HCCL-reserved HcclBuffer; registered memory follows in the peer's
// registration order, so look-ups go through the tag.
std::vector<std::pair<std::string, uint64_t>> GetRemoteMems(HcclComm comm, ChannelHandle channel) {
  uint32_t mem_num = 0;
  CommMem *mems = nullptr;
  char **tags = nullptr;
  HCCL_CHECK(HcclAPI::get()->HcclChannelGetRemoteMems_(comm, channel, &mem_num, &mems, &tags));
  std::vector<std::pair<std::string, uint64_t>> result;
  for (uint32_t i = 0; i < mem_num; ++i) {
    std::string tag = (tags != nullptr && tags[i] != nullptr) ? tags[i] : "";
    result.emplace_back(tag, reinterpret_cast<uint64_t>(mems[i].addr));
  }
  return result;
}

Array<int64_t> RemoteAddrs(int64_t comm, int64_t channel, Array<String> tags) {
  CommState *state = FromHandle(comm);
  auto remote = GetRemoteMems(state->comm, static_cast<ChannelHandle>(channel));
  Array<int64_t> result;
  for (const String &tag : tags) {
    int64_t addr = 0;
    for (const auto &entry : remote) {
      if (entry.first == tag) {
        addr = static_cast<int64_t>(entry.second);
        break;
      }
    }
    if (addr == 0) {
      throw std::runtime_error("CommGroup.remote_addr: the peer did not exchange a memory tagged `" +
                               std::string(tag) + "` on channel " + std::to_string(channel) +
                               " (register it on every rank before acquiring channels)");
    }
    result.push_back(addr);
  }
  return result;
}

Array<String> RemoteTags(int64_t comm, int64_t channel) {
  CommState *state = FromHandle(comm);
  Array<String> result;
  for (const auto &entry : GetRemoteMems(state->comm, static_cast<ChannelHandle>(channel))) {
    std::ostringstream oss;
    oss << entry.first << "@0x" << std::hex << entry.second;
    result.push_back(oss.str());
  }
  return result;
}

String Describe(int64_t comm) {
  CommState *state = FromHandle(comm);
  std::ostringstream oss;
  oss << "libhccl: " << HcclAPI::library_info() << ", rank " << state->rank << " of " << state->world
      << ", registrations:";
  for (const auto &reg : state->registrations) {
    oss << " " << reg.tag << "@" << std::hex << reinterpret_cast<uintptr_t>(reg.addr) << "+" << std::dec << reg.size;
  }
  oss << ", channels: " << state->channels.size();
  return oss.str();
}

#endif // TILELANG_HAS_HCCL

bool Available() { return HcclAPI::is_available(); }

String LibraryInfo() { return HcclAPI::library_info(); }

// Registered as tl.ascend.comm.<name>; wrapped in
// tilelang/ascend/distributed/_ffi_api.py.
TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.ascend.comm.available", Available);
  refl::GlobalDef().def("tl.ascend.comm.library_info", LibraryInfo);
  refl::GlobalDef().def("tl.ascend.comm.root_info", RootInfo);
  refl::GlobalDef().def("tl.ascend.comm.create", Create);
  refl::GlobalDef().def("tl.ascend.comm.destroy", Destroy);
  refl::GlobalDef().def("tl.ascend.comm.register_mem", RegisterMem);
  refl::GlobalDef().def("tl.ascend.comm.acquire_channels", AcquireChannels);
  refl::GlobalDef().def("tl.ascend.comm.remote_addrs", RemoteAddrs);
  refl::GlobalDef().def("tl.ascend.comm.remote_tags", RemoteTags);
  refl::GlobalDef().def("tl.ascend.comm.describe", Describe);
  refl::GlobalDef().def("tl.ascend.comm.links", Links);
}

} // namespace ascend_comm
} // namespace tl
} // namespace tvm
