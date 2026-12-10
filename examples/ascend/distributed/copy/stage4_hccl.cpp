// Minimal, self-contained HCCL UBMEM allocation for the original Stage4 ABI.
// This mirrors the allocation protocol (huge-page GM + COMM_PROTOCOL_UB_MEM),
// without importing or linking DeepGEMM.

#include <torch/extension.h>

#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>
#include <hcomm/hcomm_res.h>

#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace {

void check_acl(aclError status, const char *operation) {
  TORCH_CHECK(status == ACL_SUCCESS, operation, " failed with ACL error ", static_cast<int>(status));
}

void check_hccl(HcclResult status, const char *operation) {
  TORCH_CHECK(status == HCCL_SUCCESS, operation, " failed with HCCL error ", static_cast<int>(status),
              ": ", HcclGetErrorString(status));
}

struct Allocation {
  void *ptr = nullptr;
  HcclMemHandle mem = nullptr;
  std::vector<ChannelHandle> channels;
  std::vector<int64_t> peer_ptrs;
};

// HCCL 9.3 has no deregistration counterpart for HcclCommMemReg.  Keep the
// allocations and their mappings alive until process exit, as the original
// SymmBuffer pool does.
std::vector<std::shared_ptr<Allocation>> &allocations() {
  static auto *pool = new std::vector<std::shared_ptr<Allocation>>;
  return *pool;
}

std::tuple<torch::Tensor, std::vector<int64_t>> make_workspace(
    const std::string &group_name, int64_t rank, int64_t world, int64_t nbytes, int64_t device) {
  TORCH_CHECK(rank >= 0 && rank < world && nbytes > 0, "invalid Stage4 workspace arguments");
  HcclComm comm = nullptr;
  check_hccl(HcclCommGetHandleWithName(group_name.c_str(), &comm), "HcclCommGetHandleWithName");
  TORCH_CHECK(comm != nullptr, "HCCL returned a null communicator for ", group_name);

  auto allocation = std::make_shared<Allocation>();
  allocation->peer_ptrs.resize(world, 0);
  check_acl(aclrtMalloc(&allocation->ptr, nbytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
  check_acl(aclrtMemset(allocation->ptr, nbytes, 0, nbytes), "aclrtMemset");

  CommMem memory{};
  memory.type = COMM_MEM_TYPE_DEVICE;
  memory.addr = allocation->ptr;
  memory.size = nbytes;
  const std::string tag = "tilelang_stage4_workspace";
  check_hccl(HcclCommMemReg(comm, tag.c_str(), &memory, &allocation->mem), "HcclCommMemReg");
  allocation->peer_ptrs[rank] = reinterpret_cast<int64_t>(allocation->ptr);

  uint32_t *layers = nullptr;
  uint32_t num_layers = 0;
  check_hccl(HcclRankGraphGetLayers(comm, &layers, &num_layers), "HcclRankGraphGetLayers");
  TORCH_CHECK(num_layers > 0, "Stage4 UBMEM requires at least one network layer");
  const uint32_t layer = layers[num_layers > 1 ? 1 : 0];

  std::vector<HcclChannelDesc> descriptors;
  for (int64_t peer = 0; peer < world; ++peer) {
    if (peer == rank) {
      continue;
    }
    CommLink *links = nullptr;
    uint32_t num_links = 0;
    check_hccl(HcclRankGraphGetLinks(comm, layer, rank, peer, &links, &num_links), "HcclRankGraphGetLinks");
    bool found = false;
    for (uint32_t i = 0; i < num_links; ++i) {
      const auto &link = links[i];
      if (link.linkAttr.linkProtocol != COMM_PROTOCOL_UB_MEM) {
        continue;
      }
      HcclChannelDesc descriptor{};
      check_hccl(HcclChannelDescInit(&descriptor, 1), "HcclChannelDescInit");
      descriptor.remoteRank = peer;
      descriptor.channelProtocol = COMM_PROTOCOL_UB_MEM;
      descriptor.localEndpoint = link.srcEndpointDesc;
      descriptor.remoteEndpoint = link.dstEndpointDesc;
      descriptor.notifyNum = 3;
      descriptor.memHandles = &allocation->mem;
      descriptor.memHandleNum = 1;
      descriptors.push_back(descriptor);
      found = true;
      break;
    }
    TORCH_CHECK(found, "no COMM_PROTOCOL_UB_MEM link from rank ", rank, " to peer ", peer);
  }

  allocation->channels.resize(descriptors.size(), 0);
  check_hccl(HcclChannelAcquire(comm, COMM_ENGINE_AIV, descriptors.data(), descriptors.size(),
                                allocation->channels.data()), "HcclChannelAcquire");
  for (size_t i = 0; i < descriptors.size(); ++i) {
    uint32_t count = 0;
    CommMem *remote = nullptr;
    char **tags = nullptr;
    check_hccl(HcclChannelGetRemoteMems(comm, allocation->channels[i], &count, &remote, &tags),
               "HcclChannelGetRemoteMems");
    bool found = false;
    for (uint32_t j = 0; j < count; ++j) {
      if (tags != nullptr && tags[j] != nullptr && tag == tags[j]) {
        TORCH_CHECK(remote[j].size == static_cast<uint64_t>(nbytes), "peer workspace size mismatch");
        allocation->peer_ptrs[descriptors[i].remoteRank] = reinterpret_cast<int64_t>(remote[j].addr);
        found = true;
        break;
      }
    }
    TORCH_CHECK(found, "peer did not export ", tag);
  }
  TORCH_CHECK(allocation->peer_ptrs[rank] != allocation->peer_ptrs[1 - rank],
              "UBMEM peer mapping is identical to the local address");

  // The static pool owns the actual mapping.  The tensor deleter only retains
  // the lease, preventing accidental early reclamation through its views.
  auto tensor = torch::from_blob(
      allocation->ptr, {nbytes}, [allocation](void *) {},
      torch::TensorOptions().dtype(torch::kUInt8).device(torch::kPrivateUse1, device));
  allocations().push_back(allocation);
  return {tensor, allocation->peer_ptrs};
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("make_workspace", &make_workspace);
}
