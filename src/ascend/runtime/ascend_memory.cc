/**
 * \file ascend_memory.cc
 * \brief Owning ACL allocations for symmetric communication buffers.
 */

#include <tvm/ffi/container/shape.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/logging.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "ascend/stubs/ascendcl.h"

namespace tvm {
namespace tl {
namespace ascend_comm {

namespace {

using tvm::tl::ascendcl::AscendCLAPI;

// aclrtMemMallocPolicy::ACL_MEM_MALLOC_HUGE_FIRST in CANN 9.3. The stub
// intentionally does not include CANN headers, so preserve the C ABI value.
constexpr int32_t kAclMemMallocHugeFirst = 0;

std::runtime_error AclError(const char *operation, int32_t status) {
  std::string message = std::string(operation) + " failed with ACL error " +
                        std::to_string(status);
  if (const char *detail = aclGetRecentErrMsg(); detail != nullptr) {
    message += ": ";
    message += detail;
  }
  return std::runtime_error(message);
}

void AclCheck(int32_t status, const char *operation) {
  if (status != 0) {
    throw AclError(operation, status);
  }
}

// aclrtFree uses the current device context. This best-effort helper is also
// used by tensor destruction, where an error cannot be propagated safely.
int32_t FreeOnDevice(AscendCLAPI *api, void *ptr, int32_t device) noexcept {
  int32_t previous = 0;
  int32_t status = api->aclrtGetDevice_(&previous);
  if (status != 0) {
    return status;
  }
  if (previous != device) {
    status = api->aclrtSetDevice_(device);
    if (status != 0) {
      return status;
    }
  }
  status = api->aclrtFree_(ptr);
  if (previous != device) {
    const int32_t restore_status = api->aclrtSetDevice_(previous);
    if (status == 0) {
      status = restore_status;
    }
  }
  return status;
}

struct AclHugeFirstNDAlloc {
  void AllocData(DLTensor *tensor, int64_t device, bool zero) {
    tensor->data = nullptr;
    AscendCLAPI *api = AscendCLAPI::get();
    const int32_t target = static_cast<int32_t>(device);
    int32_t previous = 0;
    AclCheck(api->aclrtGetDevice_(&previous), "aclrtGetDevice");
    if (previous != target) {
      AclCheck(api->aclrtSetDevice_(target), "aclrtSetDevice");
    }

    void *ptr = nullptr;
    const size_t nbytes = ffi::GetDataSize(*tensor);
    const char *operation = "aclrtMalloc(ACL_MEM_MALLOC_HUGE_FIRST)";
    int32_t operation_status =
        api->aclrtMalloc_(&ptr, nbytes, kAclMemMallocHugeFirst);
    if (operation_status == 0 && ptr != nullptr && zero) {
      operation = "aclrtMemset";
      operation_status = api->aclrtMemset_(ptr, nbytes, 0, nbytes);
    }
    const int32_t restore_status =
        previous == target ? 0 : api->aclrtSetDevice_(previous);
    if (operation_status != 0 || ptr == nullptr) {
      if (ptr != nullptr) {
        FreeOnDevice(api, ptr, target);
      }
      if (operation_status != 0) {
        throw AclError(operation, operation_status);
      }
      throw std::runtime_error(
          "aclrtMalloc(ACL_MEM_MALLOC_HUGE_FIRST) returned a null pointer");
    }
    if (restore_status != 0) {
      FreeOnDevice(api, ptr, target);
      throw AclError("aclrtSetDevice(restore after allocation)", restore_status);
    }
    tensor->data = ptr;
  }

  void FreeData(DLTensor *tensor) noexcept {
    if (tensor->data == nullptr) {
      return;
    }
    AscendCLAPI *api = AscendCLAPI::get_or_null();
    if (!AscendCLAPI::is_available() || api->aclrtGetDevice_ == nullptr ||
        api->aclrtSetDevice_ == nullptr || api->aclrtFree_ == nullptr) {
      // This can only happen during abnormal library teardown. Leaking is safer
      // than calling through an unavailable runtime or throwing from a deleter.
      return;
    }
    const int32_t status = FreeOnDevice(
        api, tensor->data, static_cast<int32_t>(tensor->device.device_id));
    tensor->data = nullptr;
    if (status != 0) {
      LOG(WARNING) << "aclrtFree for a huge-first communication buffer failed "
                      "with ACL error "
                   << status;
    }
  }
};

size_t CheckedAllocationSize(const ffi::Shape &shape, DLDataType dtype) {
  uint64_t numel = 1;
  for (int64_t extent : shape) {
    if (extent < 0) {
      throw std::runtime_error("huge-first allocation shape must be non-negative");
    }
    const uint64_t dim = static_cast<uint64_t>(extent);
    if (dim != 0 && numel > std::numeric_limits<uint64_t>::max() / dim) {
      throw std::runtime_error("huge-first allocation element count overflows");
    }
    numel *= dim;
  }

  const bool byte_bool = dtype.code == kDLUInt && dtype.bits == 1 && dtype.lanes == 1;
  const uint64_t bits = static_cast<uint64_t>(dtype.bits) * dtype.lanes;
  if (bits == 0 || (!byte_bool && numel > (std::numeric_limits<uint64_t>::max() - 7) / bits)) {
    throw std::runtime_error("huge-first allocation byte size overflows");
  }
  const uint64_t nbytes = byte_bool ? numel : (numel * bits + 7) / 8;
  if (nbytes == 0) {
    throw std::runtime_error("huge-first communication buffers must be non-empty");
  }
  if (nbytes > std::numeric_limits<size_t>::max()) {
    throw std::runtime_error("huge-first allocation does not fit in size_t");
  }
  return static_cast<size_t>(nbytes);
}

} // namespace

// Return an owning tvm_ffi Tensor. torch.from_dlpack transfers the same lease
// to PyTorch, so views and external RegisteredBuffer objects keep the ACL
// allocation alive without a process-global raw-pointer pool.
ffi::Tensor AllocHugeFirst(ffi::Shape shape, DLDataType dtype, int64_t device, bool zero) {
  if (device < 0 || device > std::numeric_limits<int32_t>::max()) {
    throw std::runtime_error("huge-first allocation device must be a non-negative int32");
  }
  CheckedAllocationSize(shape, dtype);
  const DLDevice dl_device{kDLExtDev, static_cast<int32_t>(device)};
  return ffi::Tensor::FromNDAlloc(AclHugeFirstNDAlloc{}, shape, dtype, dl_device, device, zero);
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.ascend.comm.alloc_huge_first", AllocHugeFirst);
}

} // namespace ascend_comm
} // namespace tl
} // namespace tvm
