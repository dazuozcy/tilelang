/**
 * \file hccl.cc
 * \brief Implementation of the lazy HCCL host library (libhccl.so) loader.
 *
 * Mirrors src/ascend/stubs/ascendcl.cc:
 * - Resolve symbols via dlopen/dlsym on first use.
 * - Prefer symbols that are already loaded (e.g. by torch_npu) over opening
 *   another copy.
 * - Fall back to the CANN install roots when LD_LIBRARY_PATH is not set up.
 */

#include "ascend/stubs/hccl.h"

#include <dlfcn.h>

#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(TILELANG_HAS_HCCL)
// Declared by securec.h through the memset_s redirect in hccl.h; see the
// comment there.
extern "C" errno_t tl_hccl_memset_s(void *dest, size_t destMax, int c,
                                    size_t count) {
  if (dest == nullptr || destMax < count) {
    return ERANGE;
  }
  std::memset(dest, c, count);
  return EOK;
}
#endif

namespace tvm::tl::hccl {

namespace {

std::mutex api_mutex;
std::string missing_symbol;
void *loaded_handle = nullptr;

template <typename T> T GetSymbol(void *handle, const char *name) {
  (void)dlerror();
  void *sym = dlsym(handle, name);
  if (dlerror() != nullptr) {
    return nullptr;
  }
  return reinterpret_cast<T>(sym);
}

std::vector<std::string> LibPathCandidates() {
  std::vector<std::string> candidates;
  // Honors LD_LIBRARY_PATH (CANN's set_env.sh, or an explicit overlay).
  candidates.emplace_back("libhccl.so");

  for (const char *env : {"ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME",
                          "ASCEND_RUNTIME_LIBRARY_PATH"}) {
    const char *value = std::getenv(env);
    if (value != nullptr && value[0] != '\0') {
      candidates.push_back(std::string(value) + "/lib64/libhccl.so");
    }
  }
  candidates.emplace_back(
      "/usr/local/Ascend/ascend-toolkit/latest/lib64/libhccl.so");
  return candidates;
}

void *TryLoadLibHccl() {
  // Prefer an already-loaded copy (e.g. imported by torch_npu) over opening
  // another one.
  if (dlsym(RTLD_DEFAULT, "HcclGetRootInfo") != nullptr) {
    return RTLD_DEFAULT;
  }
  // Otherwise dlopen the library; the loader dedups by SONAME, so this also
  // finds a copy that is mapped under a different path.
  for (const std::string &path : LibPathCandidates()) {
    void *handle = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
    if (handle != nullptr) {
      loaded_handle = handle;
      return handle;
    }
  }
  return nullptr;
}

void *GetHandle() {
  static void *handle = TryLoadLibHccl();
  return handle;
}

HcclAPI CreateAPI() {
  HcclAPI api{};
#if defined(TILELANG_HAS_HCCL)
  void *handle = GetHandle();
  if (handle == nullptr) {
    return api;
  }
#define LOOKUP(symbol)                                                         \
  api.symbol##_ = GetSymbol<decltype(api.symbol##_)>(handle, #symbol);         \
  if (api.symbol##_ == nullptr) {                                              \
    if (missing_symbol.empty()) {                                              \
      missing_symbol = #symbol;                                                \
    }                                                                          \
    return HcclAPI{};                                                          \
  }

  LOOKUP(HcclGetRootInfo)
  LOOKUP(HcclCommInitRootInfoConfig)
  LOOKUP(HcclGetRankId)
  LOOKUP(HcclGetRankSize)
  LOOKUP(HcclCommDestroy)
  LOOKUP(HcclCommMemReg)
  LOOKUP(HcclRankGraphGetLayers)
  LOOKUP(HcclRankGraphGetLinks)
  LOOKUP(HcclChannelAcquire)
  LOOKUP(HcclChannelGetRemoteMems)
#undef LOOKUP
#else
  (void)api;
#endif
  return api;
}

} // namespace

bool HcclAPI::is_available() {
#if defined(TILELANG_HAS_HCCL)
  return GetHandle() != nullptr && missing_symbol.empty();
#else
  return false;
#endif
}

std::string HcclAPI::library_info() {
#if defined(TILELANG_HAS_HCCL)
  if (!is_available()) {
    return "libhccl.so not found";
  }
  Dl_info info{};
  if (dladdr(reinterpret_cast<void *>(
                 GetSymbol<void *>(GetHandle(), "HcclGetRootInfo")),
             &info) != 0 &&
      info.dli_fname != nullptr) {
    return info.dli_fname;
  }
  return "libhccl.so (path unknown)";
#else
  return "tilelang was built without the HCCL headers";
#endif
}

HcclAPI *HcclAPI::get() {
  static HcclAPI *singleton = []() {
    std::lock_guard<std::mutex> lock(api_mutex);
    return new HcclAPI(CreateAPI());
  }();
#if defined(TILELANG_HAS_HCCL)
  if (GetHandle() == nullptr) {
    throw std::runtime_error(
        "HCCL library (libhccl.so) not found. Install the Ascend CANN toolkit "
        "and source its set_env.sh (or import "
        "torch_npu first) before using TileLang's Ascend communication "
        "backend.");
  }
  if (!missing_symbol.empty()) {
    throw std::runtime_error(
        "libhccl.so was found but does not provide the required symbol `" +
        missing_symbol +
        "`. TileLang's Ascend communication backend requires a newer CANN "
        "toolkit.");
  }
  return singleton;
#else
  (void)singleton;
  throw std::runtime_error("tilelang was built without the HCCL headers. Set "
                           "ASCEND_HOME_PATH to a CANN toolkit that provides "
                           "hccl/hccl_channel.h and rebuild to use the Ascend "
                           "communication backend.");
#endif
}

} // namespace tvm::tl::hccl
