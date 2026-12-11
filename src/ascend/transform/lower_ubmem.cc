/*!
 * \file lower_ubmem.cc
 * \brief Lower T.symm UB_MEM direct operations after AutoSchedule.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/function.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <cstring>
#include <string>
#include <unordered_map>

#include "ascend/op/builtin.h"
#include "ascend/transform/ascend_pipe.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

constexpr const char *kUBMemOpPrefix = "tl.ascend_ubmem_";
constexpr const char *kUBMemWrapperNamespace = "tl_ubmem::";
constexpr const char *kAscendUBMemAttr = "tl.ascend_ubmem";

// Arity includes the final template tag, but excludes scheduler regions.
const std::unordered_map<std::string, size_t> &UBMemWrapperArity() {
  static const std::unordered_map<std::string, size_t> arity = {
      {"put", 4},         {"get", 4},
      {"load", 2},        {"load_local", 2},
      {"store", 3},       {"store_local", 3},
      {"wait_until", 5},  {"wait_until_local", 5},
      {"test", 3},        {"test_local", 3},
      {"fail_status", 4},
  };
  return arity;
}

class UBMemLowerer : public StmtExprMutator {
public:
  static PrimFunc Lower(PrimFunc func) {
    UBMemLowerer lowerer;
    Stmt body = lowerer(func->body);
    if (!lowerer.lowered_) {
      return func;
    }
    func.CopyOnWrite()->body = std::move(body);
    return WithAttrs(std::move(func), {{String(kAscendUBMemAttr), Integer(1)}});
  }

private:
  PrimExpr VisitExpr_(const CallNode *op) final {
    const auto callee = op->op.as<Op>();
    if (!callee || !IsAscendUBMemOp(callee.value())) {
      return StmtExprMutator::VisitExpr_(op);
    }
    const std::string op_name = callee.value()->name;
    const std::string primitive = op_name.substr(std::strlen(kUBMemOpPrefix));
    const auto &arity = UBMemWrapperArity();
    auto it = arity.find(primitive);
    ICHECK(it != arity.end())
        << "AscendLowerUBMem: no tl_ubmem:: wrapper for " << op_name;
    ICHECK_GE(op->args.size(), it->second)
        << "AscendLowerUBMem: " << op_name << " needs " << it->second
        << " device arguments including its tag, got " << op->args.size();
    const auto *tag = op->args.back().as<StringImmNode>();
    ICHECK(tag) << "AscendLowerUBMem: " << op_name
                << " expects a string template tag";
    std::string wrapper = kUBMemWrapperNamespace + primitive;
    if (!tag->value.empty()) {
      wrapper += "<" + tag->value + ">";
    }
    Array<PrimExpr> args(op->args.begin(), op->args.begin() + it->second - 1);
    args.insert(args.begin(), StringImm(wrapper));
    lowered_ = true;
    return Call(op->dtype, builtin::call_extern(), args, op->span);
  }

  bool lowered_{false};
};

} // namespace

namespace transform {

using namespace tirx::transform;

tvm::transform::Pass AscendLowerUBMem() {
  auto pass_func = [](PrimFunc f, const IRModule &, const PassContext &) {
    return UBMemLowerer::Lower(std::move(f));
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.AscendLowerUBMem", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.AscendLowerUBMem", AscendLowerUBMem);
}

} // namespace transform
} // namespace tl
} // namespace tvm
