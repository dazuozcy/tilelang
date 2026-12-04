/*!
 * \file lower_comm.cc
 * \brief Lower the CommRW narrow waist (tl.ascend_comm_*, T.comm.*) into
 * tl_commrw:: calls after AutoSchedule.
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
#include "op/builtin.h"
#include "support/check.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

constexpr const char *kCommOpPrefix = "tl.ascend_comm_";
constexpr const char *kCommWrapperNamespace = "tl_commrw::";
// PrimFunc attribute set on kernels that contain CommRW calls.
constexpr const char *kAscendCommAttr = "tl.ascend_comm";

// Number of arguments each op passes to its wrapper in
// src/tl_templates/ascend/commrw.h, followed by its string template tag. An
// op stores ``<wrapper arguments>, <access_ptr regions>, <tag>``; the regions
// only exist for the scheduler and are dropped here.
const std::unordered_map<std::string, size_t> &CommWrapperArity() {
  static const std::unordered_map<std::string, size_t> arity = {
      {"init", 2},
      {"lock", 3},
      {"unlock", 3},
      {"write", 6},
      {"read", 6},
      {"write_value", 5},
      {"write_with_notify", 8},
      {"write_reduce", 6},
      {"atomic_faa", 6},
      {"atomic_cas", 7},
      {"commit", 3},
      {"drain", 3},
      {"make_batch_handle", 6},
      {"get_handle_ref", 5},
      {"batch_commit", 3},
      {"wait_flag", 5},
  };
  return arity;
}

class CommLowerer : public StmtExprMutator {
public:
  /*! \brief Lower ``func``; returns it unchanged unless it holds CommRW ops. */
  static PrimFunc Lower(PrimFunc func) {
    CommLowerer lowerer;
    Stmt body = lowerer(func->body);
    if (!lowerer.lowered_) {
      return func;
    }
    func.CopyOnWrite()->body = std::move(body);
    return WithAttrs(std::move(func), {{String(kAscendCommAttr), Integer(1)}});
  }

private:
  PrimExpr VisitExpr_(const CallNode *op) final {
    const auto callee = op->op.as<Op>();
    if (!callee || !IsAscendCommOp(callee.value())) {
      return StmtExprMutator::VisitExpr_(op);
    }
    const std::string op_name = callee.value()->name;
    const std::string primitive = op_name.substr(std::strlen(kCommOpPrefix));
    const auto &arity = CommWrapperArity();
    auto it = arity.find(primitive);
    ICHECK(it != arity.end())
        << "AscendLowerComm: no tl_commrw:: wrapper for op " << op_name;
    ICHECK_GE(op->args.size(), it->second)
        << "AscendLowerComm: " << op_name << " needs " << it->second
        << " device arguments, got " << op->args.size();
    // The op ends with its template tag, after the scheduler's regions; the
    // value of the call is kept when the kernel stores the return code.
    const auto *tag = op->args.back().as<StringImmNode>();
    ICHECK(tag) << "AscendLowerComm: " << op_name
                << " expects a string template tag";
    std::string wrapper = kCommWrapperNamespace + primitive;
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

tvm::transform::Pass AscendLowerComm() {
  auto pass_func = [](PrimFunc f, const IRModule &, const PassContext &) {
    return CommLowerer::Lower(std::move(f));
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.AscendLowerComm", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.AscendLowerComm", AscendLowerComm);
}

} // namespace transform
} // namespace tl
} // namespace tvm
