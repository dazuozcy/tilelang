/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file lower_comm.cc
 * \brief Lower the tl.ascend_comm_* primitives (T.comm.*) into
 * tl_commrw:: extern calls after AutoSchedule.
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

namespace {

constexpr const char *kCommOpPrefix = "tl.ascend_comm_";
constexpr const char *kCommWrapperNamespace = "tl_commrw::";
// PrimFunc attribute set on kernels that contain CommRW calls.
constexpr const char *kAscendCommAttr = "tl.ascend_comm";

// Device-side argument count of each wrapper in
// src/tl_templates/ascend/commrw.h. The remaining arguments of the op are
// access_ptr regions that only exist for the scheduler and are dropped here.
const std::unordered_map<std::string, size_t> &CommWrapperArity() {
  static const std::unordered_map<std::string, size_t> arity = {
      {"write_nbi", 7},        {"read_nbi", 7}, {"notify", 5},
      {"write_notify_nbi", 8}, {"commit", 3},   {"drain", 3},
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
    // The wrappers report errors through Ctx.status, never through the value.
    Array<PrimExpr> args(op->args.begin(), op->args.begin() + it->second);
    args.insert(args.begin(), StringImm(kCommWrapperNamespace + primitive));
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
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.AscendLowerComm", AscendLowerComm);
}

} // namespace transform
} // namespace tl
} // namespace tvm
