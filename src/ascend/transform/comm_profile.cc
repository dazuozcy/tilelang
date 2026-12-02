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
 * \file comm_profile.cc
 * \brief AscendCommProfile: bracket every ``tl_commrw::`` call of a
 * scheduled kernel with AIV cycle-counter stamps.
 *
 * Enabled by the pass config ``tl.ascend_comm_profile``, a ``String`` naming
 * the kernel's 2-D ``int64`` stamp parameter ``(blocks, words)``. The kernel
 * body itself carries no stamps. Runs right after AscendLowerComm, on the
 * final program order, so nothing can move a stamp away from the call it
 * brackets. Kernels without CommRW calls, and every kernel when the config is
 * absent, are returned unchanged.
 *
 * Word ``block * words + 2 * (site + num_sites * iter) + k`` of the stamp
 * parameter holds the cycle counter before (``k = 0``) or after (``k = 1``)
 * call ``site`` (numbered in program order) in iteration ``iter`` of the serial
 * loops enclosing it. ``iterations`` is the largest trip count over the sites
 * and ``words = 2 * num_sites * iterations``; the parameter must be at least
 * ``(grid blocks, words)``. The same layout, with each site's primitive and
 * loop extents, is recorded as the PrimFunc attribute
 * ``tl.ascend_comm_profile`` (dropped again by SplitHostDevice, which rebuilds
 * the device function, so it serves IR inspection and tests).
 */

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/function.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "op/builtin.h"
#include "support/check.h"

namespace tvm {
namespace tl {

using namespace tirx;
using ffi::Array;
using ffi::GetRef;
using ffi::Map;
using ffi::Optional;
using ffi::String;

namespace {

constexpr const char *kCommProfileConfig = "tl.ascend_comm_profile";
constexpr const char *kCommProfileAttr = "tl.ascend_comm_profile";
constexpr const char *kCommWrapperNamespace = "tl_commrw::";
constexpr const char *kStampWrapper = "tl_commrw::stamp";

// The loop extents and the stamp shape must be compile-time constants: the
// host sizes and slices the stamp tensor from them.
int64_t AsConstInt(const PrimExpr &expr) {
  const int64_t *value = as_const_int(expr);
  ICHECK(value) << "AscendCommProfile: expected a constant, got " << expr;
  return *value;
}

// A serial loop enclosing the call being visited.
struct SerialLoop {
  Var var;
  PrimExpr min;
  int64_t extent;
};

// One bracketed call, numbered in program order.
struct Site {
  std::string primitive;
  std::vector<int64_t> loop_extents;

  int64_t TripCount() const {
    int64_t trips = 1;
    for (int64_t extent : loop_extents) {
      trips *= extent;
    }
    return trips;
  }
};

class CommProfiler : public StmtExprMutator {
public:
  /*! \brief Bracket the CommRW calls of ``func``; returns it unchanged if it has none. */
  static PrimFunc Profile(PrimFunc func, const Buffer &stamp) {
    arith::Analyzer analyzer;
    CommProfiler profiler(stamp, &analyzer);
    // Two walks with the same loop / block tracking: the first numbers the
    // sites and their trip counts (the stamp index needs both), the second
    // emits the stamps.
    profiler(func->body);
    profiler.num_sites_ = static_cast<int64_t>(profiler.sites_.size());
    for (const Site &site : profiler.sites_) {
      profiler.iterations_ = std::max(profiler.iterations_, site.TripCount());
    }
    profiler.sites_.clear();
    profiler.emit_ = true;
    Stmt body = profiler(func->body);
    if (profiler.sites_.empty()) {
      return func;
    }
    func.CopyOnWrite()->body = std::move(body);
    return WithAttrs(std::move(func), {{String(kCommProfileAttr), profiler.Layout()}});
  }

private:
  CommProfiler(const Buffer &stamp, arith::Analyzer *analyzer)
      : stamp_(stamp), analyzer_(analyzer) {
    stamp_numel_ = 1;
    for (const PrimExpr &dim : stamp->shape) {
      stamp_numel_ *= AsConstInt(dim);
    }
  }

  // ``call_extern("void", "tl_commrw::<name>", ...)`` other than a stamp.
  static bool IsCommCall(const CallNode *call) {
    const auto callee = call->op.as<Op>();
    const auto *name = call->args.empty() ? nullptr : call->args[0].as<StringImmNode>();
    return callee && callee->same_as(builtin::call_extern()) && name &&
           std::string(name->value).rfind(kCommWrapperNamespace, 0) == 0 &&
           name->value != kStampWrapper;
  }

  // Linear index of the current iteration over the enclosing serial loops.
  PrimExpr IterExpr() const {
    PrimExpr iter = make_zero(DataType::Int(32));
    for (auto loop = loops_.rbegin(); loop != loops_.rend(); ++loop) {
      iter = iter * Integer(loop->extent) + (loop->var - loop->min);
    }
    return analyzer_->Simplify(iter);
  }

  // ``tl_commrw::stamp(Stamp, index)``; the pointer is taken like the
  // T.comm.stamp frontend does, with the whole buffer as its extent.
  Stmt MakeStamp(int site, int k, const PrimExpr &iter) const {
    const int64_t words = 2 * num_sites_ * iterations_;
    const PrimExpr block =
        block_var_.defined() ? PrimExpr(block_var_ * Integer(words)) : make_zero(DataType::Int(32));
    const PrimExpr index =
        block + 2 * (Integer(site) + Integer(num_sites_) * iter) + Integer(k);
    Call base(DataType::Handle(), tl::access_ptr(),
              {BufferLoad(stamp_, Array<PrimExpr>(stamp_->shape.size(), make_zero(DataType::Int(32)))),
               IntImm(DataType::Int(32), stamp_numel_), IntImm(DataType::Int(32), 3)});
    return Evaluate(Call(DataType::Void(), builtin::call_extern(),
                         {StringImm(kStampWrapper), base, Cast(DataType::Int(32), index)}));
  }

  Map<String, Any> Layout() const {
    Array<Array<Any>> sites;
    for (const Site &site : sites_) {
      Array<Integer> extents;
      for (int64_t extent : site.loop_extents) {
        extents.push_back(Integer(extent));
      }
      sites.push_back(Array<Any>{String(site.primitive), extents});
    }
    const int64_t words = 2 * num_sites_ * iterations_;
    ICHECK_LE(grid_blocks_ * words, stamp_numel_)
        << "AscendCommProfile: the stamp parameter '" << stamp_->name << "' needs "
        << grid_blocks_ << " x " << words << " int64 words (blocks x words), has "
        << stamp_numel_;
    Map<String, Any> layout;
    layout.Set("param", String(stamp_->name));
    layout.Set("num_sites", Integer(num_sites_));
    layout.Set("iterations", Integer(iterations_));
    layout.Set("words", Integer(words));
    layout.Set("sites", sites);  // per site: [primitive, loop extents]
    return layout;
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      const auto iv = op->node.as<IterVar>();
      if (iv && (*iv)->thread_tag == "blockIdx.x") {
        const Var saved_var = block_var_;
        block_var_ = (*iv)->var;
        grid_blocks_ = AsConstInt(op->value);
        Stmt body = StmtExprMutator::VisitStmt_(op);
        block_var_ = saved_var;
        return body;
      }
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  Stmt VisitStmt_(const ForNode *op) final {
    if (op->kind == ForKind::kParallel || op->kind == ForKind::kThreadBinding) {
      return StmtExprMutator::VisitStmt_(op);
    }
    loops_.push_back({op->loop_var, op->min, AsConstInt(analyzer_->Simplify(op->extent))});
    Stmt body = StmtExprMutator::VisitStmt_(op);
    loops_.pop_back();
    return body;
  }

  Stmt VisitStmt_(const EvaluateNode *op) final {
    const auto *call = op->value.as<CallNode>();
    if (!call || !IsCommCall(call)) {
      return StmtExprMutator::VisitStmt_(op);
    }
    Site site;
    site.primitive = std::string(call->args[0].as<StringImmNode>()->value)
                         .substr(std::strlen(kCommWrapperNamespace));
    for (const SerialLoop &loop : loops_) {
      site.loop_extents.push_back(loop.extent);
    }
    const int index = static_cast<int>(sites_.size());
    sites_.push_back(site);
    if (!emit_) {
      return GetRef<Stmt>(op);
    }
    const PrimExpr iter = IterExpr();
    return SeqStmt(Array<Stmt>{MakeStamp(index, 0, iter), GetRef<Stmt>(op), MakeStamp(index, 1, iter)});
  }

  Buffer stamp_;
  arith::Analyzer *analyzer_;
  int64_t stamp_numel_{1};
  int64_t grid_blocks_{1};
  bool emit_{false};
  int64_t num_sites_{0};
  int64_t iterations_{1};
  Var block_var_;
  std::vector<SerialLoop> loops_;
  std::vector<Site> sites_;
};

} // namespace

namespace transform {

using namespace tirx::transform;

tvm::transform::Pass AscendCommProfile() {
  auto pass_func = [](PrimFunc f, const IRModule &, const PassContext &ctx) {
    const Optional<String> param = ctx->GetConfig<String>(kCommProfileConfig, Optional<String>());
    if (!param.has_value()) {
      return f;
    }
    Buffer stamp;
    for (const auto &kv : f->buffer_map) {
      if (kv.second->name == param.value()) {
        stamp = kv.second;
      }
    }
    ICHECK(stamp.defined()) << "AscendCommProfile: the kernel has no parameter named '"
                            << param.value() << "' to receive the stamps";
    return CommProfiler::Profile(std::move(f), stamp);
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.AscendCommProfile", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.AscendCommProfile", AscendCommProfile);
}

} // namespace transform
} // namespace tl
} // namespace tvm
