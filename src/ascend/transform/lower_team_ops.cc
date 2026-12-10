/*!
 * \file lower_team_ops.cc
 * \brief Expand the Rank layer of the communication DSL (tl.ascend_team_*:
 * T.put, T.get, ... inside `with T.team_scope(...)`) into the CommRW narrow
 * waist (tl.ascend_comm_*) before the scheduler runs.
 *
 * Like tl.tileop.copy, a Rank-layer call is one node whose primitive the
 * backend picks; the node carries the narrow-waist op's wrapper arguments, the
 * scheduler regions and its template tags (see op/builtin.h). This pass makes
 * the compile-time decisions of the design:
 *   - transfers are queued (commit = false) and one doorbell is rung at the end
 *     of the enclosing loop iteration, by T.flush, or before the next T.wait /
 *     T.drain, whichever comes first;
 *   - lock / unlock are inserted around the transfers queued to a channel only
 *     when several programs drive that channel;
 *   - a drain names the regions posted to its channel since the previous
 *     drain, so the scheduler keeps them live until then.
 */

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
#include <unordered_map>
#include <vector>

#include "ascend/op/builtin.h"
#include "ascend/transform/ascend_pipe.h"
#include "op/builtin.h"
#include "support/check.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

constexpr const char *kTeamOpPrefix = "tl.ascend_team_";
constexpr const char *kCommOpPrefix = "tl.ascend_comm_";

constexpr const char *kAnnTag = "tl.team.tag";
constexpr const char *kAnnProtocol = "tl.team.protocol";
constexpr const char *kAnnNArgs = "tl.team.nargs";
constexpr const char *kAnnInflight = "tl.team.inflight";
constexpr const char *kAnnShared = "tl.team.shared";

// tl.access_ptr(base, extent, access_mask): read-write for a scheduler region.
constexpr int kReadWriteMask = 3;

bool IsAscendTeamOp(const Op &op) {
  return std::string(op->name).rfind(kTeamOpPrefix, 0) == 0;
}

const StringImm GetTag(const CallNode *call, const char *key) {
  auto it = call->annotations.find(key);
  ICHECK(it != call->annotations.end())
      << "AscendExpandTeamOps: node lacks annotation " << key;
  const auto *tag = (*it).second.as<StringImmNode>();
  ICHECK(tag) << "AscendExpandTeamOps: annotation " << key
              << " must be a string";
  return GetRef<StringImm>(tag);
}

int GetIntAnn(const CallNode *call, const char *key) {
  auto it = call->annotations.find(key);
  ICHECK(it != call->annotations.end())
      << "AscendExpandTeamOps: node lacks annotation " << key;
  const auto *value = (*it).second.as<IntImmNode>();
  ICHECK(value) << "AscendExpandTeamOps: annotation " << key
                << " must be an integer";
  return static_cast<int>(value->value);
}

/*! \brief What a program has done on one channel since the last doorbell. */
struct ChannelState {
  bool pending{false}; // transfers are queued, the doorbell was not rung
  bool locked{false};  // the program holds the channel's lock
  uint64_t order{0};   // first use of the channel: flush order
  PrimExpr comm;       // the T.comm.init object every call takes
  String protocol;     // template argument of commit / lock / unlock / drain
  Array<PrimExpr> inflight; // regions posted since the channel's last drain
  PrimExpr channel;         // the channel handle, the argument of its ops
};

using ChannelKey = PrimExpr;
using State = std::unordered_map<ChannelKey, ChannelState, StructuralHash,
                                 StructuralEqual>;

class TeamExpander : public StmtMutator {
public:
  /*! \brief Expand ``func``; returns it unchanged unless it holds Rank-layer
   * nodes. */
  static PrimFunc Expand(PrimFunc func) {
    TeamExpander expander;
    State state;
    Stmt body = expander.ExpandStmt(func->body, state);
    if (!expander.expanded_) {
      return func;
    }
    std::vector<Stmt> tail;
    expander.FlushAll(state, &tail);
    if (!tail.empty()) {
      body = Append(body, tail);
    }
    bool leftover = false;
    PostOrderVisit(body, [&](const ObjectRef &node) {
      if (const auto op = node.as<Op>(); op && IsAscendTeamOp(op.value())) {
        leftover = true;
      }
    });
    ICHECK(!leftover) << "AscendExpandTeamOps: a Rank-layer node is inside a "
                         "statement the pass does not traverse";
    func.CopyOnWrite()->body = std::move(body);
    return func;
  }

private:
  // ----------------------------------------------------------------------------------------
  // Statement walk: the state flows along a statement sequence; a loop body or
  // an if-branch gets a fresh state and its queue is flushed at its end.
  // ----------------------------------------------------------------------------------------

  Stmt ExpandStmt(const Stmt &stmt, State &state) {
    if (const auto *seq = stmt.as<SeqStmtNode>()) {
      std::vector<Stmt> out;
      for (const Stmt &child : seq->seq) {
        out.push_back(ExpandStmt(child, state));
      }
      size_t before = out.size();
      FlushAll(state, &out);
      bool same = out.size() == seq->seq.size();
      for (size_t i = 0; same && i < out.size(); ++i) {
        same = out[i].same_as(seq->seq[i]);
      }
      return same ? stmt : SeqStmt(Array<Stmt>(out));
    }
    if (const auto *loop = stmt.as<ForNode>()) {
      State inner;
      Stmt body = ExpandStmt(loop->body, inner);
      std::vector<Stmt> tail;
      FlushAll(inner, &tail);
      // What the iterations posted stays in flight after the loop.
      for (auto &[key, ch] : inner) {
        ChannelState &outer = At(state, key);
        outer.comm = ch.comm;
        outer.protocol = ch.protocol;
        outer.inflight = Merge(outer.inflight, ch.inflight);
      }
      if (!tail.empty()) {
        auto node = CopyOnWrite(loop);
        node->body = Append(body, tail);
        return Stmt(node);
      }
      return body.same_as(loop->body) ? stmt : [&]() {
        auto node = CopyOnWrite(loop);
        node->body = std::move(body);
        return Stmt(node);
      }();
    }
    if (const auto *loop = stmt.as<WhileNode>()) {
      // Same protocol as a For body: every iteration rings the doorbell at its
      // end, the transfers it posted stay in flight after the loop. Needed for
      // comm ops inside the grouped-tile schedulers' ``while valid()`` loops.
      State inner;
      Stmt body = ExpandStmt(loop->body, inner);
      std::vector<Stmt> tail;
      FlushAll(inner, &tail);
      for (auto &[key, ch] : inner) {
        ChannelState &outer = At(state, key);
        outer.comm = ch.comm;
        outer.protocol = ch.protocol;
        outer.inflight = Merge(outer.inflight, ch.inflight);
      }
      auto node = CopyOnWrite(loop);
      node->body = Append(body, tail);
      return Stmt(node);
    }
    if (const auto *ite = stmt.as<IfThenElseNode>()) {
      State then_state = state, else_state = state;
      Stmt then_case = ExpandStmt(ite->then_case, then_state);
      Stmt else_case;
      if (ite->else_case.defined()) {
        else_case = ExpandStmt(ite->else_case.value(), else_state);
      }
      // The code after the `if` must see one queue state whichever branch ran:
      // a branch that ends with a queued transfer or a held lock the other
      // branch does not have flushes it before the branches join.
      std::vector<Stmt> then_tail, else_tail;
      bool changed = !then_case.same_as(ite->then_case) ||
                     !else_case.same_as(ite->else_case);
      std::vector<ChannelKey> keys;
      for (const auto &[key, _] : then_state) {
        keys.push_back(key);
      }
      for (const auto &[key, _] : else_state) {
        if (then_state.count(key) == 0) {
          keys.push_back(key);
        }
      }
      for (const ChannelKey &key : keys) {
        ChannelState then_ch, else_ch; // a branch that never used the channel
        if (auto it = then_state.find(key); it != then_state.end()) {
          then_ch = it->second;
        }
        if (auto it = else_state.find(key); it != else_state.end()) {
          else_ch = it->second;
        }
        changed = changed || then_ch.pending != else_ch.pending ||
                  then_ch.locked != else_ch.locked;
        if (then_ch.pending && !else_ch.pending) {
          Flush(then_ch, &then_tail);
        } else if (else_ch.pending && !then_ch.pending) {
          Flush(else_ch, &else_tail);
        } else if (then_ch.locked != else_ch.locked) {
          Flush(then_ch, &then_tail);
          Flush(else_ch, &else_tail);
        }
        ChannelState &after = At(state, key);
        after.comm = then_ch.comm.defined() ? then_ch.comm : else_ch.comm;
        after.channel =
            then_ch.channel.defined() ? then_ch.channel : else_ch.channel;
        after.protocol =
            then_ch.protocol.empty() ? else_ch.protocol : then_ch.protocol;
        after.pending = then_ch.pending && else_ch.pending;
        after.locked = then_ch.locked && else_ch.locked;
        after.inflight = Merge(then_ch.inflight, else_ch.inflight);
      }
      if (!changed) {
        return stmt;
      }
      auto node = CopyOnWrite(ite);
      node->then_case = Append(then_case, then_tail);
      node->else_case =
          else_case.defined() ? Append(else_case, else_tail) : else_case;
      return Stmt(node);
    }
    // Scopes without control flow: the state flows through.
    if (auto *attr = stmt.as<AttrStmtNode>()) {
      auto node = CopyOnWrite(attr);
      node->body = ExpandStmt(attr->body, state);
      return Stmt(node);
    }
    if (auto *block = stmt.as<SBlockNode>()) {
      auto node = CopyOnWrite(block);
      node->body = ExpandStmt(block->body, state);
      return Stmt(node);
    }
    if (auto *realize = stmt.as<SBlockRealizeNode>()) {
      // The root block MaterializeKernelLaunch emits: T.sblock(...) realizes
      // as SBlockRealize(SBlock).
      if (const auto *inner = realize->block.as<SBlockNode>()) {
        auto inner_node = CopyOnWrite(inner);
        inner_node->body = ExpandStmt(inner->body, state);
        auto node = CopyOnWrite(realize);
        node->block = SBlock(inner_node);
        return Stmt(node);
      }
    }
    if (const auto *bind = stmt.as<BindNode>()) {
      // `comm = T.comm.init(ws)`: remember the workspace, every op read-writes
      // it so the scheduler keeps the calls in program order.
      if (const auto *call = bind->value.as<CallNode>()) {
        if (call->op.same_as(ascend_comm_init())) {
          comm_ws_.emplace_back(bind->var, call->args[0]);
          comm_ws_.emplace_back(bind->value, call->args[0]);
        }
      }
      return stmt;
    }
    if (const auto *eval = stmt.as<EvaluateNode>()) {
      if (const auto *call = eval->value.as<CallNode>()) {
        if (const auto callee = call->op.as<Op>();
            callee && IsAscendTeamOp(callee.value())) {
          expanded_ = true;
          std::vector<Stmt> out;
          ExpandCall(call, state, &out);
          if (out.empty()) {
            // e.g. T.flush with nothing queued.
            return Evaluate(IntImm(DataType::Int(32), 0));
          }
          return out.size() == 1 ? out[0] : SeqStmt(Array<Stmt>(out));
        }
      }
    }
    return StmtMutator::VisitStmt(stmt);
  }

  // ----------------------------------------------------------------------------------------
  // Node expansion
  // ----------------------------------------------------------------------------------------

  void ExpandCall(const CallNode *call, State &state, std::vector<Stmt> *out) {
    const std::string kind =
        Downcast<Op>(call->op)->name.substr(std::strlen(kTeamOpPrefix));
    const size_t nargs = static_cast<size_t>(GetIntAnn(call, kAnnNArgs));
    ICHECK_LE(nargs, call->args.size())
        << "AscendExpandTeamOps: tl.ascend_team_" << kind << " has "
        << call->args.size() << " arguments, wants " << nargs;
    Array<PrimExpr> wrapper(call->args.begin(), call->args.begin() + nargs);
    Array<PrimExpr> regions(call->args.begin() + nargs, call->args.end());
    const StringImm protocol = GetTag(call, kAnnProtocol);

    if (kind == "wait") {
      // The peers cannot answer while transfers to them sit in a queue.
      FlushAll(state, out);
      Array<PrimExpr> wait_wrapper(wrapper.begin() + 1,
                                   wrapper.end()); // without comm
      // The workspace region only orders the wait after the commits.
      out->push_back(CommOp("wait_flag", wait_wrapper, regions, "",
                            WorkspaceOf(wrapper[0])));
      return;
    }

    // Fails here, before any op is built, if the scope's comm object is
    // unknown.
    ICHECK(WorkspaceOf(wrapper[0]).defined())
        << "AscendExpandTeamOps: tl.ascend_team_" << kind
        << " does not refer to the T.comm.init object of its T.team_scope";
    const PrimExpr ws = WorkspaceOf(wrapper[0]);
    const PrimExpr channel = wrapper[1];
    ChannelState &ch = At(state, channel);
    ch.comm = wrapper[0];
    ch.channel = channel;
    ch.protocol = protocol->value;

    if (kind == "flush") {
      Flush(ch, out);
      return;
    }
    if (kind == "drain") {
      Flush(ch, out);
      Array<PrimExpr> drain_regions = ch.inflight;
      ch.inflight = {};
      out->push_back(
          CommOp("drain", wrapper, drain_regions, protocol->value, ws));
      return;
    }

    static const std::unordered_map<std::string, const char *> primitives = {
        {"put", "write"},
        {"get", "read"},
        {"put_with_notify", "write_with_notify"},
        {"put_reduce", "write_reduce"},
        {"atomic_add", "atomic_faa"},
        {"atomic_cas", "atomic_cas"},
        {"signal", "write_value"},
    };
    auto it = primitives.find(kind);
    ICHECK(it != primitives.end())
        << "AscendExpandTeamOps: unknown node tl.ascend_team_" << kind;
    if (GetIntAnn(call, kAnnShared) && !ch.locked) {
      out->push_back(
          CommOp("lock", {wrapper[0], channel}, {}, protocol->value, ws));
      ch.locked = true;
    }
    // Queue the transfer: the doorbell is rung by the next flush point.
    Array<PrimExpr> op_regions = regions;
    const int inflight = GetIntAnn(call, kAnnInflight);
    if (inflight >= 0) {
      PrimExpr region = AsReadWrite(wrapper[static_cast<size_t>(inflight)]);
      op_regions.push_back(region);
      ch.inflight.push_back(region);
    }
    out->push_back(CommOp(it->second, wrapper, op_regions,
                          GetTag(call, kAnnTag)->value, ws));
    ch.pending = true;
  }

  /*! \brief Ring the doorbell of a channel's queue and release its lock. */
  void Flush(ChannelState &ch, std::vector<Stmt> *out) {
    const PrimExpr ws = WorkspaceOf(ch.comm);
    if (ch.pending) {
      out->push_back(
          CommOp("commit", {ch.comm, ch.channel}, {}, ch.protocol, ws));
      ch.pending = false;
    }
    if (ch.locked) {
      out->push_back(
          CommOp("unlock", {ch.comm, ch.channel}, {}, ch.protocol, ws));
      ch.locked = false;
    }
  }

  /*! \brief The channel's state, noted in first-use order. */
  ChannelState &At(State &state, const ChannelKey &key) {
    ChannelState &ch = state[key];
    if (ch.order == 0) {
      ch.order = next_order_++;
    }
    return ch;
  }

  /*! \brief Ring every doorbell of a sequence, in first-use order. */
  void FlushAll(State &state, std::vector<Stmt> *out) {
    std::vector<std::pair<uint64_t, ChannelState *>> queued;
    for (auto &entry : state) {
      queued.emplace_back(entry.second.order, &entry.second);
    }
    std::sort(queued.begin(), queued.end(),
              [](const auto &a, const auto &b) { return a.first < b.first; });
    for (auto &[_, ch] : queued) {
      Flush(*ch, out);
    }
  }

  // ----------------------------------------------------------------------------------------
  // Helpers
  // ----------------------------------------------------------------------------------------

  /*! \brief One narrow-waist op: ``<wrapper arguments>, <regions>,
   * <tag>``, with the workspace region before the tag for the ops that take
   * the comm object. */
  Stmt CommOp(const std::string &primitive, const Array<PrimExpr> &wrapper,
              const Array<PrimExpr> &regions, const std::string &tag,
              const PrimExpr &ws = PrimExpr()) {
    Array<PrimExpr> args = wrapper;
    for (const PrimExpr &region : regions) {
      args.push_back(region);
    }
    if (ws.defined()) {
      args.push_back(ws);
    }
    args.push_back(StringImm(tag));
    return Evaluate(
        Call(DataType::Void(), Op::Get(kCommOpPrefix + primitive), args));
  }

  /*! \brief The workspace of the T.comm.init object ``comm``, or an undefined
   * expression if the kernel holds none. */
  PrimExpr WorkspaceOf(const PrimExpr &comm) const {
    for (const auto &[expr, ws] : comm_ws_) {
      if (StructuralEqual()(expr, comm)) {
        return ws;
      }
    }
    return PrimExpr();
  }

  /*! \brief The access_ptr of a transfer's local buffer, as a read-write
   * region. */
  static PrimExpr AsReadWrite(const PrimExpr &access) {
    const auto *ptr = access.as<CallNode>();
    static const Op &access_ptr_op = Op::Get("tl.access_ptr");
    ICHECK(ptr && ptr->op.same_as(access_ptr_op) && ptr->args.size() == 3)
        << "AscendExpandTeamOps: expected a tl.access_ptr region";
    return Call(ptr->dtype, ptr->op,
                {ptr->args[0], ptr->args[1],
                 IntImm(DataType::Int(32), kReadWriteMask)});
  }

  static Array<PrimExpr> Merge(const Array<PrimExpr> &a,
                               const Array<PrimExpr> &b) {
    Array<PrimExpr> out = a;
    for (const PrimExpr &region : b) {
      bool known = false;
      for (const PrimExpr &existing : out) {
        known = known || StructuralEqual()(existing, region);
      }
      if (!known) {
        out.push_back(region);
      }
    }
    return out;
  }

  static Stmt Append(const Stmt &head, const std::vector<Stmt> &tail) {
    if (tail.empty()) {
      return head;
    }
    std::vector<Stmt> seq{head};
    seq.insert(seq.end(), tail.begin(), tail.end());
    return SeqStmt(Array<Stmt>(seq));
  }

  bool expanded_{false};
  uint64_t next_order_{1}; // first-use order of the channels
  /*! \brief Workspace region of each comm object, with the expressions that
   * name it: the bound variable and the T.comm.init expression. */
  std::vector<std::pair<PrimExpr, PrimExpr>> comm_ws_;
};

} // namespace

namespace transform {

using namespace tirx::transform;

tvm::transform::Pass AscendExpandTeamOps() {
  auto pass_func = [](PrimFunc f, const IRModule &, const PassContext &) {
    return TeamExpander::Expand(std::move(f));
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.AscendExpandTeamOps", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.AscendExpandTeamOps",
                        AscendExpandTeamOps);
}

} // namespace transform
} // namespace tl
} // namespace tvm
