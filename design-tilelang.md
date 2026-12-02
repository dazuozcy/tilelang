# TileLang × Ascend：AIV 直驱 + CommRW（SIMD/SIMT）matmul + allreduce 通算融合算子设计

- 代码基线：`/home/l00970450/zuo/tilelang-fork`，branch `feat/ascend-commrw-matmul-allreduce`（自 `v0.1.16` @ `640fdcae` 拉出）。所有改动都在工作区里，**未暂存、未提交**，以补丁 `ascend-commrw-m2.patch` 交付。
- 状态（2026-12-01 03:30）：**端到端跑通。** `examples/ascend/distributed/example_matmul_allreduce.py` 在 2 张卡上对 M∈{256, 1024, 4096} × N=K∈{2048, 7168}（bf16）每种形状连续调用 100 次（两组输入轮换）全部正确，并与 CPU 参考对齐；单次融合调用耗时 47 µs（256×2048×2048）到 2.75 ms（4096×7168×7168），见第 6 节。
- 范围：仅 AscendC 路线（`target="ascend"`，`src/ascend/codegen/codegen_ascend.cc`）。不涉及 PTO。W=2（两卡）。
- 目标：在 TileLang 里新增 Host 侧与 Device 侧 API，贴合 TileLang 编程模型（DSL → TIR → pass → pipeline → codegen），源码编译 + 可编辑安装，2 张卡端到端跑通。
- 本文按**最终落地的方案**组织；设计过程中被推翻的做法集中记录在第 7 节"踩坑清单"里，便于以后不再踩。

---

## 0. 结论摘要

1. **路线**：AIV 直接驱动 CommRW（`asc::asccomm<COMM_PROTOCOL_UB_CTP>`，URMA write/read），主机侧用 `HcclCommMemReg` + `HcclChannelAcquire(COMM_ENGINE_AIV)` + `HcclChannelGetRemoteMems` 建通道。不走 AIN 对称窗口（本机 `HcclCommSymWinRegister` 因驱动 P2P 使能失败）。
2. **Device 侧**：`T.comm.*` 方言（`tilelang/ascend/language/comm.py`）发 `tl.ascend_comm_<name>` 注册算子，参数带 `T.access_ptr` 区域，auto-scheduler 据此推断依赖、插 AIC↔AIV 同步、把算子钉在 AIV；新 pass `AscendLowerComm` 在调度后把它降为 `tl_commrw::<name>` 模板调用（`src/tl_templates/ascend/commrw.h`）。codegen 主逻辑不改。
3. **贴合 TileLang 编程模型的关键写法**：整个 block 体写在 `T.MixedKernel(blocks, sids=1) as (bx, sid)` 里，`T.gemm`/`T.copy`/`T.SimdVF`/`T.comm.*` 直接写在函数体里，**不嵌套 `T.Vector()`/`T.Cube()`**。**scheduler 把 Cube 工作放到 AIC、把其余工作放到该 block 唯一的 AIV，`T.comm` 调用是 Scalar 流水线任务、按程序顺序执行，AIC 的 Fixpipe 写 → AIV 的 comm 读之间自动生成 `asc_sync_intra_arrive(PIPE_FIX)`/`asc_sync_intra_wait(PIPE_S)`**。kernel 作者只写"通信语义 + 依赖"，不手写任何跨核 flag。
4. **Host 侧**：`tilelang.ascend.distributed.CommGroup`。通信上下文是一个普通 `int64` NPU 张量 `ctx`，作为 kernel 参数传入，**launch 路径零改动**。HCCL 主机接口经 `src/ascend/stubs/hccl.cc` 惰性 `dlopen`，libtilelang 不硬链接 `libhccl`。
5. **算法**：Cube 算完整的 `C_r = A_r·Bᵀ`（128×128 tile），按输出列分带：rank r 拥有列带 `[r·N/2, (r+1)·N/2)`。每个 AIC/AIV block 在一次 launch 里走三个阶段：① 把对端拥有列带的 tile 用 `write_notify_nbi` 推到对端 `Slot`；② 对自己拥有列带的 tile 等对端 partial、在 fp32 里相加、写 `Out` 并推到对端 `Stage`；③ 等对端 `done` 后把收到的 tile 拷进 `Out`。三类 flag（slot / done / consumed）都带单调递增的 launch 序号。
6. **没有沿用旧 patch 的两个做法**（`ascend-aiv-allgather.patch`）：它关闭 auto-schedule，并且裸 `call_extern` 不带依赖信息。本方案让通信算子成为 scheduler 可见的一等任务，auto-schedule 保持默认开启。
7. **消融结论（12-02，卡 5,6）**：`full ≈ max(cube, comm)`，差 3–8%。N=K=2048 是通信受限（`full − comm` 6–7 µs，GEMM 全被掩盖），N=K=7168 是计算受限（`full − cube` 为计算时间的 4–6%）。重叠率 `(cube + comm − full) / min` 为 0.77–0.97。详见第 6.1 节。

---

## 1. 环境与已确认的事实

### 1.1 环境

| 项           | 事实                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 激活脚本     | `TL_COMM_CARDS=<卡对> source /home/l00970450/zuo/tilelang-fork/ascend-commrw-activate.sh`：在 venv 的 `activate-env.sh` 之上把 `ASCEND_HOME_PATH/ASCEND_TOOLKIT_HOME/BISHENG_HOME` 指向 `cann-9.3.0-beta.1`，并把它的 `lib64` 前置到 `LD_LIBRARY_PATH`（加载 9.3.0-beta.1 的 `libhccl`）。运行时仍是 `/usr/local/Ascend/cann-9.1.0`（torch_npu 2.10.0.post4 加载的那份；M0 验证过两者可同进程共存）。**选卡用 `TL_COMM_CARDS`，且必须在 `source` 之前 export**——`activate-env.sh` 会把 `ASCEND_RT_VISIBLE_DEVICES` 强制设成 `1`，脚本在最后用它覆盖。 |
| 编译 SDK     | venv 默认的 `cann-9.2.0` 只有 `comm_api/aicore/{ain,hcomm}`，没有 `asccomm`、没有 `include/hccl`、没有 `libhccl`。完整包是 `/home/l00970450/zuo/Ascend/cann-9.3.0-beta.1`（`asc/include/comm_api/aicore/asccomm/asccomm.h`、`include/hccl/*.h`、`lib64/{libhccl,libhcomm,libc_sec}.so`）。`ASCEND_NPU_ARCH=dav-3510`。                                                                                                                                                                                                                                              |
| 可用卡       | **物理卡 4 已掉卡**（2026-11-30 22:48 起 PCIe link down，打不开；需管理员处理，我不复位驱动）。UB_CTP 链路只存在于同一个 UB 域内：`{0,1,2,3}` 和 `{5,6,7}`，跨域的两张卡（例如 3 和 5）`FindLink(UB_CTP)` 失败，报错里附带 rank graph 的全部链路。其他用户的作业在各卡之间来回迁移，所以每次运行前用空闲卡检测挑一对（本轮用的是 `/tmp/opencode/comm_pp/run_on_idle.sh`，见附录 B）。                                                                                                                                                                                     |
| 一次环境故障 | 2026-12-01 03:16 在卡对 {0,1} 上 `HcclCommInitRootInfoConfig` 返回 HcclResult 19（`HCCL_E_NETWORK`），同一命令换到 {5,6} 立即正常。属于环境瞬态，重试即可。                                                                                                                                                                                                                                                                                                                                                                                                                         |
| 日志噪音     | HCCL 9.3.0-beta.1 在 `HcclGetRootInfo` 前后打印若干 `ERROR` 级别的行（rank id / server 相关），无害，不影响结果。                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| 已通过的先例 | `asc-comm/examples/aicore/asccomm/` 的 01、02、03、04、05、12、13 在 2 卡上 PASS；06 的 GroupBatch 模式在 lanes 16/32 失败。                                                                                                                                                                                                                                                                                                                                                                                                                                                          |

### 1.2 TileLang 侧探针结论（真实 lower，auto-schedule 开/关各一次）

| 实验                                                                                | 结果                                                                                                              | 对设计的意义                                                                                   |
| ----------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `T.Tensor((8,), "int64")` 作 kernel 参数                                          | 生成 `__gm__ int64_t* ctx`，按参数顺序传                                                                        | 上下文张量是普通参数，Host launch 路径不用改                                                   |
| `T.SimdVF()` 内 `T.copy(C_gm, cub)`                                             | 报错：SIMD_VF 不能访问 global memory                                                                              | `T.comm` 调用和 GM↔UB 搬运放在 MixedKernel 函数体，向量计算放 `T.SimdVF`                  |
| comm 调用读 `Partial`，`Partial` 由 AIC 的 `asc_copy_l0c2gm` 写               | 注册算子 + 区域后，AIC→AIV 自动生成 `asc_sync_intra_arrive(PIPE_FIX)` / `asc_sync_intra_wait(PIPE_S)`        | 依赖不必手写，核心改动点是让 scheduler 看见区域                                                |
| auto-schedule 下手写跨核 flag                                                       | 必须独占 `T.Task`；`T.Cube/T.Vector` 帧内不能嵌套；同一作用域同一 flag ID 必须同一种核                        | 手写 flag 不能作为主方案                                                                       |
| `T.Persistent([n], blocks, bx)`                                                   | 生成 `for (w = 0; w < ceil(n/blocks); ++w) if (w*blocks + bx < n)` 的守护循环，**n 不需要被 blocks 整除** | 每 block 的 tile 循环直接用它，循环变量 `q` 满足 `q = w*blocks + bx`，`q // blocks == w` |
| `T.MixedKernel` + 嵌套 `T.Vector()`，auto-schedule 开                           | `InternalError: Need input to be in SSA form dup sid`；关掉 auto-schedule 则通过；纯 copy 也复现                | fork 原有问题（R13），不修；M3 用 `T.MixedKernel` 普通函数体                                 |
| `T.MixedKernel(sids=1)` 普通函数体（`T.gemm` + `T.copy` + `T.comm.notify`） | lowering 成功；comm 调用落在 AIV 分支的 `asc_get_sub_block_id() == 0` 内                                        | **M3 的最终写法**                                                                        |

eager `@T.prim_func` 追踪的几条硬约束（都是实际踩到的）：不能在 kernel 里调用 Python 辅助函数（会被解析成 `T.evaluate(0)`，看起来像"被 scheduler 丢弃"；公共片段用 `T.macro`，`A`、`B` 这类 buffer 要作为 macro 参数传入）；buffer 下标必须给全所有维度（`Partial[bx, :, :]` 可以，`Partial[bx]` 报 `IndexError`）；带类型注解的局部变量可用（`m_tile: T.int32 = q // half`）；`T.copy` 的 dtype 转换在 VF 外会被拒绝；`T.SimdVF` 里的高层 `T.Parallel` 不支持 `T.Cast`；kwargs 里不能写 Python 条件表达式。

### 1.3 pass 流水线对通信调用的处理

| 环节       | 现状                                                                                                                                                                          | 位置                                               |
| ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| 任务划分   | 每个 comm 调用是一个 `tl.ascend_task`                                                                                                                                       | `materialize_schedule_units.cc`                  |
| pipe 推断  | `IsAscendCommOp(op)` 并入 Scalar 分支（WQE 构造与 doorbell、`drain`/`wait_flag` 的轮询都是标量）                                                                        | `ascend_pipe.h` `GetAscendCallPipeMask`        |
| 依赖分析   | **无改动**。只看 `tl.access_ptr` 的 rw 区域，参数里的 `access_ptr` 由 `memory_detector.h::VisitExpr_(CallNode)` 收集                                              | `dependency_analysis.cc`、`memory_detector.h`  |
| 核分配     | `GetCandidateCoreMask` 末尾：其他判据都没命中且 `FindAscendCommCall` 命中 → `kCoreVector`                                                                              | `assign_core.cc`                                 |
| 延迟估计   | 占位值：发射 500 / `drain` 2000 / `wait_flag` 5000 cycles（未实测，R7）                                                                                                   | `estimate_latency.cc`、`ascend_pipe.h`         |
| 同步插入   | **无改动**。跨核依赖生成 intra flag；`MTE3→S`、`S→MTE2` 等硬事件按区域自动插入                                                                                    | `insert_sync.cc`                                 |
| 死代码消除 | 无改动（opaque 调用保留）                                                                                                                                                     | `remove_no_op.cc`                                |
| lowering   | 新 pass `AscendLowerComm`：`tl.ascend_comm_<name>` → `call_extern("tl_commrw::<name>", 前 N 个参数)`，丢弃其后的 scheduler 专用区域参数，函数打 `tl.ascend_comm = 1` | `lower_comm.cc`，位于 `AscendLowerTileOp` 之后 |
| codegen    | 函数含 `tl_commrw::` 时 include `commrw.h`；调用语句的打印不改                                                                                                            | `codegen_ascend.cc`                              |

### 1.4 CommRW SDK 语义（`cann-9.3.0-beta.1`）

- SIMD：`asc::asccomm<>`，`init(__ubuf__ uint8_t*, uint32_t)`（UB ≥ 512B，32B 对齐）；`write_nbi/read_nbi/write_value_nbi/write_with_notify_nbi/atomic_faa_nbi/atomic_cas_nbi/commit/drain/lock/unlock`。`ChannelHandle = uint64_t`。
- 顺序与完成：`commit` 是敲 doorbell；`drain` 只轮询**本地** CQE，不证明对端可见；对端可见性靠 `write_with_notify_nbi` + 对端轮询 flag。
- 长度：UB_CTP 单次 ≤ 256MB。
- 主机流程：`aclrtSetDevice` → `HcclCommInitRootInfoConfig` → `aclrtMalloc` + `HcclCommMemReg(tag)` → `HcclRankGraphGetLayers/GetLinks` + `HcclChannelAcquire(COMM_ENGINE_AIV)` → `HcclChannelGetRemoteMems` → 把句柄和远端地址拷到设备。
- 完整签名见附录 A。

---

## 2. 总体架构

```
用户 kernel (Python DSL)                         Host API (Python)
  @T.prim_func                                    from tilelang.ascend.distributed import CommGroup
  def main(A, B, Partial, Slot, Stage, Out,       with CommGroup.from_process_group(channels_per_peer=blocks) as group:
            Flags, ctx, rank, seq):                  slot  = group.zeros(..., tag="slot")     # 对端写
    with T.MixedKernel(blocks, sids=1) as (bx, sid): stage = group.zeros(..., tag="out")      # 双向
      T.gemm / T.copy        → AIC                   flags = group.zeros(..., tag="flags")    # 对端写
      T.copy / T.SimdVF      → AIV                   dist.barrier()                         # 全部注册完
      T.comm.wait_flag(...)  → AIV, S 管             ctx = group.make_ctx({"slot": slot, "out": stage, "flags": flags}, ...)
      T.comm.write_notify_nbi(...)                  kernel = tilelang.compile(matmul_allreduce(...), target="ascend")
                                                    kernel(A, B, partial, slot, stage, out, flags, ctx, rank, seq)
                                                    group.check_status(ctx)                # 读设备状态字，非 0 抛 CommError
        │
        ▼ T.comm.* (Device API)
   tilelang/ascend/language/comm.py   → tl.ascend_comm_*（注册算子，参数带 T.access_ptr 区域）
   pipeline（任务划分 / 核分配 / 依赖 / 同步，auto-schedule 默认开）
   AscendLowerComm                     → tl_commrw::*(...)
   codegen_ascend.cc                   → #include <tl_templates/ascend/commrw.h>
   bisheng（-I CommRW SDK 头，-U__cpp_concepts）
        │
        ▼ commrw.h：无状态封装 asc::asccomm<>，每个调用 lock(channel) → 操作 → unlock(channel)
        ▼ libtilelang：runtime/ascend_comm.cc + stubs/hccl.cc（dlopen libhccl.so）
        ▼ torch_npu 张量（aclrtMalloc）经 HcclCommMemReg 注册后作为对端可写的显存
```

分层原则与 TileLang 现有模型一致：kernel 作者只写"通信语义 + 依赖"，由编译器决定核分配和同步；Host 对象只管理资源生命周期（comm、注册、channel、`ctx`），不参与 launch，不做参数注入——`ctx`、`seq` 都是调用方按 `PrimFunc` 的参数顺序显式传入的普通参数。

---

## 3. Host 侧 API（`tilelang/ascend/distributed/comm_group.py`）

### 3.1 用户接口（已实现）

```python
import torch, torch.distributed as dist, torch_npu
from tilelang.ascend.distributed import CommGroup
from tilelang.ascend.language import comm

torch.npu.set_device(local_rank); dist.init_process_group("gloo")       # 控制面：交换 root info、barrier
blocks = 16
comm.configure(channels_per_peer=blocks)                                # 必须在定义 kernel 之前，几何会烘进 kernel
with CommGroup.from_process_group(channels_per_peer=blocks) as group:
    slot  = group.zeros((blocks, slots, 128, 128), torch.bfloat16, tag="slot")
    stage = group.zeros((2, blocks, slots, 128, 128), torch.bfloat16, tag="out")
    flags = group.zeros((blocks * slots + 2 * blocks,), torch.int64, tag="flags")
    dist.barrier()                                                      # 所有 rank 注册完，再去换远端地址
    ctx = group.make_ctx({"slot": slot, "out": stage, "flags": flags},
                         flags_local=flags, flag_count=flags.tensor.numel())
    kernel = tilelang.compile(matmul_allreduce(..., ctx_numel=comm.ctx_layout()["numel"], blocks=blocks),
                              out_idx=None, target="ascend")
    kernel(A, B, partial, slot.tensor, stage.tensor, out, flags.tensor, ctx, rank, seq)
    group.check_status(ctx)
```

`CommGroup` 公开方法：

| 方法                                                                                                   | 语义                                                                                                                                     |
| ------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `CommGroup.from_process_group(pg=None, *, channels_per_peer=1)`                                      | `HcclGetRootInfo` → `all_gather_object` → `HcclCommInitRootInfoConfig`。要求 `torch.npu.set_device` 已执行；`pg` 可以是 gloo |
| `group.rank` / `group.world_size` / `group.peers` / `group.channels_per_peer` / `group.tags` | 组与注册信息的只读视图                                                                                                                   |
| `group.register(tensor, *, tag=None) -> RegisteredBuffer`                                            | `HcclCommMemReg`；tag 是各 rank 之间查远端地址的键，缺省按形状/dtype 生成；按 `(data_ptr, bytes)` 缓存                               |
| `group.zeros(shape, dtype, *, tag)` / `group.empty(...)`                                           | 在 NPU 上分配并注册，返回 `RegisteredBuffer`（`.tensor` 是 torch 张量，`.tag` 是键）                                               |
| `group.acquire_channels(peer, num)`                                                                  | 对某 peer 申请 n 条 AIV channel（`make_ctx` 内部调用；collective，所有 rank 都要到这一步）                                             |
| `group.remote_addr(peer, tag)` / `group.remote_tags(peer)`                                         | 按 tag 查对端地址 / 列出对端换过来的 tag                                                                                                 |
| `group.describe()` / `group.describe_links(peer)`                                                  | 诊断信息：库路径、注册、channel 数；rank graph 里到 peer 的全部链路                                                                      |
| `group.make_ctx(remotes, *, flags_local=None, flag_count=0, slot_count=0)`                           | 申请到每个 peer 的 channel，并按 `comm.ctx_layout()` 填 `int64` 的 `ctx` 张量                                                      |
| `group.check_status(ctx)`                                                                            | 同步后读 `ctx[3:5]`；非 0 抛 `CommError`（`rank N: T.comm.<op> failed with ERR_X (detail d)`）并清零                               |
| `group.barrier()` / `group.close()`                                                                | 控制面 barrier / `HcclCommDestroy`（channel 与注册随之释放；支持 `with`）                                                            |

设计约束：

- **所有被对端读写的显存都必须经 `HcclCommMemReg` 注册**（`Slot`、`Stage`、`Flags`）。`A`、`B`、`Partial`、`Out` 只在本卡访问，不需要注册（`Out` 的远端副本落在对端的 `Stage[peer]` 里，再由对端自己拷进它的 `Out`）。
- **所有 rank 必须以相同的 tag 集合、相同的顺序注册**：`HcclChannelGetRemoteMems` 返回的列表按对端的注册顺序排列，地址按 tag 查；两个 rank 注册的 buffer 集合不同会让 `make_ctx` 在某个 tag 上查不到。
- **先注册、后 `barrier`、再 `make_ctx`**：`HcclChannelAcquire` 在建 channel 时交换已注册内存的句柄，对端还没注册的内存不会出现在远端列表里。
- `CommGroup` 的粒度对应"一整套 kernel 的生命周期"：9.3.0-beta.1 没有 `HcclCommMemDereg`，`HcclChannelDestroy` 对 AIV 引擎返回 5（不支持），channel 和注册随 `HcclCommDestroy` 一起释放。每条 channel 申请约 0.55 s（非共享）或共享队列下 n=4 共 20 ms，是 `make_ctx` 里的一次性开销。

### 3.2 `ctx` 布局（`int64` 一维张量，普通 GM buffer）

| 偏移                       | 字段                                                                    | 写入方         | 用途                                                               |
| -------------------------- | ----------------------------------------------------------------------- | -------------- | ------------------------------------------------------------------ |
| 0                          | `magic_abi`（低 32 位 magic `0x544C434D` "TLCM"，高 32 位布局版本） | Host           | 设备侧校验；每个 `tl_commrw::` 入口先 `ctx_ok`                 |
| 1 / 2                      | `rank` / `world_size`                                               | Host           |                                                                    |
| 3 / 4                      | `status` / `status_where`                                           | **设备** | 首个错误码 / `op id << 16 \| detail`；Host 每次调用后读           |
| 5                          | `flags_local`                                                         | Host           | 本地 flag 区基址                                                   |
| 6                          | `flag_count`（低 32 位）/ `slot_count`（高 32 位）                  | Host           |                                                                    |
| `8 + p·C + c`           | `channel[p][c]`，C = `channels_per_peer`                            | Host           | `ChannelHandle`（uint64）                                        |
| `8 + WMAX·C + p·3 + k` | `remote[p][k]`，k ∈ {out:0, slot:1, flags:2}                         | Host           | 对端对应 tag 的基址（按 tag 从 `HcclChannelGetRemoteMems` 查得） |

常量以 Python 侧 `comm.ctx_layout()` 为唯一来源，`T.comm.configure(max_peers=, channels_per_peer=)` 在构造 kernel 前调整几何（默认 `max_peers=8`、`channels_per_peer=1` ⇒ `remote_base=16`、`numel=40`）。`T.comm.remote(ctx, peer, kind, offset)` 在 lowering 时解析成 `ctx[remote_base + peer*3 + kind] + offset` 的 `uint64` 表达式。`commrw.h` 只手写它用到的三个偏移和错误码，`test_commrw_header_matches_dsl_constants` 用正则从 `commrw.h` 读出常量与 `comm.ctx_layout()` / `comm.ERR_*` 互查。设备侧错误码：`OP_FAILED=1`、`DRAIN_TIMEOUT=2`、`DRAIN_FAILED=3`、`WAIT_TIMEOUT=4`、`BAD_CTX=5`；出错后本 block 后续 comm 调用全部变成空操作（`ctx_ok` 不通过），**所以出过错以后再 dump flag，后面的 flag 都停在 0，不能据此判断对端没发**。

### 3.3 Host 流程（`src/ascend/runtime/ascend_comm.cc`，FFI 注册为 `tl.ascend.comm.<name>`）

```
root_info()      HcclGetRootInfo
create(rank, world, root_infos)
   HcclCommConfigInit(&cfg); cfg.hcclWorldRankID = rank
   HcclCommInitRootInfoConfig(world, &infos[0], rank, &cfg, &comm)   ← 所有 rank 都用 rank 0 的 root info
   HcclGetRankId / HcclGetRankSize 与传入的 rank/world 核对
register_mem(comm, ptr, bytes, tag)
   CommMem{COMM_MEM_TYPE_DEVICE, ptr, bytes}; HcclCommMemReg(comm, tag, &mem, &handle)   ← 按注册顺序记录
acquire_channels(comm, peer, n)
   HcclRankGraphGetLayers / HcclRankGraphGetLinks → 找一条 rank→peer 的 COMM_PROTOCOL_UB_CTP 链路
     （找不到就抛错，附 rank graph 的全部链路：典型原因是两张卡不在同一个 UB 域）
   HcclChannelDescInit(&desc); remoteRank; channelProtocol=UB_CTP; local/remoteEndpoint; notifyNum=3;
     memHandles=本 comm 的全部注册; ubMemAttr.pathMode=0
   HcclChannelAcquire(comm, COMM_ENGINE_AIV, descs, n, &acquired)      ← 同一 peer 的 n 条 channel 共享 Jetty
remote_addrs / remote_tags
   HcclChannelGetRemoteMems(comm, channel, &n, &mems, &tags)：下标 0 是 HCCL 保留的 HcclBuffer（400 MiB），
     显式注册的 buffer 排在后面 → 远端地址必须按 tag 查，不能按下标取
destroy: HcclCommDestroy（channel 与注册随之释放）
```

M0 实测（2026-11-30，2 卡，torch_npu 进程内加载 9.3.0-beta.1 `libhccl`）：

| 操作                                                                        | 结果                                                                                          |
| --------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `import torch, torch_npu` 后 `HcclCommInitRootInfoConfig`               | 成功，1.0–2.3 s                                                                              |
| `HcclCommMemReg`（torch 分配的显存，1 MiB）                               | 成功，0.06–0.12 ms                                                                           |
| 单条 channel（非共享）                                                      | 成功，约 0.55 s                                                                               |
| 非共享 n=4 / n=8                                                            | 成功，0.29 s / 1.05 s                                                                         |
| 共享 Jetty n=4                                                              | 成功，20 ms                                                                                   |
| M3 实际配置：每 peer 16 条（`channels_per_peer=blocks=16`）               | 成功，`CommGroup` 建立约 2 s                                                                |
| 同一进程内已持有 9 条 channel 后再申请：共享 n=16 / 共享 n=32 / 非共享 n=32 | 主机侧返回 HcclResult 19 / 4 / 1（资源在进程内累积，这组数字不代表上限；上限仍未测出，见 R6） |

### 3.4 原生库与符号解析

- `src/ascend/runtime/ascend_comm.cc`：`src/ascend/CMakeLists.txt` 的 `runtime/*.cc` glob 自动编入 libtilelang；文件末尾用 `refl::GlobalDef().def("tl.ascend.comm.<name>", ...)` 注册 11 个 FFI 函数（available / library_info / root_info / create / destroy / register_mem / acquire_channels / remote_addrs / remote_tags / describe / links），Python 侧封装在 `tilelang/ascend/distributed/_ffi_api.py`。
- `src/ascend/stubs/hccl.{h,cc}`：照 `ascendcl.cc` 的惰性 `dlopen` 模式，在 `$ASCEND_RUNTIME_LIBRARY_PATH`、`$ASCEND_HOME_PATH/lib64`、`LD_LIBRARY_PATH` 里找 `libhccl.so`。libtilelang **不硬链接** `libhccl`，没有 CANN 的环境仍能 import tilelang。
- 结构体 ABI（`HcclCommConfig`、`HcclChannelDesc`、`HcclMemHandle`、`HcclRemoteMem`、`HcclRootInfo`）不能手写：`src/ascend/CMakeLists.txt` 可选 `find_path(hccl/hccl.h HINTS $ASCEND_HOME_PATH/include …)`，找到则定义 `TILELANG_HAS_HCCL`；找不到时 comm 函数在调用时报"built without HCCL headers"，FFI 表面保留，Python 侧得到一条明确的错误而不是缺符号。
- `hccl.h` 把 `<securec.h>` 声明的 `memset_s` 重定向到 libtilelang 自己的 `tl_hccl_memset_s`（`#define memset_s tl_hccl_memset_s` 包住 include）：`memset_s` 实体在 `libsecurec.so` 里，libtilelang 不应依赖它。

### 3.5 与 launch 路径的关系：零改动

`ctx`、`Slot`、`Stage`、`Flags` 都是普通 `T.Tensor` 参数，`rank`、`seq` 是标量参数，按 `PrimFunc` 顺序经 TVM FFI 打包进 `aclrtLaunchKernelWithHostArgs`，流取自 torch_npu 当前流。不需要 pre-launch hook，不改 `ascend_module.cc`、host codegen。

### 3.6 错误传播

- 设备：`commrw.h` 检查每个 CommRW 调用的返回值，`wait_flag` 带超时（`GetSystemCycle` 计预算，默认 `1 << 32` cycles ≈ 几秒，`timeout_cycles=` 可改）。出错时把首个错误码写进 `ctx.status` / `ctx.status_where`，之后本 block 的 comm 调用全部跳过。
- Host：`group.check_status(ctx)` 在流同步后读 `ctx[3:5]`，非 0 抛 `CommError`，并清零供下次使用。`CommError` 文本里的 `detail & 0xFFFF` 是出错的 flag 下标（`wait_flag`）或操作明细，可以直接对回 `Flags` 布局。
- 进程级：一个 rank 抛异常后，其他 rank 的 `wait_flag` 在超时后自行退出，不会永久挂死。

---

## 4. Device 侧 API

### 4.1 DSL：`T.comm.*`（`tilelang/ascend/language/comm.py`）

**写在哪**：`T.comm` 调用可以直接写在 `T.Vector(vector=1)` 块、`T.Kernel` 体、或 **`T.MixedKernel` 普通函数体**里——scheduler 一律把 comm 任务钉到 Vector 核，不需要显式包在 `T.Vector()` 里。`T.SimdVF()` 内被 `VFChecker` 拒绝（它不能访问 GM）。

**推荐写法（融合 matmul + allreduce 用的就是它）**：

```python
with T.MixedKernel(blocks, sids=1) as (bx, sid):
    x_l1 = T.alloc_l1(...); acc = T.alloc_l0c(...)
    ub = T.alloc_shared(...)                                   # AIV 的 UB
    for q in T.Persistent([tiles], blocks, bx):
        T.copy(A[...], x_l1); T.gemm(x_l1, w_l1, acc, ...)    # → AIC
        T.copy(acc, Partial[bx, :, :])                         # Fixpipe → GM（AIC）
        T.comm.write_notify_nbi(ctx, peer, T.comm.remote(ctx, peer, "slot", off),
                                Partial[bx, :, :], T.comm.remote(ctx, peer, "flags", f), seq, ch=bx)   # → AIV
        T.comm.drain(ctx, peer, ch=bx)
```

scheduler 的产物（M3 kernel 的实际生成代码）：`if ASC_IS_AIC { … }` 里是 MTE2/MTE1/M/FIX 的拷贝与 GEMM，每个 tile 的 Fixpipe 之后 `asc_sync_intra_arrive(PIPE_FIX, 0/1)`；`if ASC_IS_AIV { if (asc_get_sub_block_id() == 0) { … } }` 里是 MTE2/MTE3/S 的拷贝、`__simd_vf__` 函数调用和 `tl_commrw::*`，与 comm 写之间有 `asc_sync_intra_wait(PIPE_S, …)`、`MTE3→S`、`S→MTE2` 硬事件。两个 rank 用同一份 kernel。

**多 AIV 规则**：`T.Vector(vector=2)` 的块会在两个 AIV 上各跑一份函数体（同一个 `block_idx`）。此时带 channel 的 `T.comm` 调用必须 `if sid == <常量>:` 守住，或者 channel 参数依赖 `sid`；两者都不满足时前端报错（同一条 channel 会被发两遍）。`wait_flag` 不带 channel，不受此限。规则在 `vf_checker.py`（`_depends_on` 用 `tvm.tirx.stmt_functor.post_order_visit`），单测在 `testing/ascend/analysis/test_ascend_comm_aiv_rule.py`。

**channel 与 AIV**：一条 channel 同一时刻只服务一个 AIV 的发射。封装对每个调用做 `lock(channel)` → 操作 → `unlock(channel)`，所以多个 AIV 共用一条 channel 是安全的但会串行化；要带宽就给每个发射的 AIV 自己的 channel（`channels_per_peer` = 发射 AIV 数，`ch=<block id>`）。

| DSL                                                                                       | 语义                                                          | 给 scheduler 的区域                                            |
| ----------------------------------------------------------------------------------------- | ------------------------------------------------------------- | -------------------------------------------------------------- |
| `T.comm.channel(ctx, peer, idx=0) -> uint64`                                            | `ctx` 里的 `ChannelHandle`                                | 读 `ctx[idx]`                                                |
| `T.comm.remote(ctx, peer, kind, offset=0) -> uint64`                                    | 对端 `kind` 基址 + 偏移的 `uint64` 表达式                 | 读 `ctx[...]`                                                |
| `T.comm.write_nbi(ctx, peer, dst_remote, src, *, commit=True, bytes=None, ch=0)`        | 本地 GM `src` → 对端地址                                   | 读 `src`                                                     |
| `T.comm.read_nbi(ctx, peer, dst, src_remote, *, commit=True, bytes=None, ch=0)`         | 对端地址 → 本地 GM `dst`                                   | 写 `dst`                                                     |
| `T.comm.write_notify_nbi(ctx, peer, dst_remote, src, flag_remote, value, *, ch=0)`      | 数据 + 通知一次发出（`write_with_notify_nbi`，总是 commit） | 读 `src`                                                     |
| `T.comm.notify(ctx, peer, dst_remote, value, *, ch=0, data=None)`                       | 向对端 flag 写 64 位值（`write_value_nbi`）                 | `data` 的区域（rw）                                          |
| `T.comm.commit(ctx, peer, *, ch=0)` / `T.comm.drain(ctx, peer, *, ch=0)`              | 敲 doorbell / 等本地 CQE                                      | `drain` 重读该 channel 上自上次 `drain` 以来的全部在途区域 |
| `T.comm.wait_flag(ctx, flags, index, expected, *, timeout_cycles=1<<32, data=None)`     | 轮询本地 `flags[index]` 直到 `>= expected`（绕过 dcache） | 读 `flags`；`data` 的区域（rw）；scratch（rw）              |
| `T.comm.configure(*, max_peers=None, channels_per_peer=None)` / `T.comm.ctx_layout()` | `ctx` 几何                                                  | —                                                             |

**`data=` 的作用（M3 实测必需）**：flag 和它守护的数据是两个 buffer，scheduler 只看区域，`wait_flag`/`notify` 看起来与数据上的拷贝无关，于是会把 S 管的 flag 操作挪到别处——`test_data_regions_order_other_pipes_around_the_flag_ops` 里可以看到，不带 `data=` 时代码生成器把 `notify` 挪到了 MTE3 写 `Stage` **之前**、把 `wait_flag` 挪到了读 `Slot` **之后**。`data=` 把被守护的区域以 rw 传给 scheduler：`wait_flag(..., data=R)` 之后生成 `S→MTE2`，`notify(..., data=R)` 之前生成 `MTE3→S`。这些区域参数在 `AscendLowerComm` 里被丢弃，不进设备签名。

**打点不在 DSL 里（已决定）**：时间线分析用编译器 pass `AscendCommProfile`（`PassConfigKey.TL_ASCEND_COMM_PROFILE` 指向 kernel 的一个 `(blocks, words)` `int64` 参数，pass 在 `AscendLowerComm` 之后给每个 `tl_commrw::` 调用前后各插一个 `tl_commrw::stamp(Stamp, index)`，kernel 本体不写任何打点；示例 `--stamps` 走这条路，布局见 pass 的 docstring 与 `comm_profile.cc`）。DSL 层曾实现过手工的 `T.comm.stamp`（走 `tl.ascend_comm_` 前缀，`data=` 能把时间戳排到某个拷贝之后，量到"Fixpipe 何时落地""tile 何时写完"），按决定已移除，op 注册、`CommWrapperArity()` 表、`commrw.h` 的带 scratch 版本和 `VFChecker` 名单里都不再有它。两条值得 pass 侧记住的事实：① stamp 必须成对贴着 comm 调用，且同一作用域的 `T.comm` 调用（含 `wait_flag`）经 scratch 成链、按书写顺序执行，这是"site k 之前 ≤ site j 之后"成立的前提；② 周期计数只在同一个核内部可比，报告按 block 取中位数，不跨 block、不跨 rank 比较。

其它细节：本地地址一律走 `T.access_ptr(region, "r"/"w"/"rw", extent=bytes)`，`P[bx, 0:128]` 这类切片要能推出字节数，推不出就传 `bytes=`；512B scratch **每个作用域一块**（有 `T.Vector` 时每块，没有时整个 kernel 一块），所有调用共用，副作用是 comm 任务之间经 scratch 串行化——这正是同一 channel 上操作必须的顺序。`wait_flag` 的封装本身不用 scratch，但 DSL 也把 scratch 作为 scheduler-only 区域传给它：没有这一项时它与其它 comm 调用没有依赖，scheduler 会把它挪动（实测把"等对端 tile 之前"的 `stamp` 挪到了 `wait_flag` 之后，打点就错了）；加上之后同一作用域的全部 `T.comm` 调用（含 `wait_flag`、`stamp`）都按书写顺序排成一条链，而且未打点的融合 kernel 生成代码逐字节不变；`reduce_nbi`、SIMT 变体（`T.SimtVF` + `tl_commrw_simt::*`）未做。

### 4.2 TIR 表示：注册算子

每个 DSL 函数生成 `tirx.call_intrin("void", Op.get("tl.ascend_comm_<name>"), args…)`，`src/ascend/op/builtin.cc` 里 `TIR_DEFINE_TL_BUILTIN(ascend_comm_{write_nbi,read_nbi,notify,write_notify_nbi,commit,drain,wait_flag})`，`set_num_inputs(-1)`（`drain`/`wait_flag`/`notify` 的区域参数个数不定）、`TCallEffectKind = kOpaque`。选注册算子而不是裸 `call_extern`，是为了让 pipe、核、延迟三处有挂载点，并让 `tl.access_ptr` 在不改 `dependency_analysis.cc` 的情况下给出正确的 RAW/WAR/WAW 边。

设备签名（`AscendLowerComm` 之后）：`write_nbi(channel, dst, src, bytes, commit, ctx, scratch)`、`read_nbi(channel, dst, src, bytes, commit, ctx, scratch)`、`write_notify_nbi(channel, dst, src, bytes, flag_remote, value, ctx, scratch)`、`notify(channel, dst, value, ctx, scratch)`、`commit(channel, ctx, scratch)`、`drain(channel, ctx, scratch)`、`wait_flag(flags, index, expected, timeout, ctx)`。`lower_comm.cc` 的 `CommWrapperArity()` 表给每个封装记设备参数个数，新增封装要同时改这张表、`builtin.{h,cc}`、`commrw.h` 和 DSL（`commrw.h` 里另有 pass 用的 `stamp(out, index)`，不经这张表）。

### 4.3 `commrw.h` 封装

- 无状态：每个 `tl_commrw::` 函数内部构造 `asc::asccomm<>` 并 `init(scratch, 512)`；scratch 由 DSL 分配（`T.alloc_shared((512,), "uint8")`，`MergeUBAllocations` 统一放置，M3 kernel 里在 UB 偏移 65536 B）。
- 每个入口 `ctx_ok(ctx, op_id << 16)` 校验 `ctx[0] == (1 << 32) | 0x544C434D`，不匹配记 `ERR_BAD_CTX` 并跳过；带 channel 的入口 `lock`/`unlock`，失败记 `ERR_CHANNEL_LOCK`（`kDetailLockFailed`/`kDetailUnlockFailed`）。
- `wait_flag`：`flags[index] >= expected` 即返回，不清 flag；读绕过 dcache（对端经 URMA 写入）；超时记 `ERR_WAIT_TIMEOUT`，`detail` 带 flag 下标。

### 4.4 Codegen 与编译选项

- `codegen_ascend.cc`：`AddFunction` 前预扫描函数体，遇到 `call_extern`/`call_pure_extern` 且符号以 `tl_commrw::` 开头时在 preamble 写 `#include <tl_templates/ascend/commrw.h>`（与 `gemm.h`、`simd_inst.h` 同一机制）。
- `tilelang/ascend/backend.py`：源码含 `tl_commrw::` 时追加 `comm_sdk.compile_options()`，只有两项：`-I $ASCEND_HOME_PATH/asc/include/comm_api/aicore` 和 `-U__cpp_concepts`（`asccomm.h` 引入的 `<kernel_operator.h>` 在 `-std=c++20` 下与 libstdc++ `stl_pair.h` 的 concepts 分支重声明冲突）。**`-U__cpp_concepts` 只对 comm kernel 生效**（已决定），普通 kernel 的编译参数不动（R12）。
- `tilelang/contrib/comm_sdk.py`：定位 SDK，优先 `TL_ASCEND_COMM_SDK`，否则 `$ASCEND_HOME_PATH`；自检 `asc/include/comm_api/aicore/asccomm/asccomm.h`，缺失时抛 `FileNotFoundError` 并指出 9.2.0 SDK 不含该头。这些选项进入 `AscendBinaryCache.make_key`。

---

## 5. matmul + allreduce 算法（W=2，已实现）

### 5.1 选型

| 方案                                                                                                         | 每 rank 流量（W 卡） | 依赖的原语                                                                | 评价                                                  |
| ------------------------------------------------------------------------------------------------------------ | -------------------- | ------------------------------------------------------------------------- | ----------------------------------------------------- |
| **A. 按列分带、各发半份、拥有者相加后发回**（选定，即 ring reduce-scatter + all-gather 在 W=2 的特例） | \|C\|                | `write_notify_nbi`、`write_nbi`、`notify`、`wait_flag`、SIMD 加法 | 确定的求和顺序；只用已在示例中 PASS 的原语            |
| B. `write_reduce_nbi` 远端 SUM                                                                             | \|C\|                | `write_reduce_nbi`                                                      | 求和顺序不定、bf16 累加精度未知、无示例；留作 M5 实验 |
| C. 整数原子 + 定点                                                                                           | —                   | `atomic_faa_nbi`（仅整数）                                              | 不适合浮点，排除                                      |

### 5.2 分块与核分工

- 输出 `Out` 为 M×N，按列分带：rank r 拥有列带 `[r·N/2, (r+1)·N/2)`。tile 128×128，K 方向 256、`T.Pipelined(num_stages=2)`；M、N 是 128 的倍数、K 是 256 的倍数。
- `BLOCKS = 16` 个 block（设备 28 个 AIC），每个 block 1 AIC + 1 个发射的 AIV（`T.MixedKernel(blocks, sids=1)`）。每 rank 拥有 `tiles_per_half = (M/128)·(N/128)/2` 个 tile；block bx 用 `T.Persistent([tiles_per_half], blocks, bx)` 遍历 `q = w·blocks + bx < tiles_per_half`，`m_tile = q // half`、`h = q % half`（`half = N/128/2`）。**两个 rank 用同一份 kernel 和网格，所以 tile q 在两个 rank 上由同一个 block 处理**——这是 flag 按 block 编址的前提。
- 每 peer 16 条 channel，block bx 用 `ch=bx`（一条 channel 一个发射 AIV）。
- buffer（都已注册，形状里的 `slots` 见 5.3）：

| buffer      | 形状                                   | 谁写                                                                                | 谁读                                                                         |
| ----------- | -------------------------------------- | ----------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| `Partial` | `(blocks, 128, 128)` bf16            | 本 block 的 AIC（Fixpipe）                                                          | 本 block 的 AIV                                                              |
| `Slot`    | `(blocks, slots, 128, 128)` bf16     | **对端** block bx（`write_notify_nbi`）                                     | 本 block bx 的 AIV                                                           |
| `Stage`   | `(2, blocks, slots, 128, 128)` bf16  | `Stage[rank]`：本 block 写（本地）；`Stage[1-rank]`：**对端** block bx 写 | `Stage[rank]`：本 block 读后发出；`Stage[1-rank]`：本 block 的阶段 ③ 读 |
| `Out`     | `(M, N)` bf16                        | 本 block（阶段 ② 写自己的列带，阶段 ③ 写对端的列带）                              | 用户                                                                         |
| `Flags`   | `(blocks·slots + 2·blocks,)` int64 | 对端 block bx（三类 flag 都由对端写）                                               | 本 block bx 的 `wait_flag`                                                 |

### 5.3 flag 与序号协议

`Flags` 布局：`[0, blocks·slots)` 是 slot flag（下标 `bx·slots + w`），`[blocks·slots, +blocks)` 是 `done`（`done_base + bx`），再后面 `blocks` 个是 `consumed`（`consumed_base + bx`）。flag 值是 launch 的序号 `seq`（进程级单调递增，由 Host 每次 launch 传入；不清零，`wait_flag` 按 `>=` 判定）。`slots` 取所有要跑的形状里 `ceil(tiles_per_half / blocks)` 的最大值（默认形状是 16，N=7168 时是 56），这样各形状的 flag 下标一致，可以共用一块 `Flags`。

每个 block 在一次 launch 里：

```
阶段 0   wait done[bx]      >= seq - 1     对端 block 上次 launch 的阶段 ② 已全部落地 → 它已消费掉 Slot[bx, w]
         wait consumed[bx]  >= seq - 1     (data=Stage[rank, bx])  对端 block 上次 launch 的阶段 ③ 已读完 Stage[rank, bx]

阶段 ①   for q in tiles（n_tile 落在对端的列带）：
             gemm → Fixpipe 写 Partial[bx]
             write_notify_nbi(Partial[bx] → 对端 Slot[bx, w], 对端 slot flag[bx·slots + w] := seq)   ch=bx
             drain                                                              Partial[bx] 下一轮要复用

阶段 ②   for q in tiles（n_tile 落在自己的列带）：
             gemm → Fixpipe 写 Partial[bx]
             wait slot flag[bx·slots + w] >= seq      (data=Slot[bx, w])
             UB ← Partial[bx]，UB ← Slot[bx, w]；SIMD：bf16 → fp32 相加 → bf16
             UB → Stage[rank, bx, w] 和 Out[自己的 tile]
             write_nbi(Stage[rank, bx, w] → 对端 Stage[rank, bx, w])        ch=bx
         drain；notify 对端 done[bx] := seq

阶段 ③   wait done[bx] >= seq      (data=Stage[peer, bx])
         for q in tiles（n_tile 落在对端的列带）：
             UB ← Stage[peer, bx, w] → Out[对端的列带]
         notify 对端 consumed[bx] := seq      (data=Stage[peer, bx])
```

正确性要点（每一条都对应一个实际出过的问题，见第 7 节）：

- **对端可见性**：阶段 ① 的数据与通知由同一个 `write_with_notify_nbi` 发出，通知在数据之后落；接收方看到 flag 即可读。阶段 ② 的 `write_nbi` 没有通知，用 `drain` 之后的 `notify(done)` 一次性覆盖该 block 的全部 push。
- **`Slot` 不被提前覆盖**：对端只有在阶段 ② 消费了 `Slot[bx, w]` 之后才会 post `done[bx] = seq`，所以阶段 0 等 `done >= seq-1` 即可。
- **`Stage` 不被提前覆盖**：`done` 在对端的阶段 ③ **之前**就 post 了，所以它不能用来保护 `Stage[rank]`；阶段 ③ 读完之后 post 的 `consumed` 才行。阶段 0 的第二个 wait 等的就是它。没有这个 flag 时存在竞争：对端下一次 launch 的阶段 ② 可能在本 block 的阶段 ③ 还在读 `Stage` 时就覆盖它。
- **顺序对 scheduler 可见**：三个 `wait_flag`/两个 `notify` 都带 `data=`，否则会被挪离它们守护的拷贝（4.1）。
- **AIC→AIV 的每 tile 握手**由 scheduler 生成：Fixpipe 写 `Partial[bx]` → `asc_sync_intra_arrive(PIPE_FIX)`，AIV 在读 `Partial[bx]`/发 comm 之前 `asc_sync_intra_wait(PIPE_S)`；`drain` 重读在途区域，所以下一次 Fixpipe 覆盖 `Partial[bx]` 一定在 `drain` 之后。
- **跨 launch 的序号必须 lockstep**：flag 值就是 `seq`，`wait done >= seq-1` 之类只有在两个 rank 的第 n 次 launch 都是 `seq = n` 时才有意义。Host 侧因此用**进程级**计数器（所有形状共用，`Flags` 也共用），并且**两个 rank 必须 launch 相同次数**——基准测试不能用 `do_bench` 那种按 rank 自适应的迭代数，示例里的 `bench_collective` 让每个 rank 跑同样的 `warmup + iters`，再对每调用耗时做 `all_reduce(MAX)`。
- **精度**：`Partial` 以 bf16 传输，加法在 fp32 完成后转回 bf16（两 rank 相同的舍入顺序，所以两个 rank 的 `Out` 逐位一致）。
- **缓存**：对端经 URMA 写入的 `Slot`/`Stage` 被本地 MTE2 读之前没有加 `l2_cache_ctrl`，M3 用两组输入轮换、在每次切换后校验输出，没有观察到陈旧数据；`wait_flag` 的读本身绕过 dcache。
- **超时**：`wait_flag` 默认 `1 << 32` cycles；调试时把等待改成 `1 << 30`（约 0.65 s）并在出错时 dump `Flags` 和 `ctx[3:5]`。

### 5.4 SIMD 加法

```python
with T.SimdVF():
    for i in range(TILE_M):              # 128
        for j in range(TILE_N // 64):    # 2
            a = T.simd.vld(ub_a[i, j * 64], dist="UNPK_B16")
            b = T.simd.vld(ub_b[i, j * 64], dist="UNPK_B16")
            a32 = T.simd.vcvt(a, "float32", part=0)
            b32 = T.simd.vcvt(b, "float32", part=0)
            T.simd.vsts(ub_a[i, j * 64], T.simd.vcvt(T.simd.vadd(a32, b32), dtype), dist="PK_B32")
```

生成 `__simd_vf__` 函数：`vlds_unpack<bfloat16_t>` → `vcvt<float>(PART_EVEN)` → `vadd` → `vcvt<bfloat16_t>(ROUND_R)` → `vsts_pack_b32`。高层 `T.Parallel` 写法在 `T.SimdVF` 里不支持 `T.Cast`，所以用显式的 `T.simd.*`。

### 5.5 2 卡数据流示例（M=256, N=K=2048）

rank 0 拥有列 0–1023，rank 1 拥有列 1024–2047。每个 rank 的 AIC 都算完整的 2×16 个 tile（`tiles_per_half = 16`，`slots = 1`）。rank 0 的 block bx：阶段 ① 算 tile q=bx（列带 1 的 16 个 tile 之一），把 bf16 partial 推到 rank 1 的 `Slot[bx, 0]`；阶段 ② 算 tile q=bx（列带 0），等 rank 1 的 partial，相加，写 `Out` 并推到 rank 1 的 `Stage[0, bx, 0]`；阶段 ③ 等 rank 1 的 `done[bx]`，把 `Stage[1, bx, 0]` 拷进 `Out` 的列带 1。rank 1 对称。每 rank 发送 32 个 tile、接收 32 个 tile，与 HCCL 两卡 ring allreduce 的流量一致。

参考结果：`ref = Σ_r (A_r.float() @ B_r.float().T)`，**在 CPU 上计算**，每个 rank 的 partial 先转成 bf16 再在 fp32 里相加（和 kernel 一样）。容差 `rtol=1e-2`，`atol = 2·eps_bf16·max|partial|`：Cube 与 CPU 的 fp32 累加顺序不同，partial 可能落在 bf16 舍入边界的另一侧，1 ulp 的翻转在两个 partial 相消处会被放大（实测 N=K=2048 最大 |err| 1.0，7168 为 2.0，两 rank 相同位置、相同值）。不能用 torch_npu 的 fp32 matmul 做参考：它在 NPU 上默认截到 HF32，反而比 kernel 更不准。

---

## 6. 验证结果

运行方式（每次先挑一对空闲卡）：

```bash
cd /home/l00970450/zuo/tilelang-fork
TL_COMM_CARDS=5,6 source ascend-commrw-activate.sh     # 或用 /tmp/opencode/comm_pp/run_on_idle.sh 自动挑卡
torchrun --nproc_per_node=2 examples/ascend/distributed/example_matmul_allreduce.py                 # N=K=2048
torchrun --nproc_per_node=2 examples/ascend/distributed/example_matmul_allreduce.py --n 7168 --k 7168
torchrun --nproc_per_node=2 examples/ascend/distributed/example_comm_pingpong.py                   # 通信原语自检
python -m pytest testing/ascend/language/test_ascend_comm.py testing/ascend/analysis/test_ascend_comm_aiv_rule.py -q
```

示例对每种形状：编译 → 100 次顺序 launch（两组输入轮换，第 1、2 次和第 100 次后各校验一次输出，并核对设备状态字和 flag 计数）→ `bench_collective`（20 次预热 + 200 次计时，两 rank 取最大；报两个数：**流上时间** = 每次 launch 前后各记一个 NPU event 的均值，**入队时间** = 主机 enqueue 一次的耗时。入队远小于流上时间时流上时间就是 kernel 时长；两者接近说明主机是瓶颈，该格作废重测）。

| M    | N=K  | tiles/rank | slots | 每 rank 每次流量 | 100 次调用          | 每次融合调用 |
| ---- | ---- | ---------- | ----- | ---------------- | ------------------- | ------------ |
| 256  | 2048 | 16         | 1     | 2 MiB            | OK，max \|err\| 1.0 | 47 µs       |
| 1024 | 2048 | 64         | 4     | 8 MiB            | OK，max \|err\| 1.0 | 123 µs      |
| 4096 | 2048 | 256        | 16    | 32 MiB           | OK，max \|err\| 1.0 | 427 µs      |
| 256  | 7168 | 56         | 4     | 7 MiB            | OK，max \|err\| 2.0 | 224 µs      |
| 1024 | 7168 | 224        | 14    | 28 MiB           | OK，max \|err\| 2.0 | 719 µs      |
| 4096 | 7168 | 896        | 56    | 112 MiB          | OK，max \|err\| 2.0 | 2747 µs     |

- 默认形状的 sweep 连跑 5 次（含 3 次背靠背重复）、7168 的 sweep 1 次，全部 exit 0。**唯一一次异常**：第一轮 sweep 在最后一行打印之后进程没有退出（卡在对最后的 `dist.barrier()` / `CommGroup` 退出阶段，约 1 小时后被我杀掉），之后 6 次没有复现，根因未定（第 10 节）。
- ping-pong（`example_comm_pingpong.py`，8 block × 50 轮，每轮 `dist.barrier()`，每轮校验数据和状态字）：通过，约 9 µs/轮。它验证了 `write_notify_nbi` → `wait_flag` → `read_nbi` → `drain` 这条链以及 channel 的 lock/unlock。
- 主机侧单测 **46 个**全部通过（`test_ascend_comm.py` 24 个，其中 4 个测 `AscendCommProfile`：ctx 布局、几何、参数校验、lowering 参数、共享 scratch、auto-schedule 下 comm 全在 AIV 分支、MixedKernel、AIC→AIV 跨核 flag、pass 标记/参数裁剪、`drain` 在途区域、**`data=` 区域只给 scheduler 且能排序其它管**、**示例 kernel 的 lowering（Fixpipe `(128,128,128,128)`、10 个 comm 调用的顺序与 AIV 分支、三类 flag 的编址）**、`SIMD_VF` 拒绝、`commrw.h` 常量互查、无 comm 不 include、缺 SDK 报错、bisheng 直接编译 ×2；`test_ascend_comm_aiv_rule.py` 13 个：多 AIV 规则；`testing/ascend/distributed/test_comm_group.py` 9 个：用假的 `_ffi_api` 和 CPU 张量测 `CommGroup`——注册的缓存与顺序 tag、拒绝非 NPU 张量、`empty/zeros` 先分配再注册、`make_ctx` 填出的 ctx 布局（单 channel 与多 channel 两行）、几何/kind 错误、`check_status` 解码并清零设备错误、`from_process_group` 建-comm、`close` 销毁——不需要 NPU）。
- **`.gitignore` 陷阱**：仓库的 `dist*/` 规则（给 Python 构建产物用的）会匹配所有 `distributed/` 目录，Host API 包、两个示例和 `test_comm_group.py` 一共 8 个文件此前一直被 git 忽略——`git status` 不显示、`git diff` 不包含、`git add` 会静默跳过，而且这个测试文件因此一度没被我跑过。补丁里在 `dist*/` 之后加了 `!distributed/`，并用 `git check-ignore -v` 确认过 8 个文件都已可见。
- 之前的回归记录（M1 2026-11-30 20:25、M2 21:30）：`testing/ascend/{language,transform,analysis,auto_schedule,layout}` 主机侧能跑的全部通过，失败项归类为卡打不开 / 缺 `ptodsl` / R12，没有本改动引入的回归。M3 的改动只在 Python 示例与 DSL（`data=`），没有改 C++，没有重跑全量回归。

### 6.1 消融：计算和通信重叠了多少（A1，2026-12-01 23:32 – 12-02 00:21，卡 5,6）

`--variant cube` 去掉全部通信（只留两个阶段的 GEMM 和落盘），`--variant comm` 把 GEMM 缩成 1 个 K 步（Fixpipe 需要 L0C 源，`T.clear` 在 L0C 上不支持），其余不变。三个变体签名相同、host 路径相同。时间取 `bench_collective` 的流上时间（µs，两 rank 取最大）：

| N=K  | M    | cube | comm | full | full − max(cube, comm) | 重叠率 (cube + comm − full) / min |
| ---- | ---- | ---- | ---- | ---- | ---------------------- | -------------------------------- |
| 2048 | 256  | 27   | 42   | 48   | 6                      | 0.77                             |
| 2048 | 1024 | 61   | 116  | 123  | 7                      | 0.89                             |
| 2048 | 4096 | 230  | 420  | 427  | 7                      | 0.97                             |
| 7168 | 256  | 208  | 103  | 224  | 16                     | 0.83                             |
| 7168 | 1024 | 672  | 370  | 712  | 40                     | 0.89                             |
| 7168 | 4096 | 2634 | 1436 | 2740 | 106                    | 0.93                             |

- **读法**：六行都满足 `full ≈ max(cube, comm)`（差 3–8%），即融合 kernel 的时长由较慢的一方决定，另一方几乎全部被掩盖。N=K=2048 是**通信受限**：`full − comm` 只有 6–7 µs，GEMM 全部藏在通信路径下面；N=K=7168（M ≥ 1024）是**计算受限**：`full − cube` 为 40 / 106 µs，即计算时间之外只露出 6% / 4% 的通信。
- **comm 列高估纯通信**：`comm` 变体含 1 个 K 步的 GEMM（2048 是 cube 的 1/8，约 3–29 µs；7168 是 1/28，约 7–94 µs）以及和 `full` 相同的 Fixpipe 与 `Partial → UB → Out` 拷贝，纯通信约等于 `comm − cube / (K / TILE_K)`。
- **作废与重测**：N=K=7168、M=4096 的 `full` 在 load 65 的一次测到 2966 µs，load 50 时 2740 µs（与第 6 节基线 2747 一致），取 2740；M=256 的 `cube` 第一次测到 338 µs 时入队时间是 457 µs（主机被抢占），重测两次都是 26–27 µs。规则：入队时间 ≥ 流上时间的格子重测。
- **卡对必须是 5,6**：同一 kernel 在含卡 7 的卡对上慢 8–20 倍（`full` 2048：卡 6,7 上 289 / 958 / 3649 µs，卡 5,6 上 48 / 123 / 427；`cube` 2048：卡 6,7 上 346 / 1243 / 4850，卡 5,7 上 348 / 1262 / 4808，卡 5,6 上 27 / 61 / 230）。已排除：两个变体的 AIC 生成代码逐行相同；带/不带 CommRW 编译选项编出的 `.o` md5 相同；主机入队只要 30 µs。根因未定（第 7 节第 19 条）。
- **对 B 组的含义**：2048 想快只能缩通信路径（每 tile 的 send+drain → wait → add+store → push 串行链），M=4096 的上限是 427 → 230 µs；7168 M=4096 的通信路径 1436 µs 里露出了 106 µs，先消这段间隙，上限 2740 → 2634 µs。

### 6.2 B1：`Partial` 多缓冲（2026-12-02 04:40 – 05:52，卡 5,6）

做法：每个 block 保留 `partial_bufs` 个 `Partial` 缓冲（`--partial-bufs`），连发 `partial_bufs` 个 tile 才 `drain` 一次，这样多条消息在飞，下一个 tile 的 fixpipe 不必等上一个 tile 传完。`pb` 循环在 trace 期展开（`[*range(partial_bufs)]`），否则 scheduler 对整组只做一次 intra 同步，第一条消息要等第二个 tile 算完才发。

| | ns=1（基线） | ns=2 | ns=4 |
| --- | ---- | ---- | ---- |
| 2048 full，M=256 / 1024 / 4096 | 48 / 123 / 427 | 48 / 118 / 408 | 47 / 118 / 407 |
| 2048 comm | 42 / 116 / 420 | 42 / 112 / 402 | 41 / 112 / 401 |
| 7168 full | 224 / 712 / 2740 | 226 / 715 / 2792 | 226 / 712 / 2743 |

- **结论**：只值 4.5%（2048 M=4096：427 → 407 µs），ns=4 与 ns=2 无差别，7168 在噪声内。`drain` 的固定开销不是瓶颈，**单个 channel 每条消息的带宽才是**（32 KiB ≈ 12.8K cycles ≈ 2.7 GB/s，与 R7 的 stamps 一致：把多条消息排在同一 channel 上不会变快）。
- **作废**：ns=1 的对照组落到了卡 6,7（290 / 958 / 3650 µs），不采用，基线取 6.1 节的数字。之后的测量脚本加 `ONLY=1`，不再回退到 5,6 以外的卡。
- **下一步（B2）**：把一个 tile 拆成 `split` 段走 `split` 个 channel（`--split`，每段一个 flag 字），验证带宽是否随 channel 数线性增长。

---

## 7. 踩坑清单（按发现顺序，均已修复）

| #  | 现象                                                                                            | 根因                                                                                                                                             | 修复                                                                                                                                                                                                              |
| -- | ----------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1  | `Partial` 一直是填充值 7.0，对端 `Slot` 收到的也是 7                                        | `T.copy(acc, Partial[bx, :])` 这种一维区域降成 `asc_copy_l0c2gm(..., nSize=16384, mSize=1, ...)`，不是合法的 NZ→ND fixpipe 形状，什么都没写 | **tile 在所有地方保持二维** `(128, 128)`：`Partial (blocks,128,128)`、`Slot (blocks,slots,128,128)`、`Stage (2,blocks,slots,128,128)`、`ub_a/ub_b (128,128)`；生成代码变成 `128, 128, 128, 128` |
| 2  | 一个 tile 正确，但 `Stage` 里是错的那一方                                                     | 两个 rank 都把约简结果写进对端的 `Stage[bx, w]`，而对端自己的阶段 ② 也往同一个位置写                                                          | `Stage` 加方向轴：`Stage[rank]` 是本 rank 发出的，`Stage[1-rank]` 是收到的                                                                                                                                  |
| 3  | `Stage[peer]` 永远是 0，`Stage[rank]` 每次 launch 内容却在变                                | 远端偏移用了 `peer·blocks·slots`；接收方的数组按**发送方**的 rank 编址                                                                 | 偏移用 `(rank·blocks·slots + bx·slots + w)·tile_bytes`                                                                                                                                                      |
| 4  | 12 个元素不匹配，两 rank 位置相同                                                               | 参考用了 torch_npu 的 fp32 matmul（HF32）                                                                                                        | 参考改到 CPU 上算                                                                                                                                                                                                 |
| 5  | 仍有 7 个元素差 0.5                                                                             | bf16 partial 的 1 ulp 翻转在相消处放大                                                                                                           | `atol = 2·eps_bf16·max\|partial\|`，并在文档里说明                                                                                                                                                              |
| 6  | flag 断言失败                                                                                   | `slots` 按最大形状取，小形状只用一部分下标；N=7168 时 56 个 tile 分给 16 个 block，后 8 个 block 少一波                                        | 断言只核对 `w·blocks + bx < tiles` 的 slot flag 和 2·blocks 个 done/consumed                                                                                                                                  |
| 7  | 第二个形状第一次调用就超时                                                                      | `seq` 每个形状从 1 重新计数，而 `Flags` 跨形状共用，`wait(seq)` 被旧值满足/对端等待新值                                                    | `seq` 改为进程级计数器                                                                                                                                                                                          |
| 8  | sweep 到 M=1024 时挂住，flag dump 里 slot 0 是 8083、slot 1–3 是 0                             | `do_bench` 按 rank 自适应迭代数，两 rank 的 `seq` 错开；rank 1 的 1024 形状调用在 rank 0 还跑 M=256 时就排队，等到 slot 1 的 flag            | `bench_collective`：两 rank 相同的 `warmup + iters`，`all_reduce(MAX)`；这是把第 7 条的教训推到底：**两 rank launch 次数必须相同**                                                                    |
| 9  | （分析发现，未复现）对端下一次 launch 的阶段 ② 可能在本 block 阶段 ③ 读 `Stage` 时覆盖它    | `done` 在对端阶段 ③ 之前就 post                                                                                                               | 增加 `consumed` flag（阶段 ③ 之后 post、阶段 0 等待），`Flags` 多 `blocks` 个字                                                                                                                            |
| 10 | 不带 `data=` 的 `wait_flag`/`notify` 被挪离它们守护的拷贝                                 | scheduler 只看区域，flag 与数据是两个 buffer                                                                                                     | `wait_flag(..., data=)`、`notify(..., data=)`                                                                                                                                                                 |
| 11 | `T.Persistent` 的 tile 数不被 blocks 整除时 `check_shape` 拒绝（N=7168、M=256：56 个 tile） | 只是示例自己的检查过严；`T.Persistent` 本身生成守护循环                                                                                        | `check_shape` 改成 `ceil`，kernel 不动                                                                                                                                                                        |
| 12 | 调试时出错后 dump 的 flag 后面全是 0                                                            | 出错后本 block 的 comm 全是空操作                                                                                                                | dump 时结合 `ctx[3:5]` 看第一个错误，不要按"后面没发"推断                                                                                                                                                       |
| 13 | 导出补丁时发现 Host API 包、两个示例和 `test_comm_group.py` 根本不在 `git status` 里        | `.gitignore` 的 `dist*/` 匹配 `distributed/`                                                                                               | `!distributed/`；新增目录后用 `git check-ignore -v` 核对                                                                                                                                                      |
| 14 | 手工打点时，`wait_flag` 之前/之后的 `stamp` 被排到了等待之后 | `wait_flag` 原来是唯一不带 scratch 区域的 `T.comm` 调用，scheduler 看不到它和相邻调用的依赖，会把它挪动（M=1024 的生成代码：`wait_flag, stamp, stamp, …`），夹住它的打点量出来是 0 | `wait_flag` 的 DSL 调用追加 scratch 作为 scheduler-only 区域（`AscendLowerComm` 仍裁成 5 个设备参数）；之后同一作用域所有 `T.comm` 调用按书写顺序成链，且不打点的融合 kernel 生成代码逐字节不变（第 4.1 节）。这一条对 `AscendCommProfile` 同样是前提：它贴着 comm 调用插 stamp，只有在 comm 调用按书写顺序执行时才有意义 |
| 15 | `Kernel expected 11 inputs, but 10 are provided` | 给 kernel 加 `Stamp` 参数时无条件写进了 `@T.prim_func` 签名，host 却只在 `--stamps` 时传。`@T.prim_func` 按源码解析签名，不能按 Python 条件增减参数 | `Stamp` 始终是 kernel 参数（不打点时每 block 1 个字），host 始终分配并传入；打点与否用显式的 `stamps` 开关传给 `run_shape`，不要再写 `stamp is not None` 这种随参数恒真的判断 |
| 16 | 机器 load average 100–400 时设备几乎用不了：`aclInit error 107001 Invalid device ID`（`Expected value: [0, 0)`）、单卡 `torch_npu` 初始化 30–90 s（平时约 10 s）、`npu-smi` 一条命令 60 s+ | 不是代码问题。单进程探针对照：同一时刻卡 0/3/5/6/7/1 可用而卡 2 超时，几分钟后又变；并发初始化与顺序初始化没有区别；失败是**超时**不是报错，成簇出现在负载高峰；设备健康状态 OK。`npu-smi` 利用率 0% 不代表卡能用 | 挑卡：利用率 ≤10% 的候选卡逐张跑 `torch_npu` 初始化探针（90 s 内必须通过），只拿通过的配对；运行脚本对 `107001` / `507034` / `HCCL_E_NETWORK` / 对端断开自动换卡重试（最多 12 次），日志里出现 `CommError` 或断言失败则停下不重试；队列用 `nohup setsid` 脱离会话，每轮记录 load average 和跑后利用率，异常轮次作废 |
| 17 | 打点版第一次调用就 `ERR_WAIT_TIMEOUT (detail 13)` | 两个 rank 各自 `tilelang.compile`，编完立刻发射；重载下一个 rank 的编译/加载比另一个慢得多，先发射的 rank 在 `wait_flag` 里等不到对端的 tile（预算 2^32 周期）。不带打点时碰巧命中缓存、两边同时发射，所以此前没暴露 | 示例在 `tilelang.compile` 之后加 `dist.barrier()`：设备侧超时预算只该兜底 launch 之间的抖动，不该兜底 rank 间的编译偏差。**已验证**：加上之后打点版 M=256 两个 rank 各 5 次调用全部 OK |
| 18 | 5 次调用全部 OK 之后，host 侧 flag 断言失败：slot flag 是 6 而 `done`/`consumed` 是 5（或三类都是 6） | 不是设备问题，是示例 host 流程的顺序错误：`--stamps` 的采样调用（10 次）排在 flag 检查**之后**，而两个 rank 之间没有 barrier——rank 1 检查完就继续采样，第 6 次调用已经把 flag 写成 6（正跑到一半时就是"slot 6、done 5"），rank 0 还在断言 flag == 5。我一度误判成"对端 kernel 末尾的 notify 晚到" | flag 审计挪到本形状最后一次 launch 之后（计时、采样都在前面），并在断言信息里带上期望的序号；仍保留同步后的短轮询，因为对端 kernel 末尾的 notify 确实不在本 rank 的流上 |
| 19 | 同一生成代码在卡 6,7 / 5,7 上比在卡 5,6 上慢 8–20 倍（`full` 2048：289/958/3649 vs 48/123/427 µs） | 设备侧变慢，不是主机：入队时间只有 30 µs；`cube` 的 AIC 代码与 `full` 逐行相同，编译选项不影响 `.o`（md5 相同）。只在含卡 7 的卡对上出现，换搭档（6 或 5）都慢；`npu-smi` 曾读到卡 7 空闲时 `Ctrlcpu Usage Rate 100%`（卡 5 当时 1%），但卡 5 在任务跑完后也会读到 100%，这个读数只能当旁证，根因未定 | 测量固定用卡 5,6（`run_on_low.sh` 的 `PREFER=5,6`），跑前/跑后各记一次 Ctrlcpu；换卡对的数字不互相比较 |
| 20 | 消融第一轮：`full` 比基线慢 8 倍、`cube` 比 `full` 还慢 20 倍，数字随卡对变 | 旧 `bench_collective` 只量主机墙钟（200 次 launch + 同步）。主机入队其实只要 30 µs，墙钟大是因为 kernel 在设备上真的跑了那么久（见第 19 条）；另外主机被抢占时短 kernel 的格子会被入队时间顶住（M=256 的 `cube`：入队 457 µs） | 计时改成流上时间（每次 launch 前后 NPU event）+ 入队时间两个数，入队 ≥ 流上时间的格子重测；`abl_table.py` 同时打印 load、卡对和两个数 |
| 21 | `T.Persistent([waves], blocks, bx)` 里每个 block 只算 1 个 tile，输出只剩对角块 | `T.Persistent(domain, wave_size, index)` 的循环变量按 `wave_size` 跨步取 `domain` 里的值，`domain` 必须是 tile 总数（`waves * blocks`），不是 wave 数；block 的 wave 号要自己用 `Q // blocks` 算回来 | 写成 `for Q in T.Persistent([waves * blocks], blocks, bx)` 再 `W = Q // blocks`；主机测试里按 loop var 名（`w_2`/`w_3`）和 tile 计数断言能抓住这类错误 |
| 22 | 想在 trace 期展开的小循环变成了 TIR 循环，scheduler 对整组只插一次 AIC→AIV 同步，`--stamps` 的 site extent 也多出一维 `[tiles, 1]` | eager builder 把 `for i in range(n)` 一律转成 `T.serial`，即便 `n` 是 Python int | 需要展开时用 Python 容器：`for pb in [*range(n)]`（body 在 trace 期复制 n 份，索引都是常量） |

调试手段（放在 `/tmp/opencode/comm_pp/`，临时脚本，见附录 B）：`Partial` 填 7.0 判断 Fixpipe 是否落盘；用 gloo 把 rank 0 的输入发给 rank 1 以便两边对同一份输入核对 `Partial`/`Slot`/`Stage`/`Out` 四个 buffer；带 `Debug[bx, k]` 标记的插桩 kernel 看每个 block 走到了哪个阶段；`wait_flag` 超时改短并在 `CommError` 时打印 `Flags` 和 `ctx[3:5]`。

---

## 8. 缓存、构建与补丁

### 8.1 缓存

- kernel key（`KernelCache._generate_key`）包含 `func.script()`、`pass_configs`、`compile_flags`、target、toolchain stamp；二进制 key（`AscendBinaryCache.make_key`）包含源码、`options`（含 `-I` 和 `-U__cpp_concepts`）、bisheng/CANN 版本。
- **头文件内容不参与任何 key**（R14）：只改 `commrw.h` 后 kernel 源码不变，`tilelang.compile` 直接命中旧目标文件。设备调试期间改模板头后清 `TILELANG_CACHE_DIR`（本环境是 `~/zuo/.environment/cache/ascend950-x86_64-release-v1/tilelang`）；重测编译器/checker 改动时给 kernel 函数换名。
- `import tilelang` 要在 `import tvm` 之前；`tilelang.lower` 含 `T.SimdVF`/`T.Persistent` 的 kernel 时放进 `with tvm.target.Target("ascend")`；pytest 不加 `-n`。

### 8.2 源码编译与可编辑安装

| 改动类型                                                                        | 操作                                                                                                  |
| ------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| Python（DSL、Host API、`vf_checker`）                                         | 立即生效                                                                                              |
| C++（pass、op 注册、`assign_core`、`ascend_pipe`、runtime、stubs、codegen） | 仓库根目录 `cmake --build build -j16 --target tilelang`（1–2 分钟；DEV 模式从 `build/lib` 加载） |
| 只改模板头（`commrw.h`）                                                      | 不用重建 libtilelang；清二进制缓存                                                                    |
| 新增 `.cc` 或 CMake 逻辑                                                      | 先 `cmake build`（`src/ascend/CMakeLists.txt` 的 glob 没有 `CONFIGURE_DEPENDS`）                |
| 从零重建                                                                        | `source activate-env.sh && pip install -e . -v --no-build-isolation`                                |

### 8.3 补丁

fork 里的改动都未暂存、未提交，以补丁形式交付（仓库根目录）：

| 文件                       | 内容                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| -------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ascend-commrw-m2.patch` | **当前有效的补丁**（12-02 00:30 按工作区重新生成，`git apply --check` 对干净的 `640fdcae` 通过）：M1 + M2 + M3 + `AscendCommProfile` pass（`comm_profile.cc`，`pipeline.py` 引用它，所以必须一起带上）+ 6.1 节的消融计时。基于 v0.1.16 `640fdcae`，`git apply --check` 对干净的 HEAD 导出通过。含全部已跟踪文件的修改和新增文件（`lower_comm.cc`、`commrw.h`、`comm.py`、`comm_sdk.py`、`ascend_comm.cc`、`stubs/hccl.{h,cc}`、`tilelang/ascend/distributed/*`、两个示例、三个测试文件、`.gitignore` 的 `!distributed/`），共 30 个文件。导出方式：临时索引（`GIT_INDEX_FILE`）里 `git add -A` 排除掉不交付的文件后 `git diff --cached HEAD`，真实索引不动 |
| `ascend-commrw-m1.patch` | M1 阶段的历史版本，已被 m2 取代，可以删                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |

补丁**不含** `design-tilelang.md`（本文档，单独保存）和 `ascend-commrw-activate.sh`（本机专用的环境脚本，路径写死），也不含工作区里原有的未跟踪文件（`ascend-aiv-allgather.patch`、`ascend-supernode-distributed-design.md`、`extra-info/`）和 `3rdparty/tvm` 子模块的本地改动。应用方式：

```bash
git apply ascend-commrw-m2.patch
TL_COMM_CARDS=5,6 source ascend-commrw-activate.sh && cmake build     # 新增了 .cc，必须重新 configure
cmake --build build -j16 --target tilelang
python -m pytest testing/ascend/language/test_ascend_comm.py testing/ascend/analysis/test_ascend_comm_aiv_rule.py \
                 testing/ascend/distributed/test_comm_group.py -q   # 46 passed
torchrun --nproc_per_node=2 examples/ascend/distributed/example_matmul_allreduce.py
```

SDK 方案：**整体使用 `cann-9.3.0-beta.1`**（编译器、CommRW 头、主机库同源；运行时库仍是 9.1.0）。曾考虑"9.2 编译器 + 9.3 头 + 9.3 `libhccl`"的混搭，因为存在 9.2 编 9.3 头的风险而放弃。

---

## 9. 文件改动清单（全部已完成，未提交）

新增：

| 文件                                                                                                                                                         | 内容                                                                                    |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------- |
| `tilelang/ascend/language/comm.py`                                                                                                                         | `T.comm.*` DSL、`configure`/`ctx_layout`、错误码、`_data_regions`、在途区域记录 |
| `tilelang/ascend/distributed/__init__.py`、`comm_group.py`、`_ffi_api.py`                                                                              | `CommGroup`、`RegisteredBuffer`、`CommError`、FFI 封装                            |
| `src/ascend/runtime/ascend_comm.cc`                                                                                                                        | HCCL 主机流程（root info、comm、注册、channel、远端地址、诊断）+ 11 个 FFI 注册         |
| `src/ascend/stubs/hccl.h`、`hccl.cc`                                                                                                                     | 惰性符号表、`memset_s` 重定向                                                         |
| `src/ascend/transform/lower_comm.cc`                                                                                                                       | `AscendLowerComm` pass                                                                |
| `src/tl_templates/ascend/commrw.h`                                                                                                                         | SIMD CommRW 无状态封装（lock/unlock、`ctx_ok`、`wait_flag` 超时）                   |
| `tilelang/contrib/comm_sdk.py`                                                                                                                             | SDK 定位与编译选项                                                                      |
| `examples/ascend/distributed/example_comm_pingpong.py`、`example_matmul_allreduce.py`                                                                    | 任意 rank 数的示例（`world`/`rank` 在编译期带入 kernel） |
| `testing/ascend/language/test_ascend_comm.py`、`testing/ascend/analysis/test_ascend_comm_aiv_rule.py`、`testing/ascend/distributed/test_comm_group.py` | 主机侧单测（24 + 13 + 9）                                                               |
| `design-tilelang.md`、`ascend-commrw-activate.sh`、`ascend-commrw-m2.patch`                                                                            | 本文档、环境脚本、补丁（不在补丁内）                                                    |

修改：

| 文件                                                                                | 内容                                                                                      |
| ----------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| `tilelang/ascend/language/__init__.py`                                            | 导出 `comm`                                                                             |
| `tilelang/env.py`                                                                 | `ASCEND_COMM_SDK = EnvVar("TL_ASCEND_COMM_SDK", None)`                                  |
| `tilelang/ascend/backend.py`                                                      | 源码含 `tl_commrw::` 时追加 `comm_sdk.compile_options()`                              |
| `tilelang/ascend/pipeline.py`、`tilelang/ascend/transform/__init__.py`          | 注册 `AscendLowerComm`                                                                  |
| `src/ascend/CMakeLists.txt`                                                       | 可选探测 hccl 头，定义 `TILELANG_HAS_HCCL`                                              |
| `src/ascend/codegen/codegen_ascend.{h,cc}`                                        | 预扫描 `tl_commrw::` → 条件 include                                                    |
| `src/ascend/op/builtin.{h,cc}`                                                    | 7 个 `ascend_comm_*` 算子                                                               |
| `src/ascend/transform/ascend_pipe.h`、`assign_core.cc`、`estimate_latency.cc` | pipe mask、钉 AIV、占位延迟                                                               |
| `tilelang/ascend/analysis/vf_checker.py`                                          | `SIMD_VF` 内拒绝；多 AIV 块的 channel 规则                                              |
| `.gitignore`                                                                      | `dist*/` 之后加 `!distributed/`，否则上面三个 `distributed/` 目录被当成构建产物忽略 |

不改：`ascend_module.cc`、host codegen、`dependency_analysis.cc`、`insert_sync.cc`、`insert_oob_padding.cc`。

---

## 10. 未决项与风险

| #   | 项                                                                                       | 现状                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | 对策                                                                                                                                                                                                                                                                   |
| --- | ---------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| O1  | 一次未复现的退出挂起                                                                     | 第一轮 sweep 在全部结果打印完之后两个 rank 都没有退出，之后 6 次 exit 0                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 还没有定位；再出现时用 `faulthandler.dump_traceback_later` 的包装脚本（附录 B 的 `run_with_dump.py`）拿到挂起点的栈                                                                                                                                                |
| R6  | channel 数量上限未知                                                                     | 每 peer 16 条可用；再多没测                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | 测上限要每个配置单独起进程、从 1 条逐步加、任一失败立即停                                                                                                                                                                                                              |
| R7  | `drain`/`wait_flag` 的延迟是占位值                                                   | 500 / 2000 / 5000 cycles，占位未改。`--stamps` 已实测（`AscendCommProfile`，M=1024 N=K=2048，2 卡 950PR，10 次 launch × 16 block 的中位数，117.6K cycles/次）：`write_nbi` 发射 ≈1.3K；phase 1 每 tile 的 `write_notify_nbi`+`drain` ≈12.8K（32 KiB 走单 channel ≈ 2.7 GB/s，是带宽而非固定延迟，与 16 channel 43 GB/s 一致）；`wait_flag` 等 fixpipe ≈0.3K/tile、等对端 tile ≈0.25K/tile、等对端 done ≈4.9K；收尾 `drain`（4 个未 drain 的 push）≈16K。占位值改成实测值之前先看调度效果                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | M4 用实测替换，必要时 DSL 暴露 `T.Task(latency, ii)`                                                                                                                                                                                                                 |
| R10 | `Partial` 以 bf16 传输多一次舍入                                                       | 与 HCCL allreduce 的数值未对比                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 可配 `comm_dtype="float32"`；M4 对比                                                                                                                                                                                                                                 |
| R12 | `-U__cpp_concepts` 只对 comm kernel 生效                                               | 普通 kernel 在该工具链下 include `<utils/std/cmath.h>` 仍会撞 `stl_pair.h`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 已决定不改普通 kernel 的编译参数                                                                                                                                                                                                                                       |
| R13 | `T.MixedKernel` 内嵌套 `T.Vector()`/`T.Cube()` 在 auto-schedule 开时报 `dup sid` | fork 原有问题，纯 copy 也复现                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | 按你的意见先记录、后面再决策；`tilelang/ascend/language/kernel.py` 里 `MixedKernel` 的 docstring 示例需要改掉或单独立项修复                                                                                                                                        |
| R14 | 二进制缓存不含模板头                                                                     | 改 `commrw.h` 需手动清缓存                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | 是否把模板头哈希进 key 属于 fork 级改动，暂不做                                                                                                                                                                                                                        |
| —  | 卡 4                                                                                     | PCIe link down，需管理员处理                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | 待你决定是否报给管理员                                                                                                                                                                                                                                                 |
| —  | L2 可见性                                                                                | 两 组输入轮换未见陈读；没有做随机/压力型的专门测试                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | M4 若出现，试拷贝的 `l2_cache_ctrl` 注解或 `T.comm.read_nbi`                                                                                                                                                                                                       |
| —  | 性能                                                                                     | 4096×7168×7168：2.75 ms/次；每 rank 每次 112 MiB 流量 ≈ 43 GB/s 有效带宽（单向 16 条 channel）。按生成代码看，下一个 tile 的 gemm（M 管）与上一个 tile 的发送是并行的，AIC 只在 Fixpipe 处等（`asc_sync_intra_wait(PIPE_FIX, 0)`）；真正串行的是：① 只有一个 `Partial[bx]`，所以 Fixpipe(w+1) 必须排在 `drain(w)` 之后（通信引擎直接从 GM 里的 `Partial[bx]` 读，`drain` 才证明它读完了）；② 每个 32 KB tile 一次 lock → post → `drain` → unlock，每个 block 同时只有一条消息在途，每条消息的延迟都被逐个暴露；③ 三个阶段按 block 顺序执行，阶段 ③（把收到的一半拷进 `Out`，约占一半的输出流量，纯 MTE2/MTE3）在全部 gemm 之后、AIC 空闲；④ 阶段 ② 里对端 tile 的 `wait_flag` 挡在 AIV 整条链（读 Slot/Partial → 加 → 写 → 发）前面，下一个 tile 的 Fixpipe 又排在它读 `Partial` 之后；⑤ 第二个 AIV 闲置（`sids=1`）。各部分的占比没有实测 | M4：先拆分实测 cube / 通信 / 拷出的占比；`Partial` 多缓冲（`Partial[bx, w % ns]`，scheduler 按区域自动排出复用顺序）+ 每 N 个 tile 一次 `drain`；跨 tile 的 `T.Pipelined`；第二个 AIV 做阶段 ③ 的拷出；更大的消息；与"TileLang gemm + HCCL allreduce"基线对比 |
| —  | 泛化                                                                                     | 只做了 W=2；SIMT 变体、`reduce_nbi` 未做                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | M5：通用 W 的 ring、SIMT、远端归约实验                                                                                                                                                                                                                                 |

---

## 附录 A：CommRW 设备接口速查（`asc::asccomm<>`，UB_CTP）

```cpp
init(__ubuf__ uint8_t* buff, uint32_t len);                         // UB ≥ 512B, 32B 对齐
template<bool commit=true, pipe_t commit_pipe=PIPE_S, pipe_t req_pipe=PIPE_MTE3, auto const& cfg=ASCCOMM_DEFAULT_CFG>
int32_t write_nbi(ChannelHandle ch, GM_ADDR dst, GM_ADDR src, uint64_t len);
template<...> int32_t read_nbi(ChannelHandle ch, GM_ADDR dst_local, GM_ADDR src_remote, uint64_t len);
template<...> int32_t write_with_notify_nbi(ChannelHandle ch, GM_ADDR dst, GM_ADDR src, uint64_t len,
                                            GM_ADDR notify_addr, uint64_t notify_val);   // notify_addr 须与 dst 同一远端 MR
template<...> int32_t write_value_nbi(ChannelHandle ch, GM_ADDR dst, T value);
template<typename T, asccomm_reduce_op op, ...> int32_t write_reduce_nbi(ChannelHandle ch, GM_ADDR dst, GM_ADDR src, uint64_t count);
template<pipe_t pipe=PIPE_S> int32_t commit(ChannelHandle ch);
template<pipe_t pipe=PIPE_MTE3> int32_t drain(ChannelHandle ch);    // 0 成功；0xFF 超时；(status<<8)|sub 错误
int32_t lock(ChannelHandle ch); int32_t unlock(ChannelHandle ch);  // 不可重入；仅同设备 AI Core 间共享 channel
```

intra 事件 id：`asc_sync_intra_arrive/wait` 的 id 至少到 13 可用（PTO 自己用到 `SYNC_AIC_AIV_FLAG=13`、`SYNC_FLAG_ID_MAX=16`），M3 kernel 里 scheduler 用到 id 0–4。

## 附录 B：探针与临时脚本（`/tmp/opencode/comm_pp/`，一次性，不进仓库）

- `cards.sh` / `run_on_idle.sh <log> <cmd...>`：按 `npu-smi` 挑一对没有进程的卡（优先 `{0..3}`，其次 `{5,6,7}`），`TL_COMM_CARDS=<pair>` 后 source 环境脚本再执行命令；`/tmp/opencode/activate-comm.sh` 是 `source` 到 fork 里 `ascend-commrw-activate.sh` 的兼容壳。
- `run_with_dump.py <seconds> <script> [args]`：`faulthandler.dump_traceback_later` 周期性打印各线程栈，用来定位挂起。
- `probe_mm.py <M> <N> <K>` / `ex_dump.py`：只 lowering 示例 kernel，把生成代码存成 `mm_gen.cc` / `ex_gen.cc`，看 Fixpipe 参数、comm 调用顺序和同步插入。`host_src.py`：经 `kernel.adapter.get_kernel_source(kernel_only=False)` 导出 host 包装。
- `mm_dbg.py <M> <N> <K> <calls>`：把 rank 0 的输入经 gloo 发给 rank 1，逐 buffer 核对 `Partial == own`、`Slot == peer partial`、`Stage == sum`、`Out == sum`。`mm_progress.py`：带 `Debug[bx, k]` 标记的插桩 kernel。`mm_hang.py`：`wait_flag` 超时改短，出错时打印 `Flags` 和 `ctx[3:5]`。
- 日志：`mm_c100.log`、`mm_sweep_a/b.log`、`mm_sweep_7k.log`、`mm_rep{1,2,3}.log`、`mmdbg*.log`、`mmhang*.log`。

`/tmp` 会被机器重启清空（2026-11-30 22:25 发生过一次，M0 的 spike 源码和日志因此丢失；结论都在本文档里）。需要长期保留的东西一律放 fork。
