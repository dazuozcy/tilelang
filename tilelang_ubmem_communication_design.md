# 面向 UBMEM 单边远程读写的 TileLang DSL 设计方案

> 状态：设计修订稿。本文区分“仓库现有能力”“第一阶段承诺”和“后续目标”，概念接口不代表现有代码已经实现。

## 1. 背景与目标

MegaMoE 的 Dispatch 和 Combine 通信建立在 UBMEM 对称显存之上：

- **Dispatch**：目标 rank 轮询本地元数据，确认数据就绪后，从源 rank 拉取 activation 和 scale；
- **Combine**：源 rank 将 payload 推送到目标 rank，再远程发布 ready 状态；目标 rank 轮询本地状态后读取本地 payload。

这类通信不是简单的集合通信调用，而是由以下操作共同组成：

1. 对称显存、channel 及远端地址管理；
2. 单边远程 `put/get` 数据搬运；
3. 传输发起、完成等待和通算重叠；
4. 状态发布、轮询和跨 rank 内存顺序；
5. workspace 退休、超时和错误传播。

本仓库没有 `T.shmem_ub_put_nbi` 接口。现有相关实现是：

- `CommGroup` Host 控制面；
- `T.team_scope` + `T.put/get/...` rank 层；
- `T.comm.*` CommRW 窄腰；
- `tl_commrw::*` 到 CANN `asc::asccomm` 的设备 wrapper；
- MegaMoE Stage4 中手写的 UB_MEM 地址映射、普通 DMA 和标量同步路径。

本设计的核心目标是：

> 采用“上层统一、底层双后端”：用类型化 `RemoteRef` 描述对称显存中的远端区域，用独立的 `T.symm.*` 表达操作意图和 release/acquire 语义，复用 TileLang 调度依赖设施；底层分别保留 `commrw` 和新增 `ubmem_direct` lowering，不统一 WQE 与 MTE 的执行模型。异步用户态 Event 作为后续扩展，不与现有自动 pipe 同步重复建设。

HCCL 不只负责 communicator 初始化和对称显存注册。两条路径都需要通过 HCCL 获取 channel 并解析 peer memory，但相似的是控制面初始化序列，不是 Device 通信协议：CommRW 将 channel handle 作为设备队列入口；UB_MEM 在 Host 解析地址后只保留 peer base/offset，设备数据面不再使用 channel handle。

## 2. 现有实现与本方案边界

### 2.1 两条不能混淆的数据面

| 项目 | 现有 CommRW 路径 | Stage4 手写 UB_MEM 路径 |
|---|---|---|
| Host 协议 | `COMM_PROTOCOL_UB_CTP` | `COMM_PROTOCOL_UB_MEM` |
| channel 用途 | handle 进入设备 `ctx`，贯穿 write/read/commit/drain | 主要用于 Host `HcclChannelGetRemoteMems`，之后设备数据面不使用 handle |
| 地址解析 | `remote_base[peer][window] + byte_offset` | local window base 加 signed peer offset，再加 region offset |
| 块数据传输 | AIV 提交 WQE，doorbell 触发 | 远端地址上的普通 DMA |
| local payload | 当前 `T.comm.write/read` 仅支持 GM | 可实现 UB ↔ remote GM |
| 完成机制 | channel/batch `drain` | MTE2/MTE3 pipe event，以及必要的跨 core 同步 |
| 标量与通知 | `write_value/write_with_notify/wait_flag` | `asc_store_dev/asc_stcg/asc_load_dev` 等 |
| DSL 状态 | rank 层和窄腰已经实现 | 尚无统一 DSL，主要是手写 AscendC |

主要代码依据：

- CommRW 窄腰：`tilelang/ascend/language/comm.py`；
- rank 层：`tilelang/ascend/language/comm_sugar.py`；
- 调度前展开：`src/ascend/transform/lower_team_ops.cc`；
- 调度后 lowering：`src/ascend/transform/lower_comm.cc`；
- CANN wrapper：`src/tl_templates/ascend/commrw.h`；
- UB_MEM Host 参考：`examples/ascend/distributed/copy/stage4_hccl.cpp`；
- UB_MEM 数据面参考：`examples/ascend/distributed/copy/mega_moe_stage4_comm.hpp`。

因此，UB ↔ remote GM、UB_MEM Event 完成、自动 GM staging 和类型化远端检查都属于新增能力，不能描述为对现有 `T.comm.write/read` 的简单改名。

### 2.2 保留现有 API 契约

现有 `T.comm` 继续表示 CommRW 窄腰：显式 channel handle、远端 `uint64` 地址以及 `commit/cfg/protocol` 等模板参数。现有 `T.put/get` 继续保留 `(peer, window, byte_offset, ...)` 的 rank 层含义。

本方案使用 `T.symm.*` 表示新的通用单边语义，避免复用 `T.comm.put/get` 造成签名和完成语义冲突。`T.peer` 是 `TeamScope.remote(...)` 的类型化扩展方向，而不是另建一套互不兼容的 peer/window 模型。

所有新块传输接口统一使用 `dst, src` 顺序；不把它与 `T.copy(src, dst)` 混称为同一参数约定。

### 2.3 新增 `transport` 维度，不复用窄腰 `protocol`

公共 Rank/Window 层应选择 `transport="ubmem_direct"` 或 `transport="commrw"`。`transport` 决定设备执行链、地址 ABI、完成机制和可用能力；Host 底层的 `COMM_PROTOCOL_UB_MEM/UB_CTP` 只是该 transport 初始化时使用的 HCCL channel protocol。

现有窄腰 `protocol` 不能直接承担 transport 分类，因为它会进入 `asc::asccomm<protocol>` 模板，而 UB_MEM 根本不经过 `asccomm`。当前实现还有以下限制：

- Python 窄腰接受 `ub_ctp/urce`，Host channel 获取却固定使用 `COMM_PROTOCOL_UB_CTP`；
- `TeamScope.__enter__` 初始化窄腰时没有转发所选 protocol；
- `asc::asccomm<protocol>` 是 CommRW 提交模型，不是 UB_MEM 地址直访模型。

因此，支持 `ubmem_direct` 必须同时实现：

1. Host transport 选择、对应 HCCL protocol 和 channel 获取；
2. transport 专属的设备初始化及地址参数；
3. 独立的通信原语展开；
4. 独立的完成、通知和内存序实现。

现有 `urce` 透传问题应单独修复并测试，不与 UB_MEM 支持混为一个已完成能力。

### 2.4 融合边界与禁止的隐式转换

复用范围：

- windows/peers 命名、校验和 Rank/peer 寻址；
- 类型化 RemoteRef 和本地 region 描述；
- Host 注册流程的代码结构与生命周期约束；
- source/destination region、release/acquire 依赖和通信副作用表达。

必须分离：

- WQE commit/drain/lock 与 MTE copy/event；
- CommRW channel handle `ctx` 与 UB_MEM peer base/offset 地址表；
- `write_with_notify` 单任务通知与“DMA 完成 + fence + release store”复合通知；
- reduce/atomic/batch 等后端能力声明。

以下做法不属于合法融合：

- 只添加 `PROTOCOLS["ub_mem"]`；
- 将 UB_CTP channel/address 直接交给 UB_MEM，或反向交叉使用；
- 用 `drain` 命名或模拟 MTE 完成；
- 将 UB_MEM 的 `put_with_notify` 当成单个 WQE；
- 混用两条数据面时只依赖程序顺序。

同一注册显存经不同 channel protocol 解析出的地址能否交叉使用，当前代码无法证明。在工具链文档和上卡实验明确之前，地址表、channel 和 `ctx` 必须按 transport 分别管理。若未来采用“UB_MEM 写 payload、CommRW 写 flag”等混合路径，必须先显式等待 UB_MEM payload 完成并执行必要屏障，不能假定两种硬件路径存在隐式顺序。

## 3. 设计原则

### 3.1 数据传输与通信策略分离

- `put/get` 是数据搬运方向：写远端或读远端；
- push/pull 是使用这些原语形成的通信策略；
- poll 是同步方式，不等于 pull，也不是数据搬运原语。

Combine 可以使用 `put + release store + acquire poll` 实现 push；Dispatch 可以使用 `acquire poll + get` 实现 pull。

### 3.2 数据面与控制面分离

- payload 使用面向块数据的 `put/get`；
- 小型元数据和状态字使用标量 `load/store/atomic`；
- payload 传输完成不自动意味着对端已经收到 ready 标志；
- 用户或高层模板必须显式描述“数据就绪”的发布与观察关系。

### 3.3 通用语义与后端实现分离

DSL 表达单边通信语义，但每个后端必须显式声明能力。当前设计只承诺 Ascend UB_MEM 的必要子集；CommRW、ACLSHMEM、NVSHMEM 等可以作为其他实现，不要求用相同指令或完成机制。

后端无法提供所要求的内存顺序、执行域或原子能力时必须报错，不能静默弱化语义。

### 3.4 复用调度器，不建立第二套同步系统

TileLang AutoSchedule 已根据 buffer 依赖插入 MTE2/MTE3 同步并分配物理 flag。UB_MEM 路径真正新增的核心能力是“类型化远端地址及其通信副作用”，异步 pipe 同步应尽量复用现有机制。

第一阶段不引入用户态 Event。需要显式控制时使用同步 `put/get` 和状态同步；后续 Event 必须证明其与 `InsertSync`、`T.Stage`、`T.Pipelined` 的组合规则。

### 3.5 保留融合 kernel 的细粒度调度能力

不直接提供黑盒 `T.alltoall()`。先提供可靠的单边通信、状态同步、错误处理和退休协议，再实现 Dispatch、Combine 和集合通信模板。

## 4. 总体架构

```text
Host CommGroup（按 transport 扩展）
    ├── 注册对称显存、获取对应 protocol 的 channel、解析独立地址表
    ↓
公共 Rank / Window / RemoteRef 层
    ├── peer、window、local region、release/acquire 和调度依赖
    ↓
T.symm.put/get/load/store/wait_until/test
    ├── 第一阶段 put/get 为同步完成，统一表达操作意图
    ↓
             transport
        ┌────────┴────────┐
   ubmem_direct          commrw
   remote VA + MTE copy  channel + WQE queue
   scalar load/store     write/read/notify
   MTE 完成 + DSB        commit/drain/lock
        └────────┴────────┘
    ↓
后续 TransferEvent / fused notify / staging
    ├── 分别定义两个后端的语义和能力，不假装底层执行相同
```

| 层次 | 主要职责 |
|---|---|
| Host 控制面 | UBMEM 注册、协议与 channel、peer 地址、窗口 ABI、生命周期 |
| 对称张量与远端视图 | 逻辑 shape/stride/region 描述，生成 peer 上的有效地址 |
| 数据传输原语 | 第一阶段支持 UB/GM 与 remote GM 的同步块搬运 |
| 状态同步 | release/acquire、状态轮询、错误传播；原子仅在后端明确支持时开放 |
| 编译器与 lowering | 执行域检查、依赖管理、地址映射、指令选择和 cache/fence 处理 |

## 5. Host 侧：扩展现有 `CommGroup`

### 5.1 不复建平行控制面

`CommGroup` 已实现 HCCL 初始化、按 tag 注册、窗口一致性检查、channel 获取、remote base 解析、`ctx` 构造和生命周期持有。本方案在其上扩展，而不是另建功能重复的 Pool 运行时。

可以保留 `SymmetricPool` 作为易用性包装，但其底层必须复用 `CommGroup`：

```python
# 概念接口；具体 Python 名称可在实现时调整
group = CommGroup(process_group)
group.register(x, tag="x")
group.register(combine, tag="combine")
ctx = group.make_ctx(["x", "combine"], transport="ubmem_direct")
```

`transport="ubmem_direct"` 在 Host 内部选择 `COMM_PROTOCOL_UB_MEM`，生成的 `ctx` 只包含该后端需要的初始化和地址信息，不包含供设备提交的 CommRW channel handle。`transport="commrw"` 保留现有 channel/remote-base ABI。

### 5.2 Window 地址模型和内部状态

公共 Window 抽象需要同时适配两种对称显存组织方式：

- Stage4/DeepGEMM：一整块对称 buffer 加内部布局；
- 当前 TileLang：多个独立注册的命名 window。

对 window `w`，两种地址表示满足：

```text
remote_addr_commrw = remote_base[peer][w] + byte_offset
remote_addr_ubmem  = local_base[w] + peer_offset[peer][w] + byte_offset

remote_base[peer][w] = local_base[w] + peer_offset[peer][w]
```

UB_MEM 控制面因此需要保存或导出：

```cpp
local_bases[num_windows];
peer_bases[num_peers][num_windows];
peer_offsets[num_peers][num_windows];  // signed byte offsets
rank;
num_ranks;
transport;
window_layout;
```

只有所有 window 都来自同一整块注册 allocation 时，才能证明各 window 共用同一个 `peer_offset[peer]`，并将其压缩为一维数组。多个独立 tensor/window 不能默认具有相同的 peer 基址差。

对 symmetric tensor 的视图或子区域：

```cpp
remote_region_addr =
    local_base[window]
    + peer_offsets[peer][window]
    + view_offset
    + region_offset;
```

公共抽象复用地址表达，不意味着两种 transport 的地址表可以交换。每个 window 必须保留其 transport 归属，并校验 peer、window、逻辑 region 和地址表来自同一次兼容的 Host 配置。

### 5.3 必须强制的约束

- 所有 rank 以相同顺序注册相同布局；
- 对称显存初始化和 channel 获取完成后进行集合同步；
- kernel 执行期间注册 tensor 和其所有者不能被释放；
- 对 peer、shape、dtype、stride、window 归属和注册范围进行检查；
- `rank` 和 `peer` 支持运行时值，避免为每个 rank 编译一份 kernel；
- Host `ctx`/offset ABI 必须与 device 读取布局一致；
- buffer 复用需要明确的 epoch 或生命周期协议，不能依赖未定义的对端进度。

### 5.4 peer offset 缓存策略

静态 peer 可以沿用 team_scope 入口绑定标量 Var 的方式。运行时 peer 索引需要 `peer_offsets[]` 可被设备动态索引，可采用 Stage4 的方式：

```text
GM peer_offsets
    → 每个 block 开始时复制到 UB
    → MTE2 → Scalar 同步
    → 后续 RemoteRef 地址映射复用 UB 中的值
```

实现应根据 peer 是否编译期常量选择策略，不强制所有场景都复制到 UB。动态 peer 只表示地址可以运行时选择，不表示资源可以无约束动态化：peer 必须属于 communicator，window 必须已在所有 rank 注册并交换，region 必须在 window 内；CommRW 对应 peer channel 和 UB_MEM 对应 peer 地址也必须在 Host 配置时已经获取。

### 5.5 communicator 与注册对象所有权

Stage4/DeepGEMM 可使用外部命名的 HCCL communicator 和进程生命周期注册池，而 TileLang `CommGroup` 当前自己创建、持有和销毁 communicator。两者不能直接互换 Host 对象。

融合公共控制面时必须指定唯一所有者，并明确：

- 是否允许导入外部 communicator，以及导入后的销毁责任；
- 同一内存在不同 communicator 上的注册关系；
- communicator、注册对象、channel 和地址表的生命周期；
- rank 间注册顺序、tag 和 window layout 的一致性；
- kernel 仍持有 handle/peer VA 时禁止提前释放对应资源。

近期复用的是注册流程、Window 抽象和校验逻辑，不是直接复用两个独立运行时对象。

## 6. Device 侧：类型化 `RemoteRef`

### 6.1 构造远端视图

```python
remote_x = T.peer(x_win, peer=src_rank)
remote_combine = T.peer(combine_win, peer=dst_rank)

src = T.peer(x_win, src_rank)[token_id, :]
dst = T.peer(combine_win, dst_rank)[token_id, topk_id, :]
```

概念表示为：

```text
RemoteRef {
    symmetric_buffer_id,
    peer_rank,
    logical_region,
    dtype,
    shape,
    strides
}
```

### 6.2 与普通 Tensor 的区别

`RemoteRef` 不是普通本地 `Tensor`：

- 普通 `T.copy` 默认不接受 `RemoteRef`；
- 跨 rank 块访问必须显式使用 `T.symm.get/put`；
- 远端标量访问必须显式使用 `T.symm.load/store`；
- IR verifier 应拒绝将 `RemoteRef` 误当作本地 GM 指针进行普通 load/store；
- RemoteRef 的地址求值不等于通信提交，不能在每个 SIMT lane 上隐式复制通信操作。

这可以避免把跨 rank 通信伪装成本地拷贝，并使通信 side effect、执行域和完成语义能够被编译器正确处理。

### 6.3 IR 表示必须先选型

实现前需要在以下方案中做出明确选择：

1. 新 storage scope，例如 `global.ubmem`；
2. Buffer 加运行时 peer 基址表达式及通信属性；
3. 独立 RemoteRef 高层节点，调度前再展开。

至少需要审计和适配：

- `AscendLayoutInference`；
- `AscendInsertOOBPadding`；
- `LegalizeSafeMemoryAccess`；
- `LowerAccessPtr`；
- buffer alias 和 UB 合并相关 pass；
- `VerifyMemory`；
- copy pipe 分类与 core 分配。

不能只增加 verifier 错误信息，而让前端提前把远端属性擦除成普通整数地址。

## 7. DSL API 与完成语义

### 7.1 第一阶段：同步块传输

```python
# 返回即完成后端定义的数据传输和本地缓冲区可用性保证
T.symm.get(local_dst, remote_src)
T.symm.put(remote_dst, local_src)
```

第一阶段优先支持连续区域：

| 路径 | 第一阶段语义 |
|---|---|
| remote GM → local UB | 返回后 local UB destination 可读取 |
| local UB → remote GM | 返回后 local UB source 可复用，写入满足 UB_MEM 可见性契约 |
| remote GM → local GM | 仅在后端有直接安全通路时支持，否则明确报错 |
| local GM → remote GM | 仅在后端有直接安全通路时支持，否则明确报错 |

“自动 UB staging、分块和双缓冲”不是第一阶段默认承诺。该能力需要新建 buffer、拆分 copy、管理生命周期并接入 multi-buffer 调度，应作为独立的调度前 rewrite 或显式模板实现。

同步语义意味着操作包含必要完成等待，不能像现有 team 层排队写一样在 `commit=false` 后立即返回。现有 team 层 source 必须保持到 `drain`，该约束不能被新同步 API 隐式继承或模糊化。

### 7.2 后续目标：异步块传输

```python
get_event = T.symm.get_async(local_dst, remote_src)
put_event = T.symm.put_async(remote_dst, local_src)
T.symm.wait(get_event)
```

异步接口必须满足：

- 返回只表示操作已经发起；
- `wait(event)` 等待指定传输完成，不等待对端生产数据；
- `put` 完成不代表对端已经观察到 ready 标志；
- Event 与 AutoSchedule pipe flag 的所有权和排序规则必须唯一、明确；
- 软件流水中跨迭代等待是合法场景，不能简单以“词法上未等待”报错。

在这些问题解决前，第一阶段通过同步传输和现有调度依赖保证正确性，不提前开放 Event API。

### 7.3 标量读取

```python
value = T.symm.load(ref, order="relaxed")
value = T.symm.load(ref, order="acquire")
```

`ref` 可以是本地或远端对称区域中的标量，但后端必须分别声明支持范围。状态读取需要绕过可能缓存旧值的 Scalar DCache，或使用后端的通信安全等价路径。

`relaxed` 不建立 payload 的 acquire 顺序；`acquire` 用于观察对端发布的数据就绪状态。只有实际观察到对应发布状态时，才形成发布—观察关系。

### 7.4 标量发布

第一阶段使用显式顺序，不在 store 中引入 Event 依赖：

```python
T.symm.put(remote_payload, local_payload)  # 同步完成
T.symm.store(remote_ready, value, order="release")
```

后续若引入 Event，可提供：

```python
T.symm.wait([tx0, tx1])
T.symm.store(remote_ready, value, order="release")
```

`after=[events]` 只能作为上述两个操作的明确 sugar，不得形成另一套隐藏等待语义。数据与通知融合应由独立、经过验证的 fused API 表达，不能与 release store 混成多个近似接口。

两个 transport 可以提供相同的高层通知保证——“对端观察到 ready 时，payload 已满足后端规定的可见性”——但 lowering 不同：

```text
commrw:
    write_with_notify -> commit -> ...
    # payload 和 notify 属于同一个通信任务；T.wait 前还需 flush pending 请求

ubmem_direct:
    put -> MTE/跨 core 完成等待 -> 必要数据屏障 -> remote release store
    # 必然是复合操作，不是一个 WQE
```

UB_MEM 不能将 `put_with_notify` 直接展开成无等待的 `copy_ub_to_gm + asc_store_dev`，也不能声称它与 CommRW 具有相同的单任务完成模型。

release 发布必须等待所有相关 AIC/AIV 的 payload 工作完成。仅等待当前 core 的 MTE event 不足以证明其他 core 发起的写已经完成；必要时使用跨 core inter arrive/wait，再执行数据屏障和状态写。多笔 put 共享一个 ready prefix 时，依赖集合必须覆盖该 prefix 发布的全部 payload，不能只等待最后一笔。

### 7.5 远端计数器

```python
# 仅在后端明确支持远端原子时开放
T.symm.atomic_add(remote_ref, delta, order="release")
```

现有 CommRW 有 `atomic_faa/atomic_cas`，但仓库内 UB_MEM 直访路径没有远端原子的实现先例。Stage4 的本地 `asc_atomic_add` 不能作为远端原子证据。

第一阶段 UB_MEM 不承诺远端原子。需要原子时可选择明确走 CommRW 的另一条协议路径，或在硬件指令、执行域和可见性验证完成后再开放 UB_MEM 原子。不能用普通远端读—改—写冒充原子操作。

### 7.6 阻塞等待、非阻塞测试和错误

```python
T.symm.wait_until(
    local_or_remote_ref,
    cmp="ge",
    value=expected,
    order="acquire",
)

ready_now = T.symm.test(
    local_or_remote_ref,
    cmp="ge",
    value=expected,
    order="acquire",
)
```

- `wait_until` 用于必须等待进度的路径；
- `test` 返回当前是否满足条件，只有成功时 acquire 才建立对应顺序；
- 第一阶段阻塞等待必须具有可观察的超时行为，默认超时触发设备错误或 trap，不允许静默返回后继续消费数据；
- 若后续提供可恢复等待，应使用单独的 `try_wait_until` 返回 `{pending, ready, error}`，避免改变 `test` 的布尔语义；
- 设备通信错误需要能够传到 Host，至少在 kernel 返回后通过状态字和 Host 检查报告，不能只表现为数值错误。

现有窄腰 `wait_flag(..., ret=True)` 能返回状态，但 rank 层 team 节点全部为 `void`，不能直接满足上述要求。错误传播是第一阶段正确性需求，不是可选 debug timeout。

## 8. MegaMoE 流程映射

以下代码展示目标语义，不代表现有 TileLang 已可运行。

### 8.1 Dispatch：poll 元数据，然后 get payload

源 rank 先向目标 rank 写入路由元数据；目标 rank 轮询本地元数据区域，确认记录有效后再从源 rank 拉取 token。

```python
T.symm.wait_until(
    src_metadata[expert_id, src_rank, slot],
    cmp="ne",
    value=0,
    order="acquire",
)

# token_id = decode_record(...)
T.symm.get(
    ub_token,
    T.peer(x_win, src_rank)[token_id, :],
)

# T.copy 保持现有 src, dst 语义
T.copy(ub_token, routed_x[ring_row, :])
```

`wait_until` 只证明元数据记录已发布，不替代后续 `get` 的传输完成等待。

`routed_x[ring_row, :]` 的复用还需要退休证明。若第一阶段尚未实现 epoch 协议，则示例只能用于单次 workspace，不允许宣称支持连续 launch 的 ring 复用。

### 8.2 Combine：put payload，再发布 progress

第一阶段使用同步 put：

```python
T.symm.put(
    T.peer(combine_win, dst_rank)[token_id, topk_id, :],
    ub_output,
)
T.symm.store(
    T.peer(combine_ready, dst_rank)[rank],
    published_prefix,
    order="release",
)
```

接收方轮询本地 ready prefix：

```python
if T.symm.test(
    combine_ready[src_rank],
    cmp="ge",
    value=required_prefix,
    order="acquire",
):
    T.copy(combine_win[token_id, topk_id, :], ub_input)
```

后续异步版本可先累计多个 put，再统一等待并发布 prefix。无论采用哪种形式，都必须保持三个语义独立：

- `put`：搬运 payload；
- 完成等待 + release store：在 payload 达到规定可见性后发布状态；
- acquire test/wait：成功观察状态后建立消费 payload 所需顺序。

## 9. Ascend lowering 与后端能力

### 9.1 UB_MEM 与 CommRW 分表定义

| DSL 操作 | UB_MEM lowering | CommRW 对应能力/差异 |
|---|---|---|
| `T.peer(buf, rank)[region]` | `local_addr + peer_offset[rank] + region_offset` | remote window base + byte offset |
| `get(UB, remote GM)` | `copy_gm_to_ub`，MTE2，并完成必要等待 | 当前窄腰 read 使用 local GM，不直接复用 |
| `put(remote GM, UB)` | `copy_ub_to_gm`，MTE3，并完成必要等待 | 当前窄腰 write 使用 local GM，不直接复用 |
| GM ↔ remote GM | 有直接通路才支持；staging 后续实现 | CommRW 已支持本地 GM payload，无需 UB staging |
| `symm.load` | `asc_load_dev` 或通信安全标量读取 | `wait_flag` 是本地 flag 轮询，不是通用远端 load |
| `symm.store` | `asc_store_dev/asc_stcg` 等合适路径 | `write_value` 等 channel 原语 |
| 同步传输完成 | pipe event，必要时跨 core 同步 | channel/batch `drain` |
| release 发布 | 完成等待 + cache/fence + 状态写 | `write_with_notify` 或 drain 后 signal，按协议定义 |
| `wait_until/test` | 通信安全轮询，规定错误和超时 | 现有本地 signed 64 位 `>=` 轮询仅是子集 |
| `atomic_add` | 第一阶段不支持 | 可使用已验证的 CommRW 原子路径 |

### 9.2 cache、fence 和执行域矩阵

实现前必须形成并验证以下能力矩阵，而不是只在 lowering 表中列指令名：

```text
{scalar AIV, SIMT_VF, SIMD_VF}
× {local, remote}
× {load, store, atomic}
× {relaxed, acquire, release}
```

每个单元格需要明确：

- 是否支持；
- 指令或 wrapper；
- payload 和状态字分别使用的 cache/bypass 模式；
- 所需 pipe、数据屏障和跨 core 同步；
- 完成可见性边界；
- 不合法时的 verifier 诊断。

Stage4 已说明这些选择不能省略：远端 payload 写、本地共享 workspace 写和接收侧读取采用不同 cache 策略；SIMT 元数据轮询与 scalar AIV `wait_flag` 也不是同一种实现。

本设计中的“put 完成”至少需要区分：

1. 本地 source 可以复用；
2. DMA 已离开本地 pipe；
3. 远端内存达到后端规定的可见性；
4. 对端通过 acquire 可以消费 payload。

release/acquire 协议依赖第 3、4 项，不能只用第 1 项替代。

### 9.3 通信提交者与 VF 合法性

CommRW 当前不能放入 SIMD_VF，同一 channel 也不能被两个 AIV 无条件重复提交。UB_MEM 普通 DMA 与 CommRW 的限制不同，但两者都必须定义：

- 调用语义属于 program、单个 AIV、SIMT lane 还是整个 block；
- 哪些执行域允许发起 `put/get`；
- 双 AIV 是自动分 channel、编译器加锁还是报错；
- 标量 store/atomic 是否由单 lane 执行；
- RemoteRef 表达式求值与通信提交如何区分；
- 后续 Event 的所有权属于哪个提交执行域。

合法性检查应复用并扩展 `tilelang/ascend/analysis/vf_checker.py`，不能留到 codegen 后依赖硬件行为。

## 10. 编译器、IR 与 pipeline

### 10.1 推荐 pipeline 落点

复用现有通信的两阶段结构：

1. **调度前**：展开类型化 team/symm 节点，确定远端地址、实际 copy/标量原语和必要的完成等待；
2. **调度中**：通过 source/destination `access_ptr` region 和通信 workspace `rw` region 保持数据依赖及程序序；
3. **调度后**：lower 到具体 extern wrapper 或 Ascend 指令；
4. **codegen**：保留必要通信属性、头文件和编译选项。

现有位置为：

- `AscendExpandTeamOps`：AutoSchedule 前；
- `AscendLowerComm`：调度和 tile-op lowering 后。

UB_MEM 可以复用该 pipeline 结构，但需要独立的展开和 wrapper 实现，不能机械映射为 `tl_commrw::*`。

现有 `AscendExpandTeamOps` 的 `ChannelState` 是 WQE 队列专用状态机：`commit=false` 排队、自动 doorbell、共享 channel lock/unlock、in-flight region 直到 drain。`ubmem_direct` 没有 doorbell、channel lock、channel drain 或 batch handle，不能复用这套状态转移。它应复用 region 依赖、分支状态合并和副作用排序的通用机制，并建立自己的 MTE 完成、source/destination 生命周期及 release 依赖状态。物理 MTE event 可由现有 pipe 同步设施管理，不要求第一阶段暴露用户 Event。

### 10.2 数据依赖和副作用

通信操作具有 side effect：

- 不能被普通 DCE 删除；
- 不能随意越过 signal 或其他通信操作重排；
- 完成等待与 release store 必须形成显式依赖边；
- 本地 UB/GM source/destination 必须以 region 暴露给调度器；
- 通信 workspace 的 `rw` region 可用于保持无显式数据参数的 signal/wait 的程序序；
- 编译器不猜测跨 rank readiness，也不自动创建业务层协议。

### 10.3 后续 Event 的额外要求

若后续引入 Event，至少需要补齐：

- TIR 句柄表示，不能直接假设存在 `!comm.event` 类型；
- 跨 `If/For/While` 的状态合并，可复用 team pending/locked/inflight 的状态合并思路；
- 与自动 pipe flag 的命名空间和物理资源分配规则；
- 与软件流水、跨迭代等待和 kernel 退出收尾的组合规则；
- Event 泄漏检查不能误报合法流水。

### 10.4 调度成本不是第一阶段性能证明

当前通信延迟模型使用固定估值，未按传输字节数、拓扑和 issue/drain 分开建模。第一阶段只以依赖和程序序正确为调度验收标准。

后续需要引入按字节数、peer 拓扑、issue/complete 分离的成本模型，才能据此评价 AutoSchedule 的通算重叠决策。

## 11. 编译器必须保证的语义

1. `put/get` 不隐含对端数据已经准备好；
2. `put` 完成和对端已经收到 ready 标志是两件事；
3. 同步 `put/get` 返回必须满足本文定义的本地缓冲区可复用/可读取语义；
4. release store 与成功的 acquire load/test/wait 组成发布—观察关系；
5. 只有成功观察到对应发布状态时，acquire 才保证相应 payload 的消费顺序；
6. release 前必须等待所有相关 core 的 payload 工作，并执行规定 cache/fence；
7. 通信操作不能被普通 DCE 删除或随意越过 signal 重排；
8. 编译器只自动处理本地依赖，不推断跨 rank 业务就绪条件；
9. 普通 Tensor 与 RemoteRef 混用、peer 越界、window 不匹配、dtype/shape 不一致，应在 Host 或 IR verifier 阶段报错；
10. 不合法 VF、重复 channel 提交和多 lane 重复通信必须在设备代码生成前报错；
11. 后端无法提供所要求的内存顺序、执行域或原子能力时，必须显式报错；
12. 阻塞等待超时和通信错误不能被静默吞掉；
13. workspace 复用必须有退休/epoch 证明，或由 API 明确限制为单次使用；
14. local memory space 必须保留到后端选择：CommRW 当前只接受 local GM payload，UB_MEM 的关键路径是 local UB；
15. 不同 transport 的 channel、地址表和 RemoteRef 不得隐式互换；混合数据面必须插入显式完成和内存序依赖；
16. CommRW 的 reduce、atomic、batch、lock 等能力不得自动视为 UB_MEM 能力，不支持时编译期报错。

## 12. 分阶段实施与验收

### 第一阶段：最小正确闭环

实现范围：

- 为公共层引入 `transport="ubmem_direct"`，扩展 `CommGroup` 使用 `COMM_PROTOCOL_UB_MEM`，生成与 CommRW 分离的 per-window 地址表和设备 ABI；
- 类型化 symmetric tensor、`T.peer` 和 RemoteRef 检查；
- 连续区域同步 `T.symm.put/get`，优先 UB ↔ remote GM；
- `T.symm.load/store/wait_until/test`；
- 基础 release/acquire、cache/fence 和跨 core 完成规则；
- AIV/VF 执行域检查；
- 可观察的 timeout/error 传播；
- AutoSchedule 开/关两条路径的依赖正确性；
- 单次 workspace，或一个最小退休协议。

验收测试：

1. **Host 集成**：真实 HCCL 注册、channel 获取、peer offset 和窗口不匹配错误；mock 测试仅用于补充分支覆盖；
2. **host-only lowering**：按程序序检查生成调用、地址和同步序列；
3. **2 卡原语测试**：put/get/signal/wait 的数值正确性；
4. **内存序测试**：payload 与 ready 的发布—观察关系；
5. **负例**：peer 越界、RemoteRef 普通 load/store、非法 VF、双 AIV 重复提交、window/layout 不匹配、local UB/GM memory space 误用；
6. **transport 隔离**：独立 window 的 offset 计算、UB_MEM `ctx` 不含设备 channel handle、跨协议地址/RemoteRef 混用被拒绝；
7. **错误测试**：timeout/error 注入，确认不会静默产生错误数值；
8. **调度测试**：AutoSchedule 开/关均通过，且 UB_MEM 不生成 commit/drain/lock；
9. **通知测试**：多笔 payload 共享一个 ready prefix 时覆盖完整依赖集合；
10. **Stage4 对比**：关键 release/acquire 和 DMA 序列与手写 UB_MEM 基线对比。

### 第二阶段：MegaMoE 协议和性能

- 2D strided region；
- peer offset 按静态/动态 peer 选择缓存策略；
- fused `put + signal`；
- 最小 epoch/retirement 完整协议；
- Dispatch/Combine 端到端模板；
- 非阻塞 poll 与计算任务的调度模板；
- 按字节数和拓扑的通信成本模型；
- 与手写 Stage4 对比正确性、通信耗时和通算重叠率。

### 第三阶段：异步与高级优化

- `put_async/get_async` 和 TransferEvent；
- Event 与 AutoSchedule、软件流水的统一规则；
- 多传输完成后的批量发布；
- GM ↔ remote GM 自动 UB staging、分块和双缓冲；
- 经过验证的远端 atomic counter；
- batch 聚合。

现有 `Batch.get_handle_ref` 尚未真正产生操作，直接 channel/batch 路径也缺少系统测试，因此 batch 不能作为第一阶段现成能力依赖。

## 13. 非目标与边界

- 不将所有通信隐藏到一个黑盒 `T.alltoall()` 中；
- 不假设不同 rank 的虚拟地址天然一致；
- 不把普通标量读写默认解释为通信安全或原子操作；
- 不承诺 `put/get` 自动解决跨 rank 数据就绪问题；
- 不把现有 CommRW 的 GM payload 能力描述成 UB payload 能力；
- 不把 UB_MEM 当成另一种 `asccomm` 队列协议，不生成无意义的 commit/drain/lock；
- 不在未经验证时交叉使用 UB_MEM 与 UB_CTP 的 channel 或 peer VA；
- 不让多个独立注册 window 默认共用一个全局 peer offset；
- 不承诺所有后端具有相同 GM→GM、Event、远端原子或执行域能力；
- 不用 host synchronize 实现 device-side 传输等待；
- 不在后端缺乏必要能力时静默弱化 release/acquire 或 atomic 语义；
- 不在没有退休协议时承诺 ring workspace 可跨 launch 复用；
- 不以 host-only golden 测试替代真实多卡协议验证。

## 14. 总结

推荐的落地架构为：

```text
CommGroup + transport
    管理对称显存、对应 HCCL protocol、独立 channel/地址表和生命周期

公共 Rank / Window / RemoteRef
    描述 peer 上的逻辑区域，保留 memory space、transport 和通信属性

T.symm.put/get + load/store/wait_until/test
    统一操作意图、完成契约和 release/acquire 语义

ubmem_direct | commrw
    分别使用 MTE copy/event | WQE commit/drain，保留各自性能和能力边界

后续 TransferEvent / fused notify / staging
    在不重复自动同步系统、不混淆后端完成模型的前提下增量加入
```

最关键的实施结论是：

> 融合控制面抽象和 Rank/Window/RemoteRef，保留两个 Device 后端；统一操作意图、依赖语义和发布—观察保证，不统一 WQE 与 MTE 的底层执行模型。`transport` 与窄腰 `protocol` 分离，地址表和 channel 按后端隔离。

这一路径既能映射 MegaMoE 的 Dispatch pull 和 Combine push，也能保留现有 CommRW 已验证的队列语义及 UB_MEM 直访的性能优势，并将正确性、错误处理和 workspace 生命周期作为后续性能优化的前提。
