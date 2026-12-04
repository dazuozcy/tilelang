# TileLang × Ascend CommRW：通信 DSL（AIV 直驱三层级）设计与验证

依据 `communication_panorama.svg` 的「DSL API 设计（AIV 直驱三层级）」表。分支
`distributed-zero-overhead-api`，基线 `640fdcae`（origin/v0.1.16）；对照
`feat/ascend-commrw-matmul-allreduce`（`99295ff7`，只作参考与对比，不整体搬用）。

## 1. 三层在 TileLang 中的落点

| 层 | 内容 | 位置 |
| --- | --- | --- |
| Rank 层（前端糖） | 以 *peer* 和 *对称窗口* 表达意图：`T.put(peer, "slot", off, src)`，写在 `with T.team_scope(...)` 内。每次调用只产生一个 `tl.ascend_team_<name>` 节点（与 `T.copy` 同样的模式） | `tilelang/ascend/language/comm_sugar.py` |
| Channel 层（窄腰） | 与 CommRW 15 个接口一一对应的 `T.comm.*` / `tl.ascend_comm_<name>` | `tilelang/ascend/language/comm.py`、`src/ascend/op/builtin.{h,cc}` |
| 模板实例化 | `tl_commrw::<name><commit, cfg<odr, fence, se, cqe, inline_en>, protocol>>` → `asc::asccomm<protocol>::...` | `src/tl_templates/ascend/commrw.h`、`src/ascend/transform/lower_comm.cc` |

前端糖不含运行时逻辑：它是编译期的选择器。`AscendExpandTeamOps`
（`src/ascend/transform/lower_team_ops.cc`）在调度器之前运行，把每个糖节点展开成窄腰原语，
并在那里做出设计中的编译期决定；调度器看到的已经是展开后的算子。

## 2. 前端糖 API

糖的调用面是扁平的，全部以 `T.xxx(...)` 书写：

| 糖 | CommRW 接口 | 说明 |
| --- | --- | --- |
| `T.put(peer, window, off, src)` | `write` | 本地 GM 写到 peer 的窗口 |
| `T.get(peer, window, off, dst)` | `read` | 读 peer 的窗口到本地 GM，`T.drain` 后有效 |
| `T.put_with_notify(peer, window, off, src, flag, value)` | `write_with_notify` | 数据与通知在一个任务里发出 |
| `T.put_reduce(peer, window, off, src, op)` | `write_reduce` | sum / max / min |
| `T.atomic_add(peer, window, off, fetch, value)` | `atomic_faa` | 远端 `+=`，旧值落到 `fetch` |
| `T.atomic_cas(peer, window, off, fetch, cmp, swap)` | `atomic_cas` | 远端比较交换 |
| `T.signal(peer, flag, value)` | `write_value` | 向 peer 的 flag 字写值 |
| `T.wait(flag, expected, data=...)` | `wait_flag` | 自旋到本 rank 的 flag 字 `>= expected` |
| `T.flush(peer)` | （`commit`） | 敲门铃：排队的传输开始 |
| `T.drain(peer)` | `drain` | 等待该通道已提交的传输完成 |

`with T.team_scope(ctx, program=..., peers=[...], windows={name: tensor}, stride=...)`
每个 kernel 声明一次（不是每个通信算子一次），计算代码可以写在它的里面或外面。
`max_peers` 不需要显式给出：`team_scope` 从 `ctx` 的长度推出它（`长度 = 8 + peers * (channels_per_peer + 窗口数)`），
显式给出时与长度核对，不一致在 trace 时报错。

进入作用域时只做两件事：在编译期预留的 UB 工作区上发出 CommRW 对象
（`T.comm.init`），以及把各个 peer 的通道句柄和远端窗口基址各绑定一次。
`cfg`（`wqe_entry` 的编译期常量）作为关键字参数传入，落在模板参数里。

`c=` 选择程序在该 peer 上的第几个通道（`program * stride + c`）。给出 `channels=`
时多个程序共享通道，此时编译器才在通道的排队前后插入 `lock` / `unlock`。

## 3. 编译器在展开 pass 里做的决定

- **commit**：传输一律以 `commit=false` 排队。敲门铃的位置由 pass 决定：所在循环的
  每次迭代结束、显式的 `T.flush`、该通道上的下一个 `T.drain` 之前，以及任意通道上的
  下一个 `T.wait` 之前（peer 无法回应尚未开始的传输）。
- **lock / unlock**：仅当 `program → channel` 的映射让多个程序共用一个通道时插入。
- **地址**：通道句柄与远端基址在入口解析一次，调用处只做「基址 + 偏移」。
- **在途区域**：每个通信算子带有仅供调度器使用的通信工作区读写区域（lowering 时丢弃），
  用来保持程序顺序；`T.drain` 额外带上该通道自上次 drain 以来读写过的数据区域，
  `T.wait` / `T.signal` 的 `data=` 标出 flag 所守护的区域。
- 热循环中没有逐算子的返回码检查（`ret=True` 时才生成返回值）。

## 4. Host 侧与编译链

`tilelang/ascend/distributed/comm_group.py` 的 `CommGroup`：创建 HCCL 通信器、注册设备内存、
按需获取 AIV 通道，并按 `T.ctx_layout(...)` 填充 int64 的 `ctx` 张量：
`ctx[8 + peer * channels_per_peer + channel]` 是通道句柄，
`ctx[remote_base + peer * n_windows + index]` 是 peer 侧窗口基址，前 8 个字保留。
原生实现 `src/ascend/runtime/ascend_comm.cc` 通过 `src/ascend/stubs/hccl.{h,cc}` 惰性解析
libhccl；CMake 找到 `hccl/hccl_channel.h` 时启用（`TILELANG_HAS_HCCL`）。
相对 feat 去掉了 `describe` / `links` / `remote_tags` 和错误状态字检查。

编译链与基线的 `T.gemm` / `T.copy` 相同，只多两步：
前端 → `AscendExpandTeamOps`（调度前）→ 布局推断 → `AssignCore` / `AutoSchedule` →
`AscendLowerTileOp` → `AscendLowerComm` → `CodeGenTileLangAscend` → bisheng。

## 5. Ctx 布局（`T.ctx_layout`）

`T.ctx_layout(max_peers, channels_per_peer, windows)` 返回
`{"channel_base": 8, "channels_per_peer", "remote_base": 8 + max_peers * channels_per_peer,
"windows": {name: index}, "numel"}`。Host 的 `CommGroup.make_ctx(windows)` 与 kernel 的
`T.team_scope` 必须使用相同的 `channels_per_peer` 和相同的窗口顺序。

## 6. 验证方法与结论

测试（均不需要 NPU）：

- `testing/ascend/transform/test_ascend_team_ops.py`（15 项）：每次调用一个节点、
  独占通道不加锁、共享通道的加锁范围、每个队列一次敲门铃、flush / wait / drain 前先敲门、
  入口只绑定一次、drain 的在途区域、空队列的 flush 是空操作、每个糖到达对应的窄腰原语，
  以及 bisheng 编译。
- `testing/ascend/distributed/test_comm_group.py`（9 项）：`CommGroup` 按布局填充 ctx。
- `testing/ascend/distributed/test_example_matmul_allreduce.py`（7 项）：通算融合算子的
  调用序列、入口绑定、`cube` 变体无通信、kernel 的 ctx 长度与读取位置和 Host 填充的布局一致，
  以及 bisheng 编译。
- `testing/ascend/transform` + `testing/ascend/analysis` 回归：725 项通过。

NPU 运行（2 卡，`torchrun --nproc_per_node=2 examples/ascend/distributed/example_matmul_allreduce_sugar.py`）：

- 默认配置（M=256 / 1024 / 4096，N=K=2048，每 peer 16 条通道）：两个 rank 各 20 次调用结果正确；
  设备端每次调用 45 / 121 / 420 us。
- `--split 2`（每 peer 32 条通道，M=256 / 1024）：两个 rank 各 10 次调用结果正确。
- `--variant cube`（无通信）：正确。

第一次上卡时发现的缺陷：示例没有给 `T.team_scope` 传 `max_peers`，kernel 按 8 个 peer 计算远端基址的位置
（`ctx[139..141]`），而 Host 按 `world=2` 填在 `ctx[43..45]`，内核读到 ctx 之外，设备报 507015。
修复即上面的「从 ctx 长度推出 `max_peers` 并校验」。

与 feat 的对比（`examples/ascend/distributed/compare_commrw_codegen.py`）：两个分支各自把
kernel lowering 成 AscendC，再比较两份源码。**对比口径**：

1. 数据面序列必须一致——按程序顺序列出所有搬运数据或同步的 CommRW 调用
   （write、write + notify、signal、wait、drain）；
2. 围绕它的控制面开销按设计应当不同，只报告不断言。

M=256、N=K=2048、16 个 block、rank 0、world 2 的结果：

| | feat（手写） | DSL |
| --- | --- | --- |
| 数据面调用 | 10 | 10（序列一致） |
| 传输调用带 `commit=false`（排队） | 0 | 4 |
| `tl_commrw::commit` | 0 | 4 |
| 入口的 ctx 加载 | 0 | 4 |
| 调用内部的 ctx 加载（通道句柄、远端基址） | 11 | 0 |
| 带状态指针 `&(ctx[0])` 的调用 | 10 | 0 |
| lock / unlock | 0 | 0 |

feat 的传输调用不带 commit 参数，commit 发生在其封装函数体内。

### 通算重叠率的对比方法

重叠率沿用 feat 的定义：`(cube + comm − full) / min(cube, comm)`，三个数都是流上时间（us，取各 rank 的最大值），
测量方式与 feat `design-tilelang.md` 6.1 节相同（每个形状 100 次顺序调用，20 次预热 + 200 次计时）。
入队时间不小于流上时间的格子视为无效，需要重测。脚本：`bench_overlap.py`（两个分支各跑一遍，
6 个形状 × 3 个变体）。

测量时踩到的问题，都会让数据无效：

- **卡上有别人的任务时，连主机到设备的拷贝都会失败。** 卡 6 的 AICore 被占到 99% 时，两个分支的 rank 1
  都在第一次 `make_ctx` 报 507034（流同步失败），此时还没有启动任何内核。
- **状态异常的卡对上 `cube` 慢 13–22 倍**（卡 0、2 上是 358 / 1289 / 4984 us，正常是 27 / 61 / 230 us），
  同一对卡上 `comm` 只慢约 2 倍。这种卡对上算出的重叠率没有意义，所以每组数据都用
  `cube` 的 M=256 一格（正常约 27 us）判断卡对是否正常。
- **跨组的卡之间没有直连链路。** 实测 0–2、5–6、6–7 可以取到通道，0–5、2–5、2–6 报
  `no UB_CTP link`。

### 同卡对比的实测结果（卡 0、2，两个分支背靠背各测两轮）

测量时没有状态正常的空闲卡对，这一组数据取自低负载但处于慢状态的卡 0、2（`cube` 的 M=256 约 350 us）。
每个格子按「当前方案第一轮 / 当前方案第二轮 / feat 第一轮 / feat 第二轮」列出，单位 us：

| N=K | M | cube | comm | full |
| --- | --- | --- | --- | --- |
| 2048 | 256 | 358 / 322 / 354 / 353 | 91 / 93 / 110 / 110 | 272 / 272 / 287 / 286 |
| 2048 | 1024 | 1271 / 1402 / 1438 / 1283 | 241 / 241 / 758 / 361 | 942 / 942 / 957 / 2772 |
| 2048 | 4096 | 4945 / 6243 / 7708 / 22610 | 853 / 1824 / 1008 / 1377 | 3629 / 7315 / 3650 / 5647 |
| 7168 | 256 | 4102 / 4094 / 5878 / 4092 | 239 / 239 / 283 / 282 | 3037 / 5335 / 5323 / 5362 |
| 7168 | 1024 | 13970 / 15324 / 13911 / 14049 | 754 / 753 / 888 / 888 | 11300 / 16223 / 11877 / 19895 |
| 7168 | 4096 | 57471 / 54972 / 56800 / 55022 | 2898 / 5214 / 3422 / 3418 | 48632 / 49096 / 49050 / 49147 |

结论：

1. **没有看到当前方案比 feat 慢。** 四次测量都稳定的格子里，`full` 相等（7168、M=4096：相差不到 1%）
   或当前方案略快（2048、M=256：272 对 287 us，两轮一致，快约 5%）。
2. **其余格子的差值不能用来下结论。** 这对卡上有间歇的干扰，同一个分支相邻两轮的 `cube`、`comm`
   最多相差 2–3 倍（例如 feat 的 2048、M=4096 的 `cube`：7708 对 22610 us），
   大于两个分支之间的差值。
3. **重叠率不能和 feat 的记录数据比较。** 慢状态下 `cube` 慢约 13–20 倍而 `comm` 只慢约 2–5 倍，
   算出的重叠率在 −4 到 13 之间，没有 feat 记录的 0.77–0.97 那样的含义。feat 的记录数据没有复现。
4. **`comm` 在两个稳定的格子里当前方案更快**（2048、M=256：91 对 110 us；7168、M=256：239 对 282 us，
   两轮一致，快约 15%）。可能来自控制面更轻（调用内部不再读 ctx），但只在慢卡上测到，需要在正常的卡上确认。

7168 的 `full` 正确性：两个分支交替各 10 次、每次 20 个调用 × 3 个形状，全部正确，0 次数值不符。
当前方案在这对卡上累计 16 次，只有最早一轮里的 2 次不符，之后连续 13 次正确；feat 累计 13 次，0 次不符。

### 尚未验证 / 尚未实现

- 在状态正常的卡对上与 feat 记录数据的重叠率对比没有做：测量期间没有这样的空闲卡对。
- 4 卡及以上的运行未做。
- 对比只覆盖了 1 个配置的 1 份基线源码；feat 一侧需要在那个分支上重新 dump。
- 未实现：SIMT lowering、WorkQueue 后端、多通道批量句柄、RoCE 专用注册、
  动态 shape 的 slot 阈值检查、错误状态字约定。
- 所有改动都未提交。
