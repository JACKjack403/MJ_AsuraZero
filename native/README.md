# Rust 决策计算

### 运行与故障隔离

构建后从 [run.cmd](../run.cmd) 启动。浑天、混天、魂天和大果模式每次任务共用一个后台 Python 进程，在进程内加载 Rust 决策库。CPU 计算按需运行，空闲时阻塞等管道消息，结束任务时关闭。昏天的分组在既有牌形线程中运行，最终同分随机与亮牌筛选沿用原流程。无需 GPU 或网络。

| Rust 文件 | 主要职责 |
|---|---|
| [order.rs](src/order.rs) | 昏天同分分组、振听、刻子与雀头保护 |
| [policy.rs](src/policy.rs) | 候选下标、牌效、攻守、二层比较、立直、换牌、吃碰杠 |
| [score.rs](src/score.rs) | 拆分、役种顺序、符数、番数、庄闲支付与特殊牌形 |
| [search.rs](src/search.rs) | 批量进张、摸切、筛选、听口估值、推演路径与换搭 |
| [table.rs](src/table.rs) | 多家风险、座位顺序、流局收支、点差和暗手推演 |
| [attack.rs](src/attack.rs) | 大果进攻、山读、末巡安全判断与最终排序 |

Python 保留请求与返回值转换、既有随机数流、对末位敏感的部分幂运算、分层搜索与限时控制、部分汇总及原算法回退。未传入窗口、截图、设备或点击权限。输入端独立复核编号、候选、禁打与牌组。异常或子进程失效时本次任务停用新进程。时间不足、缺少计算接口或超出支持范围时沿用原逻辑，过期结果不能触发点击。

退出助手后，双击 [run_classic.cmd](../run_classic.cmd) 回到此前的基础 Rust 加大果优化。它只设置本次启动的 ASURA_RUST_DECISION=0。ASURA_RUST_TILES=0 可关闭牌形及决策 Rust 接口，ASURA_DAGUO_FAST=0 会连同独立进程一起关闭。ASURA_DECISION_WORKER 只供计算进程和离线检查使用。

### 基础牌形接口

源码版启动时自动使用本工作区已构建且自检通过的 Rust 库。未构建时继续使用 Python。以下是基础接口或关闭新版决策计算后的分工。

| 入口 | Rust 的职责 | 仍由 Python 负责 |
|---|---|---|
| [efficiency.shanten](../efficiency.py) | 普通形、七对子、国士无双、四枚在手假听 | 非标准手牌、整手缓存、原有花色拆分接口 |
| [tiles._complete 和 _melds](../tiles.py) | 标准张数的和牌形、最大面子数 | 牌名、赤五、原手牌下标及旧版向听入口 |
| [strategy._outs](../strategy.py) | 一次调用枚举进张牌种 | 逐分支过滤库存、振听、实际余枚、估值与决策 |
| [大果搜索](../daguo_search.py) | 枚举进张牌种、批量筛选向听符合要求的舍牌 | 特征缓存、剩余张数、赤牌、禁打、候选排序与状态构造 |

不改变大果专用花色剪枝、候选排序、计分、时间预算、截图频率和按下复核。限时搜索仍可能因完成的推演层数不同而改选。

## 构建与验收

从工作区根目录执行。需要 Windows x64、项目原有 Python 3.10 虚拟环境及 x64 Rust 工具链。本机的工具链在忽略目录 `out/rust/bin` 下，脚本会优先使用它。其他工作区可使用 PATH 中的 Cargo。Rust 库不依赖第三方 crate。

```powershell
.\check_rust.cmd
.\check.cmd
```

[check_rust.cmd](../check_rust.cmd) 在子进程内设置开关，运行 Rust 测试、离线编译、基础牌形及大果搜索随机对照，再启用 Rust 跑 Python 全套测试和面板自检。要求启用却未能加载 DLL 时，后端选择测试会报错。命令结束后原终端的设置保持不变。

如需扩大回归样本，将本地历史目录作为参数传入。下面使用本机单独保存的决策快照目录，包含 `run_*/decisions.jsonl`。不要提交日志或截图。

```powershell
.\.venv\Scripts\python.exe tools\verify_rust_tiles.py --count 30000 --history out\history --benchmark
.\.venv\Scripts\python.exe tools\compare_rust_discards.py out\history
```

- 第一条命令保留 Python 为基准，直接调用 DLL 核对切牌前后向听、面子数、和牌、完整与受限库存的进张顺序。遇到不完整手牌会单独计数。计时仅覆盖一批进张枚举，不能据此推断整局或整机功耗。
- 第二条命令分别启动两个进程，在同一批大果请求上固定搜索时钟，保留每手初始预算，比较舍牌、回退原因、向听、进张、余枚、振听、评分等字段。同时检查各档位不完整手牌不会得到猜测的出牌。固定时钟只用于结果对照，实际时限要另测。
- [rust_tiles.py](../rust_tiles.py) 从本工作区的 `native/target/release/asura_tiles.dll` 加载牌形库。未构建时自动使用 Python。显式指定 `ASURA_RUST_TILES=1` 时，缺库会发出警告。加载失败、接口版本不符或自检失败会发出警告并沿用 Python。输入超出支持范围时，当前调用回到 Python。
- 要临时使用 Python，退出面板后从仓库根目录运行 `cmd /d /c "set ASURA_RUST_TILES=0&& call run.cmd"`。下次从普通入口启动时自动选择后端。不要在同一进程里切换后端，避免复用旧缓存。

## 计算边界

输入是按万、筒、索、字排列的 34 个计数，赤五与普通五共用四枚上限。计数按值传递，Rust 不保存外部指针。每个计算线程使用定长缓存，碰撞时先核对完整牌形键。没有后台采集或常驻计算线程。

向听支持剩余面子数 0 到 4 和相应的摸牌前后张数。听牌时枚举全部和牌张，包括库存为零的牌，供原规则核对振听。未听牌时按本分支库存过滤。换牌期间的非标准手数继续调用原算法。保留原有 [决策核心](../docs/DECISION_CORE.md) 的合法性检查与超时回退。

## 大果搜索优化

[run.cmd](../run.cmd) 在新版牌形库通过批量舍牌自检后默认启用。旧库缺少批量舍牌入口或该项自检未通过时停用整组优化，保留可用的基础 Rust 计算。基础库不可用时使用 Python。

开关在导入时读取，切换前须退出当前面板。要单独关闭大果搜索优化，从仓库根目录运行 `cmd /d /c "set ASURA_DAGUO_FAST=0&& call run.cmd"`。[run_daguo_fast.cmd](../run_daguo_fast.cmd) 则为本次启动显式请求启用两个开关，配合 `--self-check` 可检查优化是否生效。

- [牌形特征](../daguo_shape.py) 按单门计数和库存缓存，合并时保留万筒索运算顺序，按本手传入自风和剩余面子数。数牌缓存最多 8,192 项，字牌缓存最多 2,048 项。
- [进张和候选](../daguo_search.py) 保持原顺序。四枚在手的进张仍走原检查。批量舍牌只筛选向听相同的牌种，无法处理时回到原函数。振听、库存、赤牌、禁打及牌位映射仍由原规则处理。
- [下一手状态](../daguo_wait.py) 在未听时复用同一摸牌后的库存，完整比较后只为选中分支构造状态。进入听牌的分支仍逐个核对舍牌史、赤牌、荣和和自摸。保留候选遍历顺序、超时检查、整层提交和原时间预算。

在工作区根目录用 PowerShell 构建并验证。最后三条命令使用本机已有的 `out/history/run_*/decisions.jsonl`。可替换成本地其他快照目录。

```powershell
.\check_rust.cmd
.\run_daguo_fast.cmd --self-check
.\.venv\Scripts\python.exe tools\verify_daguo_fast.py --count 50000
.\.venv\Scripts\python.exe tools\compare_daguo_search.py out/history
.\.venv\Scripts\python.exe tools\compare_daguo_search.py out/history --timed
.\.venv\Scripts\python.exe tools\compare_daguo_search.py out/history --timed --reverse
```

[随机对照](../tools/verify_daguo_fast.py)检查进张、切牌和特征。[历史对照](../tools/compare_daguo_search.py)使用独立进程，可用 `--reference` 指定包含原版代码及原牌形库的目录。默认冻结搜索时钟，完整动作或回退原因有任何差异即失败。限时模式按原请求预算重放大果舍牌，分别报告动作和详细结果的差异。执行速度会影响实际能完成的推演层数。离线一致不能证明所有实战局面均会选出同一张牌。
