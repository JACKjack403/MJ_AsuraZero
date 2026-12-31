# Rust 基础牌形计算

源码版启动时自动使用本工作区已构建且自检通过的 Rust 库。未构建时继续使用 Python。以下入口保留原有函数签名、返回顺序和 Python 实现。

| 入口 | Rust 的职责 | 仍由 Python 负责 |
|---|---|---|
| [efficiency.shanten](../efficiency.py) | 普通形、七对子、国士无双、四枚在手假听 | 非标准手牌、整手缓存、原有花色拆分接口 |
| [tiles._complete 和 _melds](../tiles.py) | 标准张数的和牌形、最大面子数 | 牌名、赤五、原手牌下标及旧版向听入口 |
| [strategy._outs](../strategy.py) | 一次调用枚举进张牌种 | 逐分支过滤库存、振听、实际余枚、估值与决策 |

不改变大果专用花色剪枝、候选排序、计分、时间预算、截图频率和按下复核。限时搜索仍可能因完成的推演层数不同而改选。

## 构建与验收

从工作区根目录执行。需要 Windows x64、项目原有 Python 3.10 虚拟环境及 x64 Rust 工具链。本机的工具链在忽略目录 `out/rust/bin` 下，脚本会优先使用它。其他工作区可使用 PATH 中的 Cargo。Rust 库不依赖第三方 crate。

```powershell
.\check_rust.cmd
.\check.cmd
```

[check_rust.cmd](../check_rust.cmd) 在子进程内设置开关，运行 Rust 测试、离线编译、5000 组随机对照，再启用 Rust 跑 Python 全套测试和面板自检。要求启用却未能加载 DLL 时，后端选择测试会报错。命令结束后原终端的设置保持不变。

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
