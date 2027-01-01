# 第三阶段 · 决策核心

[返回架构](ARCHITECTURE.md) · [策略说明](STRATEGY.md)

## 现在用什么

[决策计算库](../native/README.md)由 runner.run 和命令行实战入口按任务启动。主进程中的 Engine 保留候选过滤、提示证据、版本选择和回退。普通的离线 engine_for 调用维持原路径，测试隔离进程使用 [verify_decision](../tools/verify_decision.py) 的限时通信模式。

浑天、混天、魂天和大果模式使用同一套接口。`engine_for(level)` 按档位取得实际运行版本。浑天和混天运行 `v1`，魂天运行 [mortal-shura-v2](../mortal_soul.py)，模型不可用时沿用 [soul-v3](../soul_stage4.py)，大果模式运行 [daguo-v1](../daguo.py)。昏天继续使用独立的异步读牌、分组和随机同分选择。

1. [TurnPolicy.capture](../play_policy.py) 从当前小局复制手牌、牌河、副露、换出的牌、食替限制、立直提示和[公开桌面](../table_state.py)。快照不包含截图、指针坐标、输入设备或可变的牌局对象。
2. [Engine.resolve](../decision_core.py) 接收 `Request`，返回 `Result`。其中 `Action` 表达出牌、立直、换三张、吃碰杠、主动放弃或等待。出牌下标从零开始。省略 `allowed` 时按当前牌面筛选，空元组表示无可选牌。提示和最新舍牌不符时返回 `wait`，执行层继续核实，不能点跳过。
3. [Tactics](../tactics.py) 负责缓存、复读和坐标转换。和牌优先、紧急跳过、无观察器时的役牌碰、少量未知牌的保底出牌和点击前复核仍由现有流程处理。副露和出牌都要核实结果后才写入牌局状态。

## 读一条决策记录

| 字段 | 看什么 |
|---|---|
| `request.kind` | `exchange` 换三张、`response` 响应他家舍牌、`own_kan` 自家杠、`riichi` 立直或 `discard` 出牌 |
| `request.table` | 本次计算时的原始顺序、公开信息和限制。回放时保留赤五、换出牌、食替及已确认牌河 |
| `requested_version`、`version`、`fallback` | 原始算法、实际返回结果的算法和引擎内部回退原因。前台丢弃的迟到任务另查场次事件 |
| `budget_ms`、`elapsed_ms` | 引擎解析请求时可用的预算和计算耗时，均以毫秒记录。不能覆盖移动、重新取图和客户端响应 |
| `action`、`evaluation` | 推荐动作及可选的评估。存在出牌下标时，按 `request.table.hand[action.index]` 还原牌名 |
| `call_plan`、`call_comparison` | 可选的鸣牌后预案和各路线比较。只有之后的实际余牌匹配，预案才可能被执行 |

例如 `action.kind` 是 `discard` 且 `index` 为 3，先看当时手牌数组第 4 项。若 `events.csv` 记录的确认牌名不同，依次找复读、亮牌限制、改选和旧动作回执，详见[保护与恢复](PROTECTION.md)。不能用下一帧重排后的第 4 张反推原选择。

## 只换一个算法

[魂天模块](../soul.py) 分为对手模型 `model`、攻守判断 `defense`、推演 `search` 和计分 `score`。以下离线示例使用原有模型，换成实现 `read` 和 `risk` 的新模块即可单独比较对手判断。也可继承 `Current` 只覆盖 `discard` 或 `declare`。

```python
import soul
import soul_opponents
from decision_core import Current, Engine, Request, Table
from strategy import SOUL
from table_state import Position, Rival

class Trial(Current):
    version = "trial-1"
    modules = soul.Modules(model=soul_opponents)

hand = tuple("1m 3m 1p 2p 3p 4p 5p 6p 4s 5s 6s 1z 1z 5m".split())
position = Position((Rival("left", ("1z",), True),), dealer="left")
request = Request(Table(SOUL, hand, position=position), "discard")
for engine in (Engine(), Engine(Trial())):
    result = engine.resolve(request)
    print(result.version, result.action, result.fallback)
```

用 `Tactics(level, engine=Engine(Trial()))` 仅给一个会话注入实验算法，换回 `Engine()` 即使用第三阶段的 `v1` 基线。默认对局不会并行计算多个版本。第四阶段或实验版报错、返回不合法的下标或组合、超时返回时，当前请求回到基线并关闭追加推演。魂天对已确认舍牌的鸣牌请求超时后跳过。大果模式在鸣牌比较失败或超时时也跳过。魂天同巡复读会先检查能否复用完整决策，若无法复用且搜索时限已过，则按当前快照快速判断，保留流局收支。复用发生在 Tactics 层，单条请求回放不会恢复上一条请求的缓存。基线自身的错误按原流程上报。版本切换是开发接口，面板显示五档策略。

混天的出牌搜索软时限约为 85 毫秒，魂天和大果模式约为 240 毫秒。深度推演前检查 `request.deep`，循环中用 `perf_counter()` 检查传入的绝对截止时间 `deadline`。同巡复读、亮牌重算和回退共享截止时间。单次计分或基础判断可能跨过期限，进程内无法抢占不主动检查时间的模块。不得在热路径上启动无界搜索。

## 用真实决策做离线对照

在仓库根目录用具体的本机记录路径替换示例路径。命令按文件顺序逐条重算，默认最多 50 条，无需打开游戏或连接网页。

```powershell
.\.venv\Scripts\python.exe decision_log.py .\out\run_日期时间\decisions.jsonl --limit 20
```

[记录器](../decision_log.py) 每次请求写一行，缓存命中不重复计算出牌。格式版本为 `schema=1`。记录包含相对开局时间、请求、请求版本和实际版本、回退原因、剩余预算、计算耗时、推荐动作及可用的评分信息。写入失败后本局停记。可用 `elapsed_s` 对照同目录的 `events.csv`，确认是否取消、重试或已核实出牌。仅保存本机策略可见的信息，分享前仍需检查手牌和点数。

命令比较动作类型、出牌下标、换牌下标或副露组合。时间预算和缓存会影响完成的推演层数。要比较具体新版本，可对同一行 JSON 解码后的对象调用 `replay(entry, Engine(Trial()))`。固定牌例和回退测试见 [test_decision_core.py](../tests/test_decision_core.py)。单步回放只能比较相同局面下的选择，不能据此估计整局胜率。
