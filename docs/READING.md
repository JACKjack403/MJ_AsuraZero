# 第一次接手修罗助手

[项目首页](../README.md) · [开发环境](DEVELOPMENT.md) · [验收清单](TESTING.md)

想知道一次出牌为什么发生，先从同一场的 `events.csv` 找到操作，再沿下图追到当时的手牌、策略请求和执行回执。只看算法返回值会漏掉亮牌限制、换位复核和已经发送但还没收到反馈的情况。

## 一次任务如何运行

```mermaid
flowchart TD
    P["面板 Panel"] --> W["客户端或专用 Chrome"]
    P --> E["Electron 主进程"]
    E --> Y["electron_worker.py"]
    W --> R["runner.run 任务互斥与场次循环"]
    Y --> R
    R --> M["Match 每场新建"]
    M --> S["Session 按帧处理当前小局"]
    M --> O["Observer 后台读取公开牌"]
    O --> F["Journal 确认变化，再由 Feed 发布"]
    F --> T["Tactics 管理回合和鸣牌状态"]
    S --> T
    S --> H["昏天后台读牌与候选分组"]
    T --> D["TurnPolicy 冻结输入，Engine 计算选择"]
    H --> V["新图复核与输入"]
    D --> V
    V --> C["后续画面确认余牌或阶段变化"]
    C --> S
```

| 范围 | 谁负责 | 什么时候可以丢掉旧信息 |
|---|---|---|
| 一次任务 | [runner.run](../runner.py) 持有互斥和窗口，按 `position` 循环 | 停止、交还控制或任务结束。窗口可跨场使用 |
| 一场对局 | [Match](../series.py) 记录入桌、结算和续局，创建本场日志与观察器 | 下一场创建新 Match。上一场留下的成绩页仍可能可见 |
| 一小局 | [Session](../main.py) 的 `index`、[RoundState](../play_state.py) 与 [Journal](../river_log.py) 的 `round` | 新小局清理牌河、副露、禁打和牌数保护，不能把暂时遮挡当成新小局 |
| 一巡 | `Session.reset`、[ShortTurn](../short_turn.py) 和 [Tactics.reset_turn](../tactics.py) | 换巡会重置本巡时间和选择。同巡读不清时重读，不应重新分配整轮搜索时间 |
| 一次输入 | [GameInput](../play_input.py) 和具体窗口 | 按键回执表示操作已发出。确认余牌、下一巡或明确阶段变化后再结束跟踪 |

## 按问题选择入口

| 想弄清的问题 | 先读 | 再查 |
|---|---|---|
| 为什么选了这张牌 | [策略说明](STRATEGY.md) | [决策请求与离线重算](DECISION_CORE.md)，核对 `allowed`、`locked`、`fallback` |
| 为什么画面有按钮却没点 | [识别过程](RECOGNITION.md) | [鸣牌状态](../play_state.py)、[按下前复核](../turn_guard.py)，确认提示和舍牌是否仍匹配 |
| 为什么重复提示、超时或改选 | [保护与恢复](PROTECTION.md) | [实际故障记录](STABILITY.md)，先区分按下前和按下后 |
| 为什么上一桌结束了却没有进入下一桌 | [Match.advance 与 Match.settle](../series.py) | [结算识别](../end_text.py)、[续局询问](../rematch.py)，核对任务场次是否已满 |
| 为什么后台画面正常却没收到输入 | [输入与通信](TRANSPORT.md) | [网页窗口](../web_window.py)、[Electron 取图](../electron/surface.cjs) 和 [引擎](../electron/engine.cjs) |
| 如何定位其他文件 | [架构与模块入口](ARCHITECTURE.md) | [测试与工具索引](TESTING.md) |

## 用一次舍牌串起日志

1. 在本机 `out/run_*/events.csv` 找到 `discard`，记录 `elapsed_s` 和当时的小局。先看同一巡前面有没有 `decision_timeout` 或 `discard_cancelled`，再查后面的 `discard_confirmed`。同时出现两次同名牌时，以时间和操作顺序区分。
2. 在同目录 `decisions.jsonl` 查相近时刻、操作类型相同的请求。出牌请求的 `request.table.hand` 是当时的顺序，`action.index` 从零开始。核对 `evaluation.tile` 和目标牌。鸣牌后直接使用预案、超时保底或昏天分组时，未必有单独的出牌请求。
3. 若策略依据的牌数可疑，用 `river_events.jsonl` 的 `round`、`seconds` 对齐。先看 `observed`，再看 `added`、`corrected`、`shorter` 和 `melds`。`rivers.json` 是最近写出的快照，不能直接代表故障发生时的桌面。
4. 已开启调试时，查看对应时刻的图。若存在 `*_anomaly_*.png` 和同名 JSON，可同时复核图像与当时的牌桌定位。按秒留存的 JPG 可能错过发生问题的那一帧。
5. 确认问题属于识别、策略、输入还是后续确认后，再选对应测试。实战日志可能含昵称、手牌和点数，留在本机，分享前先脱敏。

## 入口与副作用

- [run.cmd](../run.cmd) 在项目虚拟环境中启动 [launch.pyw](../launch.pyw) 和面板。启动失败先看 `out/startup-error.log`。直接运行 [main.py](../main.py) 的命令行会进入房间测试流程，可能操作真实客户端。
- [observe.cmd](../observe.cmd) 调用 [observe.py](../observe.py)，用于只读采集或分析。采集可写本机记录，不发送打牌操作。
- [check.cmd](../check.cmd) 运行 Python 测试发现和面板自检。Electron 的 Node 测试单独运行，见[通信说明](TRANSPORT.md)。
- [rematch.py](../rematch.py) 作为模块加载已有模型，直接执行文件会走模型重建入口。训练工具也会生成文件，常规阅读和回归无需运行它们。
- 启动脚本在加载 OpenCV 之前禁用 OpenCL。复测优先使用已有截图和日志，常规性能检查无需额外轮询显卡。

维护时请把阈值、单位和例外条件写在对应模块旁。若只补说明，Python 使用独立的 `#` 行，JavaScript 使用独立的 `//` 行。修改文档字符串会改变运行时的 `__doc__`，在模板字符串内部加入注释也会改变生成内容。
