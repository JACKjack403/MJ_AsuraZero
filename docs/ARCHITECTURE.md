# 架构与修改入口

[返回项目首页](../README.md) · 以下命令均在仓库根目录运行。

## 对局数据流

从[任务与场次生命周期](READING.md)开始，按需查[识别依据](RECOGNITION.md)、[超时与恢复](PROTECTION.md)和[底层输入](TRANSPORT.md)。

1. [识别](../play_read.py) 读取手牌和鸣牌选项。Offer 保留按钮位置及已读牌面。普通字体由模板和 OCR 读取，繁体书法字另用 [brush_text.py](../brush_text.py) 比较两侧笔画方向。房间类型由 [vision.room_kind](../vision.py) 核验。
2. [牌局状态](../play_state.py) 管理本局记录、鸣牌证据、回合缓存和房间类型。RoundState 只在确认余牌后提交副露，RoomState 在每个新的 Match 中重新创建。
3. [策略入口](../play_policy.py) 将牌局状态冻结为快照，交给[决策核心](../decision_core.py)计算出牌下标和鸣牌计划。浑天、混天使用 [strategy.py](../strategy.py) 和 [calls_ai.py](../calls_ai.py) 的算法。魂天通过 [soul_stage4.py](../soul_stage4.py) 接入简化模拟、流局收支与排名判断。大果模式通过 [daguo.py](../daguo.py) 复用魂天的进攻计分。昏天保留原有异步读牌和分组选择。
4. [执行](../play_input.py) 接收动作和复核条件，调用对应的输入设备。出牌返回含复核结果和时间的 Receipt。客户端轨迹见 [pointer_profile.py](../pointer_profile.py)，浏览器事件调度见 [web_window.py](../web_window.py)。

[网页校准](../web_layout.py) 在标准视口内核对左侧字形与计分盘，计算游戏画面到标准牌桌的变换。识别和输入使用互逆坐标。字形位置不变时复用校准，按下前校准变化就取消输入。浏览器视口和窗口保护独立执行。

[出牌复核](../turn_guard.py) 检查牌位、目标、亮牌和余牌。[按下前恢复](../discard_recovery.py) 累计同巡失败，处理换位和限时重新读牌。已经发出的点击由 Session 单独保存，经过动画和断线后仍须检查余牌、对手回合或新摸牌。

[短考保护](../short_turn.py) 控制首次按下之前的等待。普通摸牌从亮灯开始，吃碰从余牌确认开始，杠从补张确认开始。Session.observe_discard 为新阶段读取独立倒计时。Call.plan 保存吃碰前计算的牌名和进张，RoundState.planned_index 在余牌完全一致时重找牌位。同巡复读保留计划，换巡、杠或新局清除。

昏天后台读牌逾期可改在当前帧同步读牌。其他档位通过[决策限时](../decision_wait.py)在单个工作线程中计算不可变快照，不排队。超过时限后由[本手牌形比较](../fast_shape.py)处理。Session.click_discard 对改选后的牌位再核对能否保听。立直选牌单独检查亮牌和听牌条件。动作发出后只进入原有回执流程。

[手牌初读](../hand_model.py) 使用单线程 CPU 批量推理。模型输出 37 种牌面和未知。高置信结果还要通过原识别器的同名彩色模板，白板、五、点击遮挡和低置信裁片交回完整的 [FaceReader](../faces.py)。高置信提名与完整复读冲突时保留未知。进入立直选牌界面后用原识别器读亮牌。加载或推理失败后本进程继续使用原识别器。

牌桌观察器连续确认左上角指示牌，经 Feed 传入当前局 Position。只在手牌未读清、模型候选与宝牌规则相符、有斜向强光且可见笔画足够时再读去光图。原图、去光图和模板都要一致。切换小局、缺少快照或指示牌包含未知时不给提示。判断杠、吃、碰、立直和出牌能否按下仍要用新画面独立复核。

按下前整手复核一致时，Receipt 在内存保留目标左侧的原始裁片。回合变化和余牌核验通过后，RestImage 仅保留同位置、同名、笔画相符的前缀参照。点击光效仅遮住一张时，再检查当前可见笔画、万字数字和模型提名。普通反光可对照已确认余牌图。两种方式都不能补新摸牌、白板或五，不能代替点击许可、补点或余牌确认。手牌冲突、出牌、副露和换局清除旧参考。

[灯槽复核](../lamp.py) 核对形状、颜色和其他座位。仅当同一提示已有唯一强灯和首次舍牌候选时，才允许弱灯延续该座位的读牌。通过灯位找回的舍牌，在按下前必须重新看到同一家的强灯。主动选择立直后自家灯灭会保留宣言，等待复亮或明确换手证据。

Session、Match 和 Tactics 负责调度。点击成功只表示发出操作，余牌确认后才计入本地牌河。

## 单帧计算与预览

[同帧复用](../frame_reuse.py) 只在 Match.advance 内对当前标准化图的纯函数生效。主循环借用独占缓冲区并临时设为只读，外部图像使用独立快照。点击前的新图或任何裁片均不命中本次缓存。退出或抛出异常时恢复原图属性，释放本轮记录。倒计时、身份确认、回执、Journal 和策略不使用这份缓存。

[接收缓冲区](../capture_buffer.py) 只保留 Electron 输入的 BGRA 数据，返回独立的 BGR 图。预览编码在原始帧发送后执行，最小化或隐藏预览时停用。游戏页面渲染与主面板的读秒、接管不依赖预览。仅无活动任务和连接时主面板队列退避到 800 毫秒。详见[开关和回退](../native/vision/README.md)。

## 牌河更新

[river_geometry.py](../river_geometry.py) 根据每家条带内的底色、牌面连续性和牌缝确定有几张牌、是否横置以及每张牌的边界。[river.py](../river.py) 只对占位成立的牌面分类。颜色补偿和偏移复核必须有可见的牌底或边界依据，过曝时放弃颜色补偿。

[牌心模板](../river_reference.py) 复用本地 37 种牌面，对弱光、偏移或染色的小图按位置比对。光效下出现明确分歧时保留未知。普通偏移牌需模板与分类器同名，且校正后五个位移都通过才能提高置信度。未知尾格只保留在观察记录中，低置信度时不立即写入稳定牌河。

观察线程每次核对四家可见区域。未变化且读清的整行可直接复用，行内发生变化时逐张比较上次分类的牌心。新增牌、朝向或内容变化、未知牌都要重新分类。牌河缩短时丢弃尾部缓存，遮挡、换局或重新定位后相应区域重新读取。已有遮挡检测基准时，变化的牌名和横置方向需连续两次读清且一致才更新基准。牌面缓存只节省识别运算，Journal 仍按连续观察更新稳定牌河。

鸣牌出现时，Feed 只允许从本小局有效快照复制缓存。前台独立核对新帧，点击前强制重读目标牌。仅有吃或碰和跳过且缺少新增事件时，要求两次画面中同一位对手单独亮灯，四家牌河与已确认记录一致，最新舍牌与手牌、鸣牌选项相符。吃牌还要求亮灯的是上家。点击前再核对指示灯、手牌、选项和牌河。

[待机移动](../idle_motion.py) 共用当前循环的已核验画面，按录屏片段插值。客户端的移动耗时从下一次等待中扣除，网页仅发送专用页面事件。两端均不另起定时器。

## 修改入口

| 目标 | 代码位置 |
| --- | --- |
| 面板、局数、进度、消息队列 | [panel.py](../panel.py) 中的 Panel 和 _worker |
| 任务互斥与开始、停止 | [runner.py](../runner.py) 中的 run |
| 局间衔接与计数 | [series.py](../series.py) 中的 Match.advance、settle、run_game |
| 回合状态、动作时机和重试 | [main.py](../main.py) 中的 Session.step、declare、pick_random |
| 浑天、混天、魂天和大果模式 | [tactics.py](../tactics.py) 管理操作和小局状态，[strategy.py](../strategy.py) 评估候选，[efficiency.py](../efficiency.py) 缓存各花色向听计算 |
| 鸣牌提示的跨帧核对 | [play_state.py](../play_state.py) 的 CallPrompt 维护同一提示的牌河基线和已确认舍牌，[tactics.py](../tactics.py) 在点击前重新核验按钮、牌河和手牌 |
| 牌桌状态、防守和鸣牌 | [position_ai.py](../position_ai.py) 确认画面变化，[table_state.py](../table_state.py) 保存公开信息并估计基础风险，[calls_ai.py](../calls_ai.py) 判断吃碰杠 |
| 向听数、听牌和出牌分组 | [tiles.py](../tiles.py) 中的 _shanten、riichi_discards、discard_order、best_indices |
| 读牌、预判、超时回退 | [discard_priority.py](../discard_priority.py) 中的 prepare、after_discard、candidates |
| 手牌位置和牌面分类 | [handlayout.py](../handlayout.py)、[faces.py](../faces.py) |
| 牌桌、按钮和房间判断 | [vision.py](../vision.py)、[buttons.py](../buttons.py)、[room.py](../room.py) |
| 结算文字与续局弹窗 | [end_text.py](../end_text.py)、[rematch.py](../rematch.py) |
| 窗口检查、截图、鼠标操作 | [window.py](../window.py) 中的 Window |
| 网页连接和后台工作线程 | [web_session.py](../web_session.py) 中的 Browser 和 WebWorker |
| 网页截图、坐标映射和点击复核 | [web_window.py](../web_window.py) 中的 WebWindow 和 allowed |
| Electron 启动、主面板控制与接管 | [electron_session.py](../electron_session.py)、[app.cjs](../electron/app.cjs) |
| 两种网页模式的凭据管理和登录页识别、Electron 预填 | [login_fill.py](../login_fill.py)、[login.cjs](../electron/login.cjs)、[guard.cjs](../electron/guard.cjs) |
| Electron 取图、按键回执与预览 | [engine.cjs](../electron/engine.cjs)、[surface.cjs](../electron/surface.cjs)、[electron_worker.py](../electron_worker.py) |
| 标题遮挡时的牌桌核验与目标改选 | [table_identity.py](../table_identity.py)、[turn_guard.py](../turn_guard.py)、[discard_recovery.py](../discard_recovery.py) |

Electron 按需启动。原面板与主进程通过两条随机命名的本地管道传递命令和状态。启用预填时，面板核对两条管道的服务进程，在内存中识别登录区，匹配空白邮箱表单后只发送一次账号。隔离脚本检查网址、焦点和输入框后填写，不提交登录。主进程通过子进程标准流传递牌桌截图和动作，Python 复用 runner、WebWindow 和决策核心。游戏使用隔离的临时会话。预览单独绘制。接管或控制管道断开时立即撤销当前任务，丢弃迟到的截图和命令，恢复原游戏。

日常运行从 panel.py 进入。main.py 的独立命令行用于房间测试。不要把 rematch.py 当作启动入口，它的独立命令行需要发行包未附带的 testdata/rematch_dialog.png，并会重建 models/rematch.npz。正常运行直接加载随包提供的模型。

## 修改出牌策略

日常打牌由 [decision_process](../decision_process.py) 随任务创建至多一个子进程。[decision_wire](../decision_wire.py) 仅传递有界的牌桌快照和动作值。[计算端](../decision_worker.py) 通过 [Rust 库](../native/README.md) 执行批量计算。收到结果后，主进程独立复核下标、禁打和鸣牌组合。进程重启不会自动重发动作。昏天保留原异步流程。

第三阶段的接口、替换算法和离线复盘方法见[决策核心](DECISION_CORE.md)。

[策略分派与大果专用估值](STRATEGY.md)列出各档实际入口。`decision_core.engine_for` 决定使用哪个算法，`strategy.decide` 在出牌分支内继续分流。只看公共函数的默认实现会漏掉大果的换牌、杠和听口判断。

昏天通过 discard_priority.prepare 提交读牌任务，使用 tiles.discard_order 对候选下标分组。discard_priority.candidates 根据识别、预判、时限和亮牌范围选择坐标，Session.pick_random 从候选坐标中随机选取一个。浑天、混天、魂天和大果模式使用 strategy.decide，只有复读后仍有少量未知牌时才用 tiles.choose_discard 在读清的牌中回退。

牌面用 m、p、s、z 分别表示万、筒、索、字。0 表示赤五，? 表示未知。手牌下标从 0 开始。可在 tests/test_offline.py 添加固定手牌用例，先运行 .\check.cmd 再检查界面。
