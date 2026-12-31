# 验收清单

在仓库根目录运行，记录提交号、环境、结果和未覆盖场景。

### 后台画面处理

先运行 check_rust.cmd 构建决策和图像动态库，完成 Rust、Python 和面板检查。Node 项另行执行。所有比较均使用本机素材，录像采用 CPU 解码，关闭 OpenCL。

```powershell
node --test tests/electron_paint.cjs tests/electron_wait.cjs tests/electron_settlement.cjs tests/electron_preview.cjs
$env:ASURA_BACKGROUND = "0"
.\.venv\Scripts\python.exe tools\verify_vision.py out\live_20261224_1350\session.mp4 --save out\before.sha
$env:ASURA_BACKGROUND = "1"
.\.venv\Scripts\python.exe tools\benchmark_vision.py out\live_20261224_1350\session.mp4 --reference out\before.sha
.\.venv\Scripts\python.exe tools\benchmark_frame.py out\hand_model\test1825.json out\hand_model\test1948.json
Remove-Item Env:ASURA_BACKGROUND
```

- [逐帧摘要](../tools/verify_vision.py) 校验完整帧数、原图与读桌结果，拒绝覆盖基准文件。需要跨版本时，将同一脚本放入旧工作区的 tools 目录生成基准。单独比对可使用 --compare 指定基准文件。
- [读桌对照](../tools/benchmark_vision.py) 在同一批画面上各用独立的 TableReader，交替切换牌河、特效和像素路径。前五帧只校验不计时，其后每二十帧交换先后顺序。逐帧同时核对旧、新和外部摘要，含未读清、复核和遮挡。仅计读桌，不含解码、预览、实际输入与推演。
- [同帧对照](../tools/benchmark_frame.py) 逐图重复两次检查左栏、弹窗和换牌状态。独立核对手牌模型输入、预测牌名和置信度。预处理计时不含模型推理。该组合用来测量重复工作，不能换算成整局提速或整机功耗。
- 客户端完整原片、吃碰提示、碰后和补张按下文复查。比较时保留策略、阈值、分辨率、取图节拍、复核和超时规则。线上启动检查仅验证未登录时取图，单独记录实战覆盖范围。

### Rust 决策等价验收

运行 `check_rust.cmd` 进行离线构建、随机牌形、原生算番及规则对照、计算进程测试、原有全套检查与面板自检。以下命令在独立进程分别运行基线和新版。可加 `--reference 旧版源码目录` 指向另一个已经构建基础牌形库的工作区。省略时，基线使用当前代码关闭新版内核。不要把原始日志、截图或账号加入 Git。

```powershell
.\.venv\Scripts\python.exe -B tools\verify_decision.py --history out --quiz
.\.venv\Scripts\python.exe -B tools\verify_decision.py --history out --discards --timed --ipc
.\.venv\Scripts\python.exe -B tools\verify_decision.py --history out --discards --timed --ipc --reverse
```

固定时钟保留每条请求的预算与原始 deep 标志，逐项比较动作、立直、下标、计划、评分、完整推演明细、回退原因和版本，并核对跨进程序列化。限时检查包括工作进程通信，出现差异时用固定时钟复算两版，若新版的及时回复和两版相同推演量下的完整动作不一致则报错。记录的 CPU 时间包含测试驱动开销及通信模式的计算进程 CPU。这个工具不检查屏幕、实际点击、胜率或整机功耗。

| 阶段 | 操作与通过条件 |
|---|---|
| 日常变更 | ` .\check.cmd ` 单元测试和隐藏面板自检全部通过 |
| 识别与策略 | 将固定样本交给 observe.cmd，与基线逐项核对手牌和牌河。策略变更补充固定牌例 |
| 网页交互 | ` .\.venv\Scripts\python.exe tools\check_web.py ` 在离线模拟页验证操作、重连和结算 |
| 防误触 | ` .\.venv\Scripts\python.exe tools\check_web.py --guard ` 用独立离线 Chrome 验证窗口禁用、页面点击、抓图及正常和异常解锁 |
| 发布前 | 在获准的测试环境分别验证客户端和网页的启动、停止、异常恢复及连续运行。记录时长和异常次数 |

## 按问题挑选回归测试

在仓库根目录运行单个模块可用 `.\.venv\Scripts\python.exe -m unittest tests.test_meld_guard -v`。改为表中相应文件名时去掉 `.py`。完整检查用 `.\check.cmd`，其中不包含 Node 的测试命令。

| 现象 | 第一组证据 | 相邻条件 |
|---|---|---|
| 换牌选错张或重复确认 | [选中数量与恢复](../tests/test_action_recovery.py)、[连续阻塞](../tests/test_action_stability.py) | [简繁体识别](../tests/test_traditional.py)、[阶段过期](../tests/test_stage_recheck.py) |
| 手牌少一张、抬起位置读错 | [手牌布局](../tests/test_hand_stability.py)、[模型与历史参考](../tests/test_hand_model.py) | [模板交叉验证](../tests/test_face_crosscheck.py)、[按下前复核](../tests/test_turn_safety.py) |
| 立直和杠同时出现 | [第二槽位](../tests/test_riichi_second_kan.py)、[立直流程](../tests/test_riichi_stability.py) | [和牌优先与禁鸣](../tests/test_call_to_riichi.py)、[撤销后复算](../tests/test_electron_friend_regression.py) |
| 不鸣牌或鸣牌后迟迟不出 | [提示稳定性](../tests/test_offer_stability.py)、[舍牌来源](../tests/test_position_ai.py) | [鸣牌预案](../tests/test_call_plan.py)、[补张计时](../tests/test_meld_timing.py)、[提示限时](../tests/test_call_deadline.py) |
| 公开牌超限 | [牌河](../tests/test_river.py)、[暗杠和副露](../tests/test_meld_guard.py) | [保护解除条件](../tests/test_count_recovery.py)、[异常留图](../tests/test_anomaly_frames.py) |
| 选择结果或耗时异常 | [分派与回退](../tests/test_decision_core.py)、[快速候选](../tests/test_fast_shape.py)、[前台超时](../tests/test_decision_wait.py) | [共同规则](../tests/test_strategy.py)、[魂天](../tests/test_soul_stage4.py)、[大果](../tests/test_daguo.py) |
| 局间卡住、奖励误点 | [续局等待](../tests/test_rematch_timeout.py)、[结算前复核](../tests/test_settlement_recheck.py) | [长等待](../tests/test_waiting_table.py)、[场次与提醒](../tests/test_series_stability.py) |
| 连接、窗口或接管问题 | [网页校准](../tests/test_web_layout.py)、[预览窗口](../tests/test_preview_surface.py) | [接管提醒](../tests/test_alerts.py)、[诊断记录](../tests/test_diagnostics.py)、[Electron 协议测试](TRANSPORT.md) |

### 选择实战素材

- 要回答“当时程序看到了什么”，先用 [replay_hands](../tools/replay_hands.py)、[replay_toolbar](../tools/replay_toolbar.py) 或 [replay_hover](../tools/replay_hover.py) 核对留存截图和人工标注。保留原图，记录是否做过人为偏移、裁切或亮度处理。
- 要回答“为什么没有按下”，查看 [replay_offers](../tools/replay_offers.py) 的提示与新帧复核，或用 [replay_meld_turn](../tools/replay_meld_turn.py) 跟踪碰后出牌和补张。按存图重建的牌河可能比实际采样稀疏。
- 要回答“连续运行中有没有丢状态”，用 [replay_stability](../tools/replay_stability.py) 按顺序推进完整录像。只使用 [client_replay](../tools/client_replay.py) 抽出的固定片段时，验收记录要注明覆盖区间。
- 要比较性能，分开记录 [策略基准](../benchmark.py)、[手牌读取](../tools/benchmark_hand.py) 和实战 `events.csv` 中的截图及操作时间。报告样本数、冷启动、P95 和最慢场景。同一批图推理更快不能证明真实输入不会超时。

### Electron

需要先安装[可选运行环境](../README.md#安装与启动)。以下命令依次运行，避免多个任务争用互斥锁。

- ` .\.venv\Scripts\python.exe electron_session.py --preflight ` 加载真实官网并检查隐藏取图、视口、模型和快捷键。无登录或自动点击，结果见 `out/preflight.json`。
- ` .\.venv\Scripts\python.exe tools\replay_call.py "录像路径.mp4" ` 读取下述客户端录像第 8295 至 8500 帧，核对碰牌、倒计时和余牌。此项只覆盖一个片段。
- ` .\.venv\Scripts\python.exe tools\replay_hover.py "历史截图目录" "historical-hover.csv" "接管截图.png" ` 读取本机诊断清单中的 67 个牌位，变更内存中的背景亮度、称号框和牌背边缘。源文件保持不变。
- ` .\.venv\Scripts\python.exe electron_session.py --self-test ` 使用断网本地牌桌验证窗口校准、隐藏输入、预览、超时和接管，结果见 `out/electron/selftest.json`。
- ` .\.venv\Scripts\python.exe tools\check_electron.py ` 在原面板与本地 Electron 之间验证启动、两局续局、接管和返回客户端模式。结果不可替代在线匹配。

### 手牌训练和独立对照

短考回归见 [普通出牌](../tests/test_short_turn.py)、[鸣牌提示](../tests/test_call_deadline.py)和[策略超时](../tests/test_decision_wait.py)。在实战原图上注入剩余 1 秒的读数，下一张原图单独运行按下复核。另测试计时不可用、异步读牌未返回、策略超时后才完成、立直暗牌、按钮换成和牌、全手遮挡及食替。注入的读秒不能用来推算实战进入长考的概率。

按整场分组。续打、录屏抽帧和截图副本随原场分组。本次使用客户端友人场原片和较早的本机截图，留出 18:25 和 19:48 两场原图。前者和后者都曾用于旧版手写逻辑回归。仅新模型训练与留出对局隔离。不要用留出图调阈值、反复选模型或扩充模板。原片、截图、标注、日志和对照报告保留在本机 out/hand_model 下。

训练脚本需额外安装 CPU 版 torch 和 onnx，实际版本和训练数据哈希在 [训练清单](../models/hand.training.json) 中。常规运行无需训练依赖。依次在仓库根目录运行下列命令，前两步需要本机原片和早期截图目录。抽取后先按实图复查牌名再训练。脚本只输出候选模型，不覆盖部署文件。

```powershell
.\.venv\Scripts\python.exe tools\extract_hand_video.py "原始录像路径.mp4"
.\.venv\Scripts\python.exe tools\extract_hand_screens.py
python tools\train_hand.py
.\.venv\Scripts\python.exe tools\benchmark_hand.py out\hand_model\test1825.json out\hand_model\test1948.json
.\.venv\Scripts\python.exe tools\replay_hands.py out\hand_model\test1825.json out\hand_model\test1948.json
```

人工标注文件按原图文件名排序，每行记录所在小局 round、图片相对路径 file、场景 kind、说明 reason、牌位中心 xs 和对应手牌 hand。抬起牌单列 raised_xs、raised_y 和 raised_hand。不可评分帧保留空数组。benchmark_hand 只回放同一小局、当前时刻以前确认的指示牌。frames.csv 记录原识别器、裸模型、模板复核、再加宝牌提示的输出。候选和安装文件的哈希一致才额外计入实际初读 runtime，含立直选牌保护。计时为同一组已裁图片预热后轮换顺序，取每帧五次中位数汇总，排除解码、牌位定位、策略与鼠标。未知计入分母并与错认分列。

replay_hands 从原图重新定位牌位，逐帧重建牌河、指示牌及快照，完成识别后才比对人工标注，另报布局失败。再运行 replay_offers 和整段 replay_stability，检查新图复核、重复请求和提前确认。整段客户端录像参与过训练，只用于流程回归。按下前、确认后和点击光效的原图回归见 [test_hand_model.py](../tests/test_hand_model.py)。

### 真实截图回归

两类结算回归见 [test_settlement34.py](../tests/test_settlement34.py)。合成用例仅使用仓库内模板，覆盖纯色圆点误判以及奖励页宽按钮和「前往」文字的点击保护。另可将本机留存的 3.4 局部样本放到 `out/settlement34/`，或用环境变量 `ASURA34_TESTDATA` 指定目录。所需文件为 `standings_bright.png`、`standings_regions.png`、`reward_regions.png`、`replay_buttons.png` 和 `rematch_dialog.png`。目录缺失时只跳过这组实图用例。请勿提交个人截图。

`check.cmd` 会自动发现 [test_real_frames.py](../tests/test_real_frames.py)。样本只在本机 `out/real_cases/` 保存，禁止提交或随发布包分发。目录缺失时单独标为跳过，目录内缺图则报错。可在设置 `$env:OPENCV_OPENCL_RUNTIME="disabled"` 后执行以下命令，只跑实图用例。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_real_frames.py -v
```

- 本机 47 帧包括 33 张操作提示、2 张提示前画面、8 张换牌和 4 张悬停出牌。用例按截图人工核对的手牌和按钮检查，并用连续 9 帧回放牌河、副露、策略和按下前复核。截图稀疏，回放重设了帧间隔，不能据此估计真实操作耗时。
- [四人立直](https://truth.bahamut.com.tw/s01/202311/6c7af2fdd6a86fba1892a7f4a1bd4192.JPG)、[三人和牌](https://truth.bahamut.com.tw/s01/202503/forum/36476/692fb6c657c0d09851cbd44d3926081c.JPG)和[修罗开局](https://haisousa.hatenadiary.jp/entry/2024/02/06/183000)为公开画面。居中取游戏画布，按网页视口映射至 918 × 562，分别保存为 riichi.png、win.png、opening.png。只测局部识别，不验证其他模式的整桌接管。
- 不要用待测程序输出自动生成预期牌面。新增真实失败用例时，也检查相邻正常帧、错误按钮、回合切换和不能点击的画面。

离线通过不能证明真实对局识别率。涉及硬件监控时，评估休眠唤醒和额外功耗，保留现有电源设置。

### 多桌布与增量识别

[实图测试](../tests/test_table_screens.py) 从本机 out/cloth_review 读取 22 张外部牌谱回放或分析截图。21 张有巡目播放条，3-0 有 MAKA 评价和前后分支按钮。只用来核对牌河与拒绝入桌，不能用来验证实时操作栏、回合灯、鸣牌时机或点击效果。来源包括[浅蓝云纹](https://teissue2.hatenablog.com/entry/2026/03/09/005855)、[同款其他牌局](https://teissue2.hatenablog.com/entry/2026/02/22/135226)、[紫色猫咪](https://note.com/hi_muro_dani/n/na9dad255586a)、[宽屏蓝色桌面](https://note.com/nagomi_258/n/n4677898917bd)、[深色渐变](https://note.com/ymdesign/n/nfe58bb1640d0)、[浅蓝牌桌](https://note.com/rich_curlew6607/n/n1c8770eae30f)、[空牌河](https://note.com/ymdesign/n/nea7d8d13079e)和[红色格纹](https://note.com/ka438_nt/n/ne56cd291ecb4)。人工核对 569 张牌的名称和横置方向，同一组画面分别检查原尺寸、等比缩到 1152 和 918 宽。缩小图属于重复验证。该组覆盖识别开发中见过的场景，不代表独立样本准确率。

- [本机网页实战回归](../tests/test_live_regressions.py) 从 out 下三个对局目录读取截图，复核悬停、余牌、牌河遮挡恢复、计分演出、换牌和白色基础读秒切到金色长考的过程。常规鸣牌复核测试固定为未进入长考，长考用例直接读取实战画面。验证点击条件时不向在线游戏发送输入。
- out/failure-1330.png 只保留网页友人场游戏区。用这张图重复送入观察器和主循环，验证错过新增事件后的处理以及熄灯取消。没有实际发送点击。
- out/failure-1435 保存本机网页碰牌失败时的游戏区及相邻帧。核对下家连续两张七筒和自家第五张九万。模拟两家舍牌在同一次观察中更新，验证错过新增事件后仍能重新确认，熄灯或提示消失时取消点击。
- out/replay 中 407 张连续录像抽帧按帧号排序。同一个定位算法分别启用和清空行缓存，对比每帧的四家牌名和横置。统计送入 _identify 的牌数，包含边界复核，不包含分类器内部的多次平移投票。全量结果只能用于检查缓存一致性。

### 实际对战的连续录屏与桌面截图

先核对来源。带巡目跳转、播放条或分析工具的截图归入牌谱回放。操作记录或连续画面能证实对局时，才纳入实战操作检查。单张静态截图只验证可见信息，来源不明的截图单列。重复抽帧和缩放不增加对局数量。

- [吃碰提示回放](../tools/replay_offers.py) 用本机同一局的 events.csv、river_events.jsonl、decisions.jsonl 和游戏原图逐帧调用策略，再用下一张原图复核按钮。运行 `.\.venv\Scripts\python.exe tools\replay_offers.py out\run_20261222_194823_300953 --rebuild --check > out\offers.json`。该局的 7 次应急跳过共 29 张图，最初两碰和三吃须由策略直接决定。其他目录去掉 `--check`，没有截图或提示前场况时单列。
- `--rebuild` 另从整局留图重建牌河，重放每次提示时只用当时已生成的快照。上一巡的舍牌以日志确认为准，回执时刻无图则只取回执后、提示前与上巡余牌完全相符的原图。输出 `rebuilt` 分支，七次均须通过策略决策和下一图复核。
- 报告的 `before` 固定使用上一张截图时的牌河，`logged` 随日志更新，`tracking` 还会用提示出现时的牌河作为基线。`independent` 表示从每张图独立判断，`sequence` 记录连续判断首次通过复核的动作。三种环境共用原图，均不发送输入，不能据此推断线上点击延迟。另见[立直现场](../tests/test_riichi_stability.py)、[光效](../tests/test_river_effects.py)和[结算及自摸](../tests/test_offer_stability.py)。

- [整片检查](../tools/replay_stability.py) 顺序解码友人场电脑对战录屏的 13,810 帧。核对换牌、流局、13 段操作提示、28 次已知舍牌及实际余牌。对 7 处曾提前确认的场景，按人工标出的末张消失帧检查。三次自动摸切和一次取消立直单列。脚本跟随录屏中的选择，不运行策略或发送鼠标输入。
- [操作栏检查](../tools/replay_toolbar.py) 可分别传入历史网页目录、19:04 蓝色牌背截图和 403 帧加载大厅录像。截图只能看到游戏左侧，按系统 125% 和旧网页取图范围复核 12 张可见牌，右侧留空且必须拒绝整手出牌。实际抓图尺寸没有留存，这一换算是复现假设。大厅片段只检验误入桌。
- [整巡回归](../tests/test_action_stability.py) 对照 15:41 的取消记录及 12 张悬停现场，另测丢失反馈、回合灯闪烁、重新核实和迟到余牌。实图只能证明画面判断。模拟输入记录单独统计。

```powershell
$env:OPENCV_OPENCL_RUNTIME="disabled"
.\.venv\Scripts\python.exe tools\replay_stability.py "友人场原片.mp4"
.\.venv\Scripts\python.exe tools\replay_toolbar.py --history out --screenshot "蓝色牌背截图.png" --loading "加载大厅原片.mp4"
```

### 吃碰杠后的出牌

运行 `./.venv/Scripts/python.exe tools/replay_meld_turn.py --check`，读取本机 `out/run_20261222_211730_689614`。工具按时间检查 393 张完整截图和 4 张局部裁片，写入 `out/meld_turn/frames.csv` 和 `report.json`。完整截图包含动画、选牌、结算等画面，未定位布局的数量不能直接当作错牌数。

- 361.402 秒的碰按钮和 363.222 秒的灭灯拒绝没有对应原图。用当时的决策请求重算碰二筒，从 361.94 秒的动画开始按留图步进。363.08 秒的 11 张手牌应直接采用六索方案，用 363.77 秒的独立原图核对。减去六索后逐一补入 34 种牌，只应听五索和八索。另注入 1 秒读数、策略超时和错误舍牌检查保听。
- 364.85 秒原图只证明当时打了二万，不能确认新方案的六索。独立恢复历史二万分支后继续核对加杠二筒、补七筒、打七索及余牌。过期的舍牌和已消失的杠按钮均应拒绝。
- [计时边界测试](../tests/test_meld_timing.py) 覆盖长动画、灯暗、重复取图、缺字、同牌换位和三种杠的补张。测试替身不发送实际输入，截图保存间隔不代表鼠标耗时。

### 客户端录屏抽帧

[回放用例](../tests/test_client_replay.py) 使用本机 out/client_replay 下的 136 张无损帧，其中 8 张逐家核对了整条牌河，另有 15 张用于核对碰发、加杠补张和吃八索后的出牌。取自 2560 × 1510、约 60 fps、13810 帧的友人场电脑对战。新目录可用以下命令从同一份录像重建。工具拒绝覆盖已有目录，其他录像需要单独标注。

```powershell
$env:OPENCV_OPENCL_RUNTIME="disabled"
.\.venv\Scripts\python.exe tools\client_replay.py "录像路径.mp4"
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_client_replay.py -v
```

[抽帧清单](../tools/client_replay.py) 中 REFERENCES 列出生成 models/brush_text.npz 的 7 帧。数据只含按钮文字梯度的方向统计，不含截图。用例还核对其他时点、动画遮挡、按钮消失、换牌计数、流局确认、手牌悬停和出牌后余牌。没有直接记录物理鼠标事件。面板自检覆盖房间标签。房间测试另用 47 张四人东历史截图检查比赛场，遮掉友人场前缀应保持未知。
