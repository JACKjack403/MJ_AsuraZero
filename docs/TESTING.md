# 验收清单

在仓库根目录运行，记录提交号、环境、结果和未覆盖场景。

| 阶段 | 操作与通过条件 |
|---|---|
| 日常变更 | ` .\check.cmd ` 单元测试和隐藏面板自检全部通过 |
| 识别与策略 | 将固定样本交给 observe.cmd，与基线逐项核对手牌和牌河。策略变更补充固定牌例 |
| 网页交互 | ` .\.venv\Scripts\python.exe tools\check_web.py ` 在离线模拟页验证操作、重连和结算 |
| 防误触 | ` .\.venv\Scripts\python.exe tools\check_web.py --guard ` 用独立离线 Chrome 验证窗口禁用、页面点击、抓图及正常和异常解锁 |
| 发布前 | 在获准的测试环境分别验证客户端和网页的启动、停止、异常恢复及连续运行。记录时长和异常次数 |

### Electron

需要先安装[可选运行环境](../README.md#安装与启动)。以下命令依次运行，避免多个任务争用互斥锁。

- ` .\.venv\Scripts\python.exe electron_session.py --preflight ` 加载真实官网并检查隐藏取图、视口、模型和快捷键。无登录或自动点击，结果见 `out/preflight.json`。
- ` .\.venv\Scripts\python.exe tools\replay_call.py "录像路径.mp4" ` 读取下述客户端录像第 8295 至 8500 帧，核对碰牌、倒计时和余牌。此项只覆盖一个片段。
- ` .\.venv\Scripts\python.exe tools\replay_hover.py "历史截图目录" "historical-hover.csv" "接管截图.png" ` 读取本机诊断清单中的 67 个牌位，变更内存中的背景亮度、称号框和牌背边缘。源文件保持不变。
- ` .\.venv\Scripts\python.exe electron_session.py --self-test ` 使用断网本地牌桌验证窗口校准、隐藏输入、预览、超时和接管，结果见 `out/electron/selftest.json`。
- ` .\.venv\Scripts\python.exe tools\check_electron.py ` 在原面板与本地 Electron 之间验证启动、两局续局、接管和返回客户端模式。结果不可替代在线匹配。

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

- [整片检查](../tools/replay_stability.py) 顺序解码友人场电脑对战录屏的 13,810 帧。核对换牌、流局、13 段操作提示、28 次已知舍牌及实际余牌。对 7 处曾提前确认的场景，按人工标出的末张消失帧检查。三次自动摸切和一次取消立直单列。脚本跟随录屏中的选择，不运行策略或发送鼠标输入。
- [操作栏检查](../tools/replay_toolbar.py) 可分别传入历史网页目录、19:04 蓝色牌背截图和 403 帧加载大厅录像。截图只能看到游戏左侧，按系统 125% 和旧网页取图范围复核 12 张可见牌，右侧留空且必须拒绝整手出牌。实际抓图尺寸没有留存，这一换算是复现假设。大厅片段只检验误入桌。
- [整巡回归](../tests/test_action_stability.py) 对照 15:41 的取消记录及 12 张悬停现场，另测丢失反馈、回合灯闪烁、重新核实和迟到余牌。实图只能证明画面判断。模拟输入记录单独统计。

```powershell
$env:OPENCV_OPENCL_RUNTIME="disabled"
.\.venv\Scripts\python.exe tools\replay_stability.py "友人场原片.mp4"
.\.venv\Scripts\python.exe tools\replay_toolbar.py --history out --screenshot "蓝色牌背截图.png" --loading "加载大厅原片.mp4"
```

### 客户端录屏抽帧

[回放用例](../tests/test_client_replay.py) 使用本机 out/client_replay 下的 121 张无损帧，其中 8 张逐家核对了整条牌河。取自 2560 × 1510、约 60 fps、13810 帧的友人场电脑对战。新目录可用以下命令从同一份录像重建。工具拒绝覆盖已有目录，其他录像需要单独标注。

```powershell
$env:OPENCV_OPENCL_RUNTIME="disabled"
.\.venv\Scripts\python.exe tools\client_replay.py "录像路径.mp4"
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_client_replay.py -v
```

[抽帧清单](../tools/client_replay.py) 中 REFERENCES 列出生成 models/brush_text.npz 的 7 帧。数据只含按钮文字梯度的方向统计，不含截图。用例还核对其他时点、动画遮挡、按钮消失、换牌计数、流局确认、手牌悬停和出牌后余牌。没有直接记录物理鼠标事件。面板自检覆盖房间标签。房间测试另用 47 张四人东历史截图检查比赛场，遮掉友人场前缀应保持未知。
