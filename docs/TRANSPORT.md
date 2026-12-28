# 客户端、Chrome 与 Electron 的输入和通信

[阅读路线](READING.md) · [保护与恢复](PROTECTION.md) · [验收清单](TESTING.md)

三种方式共用 [runner.run](../runner.py)、[Match](../series.py) 和牌局逻辑。排查“面板有画面但游戏没有动作”时，沿当前模式的取图与按键路径检查，最后再看客户端画面是否确认了操作。

| 模式 | 画面来源与生命周期 | 按下之前检查什么 |
|---|---|---|
| 客户端 | [Window](../window.py) 管理真实窗口、截图和光标。[pointer_profile](../pointer_profile.py) 生成移动轨迹 | 窗口身份、前台、位置、用户移动及新图复核。测试真实客户端时要留意实际光标 |
| 专用 Chrome | [WebWorker](../web_session.py) 在单独工作线程持有浏览器，面板经队列接收状态 | [web_window.allowed](../web_window.py) 的动作检查、视口与 [TableLayout](../web_layout.py) 校准、当前页面和目标。只向专用网页发送输入 |
| Electron | [electron_worker.py](../electron_worker.py) 把主进程封装为 Bridge，沿用 WebWindow 的画面标准化和按下复核 | 在 Python 侧判断之外，[Surface.button](../electron/surface.cjs) 还检查任务、视口、尺寸、移动、重绘及截图年龄 |

## Electron 的两段连接

**面板与主进程**　[面板](../panel.py) 通过 [electron_session](../electron_session.py) 启动 [app.cjs](../electron/app.cjs)。命令和状态使用两条本地命名管道，避免同步读写互相等待。接管或管道断开会撤销自动操作。排查重连时先确认事件属于当前连接，旧连接通知会被面板忽略。

**主进程与识别子进程**　[Engine](../electron/engine.cjs) 管理当前运行对象，子进程通过标准流收发消息。子进程先预热并发出 `ready`，读入设置后调用 `runner.run`。主进程处理异步任务时需要再次确认运行对象仍然有效。调试输出不能混入协议流。

| 消息或回复 | 含义 | 接收方处理 |
|---|---|---|
| `capture` → `BGRA` | 后接 1152 × 720 × 4 字节的定长图像 | 读足字节并转为 BGR，再按网页路径缩放和校准。不能把像素当作文本分行 |
| `RETRY_FRAME` | 已核验牌桌且没有按键在途时，被动等待取图未能及时完成 | Python 抛出 `Interrupted` 交由等待流程重取，不沿用旧图 |
| `move`、`down`、`up` → `OK` | 当前输入阶段通过检查 | 继续后续阶段。牌局是否接受仍需看按钮、余牌或页面变化 |
| `down` → `RECHECK` | 尚未发送按下，允许特定阶段重新查图 | 返回失败给上层复核，不能按成功记账，也不直接重发原坐标 |
| `STOP` 或命令输入流关闭 | 控制已撤销 | 子进程停止操作。不能继续使用旧任务的截图或按键结果 |

### 慢帧和真实输入如何区分

1. [Surface.nextPaint](../electron/surface.cjs) 等两次动画帧回调。单次 280 毫秒。主进程和页面分别计时，`paint` 与 `paint2` 两个标记限制未返回的绘制请求。等待结束后原请求可能仍在运行。
2. 重试仍失败，且已核验牌桌、没有按键按住时，`changedFrame` 可在共用的 280 毫秒内取两张新图，间隔约 80 毫秒。它检查尺寸、亮度与 RGB 变化，拒绝黑屏、静止画面和少量像素噪声。
3. 主进程准备交付有效新帧时才记录 `paint_recovered`。非匹配状态下，从本轮首次双帧失败起持续 30 秒无法恢复就交还操作。匹配等待另由牌局流程计时。
4. `Surface.button` 在按下前检查图像年龄是否超过 950 毫秒。换牌、续局询问和奖励翻页只允许因单独的旧帧原因撤回复核。结算还有独立的视口条件。出现权限、焦点等问题时查看 `blocked_input` 和停止原因，不能靠放宽过期判定排障。
5. [guard.cjs](../electron/guard.cjs) 记录当前任务的可信鼠标事件。按下看 `mousedown`、松开看 `mouseup`，并核对焦点与坐标。有按下和松开但缺少 `click` 时会提示继续核实画面，不自动追加一次点击。

### 预览与登录

[panel.html](../electron/panel.html)、[panel.js](../electron/panel.js) 和 [ui-bridge.cjs](../electron/ui-bridge.cjs) 负责预览、轨迹和接管。预览的 JPEG 与识别用的 BGRA 分开。预览位置异常时检查 [preview_surface.py](../electron/preview_surface.py)，不要根据预览缩放调整实际点击目标。专用 Chrome 的显示层见 [web_pointer.py](../web_pointer.py)。

[login_fill.py](../login_fill.py) 与 [login.cjs](../electron/login.cjs) 处理可选预填。登录区识别、页面检查和表单填写各有条件。凭据只在预填流程中使用，用户自行提交。排查时可记录阶段与失败类型，不要把密码、登录页截图、浏览器配置或管道数据放入工单。

## 最小复核

在仓库根目录运行下列命令，使用 Node 自带的测试运行器验证双帧、等待和结算分支。

```powershell
node --test tests/electron_paint.cjs tests/electron_wait.cjs tests/electron_settlement.cjs
```

这组测试与 [selftest.cjs](../electron/selftest.cjs) 的本地窗口测试不同。[preflight.cjs](../electron/preflight.cjs) 需要访问官网启动画面。运行范围和相应命令见[验收清单](TESTING.md)。
