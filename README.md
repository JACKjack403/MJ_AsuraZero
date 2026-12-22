# AsuraZero · 修罗助手

AsuraZero 是面向雀魂「修罗之战」的 Windows 麻将助手。它从牌桌画面识别手牌、牌河、副露和宝牌，提供四档[打牌策略](docs/STRATEGY.md#选择策略)。客户端前台和网页版后台共用识别模型与决策代码。

> [!WARNING]
> 点击「开始」后，助手会实际操作对局。使用第三方自动对局工具有账号处罚风险。只想分析牌局时，可将截图拖到 `observe.cmd` 上[离线识别](docs/USER_GUIDE.md#只读牌桌采集)。

## 快速开始

在 Windows x64 上安装 Git 和带 Tkinter 的 Python 3.10。网页版后台还需要 Google Chrome。在 PowerShell 中运行以下命令。

```powershell
git clone https://github.com/JACKjack403/MJ_AsuraZero.git
cd MJ_AsuraZero
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\check.cmd
```

从旧版更新时，请在仓库目录重新执行上面的依赖安装命令，安装 `pywin32` 和魂天计分依赖 `mahjong==2.3.0`。离线检查通过后，双击 **run.cmd** 打开面板。默认模式为「客户端前台」，默认策略为「昏天」。两种模式都需手动进入首局。面板会自动识别友人场或比赛场。

| 模式 | 开始前 | 停止操作 |
| --- | --- | --- |
| 客户端前台 | 进入首局，点击「开始」后切回游戏 | 按 F12、Esc 或切出游戏 |
| [网页版后台](docs/USER_GUIDE.md#网页版后台) | 在专用 Chrome 窗口进入首局，切回面板点击「开始」 | 点击「停止」或按住 Ctrl + Alt + F12 |

## 使用与维护

- [使用指南](docs/USER_GUIDE.md)涵盖账号预填、网页缩放、断线恢复和只读采集。[策略说明](docs/STRATEGY.md)介绍四档策略及其限制。
- 开发前查看[架构与修改入口](docs/ARCHITECTURE.md)、[环境与分支流程](docs/DEVELOPMENT.md)和[验收清单](docs/TESTING.md)。
- 查阅[待办事项](ROADMAP.md)、[更新记录](CHANGELOG.md)、[发布流程](docs/RELEASE.md)和[工程来源](docs/HISTORY.md)。
