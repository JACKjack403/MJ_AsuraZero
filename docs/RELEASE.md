# 发布流程

1. 核对 main 与远端差异，确认目标提交、[验收结果](TESTING.md)和已知限制。
2. 从 `v4.0.1` 起，正式版本统一使用 `v主版本号.次版本号.补丁号`。以 `v4.0.1` 为例，兼容修复升至 `v4.0.2`，兼容新功能升至 `v4.1.0`，不兼容变更升至 `v5.0.0`。预发布可加 `-beta.1`。保留已有的 `v4.0` 标签。
3. 同步更新 README.md 标题和 electron/package.json 的 version 字段（包版本省略前缀 `v`），将 CHANGELOG.md 的未发布条目整理到同名版本下。核对提交后，为正式发布的提交创建 `vX.Y.Z` 附注标签，推送后核对远端标签指向。
4. 从对应提交准备交付包，保留模型授权说明。核查包内无账号、浏览器数据、日志和本机环境。解压到干净目录验证启动和停止。
5. 在仓库外 releases 的同名版本目录存放包与说明，用 Get-FileHash -Algorithm SHA256 生成校验记录。发布前核对标签和包的对应关系。回退时使用上一稳定标签及其已校验的包。

## 构建 Windows 安装包

切换到待发布的干净提交，按 [README](../README.md#从源码运行) 准备独立的 Python 3.10 x64 环境、依赖和对应版本的 Electron。另需 Windows x64 的 Rust 工具链，可放在 PATH 或本机 out/rust/bin。先运行 check_rust.cmd。安装包脚本离线重建牌形决策库和图像像素库，在暂存目录用随包解释器强制检查像素库并启动隔离决策进程自检。使用 Inno Setup 6.7.4，在仓库根目录执行以下命令，将 ISCC 路径改为实际位置。

```powershell
.\.venv\Scripts\python.exe -X utf8 installer\build.py --iscc "C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
Get-FileHash .\dist\AsuraZero-Setup-v*.exe -Algorithm SHA256
```

[构建脚本](../installer/build.py) 只从 Git 跟踪的应用资源、锁定依赖的文件清单、独立 Python 和 Electron 运行时取材。简体中文语言文件和微软 VC++ x64 安装程序首次下载后缓存在 `build/deps`，可用 `--deps` 指定已有目录。下载源更新时先核对版本、来源及微软签名，再更新校验值。保留 Python、各依赖、模型和 Chromium 的许可文件。

在独立 Windows 用户环境验证安装到带空格的中文路径、桌面快捷方式开关、开始菜单启动、面板自检、覆盖安装和卸载。确认升级保留用户生成的文件，卸载后快捷方式和应用注册已移除。不要把开发机生成的日志、凭据或浏览器状态加入附件。发布时上传 EXE 和 SHA256SUMS.txt，核对公开下载内容后再分发。
