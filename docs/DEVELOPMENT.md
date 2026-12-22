# 开发环境

[返回项目首页](../README.md) · 以下命令均在仓库根目录运行。

## 使用 uv 安装

已安装 uv 的用户也可以在仓库根目录执行以下命令。

```powershell
uv venv --python 3.10 --no-project .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\check.cmd
```

## 并行开发

本机以 `MJ_AsuraZero` 为正式仓库。并行任务从这个仓库创建独立工作区，验收后合回这里的 main。旧版目录只供对照。

日常维护使用 main。独立功能、修复和实验分别使用 feature/、fix/、experiment/ 前缀。需要同时运行两个版本时，从仓库根目录创建独立工作区。例如：

```powershell
git status --short --branch
git worktree add -b feature/table-review ../worktrees/table-review main
git worktree list
```

在新目录单独安装依赖，按[验收清单](TESTING.md)验证。在功能分支提交后，从主目录用 `git diff main...feature/table-review` 复核。合入后确认工作区干净且提交已在 main 中，再用 `git worktree remove ../worktrees/table-review` 移除。保留未提交工作和有价值的忽略文件。
