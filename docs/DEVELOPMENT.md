# 开发环境

[返回项目首页](../README.md) · 以下命令均在仓库根目录运行。

## 使用 uv 安装

已安装 uv 的用户也可以在仓库根目录执行以下命令。

```powershell
uv venv --python 3.10 --no-project .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\check.cmd
```

## 只整理中文注释和文档时

先读[开发阅读路线](READING.md)。每条注释优先说明调用前提、单位、失败后的状态或一条容易丢失的约束。能从函数名直接看出的动作无需重复描述。更新阈值说明时，以相应分支的实际比较符号为准，并注明该条件适用的操作阶段。

| 检查 | 能确认的内容 |
|---|---|
| 对照修改前的提交和工作区 | 只增加独立注释行，原始行及其先后顺序保留。文档以外不应出现删除、换行重排或配置变更 |
| 比较 Python 词法单元和语法树 | 排除注释和非语句换行后，原有标识符、字面量、缩进、参数、装饰器、类型注释和文档字符串一致 |
| 比较 JavaScript 语法树 | 忽略源码位置，保留表达式与字面量。尤其检查模板字符串、正则和自动插入分号的边界 |
| 验证 Markdown 链接与命令 | 相对路径从所在文档计算，模块名、日志字段及案例与当前版本一致 |
| [运行回归](TESTING.md) | 分别记录通过、失败、条件跳过及未执行的实战范围。增加行注释会改变后续行号，排查旧日志时使用对应提交 |

## 并行开发

本机以 `MJ_AsuraZero` 为正式仓库。并行任务从这个仓库创建独立工作区，验收后合回这里的 main。旧版目录只供对照。

日常维护使用 main。独立功能、修复和实验分别使用 feature/、fix/、experiment/ 前缀。需要同时运行两个版本时，从仓库根目录创建独立工作区。例如：

```powershell
git status --short --branch
git worktree add -b feature/table-review ../worktrees/table-review main
git worktree list
```

在新目录单独安装依赖，按[验收清单](TESTING.md)验证。在功能分支提交后，从主目录用 `git diff main...feature/table-review` 复核。合入后确认工作区干净且提交已在 main 中，再用 `git worktree remove ../worktrees/table-review` 移除。保留未提交工作和有价值的忽略文件。
