# 修罗助手 3.2 可编辑工程

从本地 Windows x64 发行包还原，现有三档策略和可选的随机鼠标操作。程序从本目录读取 models 和 samples，运行时不依赖原 EXE。

## 本机使用

- 双击 **run.cmd** 打开助手面板。关闭面板后重新启动即可载入代码修改。终端用于显示日志，运行期间请保留。
- **随机鼠标操作** 默认勾选。每次点击在目标附近随机取点，按 918 × 562 基准画面计算，出牌时横纵各偏移最多 7 像素，其他点击最多 3 像素。点击前等待、按住时长和松开后的停顿都会变化。移向目标和移开时使用随机弧线，起步和收尾较慢。取消勾选可恢复原来的直接移动、固定落点和固定点击时长。运行期间无法切换。
- 在 PowerShell 进入本目录，运行 **.\check.cmd** 做离线检查。它先运行 tests 里的单元测试，再调用原程序自带的隐藏窗口自检。无需打开游戏。
- 运行 `.\.venv\Scripts\python.exe benchmark.py` 可离线比较 200 副牌的纯决策耗时，以及固定随机种子的 240 副手牌在 12 巡内达到听牌或成和形的次数。后者只比较相同摸牌顺序下的舍牌，不含换牌、鸣牌、对手、图像识别或网络延迟，不能直接推断实战胜率。
- 面板里的“开始”会启动真实操作。原程序要求手动匹配首局，保持雀魂在前台。F12、Esc 或切换窗口可中止。调试截图和日志保存在 out 目录，截图可能包含昵称。

两个启动脚本仅在各自进程内通过 OPENCV_OPENCL_RUNTIME=disabled 关闭 OpenCV 的 OpenCL 运行时。OCR 沿用原有的 ONNX Runtime CPU 执行器。未更改系统电源或显卡配置。

## 只读牌桌采集

默认按雀魂简体中文界面使用。修罗之战换局识别使用“请选择三张手牌进行交换”的简中模板。定位牌河使用计分盘的图形和牌面，无需切换语言。只读窗口以中文显示牌名，例如“六万”“赤五筒”“东（横）”。无法确定的牌显示为“未知”，保存的 JSON 仍使用原有牌码。

双击 **observe.cmd**，在 30 秒内切到雀魂的四人牌桌。采集器不操作鼠标、不启动对局，也不主动抢回焦点。按 F12、Esc 或切出窗口结束采集。前台窗口沿用原助手约 16:10 的客户区要求。也可把一张完整牌桌截图拖到 observe.cmd 上离线分析，不需要启动游戏。

只读结果在 `out/observe_日期时间/`。通过 **run.cmd** 正常打牌时，三档都自动复用原来的截图，在各自的 `out/run_日期时间/` 下记录同样的数据。浑天只记录。混天和魂天从后台线程取得当前小局的确认结果。独立观察不执行策略。记录模块不依赖“保存调试截图”，自身不保存整张画面，不发送网络请求。

- **rivers.json** 保存最近一次发生变化的快照。observed 是单帧结果，confirmed 各字段独立确认，单图模式下 confirmed 为空。seconds 为本次记录开始后的秒数。缺少字段或 null 表示证据不足。
- **river_events.jsonl** 每行一条事件。round_start 标记新小局，observed 记录牌序变化，added 和 corrected 表示稳定新增或更正，shorter 表示牌河末张消失。melds、dora_indicators、scores、win_markers 和 retirement 分别记录某家的整组副露、指示牌、点数、和牌标记数和退场情况。多项变化出现在同一帧时，日志顺序不能代表实际发生的先后。
- **seats** 中 left、top、right、self 分别为上家、对家、下家、自家。tiles 按各家牌河顺序排列。sideways 和 unknown 中的位置从 1 开始。“（横）”只表示可见横置，不能确认立直成立。after_sideways 为该横牌以后的牌。confidence 为模型分数，不代表实测准确率。牌码 m/p/s/z 对应万、筒、索、字，1z 到 7z 依次为东南西北白发中，0m/0p/0s 为赤五，? 为不确定。
- **visible_counts** 统计四条牌河，普通五和赤五合并，red_fives 另列赤五。outside_rivers_upper_bound 按每种牌 4 张减去可见弃牌估算牌河外的张数上限，包含手牌、副露、王牌等，不能当作牌山剩余张数。over_four 标出疑似误识别。

### 副露、宝牌和修罗退场

- **melds** 按三家对手分别记录，每家最多四组。groups 从牌桌外沿起始端排列。kind 取 chi（吃）、pon（碰）、daiminkan（大明杠）、kakan（加杠）、ankan（暗杠）。tiles 从该玩家视角左到右，加杠的叠牌列在最后。called_index 从 1 开始标记横牌，source 是按横牌位置判断的出牌者。暗杠两张背面保留为 ?，base 是杠的牌种。inferred 标出从同组牌推定的位置。complete 为 false 表示仍有区域未读全，空组不一定代表门清。
- **dora_indicators** 按从左到右记录最多五张已翻开的指示牌。dora 按四人麻将顺序换算，保留重复宝牌。没有读取里宝牌。
- **retirement** 仅在修罗之战解释。retired_count 是本小局已退场的总人数，包含自家，remaining_count 为仍在场人数。retired_seats 只列通过本小局点数变化确认的赢家，可能少于总人数。scores 是四家点数。单独扣除 1000 点不会记为和牌，同时有多家得点时按座位去重。
- **source** 为 opening 表示开局，scores 表示根据开局以来的稳定点数变化统计，markers 表示根据粉红色和牌标记估计，mixed 表示中途接入的标记估计加上后续已确认的得点者。partial 表示只确认了部分赢家，unknown 表示未知。标记可能出现在放铳者的牌河中，不能由此确认赢家。一炮多响、跳过结算或中途接入可能使人数估计偏低。单张截图无法核实前后点数变化。

### 特效和识别范围

识别到大范围闪光、突变或计分盘被遮挡时，status 为 effect 或 unavailable。连续采集保留上一份 confirmed，并重新累计稳定帧。新增弃牌、副露和宝牌要求连续两帧一致，点数和和牌标记需要三帧，修改已知弃牌或删除末张需要四帧。换局清空确认数据。立直和和牌特效样式很多，短时局部遮挡仍可能误读。

四家牌河每家最多 5 行，每行 6 张。没有读取对手暗手。特殊牌背或桌布、被迅速吃碰的牌以及中途接入都可能造成误读、漏读。摸切字段 tsumogiri 留空。独立观察按简中修罗换牌画面分局，未看到换牌时可能无法自动分局。

[river.py](river.py) 和 [table_read.py](table_read.py) 分区识别，[table_history.py](table_history.py) 和 [river_log.py](river_log.py) 管理确认与记录。牌面分类使用单线程 CPU，点数变化时复用已有的 CPU 文字识别模型。助手内最多每 250 毫秒提交一次，忙时跳帧，复用未变化区域的结果。牌面模型用本项目 55 张手牌样本和 [cvmaj](https://github.com/xdedss/cvmaj/tree/6e2ca242b73b89adb52f9d374513b7178056278a) 的 717 张标注样本本地训练。计分盘和指示牌框参照来自同项目 ingame01.png，授权见 [river.LICENSE.txt](models/river.LICENSE.txt)。训练脚本为 [tools/train_river.py](tools/train_river.py)，仅重建模型时需要额外的 torch 2.5.1 CPU 和 onnx 1.17.0，参数依次为 cvmaj 的 samples/pack.zip 和 templates/multiple/ingame01.png。

## 选择策略

在面板的“打牌策略”中选一档，再点“开始”。本次任务的所有对局都使用该档位，重启面板后默认选中浑天。房间测试也可用 `main.py --level 魂天 --play` 指定档位。

| 策略 | 出牌方式 | 换牌与鸣牌 |
| --- | --- | --- |
| 浑天 | 3.2 原有排序、预判和随机同分选择 | 游戏推荐换三张，门清，保留原有暗杠逻辑 |
| 混天 | 优先向听数，结合可见牌调整进张，兼顾宝牌、基础防守和自摸损 | 游戏推荐换牌，门清，比较暗杠前后的向听数和进张 |
| 魂天 | 比较进张、听口、部分役、赤五、送牌和退场后的自摸损，遇到高威胁可退向听防守 | 比较换三张组合，保守判断吃、碰、大明杠、暗杠和加杠 |

三档都使用客户端自动和牌。魂天关闭牌桌的“禁止鸣牌”，优先和牌。对手舍牌须连续两帧确认且能确定来源，提示出现后最多等约 1.1 秒。只吃上家牌，多种吃法、赤五选择有歧义、无法保留役或存在明显风险时跳过。吃碰要求降低向听并控制在一向听以内，随后核对余牌，限制食替。役种检查覆盖役牌、断幺、染手等部分路线。大明杠要求保留听口且有足够活张，加杠仅限本局已确认的碰，补牌后核对余牌再入账。

魂天对仍在场的各家分别估算危险度，参考各自的现物、横牌、筋、壁、字牌可见数、副露、宝牌、染手倾向和庄家标记，再结合自家点差与牌形决定攻守。横牌只作威胁信号。危险度是相对分数，不能当作放铳概率。计分盘的红底风位需连续两帧一致才用于确定庄家。

修罗之战按四人东风战处理。自家舍牌和已确认的副露在小局内累计，换牌时重置。已确认退场的玩家不再计入防守压力，公开牌仍计入可见张数。仅知道人数时保留所有未确认退场的防守对象。估算自摸收益时考虑剩余付款人数和庄家是否仍在场，荣和部分保留全额，人数未知时沿用原先的平均估计。宣言牌放铳后若仍需手动出牌，新档位会重新评估。进张为估计上限，档位名不代表实战段位。

新档位复用后台识别结果，决策时不额外截图或读取识别文件。快照超过 0.95 秒、跨局或遇到特效遮挡时暂停使用。魂天在一、两向听时对至多三个接近的候选再推演一层，共用约 85 毫秒的软时限。高威胁或鸣牌评估时跳过追加搜索。操作时雀魂仍须保持前台。日志中 `decision` 依次记录档位、舍牌、向听数、估计进张张数、自家舍牌振听、后续推演分、危险度、是否退向听防守、在场对手人数。`call` 表示已尝试鸣牌。

## 修改入口

| 目标 | 代码位置 |
| --- | --- |
| 面板、局数、进度、消息队列 | [panel.py](panel.py) 中的 Panel 和 _worker |
| 任务互斥与开始、停止 | [runner.py](runner.py) 中的 run |
| 局间衔接与计数 | [series.py](series.py) 中的 Match.advance、settle、run_game |
| 回合状态、动作时机和重试 | [main.py](main.py) 中的 Session.step、declare、pick_random |
| 混天和魂天 | [tactics.py](tactics.py) 管理操作和小局状态，[strategy.py](strategy.py) 评估候选，[efficiency.py](efficiency.py) 缓存各花色向听计算 |
| 牌桌状态、防守和鸣牌 | [position_ai.py](position_ai.py) 处理桌面快照和风险，[calls_ai.py](calls_ai.py) 判断吃碰杠 |
| 向听数、听牌和出牌分组 | [tiles.py](tiles.py) 中的 _shanten、riichi_discards、discard_order、best_indices |
| 读牌、预判、超时回退 | [discard_priority.py](discard_priority.py) 中的 prepare、after_discard、candidates |
| 手牌位置和牌面分类 | [handlayout.py](handlayout.py)、[faces.py](faces.py) |
| 牌桌、按钮和房间判断 | [vision.py](vision.py)、[buttons.py](buttons.py)、[room.py](room.py) |
| 结算文字与续局弹窗 | [end_text.py](end_text.py)、[rematch.py](rematch.py) |
| 窗口检查、截图、鼠标操作 | [window.py](window.py) 中的 Window |

日常运行从 panel.py 进入。main.py 的独立命令行用于房间测试。不要把 rematch.py 当作启动入口，它的独立命令行需要发行包未附带的 testdata/rematch_dialog.png，并会重建 models/rematch.npz。正常运行直接加载随包提供的模型。

## 修改出牌策略

浑天通过 discard_priority.prepare 提交读牌任务，使用 tiles.discard_order 对候选下标分组。discard_priority.candidates 根据识别、预判、时限和亮牌范围选择坐标，Session.pick_random 从候选坐标中随机选取一个。混天和魂天使用 strategy.decide，只有复读后仍有少量未知牌时才用 tiles.choose_discard 在读清的牌中回退。

牌面用 m、p、s、z 分别表示万、筒、索、字。0 表示赤五，? 表示未知。手牌下标从 0 开始。可在 tests/test_offline.py 添加固定手牌用例，先运行 .\check.cmd 再检查界面。

## 重建环境

当前目录已配好独立的 .venv。源码快照不含虚拟环境。在 Windows x64 上解压快照后，可用 uv 和 Python 3.10 重建。本机 uv 位于用户目录的 .local\bin 下。

```powershell
$uv = "$HOME\.local\bin\uv.exe"
& $uv venv --python 3.10 --no-project .venv
& $uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\check.cmd
```

也可使用带 tkinter 的 Python 3.10 通过 venv 和 pip 安装同一份 requirements.txt。依赖清单记录本次验证的版本，原发行包没有提供完整依赖锁文件。

## 还原与验证范围

初次还原时使用 CPython 3.10.21 将 14 个业务模块重新编译，递归对照原包中的 296 个代码对象。字节码、常量值、名称、参数数量、局部变量、闭包、标志位和栈大小全部匹配。原始排版、行号、普通注释和开发历史无法完整恢复。

初始版本通过 12 项离线测试和 panel.py --self-check。55 张牌面测试图也来自本地模板库，用于检查资源与识别流程，无法据此估算实际对局识别率。未连接真实游戏，未测试真实点击或连续对局。
