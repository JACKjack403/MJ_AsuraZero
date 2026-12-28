"""从 21:17 的实战截图和日志检查碰后出牌、加杠与补张。全程离线。

python tools/replay_meld_turn.py --check

frames.csv 按文件名的保存时间排序。这不是连续录像，保存时间也不等于截图
采集时间。完整截图按当前帧单独识别，使用当时日志已知的指示牌。reject 是
鼠标移动后的单牌裁片，无法读桌面。不能由这批图推算完整实战正确率。

report.json 区分正常决策、故障注入和历史分支。未保存按碰前的完整按钮画面，
故从当时的策略请求重算，再从碰后动画接入 Match.step。用另一张真实留图运行
按下前的网页保护和复核。没有模拟指针、悬停、客户端响应或实际线程调度。
"""

import argparse
import ast
from collections import Counter
from contextlib import contextmanager
import csv
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import Mock, patch

os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import countdown
import decision_log
import decision_wait
from decision_core import engine_for
from handlayout import DRAWS
import play_read
from play_policy import TurnPolicy
import strategy
import tiles
from tools.replay_offers import position_at, session
from turn_guard import Discard
import vision
import web_window
from window import load

RECORD = ROOT / "out/run_20261222_211730_689614"
OUTPUT = ROOT / "out/meld_turn"
ANIMATION = "0361.94_frame.jpg"
DRAW, RECHECK, AFTER = "0363.08_draw.jpg", "0363.77_discard.jpg", "0364.85_frame.jpg"
UNCERTAIN, KAN, BUTTON = "0368.01_call_uncertain.png", "0368.10_draw.jpg", "0368.29_kan.jpg"
MOVING, REPLACEMENT = "0369.42_frame.jpg", "0370.58_draw.jpg"
NEXT_CHECK, NEXT_AFTER = "0371.52_discard.jpg", "0372.70_frame.jpg"
# 人工逐张核对中央小局号和发牌动画。round_start 是稍后进入换牌阶段的时间。
ROUND_IMAGES = (2.35, 141.06, 276.53, 402.59)
NOTES = [
    "全局清单按图片保存时间排序。round 为人工核对的画面局号，logged_round 为最近一次 round_start，0 表示尚未记录。4 张裁片仅按悬停高度读单张。",
    "361.402 碰提示没有完整留图。用 361.414 的原始策略请求重算，不验证本次碰按钮。按 call 日志恢复已发送状态。",
    "从 361.94 碰动画接入 Match.step。首巡起点按 discard 日志的 action_s 反推。其余按保存秒数推进，不能还原真实采集时刻。",
    "复核用另一张原图执行网页保护与发起动作的验证函数。saved_gap_s 是保存时间差，没有实际鼠标移动或输入。",
    "363.222 仅日志记载移动后灯暗，没有该次裁片。363.77、371.52 保存的是发起出牌的画面，不是移动后的复核帧。",
    "normal 使用真实读秒。short_clock 将读数替换为 1+20。timeout 去掉预案并让策略抛出超时。protected 指定原日志旧列，验证最后一道保护。",
    "late 和 late_kan 以已经换手、按钮消失的原图替代较早复核图。历史二万由 364.85 余牌核实，不能充当六索回执。",
    "只有 history 实际打掉二万的分支继续加杠与补张。重算使用原始快照和当时牌河日志，不模拟改变出牌后的新局面。",
]


def jsonl(path):
    return [json.loads(row) for row in path.read_text("utf-8-sig").splitlines() if row.strip()]


def seconds(path):
    return float(Path(path).name.split("_")[0])


def read_screen(a, indicators):
    if a.shape == (108, 57, 3):
        # 这批 reject 保存自 [433:541, x-28:x+29]，悬停时牌面从 y=446 开始。
        return dict(layout="crop", hover_tile=play_read.reader().read([a[13:84, 6:51]])[0])
    if a.shape != (562, 918, 3):
        raise ValueError(a.shape)
    options = play_read.buttons(a, include_pon=True)
    if set(options) & {"chi", "pon"}:
        image, xs = play_read.offer_layout(a)
    else:
        image, xs = play_read.drawn_layout(a, packed=(1, 2, 4, 5, 7, 8, 10, 11, 13, 14))
    labels = play_read.hand(image, xs, indicators=indicators) if xs else ()
    reading = countdown.read(a)
    mode = "draw" if xs and any(abs(x-xs[-1]) <= 3 for x in DRAWS) else "packed"
    return dict(layout=mode if xs else "unread", count=len(xs), aligned=int(image is not a),
                xs=" ".join(map(str, xs)), hand=" ".join(labels), indicators=" ".join(indicators),
                own=int(vision.own(a)), opponent=play_read.lit_opponent(a) or "",
                controls=int(vision.controls(a)), exchange=int(vision.exchange(a)),
                buttons=" ".join(f"{k}@{x},{y}" for k, (x, y) in options.items()),
                seconds=reading.seconds if reading else "", reserve=reading.reserve if reading else "")


def scan(events, journal):
    rounds = [(float(r["elapsed_s"]), int(r["info"])) for r in events if r["event"] == "round_start"]
    changes = [e for e in journal if e["event"] == "dora_indicators"]
    paths = sorted((p for p in RECORD.iterdir() if p.suffix in (".jpg", ".png")), key=seconds)
    rows = []
    for path in paths:
        at = seconds(path)
        logged = max((item for item in rounds if item[0] <= at), default=(0, 0))[1]
        number = sum(start <= at for start in ROUND_IMAGES)
        indicators = next((e["value"] for e in reversed(changes)
                           if e["round"] == number and e["seconds"] <= at), ())
        rows.append(dict(file=path.name, saved_s=at, round=number, logged_round=logged,
                         **read_screen(load(path), indicators)))
    with (OUTPUT / "frames.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    print("原图", len(rows), dict(Counter(r["layout"] for r in rows)))
    return rows


def waits(plan):
    """从复核通过的手牌中实际减一张，逐个补入 34 种牌检查和牌形。"""
    rest = list(plan.hand)
    rest.pop(plan.xs.index(plan.pick))
    return [name for name in strategy.NAMES
            if tiles._complete(tiles._parse(rest + [name])[1], (len(rest)-1)//3)]


class Trial:
    """时钟只按不同留存图推进，策略自己的计算时限用真实时间。"""

    def __init__(self, entry, history, journal):
        request = decision_log.restore(entry)
        table = request.table
        self.s = s = session(table, 3, table.river)
        s.zero = perf_counter() - seconds(DRAW)
        s.first_board = s.zero
        s.log = self.log
        s.w.click.side_effect = self.probe
        self.trace = []
        self.probes = []
        self.history = history
        self.previous = float(history["call"]["elapsed_s"])
        state = s.tactics
        state.engine = engine_for(table.level)
        state.position = table.position
        # 本片段没有指示牌或对手副露变更。下一枚指示牌在补张舍牌之后才确认。
        state.feed = Mock()
        state.feed.read.side_effect = lambda n, at: position_at(table.position, journal, n, at)
        # 361.402 没留按钮图，用该次请求重算，结果中不读取历史 action。
        accepted, call = TurnPolicy.capture(state, hand=table.hand).response(request.options)
        if not accepted or not call:
            raise AssertionError("重算未选择鸣牌")
        self.call = call
        state.pending_call = call
        source = table.position.last
        river = next(r.river for r in table.position.rivals if r.seat == source[0])
        state.pending_claim = source[0], river, source
        state.call_sent_at = s.zero + self.previous
        state.last_prompt = s.zero + entry["elapsed_s"]
        self.step(ANIMATION)

    def log(self, event, info="", action=False):
        if event not in ("timing_ms", "cleared"):  # 替身没有真实移动和点击延时。
            self.trace.append(dict(frame=self.name, event=event, info=info))

    def probe(self, x, y, *, verify, discard=False, right=False):
        if not self.fresh or seconds(self.fresh) <= seconds(self.name):
            raise AssertionError(f"{self.name} 缺少独立复核图或发生意外操作")
        fresh = load(RECORD / self.fresh)
        self.at = seconds(self.fresh)
        reason = web_window.discard_gate(self.s, fresh, (x, y), right) if discard else None
        if reason:
            self.s.w.discard_rejection = reason, fresh
        # 与 WebWindow.click 一致，出牌和按钮各过一次保护，再检查绑定的原操作。
        gate = not reason if discard else web_window.allowed(self.s, fresh, (x, y), right=right, verify=verify)
        ok = bool(gate and verify(fresh))
        self.probes.append(dict(frame=self.name, check=self.fresh, saved_gap_s=round(
            self.at-seconds(self.name), 3), target=[x, y], discard=discard, gate_reason=reason,
            own=bool(vision.own(fresh)), buttons=list(play_read.buttons(fresh, include_pon=True)), verified=ok))
        self.fresh = None
        return ok

    @contextmanager
    def frame(self, name, fresh=None):
        self.name, self.fresh = name, fresh
        self.at = seconds(name)
        s = self.s

        def clock():
            return s.zero + self.at

        with patch("main.now", clock), patch("play_input.perf_counter", clock):
            yield load(RECORD / name), clock()
        self.previous = self.at

    def step(self, name, fresh=None):
        with self.frame(name, fresh) as (a, t):
            prev = self.s.zero + self.previous
            if name == DRAW:
                # 文件名是保存时间。原事件的 action_s 和 upper_s 给出本巡首帧与前帧时间。
                e = self.history["discard"]
                logged = self.s.zero + float(e["elapsed_s"])
                t, prev = logged - float(e["action_s"]), logged - float(e["upper_s"])
                self.s.grab = float(self.history["countdown"]["capture_ms"]) / 1000
            self.s.step(a, t, prev)

    def result(self, after):
        s = self.s
        plan = s.sent_discard
        return dict(probes=self.probes, trace=self.trace, tile=plan.tile if plan else None,
                    hand=plan.hand if plan else None, waits=waits(plan) if plan else None,
                    after=after, confirmed=bool(plan and plan.confirmed(load(RECORD / after))))

    def pon(self, mode):
        s = self.s
        if mode == "short_clock":
            with patch("countdown.read", return_value=countdown.Reading(1, 20)):
                self.step(DRAW, RECHECK)
        elif mode == "timeout":
            s.tactics.pending_call = replace(self.call, plan=None)
            with patch("decision_wait.evaluate", side_effect=decision_wait.DecisionTimeout("forced")):
                self.step(DRAW, RECHECK)
        elif mode == "protected":
            _, pick = ast.literal_eval(self.history["discard"]["info"])
            with patch.object(s.tactics, "choose", return_value=pick):
                self.step(DRAW, RECHECK)
        elif mode == "historical":
            # 只在独立历史分支按日志恢复已发出的动作，不用现有策略重选。
            with self.frame(DRAW) as (a, t):
                s.turn = s.first = t
                s.tactics.refresh(s, t)
                xs = s.tactics.layout(a)
                _, pick = ast.literal_eval(self.history["discard"]["info"])
                s.pending_discard = s.sent_discard = Discard(tuple(xs), s.tactics.hand, pick, False)
                s.clicked = s.zero + float(self.history["timing_ms"]["elapsed_s"])
                s.discard_limit = s.clicked + 1.45
                s.discard_sends = 1
                s.tactics.call_sent_at = None
        else:
            self.step(DRAW, AFTER if mode == "late" else RECHECK)
        result = self.result(AFTER)
        if s.sent_discard:
            before = list(s.tactics.river)
            self.step(AFTER)
            result["recorded"] = s.tactics.river[len(before):]
        return result

    def kan(self, *, late=False):
        """历史二万之后单独继续，不延伸六索分支。"""
        history = self.pon("historical")
        if not history.get("recorded"):
            raise AssertionError("历史舍牌未能确认")
        self.probes, self.trace = [], []
        s = self.s
        for name in ("0365.98_frame.jpg", "0367.13_frame.jpg", UNCERTAIN):
            self.step(name)
        self.step(KAN, MOVING if late else BUTTON)
        if late:
            return dict(trace=self.trace, probes=self.probes)
        self.step(MOVING)
        self.step(REPLACEMENT, NEXT_CHECK)
        state = s.tactics
        result = self.result(NEXT_AFTER)
        result["melds"] = state.melds
        before = list(state.river)
        self.step(NEXT_AFTER)
        result["recorded"] = state.river[len(before):]
        return dict(history=history, kakan=result)


# 先恢复鸣牌前的状态，再检查碰后出牌和杠后补张。只读最终手牌会遗漏预案是否跨阶段残留。
def replay(events, journal):
    segment = [e for e in events if 361.4 <= float(e["elapsed_s"]) <= 371.84]
    history = {e["event"]: e for e in reversed(segment)}
    entry = next(e for e in jsonl(RECORD / "decisions.jsonl") if 361.4 < e["elapsed_s"] < 361.5)
    req = decision_log.restore(entry)
    trial = Trial(entry, history, journal)
    cases = {"normal": trial.pon("normal")}
    for mode in ("short_clock", "timeout", "protected", "late"):
        cases[mode] = Trial(entry, history, journal).pon(mode)
    late_kan = Trial(entry, history, journal).kan(late=True)
    actual = Trial(entry, history, journal).kan()
    d = history["discard"]
    first = float(d["elapsed_s"]) - float(d["action_s"])
    timing = dict(first_turn_s=round(first, 3), previous_s=round(float(d["elapsed_s"]) - float(d["upper_s"]), 3),
                  call_to_turn_s=round(first - float(history["call"]["elapsed_s"]), 3),
                  capture_ms=float(history["countdown"]["capture_ms"]))
    return dict(notes=NOTES, request_s=entry["elapsed_s"], last=req.table.position.last,
                offer_hand=req.table.hand, meld=trial.call.meld,
                plan=trial.call.plan.summary() if trial.call.plan else None,
                events=segment, timing=timing, cases=cases, late_kan=late_kan, **actual)


def check(rows, result):
    """仅验收给定实战片段。在识别、决策与复核之后比较预期结果。"""
    def require(ok, message):
        if not ok:
            raise AssertionError(message)

    def probes(case):
        return [(p["frame"], p["check"], p["verified"]) for p in case["probes"]]

    frames = {r["file"]: r for r in rows}
    require(len(frames) == 397 and sum(r["layout"] == "crop" for r in rows) == 4, "原图不完整")
    for name in ("0360.72_frame.jpg", ANIMATION):
        require(frames[name]["hand"].split() == list(result["offer_hand"]), f"{name} 碰前手牌不符")
    require(result["last"][:2] == ("left", "2p") and result["meld"] == ("2p",)*3, "碰二筒未复现")
    plan = result["plan"]
    require(plan and plan["tile"] == "6s" and plan["shanten"] == 0 and plan["outs"] == ["5s", "8s"],
            "碰前舍牌预案不符")
    for name, sec in ((DRAW, 5), (RECHECK, 4)):
        r = frames[name]
        require((r["layout"], r["count"], r["own"], r["seconds"], r["reserve"]) ==
                ("packed", 11, 1, sec, 20), f"{name} 布局、回合灯或读秒不符")
    for mode, event in (("normal", "meld_plan"), ("short_clock", "short_turn"),
                        ("timeout", "decision_timeout"), ("protected", "discard_protected")):
        case = result["cases"][mode]
        names = [e["event"] for e in case["trace"]]
        require(event in names and (mode != "normal" or "short_turn" not in names), f"{mode} 未走目标路径")
        require(probes(case) == [(DRAW, RECHECK, True)] and case["tile"] == "6s"
                and case["waits"] == ["5s", "8s"], f"{mode} 舍牌或复核不符")
        require(not case["confirmed"] and case["recorded"] == [], f"{mode} 误认二万回执")
    require(probes(result["cases"]["late"]) == [(DRAW, AFTER, False)], "换手后未拦截旧舍牌")
    require(probes(result["late_kan"]) == [(KAN, MOVING, False)], "加杠按钮消失后未拦截")
    old, kan = result["history"], result["kakan"]
    require(old["confirmed"] and old["recorded"] == ["2m"] and not old["waits"], "历史二万回执不符")
    require("uncertain" in frames[UNCERTAIN]["buttons"] and probes(kan) ==
            [(KAN, BUTTON, True), (REPLACEMENT, NEXT_CHECK, True)], "不明按钮、加杠或补张出牌复核不符")
    require(kan["melds"] == [("kakan", ("2p",)*4)] and kan["hand"][-1] == "7p" and kan["confirmed"]
            and kan["recorded"] == ["7s"], "加杠、补张或七索回执不符")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="校验目标片段")
    mode.add_argument("--scan-only", action="store_true", help="只生成逐帧清单")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (RECORD / "events.csv").open(encoding="utf-8-sig") as file:
        events = list(csv.DictReader(file))
    journal = jsonl(RECORD / "river_events.jsonl")
    rows = scan(events, journal)
    if args.scan_only:
        return
    result = replay(events, journal)
    result["counts"] = Counter(r["layout"] for r in rows)
    (OUTPUT / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    print("碰后预案", result["plan"], {k: v["tile"] for k, v in result["cases"].items()})
    print("历史回执", result["history"]["recorded"], "后续", result["kakan"]["melds"],
          "补张后回执", result["kakan"]["recorded"])
    if args.check:
        check(rows, result)
        print("碰后正常与故障分支、历史回执、加杠与补张核验通过")


if __name__ == "__main__":
    main()
