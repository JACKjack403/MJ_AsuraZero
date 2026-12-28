"""离线核对吃碰提示、决策及下一张留存画面能否通过按下前复核。

运行 python tools/replay_offers.py out/run_20261222_194823_300953 --check > out/offers.json
仅使用已有日志和截图。独立探测 independent 每张图重新开始。连续处理 continuous
在首个通过复核的动作后停止，结果见 sequence。target 是准备点击的坐标，gate
是网页通用保护，verified 还须通过该操作绑定的复核。输入设备始终为测试替身。

before 固定使用提示前一张图时已提交的牌河。logged 每张图更新至当时的日志。
tracking 另以 options 事件时的日志初始化提示基线，模拟后台在提示中更新牌河。
日志时间作为可见时间的近似值，无法还原线程调度。三者都不填后台 last 事件。
--rebuild 额外从头逐图运行牌河观察和确认，使用当帧生成的快照与实际读牌缓存。
每张图用时间严格更晚的下一张原图复核，间隔 gap 单位为秒，未模拟鼠标移动耗时。
复核拒绝后该图也可作为下一次判断的起点，绝不作为自己的复核帧。
"""

import argparse
from copy import copy
from collections import Counter
import csv
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import decision_log
from decision_core import engine_for
import play_read
from play_state import CallPrompt
from position_ai import Feed
from river import Reader
from river_log import Journal
from series import Match
from table_read import TableReader
import vision
import web_window
from window import load

CONTEXTS = ("before", "logged", "tracking")


def jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def intervals(events):
    """同一提示内的缺字和补读只算一次，保留没有截图的短提示。"""
    start = None
    number = 0
    for event in events:
        kind, text = event["event"], event["info"]
        if kind == "round_start":
            number = int(text)
            start = None
        elif kind == "options" and ("吃" in text or "碰" in text) and start is None:
            start = float(event["elapsed_s"])
        elif start is not None and kind in ("skip", "call", "pon"):
            yield number, start, float(event["elapsed_s"]), text
            start = None


def position_at(position, journal, number, when):
    """只用已确认增删改，保留当时的未知占位。历史决策的 last 不能跨巡复用。"""
    rows = {s: [] for s in ("left", "top", "right", "self")}
    for e in journal:
        if e["round"] != number or e["seconds"] > when:
            continue
        kind = e["event"]
        if kind in ("added", "corrected"):
            row = rows[e["seat"]]
            index = e["position"] - 1
            if index > len(row):
                raise ValueError(f"牌河记录缺失 {e['seconds']}")
            row[index:index+1] = [e["tile"]]
        elif kind == "shorter":
            del rows[e["seat"]][-len(e["removed"]):]
    return replace(position, last=None, own=tuple(rows["self"]), rivals=tuple(
        replace(r, river=tuple(rows[r.seat])) for r in position.rivals))


def session(table, number, discards):
    # Match 初始化通常会按系统时间创建实战目录。离线场景隔离这些写入。
    with patch("main.OUT"), patch("main.open", create=True), patch("builtins.print"):
        match = Match(Mock(web_mode=True, random_mouse=False, electron=False), False, Mock(), table.level)
    match.seen = match.playing = True
    match.index = number
    match.first_board = match.zero
    state = match.tactics
    state.feed = Feed()
    state.river = list(discards)
    state.shown, state.melds = list(table.shown), list(table.melds)
    state.custom_swap = dict(enumerate(table.sent))
    state.opened, state.pons = table.opened, set(table.pons)
    return match


def evaluate(match, position, at, frame, fresh, *, initial=None):
    """唯一的输入设备是测试替身。使用真实的网页保护和发起动作时绑定的复核。"""
    state = match.tactics
    state.position = position
    if initial:
        started, baseline, options = initial
        state.prompt = CallPrompt(started, frozenset(options), baseline)
        state.call_reader = play_read.prompt_reader(state.feed, match.index, started)
    outcome = dict(policy=None, source=None, target=None, gate=None, verified=None)

    def note(name, info="", **kwargs):
        if name in ("call", "skip", "call_cancelled", "skip_cancelled", "prompt_paused"):
            outcome.update(event=name, reason=info)

    def record(request, result):
        if request.kind == "response":
            seat, tile, seconds = request.table.position.last
            outcome.update(policy=result.action.kind, source=(seat, tile, round(seconds, 3)),
                           version=result.version, fallback=result.fallback)

    def probe(x, y, *, verify, right=False):
        outcome["target"] = [x, y]
        if fresh is None:
            return False
        gate = web_window.allowed(match, fresh, (x, y), right=right, verify=verify)
        outcome["gate"] = bool(gate)
        outcome["verified"] = bool(gate and verify(fresh))
        return outcome["verified"]

    state.engine = engine_for(state.level, record)
    match.log = note
    match.w.click.side_effect = probe
    t = match.zero + at
    with patch("main.now", return_value=t):
        if match.on_table(frame) and not vision.own(frame):
            state.response(match, frame, t, vision.switches(frame))
    if state.prompt and state.prompt.issue and not outcome["target"]:
        outcome["pending"] = state.prompt.issue
    if outcome["target"] and not outcome["policy"]:
        outcome["without_policy"] = True
    return outcome


# 从存图重建牌桌会受到截图间隔影响。比较结果时要区分重建的快照和实战记录的快照。
def rebuild_positions(frames, events):
    """连续重读原图，保留提示时的后台快照。只在临时目录写入新牌河。"""
    windows = list(intervals(events))
    rounds = [(float(e["elapsed_s"]), int(e["info"])) for e in events if e["event"] == "round_start"]
    result = {}
    with TemporaryDirectory() as directory:
        journal = Journal(directory)
        previous = None
        for at, path in frames:
            number = max((item for item in rounds if item[0] <= at+.005), default=(0, 1))[1]
            if previous != number:
                reader, feed = TableReader(shura=True), Feed(track_passes=True)
                previous = number
            frame = load(path)
            if vision.controls(frame) and not vision.exchange(frame):
                rows = reader.read(frame)
                journal.update(number, at, rows, reader.extra, reader.status)
                feed.publish(journal, frame, reader, at)
            if any(n == number and start-.005 <= at <= end+.005 for n, start, end, _ in windows):
                # Feed.read 和 prompt_reader 只读 latest，后续发布会替换整个快照。
                result[path] = copy(feed)
    return result


def previous_rest(table, events, frames, after, start):
    """现场回执未必留图，取回执后、提示前第一张完整相符的余牌原图。"""
    if "?" in table.hand:
        return None
    actions = [e for e in events if after < float(e["elapsed_s"]) < start
               and e["event"] in ("discard_confirmed", "call", "pon", "kan", "round_start")]
    if len(actions) != 1 or actions[0]["event"] != "discard_confirmed":
        return None
    event = actions[0]
    expected = Counter(table.hand)
    expected[event["info"]] -= 1
    for at, path in frames:
        if not float(event["elapsed_s"]) <= at < start:
            continue
        a = load(path)
        if (vision.own(a) or vision.exchange(a) or not vision.controls(a)
                or play_read.buttons(a, include_pon=True)):
            continue
        xs = play_read.layout(a, packed=(len(table.hand)-1,))
        if xs and Counter(labels := play_read.hand(a, xs)) == expected:
            return play_read.RestImage.capture(a, xs, labels)
    return None


def replay(folder, *, rebuild=False):
    with (folder / "events.csv").open(encoding="utf-8-sig") as file:
        events = list(csv.DictReader(file))
    journal = jsonl(folder / "river_events.jsonl")
    decisions = jsonl(folder / "decisions.jsonl")
    frames = sorted((float(p.name.split("_")[0]), p) for p in folder.iterdir()
                    if p.suffix == ".jpg" or p.name.endswith("_call_uncertain.png"))
    rebuilt = rebuild_positions(frames, events) if rebuild else {}
    contexts = CONTEXTS + (("rebuilt",) if rebuild else ())
    for number, start, end, actual in intervals(events):
        report = dict(round=number, start=start, end=end, logged_action=actual, frames=[])
        indices = [i for i, (t, _) in enumerate(frames) if start-.005 <= t <= end+.005]
        began = max((float(e["elapsed_s"]) for e in events if e["event"] == "round_start"
                     and float(e["elapsed_s"]) < start), default=0)
        prior = [d for d in decisions if began <= d["elapsed_s"] < start
                 and d["request"]["kind"] == "discard" and d["request"]["table"]["position"]]
        if not indices or not prior or not indices[0]:
            report["unavailable"] = "未留存提示画面" if not indices else "没有提示前场况"
            yield report
            continue
        table = decision_log.restore(prior[-1]).table
        discards = [e["info"] for e in events if e["event"] == "discard_confirmed"
                    and began <= float(e["elapsed_s"]) < start]
        before = frames[indices[0]-1][0]
        if before >= start:
            raise ValueError(f"{start} 的牌河基线包含提示后的信息")
        earlier = position_at(table.position, journal, number, before)
        baseline = position_at(table.position, journal, number, start)
        report.update(prior_decision=prior[-1]["elapsed_s"], before=before, sequence={},
                      tracking_baseline={r.seat: r.river for r in baseline.rivals})
        sessions = {key: session(table, number, discards) for key in contexts}
        rest = previous_rest(table, events, frames, report["prior_decision"], start) if rebuild else None
        for i in indices:
            at, path = frames[i]
            frame = load(path)
            next_at, next_path = next((f for f in frames[i+1:] if f[0] > at), (None, None))
            fresh = load(next_path) if next_path else None
            options = play_read.buttons(frame, include_pon=True)
            fresh_options = play_read.buttons(fresh, include_pon=True) if fresh is not None else {}
            rows = Reader().read(frame)
            item = dict(at=at, file=path.name, next=next_at, next_file=next_path.name if next_path else None,
                        gap=round(next_at-at, 3) if next_at else None,
                        options=sorted(options), lamp=play_read.lit_opponent(frame),
                        fresh_options=sorted(fresh_options), fresh_lamp=play_read.lit_opponent(fresh),
                        hand=play_read.Offer.read(frame, options).labels,
                        left=[(t.name, round(float(t.confidence), 3)) for t in (rows or {}).get("left", [])])
            logged = position_at(table.position, journal, number, at)
            for key, s in sessions.items():
                position = earlier if key == "before" else logged
                initial = (start, baseline, options) if key == "tracking" else None
                # 独立探测只反映本帧。连续回放在首次复核通过时结束，后续录像属于原操作。
                one = session(table, number, discards)
                if key == "rebuilt":
                    one.tactics.feed = s.tactics.feed = rebuilt.get(path) or Feed()
                    one.tactics.rest_image = s.tactics.rest_image = rest
                    position = s.tactics.feed.read(number, at)
                independent = evaluate(one, position, at, frame, fresh, initial=initial)
                item[key] = dict(left=next(r.river for r in position.rivals if r.seat == "left") if position else None,
                                 independent=independent)
                if key == "rebuilt":
                    item[key]["hand"] = play_read.Offer.read(frame, options, rest=rest).labels
                if key not in report["sequence"]:
                    result = evaluate(s, position, at, frame, fresh,
                                      initial=initial if i == indices[0] else None)
                    item[key]["continuous"] = result
                    if result["verified"]:
                        report["sequence"][key] = dict(at=at, verified_at=next_at, **result)
            report["frames"].append(item)
        yield report


def check(reports, *, rebuild=False):
    """实战标注仅用于结果核验，绝不传给识别器和策略引擎。"""
    expected = {38.921: "5z", 48.919: "5z", 59.341: "3s", 70.619: "6p", 80.819: "2m",
                225.061: "5m", 340.001: "2m"}
    hands = {
        38.921: "3m7m2p4p5p6p8p9p2s4s6s5z5z",
        48.919: "3m7m2p4p5p6p8p9p2s4s6s5z5z",
        59.341: "3m2p4p5p6p7p8p9p2s4s6s5z5z",
        70.619: "3m4m4p5p6p7p8p9p2s4s6s5z5z",
        80.819: "3m4m4p5p6p7p8p9p2s4s6s5z5z",
        225.061: "1m2m3m4m0m7m7m8m9m3p6s7s8s",
        340.001: "3m4m0m5m6m7m6p7p8p1s2s3s7z",
    }
    missing = expected.keys() - {r["start"] for r in reports}
    if missing:
        raise SystemExit(f"缺少历史提示 {sorted(missing)}")
    failures = []
    for r in reports:
        start = r["start"]
        if start in expected:
            if len(r["frames"]) != (5 if start == 340.001 else 4):
                failures.append((start, "留存画面数量不符"))
            for f in r["frames"]:
                if (not f["left"] or f["left"][-1][0] != expected[start]
                        or f["left"][-1][1] < .88):
                    failures.append((f["at"], "上家末张与原图不符"))
                if "".join(f["hand"]) != hands[start]:
                    failures.append((f["at"], "手牌与原图不符"))
                if set(f["options"]) != {"pon" if start < 50 else "chi", "skip"}:
                    failures.append((f["at"], "按钮与原图不符"))
        for key in CONTEXTS + (("rebuilt",) if rebuild else ()):
            decided = False
            for frame in r["frames"]:
                for mode in ("independent", "continuous"):
                    trial = frame[key].get(mode)
                    if not trial:
                        continue
                    if trial["verified"] and (not trial["gate"] or not frame["next"]
                                              or frame["gap"] <= 0 or not frame["fresh_options"]
                                              or frame["options"] != frame["fresh_options"]):
                        failures.append((frame["at"], key, mode, "按钮已变或缺少复核帧却放行"))
                    if start in expected and trial["policy"]:
                        hand = frame[key].get("hand", frame["hand"])
                        if (tuple(trial["source"][:2]) != ("left", expected[start])
                                or "".join(hand) != hands[start]
                                or trial["policy"] != "pass" or trial["fallback"]):
                            failures.append((frame["at"], key, mode, "舍牌或策略结果不符"))
                        if mode == "continuous":
                            decided = True
            if start in expected:
                action = r.get("sequence", {}).get(key, {})
                if not decided or not action.get("verified") or action.get("event") != "skip":
                    failures.append((start, key, "策略未决策或未成功复核跳过"))
                elif (start < 100 or key == "rebuilt") and action.get("policy") != "pass":
                    failures.append((start, key, "未由策略直接决策"))
                elif key == "rebuilt" and action["at"] != r["frames"][0]["at"]:
                    failures.append((start, key, "重建后首张留图未完成判断"))
    if failures:
        raise SystemExit(f"提示回放验收失败 {failures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--rebuild", action="store_true", help="另从全部原图重建牌河并验证策略")
    parser.add_argument("--check", action="store_true",
                        help="核验 20261222_194823 的七次应急跳过和消失选项的保护")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    reports = list(replay(args.folder, rebuild=args.rebuild))
    print(json.dumps(reports, ensure_ascii=False, indent=2))
    if args.check:
        check(reports, rebuild=args.rebuild)
