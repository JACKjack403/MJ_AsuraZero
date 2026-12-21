"""AsuraZero 的牌桌操作。"""

import argparse
import csv
import random
from datetime import datetime
from time import perf_counter as now, sleep
from window import OUT, Window, Halt, save
import room
import vision as v
from handlayout import layout, bright_tiles
from buttons import buttons, safe_to_skip, warmup
from action_recovery import recover_special, remaining_tags
import discard_priority
from strategy import LEVELS, ORIGINAL, CALL_LEVELS
from tactics import Tactics
from turn_guard import Discard
from countdown import Countdown
from diagnostics import background_error

# 从上次观察起预留移动、网页复核、按键和网络时间，不依赖长考时间。
_DISCARD_BUDGET = 1.15
_EARLIEST_CLICK = 0.50


class Session:
    def __init__(self, w, record=False, emit=None, level=ORIGINAL):
        if level not in LEVELS:
            raise ValueError("未知策略")
        self.level = level
        self.tactics = None if level == ORIGINAL else Tactics(level)
        self.w = w
        self.emit = emit or (lambda *args: None)
        self.record = record
        self.folder = OUT / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
        self.folder.mkdir(parents=True)
        self.zero = now()
        self.shot_at = -10
        self.prev = self.zero
        self.last_switch = -10
        self.last_confirm = -10
        self.last_exchange = -10
        self.tags = []
        self.select_at = -10
        self.selection_tries = 0
        self.selection_progress = None
        self.selection_retry_at = 0
        self.exchange_active = False
        self.exchange_submitted = False
        self.round_closed = False
        self.grab = 0
        self.timer_retry_at = 0
        self.timer_errors = 0
        self.last_event = None
        self.seen = False
        self.finished = False
        self.finished_clicks = 0
        self.index = 0
        self.playing = False
        self.riichi_active = False
        self.settled_at = -10
        self.frozen_until = -1
        self.switch_count = 0
        self.missing_switches = None
        self.switched = False
        self.last_skip = -10
        self.forecast = None
        self.discarded = frozenset()
        self.reset()
        print(self.folder, flush=True)
        with open(self.folder / "events.csv", "w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerow(
                ["elapsed_s", "event", "info", "capture_ms", "action_s", "upper_s"]
            )

    def reset(self):
        self.timer = Countdown()
        self.urgent = self.w.urgent = False
        self.special_started = self.ordinary_layout = None
        self.verify_since = None
        if self.tactics:
            self.tactics.reset_turn()
        self.turn = None
        self.first = None
        self.clicked = None
        self.pending_discard = None
        self.attempts = 0
        self.pick = None
        self.discard_plan = None
        self.retry_plan = None
        self.declared = []
        self.last_special = -10
        self.gone = 0
        self.kan_size = 0
        self.prompt_misses = 0
        self.riichi_choice = None
        self.riichi_confirmed = False
        self.riichi_attempts = 0
        self.special_tries = 0

    def clear_forecast(self, new_round=False):
        if self.forecast is not None:
            self.forecast.cancel()
            self.forecast = None
        if new_round:
            if self.tactics:
                self.tactics.new_round()
            self.discarded = frozenset()
            return

    def read_clock(self, frame, t, phase):
        if phase and t < self.timer_retry_at:
            self.urgent = self.w.urgent = self.timer.urgent(t) and self.timer.phase == phase
            return
        try:
            reading = self.timer.update(frame, t, phase)
        except Exception as exc:
            self.timer_errors += 1
            self.timer_retry_at = t + min(12, 2 ** min(4, self.timer_errors))
            self.urgent = self.w.urgent = self.timer.urgent(t)
            background_error(self.folder, "countdown", exc)
            self.log("countdown_error", type(exc).__name__)
            return
        self.urgent = self.w.urgent = self.timer.urgent(t)
        if reading is not None:
            if self.timer_errors:
                self.log("countdown_recovered", self.timer_errors)
                self.timer_errors = 0
                self.timer_retry_at = 0
            self.log("countdown", (phase, reading.seconds, reading.reserve, self.urgent))

    def begin_exchange(self, t):
        if self.exchange_active:
            return
        self.clear_forecast(new_round=True)
        self.reset()
        self.exchange_active = True
        self.exchange_submitted = False
        self.round_closed = False
        self.playing = self.riichi_active = False
        self.tags = []
        self.last_confirm = self.select_at = self.last_skip = -10
        self.switch_count = 0
        self.missing_switches = None
        self.selection_tries = 0
        self.selection_progress = None
        self.selection_retry_at = self.timer_retry_at = 0
        self.frozen_until = -1
        self.last_exchange = t
        self.index += 1
        self.log("round_start", self.index)

    def confirm(self):
        if getattr(self.w, "web_mode", False) is True:
            # 网页在移动到确认按钮后取新帧。未选满或已经提交时不点击。
            submitted = self.w.click(618, 414, exchange=True)
            self.w.move(792, 356)
            if not submitted:
                return
        else:
            self.act(618, 414)
        self.log("confirm", round(now() - self.last_exchange, 3))
        self.last_confirm = now()
        self.playing = True
        self.frozen_until = now() + 0.55

    def swap(self, a, t):
        if v.selected(a):
            if t - self.last_confirm > 0.65:
                self.confirm()
            return
        if t - self.select_at < (0.14 if self.urgent else 0.23):
            return
        tags = v.recommended(a)
        if tags and len(self.tags) < 3:
            self.tags = tags
            if self.tactics and not self.urgent:
                self.tags = self.tactics.swap(a, tags)
            self.selection_tries = 0
            self.snapshot(a, "exchange")
        if not self.tags:
            self.tags = remaining_tags(a, ())
            if not self.tags:
                return
            self.log("exchange_resume", self.tags)
        if self.tactics and self.tactics.custom_swap:
            # 选中后牌会上移。只重试仍在原位置且牌面未变的牌。
            pending = self.tactics.pending(a, self.tags)
            if v.exchange_count(a) != 3 - len(pending):
                return
        else:
            pending = remaining_tags(a, self.tags)
        if not pending:
            return
        if tuple(pending) != self.selection_progress:
            self.selection_progress = tuple(pending)
            self.selection_tries = 0
        if self.selection_tries >= 3 and t < self.selection_retry_at:
            return
        if self.selection_tries >= 3:
            self.log("exchange_retry", pending)
            self.selection_tries = 0
        self.selection_tries += 1
        self.selection_retry_at = t + (.45 if self.urgent else .85)
        for x in pending:
            def still_available(frame, slot=x):
                if not (self.on_table(frame) and v.exchange(frame)) or v.exchange_waiting(frame):
                    return False
                if v.exchange_count(frame) not in (0, 1, 2):
                    return False
                if self.tactics and self.tactics.custom_swap:
                    # 鼠标悬停时上移，选中状态按点击前后计数和下一帧落下的牌复核。
                    return slot in self.tactics.custom_swap
                return v.tagged(frame, slot)

            if not self.w.click(x, 503, verify=still_available):
                self.w.move(792, 356)
                self.log("exchange_changed", x)
                return
        self.select_at = now()
        self.log("select", pending)
        if getattr(self.w, "web_mode", False) is True:
            self.confirm()
            return
        self.w.move(792, 356, settle=0.012)
        b = self.w.frame()
        self.snapshot(b, "selected")
        if self.on_table(b) and v.selected(b):
            self.confirm()

    def on_table(self, a):
        return v.table(a)

    def verify_table(self, a):
        return v.all_cpu(a)

    def log(self, name, info="", action=False):
        if name != "countdown":
            self.last_event = name
        t = now()
        row = [
            round(t - self.zero, 3),
            name,
            str(info),
            round(1000 * self.grab, 1),
            round(t - self.turn, 3) if action and self.turn is not None else "",
            round(t - self.first, 3) if action and self.first is not None else "",
        ]
        with open(self.folder / "events.csv", "a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(row)
        print(*row, flush=True)
        if name == "cleared":
            self.emit("latency", float(info))
            self.emit("log", f"已出牌，用时 {float(info):.2f} 秒")
            return
        if name == "confirm":
            self.emit("log", f"推荐换牌已确认，用时 {float(info):.2f} 秒")
            self.emit("status", f"第 {self.index} 小局进行中")
            return
        if name == "toggles":
            self.emit("log", "已补点开关，正在复核")
            return
        if name == "retry":
            self.emit("log", "出牌未响应，已在原位置重试")
            return
        if name in ("win", "kan", "riichi", "round_ok", "table", "returned", "final_ok"):
            self.emit(
                "log",
                dict(
                    win="选择和牌",
                    kan="选择杠牌" if self.tactics else "选择暗杠",
                    riichi="选择立直",
                    round_ok="确认小局结算",
                    table="牌桌核验完成",
                    returned="已退出结算",
                    final_ok="确认整局结算",
                )[name],
            )
            return

    def snapshot(self, a, name="frame"):
        if self.record:
            save(self.folder / f"{now() - self.zero:07.2f}_{name}.jpg", a)
            self.shot_at = now()
            return

    def act(self, x, y):
        self.w.click(int(x), int(y))
        self.w.move(792, 356)

    def skip(self, target, *, right=False):
        def verify(frame):
            if not self.on_table(frame) or v.exchange(frame):
                return False
            opts = buttons(frame, include_pon=True)
            return safe_to_skip(opts) and all(
                abs(x-y) <= 6 for x, y in zip(target, opts["skip"])
            )

        accepted = self.w.click(*target, right=right, verify=verify)
        self.w.move(792, 356)
        if not accepted:
            self.log("skip_cancelled", "按钮变化或出现和牌")
        return accepted

    def win(self, target):
        def verify(frame):
            if not self.on_table(frame) or v.exchange(frame):
                return False
            fresh = buttons(frame, include_pon=True).get("win")
            return fresh is not None and all(abs(x-y) <= 6 for x, y in zip(fresh, target))

        if self.w.click(*target, verify=verify):
            self.last_special = now()
            self.log("win", target, self.turn is not None)
        self.w.move(792, 356)

    def click_discard(self, xs, pick):
        if self.tactics:
            hand = self.tactics.hand
        else:
            choices = discard_priority._readout(self.discard_plan, xs)
            hand = choices.hand if choices else ()
        if len(hand) != len(xs) or pick not in xs or hand[xs.index(pick)] == "?":
            self.log("discard_cancelled", "未读清目标牌")
            self.pick = None
            return False
        plan = Discard(tuple(xs), tuple(hand), pick, bool(self.declared))
        started = now()
        checked = None

        def verify(frame):
            nonlocal checked
            checked = now()
            return self.on_table(frame) and plan.matches(frame)

        if not self.w.click(pick, 502, discard=True, verify=verify):
            self.w.move(792, 356)
            self.log("discard_cancelled", "目标牌或回合变化")
            if self.clicked is None and not self.declared:
                self.pick = self.discard_plan = self.retry_plan = None
                if self.tactics:
                    self.tactics.reset_turn()
            return False
        self.clicked = now()
        self.pending_discard = plan
        self.log("timing_ms", {
            "capture": round(self.grab * 1000, 1),
            "turn_to_move": round((started - self.turn) * 1000, 1) if self.turn is not None else None,
            "move_and_capture": round((checked - started) * 1000, 1) if checked else None,
            "verify_and_click": round((self.clicked - checked) * 1000, 1) if checked else None,
            "urgent": self.urgent,
        })
        self.clear_forecast()
        self.w.move(792, 356)
        return True

    def finish_turn(self, frame=None, *, verified=None):
        if self.tactics:
            self.tactics.end_call_turn()
        pending = self.pending_discard
        if self.declared and self.clicked is None:
            self.log("unconfirmed", "立直选择未确认")
        if pending and (verified if verified is not None else pending.confirmed(frame)):
            if self.tactics:
                self.tactics.record(pending.tile)
            else:
                self.discarded, self.forecast = discard_priority.after_discard(
                    self.discard_plan, pending.xs, pending.pick, self.discarded, folder=self.folder
                )
            if pending.riichi:
                self.riichi_active = True
            self.log("discard_confirmed", pending.tile)
            self.log("cleared", round(self.clicked - self.first, 3), True)
        elif pending:
            self.log("unconfirmed", "未核实出牌后的余牌，不计入本地舍牌")
        self.reset()

    def original_pick(self, frame, xs, bright=None):
        self.discard_plan = discard_priority.clearer_plan(self.discard_plan, self.retry_plan, xs)
        result = discard_priority._readout(self.discard_plan, xs)
        if result is not None:
            known = [x for x, tile in zip(xs, result.hand)
                     if tile != "?" and (bright is None or x in bright)]
            if known:
                eligible = discard_priority.candidates(
                    self.discard_plan, xs, bright=known if len(known) != len(xs) else None
                )
                return random.choice(eligible)
        # 在后台读牌期间等待下一帧。如布局变化、读取失败或所有候选未知，重新取样。
        job = self.discard_plan[1] if self.discard_plan else None
        if job is None or job.done():
            self.discard_plan = discard_priority.prepare(
                frame, xs, self.discarded, self.forecast, folder=self.folder
            )
            self.retry_plan = None
        return None

    def pick_random(self, a, xs):
        early = _EARLIEST_CLICK - (now() - self.first)
        if early > 0 and not self.urgent:
            sleep(early)
        if self.tactics:
            return self.tactics.choose(self, xs)
        return self.original_pick(a, xs)

    def declare(self, a, t, opts):
        if self.riichi_choice is not None and v.action_ok(a) and (not self.riichi_confirmed):
            self.act(618, 414)
            self.riichi_confirmed = True
            self.log("riichi_ok", "", True)
            return
        if t - self.last_special < 0.15:
            return
        if "riichi" in opts and t - self.last_special > 0.48 and (self.special_tries < 3):
            self.act(*opts["riichi"])
            self.special_tries += 1
            self.last_special = now()
            return
        choices = bright_tiles(a, self.declared)
        if not choices or self.riichi_attempts >= 3 or self.riichi_confirmed:
            return
        if self.clicked is not None and t - self.clicked < 0.39:
            return
        if self.riichi_choice not in choices:
            if self.tactics:
                self.riichi_choice = self.tactics.choose(self, self.declared, choices)
            else:
                self.riichi_choice = self.original_pick(a, self.declared, choices)
                if self.riichi_choice is None:
                    return
            self.clear_forecast()
        self.snapshot(a, "riichi_choice")
        if not self.click_discard(self.declared, self.riichi_choice):
            return
        self.riichi_attempts += 1
        self.log("riichi_discard", (self.riichi_choice, choices), True)

    def step(self, a, t, prev):
        if self.seen:
            if v.final_ok(a):
                if t - self.settled_at > 1.1:
                    if self.finished_clicks >= 5:
                        raise Halt("终局确认无响应")
                    self.snapshot(a, "finish")
                    self.act(833, 496)
                    self.finished = True
                    self.playing = False
                    self.clear_forecast(new_round=True)
                    self.finished_clicks += 1
                    self.settled_at = t
                    self.log("final_ok")
                return
            if self.finished:
                return
            target = v.round_ok(a)
            if target and t - self.settled_at > 0.9:
                self.snapshot(a, "round_end")
                self.act(*target)
                self.log("round_ok", target)
                self.playing = False
                self.finish_turn()
                self.clear_forecast(new_round=True)
                self.riichi_active = self.exchange_active = self.exchange_submitted = False
                self.round_closed = True
                self.timer_retry_at = 0
                self.settled_at = t
                return
        if not self.on_table(a):
            return
        if not self.seen:
            if not self.verify_table(a):
                return
            self.seen = True
            self.log("table")
        if v.exchange(a):
            self.begin_exchange(t)
            if v.exchange_waiting(a):
                self.exchange_submitted = True
            elif not self.exchange_submitted:
                self.read_clock(a, t, "exchange")
                self.swap(a, t)
            return
        if not self.playing:
            self.switch_count = 0
            self.missing_switches = None
            return
        own = v.own(a)
        if own:
            self.read_clock(a, t, "discard")
        elif self.timer.phase != "call":
            self.read_clock(a, t, None)
        if t >= self.frozen_until:
            self.exchange_active = False
        status = v.switches(a)
        desired = (True, True, self.level not in CALL_LEVELS)
        missing = [i for i, (on, wanted) in enumerate(zip(status, desired)) if on != wanted]
        if not missing and (not self.switched):
            self.switched = True
            self.log("switches_ok", status)
        if missing and None not in status and (t - self.last_switch > 0.65):
            self.switched = False
            if self.missing_switches is not None and len(missing) < self.missing_switches:
                self.switch_count = 0
            self.missing_switches = len(missing)
            self.switch_count += 1
            if self.switch_count > 4:
                raise Halt("开关状态未更新")
            self.last_switch = now()
            for i in missing:
                self.w.click(19, (284, 315, 345)[i])
            self.w.move(792, 356)
            self.log("toggles", status)
            self.snapshot(a, "switch")
            return
        if not missing:
            self.switch_count = 0
            self.missing_switches = None
        if t < self.frozen_until:
            return
        if self.tactics:
            self.tactics.refresh(self, t)
            if (
                self.level in CALL_LEVELS
                and self.tactics.position
                and "self" in self.tactics.position.retired
            ):
                return
        if not own:
            self.gone += 1
            if self.gone >= 2 and self.tactics and self.turn is None:
                self.tactics.end_call_turn()
            if self.turn is not None and self.gone >= 2:
                pending = self.pending_discard
                verified = pending is not None and pending.confirmed(a)
                if pending and not verified and self.verify_since is None:
                    self.verify_since = t
                # 仅复用后续自然帧，不阻塞和牌、鸣牌或下一巡。
                if (not pending or verified or self.gone >= 4 or t - self.verify_since >= .65
                        or buttons(a, include_pon=True)):
                    self.finish_turn(a, verified=verified)
            if self.tactics:
                self.tactics.response(self, a, t, status)
            elif not layout(a) and t - self.last_skip > 0.75 and (not status[2]):
                opts = buttons(a)
                if "skip" in opts and "win" not in opts:
                    if self.skip(opts["skip"], right=True):
                        self.last_skip = now()
                        self.log("skip")
            return
        if self.verify_since is not None:
            self.finish_turn()
            self.read_clock(a, t, "discard")
        self.gone = 0
        xs = self.tactics.layout(a) if self.tactics else layout(a)
        opts = buttons(a, include_pon=True) if self.level in CALL_LEVELS else buttons(a)
        if "win" in opts:
            if t - self.last_special >= .3:
                self.win(opts["win"])
            return
        if "uncertain" in opts:
            self.ordinary_layout = None
            return
        if (not xs and self.tactics and self.tactics.pending_call
                and self.tactics.pending_call.kind == "kan"):
            recover_special(self, a, t, "kan", opts)
            return
        if self.tactics and self.tactics.kan:
            if self.tactics.commit_kan(a, xs):
                self.reset()
            else:
                if recover_special(self, a, t, "kan", opts) or "kan" not in opts:
                    return
        elif self.kan_size:
            if len(xs) == self.kan_size - 3:
                self.reset()
            else:
                if recover_special(self, a, t, "kan", opts) or "kan" not in opts:
                    return
        if not (xs or self.declared):
            return
        if self.turn is None:
            self.turn = t
            self.first = prev
            self.snapshot(a, "draw")
        if self.declared:
            if recover_special(self, a, t, "riichi", opts):
                return
            self.declare(a, t, opts)
            return
        if t - self.last_special < 0.6:
            return
        if self.tactics and not self.clicked:
            if self.tactics.prepare(self, a, t, xs, opts):
                return
        if not self.clicked:
            for key in ("kan", "riichi"):
                if key in opts:
                    if self.special_tries >= 3:
                        return
                    if key == "riichi" and not self.tactics and self.discard_plan is None:
                        self.discard_plan = discard_priority.prepare(
                            a, xs, self.discarded, self.forecast, folder=self.folder
                        )
                    elif key == "kan":
                        self.clear_forecast()
                    self.snapshot(a, key)
                    self.act(*opts[key])
                    self.special_tries += 1
                    if key in ("kan", "riichi") and self.special_started is None:
                        self.special_started = t
                    self.last_special = now()
                    self.log(key, opts[key], True)
                    if key == "riichi":
                        self.declared = xs
                    if key == "kan":
                        self.kan_size = len(xs)
                    return
        if self.riichi_active:
            if self.tactics or t - self.turn < (.5 if self.urgent else .9):
                return
            self.riichi_active = False
            self.log("riichi_recheck", "未自动摸切，重新核实手牌")
        if self.tactics:
            if not self.tactics.matches(xs):
                return
        elif self.discard_plan is None and (not self.attempts):
            self.discard_plan = discard_priority.prepare(
                a, xs, self.discarded, self.forecast, folder=self.folder
            )
        elif (
            not self.attempts
            and self.retry_plan is None
            and (t - self.turn >= 0.12)
            and (now() - self.first < _DISCARD_BUDGET)
            and discard_priority.needs_retry(self.discard_plan, xs)
        ):
            self.retry_plan = discard_priority.prepare(
                a, xs, self.discarded, self.forecast, retry_of=self.discard_plan, folder=self.folder
            )
        if "skip" in opts and (not self.clicked) and (self.prompt_misses < 2):
            self.snapshot(a, "unknown_button")
            self.prompt_misses += 1
            return
        if self.clicked is not None and (t - self.clicked < 0.32 or self.attempts >= 4):
            return
        if not self.urgent and t - self.turn < 0.28 and now() - self.first < _DISCARD_BUDGET:
            return
        if self.attempts and self.pick not in xs:
            return
        if self.pick not in xs:
            self.pick = self.pick_random(a, xs)
            if self.pick is None:
                return
        if not self.click_discard(xs, self.pick):
            return
        self.attempts += 1
        self.log("discard" if self.attempts == 1 else "retry", (len(xs), self.pick), True)
        self.snapshot(a, "discard")

    def play(self):
        from river_log import Observer

        observer = Observer(self.folder, self.emit)
        observer.connect(self.tactics)
        try:
            return self._play(observer)
        finally:
            observer.close()

    def _play(self, observer):
        start = now()
        last_table = start
        while now() - start < 1200:
            if (self.folder / "stop").exists():
                raise Halt("收到本地停止指令")
            t = now()
            a = self.w.frame()
            self.grab = now() - t
            if self.finished and (room.private(a) or room.lobby(a)):
                self.log("returned")
                return
            if v.table(a):
                last_table = t
            if t - last_table > 65:
                self.snapshot(a, "unknown")
                raise Halt("持续未识别到指定牌桌")
            self.step(a, t, self.prev)
            if self.playing and last_table == t and t >= self.frozen_until:
                observer.offer(a, self.index, t - self.zero)
            if t - self.shot_at > 0.95:
                self.snapshot(a)
            self.prev = t
            sleep(0.055)
        raise Halt("本局运行超时")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--play", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--level", choices=LEVELS, default=ORIGINAL)
    args = parser.parse_args()
    w = Window()
    warmup()
    until = now() + 25
    while not w.focused() and now() < until:
        sleep(0.2)
    if not args.play:
        a = w.frame()
        print("房间已就绪", room.private(a) and room.ready(a))
        return
    for _ in range(args.games):
        game = Session(w, args.record, level=args.level)
        room.begin(w)
        game.play()
        sleep(1)


if __name__ == "__main__":
    try:
        main()
    except Halt as e:
        print("停止运行", e)
        raise SystemExit(1)
