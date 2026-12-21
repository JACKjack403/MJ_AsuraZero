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
from buttons import buttons, warmup
import discard_priority
from strategy import LEVELS, ORIGINAL, EXPERT
from tactics import Tactics

_DISCARD_BUDGET = 3.5
_EARLIEST_CLICK = 0.6799999999999999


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
        if self.tactics:
            self.tactics.reset_turn()
        self.turn = None
        self.first = None
        self.clicked = None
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

    def confirm(self):
        self.act(618, 414)
        self.log("confirm", round(now() - self.last_exchange, 3))
        self.last_confirm = now()
        self.playing = True
        self.frozen_until = now() + 1.3

    def swap(self, a, t):
        if v.selected(a):
            if t - self.last_confirm > 0.65:
                self.confirm()
            return
        if t - self.select_at < 0.36:
            return
        tags = v.recommended(a)
        if tags and (not self.tags or t - self.last_exchange > 12):
            self.playing = False
            self.riichi_active = False
            self.clear_forecast(new_round=True)
            self.reset()
            self.index += 1
            self.tags = tags
            if self.tactics:
                self.tags = self.tactics.swap(a, tags)
            self.selection_tries = 0
            self.last_exchange = t
            self.snapshot(a, "exchange")
            sleep(0.25)
        if not self.tags:
            return
        if self.tactics and self.tactics.custom_swap:
            # 选中后牌会上移。只重试仍在原位置且牌面未变的牌。
            pending = self.tactics.pending(a, self.tags)
        else:
            pending = [x for x in self.tags if v.tagged(a, x)]
        if not pending or self.selection_tries >= 3:
            return
        self.selection_tries += 1
        for x in pending:
            self.w.click(x, 503)
        self.w.move(792, 356)
        self.select_at = now()
        self.log("select", pending)
        b = self.w.frame()
        self.snapshot(b, "selected")
        if self.on_table(b) and v.selected(b):
            self.confirm()

    def on_table(self, a):
        return v.table(a)

    def verify_table(self, a):
        return v.all_cpu(a)

    def log(self, name, info="", action=False):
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

    def finish_turn(self):
        if self.tactics:
            self.tactics.after_pon = 0
        if self.riichi_choice is not None:
            self.riichi_active = True
        if self.declared and self.clicked is None:
            self.log("unconfirmed", "立直选择未确认")
        if self.clicked is not None:
            self.log("cleared", round(self.clicked - self.first, 3), True)
        self.reset()

    def pick_random(self, a, xs):
        early = _EARLIEST_CLICK - (now() - self.first)
        if early > 0:
            sleep(early)
        if self.tactics:
            return self.tactics.choose(self, xs)
        use_shape = now() - self.first < _DISCARD_BUDGET
        self.discard_plan = discard_priority.clearer_plan(self.discard_plan, self.retry_plan, xs)
        return random.choice(
            discard_priority.candidates(self.discard_plan, xs, allow_strategy=use_shape)
        )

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
                self.discard_plan = discard_priority.clearer_plan(
                    self.discard_plan, self.retry_plan, self.declared
                )
                eligible = discard_priority.candidates(
                    self.discard_plan,
                    self.declared,
                    bright=choices,
                    allow_strategy=now() - self.first < _DISCARD_BUDGET,
                )
                self.riichi_choice = random.choice(eligible)
            self.clear_forecast()
        self.snapshot(a, "riichi_choice")
        self.w.click(self.riichi_choice, 502, discard=True)
        if self.tactics and not self.riichi_attempts:
            self.tactics.record(self.declared, self.riichi_choice)
        self.w.move(792, 356)
        self.riichi_attempts += 1
        self.clicked = now()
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
            if not v.exchange_waiting(a):
                self.swap(a, t)
            return
        if not self.playing:
            self.switch_count = 0
            self.missing_switches = None
            return
        status = v.switches(a)
        desired = (True, True, self.level != EXPERT)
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
                self.level == EXPERT
                and self.tactics.position
                and "self" in self.tactics.position.retired
            ):
                return
        own = v.own(a)
        if not own:
            self.gone += 1
            if self.turn is not None and self.gone >= 2:
                self.finish_turn()
            if self.tactics:
                self.tactics.response(self, a, t, status)
            elif not layout(a) and t - self.last_skip > 0.75 and (not status[2]):
                opts = buttons(a)
                if "skip" in opts and "win" not in opts:
                    self.w.click(*opts["skip"], right=True)
                    self.last_skip = now()
                    self.log("skip")
            return
        self.gone = 0
        xs = self.tactics.layout(a) if self.tactics else layout(a)
        if self.tactics and self.tactics.kan:
            if self.tactics.commit_kan(a, xs):
                self.reset()
            elif t - self.last_special < 0.55 or "kan" not in buttons(
                a, include_pon=self.level == EXPERT
            ):
                return
        elif self.kan_size:
            if len(xs) == self.kan_size - 3:
                self.reset()
            elif t - self.last_special < 0.55 or "kan" not in buttons(a):
                return
        if not (xs or self.declared):
            return
        if self.turn is None:
            self.turn = t
            self.first = prev
            self.snapshot(a, "draw")
        opts = buttons(a, include_pon=True) if self.level == EXPERT else buttons(a)
        if self.declared:
            self.declare(a, t, opts)
            return
        if t - self.last_special < 0.6:
            return
        if self.tactics and not self.clicked:
            if self.tactics.prepare(self, a, t, xs, opts):
                return
        if not self.clicked:
            for key in ("win", "kan", "riichi"):
                if key in opts:
                    if self.special_tries >= 3:
                        return
                    if key == "riichi" and not self.tactics and self.discard_plan is None:
                        self.discard_plan = discard_priority.prepare(
                            a, xs, self.discarded, self.forecast
                        )
                    elif key in ("kan", "win"):
                        self.clear_forecast()
                    self.snapshot(a, key)
                    self.act(*opts[key])
                    self.special_tries += 1
                    self.last_special = now()
                    self.log(key, opts[key], True)
                    if key == "riichi":
                        self.declared = xs
                    if key == "kan":
                        self.kan_size = len(xs)
                    return
        if self.riichi_active:
            return
        if self.tactics:
            if not self.tactics.matches(xs):
                return
        elif self.discard_plan is None and (not self.attempts):
            self.discard_plan = discard_priority.prepare(a, xs, self.discarded, self.forecast)
        elif (
            not self.attempts
            and self.retry_plan is None
            and (t - self.turn >= 0.12)
            and (now() - self.first < _DISCARD_BUDGET)
            and discard_priority.needs_retry(self.discard_plan, xs)
        ):
            self.retry_plan = discard_priority.prepare(
                a, xs, self.discarded, self.forecast, retry_of=self.discard_plan
            )
        if "skip" in opts and (not self.clicked) and (self.prompt_misses < 2):
            self.snapshot(a, "unknown_button")
            self.prompt_misses += 1
            return
        if self.clicked is not None and (t - self.clicked < 0.32 or self.attempts >= 4):
            return
        if t - self.turn < 0.39 and now() - self.first < _DISCARD_BUDGET:
            return
        if self.attempts and self.pick not in xs:
            return
        if self.pick not in xs:
            self.pick = self.pick_random(a, xs)
        self.w.click(self.pick, 502, discard=True)
        if not self.attempts:
            self.clear_forecast()
            if self.tactics:
                self.tactics.record(xs, self.pick)
            else:
                (self.discarded, self.forecast) = discard_priority.after_discard(
                    self.discard_plan, xs, self.pick, self.discarded
                )
        self.w.move(792, 356)
        self.clicked = now()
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
