"""顺序核验整段友人场录屏。跟随录屏中的选择，不运行策略或发送输入。

帧号从零开始。标注来自两小局录屏中的摸牌、碰吃后连牌、实际舍牌和按钮。
仅适用于 tools/client_replay.py 的原片。画面不保存，任何未通过的检查返回非零。
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import os
from pathlib import Path
import sys

os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from buttons import buttons, safe_to_skip
import frame_reuse
import play_read
from table_identity import TableIdentity
from tools.client_replay import EXCHANGE
from turn_guard import Discard
import vision
from window import normalize_client


# 每巡观察区间、录像中打出的牌和出牌前整手（含摸牌）。同名牌选最右一张。
# 首局第 4500 帧附近先进入立直界面再返回跳过。末三巡为游戏自动摸切。
# 第二局两次鸣牌后为连牌，加杠后为独立摸牌。
TURNS = (
    (1280, 1550, "2z", "2m6m7m7m4p5p4s7s8s9s1z2z6z1p"),
    (1560, 1850, "1p", "2m6m7m7m1p4p5p4s7s8s9s1z6z5s"),
    (1880, 2030, "2m", "2m6m7m7m4p5p4s5s7s8s9s1z6z3m"),
    (2310, 2550, "3z", "3m6m7m7m4p5p4s5s7s8s9s1z6z3z"),
    (2570, 2990, "6z", "3m6m7m7m4p5p4s5s7s8s9s1z6z3p"),
    (3000, 3250, "3z", "3m6m7m7m3p4p5p4s5s7s8s9s1z3z"),
    (3260, 3660, "1z", "3m6m7m7m3p4p5p4s5s7s8s9s1z2z"),
    (3740, 3980, "2z", "3m6m7m7m3p4p5p4s5s7s8s9s2z7p"),
    (4050, 4420, "7p", "3m6m7m7m3p4p5p7p4s5s7s8s9s6s"),
    (4490, 4970, "1m", "3m6m7m7m3p4p5p4s5s6s7s8s9s1m"),
    (5030, 5390, "3m", "3m6m7m7m3p4p5p4s5s6s7s8s9s8s"),
    (5400, 5680, "2p", "6m7m7m3p4p5p4s5s6s7s8s8s9s2p"),
    (5690, 5940, "2z", "6m7m7m3p4p5p4s5s6s7s8s8s9s2z"),
    (5950, 6210, "9m", "6m7m7m3p4p5p4s5s6s7s8s8s9s9m"),
    (6220, 6590, "8s", "6m7m7m3p4p5p4s5s6s7s8s8s9s7m"),
    (6600, 6850, "4s", "6m7m7m7m3p4p5p4s5s6s7s8s9s4s"),
    (6860, 7110, "1m", "6m7m7m7m3p4p5p4s5s6s7s8s9s1m"),
    (7120, 7250, "9p", "6m7m7m7m3p4p5p4s5s6s7s8s9s9p"),
    (8340, 8640, "4z", "7m8m1p2p3p4s6s7s2z4z7z"),
    (8650, 8920, "2z", "7m8m1p2p3p4s6s7s2z7z4s"),
    (9030, 9220, "7z", "7m8m1p2p3p4s4s6s7s7z4s"),
    (9450, 9720, "4s", "7m8m1p2p3p4s4s4s"),
    (9730, 10000, "2p", "7m8m1p2p3p4s4s2p"),
    (10010, 10270, "2p", "7m8m1p2p3p4s4s2p"),
    (10280, 10590, "5s", "7m8m1p2p3p4s4s5s"),
    (10600, 10920, "2z", "7m8m1p2p3p4s4s2z"),
    (10930, 11190, "4z", "7m8m1p2p3p4s4s4z"),
    (11200, 11340, "5m", "7m8m1p2p3p4s4s5m"),
)

# 录屏逐帧核对的末牌首次离开画面帧。七次灯暗时原手牌仍在，包括吃后的连牌。
# 指针光效下末张可能读成 ?，仅靠与识别器自身的牌名比较会漏掉错误确认。
FIRST_GONE = {4490: 4760, 5400: 5472, 5950: 6006, 9450: 9504,
              9730: 9796, 10280: 10340, 11200: 11253}

# 按钮出现和消失的动画允许暂时未知。不能读成另一动作，和牌不能触发跳过。
PROMPTS = (
    (2040, 2120, "pon"), (2230, 2310, "chi"), (3670, 3740, "chi"),
    (3990, 4050, "chi"), (4430, 4485, "chi"), (4490, 4520, "riichi"),
    (4621, 4770, "riichi"), (4970, 5030, "chi"), (6220, 6260, "riichi"),
    (8280, 8335, "pon"), (8920, 8980, "kan"), (9220, 9440, "chi"),
    (11340, 11400, "win"),
)


@dataclass
class Turn:
    start: int
    end: int
    tile: str
    labels: str
    plan: Discard | None = None
    first: int | None = None
    verified: int | None = None
    confirmed: int | None = None
    premature: int | None = None
    last_conflict: tuple | None = None
    repeated: tuple | None = None
    conflicts: int = 0

    @property
    def auto(self):
        return self.start in (6600, 6860, 7120)

    def check_labels(self, i, hand):
        # 全巡核验，首个正确读数之后的矛盾也要记录。理牌时允许张数暂时不完整。
        # 只有余牌确认后才核对较短的手牌，避免把摸牌前的画面当作余牌。
        if not hand:
            return
        if 2 * len(hand) == len(self.labels):
            if "".join(hand) == self.labels:
                return
        elif self.confirmed is not None and len(hand) == len(self.plan.hand) - 1:
            if Counter(hand) == Counter(self.plan.hand) - Counter([self.tile]):
                return
        else:
            return
        self.conflicts += 1
        if self.last_conflict == (i-1, hand) and not self.repeated:
            self.repeated = i-1, "".join(hand)
        self.last_conflict = i, hand

    def observe(self, i, frame, hand, opts):
        self.check_labels(i, hand)
        if self.confirmed is not None:
            if hand == self.plan.hand and self.premature is None:
                self.premature = self.confirmed
            return
        if self.plan is None:
            if not vision.own(frame) or "".join(hand) != self.labels:
                return
            _, xs = play_read.drawn_layout(frame, packed=(len(hand),))
            if len(xs) != len(hand):
                return
            pos = max(j for j, name in enumerate(hand) if name == self.tile)
            self.plan = Discard(tuple(xs), hand, xs[pos], riichi=self.start == 6220)
            self.first = i
            return

        if vision.own(frame):
            if not self.auto and self.verified is None and self.plan.matches(frame):
                self.verified = i
        elif self.plan.confirmed(frame):
            if i < FIRST_GONE.get(self.start, 0) or hand == self.plan.hand or opts:
                if self.premature is None:
                    self.premature = i
            else:
                self.confirmed = i

    def error(self):
        if self.premature is not None:
            return f"原手牌或操作提示仍在，第 {self.premature} 帧过早确认"
        if self.repeated:
            return f"连续读出与标注冲突的手牌 {self.repeated}"
        if self.first is None:
            return "未读全出牌前手牌"
        if self.confirmed is None:
            return "未确认实际余牌"
        if self.verified is None and not self.auto and self.start != 4490:
            return "未通过录像目标复核"


def frames(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [
        cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE,
        cv2.CAP_PROP_N_THREADS, 3,
    ])
    try:
        if (not cap.isOpened() or (cap.get(3), cap.get(4), cap.get(7)) != (2560, 1510, 13810)
                or abs(cap.get(5) - 60) > .01):
            raise ValueError("需要 tools/client_replay.py 使用的同一份友人场录像")
        for i in range(13810):
            ok, raw = cap.read()
            if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != i + 1:
                raise ValueError(f"第 {i} 帧解码中断")
            frame = normalize_client(raw)
            # 与主循环相同，每次取图的同帧复用在下一帧解码前结束。
            with frame_reuse.captured(frame), frame_reuse.step(frame) as image:
                yield i, image
        if cap.read()[0]:
            raise ValueError("录像长度超过标注范围")
    finally:
        cap.release()


# 按录像顺序推进识别状态，沿用录像中的实际操作。这个流程不评判当时选择哪张牌更优。
def replay(path):
    turns = [Turn(*row) for row in TURNS]
    identity = TableIdentity()
    seen = Counter()
    errors = []
    previous = None
    repeated = set()
    for i, frame in frames(path):
        if i % 1000 == 0:
            print(f"frame {i}/13810", flush=True)
        if i in EXCHANGE and (not vision.exchange(frame)
                              or vision.exchange_count(frame) != EXCHANGE[i]):
            errors.append((i, "换牌计数"))
        if vision.round_ok(frame):
            seen["round"] += 1
            if not 7250 <= i < 7640:
                errors.append((i, "意外的流局确认"))
        if not vision.controls(frame) or not vision.match_name(frame):
            continue

        opts = buttons(frame, include_pon=True)
        if opts:
            prompt = next((p for p in PROMPTS if p[0] <= i <= p[1]), None)
            actions = set(opts) - {"skip", "uncertain"}
            if not actions:
                seen["uncertain" if "uncertain" in opts else "skip_only"] += 1
            elif not prompt or actions != {prompt[2]}:
                errors.append((i, "意外的动作", sorted(actions)))
            elif set(opts) == {"skip", prompt[2]}:
                seen[prompt] += 1
                # 与按下前复核使用同样的位置容差，不能由两个分散的单帧凑数。
                if (previous and previous[:2] == (i-1, prompt)
                        and all(abs(x-y) <= 6 for name, point in opts.items()
                                for x, y in zip(point, previous[2][name]))):
                    repeated.add(prompt)
                previous = i, prompt, opts
            if safe_to_skip(opts) and (not prompt or prompt[2] == "win" or "uncertain" in opts):
                errors.append((i, "误准跳过"))

        hand = identity.read(frame)
        if hand:
            seen["hand"] += 1
        for turn in turns:
            if turn.start <= i <= turn.end:
                turn.observe(i, frame, hand, opts)
                break

    if not seen["round"]:
        errors.append((7320, "未识别流局确认"))
    for prompt in PROMPTS:
        print(prompt[0], prompt[2], "complete frames", seen[prompt])
        if prompt not in repeated:
            errors.append((prompt[0], "提示未能复读", prompt[2]))
    for turn in turns:
        source = "auto" if turn.auto else "cancel riichi" if turn.start == 4490 else turn.verified
        print(turn.start, turn.tile, "read", turn.first, "verified", source,
              "confirmed", turn.confirmed, "conflicts", turn.conflicts)
        if turn.error():
            errors.append((turn.start, turn.error()))
    print(f"13810 frames, hand on {seen['hand']}, {seen['skip_only']} skip only, "
          f"{seen['uncertain']} uncertain, {len(repeated)}/{len(PROMPTS)} prompts, "
          f"{sum(t.confirmed is not None and t.premature is None for t in turns)}/{len(turns)} "
          "recorded discards confirmed without premature acknowledgement")
    if errors:
        raise SystemExit(f"{len(errors)} 处异常，前 20 处为 {errors[:20]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    cv2.setNumThreads(1)
    replay(parser.parse_args().video)
