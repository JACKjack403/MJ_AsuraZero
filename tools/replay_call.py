"""只读固定客户端录像，回放碰发财、悬停南和北、打北后的余牌。"""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from unittest.mock import Mock, patch

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from buttons import buttons
from calls_ai import Call
from countdown import Reading, read
from series import Match
from strategy import SOUL
from table_identity import TableIdentity
from turn_guard import Discard
import vision
from web_window import allowed
from window import normalize_client


BEFORE = tuple("7m 8m 1p 2p 3p 4s 6s 7s 2z 4z 6z 6z 7z".split())
REST = tuple(tile for tile in BEFORE if tile != "6z")
END = tuple(tile for tile in REST if tile != "4z")


def extract(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if ((cap.get(3), cap.get(4), cap.get(7)) != (2560, 1510, 13810)
                or abs(cap.get(5)-60) > .01):
            raise ValueError("需要 tools/client_replay.py 使用的同一份友人场录像")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 8295)
        frames = {}
        identity = TableIdentity()
        for i in range(8295, 8501):
            ok, raw = cap.read()
            assert ok and int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == i+1
            frame = normalize_client(raw)
            assert vision.controls(frame) and vision.match_name(frame), i
            labels = identity.read(frame)
            if i in range(8394, 8440):
                assert labels == REST, (i, labels)
            if i in (8295, 8338, 8346, 8354, 8362, 8370, 8378, 8386, 8394, 8400,
                     8420, 8435, 8440, 8461, 8477, 8490):
                frames[i] = frame
        assert "pon" in buttons(frames[8295], include_pon=True)
        assert identity.read(frames[8295]) == BEFORE
        assert identity.read(frames[8477]) == END
        assert read(frames[8370]) == Reading(5, 20)
        assert read(frames[8400]) == Reading(4, 20)
        return frames
    finally:
        cap.release()


# 复现一次鸣牌及后续舍牌的画面顺序。用录制帧应答复核请求，不向真实窗口发送操作。
def replay(frames, recorded):
    with TemporaryDirectory() as tmp, patch("main.OUT", Path(tmp)):
        w = Mock(web_mode=True, random_mouse=False)
        s = Match(w, False, Mock(), SOUL)
        s.seen = s.playing = s.switched = True
        s.index = 1
        s.first_board = s.zero
        s.identity.remember(frames[8295])
        # 录像已发生的碰牌作为起点。保留实际决策和跟随录像两条独立验证路径。
        s.tactics.pending_call = Call("pon", ("6z",)*3, REST, (32,))
        s.tactics.call_sent_at = s.zero

        def at(i):
            due = s.zero + (i-8330)/60
            sleep(max(0, due - perf_counter()))
            return due

        if recorded:
            s.pick_random = lambda a, xs: xs[REST.index("4z")]

        def check(x, y, *, verify, discard):
            # 录像中鼠标先移到北，再移到南。只允许在对应的悬停帧通过。
            index = min(range(len(REST)), key=lambda j: abs(s.tactics.xs[j]-x))
            assert abs(s.tactics.xs[index]-x) <= 3
            target = REST[index]
            assert target in ("2z", "4z"), target
            correct, wrong = (8420, 8400) if target == "2z" else (8400, 8420)
            assert not allowed(s, frames[wrong], (x, y), discard=discard, verify=verify)
            at(correct)
            return allowed(s, frames[correct], (x, y), discard=discard, verify=verify)

        w.click.side_effect = check
        # 已核验玩法后，模拟标题识别持续失败，保留原始画面供其余识别使用。
        with patch("vision.match_name", return_value=False):
            for i in (8338, 8346, 8354, 8362, 8370, 8378, 8386, 8394):
                t = at(i)
                s.advance(frames[i], t, t-.13)
            assert s.tactics.after_pon == 11 and s.tactics.hand == REST
            w.click.assert_called_once()
            plan = s.sent_discard
            assert isinstance(plan, Discard) and not s.wait_hint
            print("recorded" if recorded else "policy", plan.tile, "verified hover")
            assert plan.confirmed(frames[8477]) == (plan.tile == "4z")
            if recorded:
                s.advance(frames[8477], at(8477), s.zero + 131/60)
                assert s.tactics.river == ["4z"] and not s.sent_discard and not s.wait_hint
                w.click.assert_called_once()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    cv2.setNumThreads(1)
    frames = extract(parser.parse_args().video)
    replay(frames, False)
    replay(frames, True)
    print("206 frames checked. No system input.")
