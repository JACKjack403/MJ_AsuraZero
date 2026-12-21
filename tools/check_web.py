"""仅在本地模拟牌桌上运行三档策略。离线 Chrome，页面只包含生成的像素。"""

import base64
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Timer
from types import SimpleNamespace
from unittest.mock import patch

os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

import runner
import vision
from strategy import EXPERT, LEVELS
from web_session import VIEW, light_worker
from web_window import HEIGHT, TOP
from window import SIZE, load


def stamp(frame, key, x, y):
    img = load(ROOT / "samples" / (key + ".png"))
    h, w = img.shape[:2]
    frame[y : y + h, x : x + w] = img


def screen(frame):
    view = np.zeros((VIEW[1], VIEW[0], 3), np.uint8)
    view[TOP : TOP + HEIGHT] = cv2.resize(frame, (VIEW[0], HEIGHT))
    return base64.b64encode(cv2.imencode(".png", view)[1]).decode("ascii")


def scene(level):
    table = np.full((SIZE[1], SIZE[0], 3), (60, 100, 30), np.uint8)
    stamp(table, "table", 17, 92)
    stamp(table, "toggle", 7, 271)
    table[263:273, 439:478] = (10, 230, 244)
    for y in [315] if level == EXPERT else [315, 345]:
        table[y - 5 : y + 6, 12:26] = table[279:290, 12:26]
    hand = ["1m", "2m", "3m", "4m", "5m", "7m", "7m", "1p", "2p", "3p", "6s", "7s", "9s", "9s"]
    for x, name in zip(vision.SLOTS, hand):
        stamp(table, "tiles/" + name, x - 22, 469)
        table[467:469, x - 20 : x + 20] = 170
        table[469:540, x - 22] = 60
    finish = np.zeros_like(table)
    stamp(finish, "view_record", 840, 76)
    return f"""<!doctype html><style>body{{margin:0}}</style>
    <img id="table" src="data:image/png;base64,{screen(table)}">
    <script>
    window.moves=0; window.actions=[];
    document.onmousemove=()=>moves++;
    document.onclick=e=>{{
      actions.push([e.clientX,e.clientY]);
      if(e.clientY>=615 && e.clientY<=660)
        document.getElementById('table').src="data:image/png;base64,{screen(finish)}";
    }};
    </script>"""


def exercise(page, level):
    page.set_content(scene(level))

    def check():
        if page.url != "about:blank":
            raise RuntimeError("只允许本地空白页")

    web = SimpleNamespace(page=page, check=check)
    stop = Event()
    trace = []
    timer = Timer(12, stop.set)
    timer.start()
    try:
        runner.run(1, False, stop, lambda k, v: trace.append((k, v)), web=web, level=level)
    finally:
        timer.cancel()
    moves, actions = page.evaluate("[moves, actions]")
    print(level, "网页移动", moves, "模拟出牌", actions, flush=True)
    if (
        len(actions) != 1
        or moves < 4
        or ("completed", 1) not in trace
        or min(abs(actions[0][0] - x * VIEW[0] / SIZE[0]) for x in vision.SLOTS) > 12
    ):
        raise RuntimeError(str(trace))


def main():
    with sync_playwright() as pw, TemporaryDirectory() as tmp, light_worker():
        browser = pw.chromium.launch(channel="chrome", headless=True, chromium_sandbox=True)
        try:
            page = browser.new_page(viewport={"width": VIEW[0], "height": VIEW[1]}, offline=True)
            with patch("main.OUT", Path(tmp)), patch("runner.Window", side_effect=AssertionError):
                for level in LEVELS:
                    exercise(page, level)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
