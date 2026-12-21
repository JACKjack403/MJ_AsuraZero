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
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

import runner
import vision
from strategy import EXPERT, LEVELS
from web_session import CHROME_ARGS, VIEW, ViewportCapture, light_worker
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


def notification(title, hint="", button=""):
    font = ImageFont.truetype("msyhbd.ttc", 22)
    im = Image.new("RGB", SIZE, (31, 26, 38))
    draw = ImageDraw.Draw(im)
    if button:
        draw.rectangle((171, 100, 747, 464), (38, 44, 78), (230, 180, 90), width=4)
        draw.rectangle((385, 387, 533, 430), (240, 198, 75))
        draw.text((459, 407), button, "black", font, anchor="mm")
    draw.text((459, 234 if button else 119), title, "white", font, anchor="mm")
    draw.text((459, 490), hint, "white", font, anchor="mm")
    return np.asarray(im)[:, :, ::-1].copy()


def scene(level, interruptions=False):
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
    if interruptions:
        # 在已接管的模拟牌桌上断线，重连出牌后插入无按键的礼物通知。
        prompt = screen(notification("网络连接已断开", button="重试"))
        reward = screen(notification("获得物品"))
        return f"""<!doctype html><style>body{{margin:0}}</style>
        <img id="view" src="data:image/png;base64,{screen(table)}">
        <script>
        window.moves=0; window.actions=[];
        const img=document.getElementById('view'), start=img.src;
        document.onmousemove=()=>moves++;
        window.disconnect=()=>img.src="data:image/png;base64,{prompt}";
        document.onclick=e=>{{
          actions.push([e.clientX,e.clientY]);
          if(actions.length===1) img.src=start;
          if(actions.length===2) img.src="data:image/png;base64,{reward}";
          if(actions.length===3) img.src="data:image/png;base64,{screen(finish)}";
        }};
        </script>"""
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


def exercise(page, level, capture, interruptions=False):
    page.set_content(scene(level, interruptions))

    def check():
        if page.url != "about:blank":
            raise RuntimeError("只允许本地空白页")

    web = SimpleNamespace(page=page, check=check, capture=capture)
    stop = Event()
    trace = []

    def emit(k, v):
        trace.append((k, v))
        if interruptions and (k, v) == ("log", "牌桌核验完成"):
            page.evaluate("disconnect()")

    timer = Timer(12, stop.set)
    timer.start()
    try:
        runner.run(1, False, stop, emit, web=web, level=level)
    finally:
        timer.cancel()
    moves, actions = page.evaluate("[moves, actions]")
    print(level, "网页移动", moves, "模拟出牌", actions, flush=True)
    if interruptions:
        if len(actions) != 3 or trace.count(("completed", 1)) != 1:
            raise RuntimeError(str(trace))
        for (x, y), (cx, cy) in zip((actions[0], actions[2]), ((459, 408), (269, 405))):
            if abs(x - cx * VIEW[0] / SIZE[0]) > 8 or abs(y - TOP - cy * HEIGHT / SIZE[1]) > 8:
                raise RuntimeError(str(actions))
        actions = actions[1:2]
    if (
        len(actions) != 1
        or moves < 4
        or ("completed", 1) not in trace
        or min(abs(actions[0][0] - x * VIEW[0] / SIZE[0]) for x in vision.SLOTS) > 12
    ):
        raise RuntimeError(str(trace))


def main():
    with sync_playwright() as pw, TemporaryDirectory() as tmp, light_worker():
        browser = pw.chromium.launch(channel="chrome", headless=True, chromium_sandbox=True, args=CHROME_ARGS)
        try:
            page = browser.new_page(viewport={"width": VIEW[0], "height": VIEW[1]}, offline=True)
            capture = ViewportCapture(page)
            # 忽略创建窗口时设置初始尺寸触发的事件，再测连续截图本身。
            page.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
            page.evaluate("""() => {
                window.viewChanges = 0;
                window.addEventListener('resize', () => window.viewChanges++);
                visualViewport.addEventListener('resize', () => window.viewChanges++);
            }""")
            for _ in range(12):
                frame = cv2.imdecode(np.frombuffer(capture(), np.uint8), cv2.IMREAD_COLOR)
                assert frame.shape[:2] == VIEW[::-1]
            page.evaluate("() => new Promise(done => requestAnimationFrame(done))")
            assert page.evaluate("[innerWidth,innerHeight,devicePixelRatio,viewChanges]") == [*VIEW, 1, 0]
            print("连续 12 帧均为 1152 × 720，视口变化 0 次。")
            with patch("main.OUT", Path(tmp)), patch("runner.Window", side_effect=AssertionError):
                for level in LEVELS:
                    exercise(page, level, capture)
                exercise(page, EXPERT, capture, interruptions=True)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
