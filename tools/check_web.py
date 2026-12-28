"""仅在本地模拟牌桌上运行四档策略。离线 Chrome，页面只包含生成的像素。"""

import base64
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Timer
from time import perf_counter, sleep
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
from strategy import CALL_LEVELS, EXPERT, LEVELS, ORIGINAL, SOUL, exchange
from web_session import CHROME_ARGS, VIEW, ViewportCapture, light_worker
from web_window import HEIGHT, TOP, WebWindow, normalize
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


def scene(level, interruptions=False, partial=False, urgent=False, *, rematch=False):
    table = np.full((SIZE[1], SIZE[0], 3), (60, 100, 30), np.uint8)
    stamp(table, "table", 17, 92)
    stamp(table, "toggle", 7, 271)
    table[263:273, 439:478] = (10, 230, 244)
    for y in [315] if level in CALL_LEVELS else [315, 345]:
        table[y - 5 : y + 6, 12:26] = table[279:290, 12:26]
    hand = ["1m", "2m", "3m", "4m", "5m", "7m", "7m", "1p", "2p", "3p", "6s", "7s", "9s", "9s"]

    def with_hand(tiles):
        frame = table.copy()
        if len(tiles) == 13:
            frame[263:273, 439:478] = (60, 100, 30)
        for x, name in zip(vision.SLOTS, tiles):
            stamp(frame, "tiles/" + name, x - 22, 469)
            frame[467:469, x - 20 : x + 20] = 170
            frame[469:540, x - 22] = 60
        return frame

    remaining = [screen(with_hand(hand[:i] + hand[i+1:])) for i in range(len(hand))]
    table = with_hand(hand)
    if urgent:
        im = Image.fromarray(table[:, :, ::-1])
        d = ImageDraw.Draw(im)
        d.text((754, 432), "1", "white", font=ImageFont.truetype("arialbd.ttf", 56), anchor="rs")
        d.text((759, 432), "+20", "#ffd43b", font=ImageFont.truetype("arialbd.ttf", 32), anchor="ls")
        table = np.asarray(im)[:, :, ::-1].copy()
    if partial:
        x = vision.SLOTS[7]
        table[482:530, x - 15 : x + 15] = (45, 60, 80)
    finish = np.zeros_like(table)
    stamp(finish, "view_record", 840, 76)
    if rematch:
        finish[380:450, 300:620] = notification("", button="再来一局")[380:450, 300:620]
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
    (()=>{{
    const remaining = {json.dumps(remaining)};
    const centers = {json.dumps([int(x*VIEW[0]/SIZE[0]) for x in vision.SLOTS])};
    window.moves=0; window.actions=[];
    // 模拟网页悬停抬牌，包含灰边到白面的第二道亮边。
    const img = document.getElementById('table');
    const initial=img.src;
    const lift = document.createElement('canvas');
    lift.width=56; lift.height=130;
    lift.style.cssText='position:absolute;top:560px;display:none;pointer-events:none';
    document.body.append(lift);
    document.onmousemove=e=>{{
      moves++;
      const cx=centers.find(x=>Math.abs(e.clientX-x)<=25);
      lift.style.display='none';
      if(actions.length || !cx || e.clientY<605 || e.clientY>670) return;
      const ctx=lift.getContext('2d');
      ctx.fillStyle='#1e643c';
      ctx.fillRect(0,0,56,130);
      ctx.drawImage(img,cx-28,590,56,96,0,1,56,96);
      ctx.fillStyle='#b0b0b0';
      ctx.fillRect(3,4,50,6);
      lift.style.left=(cx-28)+'px';
      lift.style.display='block';
      window.hovered=cx;
    }};
    document.onclick=e=>{{
      lift.style.display='none';
      if({json.dumps(rematch)} && actions.length===1 && Math.abs(e.clientX-576)<15 && Math.abs(e.clientY-520)<15){{
        actions.length=0;
        img.src=initial;
        return;
      }}
      window.clickedAt = performance.now();
      actions.push([e.clientX,e.clientY]);
      if(e.clientY>=615 && e.clientY<=660){{
        const i = centers.findIndex(x=>Math.abs(e.clientX-x)<=12);
        img.src = "data:image/png;base64," + remaining[i];
        setTimeout(()=>img.src="data:image/png;base64,{screen(finish)}", 900);
      }}
    }};
    }})();
    </script>"""


# 离线页面用于隔离输入链路。各档覆盖范围看实际 LEVELS 循环，
# 识别准确率还要用真实牌桌素材判断。
def exercise(page, level, capture, interruptions=False, partial=False, urgent=False):
    page.set_content(scene(level, interruptions, partial, urgent))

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
    start = page.evaluate("performance.now()")
    try:
        runner.run(1, False, stop, emit, web=web, level=level, show_pointer=True)
    finally:
        timer.cancel()
    moves, actions = page.evaluate("[moves, actions]")
    print(level, "网页移动", moves, "模拟出牌", actions, flush=True)
    if not interruptions:
        assert page.evaluate("Math.abs(window.hovered-actions[0][0])<=12")
        elapsed = (page.evaluate("clickedAt") - start) / 1000
        print("含初次接入到点击，%.2f 秒" % elapsed, "遮挡一张" if partial else "完整手牌")
        if sum(k == "latency" for k, _ in trace) != 1:
            raise RuntimeError(f"出牌后未能唯一确认余牌 {trace}")
        if urgent:
            summary = json.loads((runner.OUT / "tasks.jsonl").read_text(encoding="utf-8").splitlines()[-1])
            events = (runner.OUT / summary["run"] / "events.csv").read_text(encoding="utf-8-sig")
            assert "('discard', 1, 20, True)" in events, events
            print("已识别 1 + 20 并触发加速")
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


def check_guard(page, capture, browser):
    """只锁定这个离线测试页的顶层窗口，不发送系统按键或点击。"""
    from uuid import uuid4
    from web_session import Browser, USER, find_window, process_id

    tag = "Guard-" + uuid4().hex
    page.set_content(f"<title>{tag}</title><script>window.n=0;onclick=()=>n++</script>")
    deadline = perf_counter() + 3
    while not (owner := find_window(tag)) and perf_counter() < deadline:
        page.wait_for_timeout(40)
    assert owner
    session = Browser()
    session.page, session.browser = page, browser
    session.hwnd, session.pid = owner, process_id(owner)
    # 离线页没有线上地址，模拟面板在前台启动任务。
    with patch("web_session.official", return_value=True), patch.object(
            USER, "GetForegroundWindow", return_value=0):
        try:
            with session.protect_input():
                assert session.input_locked and not USER.IsWindowEnabled(owner)
                session.check()
                page.mouse.click(230, 184)
                assert page.evaluate("n") == 1 and capture()
                raise InterruptedError("模拟任务中断")
        except InterruptedError:
            pass
        assert USER.IsWindowEnabled(owner) and not session.input_locked
        with session.protect_input():
            assert not USER.IsWindowEnabled(owner)
        assert USER.IsWindowEnabled(owner)
    print("已验证专用窗口防误触、页面点击、抓图和正常或异常退出后解锁。")


def check_pointer(page, capture):
    """--pointer 单独打开离线 Chrome，验证系统叠加窗口和识别图。"""
    import win32con as wc
    import win32gui as gui
    from uuid import uuid4
    from web_session import find_window

    tag = "Pointer-" + uuid4().hex
    page.set_content(scene(EXPERT))
    page.evaluate("tag => document.title = tag", tag)
    page.evaluate("document.getElementById('table').decode()")
    deadline = perf_counter() + 3
    while not (owner := find_window(tag)) and perf_counter() < deadline:
        page.wait_for_timeout(40)
    assert owner
    web = SimpleNamespace(page=page, hwnd=owner, check=lambda: None, capture=capture)
    window = WebWindow(web, Event(), show_pointer=True)
    clean = normalize(capture())
    try:
        assert np.array_equal(window.frame(), clean)
        assert page.evaluate("moves") == 0
        window.move(460, 320)
        page.wait_for_timeout(120)
        hwnd = window.pointer.hwnd
        assert hwnd and gui.GetWindow(hwnd, wc.GW_OWNER) == owner
        style = gui.GetWindowLong(hwnd, wc.GWL_EXSTYLE)
        assert style & wc.WS_EX_TRANSPARENT and style & wc.WS_EX_NOACTIVATE
        assert not style & wc.WS_EX_TOPMOST
        viewport = gui.FindWindowEx(owner, None, "Chrome_RenderWidgetHostHWND", None)
        l, t, r, b = gui.GetWindowRect(viewport)
        x = l + round((r - l) * window.pos.x / VIEW[0])
        y = t + round((b - t) * window.pos.y / VIEW[1])
        moves = page.evaluate("moves")
        for _ in range(12):
            assert np.array_equal(window.frame(), clean)
            assert gui.IsWindowVisible(hwnd)
            left, top, right, bottom = gui.GetWindowRect(hwnd)
            assert left < x < right and top < y < bottom
            assert gui.WindowFromPoint((x, y)) != hwnd
        assert page.evaluate("[moves, actions.length]") == [moves, 0]
        window.pointer.show(window.pos, click=True)
        page.mouse.click(window.pos.x, window.pos.y)
        assert page.evaluate("actions.length") == 1
        assert np.array_equal(window.frame(), clean)
    finally:
        window.pointer.close()
    assert not gui.IsWindow(hwnd)
    assert np.array_equal(normalize(capture()), clean)
    print("指针窗口持续可见，支持鼠标穿透，连续 12 张识别图与原图逐像素相同。")


def check_exchange(page, capture, level=ORIGINAL):
    frame = np.full((562, 918, 3), (60, 100, 30), np.uint8)
    for key, x, y in (("table", 17, 92), ("toggle", 7, 271),
                      ("exchange", 373, 336), ("zero", 425, 357)):
        stamp(frame, key, x, y)
    for y in [315, 345]:
        frame[y-5:y+6, 12:26] = frame[279:290, 12:26]
    if level == SOUL:
        hand = "2m 3m 4m 4p 0p 6p 6s 7s 8s 5z 5z 3z 4z".split()
        for x, name in zip(vision.SLOTS, hand):
            stamp(frame, "tiles/" + name, x - 22, 469)
            frame[467:469, x-20:x+20] = 170
            frame[469:540, x-22] = 60
        picks = [vision.SLOTS[i] for i in exchange(hand)]
    else:
        picks = vision.SLOTS[:3]
        for x in picks:
            stamp(frame, "tag", x-15, 451)
    stages = [screen(frame)]
    for count in (1, 2):
        stage = frame.copy()
        stage[354:379, 421:487] = (60, 100, 30)
        for x in picks[:count]:
            if level == SOUL:
                stage[444:517, x-22:x+23] = frame[467:540, x-22:x+23]
                stage[517:540, x-22:x+23] = (60, 100, 30)
            else:
                stage[448:468, x-18:x+18] = (60, 100, 30)
        im = Image.fromarray(stage[:, :, ::-1])
        ImageDraw.Draw(im).text((454, 366), f"已選{count}張", "white",
                                font=ImageFont.truetype("msyhbd.ttc", 15), anchor="mm")
        stages.append(screen(np.asarray(im)[:, :, ::-1]))
    stamp(frame, "chosen", 425, 357)
    stamp(frame, "exchange_ok", 578, 391)
    stages.append(screen(frame))
    finish = np.zeros_like(frame)
    stamp(finish, "view_record", 840, 76)
    page.set_content(f"""<style>body{{margin:0}}</style>
        <img id="view" src="data:image/png;base64,{stages[0]}">
        <script>
        (()=>{{
        window.actions=[];
        const stages={json.dumps(stages)};
        document.onclick=e=>{{
          actions.push([e.clientX,e.clientY,performance.now()-window.start]);
          if(actions.length<=3) view.src="data:image/png;base64,"+stages[actions.length];
          if(actions.length===4) view.src="data:image/png;base64,{screen(finish)}";
        }};
        }})();
        </script>""")
    page.evaluate("view.decode()")
    page.evaluate("window.start=performance.now()")
    stop = Event()
    timer = Timer(10, stop.set)
    timer.start()
    try:
        web = SimpleNamespace(page=page, check=lambda: None, capture=capture)
        runner.run(1, False, stop, lambda *_: None, web=web, level=level, show_pointer=True)
    finally:
        timer.cancel()
    actions = page.evaluate("actions")
    assert len(actions) == 4, actions
    for (x, y, _), (cx, cy) in zip(actions, [(x, 503) for x in picks] + [(618, 414)]):
        assert abs(x - cx * VIEW[0] / SIZE[0]) < 7 and abs(y - TOP - cy * HEIGHT / SIZE[1]) < 7
    print(level, "换牌三次选择及一次确认，共 %.2f 秒" % (actions[-1][2] / 1000))


def main():
    with sync_playwright() as pw, TemporaryDirectory() as tmp, light_worker():
        pointer_only = "--pointer" in sys.argv
        guard_only = "--guard" in sys.argv
        browser = pw.chromium.launch(channel="chrome", headless=not (pointer_only or guard_only),
                                     chromium_sandbox=True, args=CHROME_ARGS)
        try:
            page = browser.new_page(viewport={"width": VIEW[0], "height": VIEW[1]}, offline=True)
            capture = ViewportCapture(page)
            if guard_only:
                check_guard(page, capture, browser)
                return
            if pointer_only:
                check_pointer(page, capture)
                return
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
            def paced_capture():
                start = perf_counter()
                png = capture()
                sleep(max(0, 0.16 - (perf_counter() - start)))
                return png

            with (patch("main.OUT", Path(tmp)), patch("runner.OUT", Path(tmp)),
                  patch("runner.Window", side_effect=AssertionError)):
                for level in LEVELS:
                    exercise(page, level, paced_capture)
                exercise(page, SOUL, paced_capture, partial=True)
                exercise(page, SOUL, paced_capture, urgent=True)
                check_exchange(page, paced_capture)
                check_exchange(page, paced_capture, SOUL)
                exercise(page, SOUL, capture, interruptions=True)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
