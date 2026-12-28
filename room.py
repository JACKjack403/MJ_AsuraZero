"""核验测试房间、规则与席位。"""

from functools import lru_cache
from time import sleep
import cv2
from window import BASE, Halt, Window, load, save


@lru_cache(None)
def sample(name):
    return cv2.cvtColor(load(BASE / "samples" / (name + ".png")), cv2.COLOR_BGR2GRAY)


def score(a, name, x, y, radius=5):
    b = sample(name)
    (h, w) = b.shape
    src = a[max(y - radius, 0) : y + h + radius, max(x - radius, 0) : x + w + radius]
    if src.ndim == 3:
        src = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    if src.shape[0] < h or src.shape[1] < w:
        return -1
    return float(cv2.matchTemplate(src, b, cv2.TM_CCOEFF_NORMED).max())


def private(a):
    return (
        score(a, "room", 91, 25) > 0.79
        and score(a, "mode", 800, 110) > 0.79
        and (score(a, "clock", 809, 129) > 0.79)
    )


def lobby(a):
    return score(a, "friend", 566, 353) > 0.8


def settings(a):
    return score(a, "create_title", 78, 25) > 0.74 and score(a, "make", 428, 477) > 0.78


# 这是客户端房间测试辅助入口，会操作实际界面。日常面板从已进入的牌桌开始等待。
def create(w):
    """允许从大厅、友人场菜单、房间设置或现有房间开始。"""
    a = w.frame()
    if lobby(a):
        w.click(653, 383)
        sleep(0.65)
        a = w.frame()
    if score(a, "friendly", 629, 140) > 0.72 and score(a, "create", 588, 198) > 0.78:
        w.click(658, 217)
        sleep(0.72)
        a = w.frame()
    if settings(a):
        for name, x, y, cx, cy in (("shura", 218, 203, 254, 213), ("duration", 476, 252, 508, 262)):
            if not settings(a):
                raise Halt("建房设置已改变")
            if score(a, name, x, y) < 0.72:
                w.click(cx, cy)
                sleep(0.42)
                a = w.frame()
            if score(a, name, x, y) < 0.72:
                raise Halt("未能确认修罗之战和 5+20 秒")
        if not settings(a) or score(a, "shura", 218, 203) < 0.72:
            raise Halt("未通过创建房间复核")
        w.click(458, 493)
        sleep(1.1)
        a = w.frame()
    if not private(a):
        raise Halt("请返回大厅后重新开始测试")


def seats(a):
    if not private(a):
        raise Halt("请检查测试房间设置，需选择修罗之战、东风、5+20 秒")
    return [
        "empty"
        if score(a, "add", 269 + 182 * i, 304) > 0.81
        else "cpu"
        if score(a, "cpu", 264 + 182 * i, 428) > 0.8 and score(a, "cross", 372 + 182 * i, 95) > 0.79
        else "unknown"
        for i in range(3)
    ]


def ready(a):
    return (
        seats(a) == ["cpu"] * 3
        and score(a, "start", 518, 489) > 0.8
        and (a[488:511, 485:515, 0].mean() < 120)
        and (a[488:511, 485:515, 1].mean() > 180)
    )


def begin(w):
    create(w)
    if not (ready(fill(w)) and ready(w.frame())):
        raise Halt("开始按钮或席位未就绪")
    w.click(546, 500)
    w.move(795, 358)


def fill(w):
    for count in range(4):
        a = w.frame()
        state = seats(a)
        print("对手席位", state, flush=True)
        if "unknown" in state:
            raise Halt("无法确认席位，请从空房间开始")
        if "empty" not in state:
            return a
        if count == 3:
            break
        i = state.index("empty")
        w.click(307 + 182 * i, 314)
        sleep(0.65)
    raise Halt("未能补齐席位")


if __name__ == "__main__":
    import sys

    w = Window()
    a = fill(w) if "--fill" in sys.argv else w.frame()
    save(BASE / "out" / "room.png", a)
    print(seats(a))
