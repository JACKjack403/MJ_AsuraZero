"""仅在本轮牌桌检查通过后推进待机轨迹。无后台任务，不抓图、不按键。"""

import random
from time import monotonic


# 客户端录像的等待片段，每 0.2 秒取一次指针尖端，已映射到 918×562。
# 相同位置保留原地停留，长横移只在小部分片段出现。
_TRACES = (
    ((368,440),(331,465),(464,396),(477,404),(462,410),(378,439),(370,439),
     (363,435),(362,434),(367,430),(371,426),(372,425)),
    ((662,437),(666,446),(664,446),(663,458),(642,422),(431,426),(329,441),
     (525,410),(604,415),(627,430),(626,439),(618,435),(616,434),(616,434)),
    ((671,420),(680,427),(674,427),(669,428),(664,429),(663,431),(664,433),
     (666,434),(666,436),(666,436),(666,436),(653,414)),
    ((315,425),(314,426),(301,421),(295,427),(383,407),(400,406),(541,416),
     (571,428),(586,449),(586,449),(577,447),(567,443),(544,437),(526,425),(495,413)),
    ((578,426),(562,426),(552,422),(552,415),(552,408),(552,408),(568,399),
     (581,384),(584,381),(586,377),(586,377),(586,377),(586,377),(586,378)),
    ((552,435),(552,435),(552,435),(551,434),(551,434),(529,441),(518,446),
     (530,422),(542,414),(560,437),(560,437),(534,418),(525,417),(531,427)),
    ((521,455),(521,455),(521,455),(521,455),(520,452),(522,448),(524,439),
     (525,431),(526,429),(526,429)),
)


def path(origin, web, rng=random):
    trace = rng.choice(_TRACES)
    scale = rng.uniform(.72, .98) * (.60 if web else 1)
    # 浏览器用更小的活动范围。指针始终留在手牌上方。
    start = rng.randint(530, 705) if web else trace[0][0] + rng.randint(-32, 32)
    points = [origin]
    for x, y in trace:
        px = start + (x - trace[0][0]) * scale
        py = (340 if web else 411) + (y - 424) * scale
        points.append((round(min(755, max(240, px))), round(min(440, max(305, py)))))
    return points


def waiting(match, frame, t, detect):
    import end_text
    import vision

    m = match
    if (not m or not m.seen or not m.playing or m.last_board != t or m.turn is not None
            or t < m.frozen_until or m.ended or m.awaiting_next or m.recovering is not None
            or m.animation_since is not None or m.notice or m.wait_hint or getattr(m, "sent_discard", None)):
        return False
    if m.tactics and (m.tactics.prompt or m.tactics.pending_call
                      or m.tactics.pending_pon or m.tactics.kan):
        return False
    return not (vision.own(frame) or vision.exchange(frame) or end_text.dialog_bounds(frame)
                or detect(frame, include_pon=True))


# 复用主循环的时间和画面推进一段待机轨迹，操作阶段切换时让出输入，不另外启动定时线程。
def advance(window, match, frame, t, origin, detect, send, *, web):
    if not window.random_mouse or window.urgent or origin is None:
        window.next_idle = None
        return
    now = monotonic()
    if window.next_idle is None:
        window.next_idle = now + random.uniform(.22, .85)
        window.idle_path = None
        return
    if now < window.next_idle:
        return
    if not waiting(match, frame, t, detect):
        window.next_idle = None
        return
    if not window.idle_path or now - window.idle_last > .75:
        window.idle_path = path(origin, web)
        window.idle_start = now
        window.idle_period = random.uniform(.18, .24)
    window.idle_last = now
    points = window.idle_path
    # 分段插值，落后的采样点直接丢弃，下一次循环必须重新检查牌桌。
    steps, delay = (3, .009) if web else (6, .015)
    last = origin
    for i in range(1, steps + 1):
        at = (now - window.idle_start + i * delay) / window.idle_period
        if at >= len(points) - 1:
            window.idle_path = None
            window.next_idle = monotonic() + random.choice((.2, .35, .5, .8, 1.1, 2.4))
            return
        j = int(at)
        u = at - j
        if j == 0:
            u = u*u*(3 - 2*u)
        xy = tuple(round(a + u*(b-a)) for a, b in zip(points[j], points[j+1]))
        if xy == last:
            continue
        remaining = now + i * delay - monotonic()
        if remaining < -delay:
            continue
        if window.stop is not None:
            window.stop.wait(max(0, remaining))
        if window.stop is not None and window.stop.is_set():
            return
        send(*xy)
        last = xy
