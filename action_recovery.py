"""短时间复核中断的操作，只在已回到正常手牌布局时放弃旧计划。"""

import vision
from buttons import buttons, safe_to_skip
from handlayout import bright_tiles, layout
from room import score


BACK = (689, 427)


def _can_back(frame):
    return (vision.own(frame) and not vision.exchange(frame)
            and vision.choosing_discard(frame)
            and not vision.action_ok(frame) and not buttons(frame, include_pon=True))


def recover_special(s, frame, t, kind, opts):
    """返回 True 表示本帧已经处理完毕。确认失败时下一帧重新读牌。"""
    if s.special_started is None:
        s.special_started = t
    wait = .55 if s.urgent else 1.3
    if frame is None or t - s.special_started < wait:
        return False
    if "win" in opts or "uncertain" in opts:
        s.ordinary_layout = None
        return True
    if "skip" in opts:
        s.ordinary_layout = None
        if safe_to_skip(opts) and kind in opts and s.skip(opts["skip"]):
            s.log("special_cancel", kind)
            s.last_special = t
            s.special_started = t
            s.special_tries = 3
        return True
    if not opts and kind == "riichi" and _can_back(frame):
        s.ordinary_layout = None
        expired = s.recovery.deadline is not None and t > s.recovery.deadline + .8
        if ((s.riichi_attempts >= 3 or s.recovery.exhausted or expired
             or not bright_tiles(frame, s.declared))
                and t - s.last_special > .4):
            if s.prompt_action("back", lambda: s.act(*BACK, verify=lambda a: s.on_table(a) and _can_back(a))):
                s.last_special = t
                s.log("special_back", kind)
            return True
    if opts or vision.action_ok(frame) or score(frame, "bright_return", 663, 405) > .73:
        s.ordinary_layout = None
        return False
    xs = layout(frame)
    if not xs or bright_tiles(frame, xs):
        s.ordinary_layout = None
        return False
    if s.ordinary_layout != xs:
        s.ordinary_layout = xs
        return True
    # 已回到普通摸牌，丢弃未证实的选择，不把它计作立直、杠或已打出的牌。
    if s.pending_discard:
        s.log("unconfirmed", "特殊操作未确认")
    if s.tactics:
        s.tactics.kan = None
        if s.tactics.pending_call and s.tactics.pending_call.kind == "kan":
            s.tactics.pending_call = s.tactics.pending_claim = None
    s.clear_forecast()
    timer, urgent = s.timer, s.urgent
    s.reset()
    s.timer, s.urgent = timer, urgent
    s.w.urgent = urgent
    s.log("special_recovered", kind)
    return True


def remaining_tags(frame, planned):
    """断线接入或选牌不全时，只补有推荐标记且数量与计数器相符的牌。"""
    count = vision.exchange_count(frame)
    if count is None or count == 3:
        return []
    tagged = [x for x in (planned or vision.SLOTS) if vision.tagged(frame, x)]
    return tagged if len(tagged) == 3 - count else []
