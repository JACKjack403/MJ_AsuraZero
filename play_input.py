"""执行层只处理已确定的动作。所有按下操作都须提供新画面复核或专用保护。"""

from dataclasses import dataclass, field
from time import perf_counter


@dataclass(frozen=True)
class Receipt:
    accepted: bool
    started: float
    checked: float | None
    finished: float
    reason: str | None
    before: tuple = field(default=(), repr=False, compare=False)


class GameInput:
    def __init__(self, window):
        self.window = window

    def rest(self, *, after=None, settle=.025):
        if after is not None and self.window.random_mouse is True and not self.window.urgent:
            from pointer_profile import retreat
            web = getattr(self.window, "web_mode", False) is True
            target = retreat(after, web=web)
            if not web:
                self.window.move(*target, settle=settle, returning=True)
                return
        else:
            target = (792, 356)
        self.window.move(*target, settle=settle)

    def press(self, x, y, **guards):
        if not (callable(guards.get("verify")) or guards.get("notice") or guards.get("exchange")):
            raise ValueError("动作缺少复核条件")
        return self.window.click(int(x), int(y), **guards)

    def act(self, x, y, *, verify):
        accepted = self.press(x, y, verify=verify)
        self.rest()
        return accepted

    def skip(self, target, verify, right, *, reserve=False):
        previous = self.window.urgent
        if reserve or self.window.random_mouse is not True or getattr(self.window, "web_mode", False) is True:
            self.window.urgent = True
        try:
            accepted = self.press(*target, right=right, verify=verify)
        finally:
            self.window.urgent = previous
        self.rest()
        return accepted

    # 窗口负责移动和实际按键。verify 使用移动后的画面。回执里保留的裁片只供之后比对余牌。
    def discard(self, plan, on_table, blocked, *, strict=False):
        started = perf_counter()
        checked = None
        reason = "未通过牌桌或回合复核"
        before = ()

        def verify(frame):
            nonlocal checked, reason, before
            checked = perf_counter()
            detail = {}
            reason = plan.mismatch(frame, detail, strict=strict) if on_table(frame) else "牌桌标识变化或已过复核期限"
            before = detail.get("before", ()) if reason is None else ()
            if reason:
                blocked(frame, reason, detail)
            return reason is None

        accepted = self.press(plan.pick, 502, discard=True, verify=verify)
        early = getattr(self.window, "discard_rejection", None)
        if not accepted and checked is None and isinstance(early, tuple):
            reason, frame = early
            self.window.discard_rejection = None
            blocked(frame, reason, {"gate": True})
        return Receipt(accepted, started, checked, perf_counter(), reason, before if accepted else ())
