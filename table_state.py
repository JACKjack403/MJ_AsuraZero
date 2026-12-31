"""供策略和回放共用的不可变公开牌桌数据，不依赖画面识别或输入设备。"""

from collections import Counter
from dataclasses import dataclass, replace

import tiles
import rust_table

SEATS = ("left", "top", "right", "self")
OTHERS = SEATS[:3]
IDS = tiles._IDS
VALUES = (27, 31, 32, 33)


@dataclass(frozen=True)
class Rival:
    seat: str
    river: tuple = ()
    sideways: bool = False
    groups: tuple = ()
    called: tuple = ()
    declaration: str | None = None
    passed: tuple = ()

    @property
    def safe(self):
        return frozenset(IDS[x] for x in self.river + self.called if x in IDS)


@dataclass(frozen=True)
class Position:
    rivals: tuple = ()
    own: tuple = ()
    indicators: tuple = ()
    dora: tuple = ()
    retired: tuple = ()
    count: int | None = None
    dealer: str | None = None
    scores: tuple = ()
    # (座位，牌名，首次出现的时刻)，仅连续两帧确认的单张新增弃牌。
    last: tuple | None = None
    own_called: tuple = ()
    # 只记录连续画面确认、尚未被鸣牌打断的一发座位。
    ippatsu: tuple = ()

    @property
    def active(self):
        return tuple(r for r in self.rivals if r.seat not in self.retired)

    @property
    def honors(self):
        if self.dealer is None:
            return VALUES
        return tuple(dict.fromkeys((*VALUES, 27 + (SEATS.index(self.dealer) + 1) % 4)))

    @property
    def opponents(self):
        if "self" in self.retired:
            return 0
        if self.count is not None:
            return max(0, 3 - max(len(self.retired), self.count))
        return None if not self.retired else 3 - len(self.retired)

    @property
    def tsumo(self):
        n = self.opponents
        if n is None:
            return 2 / 3
        if not n:
            return 0.0
        if self.dealer in (None, "self"):
            return n / 3
        # 闲家自摸时庄家付两份。未知退场座位按余下座位平均。
        pool = [s for s in OTHERS if s not in self.retired]
        return (n + (n / len(pool) if self.dealer in pool else 0)) / 4

    @property
    def lead(self):
        if not self.scores:
            return 0
        return self.scores[-1] - max(self.scores[:3])

    # 目标舍牌可能刚被鸣走而稳定牌河尚未缩短。只在相关快照内处理这张末牌，不改写历史事件。
    def without_last(self):
        if not self.last:
            return self
        seat, label, _ = self.last
        return replace(
            self,
            last=None,
            rivals=tuple(
                replace(r, river=r.river[:-1], called=(*r.called, label))
                if r.seat == seat and r.river and r.river[-1] == label
                else r
                for r in self.rivals
            ),
        )

    # 自家点击记录可能与屏幕牌河重复。按牌种合并并扣掉被鸣走的部分后，才和其他公开区域相加。
    def visible(self, local, shown):
        # 屏幕中的自家牌河、已被鸣走的自家舍牌与本地点击历史有重叠。
        def counts(names):
            return Counter(IDS[x] for x in names if x in IDS)

        own = counts(self.own) | (counts(local) - counts(self.own_called))
        public = own + counts(shown) + counts(self.indicators)
        for r in self.rivals:
            public.update(counts(r.river))
            for group in r.groups:
                public.update(counts(group))
        return tuple(public[i] for i in range(34))

    def pressure(self, r):
        g = r.groups
        exposed = [IDS[x] for m in g for x in m if x in IDS]
        bonus = sum(self.dora.count(t) for t in exposed)
        yakuhai = sum(exposed.count(t) >= 3 for t in VALUES)
        suits = {i // 9 for i in exposed if i < 27}
        flush = next(iter(suits)) if len(suits) == 1 and len(g) >= 2 else None
        weight = max(1.0 if r.sideways else 0.0, (0, 0.17, 0.47, 0.82, 1.0)[min(4, len(g))])
        if len(r.river) >= 12:
            weight = max(0.23, weight + 0.11)
        if g:
            weight += 0.12 * yakuhai + 0.12 * min(3, bonus) + 0.14 * (flush is not None)
        return weight * (1.18 if r.seat == self.dealer else 1), flush

    @property
    def threat(self):
        return max((self.pressure(r)[0] for r in self.active), default=0.0)

    def danger(self, counts, visible):
        """危险度仅作排序，逐家判断现物、筋、壁、字牌、染手，保留多家夹击的风险。"""
        seen = tuple(min(a + b, 4) for a, b in zip(counts, visible))
        rivals = [(r.safe, *self.pressure(r)) for r in self.active]
        if rust_table._risks is not None:
            result = rust_table.risk_batch(tuple(rivals), seen, tuple(self.dora), self.dealer, simple=True)
            if result is not None:
                return result
        risk = []
        for i in range(34):
            per = []
            for safe, weight, flush in rivals:
                if not weight or i in safe:
                    continue
                if i >= 27:
                    cost = (1.05 if i in VALUES else 0.86) * [1.0, 1.0, 0.64, 0.29, 0.07][seen[i]]
                else:
                    rank = i % 9
                    # 只有所有可能的两面方向都通过筋或壁，才显著降险。
                    sides = []
                    for step in (-1, 1):
                        if not 0 <= rank + 3 * step < 9:
                            continue
                        wall = max(seen[i + step], seen[i + 2 * step])
                        sides.append(
                            0.16
                            if wall == 4
                            else 0.26
                            if i + 3 * step in safe
                            else 0.66
                            if wall == 3
                            else 1.0
                        )
                    cost = (0.22 + 0.87 * sum(sides) / len(sides)) * (
                        0.71 if rank in (0, 8) else 1.0
                    )
                    if flush is not None:
                        cost *= 1.55 if i // 9 == flush else 0.69
                per.append(weight * cost * (1 + 0.32 * self.dora.count(i)))
            risk.append(max(per, default=0.0) * 0.68 + 0.32 * sum(per))
        return tuple(risk)
