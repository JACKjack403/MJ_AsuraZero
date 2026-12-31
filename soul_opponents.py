"""魂天逐家估计。系数是可复核的启发式先验，未用真实牌谱校准。"""

from dataclasses import dataclass
from math import prod

from table_state import IDS, SEATS
import rust_table


@dataclass(frozen=True)
class Opponent:
    seat: str
    ready: float
    points: int
    safe: frozenset
    passed: frozenset
    declaration: int | None
    honors: frozenset
    flush: int | None
    triplets: bool
    dragons: frozenset
    signals: tuple

    def summary(self):
        return {
            "seat": self.seat,
            "ready": round(self.ready, 3),
            "points": self.points,
            "signals": self.signals,
            "passed": len(self.passed),
        }


def read(r, position):
    groups = [tuple(IDS[x] for x in g if x in IDS) for g in r.groups]
    exposed = [i for g in groups for i in g]
    river = [IDS[x] for x in r.river if x in IDS]
    turns = len(r.river) + len(r.called)
    n = min(4, len(groups))
    dealer = position.dealer == r.seat
    values = [27, 31, 32, 33]
    if position.dealer in SEATS:
        values.append(27 + (SEATS.index(position.dealer) - SEATS.index(r.seat)) % 4)
    yakuhai = sum(exposed.count(i) >= 3 for i in values)  # 庄家的东风计两番
    dragons = frozenset(i for i in (31, 32, 33) if exposed.count(i) >= 3)
    bonus = sum(position.dora.count(i) for i in exposed)
    bonus += sum(x.startswith("0") for g in r.groups for x in g)
    triplets = n >= 2 and all(len(g) >= 3 and len(set(g)) == 1 for g in groups)
    suits = {i // 9 for i in exposed if i < 27}
    flush = None
    if len(suits) == 1:
        suit = next(iter(suits))
        outside = sum(i < 27 and i // 9 != suit for i in river)
        inside = sum(i // 9 == suit for i in river)
        if (n >= 2 and (inside <= 1 or outside >= 2 * inside)) or (
            n == 1 and outside >= 6 and inside == 0
        ):
            flush = suit
    signals = []
    middle = turns >= 8 and any(i < 27 and 2 <= i % 9 <= 6 for i in river[-2:])
    if middle:
        signals.append("中后巡切中张")
    if r.sideways:
        signals.append("横牌")
    if n:
        signals.append(f"{n}组副露")
    if dealer:
        signals.append("庄家")
    if flush is not None:
        signals.append("疑似染" + "万筒索"[flush])
    if triplets:
        signals.append("疑似对对和")
    if yakuhai:
        signals.append(f"役牌{yakuhai}番")
    if bonus:
        signals.append(f"明宝牌{bonus}枚")
    if len(dragons) >= 2:
        signals.append("三元牌高危")
    progress = min(1, max(0, (turns - 2) / 15)) ** 1.45
    native = rust_table.threat(progress, n, dragons, bonus, yakuhai, middle, r.sideways,
                               flush is not None, triplets, any(i >= 27 for i in exposed), dealer)
    if native is not None:
        ready, points = native
    else:
        # 巡目越晚，副露数量对速度的影响越明显。四副露仅剩单骑。
        early, late = ((0.015, 0.34), (0.07, 0.53), (0.22, 0.76), (0.54, 0.94), (0.99, 0.99))[n]
        ready = early + (late - early) * progress
        if middle:
            ready += 0.04
        if r.sideways:
            ready = max(ready, 0.97)
        # 按可见番数设定估值下界，再给暗牌、可能的役种留出空间。
        visible_han = yakuhai + bonus
        if n == 4 and triplets:
            visible_han += 2
        if n == 4 and flush is not None:
            visible_han += 2 if any(i >= 27 for i in exposed) else 5
        floor = (0, 1000, 2000, 3900, 7700, 8000, 12000, 12000, 16000)[min(visible_han, 8)]
        points = (5100 if r.sideways else 3400 if not n else 1950) + 1100 * bonus
        points += 550 * yakuhai + 1400 * triplets + 2000 * (flush is not None)
        points = max(floor, points)
        if len(dragons) == 3:
            points = 32000
        elif len(dragons) == 2:
            points = max(8000, points)
        if dealer:
            points *= 1.5
    return Opponent(
        r.seat,
        min(0.99, ready),
        round(points / 100) * 100,
        r.safe,
        frozenset(IDS[x] for x in r.passed if x in IDS),
        IDS.get(r.declaration),
        frozenset(values),
        flush,
        triplets,
        dragons,
        tuple(signals),
    )


def conditional(tile, rival, seen):
    """估计对手已听牌时该张放铳的机会。单侧筋或壁只影响对应的两面。"""
    if tile in rival.safe:
        return 0.0
    if tile >= 27:
        chance = (0.09 if tile in rival.honors else 0.064) * (1, 1, 0.6, 0.22, 0.02)[
            seen[tile]
        ]
        if len(rival.dragons) == 2 and tile >= 31 and tile not in rival.dragons:
            chance *= 2.4
        if rival.flush is not None:
            chance *= 1.28
    else:
        rank = tile % 9
        sides = []
        for direction in (-1, 1):
            if not 0 <= rank + 3 * direction < 9:
                continue
            wall = max(seen[tile + direction], seen[tile + 2 * direction])
            suji = tile + 3 * direction in rival.safe
            sides.append(
                0.0 if wall == 4 else 0.16 if suji else 0.48 if wall == 3 else 1.0
            )
        # 嵌张、边张、双碰和单骑不因筋或壁完全消失。
        chance = 0.032 + 0.069 * sum(sides)
        if rank in (0, 8):
            chance *= 0.69
        if rival.flush is not None:
            chance *= 1.58 if rival.flush == tile // 9 else 0.52
        d = rival.declaration
        if d is not None and d // 9 == tile // 9 and 0 < abs(d - tile) <= 2:
            chance *= 1.12
    if rival.triplets:
        chance = 0.52 * chance + 0.48 * (0.12 if seen[tile] < 3 else 0.023)
    if tile in rival.passed:
        chance *= 0.07  # 横牌可能误识别，保留残余风险
    return min(chance, 0.36)


@dataclass(frozen=True)
class Risk:
    chance: float
    loss: float
    by_seat: tuple


# 每家风险依赖各自牌河与立直状态。汇总时保留分家结果，便于复盘哪一家影响了选择。
def risk(tile, rivals, seen, position, red=False):
    if rust_table._risks is not None and rivals:
        batch = rust_table.risk_batch(tuple(rivals), tuple(seen), tuple(position.dora),
                                      position.dealer, red)
        if batch is not None:
            return Risk(*batch[tile])
    rows = []
    premium = position.dora.count(tile) + int(red)
    for rival in rivals:
        chance = rival.ready * conditional(tile, rival, seen)
        points = rival.points
        if premium:
            points = max(
                points,
                min(
                    18000 if rival.seat == position.dealer else 12000,
                    points * (1 + 0.47 * premium),
                ),
            )
        if len(rival.dragons) == 2 and tile >= 31 and tile not in rival.dragons:
            points = max(points, 24000 if rival.seat == position.dealer else 16000)
        rows.append((rival.seat, chance, chance * points))
    # 多家可以同时荣和。至少一家的概率以独立近似合并，点数损失逐家相加。
    return Risk(
        1 - prod(1 - p for _, p, _ in rows), sum(x for _, _, x in rows), tuple(rows)
    )
