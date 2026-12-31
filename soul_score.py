"""魂天第一阶段。把已确认的牌组和假设的和牌张交给日麻计分器。"""

from dataclasses import dataclass
from functools import cached_property, lru_cache

from mahjong.constants import EAST
from mahjong.hand_calculating.hand import HandCalculator
from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules
from mahjong.meld import Meld

import tiles

_WINDS = {"self": EAST, "left": EAST + 1, "top": EAST + 2, "right": EAST + 3}
_KINDS = {
    "chi": Meld.CHI,
    "pon": Meld.PON,
    "kan": Meld.KAN,
    "ankan": Meld.KAN,
    "kakan": Meld.SHOUMINKAN,
}
_FIVES = (4, 13, 22)


@dataclass(frozen=True)
class Payment:
    han: int = 0
    fu: int = 0
    points: int = 0
    yaku: tuple = ()


@dataclass(frozen=True)
class Table:
    melds: tuple = ()
    indicators: tuple = ()
    dealer: str | None = None
    opponents: int | None = 3
    retired: tuple = ()

    @classmethod
    def read(cls, position, melds):
        if not position:
            return cls(melds, opponents=None)
        indicators = tuple(
            tiles._IDS[x] for x in position.indicators if x in tiles._IDS
        )
        if not indicators and position.dora:
            # 仅提供宝牌编号的离线牌例。
            indicators = tuple(previous(i) for i in position.dora)
        return cls(
            melds, indicators, position.dealer, position.opponents, position.retired
        )

    @property
    def closed(self):
        return all(kind == "ankan" for kind, _ in self.melds)

    @cached_property
    def dora(self):
        return tuple(
            i for i in range(34) for _ in range(self.indicators.count(previous(i)))
        )

    @property
    def honors(self):
        return tuple(dict.fromkeys((EAST, 31, 32, 33, _WINDS.get(self.dealer, EAST))))

    def tsumo(self, main, other):
        # main 为庄家付款，自己坐庄时三家等额。未知退场座位按均匀分布估计。
        n = self.opponents
        if n is None:
            return round((main + 2 * other) * 2 / 3)
        if self.dealer is None:
            return round((main + 2 * other) * n / 3)
        if self.dealer == "self":
            return main * n
        seats = 3 - len(self.retired)
        share = 0 if self.dealer in self.retired or not seats else min(1, n / seats)
        return round(n * other + share * (main - other))


def previous(i):
    size = 9 if i < 27 else 4 if i < 31 else 3
    first = i // 9 * 9 if i < 27 else 27 if i < 31 else 31
    return first + (i - first - 1) % size


def red_tiles(hand):
    return frozenset(tiles._IDS[x] for x in hand if x.startswith("0"))


@lru_cache(maxsize=256)
def _material(base, win, reds, melds):
    """同一听口的立直、默听、荣和和自摸共用牌的编号。计分配置和役种不共享。"""
    used = [0] * 34
    all_tiles, groups = [], []

    def take(i, red=False):
        # 赤五占第 0 枚。普通五从第 1 枚开始，顺序不受副露中赤五的影响。
        if i in _FIVES and red:
            return 4 * i
        used[i] += 1
        return 4 * i + (used[i] % 4 if i in _FIVES else used[i] - 1)

    for kind, names in melds:
        group = sorted(take(tiles._IDS[x], x.startswith("0")) for x in names)
        meld = Meld(_KINDS[kind], group, opened=kind != "ankan")
        if not meld.is_valid():
            return None
        groups.append(meld)
        all_tiles.extend(group)
    for i, count in enumerate(base):
        if count:
            for j in range(count):
                all_tiles.append(take(i, j == 0 and i in reds))
    winning = take(win)
    all_tiles.append(winning)
    if len(set(all_tiles)) != len(all_tiles):
        return None
    aka = bool(reds) or any(x.startswith("0") for _, g in melds for x in g)
    return tuple(sorted(all_tiles)), winning, tuple(groups), aka


# 拆分荣和与自摸计价。同一个和牌张在两种情况下可能有不同役种，不能只按总番数共用结果。
@lru_cache(maxsize=16384)
def payment(base, win, reds, table, tsumo, riichi):
    """base 不含和牌张和已声明的牌组。未知自风不额外计役，按闲家估值。"""
    hand = _material(base, win, reds, table.melds)
    if not hand:
        return Payment()
    all_tiles, winning, groups, aka = hand
    config = HandConfig(
        is_tsumo=tsumo,
        is_riichi=riichi,
        player_wind=_WINDS.get(table.dealer),
        round_wind=EAST,
        options=OptionalRules(has_open_tanyao=True, has_aka_dora=aka),
    )
    result = HandCalculator.estimate_hand_value(
        all_tiles,
        winning,
        groups,
        [4 * i for i in table.indicators],
        config,
    )
    if not result.cost:
        return Payment()
    cost = result.cost
    points = table.tsumo(cost["main"], cost["additional"]) if tsumo else cost["main"]
    return Payment(result.han, result.fu, points, tuple(y.name for y in result.yaku))
