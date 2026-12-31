"""魂天与大果共用的日麻计分。两种后端共用实牌编号和退场分摊。"""

import ctypes
from dataclasses import dataclass
from functools import cached_property, lru_cache

from mahjong.constants import EAST
from mahjong.hand_calculating.hand import HandCalculator
from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules
from mahjong.meld import Meld

import rust_tiles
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


# 仅包括本项目配置可触发的役，按 mahjong 2.3.0 的 yaku_id 排序。
# 位次是 native/src/score.rs 的 asura_score_v1 接口的一部分。
_YAKU = (
    "Menzen Tsumo", "Riichi", "Pinfu", "Tanyao", "Iipeiko",
    "Yakuhai (haku)", "Yakuhai (hatsu)", "Yakuhai (chun)",
    "Yakuhai (seat wind east)", "Yakuhai (seat wind south)", "Yakuhai (seat wind west)",
    "Yakuhai (seat wind north)", "Yakuhai (round wind east)",
    "Sanshoku Doujun", "Ittsu", "Chantai", "Honroutou", "Toitoi", "San Ankou",
    "San Kantsu", "Sanshoku Doukou", "Chiitoitsu", "Shou Sangen", "Honitsu",
    "Junchan", "Ryanpeikou", "Chinitsu", "Kokushi Musou", "Chuuren Poutou",
    "Suu Ankou", "Daisangen", "Shousuushii", "Ryuuiisou", "Suu Kantsu",
    "Tsuu Iisou", "Chinroutou", "Dai Suushii", "Kokushi Musou Juusanmen Matchi",
    "Suu Ankou Tanki", "Daburu Chuuren Poutou", "Dora", "Aka Dora",
)
_MELD_CODES = {Meld.CHI: 1, Meld.PON: 2, Meld.KAN: 3, Meld.SHOUMINKAN: 3}


class _ScoreInput(ctypes.Structure):
    _fields_ = [("tiles", ctypes.c_uint8 * 18), ("melds", ctypes.c_uint8 * 8),
                ("indicators", ctypes.c_uint8 * 5), ("winning", ctypes.c_uint8),
                ("wind", ctypes.c_uint8), ("tsumo", ctypes.c_uint8),
                ("riichi", ctypes.c_uint8), ("aka", ctypes.c_uint8)]


class _Score(ctypes.Structure):
    _fields_ = [("mask", ctypes.c_uint64), ("main", ctypes.c_uint32),
                ("other", ctypes.c_uint32), ("han", ctypes.c_uint32), ("fu", ctypes.c_uint32)]


@lru_cache(maxsize=1)
def _score_function(lib):
    fn = getattr(lib, "asura_score_v1", None)
    if fn is not None:
        fn.argtypes = (_ScoreInput,)
        fn.restype = _Score
    return fn


@lru_cache(maxsize=512)
def _names(mask):
    return tuple(name for i, name in enumerate(_YAKU) if mask & (1 << i))


def _native_payment(hand, table, tsumo, riichi):
    """None 表示回到原计分器。空 Payment 表示正常计算结果为无役或未和。"""
    fn = _score_function(rust_tiles.backend.lib)
    if fn is None:
        return None
    all_tiles, winning, groups, aka = hand
    if (not 14 <= len(all_tiles) <= 18 or len(groups) > 4 or len(table.indicators) > 5
            or all_tiles[0] < 0 or all_tiles[-1] >= 136
            or any(not 0 <= i < 34 for i in table.indicators)):
        return None
    melds = bytearray()
    for g in groups:
        melds.extend((g.tiles[0] // 4, _MELD_CODES[g.type] if g.opened else 4))
    raw = (bytes(all_tiles).ljust(18, b"\xff") + melds.ljust(8, b"\xff")
           + bytes(table.indicators).ljust(5, b"\xff")
           + bytes((winning, _WINDS.get(table.dealer, 255), bool(tsumo), bool(riichi), aka)))
    try:
        result = fn(_ScoreInput.from_buffer_copy(raw))
    except (ctypes.ArgumentError, OSError):
        return None
    if not result.mask:
        return Payment() if not (result.han or result.fu or result.main or result.other) else None
    if (result.mask >= 1 << len(_YAKU) or not 1 <= result.han <= 78 or result.fu > 170
            or not 0 < result.main <= 288000 or result.other > result.main
            or bool(result.other) != bool(tsumo)):
        return None
    points = table.tsumo(result.main, result.other) if tsumo else result.main
    return Payment(result.han, result.fu, points, _names(result.mask))


# 拆分荣和与自摸计价。同一个和牌张在两种情况下可能有不同役种，不能只按总番数共用结果。
@lru_cache(maxsize=16384)
def payment(base, win, reds, table, tsumo, riichi):
    """base 不含和牌张和已声明的牌组。未知自风不额外计役，按闲家估值。"""
    hand = _material(base, win, reds, table.melds)
    if not hand:
        return Payment()
    if rust_tiles.backend is not None and rust_tiles.decision_enabled():
        result = _native_payment(hand, table, tsumo, riichi)
        if result is not None:
            return result
    return _python_payment(hand, table, tsumo, riichi)


def _python_payment(hand, table, tsumo, riichi):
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
