"""用配套的 libriichi v4 从修罗快照计算单人牌山预测。"""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

import numpy as np

from table_state import SEATS
import tiles


LIBRARY = Path(__file__).with_name("models") / "libriichi.pyd"
DIGEST = "9481b1269f56d647e805580c3c883a4cdc4a6537248a05e692909a423e914362"


@lru_cache(maxsize=1)
def encoder():
    if sys.version_info[:2] != (3, 10) or sys.platform != "win32" or sys.maxsize < 2**32:
        return None
    try:
        if sha256(LIBRARY.read_bytes()).hexdigest() != DIGEST:
            return None
        spec = spec_from_file_location("libriichi", LIBRARY)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        if module.consts.obs_shape(4) == (1012, 34):
            return module.state.PlayerState
    except Exception:
        return None


def _pai(t):
    if t[1] == "z":
        return "ESWNPFC"[int(t[0]) - 1]
    return "5" + t[1] + "r" if t[0] == "0" else t


def rivers(t, wall):
    """只接受能按庄家、巡数、四家手数完整对齐的普通摸牌。"""
    p = t.position
    if (not p or p.dealer not in SEATS or len(p.indicators) != 1
            or p.opponents != 3 or p.retired or t.blocked or t.melds or t.shown
            or len(t.hand) != 14 or p.own_called or not 4 <= wall <= 69):
        return None
    by_seat = {r.seat: r for r in p.rivals}
    if set(by_seat) != set(SEATS[:3]) or any(r.groups or r.called for r in p.rivals):
        return None
    if t.river and p.own and t.river != p.own:
        return None
    rows = (p.own or t.river,) + tuple(by_seat[s].river for s in ("right", "top", "left"))
    me = (SEATS.index(p.dealer) + 1) % 4
    turns, seat = divmod(69 - wall, 4)
    if seat != me or any(len(row) != turns + ((j + me) % 4 < me)
                         for j, row in enumerate(rows)):
        return None
    seen = [tile for row in (*rows, p.indicators, t.hand) for tile in row]
    if any(tile not in tiles._IDS for tile in seen):
        return None
    if any(seen.count(red) > 1 for red in ("0m", "0p", "0s")):
        return None
    return me, rows


def _inventory(t, obs, stock):
    """单人预测只需余枚和自家弃牌。送出的牌只扣尚未公开的差额。"""
    p = t.position
    if (len(t.hand) + 3 * len(t.melds) != 14 or not 1 <= len(p.indicators) <= 5
            or {r.seat for r in p.rivals} != set(SEATS[:3]) or len(p.rivals) != 3
            or Counter(t.shown) != Counter(x for _, group in t.melds for x in group)):
        return None
    # 牌河截图可能比本地点击记录晚一张，也可能已去掉被鸣牌。与
    # Position.visible 同样按张数取并集，最终还要逐种核对可摸库存。
    own = list((Counter(p.own + p.own_called) | Counter(t.river)).elements())
    groups = [x for r in p.rivals for group in r.groups for x in group]
    # 被鸣走的自家弃牌也算振听，但已经在对手的副露中占了一枚。
    for x in p.own_called:
        if x not in groups:
            return None
        groups.remove(x)
    public = [x for r in p.rivals for x in r.river] + groups
    seen = [*t.hand, *t.shown, *p.indicators, *own, *public]
    if any(x not in tiles._IDS for x in (*seen, *t.sent)):
        return None
    available = 4 - np.rint(obs[835] * 4).astype(int)
    if stock is not None:
        extra = available - stock
        if np.any(extra < 0):
            return None
        for x in t.sent:
            i = tiles._IDS[x]
            if extra[i] > 0:
                public.append(x)
                seen.append(x)
                extra[i] -= 1
        if extra.any():
            return None
        available = np.asarray(stock)
    if any(seen.count(red) > 1 for red in ("0m", "0p", "0s")) or np.any(available < 0):
        return None
    if not np.array_equal(tiles._parse(seen)[1], 4 - available):
        return None
    return own, public, available


def _opening(t, own):
    # 起手还原为十三张。每次吃碰用两张手牌和一次真实的自家弃牌，
    # 刚吃碰尚未舍牌时保留完整手牌，不能凭空补一次摸牌。
    initial = list(t.hand if t.blocked else t.hand[:-1])
    moves = []
    for j, (kind, group) in enumerate(t.melds):
        ids = sorted(tiles._IDS[x] for x in group)
        if kind == "chi":
            if (len(ids) != 3 or ids[-1] >= 27 or ids[0] // 9 != ids[-1] // 9
                    or ids != list(range(ids[0], ids[0] + 3))):
                return None
        elif kind not in ("pon", "kan", "kakan", "ankan", "daiminkan"):
            return None
        elif len(set(ids)) != 1 or len(ids) != (3 if kind == "pon" else 4):
            return None
        initial.extend(group[:-1])
        cut = None
        if kind in ("chi", "pon") and not (t.blocked and j == len(t.melds) - 1):
            if not own:
                return None
            cut = own.pop(0)
            initial.append(cut)
        moves.append((kind, group, cut))
    if len(initial) != 13:
        return None
    return initial, moves


def predict(t, wall, obs, *, stock=None):
    """仅提取原版第 889 行起的预测，构造的事件不得进入牌河、动作或风险判断。"""
    p = t.position
    if (not p or p.dealer not in SEATS or "self" in p.retired
            or p.opponents == 0 or not 1 <= wall <= 69 or encoder() is None):
        return None
    if (p.opponents == 3 and not t.melds and not any(r.groups for r in p.rivals)
            and len(p.indicators) == 1 and rivers(t, wall) is None):
        return None
    # 退场后每轮消耗的牌减少。换算到四人预测的等效摸牌数，最多十七摸。
    horizon = min(17, wall // (1 + (p.opponents or 3)))
    if not horizon:
        return None
    target = wall if p.opponents in (None, 3) else 4 * horizon
    layout = _inventory(t, obs, stock)
    if layout is None:
        return None
    own, public, available = layout
    opening = _opening(t, own)
    if opening is None:
        return None
    initial, moves = opening
    draws = 70 - target - len(own) - int(not t.blocked) - sum(k == "ankan" for k, _, _ in moves)
    if draws < 0:
        return None
    me = (SEATS.index(p.dealer) + 1) % 4
    try:
        state = encoder()(me)

        def send(kind, **fields):
            state.update(json.dumps(dict(type=kind, **fields)))

        hands = [["?"] * 13 for _ in range(4)]
        hands[me] = list(map(_pai, initial))
        scores = p.scores[::-1] or (25000,) * 4
        send("start_kyoku", bakaze="E", kyoku=1, honba=0, kyotaku=0, oya=0,
             scores=scores[-me:] + scores[:-me],
             dora_marker=_pai(p.indicators[0]), tehais=hands)
        for marker in p.indicators[1:]:
            send("dora", dora_marker=_pai(marker))

        # 将牌山消耗和不可摸的库存分开输入。无法由快照推断鸣牌先后或送牌
        # 归属，临时分配给对手的槽位只用于扣库存，不会改变真实桌面。
        for j in range(draws):
            send("tsumo", actor=(me + 1 + j % 3) % 4, pai="?")
        for j, x in enumerate(public):
            send("dahai", actor=(me + 1 + j % 3) % 4, pai=_pai(x), tsumogiri=True)
        for x in own:
            send("tsumo", actor=me, pai=_pai(x))
            send("dahai", actor=me, pai=_pai(x), tsumogiri=True)
        for kind, group, cut in moves:
            if kind == "ankan":
                send("tsumo", actor=me, pai=_pai(group[-1]))
                send("ankan", actor=me, consumed=list(map(_pai, group)))
                continue
            other = (me + 3) % 4
            tile = _pai(group[-1])
            send("dahai", actor=other, pai=tile, tsumogiri=True)
            # 加杠与大明杠在单人预测中使用同一明杠牌组。
            send("daiminkan" if len(group) == 4 else kind, actor=me, target=other,
                 pai=tile, consumed=list(map(_pai, group[:-1])))
            if cut:
                send("dahai", actor=me, pai=_pai(cut), tsumogiri=False)
        if not t.blocked:
            send("tsumo", actor=me, pai=_pai(t.hand[-1]))
        native, _ = state.encode_obs(4, False)
        if (native.shape == obs.shape and np.array_equal(native[:7], obs[:7])
                and np.array_equal(native[835] * 4, 4 - available)
                and np.array_equal(native[26], obs[26])
                and abs(native[717, 0] - target / 69) < 1e-6
                and np.isfinite(native[889:]).all() and native[889:].any()):
            return native[889:]
    except Exception:
        return None
