"""限时出牌的单手牌形比较。只枚举一张进张或和牌张，不展开下一巡。"""

from collections import Counter
from functools import lru_cache

import calls_ai
import daguo_table
import efficiency
from soul_score import Table, payment
import strategy
import tiles


def _known(hand, allowed):
    return tuple(i for i in allowed if 0 <= i < len(hand) and hand[i] in tiles._IDS)


def _distances(ids, counts, allowed):
    if len(ids) not in tiles._HAND_SIZES or -1 in ids or max(counts) > 4:
        return {}
    need = (len(ids) - 2) // 3
    return {t: efficiency.shanten(tiles._remove(counts, t), need) for t in {ids[i] for i in allowed}}


def tenpai_indices(hand, allowed):
    """在食替、立直亮牌等限制内取得所有听牌位置。临时排除前可据此区分漏读与无听。"""
    legal = _known(hand, allowed)
    ids, counts = tiles._parse(hand)
    distances = _distances(ids, counts, legal)
    return frozenset(i for i in legal if distances.get(ids[i]) == 0)


def _partial(hand, known, dora, preferred):
    # 读不全时不推断向听数。保留旧的孤字、刻子、唯一字牌雀头和宝牌保护。
    if preferred in known:
        return preferred
    plain = [i for i in known if hand[i][0] != "0"]
    ordinary = [i for i in plain if tiles._IDS[hand[i]] not in dora]
    safe = tiles.safe_indices(hand, ordinary or plain or known)
    return min(safe, key=lambda i: (hand[i][1] != "z", hand[i][0] not in "19", i))


@lru_cache(maxsize=4096)
def _draws(base, need, distance):
    # 只缓存有效牌种。每次按本帧公开信息计算余枚，振听仍需看已见尽的和牌张。
    return strategy._outs(base, need, distance, tuple(4 - n for n in base))


def _two_sided(base, need, live):
    # 两种和牌张相隔三格还不够，取掉中间的两面搭子后余下必须完整。
    return need > 0 and any(
        w < 27 and w % 9 <= 5 and w + 3 in live and base[w+1] and base[w+2]
        and tiles._complete(tiles._remove(base, w+1, w+2), need-1)
        for w in live
    )


def _table(shown, need, position, melds):
    dealer = position.dealer if position else None
    if melds:
        # 加杠时第四枚在 shown 末尾，牌组则仍在原先碰牌处，不能按顺序逐张比较。
        groups = tuple((kind, tuple(names)) for kind, names in melds)
        sizes = {"chi": 3, "pon": 3, "kan": 4, "ankan": 4, "kakan": 4}
        if (len(groups) != 4 - need
                or any(sizes.get(kind) != len(names) for kind, names in groups)
                or any(x not in tiles._IDS for x in shown)
                or Counter(shown) != Counter(x for _, names in groups for x in names)):
            return None
        return Table(groups, dealer=dealer)
    # 兼容只有平铺明牌的记录。无法还原杠的明暗时，仅判断牌面能确认的役。
    if len(shown) != (4 - need) * 3 or any(x not in tiles._IDS for x in shown):
        return None
    melds = []
    for j in range(0, len(shown), 3):
        group = tuple(shown[j:j+3])
        kind = "pon" if len({tiles._IDS[x] for x in group}) == 1 else "chi"
        melds.append((kind, group))
    return Table(tuple(melds), dealer=dealer)


def _has_yaku(base, win, shown, honors, table):
    # 分别判断每一张和牌张：断幺、役牌等可能仅有一侧能和。赤五和宝牌不能当役。
    if calls_ai.yaku(strategy._add(base, win), shown, honors):
        return True
    return table is not None and payment(base, win, frozenset(), table, False, False).points > 0


def _ready_rank(base, cut, need, shown, honors, table, left, past):
    waits = _draws(base, need, 0)
    furiten = cut in waits or not past.isdisjoint(waits)
    live = [w for w in waits if left[w]]
    valid = [w for w in live if _has_yaku(base, w, shown, honors, table)]
    # 门清无役还可门前清自摸。副露无役的和牌张不作为有效余枚。
    tsumo = live if table is not None and table.closed else valid
    ron = sum(left[w] for w in valid) if not furiten else 0
    copies = sum(left[w] for w in tsumo)
    # 先比较能否和牌，再按有效余枚排序。自摸和荣和都能和的牌各计一次。
    playable = (bool(copies), bool(ron), not furiten, bool(valid))
    width = (copies + ron, _two_sided(base, need, valid or tsumo), sum(left[w] for w in live))
    return playable, width


# 只比较已知可选下标。手牌不完整时不能把缺失位置当作某张有效牌参与精确向听计算。
def fallback_index(hand, known, dora, *, shown=(), river=(), position=None, preferred=None,
                   melds=(), level=None):
    """只在调用方经食替、亮牌、位置复核等限制后给出的下标里选。没有候选返回 None。"""
    known = _known(hand, known)
    if not known:
        return None
    dora = tuple(dora or (position.dora if position else ()))
    ids, counts = tiles._parse(hand)
    distances = _distances(ids, counts, known)
    if not distances:
        return _partial(hand, known, dora, preferred)
    low = min(distances.values())
    # 已算好的本巡决定（包括无听牌机会时的主动防守）只在越界或拆听时改写。
    if preferred in known and (low or distances[ids[preferred]] == 0):
        return preferred
    choices = [i for i in known if distances[ids[i]] == low]
    cuts = {ids[i] for i in choices}
    if len(cuts) == 1:
        return min(choices, key=lambda i: (hand[i][0] == "0", i))

    if melds and not shown:
        shown = tuple(x for _, group in melds for x in group)
    honors = position.honors if position else strategy.VALUE_HONORS
    risk = (0.,) * 34
    past = {tiles._IDS[x] for x in river if x in tiles._IDS}
    if position:
        past.update(tiles._IDS[x] for x in (*position.own, *position.own_called) if x in tiles._IDS)
        visible = position.visible(river, shown)
        if level != strategy.DAGUO:
            risk = position.danger(counts, visible)
        left = tuple(max(0, 4 - n - v) for n, v in zip(counts, visible))
    else:
        left = strategy._available(counts, river, shown)
    need = (len(hand) - 2) // 3
    table = _table(shown, need, position, melds) if not low else None
    ranks = {}
    for cut in cuts:
        base = tiles._remove(counts, cut)
        if low == 0:
            ranks[cut] = _ready_rank(base, cut, need, shown, honors, table, left, past)
        else:
            # 同向听、同样可做役时优先保留更多实际进张。打出去的这张不再计入余枚。
            copies = sum(left[w] for w in _draws(base, need, low))
            ranks[cut] = (not shown or calls_ai.yaku(base, shown, honors)), (copies,)

    def key(i):
        cut = ids[i]
        danger = risk[cut]
        premium = dora.count(cut) + int(hand[i][0] == "0")
        playable, width = ranks[cut]
        # 沿用常规策略的高危险分界。只有同样能听、同样能和时才因风险缩窄听口。
        return (playable, danger < .55, width, -premium, -danger,
                -tiles._guard(counts, cut), tiles._melds(tiles._remove(counts, cut)),
                cut not in honors, tuple(-x for x in tiles._priority(counts, cut)), -i)

    best = max(choices, key=key)
    if low and level == strategy.DAGUO and position:
        # 前台已停止等待时只复用现有牌形排序，不重开深算。已听和完整策略结果不走这里。
        wall = daguo_table.remaining(position, river, melds, discarding=True)
        safe = daguo_table.endgame_safe(position, wall, hand[best])
        if safe and (wall <= 1 or not daguo_table.large_hint(
                Table.read(position, melds), position.scores, hand, best, shown)):
            return max((i for i in choices if ids[i] in safe and (wall <= 1 or ranks[ids[i]][1][0])),
                       key=key, default=best)
    return best


# 保听是对原备选位置的二次约束。可选集合由上游排除禁打、灰牌和本巡已失败的位置。
def protect_tenpai(hand, allowed, preferred, *, shown=(), river=(), position=None, melds=(), level=None):
    """正常策略只拦截拆听或越界的推荐。没有合法听牌机会时不改写主动防守。"""
    return fallback_index(hand, allowed, position.dora if position else (),
                          shown=shown, river=river, position=position, preferred=preferred,
                          melds=melds, level=level)
