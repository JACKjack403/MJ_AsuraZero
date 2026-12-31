"""各档本地决策。按已知手牌和公开桌面估算，不假设能看到牌山。"""

from dataclasses import dataclass, replace
from itertools import combinations
from time import perf_counter
from typing import TYPE_CHECKING

import rust_policy
import rust_tiles
import tiles
from efficiency import shanten as distance

if TYPE_CHECKING:
    from soul import Forecast
    from soul_defense import Plan

ORIGINAL, STANDARD, EXPERT, SOUL, DAGUO = LEVELS = ("昏天", "浑天", "混天", "魂天", "大果模式")
# 两个集合按能力分组。共用搜索入口的档位仍可有不同估值，允许鸣牌也不等于每次都要鸣牌。
SOUL_LEVELS = (SOUL, DAGUO)
CALL_LEVELS = (EXPERT, *SOUL_LEVELS)
# 只在东风战中使用。未知自风不计入确定有役的牌。
VALUE_HONORS = (27, 31, 32, 33)
NAMES = tuple(k for k in tiles._IDS if not k.startswith("0"))
SEARCH_SECONDS = 0.085


# 返回一次搜索能用的秒数。外层还会按本巡剩余时间收紧，不能和屏幕倒计时相加。
def search_seconds(level):
    if level in SOUL_LEVELS:
        from soul import BUDGET

        return BUDGET
    return SEARCH_SECONDS


def valid(hand):
    ids, counts = tiles._parse(hand)
    return bool(ids) and -1 not in ids and max(counts) <= 4


def _add(counts, i):
    return counts[:i] + (counts[i] + 1,) + counts[i + 1 :]


def _available(counts, river, shown):
    left = [4 - n for n in counts]
    for label in (*river, *shown):
        if label in tiles._IDS:
            i = tiles._IDS[label]
            left[i] = max(0, left[i] - 1)
    return tuple(left)


def _outs(base, needed, shanten, left):
    if rust_tiles.backend is not None:
        result = rust_tiles.backend.outs(base, needed, shanten, left)
        if result is not None:
            return result
    # 振听检查也要看已经打光的和牌张。
    if shanten == 0:
        return tuple(
            i for i, n in enumerate(base) if n < 4 and tiles._complete(_add(base, i), needed)
        )
    return tuple(i for i, n in enumerate(left) if n and distance(_add(base, i), needed) < shanten)


def _shape(counts, honors=VALUE_HONORS):
    """同向听、接近的进张数下，偏好两面、役牌对子和手牌完整度。"""
    links = 0
    for i, n in enumerate(counts[:27]):
        if not n:
            continue
        if i % 9 < 8 and counts[i + 1]:
            links += 1 if i % 9 in (0, 7) else 3
        if i % 9 < 7 and counts[i + 2]:
            links += 1
    return links + 3 * tiles._melds(counts) + 2 * sum(counts[i] >= 2 for i in honors)


def _flexibility(tile, honors=VALUE_HONORS):
    """孤立牌同效时，保留可向两侧延伸的中张和能直接做役的字牌。"""
    if tile >= 27:
        return 1 if tile in honors else 0
    return 1 + min(3, tile % 9, 8 - tile % 9)


def _value(counts, needed):
    # 可从手牌确认的部分役。只作价值比较，不当成完整算番。
    value = sum(counts[i] >= 3 for i in VALUE_HONORS)
    if needed == 4:
        value += 2 * (counts.count(2) == 7)
        value += int(not any(counts[i] for i in tiles._ORPHANS))
        if sum(any(counts[i : i + 9]) for i in (0, 9, 18)) == 1:
            value += 3 if any(counts[27:]) else 6
    return value


@dataclass(frozen=True)
class Decision:
    index: int
    shanten: int
    outs: tuple[int, ...]
    copies: int
    furiten: bool
    score: float
    future: float = 0.0
    danger: float = 0.0
    fold: bool = False
    forecast: "Forecast | None" = None
    plan: "Plan | None" = None


def shura_wait(live, furiten, opponents):
    """相对听口分。按还在打的对手人数折算自摸，荣和保留全额。"""
    return live * (opponents / 3 + (0 if furiten else 1)) / 2


def _wait_score(live, furiten, position=None):
    if position:
        return live * (position.tsumo + (0 if furiten else 1)) / 2
    # 缺少局面时等权比较三种情形。
    return sum(shura_wait(live, furiten, n) for n in (1, 2, 3)) / 3


def _second(base, draws, needed, depth, left, drawable, river, deadline, position=None):
    """逐一模拟有效摸牌，比较随后最佳进张或听口，按可摸张数加权。"""
    if rust_policy.enabled() and draws and depth in (1, 2):
        if perf_counter() >= deadline:
            return None
        value = rust_policy.second(base, left, drawable, draws, river, depth, position)
        if value is not None:
            return value if perf_counter() < deadline else None
    total = 0
    for draw in draws:
        full = _add(base, draw)
        next_drawable = tiles._remove(drawable, draw)
        best = 0
        for cut, n in enumerate(full):
            if not n or cut == draw:
                continue
            if perf_counter() >= deadline:
                return None
            after = tiles._remove(full, cut)
            if distance(after, needed) != depth - 1:
                continue
            if depth == 2:
                waits = _outs(after, needed, 1, next_drawable)
                best = max(best, sum(next_drawable[w] for w in waits))
            else:
                waits = _outs(after, needed, 0, left)
                live = sum(left[w] - (w == draw) for w in waits)
                furiten = any(w in river or w == cut for w in waits)
                held = sum(left[w] - drawable[w] for w in waits)
                best = max(
                    best, _wait_score(live, furiten, position) - _wait_score(held, True, position)
                )
        total += drawable[draw] * best
    return total


def _stock(counts, river, shown, position):
    if position is None:
        return _available(counts, river, shown)
    return tuple(max(0, 4 - n - v) for n, v in zip(counts, position.visible(river, shown)))


def _fold_candidate(scores, risks, low, position, hand, positions):
    """有明显威胁时允许退向听。只有换牌能显著降险才拆牌。"""
    if low < 1 or position.threat < 0.77:
        return None
    push = min(risks[i] for i, v in scores.items() if v == low)
    protect = position.lead >= 7500
    if low == 1 and not protect and position.threat < 1.14 and len(position.own) < 11:
        return None
    safest = min(risks[i] for i in positions)
    if push < 0.55 or push - safest < 0.36:
        return None
    return min(
        positions,
        key=lambda i: (
            risks[i] + 0.12 * (scores[i] - low),
            position.dora.count(i),
            hand[positions[i]].startswith("0"),
        ),
    )


def decide(
    hand, level, river=(), shown=(), allowed=None, *,
    sent=(), position=None, deep=True, melds=(), riichi=None, locked=False, deadline=None, modules=None,
):
    """按手牌位置返回首选，allowed 可限制立直亮牌。读不全时交给调用者复读。"""
    if level not in LEVELS[1:]:
        raise ValueError("需要支持手牌分析的策略")
    if len(hand) not in tiles._HAND_SIZES or not valid(hand):
        return None
    started = perf_counter()
    limit = started + search_seconds(level)
    deadline = limit if deadline is None else min(limit, deadline)
    ids, counts = tiles._parse(hand)
    eligible = range(len(ids)) if allowed is None else tuple(allowed)
    seed = rust_policy.positions(hand, ids, counts, eligible) if rust_policy.enabled() else None
    if seed is not None:
        positions, scores = seed
    else:
        positions = {}
        for i in eligible:
            if 0 <= i < len(ids):
                t = ids[i]
                if t not in positions or hand[positions[t]].startswith("0"):
                    positions[t] = i
    if not positions:
        return None
    needed = (len(ids) - 2) // 3
    left = _stock(counts, river, shown, position)
    past = {tiles._IDS[x] for x in river if x in tiles._IDS}
    risks = (0.0,) * 34
    if position:
        past.update(tiles._IDS[x] for x in position.own + position.own_called if x in tiles._IDS)
        if level not in SOUL_LEVELS:
            risks = position.danger(counts, position.visible(river, shown))
    if seed is None:
        scores = {i: distance(tiles._remove(counts, i), needed) for i in positions}
    low = min(scores.values())
    # 送出的三张不会再从牌山摸入，但对手仍可能打出供荣和。
    drawable = left
    # 换出的牌可能已出现在对方牌河或副露中。只扣尚未公开的部分，避免把同一张牌从可摸数中减两次。
    if level in CALL_LEVELS and sent:
        # 送牌可能已在他家牌河或副露中现身，同种牌只减尚未解释的部分。
        sent_counts = tiles._parse(sent)[1]
        rivals = position.rivals if position else ()
        exposed = tiles._parse(x for r in rivals for row in (r.river, *r.groups) for x in row)[1]
        drawable = tuple(max(0, n - max(0, s - v)) for n, s, v in zip(left, sent_counts, exposed))
    battle = None
    if level in SOUL_LEVELS:
        from soul import Modules, select_discard

        if modules is None:
            modules = Modules()
        # 大果复用候选生成，在这里换用进攻估值和专用搜索。共用牌形代码的变化会同时影响多个档位。
        if level == DAGUO:
            from daguo import Attack
            from daguo_search import _kinds, select_discard

            battle = Attack(position, hand, positions, scores, left, drawable, locked,
                            shown=shown, melds=melds, model=modules.model, past=past, river=river,
                            sent=sent)
        elif position and position.active and position.opponents != 0:
            battle = modules.defense(position, hand, positions, scores, left, drawable, locked,
                                     model=modules.model)
    # 大果初筛与逐张计分使用同一组役牌。未知座位不猜自风，其他档沿用原估值。
    honors = battle.table.honors if level == DAGUO else VALUE_HONORS
    options = None
    if rust_policy.enabled():
        development = {}
        if level == DAGUO and low:
            for tile, idx in positions.items():
                if scores[tile] == low:
                    base = tiles._remove(counts, tile)
                    outs = tuple(i for i in _kinds(base, needed, low) if drawable[i])
                    development[tile] = battle.development.value(base, hand[idx].startswith("0"), outs)
        options = rust_policy.rank(hand, level, counts, left, drawable, past, honors, position,
                                   positions, scores, risks, development)
        if options and options[0].fold:
            return options[0]
    ranked = options is not None
    if not ranked:
        if position and level == EXPERT:
            fold = _fold_candidate(scores, risks, low, position, hand, positions)
            if fold is not None and scores[fold] > low:
                base = tiles._remove(counts, fold)
                outs = _outs(base, needed, scores[fold], drawable)
                return Decision(
                    positions[fold],
                    scores[fold],
                    outs,
                    sum(drawable[i] for i in outs),
                    False,
                    -risks[fold],
                    danger=risks[fold],
                    fold=True,
                )
        options = []
        for tile, idx in positions.items():
            if scores[tile] != low:
                continue
            base = tiles._remove(counts, tile)
            remaining = drawable if low else left
            if level == DAGUO:
                # 与后续推演复用牌形。听牌时须保留已见尽的和牌种类，供整组判振听。
                kinds = _kinds(base, needed, low)
                outs = tuple(i for i in kinds if remaining[i]) if low else kinds
            else:
                outs = _outs(base, needed, low, remaining)
            copies = sum(remaining[i] for i in outs)
            furiten = low == 0 and any(w == tile or w in past for w in outs)
            score = float(copies)
            if level in CALL_LEVELS:
                if low == 0:
                    value = sum(left[w] * min(4, _value(_add(base, w), needed)) * 0.28 for w in outs)
                    unavailable = sum(left[i] - drawable[i] for i in outs)
                    score = _wait_score(copies + value, furiten, position) - _wait_score(
                        unavailable, True, position
                    )
                else:
                    score += 0.16 * _shape(base, honors)
                    score += 1.2 * sum(base[h] >= 2 for h in honors)
                    if counts[tile] == 1 and low >= 2:
                        score -= 0.3 * _flexibility(tile, honors)
                    if level == DAGUO:
                        score += battle.development.value(base, hand[idx].startswith("0"), outs)
                score -= 2.0 * hand[idx].startswith("0")
            if position:
                if level == STANDARD and low == 0:
                    score = _wait_score(copies, furiten, position)
                premium = position.dora.count(tile)
                score -= premium * (2.7 if level in CALL_LEVELS else 1.1)
                if low == 0:
                    score += 0.24 * sum(left[w] * position.dora.count(w) for w in outs)
                # 听牌且有好形时更敢推。领先、残局或距听牌较远时优先保点。
                defense = 2.2 if not low else 6 if low == 1 else 13
                if position.lead >= 7500:
                    defense *= 1.35
                if position.opponents == 1 and not low and not furiten:
                    defense *= 0.78
                if level == STANDARD:
                    defense *= 0.35
                score -= defense * risks[tile] * (1.25 if hand[idx].startswith("0") else 1.0)
            options.append(Decision(idx, low, outs, copies, furiten, score, danger=risks[tile]))

    def key(d):
        i = ids[d.index]
        return (
            d.copies > 0,
            not d.furiten,
            d.score,
            not hand[d.index].startswith("0"),
            _shape(tiles._remove(counts, i), honors),
            -_flexibility(i, honors) if counts[i] == 1 else 0,
            d.index == len(hand) - 1,
        )

    if not ranked:
        options.sort(key=key, reverse=True)
    top = options[0]
    if level in SOUL_LEVELS:
        return select_discard(
            hand, options, left, drawable, past, position, shown, melds, riichi,
            deep=deep, started=started, deadline=deadline, battle=battle, modules=modules,
        )
    if (
        not deep
        or level != EXPERT
        or low not in (1, 2)
        or len(options) < 2
        or not top.copies
        or (position and position.threat >= 0.77)
    ):
        return top
    # 只比较前几个接近的候选。超时放弃整层，避免偏向先算的牌。
    futures = []
    close = [d for d in options[:3] if d.copies >= top.copies * 0.70]
    if len(close) < 2:
        return top
    for d in close:
        tile = ids[d.index]
        future = _second(
            tiles._remove(counts, tile),
            d.outs,
            needed,
            low,
            left,
            drawable,
            past | {tile},
            deadline,
            position,
        )
        if future is None:
            return top
        futures.append(future)
    if rust_policy.enabled():
        choice = rust_policy.deeper(counts, hand, ids, low, close, futures)
        if choice is not None:
            return choice
    deeper = [replace(d, score=d.score + future / (6 if low == 1 else 18), future=future)
              for d, future in zip(close, futures)]
    return max(deeper, key=key)


def exchange(hand, recommended=()):
    """比较所有换三张的组合，保护特殊手、成组牌和赤五，减少送同张。"""
    if len(hand) not in (13, 14) or not valid(hand):
        return ()
    ids, counts = tiles._parse(hand)

    official = frozenset(recommended)
    if rust_policy.enabled():
        legal = official if len(official) == 3 and official.issubset(range(len(hand))) else ()
        picks = rust_policy.exchange(0, hand, ids, legal, (), VALUE_HONORS)
        if picks is not None:
            return picks

    def key(picks):
        sent = [ids[i] for i in picks]
        kept = tiles._remove(counts, *sent)
        penalty = 5 * (3 - len(set(sent))) + 8 * sum(hand[i].startswith("0") for i in picks)
        return (distance(kept, 4), penalty - _shape(kept), sum(t in VALUE_HONORS for t in sent))

    options = combinations(range(len(hand)), 3)
    if len(official) != 3 or not official.issubset(range(len(hand))):
        return min(options, key=key)
    # 换入牌未知，只有保留手牌至少少两向听时才替换官方方案。
    # 同向听下优先保留原推荐位置，不额外送赤五。
    red = sum(hand[i].startswith("0") for i in official)
    candidates = (p for p in options if sum(hand[i].startswith("0") for i in p) <= red)
    def preference(p):
        shanten, cost, honors = key(p)
        return shanten, cost + 6 * len(official.difference(p)), honors

    best = min(candidates, key=preference)
    return best if key(best)[0] + 2 <= key(official)[0] else tuple(sorted(official))


def concealed_kan(hand, river=(), shown=(), position=None):
    """仅处理唯一暗杠。比较补牌前向听与进张，拒绝破坏已有听牌或特殊手。"""
    if len(hand) not in (14, 11, 8, 5) or not valid(hand):
        return None
    ids, c = tiles._parse(hand)
    if c.count(4) != 1:
        return None
    tile = c.index(4)
    if rust_policy.enabled():
        decision = rust_policy.kan(c, _stock(c, river, shown, position), shown, tile,
                                   position, False)
        if decision is not None:
            return NAMES[tile] if decision else None
    needed = (len(hand) - 2) // 3
    base = tiles._remove(c, tile, tile, tile, tile)
    after = distance(base, needed - 1)
    scores = {i: distance(tiles._remove(c, i), needed) for i in set(ids)}
    low = min(scores.values())
    if after > low:
        return None
    left = _stock(c, river, shown, position)
    new = _outs(base, needed - 1, after, left)
    live = sum(left[i] for i in new)
    if not live:
        return None
    for cut, s in scores.items():
        if s != low:
            continue
        old = _outs(tiles._remove(c, cut), needed, low, left)
        if low == 0 and set(new) != set(old):
            return None
        if after == low and live < sum(left[i] for i in old):
            return None
    return NAMES[tile]


def pon_options(hand, river=(), shown=()):
    """只碰确定有役且提速的牌。无法确认对方舍牌时，所有可能的碰都须满足条件。"""
    if len(hand) not in (13, 10, 7, 4) or not valid(hand):
        return {}
    ids, c = tiles._parse(hand)
    pairs = [i for i, n in enumerate(c) if n >= 2]
    if not pairs or any(i not in VALUE_HONORS or c[i] != 2 for i in pairs):
        return {}
    before = distance(c, (len(ids) - 1) // 3)
    options = {}
    for tile in pairs:
        rest = tuple(label for label in hand if tiles._IDS[label] != tile)
        meld = (NAMES[tile],) * 3
        d = decide(rest, STANDARD, river, (*shown, *meld))
        if not d or d.shanten >= before or d.shanten > 1 or d.furiten or not d.copies:
            return {}
        options[tuple(sorted(rest))] = meld
    return options
