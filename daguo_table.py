"""大果的修罗进攻时序。只读取本次决策快照，不保存跨局状态。"""

from copy import copy
from itertools import combinations

import rust_attack
import tiles
import rust_table
from daguo_value import _base_points
from table_state import OTHERS, SEATS


# 两人对局在自己舍牌后余五张，正常顺序下自己最多再摸两次。
END_WALL = 5


def large_hint(table, scores, hand, index, shown):
    """没有完整推演时，沿用进攻模式原有的满贯估计。"""
    kept = tuple(hand[:index]) + tuple(hand[index + 1:]) + tuple(shown)
    counts = tiles._parse(kept)[1]
    native = rust_attack.large_hint(table, scores, counts, kept, len(hand))
    if native is not None:
        return native
    bonus = sum(counts[i] for i in table.dora) + sum(x.startswith("0") for x in kept)
    yaku = sum(counts[i] >= 3 for i in table.honors)
    if table.closed and (len(hand) - 2) // 3 + len(table.melds) == 4:
        yaku += int(not scores or scores[-1] >= 1000)
    return yaku > 0 and yaku + bonus >= 5


def endgame_safe(p, wall, tile):
    """仅给未听的合法同向听候选使用。非现物只代表不能确认安全。"""
    if not 0 <= wall <= END_WALL:
        return ()
    seats = {r.seat for r in p.rivals}
    retired = set(p.retired)
    if (len(p.rivals) != 3 or seats != set(OTHERS)
            or not retired <= seats or len(retired) != len(p.retired)
            or p.count not in (None, len(p.retired))):
        return ()
    active = p.active
    if not active or (wall > 1 and len(active) != 1):
        return ()
    # 牌河含占位符时不能只凭长度判断已经到了最后几张。
    if any(x not in tiles._IDS for row in (p.own, *(r.river for r in p.rivals)) for x in row):
        return ()
    native = rust_attack.endgame_safe(p, wall, tile)
    if native is not None:
        return native
    safe = frozenset.intersection(*(r.safe for r in active))
    cut = tiles._IDS[tile]
    # 立直后已确认通过的牌也不需要改切。用于替换的仍限于各家亲自打过的牌。
    if not safe or all(cut in r.safe or (r.sideways and r.declaration in r.river
                                        and any(tiles._IDS.get(x) == cut for x in r.passed))
                       for r in active):
        return ()
    if wall <= 1:
        # 已没有下一摸，未听时不再为了未来的进张冒险。
        return safe
    rival = active[0]
    if (not rival.sideways or rival.groups or len(rival.river) < 2
            or rival.declaration not in rival.river
            or len(p.scores) != 4 or p.dealer not in SEATS):
        return ()
    mine = p.scores[-1]
    gap = mine - p.scores[OTHERS.index(rival.seat)]
    # 追分、并分、或满贯可追上上一名时仍进攻。不把记录中的小局计数当作末局。
    limit = 12000 if p.dealer == "self" else 8000
    if gap <= 0 or any(0 <= score - mine <= limit for score in p.scores[:3]):
        return ()
    # 已立直的门清荣和按 30 符起算。七对子虽是 25 符，但另有两番。
    # 只算立直和这张牌自身的宝牌，不猜对手手牌，也不把供托、里宝算进去。
    han = 1 + p.dora.count(cut) + tile.startswith("0")
    base = _base_points(han, 30)
    minimum = ((6 if p.dealer == rival.seat else 4) * base + 99) // 100 * 100
    return safe if gap < 2 * minimum else ()


def remaining(p, river, melds, *, discarding):
    native = rust_attack.remaining(p, river, melds, discarding)
    if native is not None:
        return native
    # 被吃碰的牌移出牌河，与鸣后不摸牌的一次舍牌抵消。每个杠另耗一次补摸。
    # 本地历史也可能包含已被他家鸣走的自家舍牌，不能把它再加一遍。
    own = max(len(p.own), len(river) - len(p.own_called))
    used = own + sum(len(r.river) for r in p.rivals) + int(discarding)
    used += sum(len(g) == 4 for _, g in melds)
    used += sum(len(g) == 4 for r in p.rivals for g in r.groups)
    return max(0, min(70, 70 - used))


def _profile(rival, others):
    """只估计哪个座位可能打出和牌张。所有偏移均有上限，不产生防守成本。"""
    # 有连续弃牌证据的立直家，其现物更容易被其他未立直玩家跟打。
    safe = set()
    for r in others:
        if r.sideways and len(r.river) >= 2 and r.declaration in tiles._IDS:
            safe.update(r.safe)
            safe.update(tiles._IDS[x] for x in r.passed if x in tiles._IDS)
    if rival and rival.sideways and len(rival.river) >= 2:
        return (1.,) * 34
    river = [tiles._IDS[x] for x in rival.river if x in tiles._IDS] if rival else []
    exposed = [tiles._IDS[x] for g in rival.groups for x in g if x in tiles._IDS] if rival else []
    suits = [sum(i // 9 == s for i in river) for s in range(3)]
    melds = [sum(i // 9 == s for i in exposed) for s in range(3)]
    weights = []
    for i in range(34):
        factor = 1. + .08 * (i in river) + .20 * (i in safe)
        if i < 27:
            suit = i // 9
            if len(river) >= 6 and sum(suits) >= 4 and not suits[suit]:
                factor -= .12
            if melds[suit] >= 6 and melds[suit] == sum(melds):
                factor -= .26
        elif i in river:
            factor += .06
        weights.append(factor)
    return tuple(weights)


class Flow:
    """按座位枚举可行的剩余顺序。事件 0/1/2 是上家、对家、下家，3 是自摸。"""

    def __init__(self, p, wall, *, after="self", source=None):
        self.wall = wall
        pool = tuple(i for i in (2, 1, 0) if OTHERS[i] not in p.retired)
        n = p.opponents if p.opponents is not None else len(p.active) or 2
        self.payers = min(n, len(pool))
        rivals = {r.seat: r for r in p.active}
        # 立直家已经锁手，追立不会再改变这家的舍牌选择。
        self.declared = frozenset(i for i in pool if (r := rivals.get(OTHERS[i]))
                                  and (r.sideways or r.declaration in tiles._IDS))
        self.paths = []
        self.weights = []
        for seats in combinations(pool, self.payers):
            # 只知道退场人数时不臆定具体座位，但刚刚有舍牌的人一定在场。
            if source and source not in (OTHERS[i] for i in seats):
                continue
            order = (*seats, 3)
            if after != "self":
                start = order.index(OTHERS.index(after)) + 1
                order = order[start:] + order[:start]
            self.paths.append((order * (wall // len(order) + 1))[:wall] if seats else ())
            self.weights.append({
                i: _profile(rivals.get(OTHERS[i]), [rivals[OTHERS[j]] for j in seats
                                                   if j != i and OTHERS[j] in rivals])
                for i in seats
            })
        if not self.paths:
            self.paths, self.weights = [()], [{}]
        self._prepare()

    def _prepare(self, windows=None):
        self.draws = sum(path.count(3) for path in self.paths) / len(self.paths)
        self.pace = min(18, (70 - self.wall) // 4)
        self.early = max(0., (self.wall - 45) / 25)
        self.late = max(0., 1 - self.draws / 7)
        self.windows = windows or tuple(path[:5 * (self.payers + 1)] for path in self.paths)
        self.turns = max(path.count(3) for path in self.windows)
        self.throws = sum(len(path) - path.count(3) for path in self.windows) / len(self.windows)
        self._native = rust_table.flow(self)

    # 推演摸牌后还剩的行动机会。分支应从同一个原始巡序出发，否则后比较的候选会少算机会。
    def after_draw(self, *, same_window=False):
        # 放弃鸣牌等到下巡立直，或模拟一次进听后，不再享有此前的荣和和摸牌机会。
        def rest(path):
            return path[path.index(3)+1:] if 3 in path else ()

        later = copy(self)
        later.paths = [rest(path) for path in self.paths]
        later.wall = max(map(len, later.paths))
        # 对比跳过和鸣牌时要在同一时刻截止。局面早晚仍按真实牌山确定。
        later._prepare(tuple(rest(path) for path in self.windows) if same_window else None)
        return later

    # 根据剩余行动窗口分开累计自摸和荣和收入，避免把同一条路径上已经和牌的机会再次计入。
    def income(self, outs, draw, draw_points, total):
        """逐家计算荣和及自摸，最后不满一圈仍可荣和。每条路径只收取首次和牌。"""
        if self._native is not None:
            result = rust_table.income(self, outs, draw, draw_points, total)
            if result is not None:
                return result
        gain = finish = reach = 0.
        paths = []
        for path, weights in zip(self.windows, self.weights):
            rates = {}
            for i, factors in weights.items():
                mass = points = 0.
                for tile, count, value, locked_count in outs:
                    n = factors[tile] * (locked_count if i in self.declared else count)
                    mass += n
                    points += n * value
                rate = min(.45, mass / total)
                rates[i] = rate, rate * points / mass if mass else 0.
            paths.append(rates)
            survive = 1.
            taken = 0
            for seat in path:
                if seat == 3:
                    hit = min(1., draw / max(1, total - taken))
                    # 山读修正后，单张的自摸权重可能略小于一。
                    income = hit * draw_points / draw if draw else 0.
                    taken += 1
                else:
                    hit, income = rates[seat]
                gain += survive * income
                survive *= 1 - hit
                if seat == 3 and taken == 1:
                    reach += survive
            finish += 1 - survive
        size = len(self.paths)
        return gain / size, finish / size, reach / size, tuple(paths)
