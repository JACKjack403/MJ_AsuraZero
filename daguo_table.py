"""大果的修罗进攻时序。只读取本次决策快照，不保存跨局状态。"""

from copy import copy
from itertools import combinations

import tiles
from table_state import OTHERS


def remaining(p, river, melds, *, discarding):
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
