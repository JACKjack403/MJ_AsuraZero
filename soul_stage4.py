"""魂天第四阶段。对手尚未退场时也保留基础防守与立直比较。"""

from functools import partial
from itertools import combinations
from time import perf_counter

import calls_ai
import rust_policy
import soul_calls
import strategy as ai
import tiles
from decision_core import Action, Current
from soul import Modules
from soul_endgame import Endgame, wall_left


def exchange(table, recommended, deadline):
    hand = table.hand
    if len(hand) not in (13, 14) or not ai.valid(hand):
        return ()
    ids, counts = tiles._parse(hand)
    official = tuple(sorted(set(recommended)))
    if len(official) != 3 or not set(official).issubset(range(len(hand))):
        official = ()
    dora = table.position.dora if table.position else ()
    honors = table.position.honors if table.position else ai.VALUE_HONORS

    if rust_policy.enabled():
        if perf_counter() >= deadline:
            raise TimeoutError
        picks = rust_policy.exchange(1, hand, ids, official, dora, honors)
        if picks is not None:
            if perf_counter() >= deadline:
                raise TimeoutError
            return picks

    def red(picks):
        return sum(hand[i].startswith("0") for i in picks)

    def depth(picks):
        return ai.distance(tiles._remove(counts, *(ids[i] for i in picks)), 4)

    # 保护推荐的稳定性。达到原门槛后再比较送给同一家的三张牌和保留牌形。
    target = depth(official) - 2 if official else 8
    best = official
    best_key = None
    limit = red(official) if official else 0
    for number, picks in enumerate(combinations(range(len(hand)), 3)):
        if number % 16 == 0 and perf_counter() >= deadline:
            raise TimeoutError
        if red(picks) > limit:
            continue
        sent = tuple(ids[i] for i in picks)
        kept = tiles._remove(counts, *sent)
        distance = ai.distance(kept, 4)
        if distance > target:
            continue
        gift = 8 * (3 - len(set(sent))) + 5 * sum(dora.count(i) for i in sent)
        ranks = sorted(sent)
        if (
            ranks[2] < 27
            and ranks[0] // 9 == ranks[2] // 9
            and ranks == list(range(ranks[0], ranks[0] + 3))
        ):
            gift += 8
        retained = ai._shape(kept) + 4 * sum(kept[i] >= 2 for i in honors)
        key = distance, red(picks), gift - retained, len(set(official).difference(picks))
        if best_key is None or key < best_key:
            best_key, best = key, picks
    return best


def _kan_safe(t, wall):
    p = t.position
    if not p:
        return True
    if t.level == ai.DAGUO:
        return wall > 5
    if wall <= 5 or (p.opponents == 1 and p.lead > 0 and wall <= 16):
        return False
    return not any(r.sideways or (len(r.groups) >= 3 and p.lead > 0) for r in p.active)


def respond(request, deadline, *, adjust=None):
    t = request.table
    if request.locked:
        return Action("pass")
    p = t.position
    if t.level == ai.DAGUO:
        from daguo_table import remaining

        wall = remaining(p, t.river, t.melds, discarding=False)
    else:
        wall = wall_left(p, t.river, t.melds, discarding=False)
    options = request.options
    if not _kan_safe(t, wall):
        options = tuple(k for k in options if k != "kan")
    if "kan" in options:
        kan = calls_ai.response(t.hand, ("kan",), p, t.river, t.shown, attack=t.level == ai.DAGUO)
        if kan and t.level == ai.DAGUO:
            from daguo_kan import consider

            take, info = consider(t, kan, wall, deadline - .008)
            if take:
                return Action("kan", call=kan, comparison=info)
            if "chi" not in options:
                return Action("pass", comparison=info)
            # 放弃杠后仍可独立比较同时提供的吃牌。
        elif kan:
            return Action("kan", call=kan)
    choices = tuple(c for c in calls_ai.offers(t.hand, options, p) if c.kind != "kan")
    if not choices:
        return Action("pass")
    try:
        call, comparison = soul_calls.compare(t, choices, wall, deadline - .008, adjust=adjust)
    except TimeoutError:
        # 只采纳完整比较，不能偏向先遍历到的吃碰。
        return Action("pass", comparison=(("reason", "比较未完成"),))
    return Action(call.kind if call else "pass", call=call, comparison=comparison)


# 魂天在出牌评估中注入残局比较。预留时间属于既有预算，不能再叠加到外部截止时刻。
class StageFour(Current):
    version = "soul-v3"

    def discard(self, request, deadline):
        # 给最后的攻守比较和动作核验留出余量。所有推演共用同一截止时间。
        defense = partial(Endgame, table=request.table, deep=request.deep, deadline=deadline)
        # 进听枚举和改良搜索都可能在单次计分中跨过软时限，提前结束可选层。
        return self._discard(request, deadline, Modules(defense=defense, reserve_seconds=0.024))

    def decide(self, request, deadline):
        t = request.table
        if request.kind == "exchange":
            picks = exchange(t, request.recommended, deadline)
            return Action("exchange", picks=picks) if picks else Action("wait")
        if request.kind == "response":
            return respond(request, deadline)
        if request.kind == "own_kan" and t.position:
            wall = wall_left(t.position, t.river, t.melds)
            if not _kan_safe(t, wall):
                return Action("pass")
        return super().decide(request, deadline)


# 大果继承请求分派，换牌、杠和出牌分别有自己的比较入口。不能只看父类判断最终走哪条路径。
class Daguo(StageFour):
    version = "daguo-v1"

    def decide(self, request, deadline):
        t = request.table
        if request.kind == "exchange":
            from daguo_exchange import exchange

            picks = exchange(t, request.recommended, deadline - .008)
            return Action("exchange", picks=picks) if picks else Action("wait")
        if request.kind == "own_kan" and t.position:
            from daguo_kan import consider
            from daguo_table import remaining

            wall = remaining(t.position, t.river, t.melds, discarding=True)
            if not _kan_safe(t, wall):
                return Action("pass")
            action = Current.decide(self, request, deadline)
            if not action.call:
                return action
            take, info = consider(t, action.call, wall, deadline - .008)
            return Action(action.kind, call=action.call, comparison=info) if take else Action(
                "pass", comparison=info)
        return super().decide(request, deadline)

    def discard(self, request, deadline):
        return self._discard(request, deadline, Modules(reserve_seconds=.024))
