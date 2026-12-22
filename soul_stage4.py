"""魂天第四阶段。对手尚未退场时也保留基础防守与立直比较。"""

from functools import partial
from itertools import combinations
from time import perf_counter

import calls_ai
import soul_opponents
import strategy as ai
import tiles
from decision_core import Action, Current
from soul import Modules
from soul_endgame import Endgame, draw_values, ready_chance, wall_left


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
    if wall <= 5 or (p.opponents == 1 and p.lead > 0 and wall <= 16):
        return False
    return not any(r.sideways or (len(r.groups) >= 3 and p.lead > 0) for r in p.active)


def respond(request, deadline):
    t = request.table
    p = t.position
    wall = wall_left(p, t.river, t.melds, discarding=False)
    options = request.options
    if not _kan_safe(t, wall):
        options = tuple(k for k in options if k != "kan")
    original = calls_ai.response(t.hand, options, p, t.river, t.shown)
    if original and original.kind == "kan":
        return original
    need = (len(t.hand) - 1) // 3
    before = ai.distance(tiles._parse(t.hand)[1], need)
    if before <= 0:
        return None
    rivals = tuple(soul_opponents.read(r, p) for r in p.active)
    payers = p.opponents if p.opponents is not None else len(rivals)
    late = 0 < wall <= 2 * (payers + 1)
    after = p.without_last()
    best = None
    for call in calls_ai.offers(t.hand, options, p):
        if perf_counter() >= deadline:
            raise TimeoutError
        if call.kind == "kan":
            continue
        shown = t.shown + call.meld
        allowed = calls_ai.candidates(
            call.rest, shown, p.honors, call.forbidden, range(len(call.rest))
        )
        d = ai.decide(call.rest, ai.EXPERT, t.river, shown, allowed, position=after, deep=False)
        if not d or d.fold or d.shanten >= before or d.shanten > 1:
            continue
        ids, counts = tiles._parse(call.rest)
        left = ai._stock(counts, t.river, shown, after)
        risk = soul_opponents.risk(
            ids[d.index],
            rivals,
            tuple(4 - n for n in left),
            p,
            red=call.rest[d.index].startswith("0"),
        )
        base = tiles._remove(counts, ids[d.index])
        legal_win = (
            d.copies
            and not d.furiten
            and calls_ai.yaku(base, shown, p.honors, d.outs if not d.shanten else ())
        )
        score = 0
        if late and not d.shanten and ready_chance(d, 0, left, base, tiles._parse(shown)[1]):
            # 最后两巡允许无役形式听牌。保留食替限制，和牌仍以客户端按钮为准。
            points, places = draw_values(rivals, payers, p.scores)
            score = (points[1] - points[0] + places[1] - places[0]) * (
                0.8 if wall <= payers else 0.55
            )
            if legal_win:
                score += 45 * d.copies
        elif legal_win and call == original:
            score = (1100 if not d.shanten else 280) + 40 * d.copies
        elif legal_win and not d.shanten and d.copies >= 3 and p.threat < 0.77:
            score = 650 + 40 * d.copies
        else:
            continue
        score -= risk.loss * (1.4 if p.lead > 0 else 1)
        if score > 0 and (best is None or score > best[0]):
            best = score, call.with_discard(d)
    return best[1] if best else None


class StageFour(Current):
    version = "soul-v2"

    def discard(self, request, deadline):
        # 给最后的攻守比较和动作核验留出余量。所有推演共用同一截止时间。
        defense = partial(Endgame, table=request.table, deep=request.deep, deadline=deadline)
        return self._discard(request, deadline, Modules(defense=defense, reserve_seconds=0.008))

    def decide(self, request, deadline):
        t = request.table
        if request.kind == "exchange":
            picks = exchange(t, request.recommended, deadline)
            return Action("exchange", picks=picks) if picks else Action("wait")
        if request.kind == "response":
            call = respond(request, deadline)
            return Action(call.kind, call=call) if call else Action("pass")
        if request.kind == "own_kan" and t.position:
            wall = wall_left(t.position, t.river, t.melds)
            if not _kan_safe(t, wall):
                return Action("pass")
        return super().decide(request, deadline)
