"""混天和魂天鸣牌。只执行客户端已提供且能唯一确定组合的操作。"""

from dataclasses import dataclass, field, replace

import rust_policy
import strategy as ai
import tiles

IDS = tiles._IDS


@dataclass(frozen=True)
class CallPlan:
    """吃碰前评估的舍牌和进张。牌名保留赤五，不保留尚未排好的牌位。"""

    tile: str
    shanten: int
    outs: tuple[int, ...]
    copies: int

    def summary(self):
        return dict(tile=self.tile, shanten=self.shanten,
                    outs=[ai.NAMES[i] for i in self.outs], copies=self.copies)


@dataclass(frozen=True)
class Call:
    kind: str
    meld: tuple
    rest: tuple
    forbidden: tuple = ()
    # 组合与余牌决定能否鸣牌。出牌建议不参与 offers 及实验策略的合法性比较。
    plan: CallPlan | None = field(default=None, compare=False)

    def with_discard(self, decision):
        plan = CallPlan(self.rest[decision.index], decision.shanten, tuple(decision.outs), decision.copies)
        return replace(self, plan=plan)


def yaku(c, shown, honors, waits=()):
    """检查能保留的役牌、断幺或染手路线。赤五、宝牌本身不能提供役。"""
    seen = tiles._parse(shown)[1]
    if any(seen[i] >= 3 or c[i] >= 3 for i in honors):
        return True
    present = {i for i, n in enumerate(c) if n or seen[i]} | set(waits)
    if not present.intersection(tiles._ORPHANS):
        return True
    return len({i // 9 for i in present if i < 27}) <= 1


def candidates(hand, shown, honors, banned, allowed):
    legal = [i for i in allowed if IDS.get(hand[i]) not in banned]
    if not shown or not ai.valid(hand):
        return legal
    ids, c = tiles._parse(hand)
    if rust_policy.enabled() and legal and len(hand) in tiles._HAND_SIZES:
        candidates = rust_policy.candidates(c, shown, honors, ids, legal)
        if candidates is not None:
            return candidates
    lines = []
    for i in legal:
        after = tiles._remove(c, ids[i])
        if not yaku(after, shown, honors):
            continue
        need = (len(hand) - 2) // 3
        if ai.distance(after, need) == 0:
            waits = ai._outs(after, need, 0, ())
            if not yaku(after, shown, honors, waits):
                continue
        lines.append(i)
    return lines or legal


def _chi(hand, tile):
    if tile >= 27:
        return None
    ids, _ = tiles._parse(hand)
    options = []
    for i in range(tile - 2, tile + 1):
        if i // 9 != (i + 2) // 9 or i < 0:
            continue
        used = [x for x in range(i, i + 3) if x != tile]
        if not all(x in ids for x in used):
            continue
        # 有多种顺子或赤五选择会弹出二级菜单。
        if any(len({v for v in hand if IDS[v] == x}) > 1 for x in used):
            return None
        banned = [tile]
        if i == tile and tile % 9 < 6:
            banned.append(tile + 3)
        if i + 2 == tile and tile % 9 >= 3:
            banned.append(tile - 3)
        options.append(([ids.index(x) for x in used], tuple(banned)))
    return options[0] if len(options) == 1 else None


def _can_kan(position, attack=False):
    if not position:
        return True
    if attack:
        return len(position.indicators) < 5
    return (
        position.threat < 0.75
        and len(position.indicators) < 5
        and not (position.lead > 7500 and position.opponents == 1)
    )


# 检查手牌和来源舍牌能否产生屏幕提示。这里失败说明证据不匹配，策略层应等待读清。
def matches_offer(hand, opts, position):
    """识别出的舍牌应能组成屏幕上每种鸣牌。多种吃法也算匹配，留给策略判断。"""
    if not position or not position.last or len(hand) not in (13, 10, 7, 4) or not ai.valid(hand):
        return False
    seat, code, _ = position.last
    if seat not in {r.seat for r in position.active} or code not in IDS or position.opponents == 0:
        return False
    tile = IDS[code]
    ids, counts = tiles._parse(hand)
    if rust_policy.enabled():
        native = rust_policy.offers(hand, ids, tile, seat == "left", opts, False)
        if native is not None:
            return native[0]
    if counts[tile] >= 4 or ("pon" in opts and counts[tile] < 2) or ("kan" in opts and counts[tile] != 3):
        return False
    if "chi" in opts:
        return seat == "left" and tile < 27 and any(
            start >= 0 and start // 9 == (start+2) // 9
            and all(counts[i] for i in range(start, start+3) if i != tile)
            for start in range(tile-2, tile+1)
        )
    return True


# 吃牌受上家方向约束。枚举组合和决定是否鸣牌分开，便于按下前用新画面重验同一个组合。
def offers(hand, opts, position, *, attack=False):
    """对已核对的提示，列出无需二次选择的组合和对应余牌。"""
    seat, code, _ = position.last
    ids, _ = tiles._parse(hand)
    tile = IDS[code]
    matches = [i for i, x in enumerate(ids) if x == tile]
    native = None
    if rust_policy.enabled():
        can_kan = "kan" in opts and len(matches) == 3 and _can_kan(position, attack)
        native = rust_policy.offers(hand, ids, tile, seat == "left", opts, can_kan)
    if native is not None:
        options = native[1]
    else:
        options = []
        if "pon" in opts and len(matches) == 2:
            options.append(("pon", matches, (tile,)))
        if "chi" in opts and seat == "left":
            seq = _chi(hand, tile)
            if seq:
                options.append(("chi", *seq))
        if "kan" in opts and len(matches) == 3 and _can_kan(position, attack):
            options.append(("kan", matches, ()))
    for kind, picks, banned in options:
        meld = tuple(hand[i] for i in picks) + (code,)
        rest = tuple(x for i, x in enumerate(hand) if i not in picks)
        yield Call(kind, meld, rest, banned)


def response(hand, opts, position, river, shown, *, attack=False):
    if not position or not position.last or len(hand) not in (13, 10, 7, 4) or not ai.valid(hand):
        return None
    seat, code, _ = position.last
    if seat in position.retired or seat == "self" or code not in IDS or position.opponents == 0:
        return None
    _, c = tiles._parse(hand)
    if c[IDS[code]] >= 4:
        return None
    need = (len(hand) - 1) // 3
    before = ai.distance(c, need)
    after_table = position.without_last()
    best = None
    for call in offers(hand, opts, position, attack=attack):
        kind, meld, rest, banned = call.kind, call.meld, call.rest, call.forbidden
        exposed = tuple(shown) + meld
        if kind == "kan":
            base = tiles._parse(rest)[1]
            if rust_policy.enabled():
                left = ai._stock(base, river, exposed, after_table)
                past = {IDS[x] for x in (*river, *position.own, *position.own_called) if x in IDS}
                live = rust_policy.open_kan(c, base, exposed, left, past, position.honors, before)
                if live is not None:
                    if live and (best is None or live > best[0]):
                        best = live, call
                    continue
            depth = ai.distance(base, need - 1)
            if depth != 0 or not yaku(base, exposed, position.honors):
                continue
            left = ai._stock(base, river, exposed, after_table)
            outs = ai._outs(base, need - 1, depth, left)
            # 原本就听牌时，只在不损失原听口且有确定役时允许大明杠。
            if before == 0 and not set(ai._outs(c, need, 0, left)).issubset(outs):
                continue
            past = {IDS[x] for x in (*river, *position.own, *position.own_called) if x in IDS}
            live = sum(left[w] for w in outs)
            if (
                live < 3
                or past.intersection(outs)
                or not yaku(base, exposed, position.honors, outs)
            ):
                continue
            score = live
        else:
            if before <= 0:
                continue
            allowed = candidates(rest, exposed, position.honors, banned, range(len(rest)))
            d = ai.decide(
                rest, ai.EXPERT, river, exposed, allowed, position=after_table, deep=False
            )
            if not d:
                continue
            base = tiles._parse(rest[: d.index] + rest[d.index + 1 :])[1]
            accepted = (rust_policy.can_call(base, exposed, position, d, before)
                        if rust_policy.enabled() else None)
            if accepted is False:
                continue
            if accepted is None:
                if d.fold or d.shanten >= before or d.shanten > 1 or d.furiten or not d.copies:
                    continue
                if not yaku(base, exposed, position.honors, d.outs if not d.shanten else ()):
                    continue
                if position.threat >= 0.77 and (d.shanten or d.danger > 0.39 or d.copies < 3):
                    continue
                if d.shanten and (d.copies < 5 or (position.opponents == 1 and position.lead > 7500)):
                    continue
            score = d.score - 20 * d.shanten
            call = call.with_discard(d)
        if best is None or score > best[0]:
            best = score, call
    return best[1] if best else None


def own_kan(hand, river, shown, pons, position, expert, *, attack=False):
    """返回唯一可执行的暗杠或加杠。补牌后再将对应牌计入已公开集合。"""
    if not ai.valid(hand) or not _can_kan(position, attack):
        return None
    ids, c = tiles._parse(hand)
    added = set(ids).intersection(pons)
    if c.count(4) + len(added) != 1:
        return None
    if not added:
        name = ai.concealed_kan(hand, river, shown, position)
        if not name:
            return None
        take = [x for x in hand if IDS[x] == IDS[name]]
        rest = tuple(x for x in hand if IDS[x] != IDS[name])
        return Call("ankan", tuple(take), rest)
    if not expert or not position or len(hand) not in (11, 8, 5, 2):
        return None
    tile = next(iter(added))
    if c[tile] != 1:
        return None
    if rust_policy.enabled():
        result = rust_policy.kan(c, ai._stock(c, river, shown, position), shown, tile,
                                 position, True)
        if result is not None:
            idx = ids.index(tile)
            rest = tuple(hand[:idx]) + tuple(hand[idx + 1 :])
            return Call("kakan", (hand[idx],), rest) if result else None
    base = tiles._remove(c, tile)
    need = (len(hand) - 2) // 3
    depth = ai.distance(base, need)
    if depth > 1 or depth > min(ai.distance(tiles._remove(c, x), need) for x in set(ids)):
        return None
    left = ai._stock(c, river, shown, position)
    waits = ai._outs(base, need, depth, left)
    if not sum(left[w] for w in waits):
        return None
    if depth == 0 and not yaku(base, shown, position.honors, waits):
        return None
    idx = ids.index(tile)
    return Call("kakan", (hand[idx],), tuple(hand[:idx]) + tuple(hand[idx + 1 :]))
