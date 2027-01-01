"""魂天的修罗离场偏好。分数只用于比较同一请求内的路线，不改实际收付。"""

from soul_defense import wait_income
from soul_endgame import draw_values
from table_state import SEATS


def last_share(scores):
    """同点时起家顺序未知，暂按并列人数均分末位风险。"""
    if len(scores) != 4 or scores[3] > min(scores[:3]):
        return 0.0
    return 1 / scores.count(scores[3])


class ExitPolicy:
    # 等价评估分，和策略原有的名次差、点数期望分开。
    LAST_COST = 3200

    def __init__(self, p):
        self.scores = p.scores
        self.last = last_share(p.scores)
        self.gap = p.scores[3] - min(p.scores[:3]) if len(p.scores) == 4 else None
        self.seats = tuple(SEATS.index(r.seat) for r in p.active)
        self.payers = p.opponents if p.opponents is not None else len(self.seats)
        self.dora = p.dora
        self.dealer = SEATS.index(p.dealer) if p.dealer in SEATS else None

    def change(self, scores, delta):
        after = tuple(s + d for s, d in zip(scores, delta))
        return self.LAST_COST * (self.last - last_share(after))

    def draw_edge(self, rivals):
        # 修罗罚符最大相对摆幅 4000。仅在可能跨越末位线时额外枚举。
        if self.gap is None or abs(self.gap) > 4000:
            return 0.
        _, (noten, ready) = draw_values(rivals, self.payers, self.scores, place=self.change)
        return ready - noten

    def danger(self, by_seat):
        if self.gap is None or self.last == 1:
            return 0.
        penalty = 0.
        for seat, probability, loss in by_seat:
            if probability:
                delta = [0.] * 4
                delta[SEATS.index(seat)] = loss / probability
                delta[3] = -loss / probability
                penalty -= probability * self.change(self.scores, delta)
        # 原评估仍按完整损失计分。额外的末位惩罚忽略一个百分点内的估计噪声。
        return max(0., penalty - 0.01 * self.LAST_COST)

    def reach_cost(self, miss):
        if self.gap is None or not 0 <= self.gap <= 1000:
            return 0.
        # 自和可收回立直棒。只在未和、且供托会跌到末位时附加代价。
        return -miss * self.change(self.scores, (0, 0, 0, -1000))

    def clears(self, points, *, tsumo=False):
        """末位时这次和牌能否脱四。荣和按可能的放铳者等权，退场者不付款。"""
        if not points:
            return 0.
        if self.gap is None or self.gap >= 0 or points > -self.gap:
            return 1.
        if not self.seats:
            return 0.
        delta = [0., 0., 0., points]
        if tsumo and self.payers == len(self.seats):
            # 和牌表已扣除退场者。用庄闲比例分摊实收，避免把实收再乘人数。
            weight = len(self.seats) + (self.dealer in self.seats)
            for i in self.seats:
                delta[i] = -points * (1 + (i == self.dealer)) / weight
            return self.change(self.scores, delta) / self.LAST_COST
        if tsumo and self.payers > 1:
            # 未确定具体退场者，不能认定第三名一定向自己付款。
            return self.change(self.scores, delta) / self.LAST_COST
        total = 0.
        for i in self.seats:
            delta[i] = -points
            total += self.change(self.scores, delta)
            delta[i] = 0.
        return total / (len(self.seats) * self.LAST_COST)

    def waits(self, waits, stock, turns, factor, extra_throws=0):
        """沿用和牌率模型，每种听口分开计算自摸和荣和能否脱四。"""
        # 用 1 作基数，使不能反超的合法和牌仍会终止后续摸牌。
        values = tuple((name, live, draw,
                        1 + self.clears(ron) if ron else 0,
                        1 + self.clears(tsumo, tsumo=True) if tsumo else 0)
                       for name, live, draw, ron, tsumo, *_ in waits)
        miss, reward, _ = wait_income(
            values, stock, self.payers, turns, self.dora, factor, extra_throws
        )
        win = 1 - miss
        useful = max(0., min(win, reward - win))
        return win, useful

    def progress(self, entry):
        # 一向听只有进听后平均打点，不能当作已知听口。
        if self.last != 1:
            return 1.
        if not entry:
            return 0.
        return max(self.clears(entry.ron), self.clears(entry.tsumo, tsumo=True))
