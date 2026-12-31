"""大果进攻估值。每次决策只读一次公开信息，不改变实牌数和合法听口。"""

import rust_attack
import tiles


# 同色副露和牌河共同提供倾向证据。权重只用于估计某门牌的可得性，不从实牌库存直接扣张。
def _suits(rival):
    river = [tiles._IDS[x] // 9 for x in rival.river if x in tiles._IDS]
    groups = [tiles._IDS[x] // 9 for g in rival.groups for x in g if x in tiles._IDS]
    numbered = sum(s < 3 for s in river)
    for s in range(3):
        # 两副同色，或一副同色且中巡仍未切该门。单凭短牌河不判染手。
        fixed = groups.count(s)
        focused = fixed >= 3 and not any(j != s and j < 3 for j in groups)
        collecting = focused and (fixed >= 6 or (numbered >= 5 and s not in river))
        released = numbered >= 6 and river.count(s) * 2 >= numbered and not fixed
        yield -.12 if collecting else .045 if released else 0.


class Reads:
    def __init__(self, p, river, stock, left, counts):
        self.seat = p.honors[-1] if len(p.honors) > 4 else None
        result = rust_attack.reads(p, river, stock, left, counts)
        if result is not None:
            self.draw, self.ron, self.exposed = result
            return
        suit = [0.] * 3
        held = [1.] * 34
        for rival in p.rivals:
            retired = rival.seat in p.retired
            for s, change in enumerate(_suits(rival)):
                # 退场者持有的牌也不再流入牌河。仅在有牌色证据时小幅降权。
                suit[s] += change
                if retired and change < 0:
                    for i in range(9*s, 9*s+9):
                        held[i] *= .90
        public = tuple(4 - n - c for n, c in zip(left, counts))
        weight = [1.] * 34
        for i in range(27):
            if not stock[i]:
                continue
            # 相邻牌大量外露时，别人用这张组成顺子的可能性下降。
            walls = (i % 9 > 0 and public[i-1] >= 3) + (i % 9 < 8 and public[i+1] >= 3)
            weight[i] += max(-.18, min(.12, suit[i//9] + .04 * walls))
        # 按可摸库存归一化，只调相对命中率。送牌仍由原库存和在场人数处理。
        mass = sum(n * w for n, w in zip(stock, weight))
        scale = sum(stock) / mass if mass else 1.
        self.draw = tuple(w * scale for w in weight)
        self.ron = tuple(held)
        own = [tiles._IDS[x] for x in (p.own if len(p.own) >= len(river) else river)
               if x in tiles._IDS]
        self.exposed = (len(own) >= 7 and len(set(own)) == len(own)
                        and sum(i < 27 and 2 <= i % 9 <= 6 for i in own[:7]) >= 4)

    def single(self, i, live, declare):
        native = rust_attack.single(i, live, self.seat, self.exposed, declare)
        if native is not None:
            return native
        # 七对单骑。字牌一枚切比生张更容易被放出，枚数本身已在外层计入。
        factor = 1.
        if i >= 27:
            if i == 27:
                factor = .90
            elif i >= 31:
                factor = .94
            elif i == self.seat:
                factor = 1.06
            else:
                factor = 1.10
            if live == 3:
                factor *= .91
            elif live == 2:
                factor *= 1.06
        if declare and self.exposed and (i >= 27 or i % 9 in (0, 8)):
            factor *= .93
        return factor
