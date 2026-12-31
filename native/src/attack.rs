//! 大果的山读、末巡与最终取舍。只使用本次已确认的座位和候选，原下标留在调用方。
use super::Hand;
use std::panic::catch_unwind;

const ALL: u64 = (1 << 34) - 1;
const EMPTY: u8 = 255;

#[repr(C)]
pub struct Evidence {
    stock: Hand,
    left: Hand,
    held: Hand,
    // 每家三门的牌河张数、三门的明牌张数、退场标志
    rivals: [[u8; 7]; 3],
    own: [u8; 70],
    size: u8,
}

#[repr(C)]
pub struct Reads {
    draw: [f64; 34],
    ron: [f64; 34],
    exposed: i32,
}

fn read(e: Evidence) -> Option<Reads> {
    if e.stock.iter().chain(&e.left).chain(&e.held).any(|&n| n > 4) {
        return None;
    }
    let mut suits = [0.; 3];
    let mut ron = [1.; 34];
    for r in e.rivals {
        let number = r[..3].iter().map(|&n| i32::from(n)).sum::<i32>();
        let fixed = r[3..6].iter().map(|&n| i32::from(n)).sum::<i32>();
        for s in 0..3 {
            let exposed = i32::from(r[s + 3]);
            if exposed == fixed && exposed >= 3 && (exposed >= 6 || (number >= 5 && r[s] == 0)) {
                suits[s] -= 0.12;
                if r[6] == 1 {
                    for v in &mut ron[9 * s..9 * s + 9] {
                        *v *= 0.90;
                    }
                }
            } else if number >= 6 && 2 * i32::from(r[s]) >= number && exposed == 0 {
                suits[s] += 0.045;
            }
        }
    }
    let mut draw = [1.; 34];
    let wall = |i: usize| i32::from(e.left[i] + e.held[i] <= 1);
    let mut mass = 0.;
    let mut total = 0.;
    for (i, w) in draw.iter_mut().enumerate() {
        if i < 27 && e.stock[i] != 0 {
            let walls =
                if i % 9 == 0 { 0 } else { wall(i - 1) } + if i % 9 == 8 { 0 } else { wall(i + 1) };
            *w += (suits[i / 9] + 0.04_f64 * f64::from(walls)).clamp(-0.18, 0.12);
        }
        let n = f64::from(e.stock[i]);
        mass += n * *w;
        total += n;
    }
    if mass > 0. {
        let scale = total / mass;
        for w in &mut draw {
            *w *= scale;
        }
    }
    let own = e.own.get(..usize::from(e.size))?;
    let mut mask = 0_u64;
    for &i in own {
        if i >= 34 {
            return None;
        }
        mask |= 1 << i;
    }
    let exposed = own.len() >= 7
        && mask.count_ones() as usize == own.len()
        && own[..7]
            .iter()
            .filter(|&&i| i < 27 && (2..=6).contains(&(i % 9)))
            .count()
            >= 4;
    Some(Reads {
        draw,
        ron,
        exposed: i32::from(exposed),
    })
}

#[no_mangle]
pub extern "C" fn asura_attack_reads(e: Evidence) -> Reads {
    catch_unwind(|| read(e)).ok().flatten().unwrap_or(Reads {
        draw: [0.; 34],
        ron: [0.; 34],
        exposed: -1,
    })
}

#[no_mangle]
pub extern "C" fn asura_attack_single(
    i: i32,
    live: i32,
    seat: i32,
    exposed: i32,
    declare: i32,
) -> f64 {
    if !(0..34).contains(&i) || !(0..=4).contains(&live) {
        return -1.;
    }
    let mut factor = 1.;
    if i >= 27 {
        factor = match i {
            27 => 0.90,
            31..=33 => 0.94,
            _ if i == seat => 1.06,
            _ => 1.10,
        };
        if live == 3 {
            factor *= 0.91;
        }
        if live == 2 {
            factor *= 1.06;
        }
    }
    if declare != 0 && exposed != 0 && (i >= 27 || matches!(i % 9, 0 | 8)) {
        factor *= 0.93;
    }
    factor
}

#[no_mangle]
pub extern "C" fn asura_attack_wall(
    own: i32,
    local: i32,
    called: i32,
    discarding: i32,
    rivers: i32,
    quads: i32,
) -> i32 {
    if [own, local, called, rivers, quads]
        .iter()
        .any(|n| !(0..=280).contains(n))
        || !matches!(discarding, 0 | 1)
    {
        return -1;
    }
    // 被鸣走的自家舍牌不能重复扣，所有杠都要计入补摸。
    (70 - own.max(local - called) - rivers - discarding - quads).max(0)
}

#[no_mangle]
pub extern "C" fn asura_attack_large(
    counts: super::Counts,
    dora: super::Counts,
    honors: u64,
    red: i32,
    closed: i32,
    size: i32,
    melds: i32,
    can_pay: i32,
) -> i32 {
    if honors > ALL
        || !(2..=14).contains(&size)
        || !(0..=4).contains(&melds)
        || !(0..=3).contains(&red)
        || counts.tiles.iter().any(|&n| n > 4)
        || dora.tiles.iter().any(|&n| n > 5)
    {
        return -1;
    }
    let mut yaku = i32::from(closed != 0 && (size - 2) / 3 + melds == 4 && can_pay != 0);
    let mut bonus = red;
    for (i, (&n, &d)) in counts.tiles.iter().zip(&dora.tiles).enumerate() {
        bonus += i32::from(n) * i32::from(d);
        yaku += i32::from(n >= 3 && honors & (1 << i) != 0);
    }
    i32::from(yaku != 0 && yaku + bonus >= 5)
}

#[repr(C)]
pub struct LastTurn {
    safe: [u64; 3],
    passed: [u64; 3],
    scores: [i32; 4],
    active: u8,
    declared: u8,
    closed: u8,
    long_river: u8,
    dealer: u8,
    wall: u8,
    cut: u8,
    bonus: u8,
}

fn safe_tiles(p: LastTurn) -> Option<i64> {
    if p.active > 7
        || p.cut >= 34
        || p.bonus > 6
        || p.wall > 5
        || p.safe.iter().chain(&p.passed).any(|&m| m > ALL)
    {
        return None;
    }
    if p.active == 0 || (p.wall > 1 && p.active.count_ones() != 1) {
        return Some(0);
    }
    let mut safe = ALL;
    let mut avoid = false;
    for i in 0..3 {
        if p.active & (1 << i) != 0 {
            safe &= p.safe[i];
            // 立直后通过的牌只保护原选择，不能作为改切依据。
            let passed = if p.declared & (1 << i) != 0 {
                p.passed[i]
            } else {
                0
            };
            avoid |= (p.safe[i] | passed) & (1 << p.cut) == 0;
        }
    }
    if !avoid || safe == 0 {
        return Some(0);
    }
    if p.wall <= 1 {
        return Some(safe as i64);
    }
    if p.active & p.closed & p.declared & p.long_river == 0 || p.dealer > 3 {
        return Some(0);
    }
    let seat = p.active.trailing_zeros() as usize;
    let mine = i64::from(p.scores[3]);
    let gap = mine - i64::from(p.scores[seat]);
    let limit = if p.dealer == 3 { 12000 } else { 8000 };
    if gap <= 0
        || p.scores[..3]
            .iter()
            .any(|&s| (0..=limit).contains(&(i64::from(s) - mine)))
    {
        return Some(0);
    }
    // 只比较立直及切牌本身的宝牌。分差恰好相等不改变原选择。
    let base = match 1 + p.bonus {
        1..=4 => (30_i64 << (3 + p.bonus)).min(2000),
        5 => 2000,
        _ => 3000,
    };
    let minimum = ((if usize::from(p.dealer) == seat { 6 } else { 4 }) * base + 99) / 100 * 100;
    Some(if gap < 2 * minimum { safe as i64 } else { 0 })
}

#[no_mangle]
pub extern "C" fn asura_attack_safe(p: LastTurn) -> i64 {
    catch_unwind(|| safe_tiles(p)).ok().flatten().unwrap_or(-1)
}

// 未听路线沿用 Battle 的点数次序，剔除已计入向听价值的推演分。
// 不把两摸打点、进听率和原始牌效合并后再统一打折。
#[repr(C)]
pub struct Forecast {
    score: f64,
    future: f64,
    ready3: f64,
    tsumo5: f64,
    gain5: f64,
    ron5: f64,
    quality: f64,
    bonus: f64,
    late: f64,
    depth: i32,
    payers: i32,
    copies: i32,
    paths: i32,
    forecast: i32,
    entry: i32,
}

#[repr(C)]
pub struct Value {
    gain: f64,
    value: f64,
    net: f64,
}

#[no_mangle]
pub extern "C" fn asura_attack_value(f: Forecast) -> Value {
    if !(1..=8).contains(&f.depth)
        || !(0..=3).contains(&f.payers)
        || !(0..=136).contains(&f.copies)
        || f.paths < 0
        || !(0.0..=1.0).contains(&f.late)
    {
        return Value {
            gain: f64::NAN,
            value: f64::NAN,
            net: f64::NAN,
        };
    }
    let factor = match f.depth {
        1 => 17.,
        2 => 9.,
        3 => 3.,
        _ => 1.25,
    };
    let base = if f.copies == 0 {
        -80.
    } else {
        (f.score - f.future) * factor + if f.depth == 1 { 130. } else { 0. }
    };
    if f.forecast == 0 {
        return Value {
            gain: 0.,
            value: base,
            net: 0. + base,
        };
    }
    let mut value = base;
    let mut speed = (300. + 240. * f.late) * f.ready3 + 600. * f.tsumo5;
    if f.copies != 0 {
        value += 110. * f.ready3 + 4. * f.quality;
        if f.entry != 0 {
            value += 120. * f.bonus;
        }
    }
    if f.entry != 0 {
        speed += 90. * (1. - f.late) * f.bonus;
    }
    value += speed;
    let mut gain = f.gain5 + 0.68 * f64::from(f.payers) * f.ron5;
    if f.depth >= 2 {
        let paths = f64::from(f.paths);
        let weight = paths / (paths + 32.);
        value = base + weight * (value - base);
        gain *= weight;
    }
    Value {
        gain,
        value,
        net: value + gain,
    }
}

// 每张至多立直和默听两个选项。返回的是输入中的相对次序，绝不构造新牌位。
const LIMIT: usize = 28;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Row {
    net: f64,
    gain: f64,
    ready: f64,
    price: f64,
    bonus: f64,
    loss: f64,
    draw_points: f64,
    copies: i32,
    draw_pairs: i32,
    ron_pairs: i32,
    dead: i32,
    blocked: i32,
    total: i32,
    kept: i32,
    cut: u8,
    premium: u8,
    shanten: u8,
    furiten: u8,
    forecast: u8,
    entry: u8,
    discount: u8,
}

impl Row {
    fn comparable(&self, d: &Self, saves: bool) -> bool {
        self.shanten == d.shanten
            && d.copies != 0
            && d.copies >= self.copies - if saves { 2 } else { 1 }
            && f64::from(d.copies) >= 0.75 * f64::from(self.copies)
            && (self.forecast == 0
                || d.forecast == 0
                || (d.ready + 0.04 >= self.ready
                    && (self.entry == 0
                        || d.entry == 0
                        || (d.dead <= self.dead
                            && d.blocked <= self.blocked
                            && d.price >= 0.85 * self.price))))
    }

    fn faster(&self, d: &Self) -> bool {
        self.entry != 0
            && d.entry != 0
            && d.shanten == 1
            && d.copies > self.copies
            && d.draw_pairs > 0
            && d.draw_pairs >= self.draw_pairs
            && d.ron_pairs >= self.ron_pairs
            && d.draw_points >= self.draw_points
            && d.blocked <= self.blocked
            && d.dead <= self.dead
            && d.premium <= self.premium
    }

    // 字典序完全对应 WaitModel.rank。未听/未算完时只保留振听标志和净收益。
    fn rank(&self, mode: u8) -> (bool, bool, f64, i32, i32, i32) {
        if mode == 0 {
            return (true, self.furiten == 0, self.net, 0, 0, 0);
        }
        let mut score = self.net;
        if mode == 2 && self.total > 0 {
            score += 0.04 * self.net.max(0.) * f64::from(self.kept) / f64::from(self.total);
            if self.discount != 0 {
                score -= 0.08 * self.net.max(0.);
            }
        }
        (
            self.copies > 0,
            self.total > 0,
            score,
            self.copies,
            -i32::from(self.premium),
            -i32::from(self.cut),
        )
    }
}

#[repr(C)]
pub struct Ordering {
    rows: [Row; LIMIT],
    safe: u64,
    size: u8,
    mode: u8,
    guard: u8,
    prefer: u8,
    risks: u8,
}

#[repr(C)]
pub struct Order {
    index: [u8; LIMIT],
    losses: u32,
    mode: u8,
}

fn sort_rows(q: Ordering) -> Option<Order> {
    let size = usize::from(q.size);
    let rows = q.rows.get(..size)?;
    if size == 0
        || q.mode > 2
        || q.safe > ALL
        || rows.iter().any(|r| {
            r.cut >= 34
                || r.shanten > 8
                || !(0..=136).contains(&r.copies)
                || !(0..=136).contains(&r.total)
                || !(0..=r.total).contains(&r.kept)
                || [
                    r.net,
                    r.gain,
                    r.ready,
                    r.price,
                    r.bonus,
                    r.loss,
                    r.draw_points,
                ]
                .iter()
                .any(|x| !x.is_finite())
        })
    {
        return None;
    }
    let mut order = Order {
        index: [EMPTY; LIMIT],
        losses: 0,
        mode: 0,
    };
    let ids = &mut order.index[..size];
    for (i, it) in ids.iter_mut().enumerate() {
        *it = i as u8;
    }
    // 必须稳定排序，同分时保持原顺序。不能用 total_cmp 区分正负零。
    let item = |i: u8| &rows[usize::from(i)];
    ids.sort_by(|&a, &b| {
        item(b)
            .rank(q.mode)
            .partial_cmp(&item(a).rank(q.mode))
            .unwrap()
    });
    let best = item(ids[0]);
    let margin = 8_f64.max(0.04 * best.net);
    let mut chosen = 0;
    if q.guard != 0 && q.safe & (1 << best.cut) == 0 {
        let margin = 80_f64.min(margin);
        for (i, &index) in ids.iter().enumerate().skip(1) {
            let d = item(index);
            let gap = best.net - d.net;
            if gap > margin {
                break;
            }
            let saves = best.premium != 0 && d.premium == 0;
            if !best.comparable(d, saves) {
                continue;
            }
            if q.safe & (1 << d.cut) != 0 {
                order.mode = 1;
                chosen = i;
                order.losses = 0;
                break;
            }
            if saves && gap <= margin / 4. && chosen == 0 {
                if q.risks == 0 {
                    // 只有确实需要保宝牌决胜时，才向原对手模型索取放铳损失。
                    order.losses |= (1 << ids[0]) | (1 << index);
                } else if d.loss < best.loss {
                    order.mode = 2;
                    chosen = i;
                }
            }
        }
    }
    if chosen == 0 && q.prefer != 0 && best.entry != 0 && best.gain != 0. {
        for (i, &index) in ids.iter().enumerate().skip(1) {
            let d = item(index);
            let gap = best.net - d.net;
            if gap > 2. * margin {
                break;
            }
            if best.faster(d)
                && d.gain >= 0.85 * best.gain
                && gap
                    <= if best.bonus > d.bonus {
                        2. * margin
                    } else {
                        margin
                    }
            {
                order.mode = 3;
                chosen = i;
                break;
            }
        }
    }
    ids[..=chosen].rotate_right(1);
    Some(order)
}

#[no_mangle]
pub extern "C" fn asura_attack_order(input: Ordering) -> Order {
    catch_unwind(|| sort_rows(input))
        .ok()
        .flatten()
        .unwrap_or(Order {
            index: [EMPTY; LIMIT],
            losses: 0,
            mode: EMPTY,
        })
}

#[repr(C)]
pub struct Final {
    candidates: [[u8; 3]; 42],
    size: u8,
    wall: u8,
    safe: u64,
}

#[no_mangle]
pub extern "C" fn asura_attack_final(p: Final) -> i32 {
    let Some(rows) = p.candidates.get(..usize::from(p.size)) else {
        return -2;
    };
    if rows.is_empty() || p.wall > 5 || p.safe > ALL || rows.iter().any(|r| r[0] >= 34 || r[1] > 8)
    {
        return -2;
    }
    // 排序结果在前，原合法候选在后。同向听且有实际进张，最后一摸才可放宽后者。
    rows.iter()
        .position(|r| r[1] == rows[0][1] && p.safe & (1 << r[0]) != 0 && (p.wall <= 1 || r[2] > 0))
        .map_or(-1, |i| i as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endgame_requires_strict_overtake() {
        let mut p = LastTurn {
            safe: [1, 0, 0],
            passed: [0; 3],
            scores: [13000, 38300, 32700, 16000],
            active: 1,
            declared: 1,
            closed: 1,
            long_river: 1,
            dealer: 0,
            wall: 5,
            cut: 9,
            bonus: 0,
        };
        assert_eq!(safe_tiles(LastTurn { ..p }), Some(0));
        p.scores[0] += 100;
        assert_eq!(safe_tiles(LastTurn { ..p }), Some(1));
        p.passed[0] = 1 << 9;
        assert_eq!(safe_tiles(p), Some(0));
    }

    #[test]
    fn wall_accounts_for_claimed_tiles_and_kans() {
        assert_eq!(asura_attack_wall(8, 11, 3, 1, 26, 2), 33);
        assert_eq!(asura_attack_wall(5, 11, 3, 1, 26, 2), 33);
        assert_eq!(asura_attack_wall(5, -1, 0, 0, 0, 0), -1);
    }
}
