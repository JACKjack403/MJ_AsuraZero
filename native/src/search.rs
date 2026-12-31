//! 舍牌推演纯计算。只接收按值复制的牌数和有限的搜索参数，不保存牌局引用。
//! 每次最多尝试 34 种摸牌及每种摸牌后的 13 个舍牌。超时和整层提交由调用方控制。
use super::{total, Cache, Hand, CACHE};
use std::panic::catch_unwind;

const SOUL: u8 = 0;
const DAGUO: u8 = 2;
const NONE: u8 = 255;

fn has(bits: u64, i: usize) -> bool {
    bits & (1 << i) != 0
}
fn flag(v: bool) -> f64 {
    i32::from(v) as f64
}
fn valid(base: &Hand, stock: &Hand, need: i32) -> bool {
    (0..=4).contains(&need)
        && total(base) == 3 * need + 1
        && base.iter().chain(stock.iter()).all(|&v| v <= 4)
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Progress {
    count: i32,
    links: i32,
    flex: f64,
    structure: f64,
}
impl Progress {
    fn score(self, variant: u8) -> f64 {
        let mut value = 0.12 * self.links as f64;
        if variant != SOUL {
            value += 0.45 * self.flex;
        }
        if variant == DAGUO {
            value += 0.65 * self.structure;
        }
        value
    }
}

// 同一张牌可补不同的顺子，互相重叠的两面受入只计一次。
fn flexibility(c: &[u8], stock: &[u8]) -> f64 {
    let mut value = 0.;
    for i in 0..7 {
        if c[i] > 0 && c[i + 1] > 0 && c[i + 2] > 0 {
            value += 0.4 * flag(c[i + 1] >= 2) + 0.6 * flag(i > 0 && c[i - 1] > 0);
        }
    }
    for (j, &n) in stock.iter().enumerate() {
        if n == 0 {
            continue;
        }
        let ways = (j.saturating_sub(2)..=j.min(6))
            .filter(|&i| (i..i + 3).all(|k| k == j || c[k] > 0))
            .count();
        if ways > 0 {
            value += n as f64 * (0.08 + 0.10 * flag(ways > 1));
        }
    }
    value
}

fn blocks(c: &[u8], stock: &[u8]) -> f64 {
    let mut ends = [false; 9];
    let mut compound = 0.;
    for i in 1..7 {
        if c[i] > 0 && c[i + 1] > 0 && stock[i - 1] > 0 && stock[i + 2] > 0 {
            ends[i - 1] = true;
            ends[i + 2] = true;
            compound += flag(c[i - 1] > 0 && c[i + 2] > 0) + 0.5 * flag(c[i] + c[i + 1] >= 3);
        }
    }
    let mut live = 0;
    let mut gaps = 0;
    for (i, &n) in stock.iter().enumerate() {
        if ends[i] {
            live += n;
        } else if i > 0 && i < 8 && c[i - 1] > 0 && c[i + 1] > 0 {
            gaps += n;
        }
    }
    live as f64 * 0.10 + gaps as f64 * 0.04 + 0.35 * compound
}

fn width(cache: &mut Cache, base: Hand, stock: &Hand, need: i32, depth: i32) -> i32 {
    let mut kinds = cache.outs(base, need, depth) as u64;
    let mut result = 0;
    while kinds != 0 {
        result += i32::from(stock[kinds.trailing_zeros() as usize]);
        kinds &= kinds - 1;
    }
    result
}

fn progress(
    cache: &mut Cache,
    mut base: Hand,
    stock: &Hand,
    need: i32,
    depth: i32,
    honors: u64,
    variant: u8,
) -> Progress {
    let count = width(cache, base, stock, need, depth);
    let mut links = 0;
    let mut flex = 0.;
    let mut weight = 0.;
    let mut groups = 0;
    for (c, left) in base.chunks_mut(9).zip(stock.chunks(9)) {
        let mut states = cache.suit(c);
        links += 3 * ((127 - states.leading_zeros() as i32) / 16);
        if c.len() != 9 {
            groups += c.iter().filter(|&&n| n >= 2).count() as i32;
            continue;
        }
        for i in 0..8 {
            if c[i] == 0 {
                continue;
            }
            if c[i + 1] > 0 {
                links += if i == 0 || i == 7 { 1 } else { 3 };
            }
            if i < 7 && c[i + 2] > 0 {
                links += 1;
            }
        }
        if variant != SOUL {
            flex += flexibility(c, left);
        }
        if variant == DAGUO {
            let mut best = 0;
            while states != 0 {
                let bit = states.trailing_zeros() as i32;
                states &= states - 1;
                best = best.max(bit / 16 + (bit / 2) % 8);
            }
            groups += best;
            weight += blocks(c, left);
        }
    }
    let mut pairs = false;
    let mut heads = 0;
    for (i, &n) in base.iter().enumerate() {
        if n >= 2 {
            pairs = true;
            if has(honors, i) {
                links += 2;
            }
            if n == 2 && stock[i] > 0 {
                heads += 1;
            }
        }
    }
    let structure = weight
        + 0.35 * (need + 1).min(groups) as f64
        + 0.25 * flag(groups > need + 1)
        + 0.45 * flag(pairs)
        + 0.4 * flag(heads == 2);
    Progress {
        count,
        links,
        flex,
        structure,
    }
}

#[no_mangle]
pub extern "C" fn asura_search_progress(
    c: super::Counts,
    stock: super::Counts,
    need: i32,
    depth: i32,
    honors: u64,
) -> Progress {
    let invalid = Progress {
        count: -1,
        links: 0,
        flex: 0.,
        structure: 0.,
    };
    if !valid(&c.tiles, &stock.tiles, need) || !(0..=2 * need).contains(&depth) {
        return invalid;
    }
    catch_unwind(|| {
        CACHE.with(|s| {
            progress(
                &mut s.borrow_mut(),
                c.tiles,
                &stock.tiles,
                need,
                depth,
                honors,
                DAGUO,
            )
        })
    })
    .unwrap_or(invalid)
}

// 仅未听时可批量比较。进听后的振听、赤五、默听和立直仍须逐分支按实际舍牌史计算。
#[repr(C)]
pub struct Expansion {
    base: Hand,
    stock: Hand,
    dora: Hand,
    variant: u8,
    need: u8,
    depth: u8,
    honors: u64,
    reds: u64,
    draws: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Cuts {
    cuts: Hand,
    ok: u8,
}
impl Expansion {
    fn best_cut(&self, cache: &mut Cache, draw: usize) -> Option<(u8, Progress)> {
        let mut base = self.base;
        let mut stock = self.stock;
        base[draw] += 1;
        stock[draw] -= 1;
        let mut rank = (false, f64::NEG_INFINITY, 0);
        let mut best = None;
        for cut in 0..34 {
            if cut == draw || base[cut] == 0 {
                continue;
            }
            base[cut] -= 1;
            if cache.distance(base, self.need.into()) == i32::from(self.depth) {
                let p = progress(
                    cache,
                    base,
                    &stock,
                    self.need.into(),
                    self.depth.into(),
                    self.honors,
                    self.variant,
                );
                // 两档的加法顺序和排序键不同，同分严格保留先遍历的牌。
                let mut score = p.score(self.variant);
                if self.variant == SOUL {
                    score += p.count as f64;
                }
                score -= 2.7 * self.dora[cut] as f64;
                if has(self.reds, cut) && base[cut] == 0 {
                    score -= 2.;
                }
                let key = if self.variant == SOUL {
                    (false, score, 0)
                } else {
                    (p.count > 0, p.count as f64 + score, p.count)
                };
                if key > rank {
                    best = Some((cut as u8, p));
                    rank = key;
                }
            }
            base[cut] += 1;
        }
        best
    }
}

#[no_mangle]
pub extern "C" fn asura_search_expand(e: Expansion, improvements: i32) -> Cuts {
    let invalid = Cuts {
        cuts: [NONE; 34],
        ok: 0,
    };
    let need = i32::from(e.need);
    if !valid(&e.base, &e.stock, need)
        || e.variant > DAGUO
        || !(1..=2 * need).contains(&i32::from(e.depth))
        || e.draws >> 34 != 0
        || (0..34).any(|i| has(e.draws, i) && (e.base[i] >= 4 || e.stock[i] == 0))
    {
        return invalid;
    }
    catch_unwind(|| {
        CACHE.with(|s| {
            let cache = &mut *s.borrow_mut();
            let mut out = invalid;
            let parent = (improvements != 0).then(|| {
                progress(
                    cache,
                    e.base,
                    &e.stock,
                    need,
                    e.depth.into(),
                    e.honors,
                    e.variant,
                )
            });
            let mut draws = e.draws;
            while draws != 0 {
                let draw = draws.trailing_zeros() as usize;
                draws &= draws - 1;
                if let Some((cut, p)) = e.best_cut(cache, draw) {
                    if let Some(before) = parent {
                        if !(p.count > before.count
                            || (e.variant == DAGUO
                                && p.count == before.count
                                && p.score(DAGUO) > before.score(DAGUO) + 1.))
                        {
                            continue;
                        }
                    }
                    out.cuts[draw] = cut;
                }
            }
            out.ok = 1;
            out
        })
    })
    .unwrap_or(invalid)
}

// 复核相近候选，计算连续推进的组合数和同向听改良的平均增量。
#[no_mangle]
pub extern "C" fn asura_search_width(
    c: super::Counts,
    left: super::Counts,
    need: i32,
    depth: i32,
    outs: u64,
    copies: i32,
) -> i64 {
    if !valid(&c.tiles, &left.tiles, need)
        || !(1..=2 * need).contains(&depth)
        || !(1..=136).contains(&copies)
        || total(&left.tiles) == 0
    {
        return -1;
    }
    catch_unwind(|| {
        CACHE.with(|s| {
            let cache = &mut *s.borrow_mut();
            let mut base = c.tiles;
            let mut stock = left.tiles;
            let mut progress = 0;
            let mut extra = 0;
            for draw in 0..34 {
                let n = i32::from(stock[draw]);
                if n == 0 {
                    continue;
                }
                if base[draw] == 4 {
                    return -1;
                }
                let advances = has(outs, draw);
                let target = depth - i32::from(advances);
                let mut best = if advances { 0 } else { copies };
                base[draw] += 1;
                stock[draw] -= 1;
                for cut in 0..34 {
                    if cut == draw || base[cut] == 0 {
                        continue;
                    }
                    base[cut] -= 1;
                    if cache.distance(base, need) == target {
                        best = best.max(width(cache, base, &stock, need, target));
                    }
                    base[cut] += 1;
                }
                base[draw] -= 1;
                stock[draw] += 1;
                if advances {
                    progress += n * best;
                } else {
                    extra += n * (best - copies);
                }
            }
            (i64::from(progress) << 32) | i64::from(extra)
        })
    })
    .unwrap_or(-1)
}

// 宣言和默听分别按每种和牌张的番符估价。工作量上限为 5 个里指示、3 张赤牌和 1 次一发。
fn base_points(han: u32, fu: u32) -> u32 {
    match han {
        13.. => 8000,
        11..=12 => 6000,
        8..=10 => 4000,
        6..=7 => 3000,
        _ => (fu << (han + 2)).min(2000),
    }
}

fn previous(i: usize) -> usize {
    let (first, size) = if i < 27 {
        (i / 9 * 9, 9)
    } else if i < 31 {
        (27, 4)
    } else {
        (31, 3)
    };
    if i == first {
        first + size - 1
    } else {
        i - 1
    }
}

fn combinations(n: usize, k: usize) -> u64 {
    (1..=k).fold(1, |v, j| v * (n + 1 - j) as u64 / j as u64)
}

#[derive(Clone, Copy)]
struct Odds {
    values: [f64; 25],
    len: usize,
}

impl Odds {
    fn single() -> Self {
        let mut values = [0.; 25];
        values[0] = 1.;
        Self { values, len: 1 }
    }
    fn ura(bins: [usize; 5], draws: usize) -> Self {
        let total = bins.iter().sum::<usize>();
        let draws = draws.min(5).min(total);
        if draws == 0 || bins[0] == total {
            return Self::single();
        }
        let mut odds = Self::single();
        odds.len = 4 * draws + 1;
        if draws == 1 {
            for (i, &n) in bins.iter().enumerate() {
                odds.values[i] = n as f64 / total as f64;
            }
            return odds;
        }
        // 每类指示牌按剩余张数不放回抽取。倒序推进，防止在同一类中重复取样。
        let mut ways = [[0u64; 21]; 6];
        ways[0][0] = 1;
        for (han, &count) in bins.iter().enumerate() {
            for taken in (0..draws).rev() {
                for k in 1..=count.min(draws - taken) {
                    let m = combinations(count, k);
                    for gain in 0..=4 * taken {
                        ways[taken + k][gain + han * k] += ways[taken][gain] * m;
                    }
                }
            }
        }
        let denom = combinations(total, draws) as f64;
        for i in 0..odds.len {
            odds.values[i] = ways[draws][i] as f64 / denom;
        }
        odds
    }
    fn plus(mut self, chance: f64) -> Self {
        if chance > 0. {
            let c = chance.min(1.);
            for i in (1..=self.len).rev() {
                self.values[i] = self.values[i] * (1. - c) + self.values[i - 1] * c;
            }
            self.values[0] *= 1. - c;
            self.len += 1;
        }
        self
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Valuation {
    original: Hand,
    fixed: Hand,
    red: u64,
    sent: u64,
    dora: u64,
    honors: u64,
    indicators: u8,
    need: u8,
    payers: u8,
    opponents: u8,
    dealer: u8,
    seat: u8,
    exposed: u8,
    pace: u8,
    locked: u8,
    rounds: f64,
    share: f64,
    ron: [f64; 34],
    draw: [f64; 34],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Win {
    tile: u8,
    live: u8,
    available: u8,
    rh: u8,
    rf: u8,
    th: u8,
    tf: u8,
    pad: u8,
    ron: u32,
    draw: u32,
}

#[repr(C)]
pub struct Hearing {
    base: Hand,
    live: Hand,
    stock: Hand,
    declare: u8,
    count: u8,
    past: u64,
    wins: [Win; 14],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Value {
    draw: f64,
    points: f64,
    rows: [[f64; 4]; 14],
    copies: i32,
    size: i32,
}

impl Valuation {
    fn price(&self, han: u32, fu: u32, tsumo: bool) -> f64 {
        let basic = base_points(han, fu);
        let dealer = self.dealer == 1;
        let rounded = |points: u32| (points.div_ceil(100) * 100) as f64;
        if !tsumo {
            return rounded(basic * if dealer { 6 } else { 4 });
        }
        let main = rounded(2 * basic);
        let other = if dealer { main } else { rounded(basic) };
        tsumo_points(main, other, self.opponents, self.dealer, self.share)
    }
    fn expected(&self, points: u32, han: u8, fu: u8, tsumo: bool, odds: Odds) -> f64 {
        if points == 0 || han == 0 || fu == 0 || han >= 13 || odds.len == 1 {
            return points as f64;
        }
        let current = self.price(han.into(), fu.into(), tsumo);
        if current == 0. {
            return points as f64;
        }
        let mut extra = 0.;
        for j in 1..odds.len {
            let p = odds.values[j];
            if p != 0. {
                extra +=
                    p * (self.price((han as u32 + j as u32).min(13), fu.into(), tsumo) - current);
            }
        }
        points as f64 + extra
    }

    fn odds(&self, h: &Hearing, win: usize, available: u8, effective: f64) -> Option<(Odds, Odds)> {
        let mut odds = Odds::single();
        if h.declare != 0 {
            if self.indicators > 0 {
                let mut bins = [0usize; 5];
                bins[0] = total(&h.stock).max(1) as usize - usize::from(available > 0);
                for i in 0..34 {
                    let copies = h.base[i] + self.fixed[i] + u8::from(i == win);
                    if copies > 0 {
                        let j = previous(i);
                        let mass = (h.stock[j] as usize)
                            .checked_sub(usize::from(j == win && available > 0))?;
                        bins[copies.min(4) as usize] += mass;
                        bins[0] = bins[0].checked_sub(mass)?;
                    }
                }
                odds = Odds::ura(bins, self.indicators as usize);
            }
            odds = odds.plus(0.60 / self.rounds);
        }
        for i in [4, 13, 22] {
            if has(self.red, i) && i != win && h.base[i] > 0 && h.stock[i] < self.original[i] {
                odds = odds.plus(
                    h.base[i].min(self.original[i] - h.stock[i]) as f64 / self.original[i] as f64,
                );
            }
        }
        if has(self.red, win) {
            let stock = self.original[win];
            if stock == 0 {
                return None;
            }
            let held = h.base[win].min(stock.checked_sub(available)?) as f64;
            let draw = odds.plus((held + flag(available > 0)) / stock as f64);
            if effective == available as f64 {
                return Some((draw, draw));
            }
            let ron = odds.plus((held + available as f64 / effective) / stock as f64);
            return Some((ron, draw));
        }
        if has(self.sent, win) && effective > available as f64 {
            return Some((odds.plus(self.payers as f64 / (3. * effective)), odds));
        }
        Some((odds, odds))
    }

    // 出和修正仅依赖七对、单骑和其他三类。先判七对，再验证抽去单张后是否恰好全为面子。
    fn ease(&self, h: &Hearing, i: usize, seven: bool, single: bool, declare: bool) -> f64 {
        let mut weight;
        let mut factor;
        if i >= 27 {
            weight = if has(self.honors, i) { 1.24 } else { 1.48 };
            if h.live[i] == 2 && (seven || single) {
                weight += 0.32;
            }
            factor = 0.78;
        } else {
            let rank = i % 9;
            let edge = rank.min(8 - rank);
            weight = [1.18, 1., 0.85, 0.72, 0.68][edge];
            factor = [0.71, 0.70, 0.69, 0.67, 0.65][edge];
            let suji = if rank > 5 {
                flag(has(h.past, i - 3))
            } else if rank < 3 {
                flag(has(h.past, i + 3))
            } else {
                (flag(has(h.past, i - 3)) + flag(has(h.past, i + 3))) / 2.
            };
            let wall = (rank > 0 && h.live[i - 1] == 0) || (rank < 8 && h.live[i + 1] == 0);
            weight += 0.11 * flag(wall);
            factor += 0.27 * suji + 0.09 * flag(wall);
            if seven && edge >= 3 && suji == 0. && !wall {
                factor *= (0.30 + 0.085 * self.pace as f64).min(1.);
            }
        }
        if has(self.dora, i) {
            weight *= 0.62;
        }
        weight *= self.ron[i];
        if seven {
            let mut hand_factor = 1.;
            if i >= 27 {
                hand_factor = if i == 27 {
                    0.90
                } else if i >= 31 {
                    0.94
                } else if i == self.seat as usize {
                    1.06
                } else {
                    1.10
                };
                if h.live[i] == 3 {
                    hand_factor *= 0.91;
                } else if h.live[i] == 2 {
                    hand_factor *= 1.06;
                }
            }
            if declare && self.exposed != 0 && (i >= 27 || i % 9 == 0 || i % 9 == 8) {
                hand_factor *= 0.93;
            }
            weight *= hand_factor;
        }
        weight * if declare { 0.95f64.min(factor) } else { 1. }
    }

    fn evaluate(&self, h: &Hearing) -> Option<Value> {
        if !valid(&h.base, &h.stock, self.need.into())
            || self.indicators > 5
            || self.payers > 3
            || self.rounds < 1.
            || !self.rounds.is_finite()
            || !self.share.is_finite()
            || self
                .fixed
                .iter()
                .chain(self.original.iter())
                .chain(h.live.iter())
                .any(|&n| n > 4)
        {
            return None;
        }
        let wins = h.wins.get(..h.count as usize)?;
        let mut actual = 0u64;
        for w in wins {
            let i = w.tile as usize;
            if i >= 34 || w.live != h.live[i] || w.available != h.stock[i] || w.available > w.live {
                return None;
            }
            if w.ron > 0 || (w.available > 0 && w.draw > 0) {
                actual |= 1 << i;
            }
        }
        let mut seven = false;
        let mut single = false;
        if actual.count_ones() == 1 {
            let i = actual.trailing_zeros() as usize;
            seven =
                self.need == 4 && h.base.iter().filter(|&&n| n == 2).count() == 6 && h.base[i] == 1;
            if !seven && i >= 27 && h.base[i] > 0 && h.live[i] == 2 {
                let mut base = h.base;
                base[i] -= 1;
                single = CACHE.with(|c| {
                    (127 - c.borrow_mut().states(base).leading_zeros()) / 16 == self.need as u32
                });
            }
        }
        let mut out = Value {
            draw: 0.,
            points: 0.,
            rows: [[0.; 4]; 14],
            copies: 0,
            size: 0,
        };
        for w in wins {
            let i = w.tile as usize;
            if w.ron == 0 && w.draw == 0 {
                continue;
            }
            let effective =
                w.available as f64 + (w.live - w.available) as f64 * self.payers as f64 / 3.;
            let (ron, draw) = self.odds(h, i, w.available, effective)?;
            let r = self.expected(w.ron, w.rh, w.rf, false, ron);
            let t = self.expected(w.draw, w.th, w.tf, true, draw);
            if t != 0. {
                let mass = w.available as f64 * self.draw[i];
                out.draw += mass;
                out.points += mass * t;
            }
            if r != 0. {
                let mass = effective * self.ease(h, i, seven, single, h.declare != 0);
                let locked = if h.declare != 0 && self.locked != 0 {
                    effective * self.ease(h, i, seven, single, false)
                } else {
                    mass
                };
                out.rows[out.size as usize] = [i as f64, mass, r, locked];
                out.size += 1;
            }
            out.copies += if r != 0. {
                w.live
            } else if t != 0. {
                w.available
            } else {
                0
            } as i32;
        }
        Some(out)
    }
}

#[no_mangle]
pub extern "C" fn asura_search_value(v: Valuation, h: Hearing) -> Value {
    catch_unwind(|| v.evaluate(&h))
        .ok()
        .flatten()
        .unwrap_or(Value {
            draw: 0.,
            points: 0.,
            rows: [[0.; 4]; 14],
            copies: 0,
            size: -1,
        })
}

// 固定分位取样。换搭只允许发生在第一摸，最后一步逐一调用计分器保留振听和手役细节。
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Path {
    draws: [u8; 5],
    cuts: [u8; 5],
    counts: [u8; 5],
    length: u8,
}
#[no_mangle]
pub extern "C" fn asura_search_path(e: Expansion, q: f64, upgraded: super::Counts) -> Path {
    let invalid = Path {
        draws: [NONE; 5],
        cuts: [NONE; 5],
        counts: [0; 5],
        length: NONE,
    };
    if !valid(&e.base, &e.stock, e.need.into())
        || e.variant > DAGUO
        || !(1..=4).contains(&e.depth)
        || e.depth > 2 * e.need
        || !(0.0..1.0).contains(&q)
        || e.draws >> 34 != 0
    {
        return invalid;
    }
    catch_unwind(move || {
        CACHE.with(|s| {
            let (mut e, mut q) = (e, q);
            let cache = &mut *s.borrow_mut();
            let mut path = invalid;
            path.length = 0;
            for step in 0..5 {
                let direct = cache.outs(e.base, e.need.into(), e.depth.into()) as u64;
                let extra = if step == 0 { e.draws } else { 0 };
                if direct & extra != 0 {
                    return invalid;
                }
                let count = (0..34)
                    .filter(|&i| has(direct | extra, i))
                    .map(|i| e.stock[i])
                    .sum::<u8>();
                if count == 0 {
                    return path;
                }
                let mut x = q * count as f64;
                let mut draw = 34;
                'choices: for mut kind in [direct, extra] {
                    while kind != 0 {
                        let i = kind.trailing_zeros() as usize;
                        kind &= kind - 1;
                        if x < e.stock[i] as f64 {
                            draw = i;
                            break 'choices;
                        }
                        x -= e.stock[i] as f64;
                    }
                }
                if draw >= 34 || e.base[draw] >= 4 || e.stock[draw] == 0 {
                    return invalid;
                }
                q = x / e.stock[draw] as f64;
                path.draws[step] = draw as u8;
                path.counts[step] = count;
                let cut = if has(extra, draw) {
                    upgraded.tiles[draw]
                } else {
                    e.depth -= 1;
                    if e.depth == 0 {
                        path.length = (step + 1) as u8;
                        return path;
                    }
                    match e.best_cut(cache, draw) {
                        Some((c, _)) => c,
                        None => return path,
                    }
                };
                let i = cut as usize;
                if i >= 34 || e.base[i] == 0 || i == draw {
                    return invalid;
                }
                path.cuts[step] = cut;
                e.base[draw] += 1;
                e.stock[draw] -= 1;
                e.base[i] -= 1;
                if e.base[i] == 0 {
                    e.reds &= !(1 << i);
                }
            }
            invalid
        })
    })
    .unwrap_or(invalid)
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Distribution {
    ready: f64,
    win: f64,
}
#[no_mangle]
pub extern "C" fn asura_search_distribution(sizes: u64, total: i32, turns: i32) -> Distribution {
    let length = (sizes >> 56) as usize;
    if !(1..=7).contains(&length) || !(0..=136).contains(&total) || !(0..=70).contains(&turns) {
        return Distribution {
            ready: -1.,
            win: -1.,
        };
    }
    let mut p = [0.; 8];
    p[0] = 1.;
    let mut ready = 0.;
    for turn in 0..turns {
        for j in (0..length.min(turn as usize + 1)).rev() {
            let count = ((sizes >> (8 * j)) & 255) as f64;
            let chance = if total > turn {
                (count / (total - turn) as f64).min(1.)
            } else {
                0.
            };
            let mass = p[j] * chance;
            p[j] -= mass;
            p[j + 1] += mass;
        }
        if turn == 2 {
            ready = p[length - 1] + p[length];
        }
    }
    Distribution {
        ready,
        win: p[length],
    }
}

// 最多三种可能的在场组合，每种只看前五次自摸的窗口。
#[repr(C)]
pub struct OutcomeInput {
    paths: [[u8; 21]; 3],
    count: u8,
    rates: [[[f64; 2]; 3]; 3],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Outcome {
    ready: f64,
    win: f64,
    ron: f64,
}
#[no_mangle]
pub extern "C" fn asura_search_outcome(
    input: OutcomeInput,
    sizes: u64,
    total: i32,
    draw: f64,
) -> Outcome {
    let invalid = Outcome {
        ready: -1.,
        win: -1.,
        ron: -1.,
    };
    let length = (sizes >> 56) as usize;
    if !(1..=7).contains(&length)
        || !(1..=3).contains(&input.count)
        || !(0..=136).contains(&total)
        || !draw.is_finite()
    {
        return invalid;
    }
    let mut result = Outcome {
        ready: 0.,
        win: 0.,
        ron: 0.,
    };
    for i in 0..input.count as usize {
        let mut p = [0.; 8];
        p[0] = 1.;
        let mut taken = 0usize;
        for &seat in &input.paths[i] {
            if seat == NONE {
                break;
            }
            if seat > 3 {
                return invalid;
            }
            if seat != 3 {
                let [hit, points] = input.rates[i][seat as usize];
                result.ron += p[length] * points;
                p[length] *= 1. - hit;
                continue;
            }
            let left = (total - taken as i32).max(1) as f64;
            let hit = p[length] * (draw / left).min(1.);
            p[length] -= hit;
            result.win += hit;
            for j in (0..length.min(taken + 1)).rev() {
                let count = ((sizes >> (8 * j)) & 255) as f64;
                let hit = p[j] * (count / left).min(1.);
                p[j] -= hit;
                p[j + 1] += hit;
                if j == length - 1 && taken < 3 {
                    result.ready += hit;
                }
            }
            taken += 1;
        }
    }
    result
}

// 只保留固定副露与有序役牌。自风排在最后，首个符合条件的役牌决定该路线的加分。
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Rules {
    shown: Hand,
    dora: Hand,
    honors: [u8; 5],
    adjacent: [u8; 5],
    fixed: u64,
    melds: u8,
    concealed: u8,
    closed: u8,
}
impl Rules {
    fn valid(&self) -> bool {
        self.shown.iter().all(|&n| n <= 4)
            && total(&self.shown) <= 16
            && total(&self.dora) <= 5
            && self
                .honors
                .iter()
                .chain(&self.adjacent)
                .all(|&i| i == NONE || i < 34)
            && self.concealed <= self.melds
            && self.melds <= 4
            && self.fixed.count_ones() <= self.melds as u32
    }
    fn flush(&self, c: &Hand, depth: i32) -> Option<(bool, i32)> {
        for suit in 0..3 {
            let other = (0..27).filter(|&i| i / 9 != suit);
            if other.clone().any(|i| self.shown[i] > 0) {
                continue;
            }
            let cost = other.map(|i| i32::from(c[i])).sum::<i32>();
            if cost <= depth {
                let pure = (27..34).all(|i| c[i] == 0 && self.shown[i] == 0);
                return Some((pure, cost));
            }
        }
        None
    }

    fn routes(&self, c: &Hand, depth: i32) -> Routes {
        let mut result = Routes { mask: 0, bonus: 0. };
        let mut add = |i: i32, v| {
            result.mask |= 1 << i;
            result.bonus += v;
        };
        for &j in &self.honors {
            let i = j as usize;
            if i < 34 && (c[i] >= 2 || self.shown[i] >= 3) {
                add(0, if c[i] == 2 { 0.6 } else { 1. });
                break;
            }
        }
        if total(&self.shown) == 0 {
            let seven = 6 - c.iter().filter(|&&n| n >= 2).count() as i32
                + (c.iter().filter(|&&n| n == 0).count() as i32 - 27).max(0);
            let orphans = super::ORPHANS.iter().filter(|&&i| c[i] == 0).count() as i32
                - i32::from(super::ORPHANS.iter().any(|&i| c[i] >= 2));
            if seven <= depth + 1 {
                add(1, 1.1 / (1 + (seven - depth).max(0)) as f64);
            }
            if orphans <= depth + 1 {
                add(2, 1.8 / (1 + (orphans - depth).max(0)) as f64);
            }
        }
        if super::ORPHANS.iter().all(|&i| self.shown[i] == 0) {
            let outside = super::ORPHANS.iter().map(|&i| i32::from(c[i])).sum::<i32>();
            if outside <= depth.min(2) {
                add(3, 0.7 / (outside + 1) as f64);
            }
        }
        if self.fixed == 0 {
            let missing = 4 - i32::from(self.melds) - c.iter().filter(|&&n| n >= 3).count() as i32;
            let toitoi =
                2 * missing - (missing + 1).min(c.iter().filter(|&&n| n == 2).count() as i32);
            if toitoi <= depth + 1 {
                add(4, 1. / (1 + (toitoi - depth).max(0)) as f64);
            }
        }
        if let Some((pure, other)) = self.flush(c, depth.min(3)) {
            if pure {
                add(5, 2.2 / (1 + other) as f64);
            } else {
                add(6, 1.3 / (1 + other) as f64);
            }
        }
        result
    }
}

#[repr(C)]
pub struct Routes {
    mask: i32,
    bonus: f64,
}
#[no_mangle]
pub extern "C" fn asura_search_routes(r: Rules, c: super::Counts, depth: i32) -> Routes {
    catch_unwind(|| {
        if r.valid() && total(&c.tiles) <= 14 && (0..=8).contains(&depth) {
            Some(r.routes(&c.tiles, depth))
        } else {
            None
        }
    })
    .ok()
    .flatten()
    .unwrap_or(Routes {
        mask: -1,
        bonus: 0.,
    })
}

// 选择前比较连形、活对子、门清顺子役、特殊手与宝牌进张。换牌时沿用邻接估值。
#[repr(C)]
pub struct Development {
    rules: Rules,
    stock: Hand,
    red: u64,
    early: f64,
    late: f64,
    depth: u8,
    pricing: u8,
    fixed_bonus: u8,
    held_red: u8,
}
impl Development {
    fn sequences(&self, c: &Hand, pairs: usize) -> f64 {
        let mut best = 0f64;
        let r = &self.rules;
        if r.melds as u32 - r.fixed.count_ones() <= 1 {
            for index in 0..10 {
                let group = if index < 7 {
                    [index, index + 9, index + 18]
                } else {
                    let s = (index - 7) * 9;
                    [s, s + 3, s + 6]
                };
                let mut used = r.melds;
                let mut missing = 0;
                let mut chance = 1.;
                for i in group {
                    if has(r.fixed, i) {
                        continue;
                    }
                    used += 1;
                    for (j, &n) in c.iter().enumerate().skip(i).take(3) {
                        if n == 0 {
                            missing += 1;
                            chance *= self.stock[j] as f64 / 7.;
                        }
                    }
                }
                if used <= 4 && missing <= (self.depth + 1).min(2) {
                    best = best.max(chance * if r.closed != 0 { 2. } else { 1. });
                }
            }
        }
        if r.closed != 0 && r.melds == 0 {
            let mut runs = 0.;
            let mut double = 0f64;
            for i in (0..27).filter(|i| i % 9 <= 6) {
                if c[i..i + 3].contains(&0) {
                    continue;
                }
                runs += 1.;
                if pairs >= 2 {
                    let mut missing = (i..i + 3).filter(|&j| c[j] < 2);
                    if let Some(j) = missing.next() {
                        if missing.next().is_none() {
                            double = double.max(self.stock[j] as f64 / 6.);
                        }
                    } else {
                        double = 1.;
                    }
                }
            }
            if (0..34).any(|i| c[i] >= 2 && !r.honors.contains(&(i as u8)))
                && (0..27).any(|i| {
                    (1..=6).contains(&(i % 9))
                        && c[i] > 0
                        && c[i + 1] > 0
                        && self.stock[i - 1] > 0
                        && self.stock[i + 2] > 0
                })
            {
                best += 1f64.min(runs / 3.);
            }
            best += double;
        }
        best
    }

    fn special(&self, c: &Hand, pairs: usize) -> f64 {
        let mut best = 0f64;
        let r = &self.rules;
        if r.melds == 0 {
            if pairs >= 4 {
                let singles = (0..34).filter(|&i| c[i] == 1 && self.stock[i] > 0);
                if singles.clone().count() + pairs >= 7 {
                    best = 1.5f64
                        .min(singles.map(|i| self.stock[i] as usize).sum::<usize>() as f64 / 8.);
                }
            }
            let missing = super::ORPHANS.iter().filter(|&&i| c[i] == 0);
            let count = missing.clone().count();
            if count <= self.depth as usize + 1 && missing.clone().all(|&i| self.stock[i] > 0) {
                best = best.max(2. / (1 + count) as f64);
            }
        }
        if r.fixed == 0 {
            let sets = c.iter().filter(|&&n| n >= 3).count() + r.melds as usize;
            let active = (0..34).filter(|&i| c[i] == 2 && self.stock[i] > 0).count();
            if sets + active >= 4 {
                best = best.max(0.25 * active as f64 + 0.4 * sets as f64);
            }
        }
        // 每门分别看混一色、清一色。全字牌或只有一两张数牌时可能有多个符合者。
        for suit in 0..3 {
            let other = (0..27).filter(|&i| i / 9 != suit);
            if other.clone().any(|i| r.shown[i] > 0) {
                continue;
            }
            let cost = other.map(|i| c[i]).sum::<u8>();
            if cost <= self.depth.min(2) {
                let pure = (27..34).all(|i| r.shown[i] == 0 && c[i] == 0);
                best = best.max((if pure { 2. } else { 1.2 }) / (1 + cost) as f64);
            }
        }
        best
    }

    fn potential(&self, c: &Hand, outs: u64, established: i32) -> (f64, f64) {
        let start = established.max(1) as u32;
        let current = base_points(start, 30);
        let step = (base_points(start + 1, 30) - current) as f64;
        let mut gain = 0.;
        for (i, &n) in c.iter().enumerate() {
            let bonus = self.rules.dora[i] as u32;
            let red = has(self.red, i);
            if self.stock[i] == 0 || (bonus == 0 && !red) {
                continue;
            }
            if has(outs, i) {
                gain += (self.stock[i] as f64 - flag(red))
                    * (base_points(start + bonus, 30) - current) as f64;
                if red {
                    gain += (base_points(start + bonus + 1, 30) - current) as f64;
                }
            } else if red && n > 0 {
                gain += 0.25 * step;
            }
        }
        (
            (0.24 * gain / 1000.).min(1.4),
            (0.25 + 0.85 * step / 1000.).min(1.),
        )
    }

    fn estimate(&self, c: &Hand, red_cut: i32, outs: u64) -> f64 {
        let mut links = 0.;
        for i in [0, 9, 18] {
            links += flexibility(&c[i..i + 9], &self.stock[i..i + 9]);
        }
        let pairs = c.iter().filter(|&&n| n >= 2).count();
        let alive = (0..34)
            .filter(|&i| c[i] == 2)
            .map(|i| self.stock[i])
            .sum::<u8>() as f64;
        let mut shape = 0.45 * links + 0.45 * flag(pairs > 0) + 0.09 * alive;
        let r = &self.rules;
        let sets = c.iter().filter(|&&n| n >= 3).count() + r.concealed as usize;
        let triplets = if sets >= 2 {
            1f64.min((sets as f64 + alive / 5.) / 3.)
        } else {
            0.
        };
        let mut ordinary = triplets
            .max(self.sequences(c, pairs))
            .max(self.special(c, pairs));
        let mut middle = (0..27).filter(|i| (3..=5).contains(&(i % 9)));
        if middle.clone().all(|i| r.shown[i] == 0) {
            let inside = middle.by_ref().map(|i| c[i]).sum::<u8>();
            let ends = super::ORPHANS
                .iter()
                .map(|&i| c[i] + r.shown[i])
                .sum::<u8>();
            if inside <= 1 && ends >= 6 {
                ordinary =
                    ordinary.max((if r.closed != 0 { 1. } else { 0.5 }) / (1 + inside) as f64);
            }
        }
        let useful = r
            .honors
            .iter()
            .filter(|&&i| i < 34 && (c[i as usize] >= 3 || r.shown[i as usize] >= 3))
            .count() as i32;
        let bonus = i32::from(self.fixed_bonus) + i32::from(self.held_red) - red_cut
            + (0..34)
                .map(|i| i32::from(c[i]) * i32::from(r.dora[i]))
                .sum::<i32>();
        let established = bonus + useful + i32::from(r.closed != 0);
        let mut scale;
        if self.pricing != 0 {
            let (extra, multiplier) = self.potential(c, outs, established);
            shape += extra;
            scale = multiplier;
        } else {
            for &j in &r.adjacent {
                let i = j as usize;
                if i < 27 && self.stock[i] > 0 && c[i] == 0 {
                    let count = (i.saturating_sub(2).max(i / 9 * 9)..(i + 3).min(i / 9 * 9 + 9))
                        .filter(|&k| c[k] > 0)
                        .count();
                    shape += 0.14 * self.stock[i] as f64 * count.min(2) as f64;
                }
            }
            for i in [4, 13, 22] {
                if c[i] > 0 && !has(self.red, i) {
                    shape += 0.07 * self.stock[i] as f64;
                }
            }
            scale = if established <= 3 {
                1.
            } else if established == 4 {
                0.65
            } else {
                0.38
            };
        }
        shape *= 1. + 0.18 * self.early - 0.60 * self.late;
        scale *= 1. - 0.78 * self.late;
        shape + scale * ordinary.min(3.) + 0.35 * bonus.min(4) as f64
    }
}

#[no_mangle]
pub extern "C" fn asura_search_development(
    d: Development,
    c: super::Counts,
    red_cut: i32,
    outs: u64,
) -> f64 {
    if !d.rules.valid()
        || d.depth > 8
        || !(0..=3).contains(&red_cut)
        || total(&c.tiles) > 14
        || c.tiles.iter().chain(d.stock.iter()).any(|&n| n > 4)
    {
        return f64::NAN;
    }
    catch_unwind(|| d.estimate(&c.tiles, red_cut, outs)).unwrap_or(f64::NAN)
}

// 整手听口一次提交。136 编号按牌种升序，赤五占第 0 枚，普通五从第 1 枚开始。
// 同番同符但役种不同等计分器不支持的结果，整批交还逐张计算，半批结果不参与排序。
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Scoring {
    fixed: Hand,
    dora: Hand,
    red: u64,
    share: f64,
    melds: [[u8; 2]; 4],
    indicators: [u8; 5],
    need: u8,
    wind: u8,
    opponents: u8,
    closed: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Node {
    base: Hand,
    live: Hand,
    stock: Hand,
    draw: u8,
    offer: u8,
    past: u64,
    reds: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Wait {
    live: u32,
    draw: u32,
    average: f64,
    quality: f64,
    masks: [[u64; 2]; 14],
    wins: [Win; 14],
    count: u8,
    valid: u8,
}

fn tsumo_points(main: f64, other: f64, opponents: u8, dealer: u8, share: f64) -> f64 {
    let n = opponents as f64;
    if opponents == NONE {
        ((main + 2. * other) * 2. / 3.).round_ties_even()
    } else if dealer == 0 {
        ((main + 2. * other) * n / 3.).round_ties_even()
    } else if dealer == 1 {
        main * n
    } else {
        (n * other + share * (main - other)).round_ties_even()
    }
}

impl Scoring {
    fn valid(&self, state: &Node) -> bool {
        valid(&state.base, &state.stock, self.need.into())
            && self.share.is_finite()
            && (0.0..=1.0).contains(&self.share)
            && (self.opponents == NONE || self.opponents <= 3)
            && self.fixed.iter().all(|&n| n <= 4)
            && total(&self.fixed) <= 16
            && (0..34).all(|i| state.stock[i] <= state.live[i] && state.live[i] <= 4)
    }
    fn score(
        &self,
        state: &Node,
        win: usize,
        declare: bool,
    ) -> Option<(super::score::Score, super::score::Score)> {
        let mut tiles = [NONE; 18];
        let mut size = 0;
        let mut winning = NONE;
        let red = state.reds | self.red;
        if state.reds & self.red != 0 {
            return None;
        }
        for (i, &n) in state.base.iter().enumerate() {
            let count = n + self.fixed[i] + u8::from(win == i);
            if count == 0 {
                continue;
            }
            if count > 4 || size + count as usize > 18 {
                return None;
            }
            let first = (4 * i) as u8;
            let five = matches!(i, 4 | 13 | 22);
            let start = u8::from(five && !has(red, i) && count < 4);
            for j in 0..count {
                tiles[size] = first + start + j;
                size += 1;
            }
            if i == win {
                winning = if five && !has(red, i) && count == 4 {
                    first
                } else {
                    tiles[size - 1]
                };
            }
        }
        let score = |tsumo| {
            super::score::asura_score_v1(super::score::ScoreInput {
                tiles,
                winning,
                melds: self.melds,
                indicators: self.indicators,
                wind: self.wind,
                tsumo,
                riichi: u8::from(declare),
                aka: u8::from(red != 0),
            })
        };
        let ron = score(0);
        let draw = score(1);
        for (s, tsumo) in [(ron, false), (draw, true)] {
            if s.mask == 0 {
                if s.main != 0 || s.other != 0 || s.han != 0 || s.fu != 0 {
                    return None;
                }
            } else if s.mask >> 42 != 0
                || s.han == 0
                || s.han > 78
                || s.fu > 170
                || s.main == 0
                || s.main > 288000
                || s.other > s.main
                || tsumo != (s.other > 0)
            {
                return None;
            }
        }
        Some((ron, draw))
    }
    fn wait(&self, state: &Node, offer: bool) -> Option<Wait> {
        let mut kinds = CACHE.with(|c| c.borrow_mut().outs(state.base, self.need.into(), 0)) as u64;
        let furiten = kinds & state.past != 0;
        let declare = offer && self.closed != 0 && !furiten;
        let dealer = if self.wind == NONE {
            0
        } else if self.wind == 27 {
            1
        } else {
            2
        };
        let mut wait = Wait::default();
        let (mut ron_count, mut ron_sum, mut draw_sum) = (0, 0, 0);
        while kinds != 0 {
            let i = kinds.trailing_zeros() as usize;
            kinds &= kinds - 1;
            let n = state.live[i];
            if n == 0 {
                continue;
            }
            let (r, t) = self.score(state, i, declare)?;
            let ron = if furiten { 0 } else { r.main };
            let draw = tsumo_points(
                t.main as f64,
                t.other as f64,
                self.opponents,
                dealer,
                self.share,
            ) as u32;
            if ron > 0 {
                ron_count += u32::from(n);
                ron_sum += u32::from(n) * ron;
            }
            if draw > 0 {
                wait.draw += u32::from(state.stock[i]);
                draw_sum += u32::from(state.stock[i]) * draw;
            }
            if ron > 0 {
                wait.live += u32::from(n);
            } else if draw > 0 {
                wait.live += u32::from(state.stock[i]);
            }
            let j = wait.count as usize;
            if j >= 14 {
                return None;
            }
            wait.wins[j] = Win {
                tile: i as u8,
                live: n,
                available: state.stock[i],
                rh: r.han as u8,
                rf: r.fu as u8,
                th: t.han as u8,
                tf: t.fu as u8,
                pad: 0,
                ron,
                draw,
            };
            wait.masks[j] = [r.mask, t.mask];
            wait.count += 1;
        }
        wait.average = draw_sum as f64 / wait.draw.max(1) as f64;
        wait.quality = (wait.draw + ron_count) as f64 * 0.5 + (draw_sum + ron_sum) as f64 / 8000.;
        wait.valid = 1;
        Some(wait)
    }
}

#[no_mangle]
pub extern "C" fn asura_search_wait(r: Scoring, state: Node) -> Wait {
    catch_unwind(|| {
        if r.valid(&state) {
            r.wait(&state, state.offer != 0)
        } else {
            None
        }
    })
    .ok()
    .flatten()
    .unwrap_or_default()
}

impl Node {
    fn cuts(self, r: &Scoring) -> Option<u64> {
        let i = self.draw as usize;
        if !r.valid(&self) || i >= 34 || self.stock[i] == 0 || self.base[i] == 4 {
            return None;
        }
        let mut full = self.base;
        full[i] += 1;
        let cuts = CACHE.with(|c| {
            let mut cache = c.borrow_mut();
            let mut cuts = 0;
            for cut in 0..34 {
                if cut == i || full[cut] == 0 {
                    continue;
                }
                full[cut] -= 1;
                if cache.distance(full, r.need.into()) == 0 {
                    cuts |= 1 << cut;
                }
                full[cut] += 1;
            }
            cuts
        });
        Some(cuts)
    }
    fn child(mut self, cut: usize) -> Self {
        let i = self.draw as usize;
        self.base[i] += 1;
        self.base[cut] -= 1;
        self.live[i] -= 1;
        self.stock[i] -= 1;
        self.past |= 1 << cut;
        if self.base[cut] == 0 {
            self.reds &= !(1 << cut);
        }
        self
    }
}

impl Wait {
    fn wide(&self, state: &Node, need: u8) -> bool {
        if self.live < 4 {
            return false;
        }
        let mut wins = 0u64;
        for w in &self.wins[..self.count as usize] {
            if w.ron > 0 || (w.available > 0 && w.draw > 0) {
                wins |= 1 << w.tile;
            }
        }
        if wins.count_ones() >= 3 {
            return true;
        }
        need > 0
            && (0..27).any(|i| {
                if i % 9 > 5
                    || !has(wins, i)
                    || !has(wins, i + 3)
                    || state.base[i + 1] == 0
                    || state.base[i + 2] == 0
                {
                    return false;
                }
                let mut c = state.base;
                c[i + 1] -= 1;
                c[i + 2] -= 1;
                CACHE.with(|s| s.borrow_mut().complete(c, i32::from(need) - 1))
            })
    }
}

#[repr(C)]
#[derive(Default)]
pub struct Ready {
    wait: Wait,
    cut: u8,
    valid: u8,
}
#[no_mangle]
pub extern "C" fn asura_search_ready(r: Scoring, state: Node) -> Ready {
    catch_unwind(|| {
        let mut cuts = state.cuts(&r)?;
        let mut best = Ready {
            cut: NONE,
            valid: 1,
            ..Ready::default()
        };
        let mut rank = f64::NEG_INFINITY;
        while cuts != 0 {
            let cut = cuts.trailing_zeros() as usize;
            cuts &= cuts - 1;
            let child = state.child(cut);
            let wait = r.wait(&child, state.offer != 0)?;
            let value = wait.quality + 0.8 * flag(wait.wide(&child, r.need));
            if value > rank {
                rank = value;
                best.wait = wait;
                best.cut = cut as u8;
            }
        }
        Some(best)
    })
    .ok()
    .flatten()
    .unwrap_or_default()
}

// 大果进听后的单巡立直与默听比较。一次计算一张摸牌的所有切法，返回唯一入选分支。
// 不识别窗口，不创建任务，不保存任何可能随下一手失效的动作或缓存。
#[repr(C)]
#[derive(Default)]
pub struct Projection {
    wait: Wait,
    income: super::table::Income,
    speed: f64,
    cost: f64,
    draw_value: f64,
    draw_mass: f64,
    priority: f64,
    can_ron: u8,
    cut: u8,
    valid: u8,
}

impl Valuation {
    fn projection(
        &self,
        child: &Node,
        wait: Wait,
        declare: bool,
        compare: bool,
        flow: &super::table::Flow,
        late: f64,
        throws: bool,
    ) -> Option<Projection> {
        let h = Hearing {
            base: child.base,
            live: child.live,
            stock: child.stock,
            declare: u8::from(declare),
            count: wait.count,
            past: child.past,
            wins: wait.wins,
        };
        let parts = self.evaluate(&h)?;
        let mut inputs = super::table::Waits {
            draw: parts.draw,
            points: parts.points,
            total: total(&h.stock).max(1) as f64,
            size: parts.size,
            outs: [[0.; 4]; 34],
        };
        inputs.outs[..14].copy_from_slice(&parts.rows);
        let income = super::table::asura_flow_v1(*flow, inputs);
        if income.valid != 1
            || !income.gain.is_finite()
            || !(0.0..=1.0).contains(&income.finish)
            || !(0.0..=1.0).contains(&income.reach)
        {
            return None;
        }
        let cost = if declare {
            (1. - income.finish) * 1000. * (0.18 + self.pace as f64 * 0.012).min(0.93)
        } else {
            0.
        };
        let mut speed = (900. + 450. * late) * income.finish;
        speed += (1. - late)
            * if parts.copies > 0 {
                (12 * parts.copies).min(100) as f64
            } else {
                -80.
            };
        let net = income.gain + speed - cost;
        let can_ron = throws && parts.size > 0;
        let mut priority = net;
        if compare && can_ron {
            let mut total = 0;
            let mut kept = 0;
            let mut low = u32::MAX;
            let mut early_pair = false;
            for (j, w) in wait.wins[..wait.count as usize].iter().enumerate() {
                if w.ron == 0 {
                    continue;
                }
                total += w.live;
                // 与计分器 _YAKU 的位次相同，一杯口=4，七对子=21。
                if has(wait.masks[j][0], 4) {
                    kept += w.live;
                }
                low = low.min(w.ron);
                early_pair = self.pace < 6
                    && parts.size == 1
                    && has(wait.masks[j][0], 21)
                    && w.tile < 27
                    && (3..=5).contains(&(w.tile % 9));
            }
            priority += 0.04 * net.max(0.) * kept as f64 / total as f64;
            if !declare && !early_pair && low < (if self.dealer == 1 { 12000 } else { 8000 }) {
                priority -= 0.08 * net.max(0.);
            }
        }
        if !priority.is_finite() {
            return None;
        }
        Some(Projection {
            wait,
            income,
            speed,
            cost,
            draw_value: if parts.draw > 0. {
                parts.points / parts.draw
            } else {
                0.
            },
            draw_mass: parts.draw,
            priority,
            can_ron: u8::from(can_ron),
            cut: NONE,
            valid: 1,
        })
    }
}

#[no_mangle]
pub extern "C" fn asura_search_continue(
    r: Scoring,
    state: Node,
    v: Valuation,
    flow: super::table::Flow,
    late: f64,
    throws: i32,
) -> Projection {
    catch_unwind(|| {
        if !(0.0..=1.0).contains(&late) || r.need != v.need {
            return None;
        }
        let mut cuts = state.cuts(&r)?;
        let mut best = Projection {
            cut: NONE,
            valid: 1,
            ..Projection::default()
        };
        let mut rank = None;
        let compare = state.offer != 0 && r.closed != 0;
        while cuts != 0 {
            let cut = cuts.trailing_zeros() as usize;
            cuts &= cuts - 1;
            let child = state.child(cut);
            let silent = r.wait(&child, false)?;
            let quote = |wait, declare| {
                v.projection(&child, wait, declare, compare, &flow, late, throws != 0)
            };
            let mut chosen = quote(silent, false)?;
            if compare {
                let declared = r.wait(&child, true)?;
                if declared.wins.iter().any(|w| w.ron != 0) {
                    let next = quote(declared, true)?;
                    if (next.can_ron, next.priority) >= (chosen.can_ron, chosen.priority) {
                        chosen = next;
                    }
                }
            }
            let bonus =
                i32::from(r.dora[cut]) + i32::from(has(state.reds, cut) && child.base[cut] == 0);
            let key = (
                chosen.wait.live > 0,
                chosen.can_ron,
                chosen.priority,
                chosen.wait.live,
                -bonus,
                -(cut as i32),
            );
            if rank.is_none_or(|prev| key > prev) {
                best = chosen;
                best.cut = cut as u8;
                rank = Some(key);
            }
        }
        Some(best)
    })
    .ok()
    .flatten()
    .unwrap_or_default()
}

// 先保留分数和进张的首选，再为不同路线保留位置。相同分数严格保持原候选顺序。
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Candidate {
    outs: u64,
    score: f64,
    cut: u8,
    red: u8,
    copies: u8,
}
#[repr(C)]
pub struct Shortlist {
    rules: Rules,
    full: Hand,
    stock: Hand,
    past: u64,
    late: f64,
    options: [Candidate; 14],
    size: u8,
    depth: u8,
    need: u8,
    limit: u8,
}
#[repr(C)]
#[derive(Default)]
pub struct Selection {
    scores: [f64; 14],
    indices: [u8; 14],
    size: u8,
}

fn ordinary(cache: &mut Cache, c: Hand) -> i32 {
    let mut states = cache.states(c);
    let mut best = 8;
    while states != 0 {
        let bit = states.trailing_zeros() as i32;
        states &= states - 1;
        let remaining = 4 - bit / 16;
        let blocks = (bit / 2) % 8;
        let pair = bit & 1;
        best = best.min(2 * remaining - remaining.min(blocks - pair) - pair);
    }
    best
}

impl Shortlist {
    fn features(&self, cache: &mut Cache, d: Candidate, paired: bool) -> [f64; 3] {
        let mut base = self.full;
        base[d.cut as usize] -= 1;
        let depth = i32::from(self.depth);
        let structure =
            progress(cache, base, &self.stock, self.need.into(), depth, 0, DAGUO).structure;
        let mut singles = 0u64;
        let (mut pairs, mut live, mut good) = (0, 0, 0);
        for (i, &n) in base.iter().enumerate() {
            if n >= 2 {
                pairs += 1;
            }
            if n == 1 && self.stock[i] > 0 {
                singles |= 1 << i;
                live += self.stock[i];
                if !has(self.past, i) && (i >= 27 || i % 9 == 0 || i % 9 == 8) {
                    good += 1;
                }
            }
        }
        let missing = 7 - pairs;
        let mut seven = 0.;
        if !paired {
            if self.need == 4 && pairs >= 4 && singles.count_ones() as i32 >= missing {
                seven = pairs as f64 + (live as f64 / 6.).min(2.);
            }
            let bonus = (0..34)
                .map(|i| i32::from(base[i]) * i32::from(self.rules.dora[i]))
                .sum::<i32>()
                - i32::from(d.red);
            return [
                structure,
                seven,
                bonus as f64 + self.rules.routes(&base, depth).bonus,
            ];
        }
        let ordinary = ordinary(cache, base);
        let mut normal = 0.;
        if ordinary <= depth + 1 {
            let linked = (0..27)
                .filter(|&i| i % 9 < 8 && base[i] >= 2 && base[i + 1] >= 2)
                .count();
            normal =
                (0.32 * linked as f64 + 0.18 * structure) / (1 + (ordinary - depth).max(0)) as f64;
        }
        if pairs >= 4 && singles.count_ones() as i32 >= missing && missing - 1 <= depth + 1 {
            let premium = (0..34)
                .filter(|&i| base[i] >= 2)
                .map(|i| self.rules.dora[i])
                .sum::<u8>();
            seven = 0.12 * live as f64 + 0.28 * good.min(2) as f64 + 0.35 * premium.min(2) as f64;
            if missing - 1 > depth {
                seven *= 0.4;
            }
            if ordinary == depth && d.outs & !singles != 0 {
                normal += 0.35;
            }
        }
        [seven, normal, 0.]
    }
    fn select(&self, cache: &mut Cache) -> Option<Selection> {
        let options = self.options.get(..self.size as usize)?;
        if self.need > 4
            || self.depth > 2 * self.need
            || self.depth == 0
            || self.limit != 4
            || !self.rules.valid()
            || !self.late.is_finite()
            || total(&self.full) != 3 * self.need as i32 + 2
            || self.full.iter().chain(self.stock.iter()).any(|&n| n > 4)
            || options.iter().any(|d| {
                !d.score.is_finite()
                    || d.cut >= 34
                    || self.full[d.cut as usize] == 0
                    || d.copies > 136
                    || d.red > 1
                    || d.outs >> 34 != 0
            })
        {
            return None;
        }
        let mut pool: Vec<_> = (0..options.len())
            .filter(|&i| options[i].copies > 0)
            .collect();
        if pool.is_empty() {
            return None;
        }
        let paired = self.need == 4
            && self.rules.melds == 0
            && self.depth <= 3
            && matches!(self.full.iter().filter(|&&n| n >= 2).count(), 4 | 5);
        let cap = self.limit as usize;
        let mut result = Selection::default();
        let mut values = [[0.; 3]; 14];
        for (i, d) in options.iter().enumerate() {
            result.scores[i] = d.score;
        }
        if paired {
            for &i in &pool {
                values[i] = self.features(cache, options[i], true);
                let [seven, normal, _] = values[i];
                result.scores[i] +=
                    (seven.max(normal) + 0.4 * seven.min(normal)) * (1. - self.late);
            }
            pool.sort_by(|&i, &j| result.scores[j].partial_cmp(&result.scores[i]).unwrap());
        }
        let mut picked = Vec::new();
        if pool.len() <= cap {
            if paired {
                picked.extend(pool);
                picked.extend((0..options.len()).filter(|&i| options[i].copies == 0));
            } else {
                picked.extend(0..options.len());
            }
        } else {
            let fastest = *pool.iter().min_by_key(|&&i| -(options[i].copies as i32))?;
            let count = options[fastest].copies as f64;
            picked.push(pool[0]);
            if fastest != pool[0] {
                picked.push(fastest);
            }
            if !paired {
                for &i in &pool {
                    if options[i].copies as f64 >= 0.65 * count {
                        values[i] = self.features(cache, options[i], false);
                    }
                }
            }
            for column in 0..if paired { 2 } else { 3 } {
                let mut best = None;
                let mut top = f64::NEG_INFINITY;
                for &i in &pool {
                    let n = options[i].copies as f64;
                    if !paired && n < 0.65 * count {
                        continue;
                    }
                    let score = values[i][column] + (if paired { n } else { 2. * n }) / count;
                    if score > top {
                        top = score;
                        best = Some(i);
                    }
                }
                let i = best?;
                if values[i][column] != 0.
                    && options[i].copies as f64 >= 0.65 * count
                    && !picked.contains(&i)
                {
                    picked.push(i);
                }
            }
            for i in pool {
                if !picked.contains(&i) {
                    picked.push(i);
                }
            }
            picked.truncate(cap);
        }
        result.size = picked.len() as u8;
        for (j, i) in picked.into_iter().enumerate() {
            result.indices[j] = i as u8;
        }
        Some(result)
    }
}

#[no_mangle]
pub extern "C" fn asura_search_shortlist(req: Shortlist) -> Selection {
    catch_unwind(|| CACHE.with(|c| req.select(&mut c.borrow_mut())))
        .ok()
        .flatten()
        .unwrap_or_default()
}

// 一向听换搭后，每种换搭只提交一组后续进张。精查按枚数全枚举，其余按原有区间中点。
// 初始进听仍复用完整的逐张明细，避免第二轮搜索覆盖第一轮的计分和振听记录。
#[repr(C)]
pub struct Follow {
    draws: u64,
    late: f64,
    total: u8,
    hits: u8,
    mass: u8,
    samples: u8,
    attack: u8,
    throws: u8,
    payers: u8,
    turns: u8,
    paths: [[u8; 21]; 3],
    size: u8,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ForecastRows {
    rows: [[f64; 6]; 34],
    size: u8,
}

impl Follow {
    fn attack(&self, result: Projection, sizes: u64) -> Option<[f64; 5]> {
        if result.wait.live == 0 {
            return Some([0.; 5]);
        }
        let input = OutcomeInput {
            paths: self.paths,
            count: self.size,
            rates: result.income.rates,
        };
        let o = asura_search_outcome(input, sizes, self.total.into(), result.draw_mass);
        if o.ready < 0. {
            return None;
        }
        let n = self.size as f64;
        let net = result.income.gain + result.speed - result.cost;
        let quality = if self.turns < 2 {
            0.
        } else {
            0.5 * result.wait.quality + net / 400.
        };
        Some([
            o.ready / n,
            o.win / n,
            o.win * result.draw_value / n,
            quality,
            o.ron / (n * 0.68 * self.payers.max(1) as f64),
        ])
    }

    fn soul(&self, w: Wait, sizes: u64) -> [f64; 5] {
        let distribution = |draw: u32| {
            asura_search_distribution(
                (3 << 56) | (u64::from(draw) << 16) | (sizes & 65535),
                self.total.into(),
                5,
            )
        };
        let p = distribution(w.draw);
        let per_tile = if w.draw > 0 {
            p.win / w.draw as f64
        } else {
            distribution(1).win
        };
        let ron = w
            .wins
            .iter()
            .map(|x| u32::from(x.live) * x.ron)
            .sum::<u32>();
        [
            p.ready,
            p.win,
            p.win * w.average,
            w.quality,
            ron as f64 * per_tile,
        ]
    }
}
#[no_mangle]
pub extern "C" fn asura_search_follow(
    r: Scoring,
    state: Node,
    v: Valuation,
    flow: super::table::Flow,
    f: Follow,
) -> ForecastRows {
    let invalid = ForecastRows {
        rows: [[0.; 6]; 34],
        size: NONE,
    };
    catch_unwind(|| {
        if !r.valid(&state)
            || f.draws >> 34 != 0
            || f.draws == 0
            || f.hits == 0
            || f.hits > 136
            || f.mass == 0
            || f.mass > 4
            || f.total > 136
            || f.samples > 3
        {
            return None;
        }
        let mut direct = Vec::with_capacity(34);
        let mut count = 0u8;
        for i in 0..34 {
            if has(f.draws, i) {
                if state.stock[i] == 0 {
                    return None;
                }
                count += state.stock[i];
                direct.push(i);
            }
        }
        let sizes = (2 << 56) | u64::from(f.hits) | (u64::from(count) << 8);
        let mut choices = Vec::with_capacity(direct.len());
        if f.samples == 0 {
            for i in direct {
                choices.push((i, state.stock[i] as f64 / count as f64));
            }
        } else {
            for j in 0..f.samples {
                let mut x = (j as f64 + 0.5) * count as f64 / f.samples as f64;
                for &i in &direct {
                    x -= state.stock[i] as f64;
                    if x < 0. {
                        choices.push((i, 1. / f.samples as f64));
                        break;
                    }
                }
            }
        }
        let mut output = invalid;
        output.size = 0;
        for (i, weight) in choices {
            let branch = Node {
                draw: i as u8,
                ..state
            };
            let outcome = if f.attack != 0 {
                let result = asura_search_continue(r, branch, v, flow, f.late, f.throws.into());
                if result.valid != 1 {
                    return None;
                }
                if result.cut == NONE {
                    continue;
                }
                f.attack(result, sizes)?
            } else {
                let result = asura_search_ready(r, branch);
                if result.valid != 1 {
                    return None;
                }
                if result.cut == NONE {
                    continue;
                }
                f.soul(result.wait, sizes)
            };
            let row = &mut output.rows[output.size as usize];
            row[0] = weight * f.mass as f64 / f.hits as f64;
            row[1..].copy_from_slice(&outcome);
            output.size += 1;
        }
        Some(output)
    })
    .ok()
    .flatten()
    .unwrap_or(invalid)
}
