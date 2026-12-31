//! 决策策略。仅接收按值复制的已知信息，所有输出均按请求顺序映射回 Python 对象。
//! 每个入口有独立的版本名。位图用精确表示的 34 位整数，浮点评分保持原运算顺序。
use super::{Cache, Hand, CACHE, ORPHANS};

#[repr(C)]
pub struct Input {
    n: i32,
    data: [f64; 320],
}
#[repr(C)]
pub struct Output {
    n: i32,
    data: [f64; 144],
}

struct Reader<'a>(&'a [f64]);
impl Reader<'_> {
    fn num(&mut self) -> f64 {
        let (&n, rest) = self.0.split_first().expect("missing policy value");
        self.0 = rest;
        n
    }
    fn int(&mut self, max: usize) -> usize {
        let f = self.num();
        assert!(f >= 0. && f <= max as f64 && f.fract() == 0.);
        f as usize
    }
    fn flag(&mut self) -> bool {
        self.int(1) != 0
    }
    fn mask(&mut self) -> i64 {
        self.int((1 << 34) - 1) as i64
    }
    fn counts(&mut self) -> Hand {
        std::array::from_fn(|_| self.int(4) as u8)
    }
    fn hand(&mut self) -> Hand {
        let c = self.counts();
        assert!(super::total(&c) <= 14);
        c
    }
}

macro_rules! policy {
    ($name:ident, $f:ident) => {
        #[no_mangle]
        pub extern "C" fn $name(req: Input) -> Output {
            let mut out = Output {
                n: -1,
                data: [0.; 144],
            };
            if let Ok(Some(values)) = std::panic::catch_unwind(|| {
                let data = req.data.get(..req.n as usize)?;
                if !data.iter().all(|n| n.is_finite()) {
                    return None;
                }
                let mut r = Reader(data);
                let values: Vec<f64> = CACHE.with(|c| $f(&mut r, &mut c.borrow_mut()));
                (r.0.is_empty() && values.len() <= 144 && values.iter().all(|x| x.is_finite()))
                    .then_some(values)
            }) {
                out.data[..values.len()].copy_from_slice(&values);
                out.n = values.len() as i32;
            }
            out
        }
    };
}

const HONORS: i64 = (1 << 27) | (7 << 31);
fn bits(m: i64) -> impl Iterator<Item = usize> {
    (0..34).filter(move |i| m & (1 << i) != 0)
}
fn mask(stock: &Hand) -> i64 {
    (0..34).filter(|&i| stock[i] > 0).map(|i| 1 << i).sum()
}
fn copies(m: i64, stock: &Hand) -> i32 {
    bits(m).map(|i| stock[i] as i32).sum()
}
fn pairs(base: &Hand, honors: i64) -> i32 {
    bits(honors).filter(|&i| base[i] >= 2).count() as i32
}
fn shape(c: &mut Cache, h: Hand, honors: i64) -> i32 {
    let mut links = 0;
    for i in 0..27 {
        if h[i] == 0 {
            continue;
        }
        if i % 9 < 8 && h[i + 1] > 0 {
            links += if matches!(i % 9, 0 | 7) { 1 } else { 3 }
        }
        if i % 9 < 7 && h[i + 2] > 0 {
            links += 1
        }
    }
    links + 3 * ((127 - c.states(h).leading_zeros()) / 16) as i32 + 2 * pairs(&h, honors)
}
fn flexibility(i: usize, honors: i64) -> i32 {
    if i >= 27 {
        return i32::from(honors & (1 << i) != 0);
    }
    1 + 3.min(i % 9).min(8 - i % 9) as i32
}
fn value(h: Hand, need: i32) -> i32 {
    let mut v = bits(HONORS).filter(|&i| h[i] >= 3).count() as i32;
    if need == 4 {
        v += 2 * i32::from(h.iter().filter(|&&x| x == 2).count() == 7);
        v += i32::from(ORPHANS.iter().all(|&i| h[i] == 0));
        if h[..27]
            .chunks(9)
            .filter(|s| s.iter().any(|&n| n > 0))
            .count()
            == 1
        {
            v += if h[27..].iter().any(|&n| n > 0) { 3 } else { 6 };
        }
    }
    v
}

fn wait_score(live: f64, furiten: bool, tsumo: f64) -> f64 {
    let ron = if furiten { 0. } else { 1. };
    if tsumo >= 0. {
        return live * (tsumo + ron) / 2.;
    }
    (1..=3)
        .map(|n| live * (n as f64 / 3. + ron) / 2.)
        .sum::<f64>()
        / 3.
}

struct Candidate {
    index: usize,
    tile: usize,
    red: bool,
    depth: i32,
    risk: f64,
    extra: f64,
    outs: i64,
    copies: i32,
    furiten: bool,
    score: f64,
    shape: i32,
    flexibility: i32,
}
impl Candidate {
    fn row(&self) -> [f64; 6] {
        [
            self.index as f64,
            self.depth as f64,
            self.outs as f64,
            self.copies as f64,
            self.furiten as i32 as f64,
            self.score,
        ]
    }
}

fn rank(r: &mut Reader, c: &mut Cache) -> Vec<f64> {
    let counts = r.hand();
    let left = r.counts();
    let drawable = r.counts();
    let size = super::total(&counts);
    assert!(size % 3 == 2);
    let need = (size - 2) / 3;
    let past = r.mask();
    let honors = r.mask();
    let expert = r.flag();
    let calls = r.flag();
    let tsumo = r.num();
    let lead = r.num();
    let one = r.flag();
    let threat = r.num();
    let late = r.flag();
    let dora: [i32; 34] = std::array::from_fn(|_| r.int(5) as i32);
    let n = r.int(14);
    let mut rows = Vec::new();
    for _ in 0..n {
        let tile = r.int(33);
        assert!(counts[tile] > 0);
        rows.push(Candidate {
            tile,
            index: r.int(size as usize - 1),
            red: r.flag(),
            depth: r.int(8) as i32,
            risk: r.num(),
            extra: r.num(),
            outs: 0,
            copies: 0,
            furiten: false,
            score: 0.,
            shape: 0,
            flexibility: 0,
        });
    }
    let low = rows.iter().map(|d| d.depth).min().unwrap();
    if expert && low >= 1 && threat >= 0.77 && !(low == 1 && lead < 7500. && threat < 1.14 && !late)
    {
        let push = rows
            .iter()
            .filter(|d| d.depth == low)
            .map(|d| d.risk)
            .fold(f64::INFINITY, f64::min);
        let safest = rows.iter().map(|d| d.risk).fold(f64::INFINITY, f64::min);
        if push >= 0.55 && push - safest >= 0.36 {
            let cost =
                |d: &Candidate| (d.risk + 0.12 * (d.depth - low) as f64, dora[d.tile], d.red);
            let best = rows
                .iter_mut()
                .min_by(|a, b| cost(a).partial_cmp(&cost(b)).unwrap())
                .unwrap();
            if best.depth > low {
                let mut base = counts;
                base[best.tile] -= 1;
                best.outs = c.outs(base, need, best.depth) & mask(&drawable);
                best.copies = copies(best.outs, &drawable);
                best.score = -best.risk;
                let mut result = vec![1.];
                result.extend(best.row());
                return result;
            }
        }
    }

    rows.retain(|d| d.depth == low);
    for d in &mut rows {
        let mut base = counts;
        let i = d.tile;
        base[i] -= 1;
        d.shape = shape(c, base, honors);
        d.flexibility = if counts[i] == 1 {
            flexibility(i, honors)
        } else {
            0
        };
        d.outs = c.outs(base, need, low);
        if low > 0 {
            d.outs &= mask(&drawable);
        }
        d.copies = copies(d.outs, if low > 0 { &drawable } else { &left });
        d.furiten = low == 0 && d.outs & (past | (1 << i)) != 0;
        let mut score = d.copies as f64;
        if calls {
            if low == 0 {
                let bonus = bits(d.outs)
                    .map(|w| {
                        let mut full = base;
                        full[w] += 1;
                        (left[w] as i32 * value(full, need).min(4)) as f64 * 0.28
                    })
                    .sum::<f64>();
                let held = d.copies - copies(d.outs, &drawable);
                score = wait_score(score + bonus, d.furiten, tsumo)
                    - wait_score(held as f64, true, tsumo);
            } else {
                score += 0.16 * d.shape as f64;
                score += 1.2 * pairs(&base, honors) as f64;
                if counts[i] == 1 && low >= 2 {
                    score -= 0.3 * d.flexibility as f64;
                }
                score += d.extra;
            }
            if d.red {
                score -= 2.;
            }
        }
        if tsumo >= 0. {
            if !calls && low == 0 {
                score = wait_score(score, d.furiten, tsumo);
            }
            score -= dora[i] as f64 * if calls { 2.7 } else { 1.1 };
            if low == 0 {
                score += 0.24 * bits(d.outs).map(|w| left[w] as i32 * dora[w]).sum::<i32>() as f64;
            }
            let mut defense = match low {
                0 => 2.2,
                1 => 6.,
                _ => 13.,
            };
            if lead >= 7500. {
                defense *= 1.35;
            }
            if one && low == 0 && !d.furiten {
                defense *= 0.78;
            }
            if !calls {
                defense *= 0.35;
            }
            score -= defense * d.risk * if d.red { 1.25 } else { 1. };
        }
        d.score = score;
    }
    let key = |d: &Candidate| {
        (
            d.copies > 0,
            !d.furiten,
            d.score,
            !d.red,
            d.shape,
            -d.flexibility,
            d.index + 1 == size as usize,
        )
    };
    rows.sort_by(|a, b| key(b).partial_cmp(&key(a)).unwrap());
    let mut result = vec![0.];
    for row in rows {
        result.extend(row.row());
    }
    result
}
policy!(asura_policy_v1_rank, rank);

// 混天向听 1 或 2 的完整第二层。外层每个候选前后复核时限，不提交半层结果。
fn second(r: &mut Reader, c: &mut Cache) -> Vec<f64> {
    let base = r.hand();
    let left = r.counts();
    let stock = r.counts();
    let draws = r.mask();
    let past = r.mask();
    let depth = r.int(2) as i32;
    let tsumo = r.num();
    assert!(depth >= 1 && super::total(&base) % 3 == 1);
    let need = super::total(&base) / 3;
    let mut total = 0.;
    for draw in bits(draws) {
        let mut next = stock;
        let mut full = base;
        assert!(base[draw] < 4 && stock[draw] > 0);
        full[draw] += 1;
        next[draw] -= 1;
        let mut best: f64 = 0.;
        for cut in 0..34 {
            if full[cut] == 0 || cut == draw {
                continue;
            }
            let mut after = full;
            after[cut] -= 1;
            if c.distance(after, need) != depth - 1 {
                continue;
            }
            let outs = c.outs(after, need, depth - 1);
            if depth == 2 {
                best = best.max(copies(outs, &next) as f64);
            } else {
                let live = copies(outs, &left) - i32::from(outs & (1 << draw) != 0);
                let furiten = outs & (past | (1 << cut)) != 0;
                let held = copies(outs, &left) - copies(outs, &stock);
                best = best.max(
                    wait_score(live as f64, furiten, tsumo) - wait_score(held as f64, true, tsumo),
                );
            }
        }
        total += stock[draw] as f64 * best;
    }
    vec![total]
}
policy!(asura_policy_v1_second, second);

fn yaku(h: &Hand, shown: &Hand, honors: i64, waits: i64) -> bool {
    if bits(honors).any(|i| shown[i] >= 3 || h[i] >= 3) {
        return true;
    }
    let all = mask(h) | mask(shown) | waits;
    !ORPHANS.iter().any(|i| all & (1 << i) != 0)
        || (0..3).filter(|&s| all & (511 << (s * 9)) != 0).count() <= 1
}

// 役牌、断幺或染手。可选下标由外层先过滤，Rust 只从已给定的牌种中挑选。
fn candidates(r: &mut Reader, c: &mut Cache) -> Vec<f64> {
    let h = r.hand();
    let shown = r.counts();
    let honors = r.mask();
    let legal = r.mask();
    let need = super::total(&h) / 3;
    assert!(super::total(&h) % 3 == 2);
    let mut result = 0i64;
    for i in bits(legal) {
        let mut after = h;
        assert!(after[i] > 0);
        after[i] -= 1;
        if !yaku(&after, &shown, honors, 0) {
            continue;
        }
        if c.distance(after, need) == 0 && !yaku(&after, &shown, honors, c.outs(after, need, 0)) {
            continue;
        }
        result |= 1 << i;
    }
    vec![if result == 0 { legal } else { result } as f64]
}
policy!(asura_policy_v1_candidates, candidates);

fn declare(r: &mut Reader, _: &mut Cache) -> Vec<f64> {
    let base = r.hand();
    let shown = r.counts();
    let honors = r.mask();
    let waits = r.mask();
    let planned = r.num();
    let enough = r.flag();
    let check = r.flag();
    let threat = r.num();
    let danger = r.num();
    let copies = r.num();
    let lead = r.num();
    let one = r.flag();
    let choice = if planned >= 0. {
        planned == 1.
    } else if !enough {
        false
    } else if !check {
        true
    } else {
        !(threat >= 0.95 && danger > 0.7 && copies < 4.
            || lead > 4500. && (one || threat >= 0.77) && yaku(&base, &shown, honors, waits))
    };
    vec![choice as i32 as f64]
}
policy!(asura_policy_v1_declare, declare);

fn kan(r: &mut Reader, c: &mut Cache) -> Vec<f64> {
    let h = r.hand();
    let left = r.counts();
    let shown = r.counts();
    let honors = r.mask();
    let tile = r.int(33);
    let added = r.flag();
    let need = super::total(&h) / 3;
    assert!(super::total(&h) % 3 == 2 && h[tile] == if added { 1 } else { 4 });
    let mut base = h;
    base[tile] = 0;
    let updated = need - i32::from(!added);
    let after = c.distance(base, updated);
    let old: Vec<_> = bits(mask(&h))
        .map(|cut| {
            let mut before = h;
            before[cut] -= 1;
            (before, c.distance(before, need))
        })
        .collect();
    let low = old.iter().map(|x| x.1).min().unwrap();
    if after > low || added && after > 1 {
        return vec![0.];
    }
    let new = c.outs(base, updated, after);
    let live = copies(new, &left);
    if live == 0 {
        return vec![0.];
    }
    if added {
        return vec![(after > 0 || yaku(&base, &shown, honors, new)) as i32 as f64];
    }
    for (before, s) in old {
        if s != low {
            continue;
        }
        let prev = c.outs(before, need, low);
        if low == 0 && new != prev || after == low && live < copies(prev, &left) {
            return vec![0.];
        }
    }
    vec![1.]
}
policy!(asura_policy_v1_kan, kan);

fn can_call(r: &mut Reader, _: &mut Cache) -> Vec<f64> {
    let honors = r.mask();
    let base = r.hand();
    let shown = r.counts();
    let outs = r.mask();
    let depth = r.int(8);
    let before = r.int(8);
    let copies = r.num();
    let furiten = r.flag();
    let fold = r.flag();
    let danger = r.num();
    let threat = r.num();
    let one = r.flag();
    let lead = r.num();
    let approved = !fold
        && depth < before
        && depth <= 1
        && !furiten
        && copies > 0.
        && yaku(&base, &shown, honors, if depth == 0 { outs } else { 0 })
        && !(threat >= 0.77 && (depth > 0 || danger > 0.39 || copies < 3.))
        && !(depth > 0 && (copies < 5. || one && lead > 7500.));
    vec![approved as i32 as f64]
}
policy!(asura_policy_v1_can_call, can_call);

fn bonus(han: usize, fu: usize) -> usize {
    match han {
        13.. => 8000,
        11.. => 6000,
        8.. => 4000,
        6.. => 3000,
        _ => 2000.min(fu << (han + 2)),
    }
}

fn kan_bonus(r: &mut Reader, _: &mut Cache) -> Vec<f64> {
    let h = r.hand();
    let exposed = r.counts();
    let stock = r.counts();
    let replacement = r.flag();
    let n = r.int(34);
    let mut result = Vec::new();
    for _ in 0..n {
        let win = r.int(33);
        for extra in [0, usize::from(replacement)] {
            let points = r.num();
            let han = r.int(256);
            let fu = r.int(256);
            if points == 0. || han == 0 || fu == 0 || han >= 13 {
                result.push(points);
                continue;
            }
            let raised = bonus(han + extra, fu);
            let delta: usize = (0..34)
                .map(|i| {
                    let k = (h[i] + exposed[i]) as usize + usize::from(i == win);
                    let prev = match i {
                        0 | 9 | 18 => i + 8,
                        27 => 30,
                        31 => 33,
                        _ => i - 1,
                    };
                    stock[prev] as usize * (bonus(han + extra + k, fu) - raised)
                })
                .sum();
            let expected = raised as f64 + delta as f64 / super::total(&stock).max(1) as f64;
            result.push(points * expected / bonus(han, fu) as f64);
        }
    }
    result
}
policy!(asura_policy_v1_kan_bonus, kan_bonus);

// 换牌时保留十张或十一张。这里仍按四面子计算，允许不完整的对子与国士路线。
fn exchange(r: &mut Reader, c: &mut Cache) -> Vec<f64> {
    let mode = r.int(2);
    let honors = r.mask();
    let dora: [i32; 34] = std::array::from_fn(|_| r.int(5) as i32);
    let official = r.mask();
    let red = r.mask();
    let size = r.int(14);
    let ids: Vec<_> = (0..size).map(|_| r.int(33)).collect();
    assert!(size >= 13 && (official == 0 || official.count_ones() == 3 && official < 1 << size));
    let mut counts = [0u8; 34];
    for &i in &ids {
        counts[i] += 1;
    }
    assert!(counts.iter().all(|&n| n <= 4));
    let max_red = (official & red).count_ones();
    let target = if official != 0 {
        let mut base = counts;
        for i in bits(official) {
            base[ids[i]] -= 1;
        }
        c.distance(base, 4) - 2
    } else {
        8
    };
    let mut best = official;
    let mut best_key = None;
    let mut rows: Vec<(Hand, i32, i64, i32, f64)> = Vec::new();
    for a in 0..size - 2 {
        for b in a + 1..size - 1 {
            for d in b + 1..size {
                let picks: i64 = (1 << a) | (1 << b) | (1 << d);
                let reds = (picks & red).count_ones();
                if (mode > 0 || official != 0) && reds > max_red {
                    continue;
                }
                let reds = reds as i32;
                let mut base = counts;
                let mut sent = [ids[a], ids[b], ids[d]];
                for &i in &sent {
                    base[i] -= 1;
                }
                sent.sort_unstable();
                let repeats = i32::from(sent[0] == sent[1]) + i32::from(sent[1] == sent[2]);
                let changed = (official & !picks).count_ones() as i32;
                let depth = c.distance(base, 4);
                if mode == 2 {
                    if let Some(row) = rows.iter_mut().find(|(h, k, ..)| *h == base && *k == reds) {
                        if picks == official {
                            row.2 = picks;
                        }
                        continue;
                    }
                    let pairs_left = base.iter().filter(|&&n| n >= 2).count() as i32;
                    let missing = (base.iter().filter(|&&n| n == 0).count() as i32 - 30).max(0);
                    let depth = depth.min(6 - pairs_left + missing);
                    let mut v =
                        0.013 * shape(c, base, HONORS) as f64 + 0.11 * pairs(&base, honors) as f64;
                    let premium = (0..34).map(|i| base[i] as i32 * dora[i]).sum::<i32>();
                    v += 0.045 * pairs_left as f64 + 0.21 * (premium - reds) as f64;
                    v -= 0.15 * repeats as f64;
                    rows.push((base, reds, picks, depth, v));
                    continue;
                }
                if depth > target {
                    continue;
                }
                let key = if mode == 1 {
                    let mut gift = 8 * repeats + 5 * sent.iter().map(|&i| dora[i]).sum::<i32>();
                    if sent[2] < 27
                        && sent[0] / 9 == sent[2] / 9
                        && repeats == 0
                        && sent[2] == sent[0] + 2
                    {
                        gift += 8;
                    }
                    let kept = shape(c, base, HONORS) + 4 * pairs(&base, honors);
                    (depth, reds, gift - kept, changed)
                } else {
                    let cost = 5 * repeats + 8 * reds + 6 * changed - shape(c, base, HONORS);
                    let gifts = sent.iter().filter(|&&i| HONORS & (1 << i) != 0).count() as i32;
                    (depth, cost, gifts, 0)
                };
                if best_key.map_or(true, |k| key < k) {
                    best = picks;
                    best_key = Some(key);
                }
            }
        }
    }
    if mode != 2 {
        return vec![best as f64];
    }
    rows.sort_by(|a, b| (b.4 - b.3 as f64).partial_cmp(&(a.4 - a.3 as f64)).unwrap());
    let mut result = vec![];
    for (rank, (_, red, picks, depth, v)) in rows.into_iter().enumerate() {
        if rank < 20 || picks == official {
            result.extend([picks as f64, red as f64, depth as f64, v]);
        }
    }
    result
}
policy!(asura_policy_v1_exchange, exchange);

// 抽样顺序保留 Python 的 Random(3517)。分开计入向听和进张，只由外层提交完整层。
fn sample(r: &mut Reader, c: &mut Cache) -> Vec<f64> {
    let h = r.hand();
    assert!((10..=11).contains(&super::total(&h)));
    let stock = r.counts();
    let width = r.flag();
    let n = r.int(45);
    let mut sum = 0.;
    for _ in 0..n {
        let mut full = h;
        let mut left = stock;
        for _ in 0..3 {
            let i = r.int(33);
            assert!(left[i] > 0 && full[i] < 4);
            left[i] -= 1;
            full[i] += 1;
        }
        let depth = c.distance(full, 4);
        if !width {
            sum += depth as f64;
            continue;
        }
        if depth < 0 {
            continue;
        }
        let mut best = 0;
        if super::total(&full) == 14 {
            for i in bits(mask(&full)) {
                let mut base = full;
                base[i] -= 1;
                if c.distance(base, 4) == depth {
                    best = best.max(copies(c.outs(base, 4, depth), &left));
                }
            }
        } else {
            best = copies(c.outs(full, 4, depth), &left);
        }
        sum += (best as f64 / [8., 24., 48., 72., 96.][depth.min(4) as usize]).min(1.);
    }
    vec![sum]
}
policy!(asura_policy_v1_sample, sample);
// 自摸、荣和、暴露巡数共用同一份余枚。保留零余枚和牌侧，不增加虚拟荣和收益。
fn wait_mass(r: &mut Reader, _: &mut Cache) -> Vec<f64> {
    let total = r.num().max(1.);
    let dora = r.mask();
    let factor = r.num();
    let n = r.int(34);
    let mut tsumo_mass: f64 = 0.;
    let mut tsumo_points = 0.;
    let mut ron_mass = 0.;
    let mut ron_points = 0.;
    for _ in 0..n {
        let i = r.int(33);
        let live = r.num();
        let draw = r.num();
        let ron = r.num();
        let tsumo = r.num();
        if tsumo != 0. {
            tsumo_mass += draw;
        }
        tsumo_points += draw * tsumo;
        if ron == 0. {
            continue;
        }
        let mut ease = if i >= 27 || matches!(i % 9, 0 | 8) {
            1.16
        } else {
            0.82
        };
        if dora & (1 << i) != 0 {
            ease *= 0.62;
        }
        ron_mass += ease * live;
        ron_points += ease * live * ron;
    }
    let miss = 1. - (factor * ron_mass / total).min(0.45);
    vec![miss, tsumo_mass, tsumo_points, ron_mass, ron_points]
}
policy!(asura_policy_v1_wait_mass, wait_mass);

fn income(r: &mut Reader, _: &mut Cache) -> Vec<f64> {
    let tsumo_mass = r.num();
    let tsumo_points = r.num();
    let ron_mass = r.num();
    let ron_points = r.num();
    let total = r.num().max(1.);
    let turns = r.int(80);
    let ron_rate = 1. - r.num();
    let remain = r.num();
    let mut survive = 1.;
    let mut gain = 0.;
    let mut exposure = 0.;
    for i in 0..turns {
        let hit = (tsumo_mass / (total - i as f64).max(1.)).min(1.);
        gain += survive * hit * tsumo_points / tsumo_mass.max(1.);
        survive *= 1. - hit;
        gain += survive * ron_rate * ron_points / ron_mass.max(0.01);
        survive *= 1. - ron_rate;
        exposure += survive;
    }
    if remain < 1. {
        gain += survive * (1. - remain) * ron_points / ron_mass.max(0.01);
        survive *= remain;
    }
    vec![survive, gain, exposure]
}
policy!(asura_policy_v1_income, income);

// 听牌实值由具体局面提供。进攻、退向听、未完成听口估值时的保听路径分别计算。
fn battle(r: &mut Reader, _: &mut Cache) -> Vec<f64> {
    let depth = r.int(8);
    let low = r.int(8);
    let copies = r.num();
    let score = r.num();
    let future = r.num();
    let retreat = r.flag();
    let chance = r.num();
    let loss = r.num();
    let stressed = r.flag();
    let reserve = r.num();
    let incoming = r.num();
    let protection = r.num();
    let payers = r.num();
    let turns = r.num();
    let forecast = r.flag();
    let mut gain = r.num();
    let mut finish = r.num();
    let lock = r.num();
    let gain5 = r.num();
    let ron5 = r.num();
    let tsumo5 = r.num();
    let ready3 = r.num();
    let quality = r.num();
    let entry = r.flag();
    let bonus = r.num();
    let mut value;
    if retreat {
        value = -95. * (depth as f64 - low as f64) + copies.min(60.);
    } else if depth == 0 {
        value = if copies == 0. {
            -80.
        } else if forecast {
            (12. * copies).min(100.)
        } else {
            17. * score
        };
    } else {
        if forecast {
            gain = (gain5 + ron5 * 0.68 * payers) * (turns / 5.).powf(2.);
            finish = (tsumo5 * (1. + 0.68 * payers)).min(0.9) * turns / 5.;
        }
        value = (score - future) * [17., 17., 9., 3., 1.25][depth.min(4)];
        if depth == 1 {
            value += 130.;
        }
        if forecast {
            value += 110. * ready3 + 4. * quality;
            if entry {
                value += 120. * bonus;
            }
        }
        if copies == 0. {
            value = -80.;
        }
        if low == 0 {
            value = -180. + 80. * bonus;
        }
    }
    if stressed {
        value += reserve.min(3.) * 28.;
    }
    let incoming = incoming * (1. - 0.55 * finish);
    let reward = if depth == 0 && !forecast && !retreat {
        value
    } else {
        gain + value - lock
    };
    let net = (1. - chance) * reward - (loss * protection + incoming);
    vec![gain, incoming, lock, value, net]
}
policy!(asura_policy_v1_battle, battle);

fn call_cost(r: &mut Reader, _: &mut Cache) -> Vec<f64> {
    let reserve = r.num();
    let remains = r.num();
    let pressure = r.num();
    let loss = r.num();
    let lead = r.num();
    let chance = r.num();
    let value = r.num();
    let depth = r.int(8);
    let before = r.int(8);
    let safety = (reserve - remains).max(0.) * (12. + 95. * pressure);
    let mut cost = loss * if lead > 0. { 1.4 } else { 1. } + safety + 18. + 60. * pressure;
    cost += chance * value.max(0.);
    if depth == before {
        cost += 45.;
    }
    vec![
        cost,
        value - cost,
        (pressure >= 0.77 && depth > 0) as i32 as f64,
    ]
}
policy!(asura_policy_v1_call_cost, call_cost);

fn call_best(r: &mut Reader, _: &mut Cache) -> Vec<f64> {
    let pass = r.num();
    let n = r.int(90);
    let mut best = None;
    let mut winner = 0;
    for i in 0..n {
        let key = (r.num(), r.num(), r.int(13));
        if best.map_or(true, |k| key > k) {
            best = Some(key);
            winner = i;
        }
    }
    vec![winner as f64, (best.unwrap().0 > pass) as i32 as f64]
}
policy!(asura_policy_v1_call_best, call_best);

fn call_ready(r: &mut Reader, _: &mut Cache) -> Vec<f64> {
    let mut value = r.num();
    let kinds = r.num();
    let ron = r.num();
    let physical = r.num();
    let throws = r.num();
    if kinds >= 2. && ron >= 5. {
        value += (9. * ron).min(85.) * (throws / 3.).min(1.);
    } else if ron <= 2. {
        value -= (0.07 * value.max(0.)).min(40.);
    }
    if ron < physical {
        value -= (0.20 * value.max(0.)).min(120.) * (1. - ron / physical);
    }
    vec![value]
}
policy!(asura_policy_v1_call_ready, call_ready);

fn call_entry(r: &mut Reader, _: &mut Cache) -> Vec<f64> {
    let gain5 = r.num();
    let ron5 = r.num();
    let payers = r.num();
    let speed = r.num();
    let bonus = r.num();
    let turns = r.num();
    let ready3 = r.num();
    let calling = r.flag();
    let honor = r.num();
    let yaku = r.num();
    let total = r.num();
    let closed = r.flag();
    let wide = r.num();
    let followup = r.num();
    let income = gain5 + 0.68 * payers * ron5;
    let mut value = income + (7. * speed + 50. * bonus) * turns / 5. + 60. * ready3;
    if calling {
        value += honor * yaku / total.max(1.) * turns / 5.;
    } else if closed {
        value += (4. * wide + 2. * wide.min(yaku)).min(90.) * turns / 5.;
    }
    value += followup * turns / 5.;
    vec![value]
}
policy!(asura_policy_v1_call_entry, call_entry);

fn soul_entry(r: &mut Reader, _: &mut Cache) -> Vec<f64> {
    let gain5 = r.num();
    let ron5 = r.num();
    let turns = r.num();
    let throws = r.num();
    let declare = r.flag();
    let ready3 = r.num();
    let bonus = r.num();
    let speed = r.num();
    let draw_bonus = r.num();
    let copies = r.num();
    let stock = r.num();
    let n = r.int(34);
    let rate = if declare { 0.45 } else { 0.68 };
    let mut value = (gain5 * turns + rate * throws * ron5) * turns / 25.;
    if declare {
        value -= 140. * ready3 * turns / 5.;
    }
    value += (7. * speed + 60. * ready3 + 50. * bonus) * turns / 5.;
    for _ in 0..n {
        value += 9. * r.num() * turns / 5.;
    }
    value += draw_bonus * (copies * turns / stock.max(1.)).min(1.);
    vec![value]
}
policy!(asura_policy_v1_soul_entry, soul_entry);

// “手里能组成提示”与“只能选出一组”是两种不同条件，尤其是赤五与普通五并存时。
fn offers(r: &mut Reader, _: &mut Cache) -> Vec<f64> {
    let tile = r.int(33);
    let left = r.flag();
    let chi = r.flag();
    let pon = r.flag();
    let kan = r.flag();
    let allow_kan = r.flag();
    let red = r.mask();
    let n = r.int(13);
    let mut h = [0u8; 34];
    let mut first = [None; 34];
    let mut types = [0u8; 34];
    let mut same = 0i64;
    for j in 0..n {
        let i = r.int(33);
        h[i] += 1;
        types[i] |= if red & (1 << j) == 0 { 1 } else { 2 };
        first[i].get_or_insert(j);
        if i == tile {
            same |= 1 << j;
        }
    }
    let mut possible = h[tile] < 4 && (!pon || h[tile] >= 2) && (!kan || h[tile] == 3);
    let mut a = -1.;
    let mut b = -1.;
    let mut forbidden = -1.;
    if chi {
        let mut starts = Vec::new();
        if left && tile < 27 {
            for start in tile.saturating_sub(2)..=tile {
                if start / 9 == (start + 2) / 9
                    && (start..=start + 2).all(|i| i == tile || h[i] > 0)
                {
                    starts.push(start);
                }
            }
        }
        possible &= !starts.is_empty();
        if let [start] = starts[..] {
            let used: Vec<_> = (start..=start + 2).filter(|&i| i != tile).collect();
            if used.iter().all(|&i| types[i] != 3) {
                a = first[used[0]].unwrap() as f64;
                b = first[used[1]].unwrap() as f64;
                if start == tile && tile % 9 < 6 {
                    forbidden = (tile + 3) as f64;
                }
                if start + 2 == tile && tile % 9 >= 3 {
                    forbidden = (tile - 3) as f64;
                }
            }
        }
    }
    let p = if pon && h[tile] == 2 { same } else { 0 };
    let k = if kan && h[tile] == 3 && allow_kan {
        same
    } else {
        0
    };
    vec![possible as i32 as f64, p as f64, a, b, forbidden, k as f64]
}
policy!(asura_policy_v1_offers, offers);

fn open_kan(r: &mut Reader, c: &mut Cache) -> Vec<f64> {
    let h = r.hand();
    let base = r.hand();
    let shown = r.counts();
    let left = r.counts();
    let past = r.mask();
    let honors = r.mask();
    let before = r.int(8);
    let need = super::total(&h) / 3;
    assert!(need >= 1 && super::total(&h) == need * 3 + 1 && super::total(&base) == need * 3 - 2);
    if c.distance(base, need - 1) != 0 || !yaku(&base, &shown, honors, 0) {
        return vec![0.];
    }
    let outs = c.outs(base, need - 1, 0);
    let live = copies(outs, &left);
    if (before == 0 && c.outs(h, need, 0) & !outs != 0)
        || live < 3
        || outs & past != 0
        || !yaku(&base, &shown, honors, outs)
    {
        return vec![0.];
    }
    vec![live as f64]
}
policy!(asura_policy_v1_open_kan, open_kan);

// 按原可选牌位顺序去重。赤五与普通五同种，同种有普通牌可打时优先留下赤五。
fn positions(r: &mut Reader, c: &mut Cache) -> Vec<f64> {
    let counts = r.hand();
    let size = super::total(&counts) as usize;
    assert!(size % 3 == 2);
    let red = r.mask();
    let ids: Vec<_> = (0..size).map(|_| r.int(33)).collect();
    let n = r.int(254);
    let mut order = Vec::new();
    let mut selected = [None; 34];
    for _ in 0..n {
        let j = r.int(size - 1);
        let i = ids[j];
        if let Some(old) = selected[i] {
            if red & (1i64 << old) == 0 {
                continue;
            }
        } else {
            order.push(i);
        }
        selected[i] = Some(j);
    }
    let mut rows = Vec::new();
    for i in order {
        let mut base = counts;
        assert!(base[i] > 0);
        base[i] -= 1;
        let depth = c.distance(base, (size / 3) as i32);
        rows.extend([selected[i].unwrap() as f64, depth as f64]);
    }
    rows
}
policy!(asura_policy_v1_positions, positions);

// 混天二层已对所有接近的方案算完。重新比较进张、振听、总分、赤五、牌形及摸切。
// 这里同分仍按第一次排序的先后决胜。
fn deeper(r: &mut Reader, c: &mut Cache) -> Vec<f64> {
    let counts = r.hand();
    let size = super::total(&counts) as usize;
    let low = r.int(2);
    let n = r.int(3);
    let mut best = None;
    let mut result = vec![];
    for j in 0..n {
        let tile = r.int(33);
        let idx = r.int(size - 1);
        let red = r.flag();
        let score = r.num();
        let copies = r.num();
        let furiten = r.flag();
        let future = r.num();
        let mut base = counts;
        assert!(counts[tile] > 0);
        base[tile] -= 1;
        let score = score + future / if low == 1 { 6. } else { 18. };
        let flex = if base[tile] == 0 {
            flexibility(tile, HONORS)
        } else {
            0
        };
        let key = (
            copies > 0.,
            !furiten,
            score,
            !red,
            shape(c, base, HONORS),
            -flex,
            idx + 1 == size,
        );
        if best.map_or(true, |k| key > k) {
            best = Some(key);
            result = vec![j as f64, score];
        }
    }
    result
}
policy!(asura_policy_v1_deeper, deeper);

// 找出进攻最优项后再决定是否允许退守。完整听口未算齐或已锁定时，不能放宽向听。
fn retreats(r: &mut Reader, c: &mut Cache) -> Vec<f64> {
    let counts = r.hand();
    let stock = r.counts();
    let need = super::total(&counts) / 3;
    assert!(super::total(&counts) % 3 == 2);
    let depth = r.int(8);
    let allow = r.flag();
    let n = r.int(48);
    let mut attack = 0;
    let mut high = f64::NEG_INFINITY;
    let mut loss = 0.;
    for i in 0..n {
        let net = r.num();
        let risk = r.num();
        if net > high {
            high = net;
            attack = i;
            loss = risk;
        }
    }
    let mut result = vec![attack as f64];
    for _ in 0..r.int(14) {
        let cut = r.int(33);
        let distance = r.int(8);
        let danger = r.num();
        if !allow || loss < 150. || distance <= depth || loss - danger < 140. {
            continue;
        }
        let mut base = counts;
        assert!(base[cut] > 0);
        base[cut] -= 1;
        let outs = c.outs(base, need, distance as i32) & mask(&stock);
        result.extend([cut as f64, outs as f64, copies(outs, &stock) as f64]);
    }
    result
}
policy!(asura_policy_v1_retreats, retreats);

// 在整层收支、末巡排名和模拟奖励全部计入后排序，首项确定本巡模式。
fn choose(r: &mut Reader, _: &mut Cache) -> Vec<f64> {
    let scored = r.flag();
    let ready = r.flag();
    let stressed = r.flag();
    let pressure = r.num();
    let threat = r.num();
    let n = r.int(50);
    let mut rows = Vec::new();
    for i in 0..n {
        let depth = r.int(8);
        let fold = r.flag();
        let copies = r.num();
        let net = r.num();
        let loss = r.num();
        let gain = r.num();
        rows.push((i, depth, fold, copies, net, loss, gain));
    }
    rows.sort_by(|a, b| b.4.partial_cmp(&a.4).unwrap());
    let (_, depth, fold, copies, _, loss, gain) = rows[0];
    let mode = if !scored {
        0
    } else if ready && depth > 0 && !fold {
        1
    } else if fold {
        if depth >= 3 || pressure >= 1.5 || copies == 0. {
            2
        } else {
            3
        }
    } else if stressed && loss < 120. && (depth >= 3 || copies == 0.) {
        2
    } else if stressed && gain > 2. * loss && gain >= 1200. {
        4
    } else if threat >= 0.25 || pressure >= 0.45 {
        5
    } else {
        4
    };
    let mut result = vec![mode as f64];
    result.extend(rows.iter().map(|row| row.0 as f64));
    result
}
policy!(asura_policy_v1_choose, choose);
