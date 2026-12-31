//! 一次跨语言调用处理整组座位/摸切。只操作本次按值传入的牌，座位 3 表示自家。
use super::{total, Hand, CACHE};
use std::panic::catch_unwind;

#[repr(C)]
pub struct World {
    hands: [Hand; 3],
    wall: [u8; 8],
    size: u8,
    active: u8,
}

#[derive(Default)]
#[repr(C)]
pub struct Path {
    draws: [u8; 2],
    cuts: [u8; 6],
    retired: [u8; 3],
    sizes: [u8; 3],
    valid: u8,
}

// 取样和洗牌继续使用相同的 Python Random(416)，从实际抽取的牌开始模拟两轮。
fn simulate(mut w: World) -> Option<Path> {
    if w.size > 8
        || w.active > 7
        || w.wall.iter().any(|&i| i >= 34)
        || w.hands
            .iter()
            .any(|c| !matches!(total(c), 1 | 4 | 7 | 10 | 13) || c.iter().any(|&n| n > 4))
    {
        return None;
    }
    CACHE.with(|cache| {
        let mut s = cache.borrow_mut();
        let mut p = Path::default();
        let mut wall = w.wall[..w.size as usize].iter();
        for _ in 0..2 {
            for seat in (0..3).rev() {
                if w.active & (1 << seat) == 0 {
                    continue;
                }
                let Some(&draw) = wall.next() else {
                    break;
                };
                let h = &mut w.hands[seat];
                h[draw as usize] += 1;
                if h[draw as usize] > 4 {
                    return None;
                }
                let need = (total(h) - 2) / 3;
                if s.complete(*h, need) {
                    w.active &= !(1 << seat);
                    p.retired[p.sizes[2] as usize] = seat as u8;
                    p.sizes[2] += 1;
                    continue;
                }
                let best = (0..34).filter(|&i| h[i] > 0).min_by_key(|&i| {
                    let mut base = *h;
                    base[i] -= 1;
                    let mut links = 0;
                    let flex = if i < 27 {
                        if i % 9 > 0 {
                            links += h[i - 1];
                        }
                        if i % 9 < 8 {
                            links += h[i + 1];
                        }
                        1 + 3.min(i % 9).min(8 - i % 9)
                    } else {
                        usize::from(i == 27 || i >= 31)
                    };
                    (s.distance(base, need), h[i] + links, flex)
                })?;
                h[best] -= 1;
                p.cuts[p.sizes[1] as usize] = best as u8;
                p.sizes[1] += 1;
            }
            if w.active == 0 {
                break;
            }
            let Some(&draw) = wall.next() else {
                break;
            };
            p.draws[p.sizes[0] as usize] = draw;
            p.sizes[0] += 1;
        }
        p.valid = 1;
        Some(p)
    })
}

#[no_mangle]
pub extern "C" fn asura_simulate_v1(w: World) -> Path {
    catch_unwind(|| simulate(w))
        .ok()
        .flatten()
        .unwrap_or_default()
}

#[repr(C)]
#[derive(Default)]
pub struct Income {
    pub(super) gain: f64,
    pub(super) finish: f64,
    pub(super) reach: f64,
    pub(super) rates: [[[f64; 2]; 3]; 3],
    pub(super) valid: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Flow {
    pub(super) paths: [[u8; 20]; 3],
    pub(super) lengths: [u8; 3],
    pub(super) seats: [u8; 3],
    pub(super) declared: u8,
    pub(super) size: u8,
    pub(super) weights: [[[f64; 34]; 3]; 3],
}

#[repr(C)]
pub struct Waits {
    pub(super) draw: f64,
    pub(super) points: f64,
    pub(super) total: f64,
    pub(super) size: i32,
    pub(super) outs: [[f64; 4]; 34],
}

fn income(flow: Flow, w: Waits) -> Option<Income> {
    if !(1..=3).contains(&flow.size) || !(0..=34).contains(&w.size) || w.total < 1. {
        return None;
    }
    let mut res = Income::default();
    for j in 0..flow.size as usize {
        let rates = &mut res.rates[j];
        for (i, pair) in rates.iter_mut().enumerate() {
            if flow.seats[j] & (1 << i) == 0 {
                continue;
            }
            let mut mass = 0.;
            let mut points = 0.;
            for &[tile, count, value, locked] in &w.outs[..w.size as usize] {
                if !(0.0..34.0).contains(&tile) || tile.fract() != 0. {
                    return None;
                }
                let n = flow.weights[j][i][tile as usize]
                    * if flow.declared & (1 << i) != 0 {
                        locked
                    } else {
                        count
                    };
                mass += n;
                points += n * value;
            }
            let hit = (mass / w.total).min(0.45);
            *pair = [hit, if mass != 0. { hit * points / mass } else { 0. }];
        }
        let mut survive = 1.;
        let mut taken = 0.;
        for &seat in flow.paths[j].get(..flow.lengths[j] as usize)? {
            let [hit, gain] = if seat == 3 {
                let rate = (w.draw / (w.total - taken).max(1.)).min(1.);
                taken += 1.;
                [
                    rate,
                    if w.draw != 0. {
                        rate * w.points / w.draw
                    } else {
                        0.
                    },
                ]
            } else {
                if seat >= 3 || flow.seats[j] & (1 << seat) == 0 {
                    return None;
                }
                rates[seat as usize]
            };
            res.gain += survive * gain;
            survive *= 1. - hit;
            if seat == 3 && taken == 1. {
                res.reach += survive;
            }
        }
        res.finish += 1. - survive;
    }
    res.gain /= f64::from(flow.size);
    res.finish /= f64::from(flow.size);
    res.reach /= f64::from(flow.size);
    res.valid = 1;
    Some(res)
}

#[no_mangle]
pub extern "C" fn asura_flow_v1(flow: Flow, w: Waits) -> Income {
    catch_unwind(|| income(flow, w))
        .ok()
        .flatten()
        .unwrap_or_default()
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Rival {
    safe: u64,
    passed: u64,
    honors: u64,
    dragons: u64,
    ready: f64,
    points: f64,
    declaration: i32,
    flush: i32,
    triplets: i32,
    dealer: i32,
}

#[repr(C)]
pub struct Table {
    rivals: [Rival; 3],
    seen: Hand,
    dora: Hand,
    size: u8,
    simple: u8,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct Risk {
    chance: f64,
    loss: f64,
    rows: [[f64; 2]; 3],
}

#[repr(C)]
pub struct Risks {
    risks: [Risk; 34],
    valid: i32,
}

fn conditional(i: usize, r: Rival, seen: &Hand, simple: bool) -> f64 {
    let bit = 1u64 << i;
    if r.safe & bit != 0 {
        return 0.;
    }
    let mut chance;
    if i >= 27 {
        let honors = r.honors & bit != 0;
        let n = seen[i] as usize;
        if simple {
            return (if honors { 1.05 } else { 0.86 }) * [1., 1., 0.64, 0.29, 0.07][n];
        }
        chance = (if honors { 0.09 } else { 0.064 }) * [1., 1., 0.6, 0.22, 0.02][n];
        if r.dragons.count_ones() == 2 && i >= 31 && r.dragons & bit == 0 {
            chance *= 2.4;
        }
        if r.flush >= 0 {
            chance *= 1.28;
        }
    } else {
        let rank = i as i32 % 9;
        let mut sides = 0.;
        let mut width = 0.;
        for step in [-1i32, 1] {
            if !(0..9).contains(&(rank + 3 * step)) {
                continue;
            }
            let tile = i as i32;
            let wall = seen[(tile + step) as usize].max(seen[(tile + 2 * step) as usize]);
            let suji = r.safe & (1u64 << (tile + 3 * step)) != 0;
            width += 1.;
            sides += match (wall, suji, simple) {
                (4, _, true) => 0.16,
                (4, _, false) => 0.,
                (_, true, true) => 0.26,
                (_, true, false) => 0.16,
                (3, _, true) => 0.66,
                (3, _, false) => 0.48,
                _ => 1.,
            };
        }
        let edge = rank == 0 || rank == 8;
        let focus = r.flush == (i / 9) as i32;
        if simple {
            chance = (0.22 + 0.87 * sides / width) * if edge { 0.71 } else { 1. };
            if r.flush >= 0 {
                chance *= if focus { 1.55 } else { 0.69 };
            }
            return chance;
        }
        chance = 0.032 + 0.069 * sides;
        if edge {
            chance *= 0.69;
        }
        if r.flush >= 0 {
            chance *= if focus { 1.58 } else { 0.52 };
        }
        if r.declaration >= 0
            && r.declaration / 9 == (i / 9) as i32
            && (1..=2).contains(&(r.declaration - i as i32).abs())
        {
            chance *= 1.12;
        }
    }
    if r.triplets != 0 {
        chance = 0.52 * chance + 0.48 * if seen[i] < 3 { 0.12 } else { 0.023 };
    }
    if r.passed & bit != 0 {
        chance *= 0.07;
    }
    chance.min(0.36)
}

fn risks(t: Table, red: bool) -> Option<Risks> {
    if t.size > 3 || t.seen.iter().any(|&n| n > 4) {
        return None;
    }
    let mut out = Risks {
        risks: [Risk::default(); 34],
        valid: 1,
    };
    for (i, risk) in out.risks.iter_mut().enumerate() {
        let mut safe = 1.;
        let mut sum = 0.;
        let mut max = 0f64;
        let premium = f64::from(t.dora[i]) + if red { 1. } else { 0. };
        for (k, &r) in t.rivals[..t.size as usize].iter().enumerate() {
            let p = r.ready * conditional(i, r, &t.seen, t.simple != 0);
            if t.simple != 0 {
                let c = p * (1. + 0.32 * premium);
                max = max.max(c);
                sum += c;
                continue;
            }
            let mut value = r.points;
            if premium != 0. {
                let cap = if r.dealer != 0 { 18000. } else { 12000. };
                value = value.max((value * (1. + 0.47 * premium)).min(cap));
            }
            if r.dragons.count_ones() == 2 && i >= 31 && r.dragons & (1u64 << i) == 0 {
                value = value.max(if r.dealer != 0 { 24000. } else { 16000. });
            }
            risk.rows[k] = [p, p * value];
            safe *= 1. - p;
            risk.loss += p * value;
        }
        risk.chance = if t.simple != 0 {
            max * 0.68 + 0.32 * sum
        } else {
            1. - safe
        };
    }
    Some(out)
}

#[no_mangle]
pub extern "C" fn asura_risks_v1(t: Table, red: i32) -> Risks {
    catch_unwind(|| risks(t, red != 0))
        .ok()
        .flatten()
        .unwrap_or(Risks {
            risks: [Risk::default(); 34],
            valid: 0,
        })
}
// 退场座位不明确时，按原三家组合及 False/True 的字典序逐项累加。
#[repr(C)]
pub struct Draw {
    scores: [f64; 4],
    ready: [f64; 3],
    seats: [u8; 3],
    rivals: u8,
    payers: u8,
    ranked: u8,
}

#[repr(C)]
#[derive(Default)]
pub struct Balance {
    points: [f64; 2],
    places: [f64; 2],
    valid: u8,
}

fn rank(scores: [f64; 4]) -> f64 {
    1. + scores[..3]
        .iter()
        .map(|&n| {
            if n > scores[3] {
                1.
            } else if n == scores[3] {
                0.5
            } else {
                0.
            }
        })
        .sum::<f64>()
}

fn draw_value(t: Draw) -> Option<Balance> {
    if t.payers > t.rivals || t.rivals > 3 {
        return None;
    }
    let mut result = Balance::default();
    let n = t.payers as usize;
    let groups = if n == 0 || t.payers == t.rivals {
        1.
    } else {
        f64::from(t.rivals)
    };
    let mut present = 0u8;
    for &seat in &t.seats[..t.rivals as usize] {
        if seat >= 3 || present & (1 << seat) != 0 {
            return None;
        }
        present |= 1 << seat;
    }
    for group in 0u8..1 << t.rivals {
        if group.count_ones() as usize != n {
            continue;
        }
        for flags in 0usize..1 << n {
            let mut chance = 1.;
            let mut rows = [None; 4];
            let mut bits = n;
            for i in 0..t.rivals as usize {
                if group & (1 << i) == 0 {
                    continue;
                }
                bits -= 1;
                let on = flags & (1 << bits) != 0;
                chance *= if on { t.ready[i] } else { 1. - t.ready[i] };
                rows[t.seats[i] as usize] = Some(on);
            }
            for me in 0..=1 {
                rows[3] = Some(me == 1);
                let count = flags.count_ones() as usize + me;
                if count == 0 || count == n + 1 {
                    continue;
                }
                let receive = (1000 * n / count) as f64;
                let pay = (1000 * n / (n + 1 - count)) as f64;
                let delta = rows.map(|v| match v {
                    Some(true) => receive,
                    Some(false) => -pay,
                    None => 0.,
                });
                result.points[me] += chance * delta[3] / groups;
                if t.ranked != 0 {
                    let after = std::array::from_fn(|i| t.scores[i] + delta[i]);
                    let place = 500. * (rank(t.scores) - rank(after));
                    result.places[me] += chance * place / groups;
                }
            }
        }
    }
    result.valid = 1;
    Some(result)
}

#[no_mangle]
pub extern "C" fn asura_draw_v1(t: Draw) -> Balance {
    catch_unwind(|| draw_value(t))
        .ok()
        .flatten()
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn draw_when_only_one_rival_is_known() {
        let b = asura_draw_v1(Draw {
            scores: [25000.; 4],
            ready: [0.25, 0., 0.],
            seats: [1, 0, 0],
            rivals: 1,
            payers: 1,
            ranked: 1,
        });
        assert_eq!(b.valid, 1);
        assert_eq!(b.points, [-250., 750.]);
        assert_eq!(b.places, [-187.5, 562.5]);
    }
    #[test]
    fn no_wall_or_impossible_inputs() {
        let w = World {
            hands: [[0; 34]; 3],
            wall: [255; 8],
            size: 9,
            active: 7,
        };
        assert_eq!(asura_simulate_v1(w).valid, 0);
        let bad = Draw {
            scores: [0.; 4],
            ready: [0.; 3],
            seats: [1, 1, 2],
            rivals: 3,
            payers: 3,
            ranked: 1,
        };
        assert_eq!(asura_draw_v1(bad).valid, 0);
    }
}
// 保留原来按风险行遍历的顺序。点差和自身退听选择以外的细节由上层用于复盘。
#[repr(C)]
pub struct Endgame {
    scores: [f64; 4],
    threats: [[f64; 3]; 3],
    points: [f64; 2],
    places: [f64; 2],
    gain: f64,
    pressure: f64,
    weight: f64,
    chance: f64,
    ready: f64,
    shape: f64,
    net: f64,
    bonus: f64,
    draws: u8,
    ranked: u8,
    opponent: u8,
    depth: u8,
}

#[repr(C)]
#[derive(Default)]
pub struct EndResult {
    net: f64,
    draw: f64,
    place: f64,
    valid: u8,
}

#[no_mangle]
pub extern "C" fn asura_end_v1(t: Endgame) -> EndResult {
    let empty = EndResult::default();
    if t.draws > 70 || t.depth > 8 || !(0.0..=1.).contains(&t.ready) || t.opponent > 3 {
        return empty;
    }
    let survival = 1. - (t.gain / 6000. + t.pressure * f64::from(t.draws) * 0.035).min(0.9);
    let weight = t.weight * survival * (1. - t.chance);
    let draw = weight * ((1. - t.ready) * t.points[0] + t.ready * t.points[1]);
    let mut place = weight * ((1. - t.ready) * t.places[0] + t.ready * t.places[1]);
    if t.ranked != 0 {
        let start = rank(t.scores);
        let mut delta = 0.;
        for [seat, p, loss] in t.threats {
            if p == 0. {
                continue;
            }
            if !(0.0..3.).contains(&seat) {
                return empty;
            }
            let mut scores = t.scores;
            scores[seat as usize] += loss / p;
            scores[3] += -loss / p;
            delta += p * (500. * (start - rank(scores)));
        }
        place += delta;
        if t.gain != 0. {
            let prize = t.gain.max(4000.);
            let mut scores = t.scores;
            scores[3] += prize;
            if t.opponent < 3 {
                scores[t.opponent as usize] -= prize;
            }
            place += t.gain / prize * (500. * (start - rank(scores)));
        }
    }
    let shape = if t.depth != 0 && t.shape > 0. {
        t.shape * t.weight
    } else {
        0.
    };
    let net = t.net + draw + place + t.bonus - shape;
    EndResult {
        net,
        draw,
        place,
        valid: 1,
    }
}

#[repr(C)]
pub struct Profile {
    progress: f64,
    melds: u8,
    dragons: u8,
    bonus: u8,
    yakuhai: u8,
    flags: u8,
}

#[repr(C)]
#[derive(Default)]
pub struct Threat {
    ready: f64,
    points: i32,
}

// 进度幂沿用调用端数值，避免不同数学库在最后一位的偏差。
#[no_mangle]
pub extern "C" fn asura_threat_v1(p: Profile) -> Threat {
    if p.melds > 4 || p.dragons > 3 || !(0.0..=1.).contains(&p.progress) {
        return Threat::default();
    }
    let (early, late) = [
        (0.015, 0.34),
        (0.07, 0.53),
        (0.22, 0.76),
        (0.54, 0.94),
        (0.99, 0.99),
    ][p.melds as usize];
    let mut ready = early + (late - early) * p.progress;
    let sideways = p.flags & 2 != 0;
    let flush = p.flags & 4 != 0;
    let triplets = p.flags & 8 != 0;
    if p.flags & 1 != 0 {
        ready += 0.04;
    }
    if sideways {
        ready = ready.max(0.97);
    }
    let bonus = i32::from(p.bonus);
    let yakuhai = i32::from(p.yakuhai);
    let mut han = bonus + yakuhai;
    if p.melds == 4 && triplets {
        han += 2;
    }
    if p.melds == 4 && flush {
        han += if p.flags & 16 != 0 { 2 } else { 5 };
    }
    let floor = [0, 1000, 2000, 3900, 7700, 8000, 12000, 12000, 16000][han.min(8) as usize];
    let mut value = if sideways {
        5100
    } else if p.melds == 0 {
        3400
    } else {
        1950
    };
    value += 1100 * bonus + 550 * yakuhai + 1400 * i32::from(triplets) + 2000 * i32::from(flush);
    value = value.max(floor);
    if p.dragons == 3 {
        value = 32000;
    } else if p.dragons == 2 {
        value = value.max(8000);
    }
    let points = f64::from(value) * if p.flags & 32 != 0 { 1.5 } else { 1. };
    Threat {
        ready: ready.min(0.99),
        points: (points / 100.).round_ties_even() as i32 * 100,
    }
}
