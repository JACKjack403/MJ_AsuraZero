//! 牌形 ABI 1 保持兼容。整批决策的计算接口单独版本化，只由隔离进程调用。
use std::cell::RefCell;

mod attack;
mod order;
mod policy;
mod score;
mod search;
mod table;

#[no_mangle]
pub extern "C" fn asura_decision_abi() -> i32 {
    1
}

#[cfg(test)]
mod tests;

const ORPHANS: [usize; 13] = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];
type Hand = [u8; 34];

// 每个置位表示一种拆分 (面子 m, 搭子 b, 含可作雀头的对子 p)。
// 位号为 16*m + 2*b + p。最多 14 张，m <= 4 且 b <= 7。
// 只在同一花色内取顺子和搭子，字牌只允许对子和刻子。
type States = u128;
const PAIRS: States = 0xaaaa_aaaa_aaaa_aaaa_aaaa_aaaa_aaaa_aaaa;

fn with_pair(states: States) -> States {
    (states | (states << 1)) & PAIRS
}

fn combine(mut a: States, b: States) -> States {
    let mut result = 0;
    while a != 0 {
        let bit = a.trailing_zeros();
        a &= a - 1;
        let other = if bit & 1 == 1 { with_pair(b) } else { b };
        result |= other << (bit & !1);
    }
    result
}

// 每线程固定容量。碰撞只会替换旧项，读取时核对完整的五进制牌形键。
const SIZE: usize = 8192;
struct Cache {
    keys: Vec<u32>,
    values: Vec<States>,
}
impl Cache {
    fn new() -> Self {
        Self {
            keys: vec![0; SIZE],
            values: vec![0; SIZE],
        }
    }
    fn suit(&mut self, c: &mut [u8]) -> States {
        let Some(i) = c.iter().position(|&n| n != 0) else {
            return 1;
        };
        let suited = c.len() == 9;
        let key = c.iter().fold(1u32, |v, &n| v * 5 + u32::from(n));
        let slot = key.wrapping_mul(2654435761) as usize >> (32 - SIZE.trailing_zeros());
        if self.keys[slot] == key {
            return self.values[slot];
        }

        c[i] -= 1;
        let mut states = self.suit(c);
        if c[i] >= 1 {
            c[i] -= 1;
            states |= with_pair(self.suit(c)) << 2;
            if c[i] >= 1 {
                c[i] -= 1;
                states |= self.suit(c) << 16;
                c[i] += 1;
            }
            c[i] += 1;
        }
        if suited {
            for j in i + 1..=(i + 2).min(8) {
                if c[j] != 0 {
                    c[j] -= 1;
                    states |= self.suit(c) << 2;
                    if j == i + 1 && j < 8 && c[j + 1] != 0 {
                        c[j + 1] -= 1;
                        states |= self.suit(c) << 16;
                        c[j + 1] += 1;
                    }
                    c[j] += 1;
                }
            }
        }
        c[i] += 1;
        self.keys[slot] = key;
        self.values[slot] = states;
        states
    }

    fn states(&mut self, mut c: Hand) -> States {
        c.chunks_mut(9)
            .fold(1, |s, suit| combine(s, self.suit(suit)))
    }

    fn complete(&mut self, c: Hand, need: i32) -> bool {
        if need == 4
            && (c.iter().filter(|&&n| n == 2).count() == 7
                || (ORPHANS.iter().all(|&i| c[i] != 0) && ORPHANS.iter().any(|&i| c[i] >= 2)))
        {
            return true;
        }
        // 输入恰有 3*need+2 张。面子取足后只能再取一个对子。
        self.states(c) & (1 << (16 * need + 3)) != 0
    }

    fn distance(&mut self, mut c: Hand, need: i32) -> i32 {
        let mut states = self.states(c);
        let mut best = 2 * need;
        while states != 0 {
            let bit = states.trailing_zeros() as i32;
            states &= states - 1;
            let remaining = need - bit / 16;
            let blocks = (bit / 2) % 8;
            let pair = bit & 1;
            best = best.min(2 * remaining - remaining.min(blocks - pair) - pair);
        }
        if need == 4 {
            let pairs = c.iter().filter(|&&n| n >= 2).count() as i32;
            let unique = c.iter().filter(|&&n| n != 0).count() as i32;
            let missing = ORPHANS.iter().filter(|&&i| c[i] == 0).count() as i32;
            best = best
                .min(6 - pairs + (7 - unique).max(0))
                .min(missing - i32::from(ORPHANS.iter().any(|&i| c[i] >= 2)));
        }
        if best != 0 || !c.contains(&4) {
            return best;
        }
        // 与 efficiency.shanten 保持一致。摸牌后先切一张，再排除等第五枚的假听。
        if total(&c) == 3 * need + 2 {
            let mut value = 2 * need;
            for i in 0..34 {
                if c[i] > 0 {
                    c[i] -= 1;
                    value = value.min(self.distance(c, need));
                    c[i] += 1;
                }
            }
            return value;
        }
        i32::from(self.outs(c, need, 0) == 0)
    }

    fn outs(&mut self, mut c: Hand, need: i32, depth: i32) -> i64 {
        let mut mask = 0;
        for i in 0..34 {
            if c[i] == 4 {
                continue;
            }
            c[i] += 1;
            let useful = if depth == 0 {
                self.complete(c, need)
            } else {
                self.distance(c, need) < depth
            };
            if useful {
                mask |= 1 << i;
            }
            c[i] -= 1;
        }
        mask
    }
}

fn total(c: &Hand) -> i32 {
    c.iter().map(|&x| i32::from(x)).sum()
}

thread_local! { static CACHE: RefCell<Cache> = RefCell::new(Cache::new()); }

// 按值传入 34 字节，无指针借用。非法或非标准手牌返回 -2，交给原算法。
// 所有出口都先检查枚数，保持递归深度、状态位宽及五进制键的约束。
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Counts {
    pub tiles: Hand,
}

const INVALID: i64 = -2;

fn checked(
    c: Counts,
    need: i32,
    f: impl FnOnce(&mut Cache, Hand, i32) -> i64 + std::panic::UnwindSafe,
) -> i64 {
    if !(0..=4).contains(&need) || c.tiles.iter().any(|&n| n > 4) {
        return INVALID;
    }
    let n = total(&c.tiles);
    if n > 14 {
        return INVALID;
    }
    std::panic::catch_unwind(|| CACHE.with(|cache| f(&mut cache.borrow_mut(), c.tiles, n)))
        .unwrap_or(INVALID)
}

#[no_mangle]
pub extern "C" fn asura_abi() -> i32 {
    1
}

#[no_mangle]
pub extern "C" fn asura_shanten(c: Counts, need: i32) -> i64 {
    checked(c, need, |s, h, n| {
        if (1..=2).contains(&(n - 3 * need)) {
            i64::from(s.distance(h, need))
        } else {
            INVALID
        }
    })
}

#[no_mangle]
pub extern "C" fn asura_complete(c: Counts, need: i32) -> i64 {
    checked(c, need, |s, h, n| {
        if n == 3 * need + 2 {
            i64::from(s.complete(h, need))
        } else {
            INVALID
        }
    })
}

#[no_mangle]
pub extern "C" fn asura_melds(c: Counts) -> i64 {
    checked(c, 0, |s, h, _| {
        i64::from((127 - s.states(h).leading_zeros()) / 16)
    })
}

#[no_mangle]
pub extern "C" fn asura_outs(c: Counts, need: i32, depth: i32) -> i64 {
    checked(c, need, |s, h, n| {
        if n == 3 * need + 1 && (0..=8).contains(&depth) {
            s.outs(h, need, depth)
        } else {
            INVALID
        }
    })
}

// 输入是摸牌后的完整计数。每个牌种至多试切一次，按编号返回位图。
// 是否可摸切、赤五位置、禁打、库存和最终排序仍由原搜索逐项处理。
#[no_mangle]
pub extern "C" fn asura_cuts(c: Counts, need: i32, depth: i32) -> i64 {
    checked(c, need, |s, mut h, n| {
        if n != 3 * need + 2 || !(0..=2 * need).contains(&depth) {
            return INVALID;
        }
        let mut mask = 0i64;
        for i in 0..34 {
            if h[i] == 0 {
                continue;
            }
            h[i] -= 1;
            if s.distance(h, need) == depth {
                mask |= 1 << i;
            }
            h[i] += 1;
        }
        mask
    })
}
