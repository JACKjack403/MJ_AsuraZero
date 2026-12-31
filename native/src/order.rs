//! 昏天用的完整分组。只比较牌，最后同分随机、读牌复核及亮牌过滤留在输入层。
use super::{Cache, Hand, CACHE};

#[repr(C)]
pub struct Input {
    river: u64,
    red: u16,
    size: u8,
    ids: [u8; 14],
}

#[repr(C)]
#[derive(Default)]
pub struct Groups {
    count: u8,
    groups: [u16; 14],
}

fn priority(h: &Hand, i: usize, pairs: usize) -> (u8, usize) {
    if i >= 27 {
        return match (h[i], pairs) {
            (1, _) => (0, 0),
            (2, n) if n > 1 => (1, 1),
            _ => (3, 0),
        };
    }
    let rank = i % 9;
    let mut links = 2 * (h[i] as usize - 1);
    for step in [1, 2] {
        if rank >= step {
            links += h[i - step] as usize * (3 - step);
        }
        if rank + step < 9 {
            links += h[i + step] as usize * (3 - step);
        }
    }
    (
        if links == 0 { 1 } else { 2 },
        5 * links + rank.min(8 - rank),
    )
}

fn group(input: Input, cache: &mut Cache) -> Option<Groups> {
    let n = input.size as usize;
    if !matches!(n, 2 | 5 | 8 | 11 | 14) || input.red >> n != 0 || input.river >> 34 != 0 {
        return None;
    }
    let mut h = [0u8; 34];
    for &t in &input.ids[..n] {
        if t == 255 {
            continue;
        }
        let count = h.get_mut(t as usize)?;
        *count += 1;
        if *count > 4 {
            return None;
        }
    }
    let unknown = n - super::total(&h) as usize;
    if unknown > 2 || n == unknown {
        return None;
    }
    let need = (n as i32 - 2) / 3;
    let pairs = h.iter().filter(|&&x| x == 2).count();
    let drawn = input.ids[n - 1] as usize;
    let mut ranks = [None; 34];
    let mut options = Vec::with_capacity(n);
    for (j, &id) in input.ids[..n].iter().enumerate() {
        if id == 255 {
            continue;
        }
        let i = id as usize;
        let key = *ranks[i].get_or_insert_with(|| {
            let mut left = h;
            left[i] -= 1;
            let depth = if unknown == 0 {
                cache.distance(left, need)
            } else {
                0
            };
            let furiten = unknown == 0
                && depth == 0
                && (cache.outs(left, need, 0) as u64 & (input.river | (1 << i))) != 0;
            let guard = match (i >= 27, h[i], pairs) {
                (_, 3, _) => 3,
                (true, 1, _) => 0,
                (true, 2, 1) => 2,
                _ => 1,
            };
            let melds = |states: u128| (127 - states.leading_zeros()) / 16;
            let remaining = melds(cache.states(left));
            if drawn < 34 && drawn != i {
                left[drawn] -= 1;
            }
            let before = melds(cache.states(left));
            (
                guard == 3,
                depth,
                furiten,
                guard,
                4 - remaining,
                4 - before,
                priority(&h, i, pairs),
            )
        });
        options.push(((key, input.red & (1 << j) != 0), j));
    }
    options.sort_unstable();
    let mut out = Groups::default();
    let mut last = None;
    for (key, j) in options {
        if last != Some(key) {
            out.count += 1;
            last = Some(key);
        }
        out.groups[out.count as usize - 1] |= 1 << j;
    }
    Some(out)
}

#[no_mangle]
pub extern "C" fn asura_order_v1(input: Input) -> Groups {
    std::panic::catch_unwind(|| CACHE.with(|c| group(input, &mut c.borrow_mut())))
        .ok()
        .flatten()
        .unwrap_or_default()
}
