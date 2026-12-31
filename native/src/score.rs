//! 与 soul_score.payment 相同的东场、食断、双倍役满规则。
//! 按值接收已验过的 136 编号，所有输入再做边界检查。无指针、无全局可变状态。
use super::{Hand, ORPHANS};

const EMPTY: u8 = 255;
const EAST: usize = 27;

#[repr(C)]
pub struct ScoreInput {
    pub(super) tiles: [u8; 18],     // 已含和牌张和全部副露，余位用 255
    pub(super) melds: [[u8; 2]; 4], // 牌种、类型；空位 [255,255]
    pub(super) indicators: [u8; 5],
    pub(super) winning: u8,
    pub(super) wind: u8,
    pub(super) tsumo: u8,
    pub(super) riichi: u8,
    pub(super) aka: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Score {
    pub(super) mask: u64,
    pub(super) main: u32,
    pub(super) other: u32,
    pub(super) han: u32,
    pub(super) fu: u32,
}

// 位次按 mahjong 2.3.0 的 yaku_id 排序，与 soul_score._YAKU 相同。
// 仅包括 payment 的配置可触发的役。数え役满仍返回原番数和普通役名。
#[derive(Clone, Copy)]
enum Yaku {
    Tsumo,
    Riichi,
    Pinfu,
    Tanyao,
    Iipeiko,
    Haku,
    Hatsu,
    Chun,
    SeatEast,
    SeatSouth,
    SeatWest,
    SeatNorth,
    RoundEast,
    Sanshoku,
    Ittsu,
    Chantai,
    Honroto,
    Toitoi,
    Sanankou,
    Sankantsu,
    SanshokuDoukou,
    Chiitoitsu,
    Shosangen,
    Honitsu,
    Junchan,
    Ryanpeiko,
    Chinitsu,
    Kokushi,
    Chuuren,
    Suuankou,
    Daisangen,
    Shosuushi,
    Ryuisou,
    Suukantsu,
    Tsuisou,
    Chinroto,
    Daisuushi,
    Kokushi13,
    SuuankouTanki,
    PureChuuren,
    Dora,
    Aka,
}
use Yaku::*;

#[derive(Clone, Copy, Default)]
struct Awards {
    mask: u64,
    han: u32,
    yakuman: bool,
}

impl Awards {
    fn add(&mut self, yaku: Yaku, han: u32) {
        if han == 0 {
            return;
        }
        let limit = (Kokushi as u8..=PureChuuren as u8).contains(&(yaku as u8));
        if limit && !self.yakuman {
            *self = Self {
                yakuman: true,
                ..Self::default()
            };
        }
        if self.yakuman == limit {
            self.mask |= 1 << yaku as u8;
            self.han += han;
        }
    }

    fn score(self, ctx: &Context, fu: u32) -> Score {
        let han = self.han.min(78);
        let base = match han {
            0 => return Score::default(),
            1..=4 => (fu << (2 + han)).min(2000),
            5 => 2000,
            6..=7 => 3000,
            8..=10 => 4000,
            11..=12 => 6000,
            _ if self.yakuman => 8000 * (han / 13),
            _ => 8000,
        };
        let pay = |factor: u32| (base * factor).div_ceil(100) * 100;
        let dealer = ctx.wind == EAST;
        let (main, other) = if ctx.tsumo {
            (pay(2), pay(if dealer { 2 } else { 1 }))
        } else {
            (pay(if dealer { 6 } else { 4 }), 0)
        };
        Score {
            mask: self.mask,
            main,
            other,
            han,
            fu,
        }
    }
}

#[derive(Default)]
struct Best {
    score: Score,
    priority: (u32, bool, u32, u32, u32),
    ambiguous: bool,
}

impl Best {
    fn consider(&mut self, ctx: &Context, mut awards: Awards, raw: u32, fu: u32) {
        if awards.han == 0 {
            return;
        }
        awards.add(Dora, ctx.dora);
        awards.add(Aka, ctx.red);
        let score = awards.score(ctx, fu);
        // 拆分先按正常四人总点选取，再按役满、番、符、未取整符。退场分摊另算。
        let key = (
            score.main + 2 * score.other,
            awards.yakuman,
            score.han,
            fu,
            raw,
        );
        if key > self.priority {
            self.score = score;
            self.priority = key;
            self.ambiguous = false;
        } else if key == self.priority && score != self.score {
            // 同分不同役时交还原算法，避免依赖枚举次序。
            self.ambiguous = true;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Sequence,
    Triplet,
    Quad,
}

#[derive(Clone, Copy)]
struct Group {
    tile: usize,
    kind: Kind,
    open: bool,
}

impl Group {
    fn contains(self, win: usize) -> bool {
        win == self.tile
            || (self.kind == Kind::Sequence && (self.tile..=self.tile + 2).contains(&win))
    }
}

struct Context {
    win: usize,
    wind: usize,
    tsumo: bool,
    open: bool,
    declared: usize,
    dora: u32,
    red: u32,
    honors: bool,
    chuuren: Option<Yaku>,
    common: Awards,
}

fn terminal(i: usize) -> bool {
    i >= EAST || matches!(i % 9, 0 | 8)
}

fn next_dora(id: u8) -> usize {
    match id {
        8 | 17 | 26 => usize::from(id - 8),
        30 => EAST,
        33 => 31,
        _ => usize::from(id + 1),
    }
}

fn evaluate(input: ScoreInput) -> Option<Score> {
    if input.tsumo > 1
        || input.riichi > 1
        || input.aka > 1
        || !matches!(input.wind, 27..=30 | EMPTY)
        || input.winning >= 136
        || !input.tiles.contains(&input.winning)
    {
        return None;
    }
    let mut counts: Hand = [0; 34];
    let mut red = 0;
    let mut last = None;
    for id in input.tiles {
        if id == EMPTY {
            continue;
        }
        if id >= 136 || last.is_some_and(|n| n >= id) {
            return None;
        }
        last = Some(id);
        counts[usize::from(id / 4)] += 1;
        if input.aka == 1 && matches!(id, 16 | 52 | 88) {
            red += 1;
        }
    }
    let mut dora = 0;
    for id in input.indicators {
        if id != EMPTY {
            if id >= 34 {
                return None;
            }
            dora += u32::from(counts[next_dora(id)]);
        }
    }
    let mut hand = counts;
    let mut groups = [Group {
        tile: 0,
        kind: Kind::Triplet,
        open: false,
    }; 4];
    let mut declared = 0;
    let mut open = false;
    for [id, ty] in input.melds {
        if [id, ty] == [EMPTY; 2] {
            continue;
        }
        let tile = usize::from(id);
        if tile >= 34 {
            return None;
        }
        let kind = match ty {
            1 if tile < EAST && tile % 9 < 7 => {
                for n in &mut hand[tile..tile + 3] {
                    *n = n.checked_sub(1)?;
                }
                Kind::Sequence
            }
            2 => {
                hand[tile] = hand[tile].checked_sub(3)?;
                Kind::Triplet
            }
            3 | 4 => {
                hand[tile] = hand[tile].checked_sub(4)?;
                Kind::Quad
            }
            _ => return None,
        };
        groups[declared] = Group {
            tile,
            kind,
            open: ty != 4,
        };
        declared += 1;
        open |= ty != 4;
    }
    let win = usize::from(input.winning / 4);
    if hand[win] == 0 || hand.iter().sum::<u8>() as usize + 3 * declared != 14 {
        return None;
    }
    let riichi = input.riichi == 1;
    let tsumo = input.tsumo == 1;
    if open && riichi {
        return Some(Score::default());
    }

    let mut common = Awards::default();
    if !open && tsumo {
        common.add(Tsumo, 1);
    }
    if riichi {
        common.add(Riichi, 1);
    }
    let present = || (0..34).filter(|&i| counts[i] != 0);
    let honors = counts[27..].iter().any(|&n| n != 0);
    let suits = counts[..27]
        .chunks_exact(9)
        .filter(|s| s.iter().any(|&n| n > 0))
        .count();
    if suits == 0 {
        common.add(Tsuisou, 13);
    } else if suits == 1 {
        if honors {
            common.add(Honitsu, if open { 2 } else { 3 });
        } else {
            common.add(Chinitsu, if open { 5 } else { 6 });
        }
    }
    if present().all(|i| matches!(i, 19 | 20 | 21 | 23 | 25 | 32)) {
        common.add(Ryuisou, 13);
    }
    if present().all(terminal) {
        if honors {
            common.add(Honroto, 2);
        } else {
            common.add(Chinroto, 13);
        }
    } else if !present().any(terminal) {
        common.add(Tanyao, 1);
    }
    let chuuren = (declared == 0
        && suits == 1
        && !honors
        && counts[..27]
            .chunks_exact(9)
            .any(|s| s[0] >= 3 && s[8] >= 3 && !s.contains(&0)))
    .then_some(if matches!(counts[win], 2 | 4) {
        PureChuuren
    } else {
        Chuuren
    });
    let ctx = Context {
        win,
        wind: usize::from(input.wind),
        tsumo,
        open,
        declared,
        dora,
        red,
        honors,
        chuuren,
        common,
    };
    let mut best = Best::default();
    if declared == 0 && ORPHANS.iter().all(|&i| counts[i] != 0) && counts.contains(&2) {
        if counts[win] == 2 {
            common.add(Kokushi13, 26);
        } else {
            common.add(Kokushi, 13);
        }
        best.consider(&ctx, common, 0, 0);
    } else {
        if declared == 0 && counts.iter().filter(|&&n| n == 2).count() == 7 {
            common.add(Chiitoitsu, 2);
            best.consider(&ctx, common, 25, 25);
        }
        for pair in 0..34 {
            if hand[pair] >= 2 {
                hand[pair] -= 2;
                divide(&ctx, &mut best, &mut hand, pair, &mut groups, declared);
                hand[pair] += 2;
            }
        }
    }
    (!best.ambiguous).then_some(best.score)
}

// 只有四个面子的固定深度，已声明的牌组不能作为和牌位置。
fn divide(
    ctx: &Context,
    best: &mut Best,
    hand: &mut Hand,
    pair: usize,
    groups: &mut [Group; 4],
    n: usize,
) {
    if n == 4 {
        if pair == ctx.win {
            standard(ctx, best, pair, groups, None);
        }
        for &g in &groups[ctx.declared..] {
            if g.contains(ctx.win) {
                standard(ctx, best, pair, groups, Some(g));
            }
        }
        return;
    }
    let Some(t) = hand.iter().position(|&x| x != 0) else {
        return;
    };
    if hand[t] >= 3 {
        hand[t] -= 3;
        groups[n] = Group {
            tile: t,
            kind: Kind::Triplet,
            open: false,
        };
        divide(ctx, best, hand, pair, groups, n + 1);
        hand[t] += 3;
    }
    if t < EAST && t % 9 <= 6 && hand[t + 1] != 0 && hand[t + 2] != 0 {
        for count in &mut hand[t..t + 3] {
            *count -= 1;
        }
        groups[n] = Group {
            tile: t,
            kind: Kind::Sequence,
            open: false,
        };
        divide(ctx, best, hand, pair, groups, n + 1);
        for count in &mut hand[t..t + 3] {
            *count += 1;
        }
    }
}

fn standard(ctx: &Context, best: &mut Best, pair: usize, groups: &[Group; 4], won: Option<Group>) {
    let mut awards = ctx.common;
    let mut extra = 2 * (u32::from(pair >= 31 || pair == EAST) + u32::from(pair == ctx.wind));
    // 荣和完成刻子时，只有该拆分的该刻子按明刻计符。
    match won {
        None => extra += 2,
        Some(g) if g.kind == Kind::Sequence => {
            let offset = ctx.win - g.tile;
            if offset == 1 || matches!((g.tile % 9, offset), (0, 2) | (6, 0)) {
                extra += 2;
            }
        }
        _ => {}
    }
    let mut seq = [0u8; 27];
    let mut trip = [false; 34];
    let mut outside = terminal(pair);
    let mut sets = 0;
    let mut closed = 0;
    let mut quads = 0;
    let mut closed_run = false;
    for &g in groups {
        let t = g.tile;
        if g.kind == Kind::Sequence {
            seq[t] += 1;
            outside &= matches!(t % 9, 0 | 6);
            closed_run |= !g.open
                && g.contains(ctx.win)
                && !groups[..ctx.declared]
                    .iter()
                    .any(|m| m.kind == Kind::Sequence && m.tile == t);
            continue;
        }
        outside &= terminal(t);
        trip[t] = true;
        sets += 1;
        if !g.open {
            closed += 1;
        }
        let open_fu =
            g.open || (!ctx.tsumo && won.is_some_and(|w| w.kind == Kind::Triplet && w.tile == t));
        let mut value = if open_fu { 2 } else { 4 };
        if terminal(t) {
            value *= 2;
        }
        if g.kind == Kind::Quad {
            value *= 4;
            quads += 1;
        }
        extra += value;
    }
    if !ctx.open && extra == 0 {
        awards.add(Pinfu, 1);
    } else if ctx.tsumo || (ctx.open && extra == 0) {
        extra += 2;
    }
    let raw = extra + if ctx.open || ctx.tsumo { 20 } else { 30 };
    let fu = raw.div_ceil(10) * 10;

    if sets < 4 {
        if outside {
            if ctx.honors {
                awards.add(Chantai, if ctx.open { 1 } else { 2 });
            } else {
                awards.add(Junchan, if ctx.open { 2 } else { 3 });
            }
        }
        if !ctx.open {
            match seq.iter().map(|n| n / 2).sum::<u8>() {
                2 => awards.add(Ryanpeiko, 3),
                1 => awards.add(Iipeiko, 1),
                _ => {}
            }
        }
        if seq
            .chunks_exact(9)
            .any(|s| s[0] > 0 && s[3] > 0 && s[6] > 0)
        {
            awards.add(Ittsu, if ctx.open { 1 } else { 2 });
        }
        if (0..7).any(|t| seq[t] > 0 && seq[t + 9] > 0 && seq[t + 18] > 0) {
            awards.add(Sanshoku, if ctx.open { 1 } else { 2 });
        }
    } else {
        awards.add(Toitoi, 2);
    }
    if sets > 0 {
        // 三暗刻按整手判断。同一张也能补成暗顺时，荣和不必视作明刻。
        if !ctx.tsumo
            && !closed_run
            && groups
                .iter()
                .any(|g| !g.open && g.kind != Kind::Sequence && g.tile == ctx.win)
        {
            closed -= 1;
        }
        match closed {
            3 => awards.add(Sanankou, 2),
            4 if pair == ctx.win => awards.add(SuuankouTanki, 26),
            4 => awards.add(Suuankou, 13),
            _ => {}
        }
        match quads {
            3 => awards.add(Sankantsu, 2),
            4 => awards.add(Suukantsu, 13),
            _ => {}
        }
        if (0..9).any(|t| trip[t] && trip[t + 9] && trip[t + 18]) {
            awards.add(SanshokuDoukou, 2);
        }
        if ctx.honors {
            let mut dragons = 0;
            for (i, yaku) in [Haku, Hatsu, Chun].into_iter().enumerate() {
                if trip[31 + i] {
                    awards.add(yaku, 1);
                    dragons += 1;
                }
            }
            match dragons {
                2 if pair >= 31 => awards.add(Shosangen, 2),
                3 => awards.add(Daisangen, 13),
                _ => {}
            }
            if trip[EAST] {
                awards.add(RoundEast, 1);
            }
            if ctx.wind <= 30 && trip[ctx.wind] {
                awards.add(
                    [SeatEast, SeatSouth, SeatWest, SeatNorth][ctx.wind - EAST],
                    1,
                );
            }
            match trip[27..31].iter().filter(|&&x| x).count() {
                3 if (27..31).contains(&pair) => awards.add(Shosuushi, 13),
                4 => awards.add(Daisuushi, 26),
                _ => {}
            }
        }
        if let Some(yaku) = ctx.chuuren {
            awards.add(yaku, if matches!(yaku, PureChuuren) { 26 } else { 13 });
        }
    }
    best.consider(ctx, awards, raw, fu);
}

#[no_mangle]
pub extern "C" fn asura_score_v1(input: ScoreInput) -> Score {
    // 全零表示无役或未和。全置位表示输入超出支持范围或计算失败，必须走原计分。
    std::panic::catch_unwind(|| evaluate(input))
        .ok()
        .flatten()
        .unwrap_or(Score {
            mask: u64::MAX,
            ..Score::default()
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinfu_and_invalid_material() {
        assert_eq!(std::mem::size_of::<ScoreInput>(), 36);
        assert_eq!(std::mem::size_of::<Score>(), 24);
        // 123456m 12223p 456s，和 6s。按四人闲家自摸计算。
        let mut req = ScoreInput {
            tiles: [EMPTY; 18],
            melds: [[EMPTY; 2]; 4],
            indicators: [EMPTY; 5],
            winning: 92,
            wind: 28,
            tsumo: 1,
            riichi: 0,
            aka: 0,
        };
        req.tiles[..14].copy_from_slice(&[0, 4, 8, 12, 17, 20, 36, 40, 41, 42, 44, 84, 89, 92]);
        let result = asura_score_v1(req);
        assert_eq!(
            (result.han, result.fu, result.main, result.other),
            (2, 20, 700, 400)
        );
        assert_eq!(result.mask, 1 << Tsumo as u8 | 1 << Pinfu as u8);

        let malformed = ScoreInput {
            tiles: [0; 18],
            melds: [[EMPTY; 2]; 4],
            indicators: [EMPTY; 5],
            winning: 0,
            wind: 27,
            tsumo: 1,
            riichi: 0,
            aka: 0,
        };
        assert_eq!(asura_score_v1(malformed).mask, u64::MAX);
    }
}
