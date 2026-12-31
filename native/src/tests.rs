use super::*;

fn counts(ids: &[usize]) -> Counts {
    let mut tiles = [0; 34];
    for &i in ids {
        tiles[i] += 1;
    }
    Counts { tiles }
}

#[test]
fn sequences_never_cross_suits_or_honors() {
    for i in 0..32 {
        let c = counts(&[i, i + 1, i + 2, 33, 33]);
        let legal = i < 27 && i % 9 < 7;
        assert_eq!(asura_complete(c, 1), i64::from(legal));
    }
}

#[test]
fn pair_must_be_separate_from_melds() {
    let c = counts(&[1, 1, 1, 2, 3, 9, 10, 11, 18, 19, 20, 30, 30, 30]);
    assert_eq!(asura_shanten(c, 4), -1);
    assert_eq!(asura_complete(c, 4), 1);
    assert_eq!(asura_melds(c), 4);
    assert_eq!(asura_complete(counts(&[5, 5]), 0), 1);
    assert_eq!(asura_outs(counts(&[33]), 0, 0), 1 << 33);
}

#[test]
fn special_hands() {
    let c = counts(&ORPHANS);
    assert_eq!(asura_outs(c, 4, 0), ORPHANS.iter().map(|i| 1i64 << i).sum());
    let mut won = c;
    won.tiles[33] += 1;
    assert_eq!(asura_complete(won, 4), 1);
    let pairs = counts(&[0, 0, 5, 5, 9, 9, 17, 17, 24, 24, 28, 28, 33, 33]);
    assert_eq!(asura_shanten(pairs, 4), -1);
    assert_eq!(asura_complete(pairs, 4), 1);
    let quad = counts(&[0, 0, 0, 0, 9, 9, 17, 17, 24, 24, 28, 28, 33, 33]);
    assert_eq!(asura_complete(quad, 4), 0);
    assert_eq!(asura_shanten(quad, 4), 1);
}

#[test]
fn no_fifth_copy() {
    let c = counts(&[27, 27, 27, 27]);
    assert_eq!(asura_shanten(c, 1), 1);
    assert_eq!(asura_outs(c, 1, 0), 0);
    let full = counts(&[27, 27, 27, 27, 31]);
    assert_eq!(asura_shanten(full, 1), 0);
}

#[test]
fn malformed_requests_are_rejected_before_recursion() {
    assert_eq!(asura_cuts(counts(&[1]), 0, 0), INVALID);
    assert_eq!(asura_cuts(counts(&[1, 2]), 0, -1), INVALID);
    assert_eq!(asura_cuts(counts(&[1, 2]), 0, 1), INVALID);
    assert_eq!(asura_melds(Counts { tiles: [255; 34] }), INVALID);
    assert_eq!(asura_melds(Counts { tiles: [1; 34] }), INVALID);
    assert_eq!(asura_shanten(counts(&[1]), i32::MAX), INVALID);
    assert_eq!(asura_shanten(counts(&[1]), 4), INVALID);
    assert_eq!(asura_outs(counts(&[1]), 0, -1), INVALID);
    assert_eq!(asura_complete(counts(&[1]), 0), INVALID);
}

#[test]
fn cuts_use_exact_distance_and_keep_the_last_honor() {
    assert_eq!(asura_cuts(counts(&[0, 33]), 0, 0), 1 | 1 << 33);
    let hand = counts(&[27, 27, 27, 27, 31]);
    assert_eq!(asura_cuts(hand, 1, 0), 1 << 27);
    assert_eq!(asura_cuts(hand, 1, 1), 1 << 31);
    assert_eq!(asura_cuts(hand, 1, 2), 0);
}
