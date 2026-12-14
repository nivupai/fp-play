//! R12: the bit-exact reference of the MXFP4 block dot-product unit
//! (`rtl/mxfp4/src/`), and its test vectors.
//!
//! The unit has two parts, both combinational:
//!
//! * **Block dot.** Two blocks of 32 FP4 E2M1 patterns and their two UE8M0
//!   scales in; the exact dot product of the elements out, as the signed
//!   integer `D₄ = 4 · Σ w_i · x_i` (each element is a multiple of ½ with
//!   magnitude at most 6, so `|D₄| ≤ 32 · 144 = 4608`), with the exponent
//!   `e = (scale_w − 127) + (scale_x − 127)` and a NaN flag (either scale
//!   is 0xff). The block's value is `D₄ · 2^(e − 2)`.
//! * **Accumulate.** A signed fixed-point accumulator of [`ACC_WIDTH`]
//!   bits whose least significant bit weighs `2^ACC_LSB`. The term is
//!   shifted onto that grid; bits below the grid are dropped toward zero
//!   and reported as inexact; a term or a sum that does not fit is
//!   reported as overflow (the output then holds the low bits).
//!
//! This is R7c's block-pair product with a different accumulator: R7c
//! rounds every update to binary32, the unit keeps a wide fixed-point sum
//! and rounds nothing while the terms fit its grid. [`block_dot_quarters`]
//! is checked against the element values of [`super::micro`]; the RTL is
//! checked against the vectors [`vectors`] writes.

use super::micro::{decode_e2m1, MxBlock};
use crate::rng::SplitMix64;

pub const BLOCK: usize = 32;
/// Accumulator width in bits (two's complement).
pub const ACC_WIDTH: u32 = 48;
/// The weight of the accumulator's least significant bit is `2^ACC_LSB`.
pub const ACC_LSB: i32 = -24;

/// `4 · Σ w_i · x_i` for two blocks of E2M1 patterns.
pub fn block_dot_quarters(w: &[u8], x: &[u8]) -> i32 {
    assert!(w.len() == x.len() && w.len() <= BLOCK);
    // Twice an element is an integer in −12 … 12.
    let twice = |p: u8| (decode_e2m1(p) * 2.0) as i32;
    w.iter().zip(x).map(|(&a, &b)| twice(a) * twice(b)).sum()
}

/// One accumulator update and its flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Update {
    /// The new accumulator, sign-extended from [`ACC_WIDTH`] bits.
    pub acc: i64,
    pub overflow: bool,
    pub inexact: bool,
}

fn wrap(v: i128) -> i64 {
    let shift = 128 - ACC_WIDTH;
    ((v << shift) >> shift) as i64
}

/// `acc + D₄ · 2^(e − 2)` on the accumulator's grid (see the module
/// documentation). `acc` must be a sign-extended [`ACC_WIDTH`]-bit value.
pub fn accumulate(acc: i64, dot_quarters: i32, exponent: i32) -> Update {
    assert_eq!(wrap(i128::from(acc)), acc, "accumulator out of range");
    assert!(dot_quarters.abs() <= 4608 && (-254..=254).contains(&exponent));
    let shift = exponent - 2 - ACC_LSB;
    let magnitude = i128::from(dot_quarters.unsigned_abs());
    let limit = 1i128 << (ACC_WIDTH - 1);
    let (term, inexact, term_overflow) = if shift >= 0 {
        if shift >= ACC_WIDTH as i32 {
            (0, false, magnitude != 0)
        } else {
            let t = magnitude << shift;
            // The term's magnitude must be below 2^(width − 1).
            (t & (limit - 1), false, t >= limit)
        }
    } else if shift <= -13 {
        // A 13-bit magnitude shifted right by 13 or more is zero.
        (0, magnitude != 0, false)
    } else {
        let down = -shift;
        (magnitude >> down, magnitude & ((1 << down) - 1) != 0, false)
    };
    let signed = if dot_quarters < 0 { -term } else { term };
    let sum = i128::from(acc) + signed;
    Update {
        acc: wrap(sum),
        overflow: term_overflow || sum >= limit || sum < -limit,
        inexact,
    }
}

/// The value of an accumulator.
pub fn accumulator_value(acc: i64) -> f64 {
    acc as f64 * f64::from_bits(((ACC_LSB + 1023) as u64) << 52)
}

fn hex_block(patterns: &[u8]) -> String {
    // Element 31 first, element 0 last: the unit's bus is {e31, …, e0}.
    patterns.iter().rev().map(|p| format!("{p:x}")).collect()
}

/// The unit's test vectors, one per line:
///
/// `<w> <x> <w_scale> <x_scale> <acc_in> <dot_quarters> <exponent> <nan> <acc_out> <overflow> <inexact>`
///
/// `w` and `x` are 32 hex digits (element 31 first); scales are two hex
/// digits; accumulators are 12 hex digits (48-bit two's complement);
/// `dot_quarters` and `exponent` are signed decimals. With a NaN scale the
/// exponent and the accumulator outputs are not compared (written as 0 and
/// the input accumulator).
///
/// The corpus: every pair of element patterns in every one of the 32
/// positions with zeros elsewhere (8,192 lines); blocks converted from
/// binary32 values by [`MxBlock::new`] at several magnitudes; uniformly
/// random patterns and scales; and directed extremes (all ±6, alternating
/// signs, shifts at both ends of the accumulator, NaN scales, including
/// NaN beside a scale small enough that the term would otherwise land
/// inside the accumulator).
pub fn vectors() -> String {
    let mut rng = SplitMix64::new(0x000c_d07b_0001);
    let mut out = String::new();
    let mask = (1i64 << ACC_WIDTH) - 1;
    let mut emit = |w: &[u8], x: &[u8], ws: u8, xs: u8, acc: i64| {
        let dq = block_dot_quarters(w, x);
        let nan = ws == 0xff || xs == 0xff;
        let (exponent, update) = if nan {
            (
                0,
                Update {
                    acc,
                    overflow: false,
                    inexact: false,
                },
            )
        } else {
            let e = i32::from(ws) + i32::from(xs) - 254;
            (e, accumulate(acc, dq, e))
        };
        out.push_str(&format!(
            "{} {} {ws:02x} {xs:02x} {:012x} {dq} {exponent} {} {:012x} {} {}\n",
            hex_block(w),
            hex_block(x),
            acc & mask,
            u8::from(nan),
            update.acc & mask,
            u8::from(update.overflow),
            u8::from(update.inexact)
        ));
    };
    let random_acc = |rng: &mut SplitMix64| -> i64 {
        let bits = rng.below(u64::from(ACC_WIDTH)) as u32 + 1;
        wrap(i128::from(rng.next_u64() as i64 >> (64 - bits)))
    };
    // Scales around the accumulator's window: e − 2 − ACC_LSB from −20 to 50.
    let window_scale = |rng: &mut SplitMix64| -> (u8, u8) {
        let e = rng.below(71) as i32 - 20 + 2 + ACC_LSB;
        let ws = (127 + e / 2).clamp(0, 254);
        ((ws) as u8, (127 + e - (ws - 127)).clamp(0, 254) as u8)
    };
    // 1. Every pair of patterns in every position.
    for slot in 0..BLOCK {
        for a in 0..16u8 {
            for b in 0..16u8 {
                let (mut w, mut x) = ([0u8; BLOCK], [0u8; BLOCK]);
                w[slot] = a;
                x[slot] = b;
                emit(&w, &x, 127, 127, 0);
            }
        }
    }
    // 2. Blocks converted from binary32 values by the runtime's MXFP4.
    for i in 0..6000 {
        let scale = f64::from_bits(((1023 + rng.below(25) as i64 - 12) as u64) << 52);
        let block = |rng: &mut SplitMix64| {
            let values: Vec<f32> = (0..BLOCK).map(|_| (rng.next_normalish() * scale) as f32).collect();
            MxBlock::new(&values)
        };
        let (w, x) = (block(&mut rng), block(&mut rng));
        let acc = if i % 3 == 0 { 0 } else { random_acc(&mut rng) };
        emit(&w.elems, &x.elems, w.scale, x.scale, acc);
    }
    // 3. Uniformly random patterns, scales and accumulators.
    for i in 0..6000 {
        let w: Vec<u8> = (0..BLOCK).map(|_| rng.below(16) as u8).collect();
        let x: Vec<u8> = (0..BLOCK).map(|_| rng.below(16) as u8).collect();
        let (ws, xs) = if i % 4 == 0 {
            (rng.below(256) as u8, rng.below(256) as u8)
        } else {
            window_scale(&mut rng)
        };
        emit(&w, &x, ws, xs, random_acc(&mut rng));
    }
    // 4. Directed extremes.
    let all = |p: u8| [p; BLOCK];
    let alternating: Vec<u8> = (0..BLOCK).map(|i| if i % 2 == 0 { 7 } else { 15 }).collect();
    let top = (1i64 << (ACC_WIDTH - 1)) - 1;
    for (w, x) in [
        (all(7).to_vec(), all(7).to_vec()),
        (all(7).to_vec(), all(15).to_vec()),
        (all(15).to_vec(), all(15).to_vec()),
        (alternating.clone(), all(7).to_vec()),
        (alternating.clone(), alternating.clone()),
        (all(0).to_vec(), all(8).to_vec()),
        (all(1).to_vec(), all(1).to_vec()),
    ] {
        for e in [
            -254i32, -60, -40, -30, -23, -22, -21, -10, 0, 9, 10, 11, 12, 20, 30, 60, 254,
        ] {
            let ws = (127 + e / 2).clamp(0, 254);
            let xs = (127 + e - (ws - 127)).clamp(0, 254);
            for acc in [0, 1, -1, top, -top - 1, top / 3] {
                emit(&w, &x, ws as u8, xs as u8, acc);
            }
        }
        emit(&w, &x, 0xff, 127, 5);
        emit(&w, &x, 127, 0xff, -5);
        emit(&w, &x, 0xff, 0xff, 0);
        // A NaN scale beside a small one: without the NaN the term would
        // land inside the accumulator, so a unit that fails to hold the
        // accumulator on NaN is visible.
        for other in [0u8, 1, 5, 10, 20] {
            emit(&w, &x, 0xff, other, 5);
            emit(&w, &x, other, 0xff, -5);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulate_hand_cases() {
        // D₄ = 4 (a dot product of 1) at e = 0 is 1.0 = 2^24 grid units.
        assert_eq!(
            accumulate(0, 4, 0),
            Update {
                acc: 1 << 24,
                overflow: false,
                inexact: false
            }
        );
        // The smallest term on the grid: D₄ = 1 at e − 2 = ACC_LSB.
        assert_eq!(accumulate(10, -1, ACC_LSB + 2).acc, 9);
        // One bit below the grid: dropped toward zero, inexact.
        let u = accumulate(10, -3, ACC_LSB + 1);
        assert_eq!((u.acc, u.inexact, u.overflow), (9, true, false));
        let u = accumulate(10, 1, ACC_LSB + 1);
        assert_eq!((u.acc, u.inexact), (10, true));
        // Far below the grid.
        assert_eq!(
            accumulate(7, 4608, -200),
            Update {
                acc: 7,
                overflow: false,
                inexact: true
            }
        );
        // Overflow of the sum, and of the term alone.
        let top = (1i64 << (ACC_WIDTH - 1)) - 1;
        assert!(accumulate(top, 1, ACC_LSB + 2).overflow);
        assert!(!accumulate(top - 1, 1, ACC_LSB + 2).overflow);
        assert!(accumulate(0, 1, 200).overflow);
        assert!(!accumulate(-5, 0, 200).overflow);
        assert_eq!(accumulator_value(1 << 24), 1.0);
    }
}
