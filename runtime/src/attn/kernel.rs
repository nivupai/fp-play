//! Softmax-weighted sums in an accumulator format.
//!
//! Inputs: `n` scores (binary32) and `n` value vectors of `d` binary32
//! values (row-major). Every operation below is rounded once to the
//! accumulator format F (round to nearest, ties to even); `exp` is the
//! crate's binary64 [`exp`] rounded once to F, and 0 for arguments below
//! −700. Scores are first rounded to F.
//!
//! **Two-pass**
//!
//! 1. `m = max_j s_j`
//! 2. `e_j = exp(s_j − m)`, `Z = e_0 + e_1 + …` (in order from +0)
//! 3. `p_j = e_j ÷ Z`
//! 4. `o_i = Σ_j p_j · v_ji` as a fused chain in F (exact product, one
//!    rounding per term)
//!
//! **Online**, tile size T (keys are processed T at a time)
//!
//! * state: running maximum `m`, `Z`, and `a_i` (all zero, `m = −∞`)
//! * per tile: `m' = max(m, tile maximum)`; if `m' > m` and the state is
//!   not empty, `r = exp(m − m')`, `Z ← Z · r`, `a_i ← a_i · r`; then for
//!   each key of the tile `e = exp(s_j − m')`, `Z ← Z + e`,
//!   `a_i ← a_i + e · v_ji` (fused)
//! * result: `o_i = a_i ÷ Z`
//!
//! The two forms are equal in exact arithmetic. In F they differ in where
//! roundings happen: the online form never forms the probabilities, and it
//! rounds the whole state again at every rescale.
//!
//! [`reference`] is the two-pass form in binary64 (a measurement
//! reference, accurate to a few binary64 ulps, not exact).

use crate::decoder::mathf::exp;
use crate::format::Format;
use crate::precision::mac::{mac, round_value};

/// Which form computes the weighted sum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Form {
    TwoPass,
    Online { tile: usize },
}

impl Form {
    pub fn name(self) -> String {
        match self {
            Form::TwoPass => "two-pass".into(),
            Form::Online { tile } => format!("online (tiles of {tile})"),
        }
    }
}

/// What happened inside a kernel run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Diagnostics {
    /// Additions to Z of a non-zero term that left Z unchanged.
    pub absorbed: usize,
    /// Online form: times the state was rescaled.
    pub rescales: usize,
}

/// Options that the planted bugs flip (`planted-bugs` builds only).
#[derive(Clone, Copy, Default)]
struct Options {
    /// Online: the rescale skips the weighted sums.
    rescale_denominator_only: bool,
    /// Two-pass: Z is accumulated in FP32 and rounded to F once.
    wide_denominator: bool,
}

fn add(f: Format, a: f64, b: f64) -> f64 {
    mac(f, a, 1.0, b)
}

fn mul(f: Format, a: f64, b: f64) -> f64 {
    mac(f, 0.0, a, b)
}

/// `a ÷ b` rounded once to F. Both are values of F (at most 24 significant
/// bits), so rounding the binary64 quotient again cannot change the result
/// (53 ≥ 2 · 24 + 2).
fn div(f: Format, a: f64, b: f64) -> f64 {
    round_value(f, a / b, 0.0)
}

/// `exp(x)` rounded once to F; 0 below −700.
fn exp_in(f: Format, x: f64) -> f64 {
    if x < -700.0 {
        0.0
    } else {
        round_value(f, exp(x), 0.0)
    }
}

fn check(f: Format, scores: &[f32], values: &[f32], d: usize) {
    assert!(matches!(f, Format::Fp32 | Format::Bf16), "accumulators: FP32 or BF16");
    assert!(!scores.is_empty() && d > 0 && values.len() == scores.len() * d);
    assert!(scores.iter().all(|s| s.is_finite()), "scores must be finite");
    assert!(values.iter().all(|v| v.is_finite()), "values must be finite");
}

fn run(f: Format, form: Form, scores: &[f32], values: &[f32], d: usize, o: Options) -> (Vec<f64>, Diagnostics) {
    check(f, scores, values, d);
    let s: Vec<f64> = scores.iter().map(|&x| round_value(f, f64::from(x), 0.0)).collect();
    let mut diag = Diagnostics::default();
    match form {
        Form::TwoPass => {
            let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = s.iter().map(|&x| exp_in(f, add(f, x, -m))).collect();
            let sum_format = if o.wide_denominator { Format::Fp32 } else { f };
            let mut z = 0.0;
            for &term in &e {
                let next = add(sum_format, z, term);
                diag.absorbed += usize::from(term != 0.0 && next == z);
                z = next;
            }
            let z = round_value(f, z, 0.0);
            let p: Vec<f64> = e.iter().map(|&x| div(f, x, z)).collect();
            let out = (0..d)
                .map(|i| {
                    let mut acc = 0.0;
                    for (j, &pj) in p.iter().enumerate() {
                        acc = mac(f, acc, pj, f64::from(values[j * d + i]));
                    }
                    acc
                })
                .collect();
            (out, diag)
        }
        Form::Online { tile } => {
            assert!(tile > 0);
            let mut m = f64::NEG_INFINITY;
            let mut z = 0.0;
            let mut acc = vec![0.0f64; d];
            for (t, part) in s.chunks(tile).enumerate() {
                let top = part.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if top > m {
                    if m != f64::NEG_INFINITY {
                        let r = exp_in(f, add(f, m, -top));
                        z = mul(f, z, r);
                        if !o.rescale_denominator_only {
                            for a in acc.iter_mut() {
                                *a = mul(f, *a, r);
                            }
                        }
                        diag.rescales += 1;
                    }
                    m = top;
                }
                for (k, &x) in part.iter().enumerate() {
                    let j = t * tile + k;
                    let e = exp_in(f, add(f, x, -m));
                    let next = add(f, z, e);
                    diag.absorbed += usize::from(e != 0.0 && next == z);
                    z = next;
                    for (i, a) in acc.iter_mut().enumerate() {
                        *a = mac(f, *a, e, f64::from(values[j * d + i]));
                    }
                }
            }
            (acc.into_iter().map(|a| div(f, a, z)).collect(), diag)
        }
    }
}

/// The weighted sum in format `f` (each output is a value of `f`, held in
/// a binary64) and what happened on the way.
pub fn weighted_sum(f: Format, form: Form, scores: &[f32], values: &[f32], d: usize) -> (Vec<f64>, Diagnostics) {
    run(f, form, scores, values, d, Options::default())
}

/// The two-pass form in binary64, and the index of the largest score (the
/// first on a tie).
pub fn reference(scores: &[f32], values: &[f32], d: usize) -> (Vec<f64>, usize) {
    check(Format::Fp32, scores, values, d);
    let mut top = 0;
    for (j, &s) in scores.iter().enumerate() {
        if s > scores[top] {
            top = j;
        }
    }
    let m = f64::from(scores[top]);
    let e: Vec<f64> = scores.iter().map(|&s| exp((f64::from(s) - m).max(-700.0))).collect();
    let mut z = 0.0;
    for &x in &e {
        z += x;
    }
    let out = (0..d)
        .map(|i| {
            let mut acc = 0.0;
            for (j, &x) in e.iter().enumerate() {
                acc += x * f64::from(values[j * d + i]);
            }
            acc / z
        })
        .collect();
    (out, top)
}

/// Deliberate bugs for the planted-bug tests (`planted-bugs` builds only).
#[cfg(feature = "planted-bugs")]
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelMutation {
    /// The online rescale multiplies Z but not the weighted sums.
    RescaleDenominatorOnly,
    /// The two-pass denominator is accumulated in FP32 whatever the format.
    WideDenominator,
}

#[cfg(feature = "planted-bugs")]
#[doc(hidden)]
pub fn weighted_sum_planted(
    f: Format,
    form: Form,
    scores: &[f32],
    values: &[f32],
    d: usize,
    bug: KernelMutation,
) -> Vec<f64> {
    run(
        f,
        form,
        scores,
        values,
        d,
        Options {
            rescale_denominator_only: bug == KernelMutation::RescaleDenominatorOnly,
            wide_denominator: bug == KernelMutation::WideDenominator,
        },
    )
    .0
}

/// Compare with the Python `Fraction` reference
/// (`tests/vectors/attention.txt`, `scripts/gen_attention_vectors.py`):
/// records `<two|online> <fp32|bf16> <tile> <n> <d> <scores>… <values>…
/// <outputs>…` with binary32 patterns in hex (`tile` is 0 for the two-pass
/// form). `kernel` is `|f, form, s, v, d| weighted_sum(f, form, s, v, d).0`
/// (or a planted variant). Returns the records checked as (two-pass, online).
pub fn vector_check(
    text: &str,
    kernel: impl Fn(Format, Form, &[f32], &[f32], usize) -> Vec<f64>,
) -> Result<(usize, usize), String> {
    let mut counts = (0, 0);
    for line in text.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        let two = match f.first().copied() {
            Some("two") => true,
            Some("online") => false,
            _ => continue,
        };
        let format = match f[1] {
            "fp32" => Format::Fp32,
            "bf16" => Format::Bf16,
            other => return Err(format!("unknown format {other}")),
        };
        let int = |s: &str| s.parse::<usize>().map_err(|_| format!("bad count `{s}`"));
        let (tile, n, d) = (int(f[2])?, int(f[3])?, int(f[4])?);
        let floats = |from: usize, count: usize| {
            f[from..from + count]
                .iter()
                .map(|s| {
                    u32::from_str_radix(s, 16)
                        .map(f32::from_bits)
                        .map_err(|e| format!("{s}: {e}"))
                })
                .collect::<Result<Vec<_>, _>>()
        };
        let scores = floats(5, n)?;
        let values = floats(5 + n, n * d)?;
        let want = floats(5 + n + n * d, d)?;
        let form = if two { Form::TwoPass } else { Form::Online { tile } };
        let got = kernel(format, form, &scores, &values, d);
        // The reference works in exact rationals and has no signed zero.
        let same = got.iter().zip(&want).all(|(&g, w)| {
            f64::from(g as f32) == g && ((g as f32).to_bits() == w.to_bits() || (g == 0.0 && *w == 0.0))
        });
        if !same {
            return Err(format!("{} {} n = {n}, tile {tile}: outputs differ", f[0], f[1]));
        }
        if two {
            counts.0 += 1;
        } else {
            counts.1 += 1;
        }
    }
    Ok(counts)
}
