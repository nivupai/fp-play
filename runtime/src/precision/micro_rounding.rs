//! R7d: rounding modes for the FP4 element conversion, and their bias
//! (results/r7-rounding.*).
//!
//! [`Rounding`] (in [`super::micro`]) adds round toward zero and seeded
//! stochastic rounding beside the formats' round to nearest even. Only the
//! element conversion has modes; block and tensor scales are computed as
//! before. This module holds the checks against the independent Python
//! vectors, a frequency check of the stochastic mode, and the recorded
//! experiment: every weight matrix of the random and the trained model
//! stored in MXFP4 and NVFP4 under each mode.
//!
//! What is measured, in binary64, over all weights w with stored value d:
//!
//! * relative RMS error `sqrt(Σ (d − w)² ÷ Σ w²)`;
//! * signed bias `Σ (d − w) ÷ Σ |w|`;
//! * magnitude bias `Σ (|d| − |w|) ÷ Σ |w|` (negative: values shrink);
//! * for the stochastic mode, the relative RMS error of the **mean** of
//!   1, 4 and 16 independent draws, over all weights and over the weights
//!   that are not saturated (`|w| ≤ 6 ×` their scale). An unbiased rounding
//!   has an error of the mean that falls as 1 ÷ sqrt(draws); a saturated
//!   element is stored as 6 scales in every draw, so its error does not
//!   average away.

use super::micro::{decode_e2m1, decode_ue8m0, encode_e2m1, split_e2m1, Micro, MxBlock, NvTensor, Rounding, Split};
use super::micro_experiment::matrices;
use super::model::{MasterMatrix, MasterWeights};
use super::narrow::{self, Narrow};
use crate::json::Json;
use crate::rng::SplitMix64;

/// Compare with the Python vectors (`tests/vectors/micro-rounding.txt`):
/// `rz`, `rzmx`, `rznv` (toward zero: element, MXFP4 block, NVFP4 tensor)
/// and `sr` (the stochastic neighbours and probability). Returns the
/// records checked as (rz, rzmx, rznv, sr).
pub fn rounding_vector_check(
    text: &str,
    toward_zero: impl Fn(f32, f32) -> f64,
    mx: impl Fn(&[f32]) -> MxBlock,
    nv: impl Fn(&[f32]) -> NvTensor,
    split: impl Fn(f32, f32) -> Split,
) -> Result<(usize, usize, usize, usize), String> {
    let hex32 = |t: &str| {
        u32::from_str_radix(t, 16)
            .map(f32::from_bits)
            .map_err(|e| format!("{t}: {e}"))
    };
    let pats = |t: &str| -> Result<Vec<u8>, String> {
        t.chars()
            .map(|c| c.to_digit(16).map(|d| d as u8).ok_or(format!("bad pattern {c}")))
            .collect()
    };
    let byte = |t: &str| u8::from_str_radix(t, 16).map_err(|e| format!("{t}: {e}"));
    let mut counts = (0, 0, 0, 0);
    for line in text.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        let bad = |what: String| format!("`{}`: {what}", &line[..line.len().min(80)]);
        match f.first().copied() {
            Some("rz") => {
                let got = encode_e2m1(toward_zero(hex32(f[1])?, hex32(f[2])?));
                if vec![got] != pats(f[3])? {
                    return Err(bad(format!("got pattern {got:x}")));
                }
                counts.0 += 1;
            }
            Some("rzmx") => {
                let k: usize = f[1].parse().map_err(|_| bad("bad count".into()))?;
                let x = f[2..2 + k].iter().map(|s| hex32(s)).collect::<Result<Vec<_>, _>>()?;
                let block = mx(&x);
                if block.scale != byte(f[2 + k])? || block.elems != pats(f[3 + k])? {
                    return Err(bad(format!("got {block:x?}")));
                }
                counts.1 += 1;
            }
            Some("rznv") => {
                let n: usize = f[1].parse().map_err(|_| bad("bad count".into()))?;
                let x = f[2..2 + n].iter().map(|s| hex32(s)).collect::<Result<Vec<_>, _>>()?;
                let t = nv(&x);
                let global = hex32(f[2 + n])?;
                let blocks: usize = f[3 + n].parse().map_err(|_| bad("bad block count".into()))?;
                let same_global = t.global.to_bits() == global.to_bits() || (t.global.is_nan() && global.is_nan());
                if !same_global || t.blocks.len() != blocks {
                    return Err(bad(format!("got global {:08x}", t.global.to_bits())));
                }
                for (i, block) in t.blocks.iter().enumerate() {
                    if block.scale != byte(f[4 + n + 2 * i])? || block.elems != pats(f[5 + n + 2 * i])? {
                        return Err(bad(format!("block {i}: got {block:x?}")));
                    }
                }
                counts.2 += 1;
            }
            Some("sr") => {
                let s = split(hex32(f[1])?, hex32(f[2])?);
                let (lo, hi) = (pats(f[3])?[0], pats(f[4])?[0]);
                let num: u128 = f[5].parse().map_err(|_| bad("bad numerator".into()))?;
                let den: u128 = f[6].parse().map_err(|_| bad("bad denominator".into()))?;
                // Equal fractions by cross-multiplication: the reference is in
                // lowest terms (its terms are below 2⁶⁴ for these vectors).
                let same = s.lo == decode_e2m1(lo)
                    && s.hi == decode_e2m1(hi)
                    && s.up_num.checked_mul(den) == num.checked_mul(s.up_den)
                    && s.up_num.checked_mul(den).is_some();
                if !same {
                    return Err(bad(format!("got {s:?}")));
                }
                counts.3 += 1;
            }
            _ => {}
        }
    }
    Ok(counts)
}

/// Frequency check of a stochastic element quantizer: for a fixed list of
/// quotients, `draws` seeded draws must return only the two neighbours and
/// reach the upper one within five standard deviations of its exact
/// probability. `quantizer` is `quantize_e2m1_mode(w, s, Stochastic, rng)`
/// (or a planted variant). Returns the quotients checked.
pub fn frequency_check(draws: usize, quantizer: impl Fn(f32, f32, &mut SplitMix64) -> f64) -> Result<usize, String> {
    let cases: [(f32, f32); 8] = [
        (0.3, 1.0),
        (-1.1, 1.0),
        (1.9, 1.0),
        (2.25, 1.0),
        (-3.7, 1.0),
        (5.9, 1.0),
        (0.017, 0.25),
        (4.5, 1.0),
    ];
    for (i, &(w, s)) in cases.iter().enumerate() {
        let split = split_e2m1(w, s);
        let p = split.up_num as f64 / split.up_den as f64;
        let mut rng = SplitMix64::new(0x7d00 + i as u64);
        let mut ups = 0usize;
        for _ in 0..draws {
            let v = quantizer(w, s, &mut rng).abs();
            if v == split.hi {
                ups += 1;
            } else if v != split.lo {
                return Err(format!("{w} / {s}: {v} is neither {} nor {}", split.lo, split.hi));
            }
        }
        let sigma = (p * (1.0 - p) / draws as f64).sqrt();
        let got = ups as f64 / draws as f64;
        if (got - p).abs() > 5.0 * sigma {
            return Err(format!(
                "{w} / {s}: went up {got:.5} of the time, expected {p:.5} ± {sigma:.5}"
            ));
        }
    }
    Ok(cases.len())
}

#[derive(Clone, Debug)]
pub struct RoundingConfig {
    pub seed: u64,
    /// Numbers of stochastic draws whose mean is measured (increasing).
    pub draws: Vec<usize>,
}

impl Default for RoundingConfig {
    fn default() -> Self {
        RoundingConfig {
            seed: 0x0007_d000_0001,
            draws: vec![1, 4, 16],
        }
    }
}

/// Error sums of one rounding mode.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ModeTally {
    pub sum_sq_error: f64,
    /// Σ (d − w).
    pub sum_error: f64,
    /// Σ (|d| − |w|).
    pub sum_magnitude_error: f64,
}

/// The mean of several stochastic draws against the originals.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MeanTally {
    pub draws: usize,
    pub sum_sq_error: f64,
    pub sum_sq_error_unsaturated: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FormatRow {
    pub format: Micro,
    pub elements: usize,
    pub sum_sq: f64,
    pub sum_abs: f64,
    /// Weights above 6 times their scale: stored as 6 scales in every mode.
    pub saturated: usize,
    pub sum_sq_unsaturated: f64,
    /// One tally per [`Rounding::ALL`] entry (stochastic: the first draw).
    pub modes: Vec<ModeTally>,
    pub means: Vec<MeanTally>,
}

impl FormatRow {
    pub fn relative_rms(&self, mode: Rounding) -> f64 {
        (self.modes[mode as usize].sum_sq_error / self.sum_sq).sqrt()
    }

    pub fn signed_bias(&self, mode: Rounding) -> f64 {
        self.modes[mode as usize].sum_error / self.sum_abs
    }

    pub fn magnitude_bias(&self, mode: Rounding) -> f64 {
        self.modes[mode as usize].sum_magnitude_error / self.sum_abs
    }

    pub fn mean_rms(&self, i: usize) -> f64 {
        (self.means[i].sum_sq_error / self.sum_sq).sqrt()
    }

    pub fn mean_rms_unsaturated(&self, i: usize) -> f64 {
        (self.means[i].sum_sq_error_unsaturated / self.sum_sq_unsaturated).sqrt()
    }
}

#[derive(Clone, Debug)]
pub struct ModelRows {
    pub model: &'static str,
    pub formats: Vec<FormatRow>,
}

#[derive(Clone, Debug)]
pub struct RoundingResult {
    pub config: RoundingConfig,
    pub models: Vec<ModelRows>,
}

/// A matrix stored under `mode` (R7b's layout) and decoded to binary32.
pub fn store_matrix(f: Micro, m: &MasterMatrix, mode: Rounding, rng: &mut SplitMix64) -> Vec<f32> {
    match f {
        Micro::Mxfp4 => {
            m.w.chunks(m.cols)
                .flat_map(|row| super::micro::store_mode(f, row, mode, rng))
                .collect()
        }
        Micro::Nvfp4 => super::micro::store_mode(f, &m.w, mode, rng),
    }
}

/// 6 times each element's scale (the largest magnitude its block can store).
fn limits(f: Micro, m: &MasterMatrix) -> Vec<f64> {
    match f {
        Micro::Mxfp4 => {
            m.w.chunks(m.cols)
                .flat_map(|row| row.chunks(f.block()))
                .flat_map(|c| {
                    let scale = decode_ue8m0(MxBlock::new(c).scale);
                    std::iter::repeat(6.0 * scale).take(c.len())
                })
                .collect()
        }
        Micro::Nvfp4 => {
            assert_eq!(m.cols % f.block(), 0);
            let t = NvTensor::new(&m.w);
            let g = f64::from(t.global);
            t.blocks
                .iter()
                .flat_map(|b| {
                    // 6 · b has at most 6 significant bits: the product with g is exact.
                    let limit = 6.0 * narrow::decode(Narrow::E4M3, b.scale) * g;
                    std::iter::repeat(limit).take(b.elems.len())
                })
                .collect()
        }
    }
}

fn format_row(config: &RoundingConfig, model: usize, f: Micro, w: &MasterWeights) -> FormatRow {
    let mut row = FormatRow {
        format: f,
        elements: 0,
        sum_sq: 0.0,
        sum_abs: 0.0,
        saturated: 0,
        sum_sq_unsaturated: 0.0,
        modes: vec![ModeTally::default(); Rounding::ALL.len()],
        means: config
            .draws
            .iter()
            .map(|&draws| MeanTally {
                draws,
                ..MeanTally::default()
            })
            .collect(),
    };
    let most = *config.draws.last().expect("draw counts");
    for (index, (_, m)) in matrices(w).into_iter().enumerate() {
        let limit = limits(f, m);
        let saturated: Vec<bool> = m.w.iter().zip(&limit).map(|(&x, &l)| f64::from(x).abs() > l).collect();
        for (&x, &sat) in m.w.iter().zip(&saturated) {
            let x = f64::from(x);
            row.elements += 1;
            row.sum_sq += x * x;
            row.sum_abs += x.abs();
            row.saturated += usize::from(sat);
            if !sat {
                row.sum_sq_unsaturated += x * x;
            }
        }
        let mut tally = |mode: Rounding, stored: &[f32]| {
            let t = &mut row.modes[mode as usize];
            for (&x, &d) in m.w.iter().zip(stored) {
                let (x, d) = (f64::from(x), f64::from(d));
                t.sum_sq_error += (d - x) * (d - x);
                t.sum_error += d - x;
                t.sum_magnitude_error += d.abs() - x.abs();
            }
        };
        let mut unused = SplitMix64::new(0);
        tally(
            Rounding::NearestEven,
            &store_matrix(f, m, Rounding::NearestEven, &mut unused),
        );
        tally(
            Rounding::TowardZero,
            &store_matrix(f, m, Rounding::TowardZero, &mut unused),
        );
        let mut sum = vec![0.0f64; m.w.len()];
        for draw in 0..most {
            let seed = config.seed ^ ((model as u64) << 48) ^ ((index as u64) << 32) ^ ((f as u64) << 24) ^ draw as u64;
            let stored = store_matrix(f, m, Rounding::Stochastic, &mut SplitMix64::new(seed));
            if draw == 0 {
                tally(Rounding::Stochastic, &stored);
            }
            for (s, &d) in sum.iter_mut().zip(&stored) {
                *s += f64::from(d);
            }
            if let Some(mean) = row.means.iter_mut().find(|t| t.draws == draw + 1) {
                for ((&x, &s), &sat) in m.w.iter().zip(&sum).zip(&saturated) {
                    let e = s / (draw + 1) as f64 - f64::from(x);
                    mean.sum_sq_error += e * e;
                    if !sat {
                        mean.sum_sq_error_unsaturated += e * e;
                    }
                }
            }
        }
    }
    row
}

pub fn run(config: &RoundingConfig, random: &MasterWeights, trained: &MasterWeights) -> RoundingResult {
    assert!(config.draws.windows(2).all(|w| w[0] < w[1]) && config.draws[0] >= 1);
    RoundingResult {
        config: config.clone(),
        models: [("random", random), ("trained", trained)]
            .into_iter()
            .enumerate()
            .map(|(i, (model, w))| ModelRows {
                model,
                formats: Micro::ALL.iter().map(|&f| format_row(config, i, f, w)).collect(),
            })
            .collect(),
    }
}

pub fn to_json(r: &RoundingResult, command: &str) -> Json {
    Json::obj(vec![
        ("command", Json::str(command)),
        ("seed", Json::str(format!("{:#x}", r.config.seed))),
        (
            "models",
            Json::Arr(
                r.models
                    .iter()
                    .map(|m| {
                        Json::obj(vec![
                            ("model", Json::str(m.model)),
                            (
                                "formats",
                                Json::Arr(
                                    m.formats
                                        .iter()
                                        .map(|f| {
                                            Json::obj(vec![
                                                ("format", Json::str(f.format.name())),
                                                ("elements", Json::uint(f.elements)),
                                                ("saturated", Json::uint(f.saturated)),
                                                (
                                                    "modes",
                                                    Json::Arr(
                                                        Rounding::ALL
                                                            .iter()
                                                            .map(|&mode| {
                                                                Json::obj(vec![
                                                                    ("rounding", Json::str(mode.name())),
                                                                    (
                                                                        "relative_rms_error",
                                                                        Json::Num(f.relative_rms(mode)),
                                                                    ),
                                                                    ("signed_bias", Json::Num(f.signed_bias(mode))),
                                                                    (
                                                                        "magnitude_bias",
                                                                        Json::Num(f.magnitude_bias(mode)),
                                                                    ),
                                                                ])
                                                            })
                                                            .collect(),
                                                    ),
                                                ),
                                                (
                                                    "stochastic_mean",
                                                    Json::Arr(
                                                        (0..f.means.len())
                                                            .map(|i| {
                                                                Json::obj(vec![
                                                                    ("draws", Json::uint(f.means[i].draws)),
                                                                    ("relative_rms_error", Json::Num(f.mean_rms(i))),
                                                                    (
                                                                        "relative_rms_error_unsaturated",
                                                                        Json::Num(f.mean_rms_unsaturated(i)),
                                                                    ),
                                                                ])
                                                            })
                                                            .collect(),
                                                    ),
                                                ),
                                            ])
                                        })
                                        .collect(),
                                ),
                            ),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
}

fn signed(x: f64) -> String {
    format!("{x:+.5}")
}

pub fn to_markdown(r: &RoundingResult, command: &str) -> String {
    let mut md = String::new();
    md.push_str("# R7d: rounding modes for the 4-bit element conversion\n\n");
    md.push_str(&format!(
        "Generated by `{command}`. Every number below comes from that run.\n\n"
    ));
    md.push_str("## Setup\n\n");
    md.push_str("- Every weight matrix of R4's random model and of the trained copy-task model is stored in `mxfp4` and `nvfp4` with R7b's layout. Block and tensor scales are computed as in R7a in every mode; only the element conversion changes.\n");
    md.push_str("- `nearest-even`: the formats' rule. `toward-zero`: the magnitude of the exact quotient is truncated. `stochastic`: between the neighbouring values lo ≤ q ≤ hi the result is hi with probability exactly (q − lo) ÷ (hi − lo), from a seeded SplitMix64; a value above 6 scales is stored as 6 scales.\n");
    md.push_str("- Relative RMS error: sqrt(Σ (d − w)² ÷ Σ w²). Signed bias: Σ (d − w) ÷ Σ |w|. Magnitude bias: Σ (|d| − |w|) ÷ Σ |w|; negative means the stored values are smaller in magnitude. All sums in binary64.\n");
    md.push_str("- Saturated: |w| above 6 times its scale, so every mode stores 6 scales.\n\n");

    for (i, m) in r.models.iter().enumerate() {
        md.push_str(&format!(
            "## {}. One conversion, {} weights\n\n| Format | Rounding | Relative RMS error | Signed bias | Magnitude bias |\n|---|---|---:|---:|---:|\n",
            i + 1,
            m.model
        ));
        for f in &m.formats {
            for mode in Rounding::ALL {
                md.push_str(&format!(
                    "| {} | {} | {:.5} | {} | {} |\n",
                    f.format.name(),
                    mode.name(),
                    f.relative_rms(mode),
                    signed(f.signed_bias(mode)),
                    signed(f.magnitude_bias(mode))
                ));
            }
        }
        md.push('\n');
        for f in &m.formats {
            md.push_str(&format!(
                "- `{}`: toward zero shrinks the weights by {:.2}% of their total magnitude (nearest even: {:.2}%, stochastic: {:.2}%); its relative RMS error is {:.2}× nearest even's and the stochastic mode's is {:.2}×. Saturated weights: {} of {}.\n",
                f.format.name(),
                -100.0 * f.magnitude_bias(Rounding::TowardZero),
                -100.0 * f.magnitude_bias(Rounding::NearestEven),
                -100.0 * f.magnitude_bias(Rounding::Stochastic),
                f.relative_rms(Rounding::TowardZero) / f.relative_rms(Rounding::NearestEven),
                f.relative_rms(Rounding::Stochastic) / f.relative_rms(Rounding::NearestEven),
                f.saturated,
                f.elements
            ));
        }
        md.push('\n');
    }

    md.push_str(&format!(
        "## {}. The mean of several stochastic draws\n\nRelative RMS error of the mean of n independent stochastic conversions, over all weights and over the unsaturated ones. Nearest even is the same in every draw, so its row is its single-conversion error.\n\n| Model | Format | Nearest even |",
        r.models.len() + 1
    ));
    let draws = &r.config.draws;
    for d in draws {
        md.push_str(&format!(" n = {d} |"));
    }
    for d in draws {
        md.push_str(&format!(" n = {d}, unsaturated |"));
    }
    md.push_str("\n|---|---|---:|");
    md.push_str(&"---:|".repeat(2 * draws.len()));
    md.push('\n');
    for m in &r.models {
        for f in &m.formats {
            md.push_str(&format!(
                "| {} | {} | {:.5} |",
                m.model,
                f.format.name(),
                f.relative_rms(Rounding::NearestEven)
            ));
            for i in 0..draws.len() {
                md.push_str(&format!(" {:.5} |", f.mean_rms(i)));
            }
            for i in 0..draws.len() {
                md.push_str(&format!(" {:.5} |", f.mean_rms_unsaturated(i)));
            }
            md.push('\n');
        }
    }
    md.push('\n');
    let last = draws.len() - 1;
    for m in &r.models {
        for f in &m.formats {
            md.push_str(&format!(
                "- {} weights, `{}`: from 1 to {} draws the error of the mean falls by {:.2}× over the unsaturated weights (1 ÷ sqrt({}) would be {:.2}×) and by {:.2}× over all weights.\n",
                m.model,
                f.format.name(),
                draws[last],
                f.mean_rms_unsaturated(0) / f.mean_rms_unsaturated(last),
                draws[last] / draws[0],
                ((draws[last] / draws[0]) as f64).sqrt(),
                f.mean_rms(0) / f.mean_rms(last)
            ));
        }
    }
    md.push_str("\n## What this does and does not show\n\n");
    md.push_str("- It measures the stored weights only. A single stochastic conversion has a larger error than nearest even; its advantage is the absence of bias, which matters when many rounded quantities are summed or when rounding is repeated (training). No model is run here and no training is done.\n");
    md.push_str("- The stochastic mode is exact about its probability, with one exception: a quotient below 2⁻⁷⁸ of the smallest quantum is stored as zero without a draw.\n");
    md.push_str("- Saturation is part of both formats and is not removed by any rounding mode.\n");
    md
}
