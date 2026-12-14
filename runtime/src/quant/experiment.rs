//! The recorded R9 study (results/r9-quantization.*).
//!
//! Two models with the same function:
//!
//! * `trained`: the copy-task model of `results/r4-trained-weights.bin`;
//! * `skewed`: the same model with a few channels of every layer norm's
//!   gain multiplied by a power of two and the matching columns of the
//!   matrices that read that norm divided by it. Multiplying and dividing
//!   by a power of two is exact, so its FP32 logits are bit-identical to
//!   the trained model's; but its activations now have outlier channels
//!   and its weights have small columns, the situation that scale
//!   migration and scale search were designed for. R8 showed the trained
//!   model has no outlier channels of its own.
//!
//! For every weight matrix, each method's effective matrix is compared
//! with the original on held-out activations (`sqrt(Σ ‖(Ŵ − W) x‖² ÷
//! Σ ‖W x‖²)`), and then all matrices are replaced at once and the FP32
//! model's logits are compared with the original's.

use super::linalg::quad_trace;
use super::methods::{output_error, quantize, Calibration, Method};
use crate::decoder::config::DecoderConfig;
use crate::precision::metrics::{compare, Drift};
use crate::precision::micro::Micro;
use crate::precision::model::{MasterMatrix, MasterWeights, PolicyModel, Taps};
use crate::precision::policy::{Level, Policy};
use crate::rng::SplitMix64;
use crate::train::parallel;
use crate::train::rerun::TASK;

#[derive(Clone, Debug)]
pub struct QuantConfig {
    pub model: DecoderConfig,
    pub calibration_seed: u64,
    pub calibration_sequences: usize,
    pub eval_seed: u64,
    pub eval_sequences: usize,
    pub skew_seed: u64,
    /// Channels of each layer norm that the skewed model scales.
    pub skew_channels: usize,
    /// The skew factor is 2 to this power.
    pub skew_log2: i32,
}

impl Default for QuantConfig {
    fn default() -> Self {
        QuantConfig {
            model: DecoderConfig::TRAINED,
            calibration_seed: 0x0009_ca11_0001,
            calibration_sequences: 24,
            eval_seed: 0x0009_e7a1_0001,
            eval_sequences: 16,
            skew_seed: 0x0009_5ce3_0001,
            skew_channels: 8,
            skew_log2: 4,
        }
    }
}

/// The skewed model (see the module documentation).
pub fn skew(w: &MasterWeights, c: &QuantConfig) -> MasterWeights {
    let mut out = w.clone();
    let factor = 2f32.powi(c.skew_log2);
    let mut rng = SplitMix64::new(c.skew_seed);
    let hidden = c.model.hidden;
    let pick = |rng: &mut SplitMix64| {
        let mut chosen: Vec<usize> = Vec::new();
        while chosen.len() < c.skew_channels {
            let j = rng.below(hidden as u64) as usize;
            if !chosen.contains(&j) {
                chosen.push(j);
            }
        }
        chosen
    };
    let divide = |m: &mut MasterMatrix, channels: &[usize]| {
        for r in 0..m.rows {
            for &j in channels {
                m.w[r * m.cols + j] /= factor;
            }
        }
    };
    for layer in &mut out.layers {
        let channels = pick(&mut rng);
        for &j in &channels {
            layer.attn_norm[j] *= factor;
        }
        divide(&mut layer.wq, &channels);
        divide(&mut layer.wk, &channels);
        divide(&mut layer.wv, &channels);
        let channels = pick(&mut rng);
        for &j in &channels {
            layer.mlp_norm[j] *= factor;
        }
        divide(&mut layer.w_gate, &channels);
        divide(&mut layer.w_up, &channels);
    }
    out
}

/// Which recorded input feeds a matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Input {
    Attn(usize),
    Out(usize),
    Mlp(usize),
    Down(usize),
    Head,
}

fn sites(layers: usize) -> Vec<(String, Input)> {
    let mut v = vec![("embedding and head".to_string(), Input::Head)];
    for l in 0..layers {
        for (name, input) in [
            ("Q", Input::Attn(l)),
            ("K", Input::Attn(l)),
            ("V", Input::Attn(l)),
            ("O", Input::Out(l)),
            ("gate", Input::Mlp(l)),
            ("up", Input::Mlp(l)),
            ("down", Input::Down(l)),
        ] {
            v.push((format!("layer {l} {name}"), input));
        }
    }
    v
}

fn matrix_mut(w: &mut MasterWeights, index: usize) -> &mut MasterMatrix {
    if index == 0 {
        return &mut w.embed;
    }
    let layer = &mut w.layers[(index - 1) / 7];
    match (index - 1) % 7 {
        0 => &mut layer.wq,
        1 => &mut layer.wk,
        2 => &mut layer.wv,
        3 => &mut layer.wo,
        4 => &mut layer.w_gate,
        5 => &mut layer.w_up,
        _ => &mut layer.w_down,
    }
}

fn input_of(taps: &Taps, input: Input) -> &[Vec<f32>] {
    match input {
        Input::Attn(l) => &taps.layers[l].attn,
        Input::Out(l) => &taps.layers[l].out,
        Input::Mlp(l) => &taps.layers[l].mlp,
        Input::Down(l) => &taps.layers[l].down,
        Input::Head => &taps.head,
    }
}

/// The model inputs of `count` copy sequences (every token but the last)
/// and their symbols.
fn sequences(seed: u64, count: usize) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let symbols = TASK.batch(seed, 0, count);
    (symbols.iter().map(|s| TASK.example(s).0).collect(), symbols)
}

fn fp32(config: DecoderConfig, w: &MasterWeights) -> PolicyModel {
    PolicyModel::new(config, w, Policy::uniform(config.layers, Level::Fp32))
}

/// Every matrix input of the FP32 model on `inputs`.
fn record(config: DecoderConfig, w: &MasterWeights, inputs: &[Vec<u32>]) -> Taps {
    let mut m = fp32(config, w);
    m.taps = Some(Taps::new(config.layers));
    for tokens in inputs {
        m.teacher_forced(tokens);
    }
    m.taps.take().expect("taps were set")
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cell {
    /// ‖Ŵ − W‖ ÷ ‖W‖ (Frobenius).
    pub weight_error: f64,
    /// sqrt(Σ ‖(Ŵ − W) x‖² ÷ Σ ‖W x‖²) on the held-out activations.
    pub output_error: f64,
    pub search_tenths: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct SiteRow {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    /// `cells[format][method]`, in [`Micro::ALL`] and [`Method::ALL`] order.
    pub cells: Vec<Vec<Cell>>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EndToEnd {
    pub drift: Drift,
    /// Scored positions whose top logit is the correct copy token.
    pub copy_correct: usize,
}

#[derive(Clone, Debug)]
pub struct ModelResult {
    pub model: &'static str,
    /// Largest channel maximum ÷ RMS over the calibration inputs of the
    /// attention and MLP norms' outputs (how skewed the activations are).
    pub activation_peak: f64,
    pub sites: Vec<SiteRow>,
    /// `end_to_end[format][method]`.
    pub end_to_end: Vec<Vec<EndToEnd>>,
    pub reference_copy_correct: usize,
    pub scored: usize,
}

#[derive(Clone, Debug)]
pub struct QuantResult {
    pub config: QuantConfig,
    pub calibration_vectors: usize,
    pub eval_vectors: usize,
    /// The skewed model's FP32 logits equal the trained model's bit for bit.
    pub skew_is_exact: bool,
    pub models: Vec<ModelResult>,
}

fn frobenius(a: &[f32], b: &[f32]) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        num += (x - y) * (x - y);
        den += y * y;
    }
    (num / den).sqrt()
}

fn activation_peak(taps: &Taps) -> f64 {
    let mut peak = 0.0f64;
    for layer in &taps.layers {
        for vectors in [&layer.attn, &layer.mlp] {
            let (mut sum2, mut count, mut max) = (0.0f64, 0usize, 0.0f64);
            for v in vectors.iter() {
                for &x in v {
                    let a = f64::from(x).abs();
                    sum2 += a * a;
                    count += 1;
                    max = max.max(a);
                }
            }
            peak = peak.max(max / (sum2 / count as f64).sqrt());
        }
    }
    peak
}

fn run_model(c: &QuantConfig, model: &'static str, w: &MasterWeights) -> Result<ModelResult, String> {
    let (calib_inputs, _) = sequences(c.calibration_seed, c.calibration_sequences);
    let (eval_inputs, eval_symbols) = sequences(c.eval_seed, c.eval_sequences);
    let calib_taps = record(c.model, w, &calib_inputs);
    let eval_taps = record(c.model, w, &eval_inputs);
    let names = sites(c.model.layers);
    // One calibration and one held-out Gram matrix per distinct input.
    let mut inputs: Vec<Input> = Vec::new();
    for (_, input) in &names {
        if !inputs.contains(input) {
            inputs.push(*input);
        }
    }
    let stats = parallel(&inputs, |&input| {
        (
            Calibration::new(input_of(&calib_taps, input)),
            Calibration::new(input_of(&eval_taps, input)).gram,
        )
    });
    let indices: Vec<usize> = (0..names.len()).collect();
    let mut scratch = w.clone();
    let masters: Vec<MasterMatrix> = indices.iter().map(|&i| matrix_mut(&mut scratch, i).clone()).collect();
    // effective[site][format][method]
    type Effective = Vec<Vec<Vec<f32>>>;
    let done: Vec<Result<(SiteRow, Effective), String>> = parallel(&indices, |&i| {
        let m = &masters[i];
        let slot = inputs.iter().position(|x| *x == names[i].1).expect("input listed");
        let (calibration, eval_gram) = &stats[slot];
        let wide: Vec<f64> = m.w.iter().map(|&v| f64::from(v)).collect();
        let reference = quad_trace(&wide, m.rows, m.cols, eval_gram);
        let mut cells = Vec::new();
        let mut effective = Vec::new();
        for f in Micro::ALL {
            let mut row = Vec::new();
            let mut matrices = Vec::new();
            for method in Method::ALL {
                let q = quantize(method, f, m.rows, m.cols, &m.w, calibration)?;
                row.push(Cell {
                    weight_error: frobenius(&q.effective, &m.w),
                    output_error: (output_error(m.rows, m.cols, &m.w, &q.effective, eval_gram) / reference).sqrt(),
                    search_tenths: q.search_tenths,
                });
                matrices.push(q.effective);
            }
            cells.push(row);
            effective.push(matrices);
        }
        Ok((
            SiteRow {
                name: names[i].0.clone(),
                rows: m.rows,
                cols: m.cols,
                cells,
            },
            effective,
        ))
    });
    let mut rows = Vec::new();
    let mut effective = Vec::new();
    for r in done {
        let (row, e) = r?;
        rows.push(row);
        effective.push(e);
    }

    // End to end: every matrix replaced, FP32 arithmetic, held-out sequences.
    let first = TASK.len + 1;
    let logits = |weights: &MasterWeights| -> Vec<Vec<Vec<f32>>> {
        let mut m = fp32(c.model, weights);
        eval_inputs
            .iter()
            .map(|t| m.teacher_forced(t)[first..].to_vec())
            .collect()
    };
    let reference = logits(w);
    let correct = |rows: &[Vec<Vec<f32>>]| -> usize {
        rows.iter()
            .zip(&eval_symbols)
            .map(|(seq, symbols)| {
                seq.iter()
                    .zip(symbols)
                    .filter(|(z, &s)| crate::decoder::forward::Top2::of(z).token == s)
                    .count()
            })
            .sum()
    };
    let combos: Vec<(usize, usize)> = (0..Micro::ALL.len())
        .flat_map(|f| (0..Method::ALL.len()).map(move |m| (f, m)))
        .collect();
    let runs = parallel(&combos, |&(f, method)| {
        let mut replaced = w.clone();
        for (i, site) in effective.iter().enumerate() {
            matrix_mut(&mut replaced, i).w = site[f][method].clone();
        }
        let got = logits(&replaced);
        let mut total = Drift::default();
        let (mut rms, mut kl, mut nll) = (0.0, 0.0, 0.0);
        for ((r, g), symbols) in reference.iter().zip(&got).zip(&eval_symbols) {
            let d = compare(r, g, symbols);
            total.tokens += d.tokens;
            total.scored += d.scored;
            total.nonfinite += d.nonfinite;
            total.top1_agree += d.top1_agree;
            total.max_abs = total.max_abs.max(d.max_abs);
            rms += d.mean_rms * d.scored as f64;
            kl += d.mean_kl * d.scored as f64;
            nll += d.nll * d.scored as f64;
        }
        let n = total.scored.max(1) as f64;
        total.mean_rms = rms / n;
        total.mean_kl = kl / n;
        total.nll = nll / n;
        EndToEnd {
            drift: total,
            copy_correct: correct(&got),
        }
    });
    Ok(ModelResult {
        model,
        activation_peak: activation_peak(&calib_taps),
        sites: rows,
        end_to_end: runs.chunks(Method::ALL.len()).map(<[EndToEnd]>::to_vec).collect(),
        reference_copy_correct: correct(&reference),
        scored: eval_symbols.iter().map(Vec::len).sum(),
    })
}

pub fn run(c: &QuantConfig, trained: &MasterWeights) -> Result<QuantResult, String> {
    let skewed = skew(trained, c);
    let (probe, _) = sequences(c.eval_seed, 2);
    let same = probe
        .iter()
        .all(|t| fp32(c.model, trained).teacher_forced(t) == fp32(c.model, &skewed).teacher_forced(t));
    let tokens = |n: usize| n * (2 * TASK.len + 1);
    Ok(QuantResult {
        config: c.clone(),
        calibration_vectors: tokens(c.calibration_sequences),
        eval_vectors: tokens(c.eval_sequences),
        skew_is_exact: same,
        models: vec![run_model(c, "trained", trained)?, run_model(c, "skewed", &skewed)?],
    })
}
