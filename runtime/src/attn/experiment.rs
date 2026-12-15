//! The recorded R10 study (results/r10-attention.*).
//!
//! **Synthetic.** Four score patterns over 64 to 4096 keys with random
//! 16-value vectors, each computed by both forms in FP32 and in BF16 and
//! compared with the binary64 reference.
//!
//! **The trained model.** The FP32 model's own queries, keys and values on
//! held-out copy sequences. For every layer, position and query head, the
//! keys and values are stored as a KV cache at one of several levels
//! (using the model's own storage rule), the scores are the model's (a
//! fused FP32 dot product of the query with each stored key, times
//! 1 ÷ sqrt(head dimension)), and the weighted sum of the stored values is
//! computed by each kernel. The reference is the binary64 two-pass form on
//! the unquantized keys and values.

use super::kernel::{reference, weighted_sum, Form};
use crate::decoder::config::DecoderConfig;
use crate::format::Format;
use crate::precision::mac::fused_dot;
use crate::precision::model::{stored_kv, MasterWeights, PolicyModel, Taps};
use crate::precision::policy::{Level, Policy};
use crate::rng::SplitMix64;
use crate::train::rerun::TASK;

#[derive(Clone, Debug)]
pub struct AttnConfig {
    pub model: DecoderConfig,
    pub seed: u64,
    pub sequences: usize,
    pub tile: usize,
    pub synthetic_seed: u64,
    pub synthetic_keys: Vec<usize>,
    pub synthetic_dim: usize,
}

impl Default for AttnConfig {
    fn default() -> Self {
        AttnConfig {
            model: DecoderConfig::TRAINED,
            seed: 0x000a_a771_0001,
            sequences: 8,
            tile: 16,
            synthetic_seed: 0x000a_5e7d_0001,
            synthetic_keys: vec![64, 256, 1024, 4096],
            synthetic_dim: 16,
        }
    }
}

/// The accumulator formats and forms compared, in report order.
pub fn kernels(tile: usize) -> [(Format, Form); 4] {
    [
        (Format::Fp32, Form::TwoPass),
        (Format::Fp32, Form::Online { tile }),
        (Format::Bf16, Form::TwoPass),
        (Format::Bf16, Form::Online { tile }),
    ]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pattern {
    Uniform,
    Random,
    Peaked,
    Rising,
}

impl Pattern {
    pub const ALL: [Pattern; 4] = [Pattern::Uniform, Pattern::Random, Pattern::Peaked, Pattern::Rising];

    pub const fn name(self) -> &'static str {
        match self {
            Pattern::Uniform => "uniform",
            Pattern::Random => "random",
            Pattern::Peaked => "peaked",
            Pattern::Rising => "rising",
        }
    }

    pub const fn description(self) -> &'static str {
        match self {
            Pattern::Uniform => "every score equal",
            Pattern::Random => "bell-shaped scores with standard deviation 2",
            Pattern::Peaked => "bell-shaped scores with one key 8 above the rest's mean",
            Pattern::Rising => "scores rising linearly from −16 to 0, so every tile raises the maximum",
        }
    }

    fn scores(self, n: usize, rng: &mut SplitMix64) -> Vec<f32> {
        match self {
            Pattern::Uniform => vec![1.0; n],
            Pattern::Random => (0..n).map(|_| (2.0 * rng.next_normalish()) as f32).collect(),
            Pattern::Peaked => {
                let mut s: Vec<f32> = (0..n).map(|_| rng.next_normalish() as f32).collect();
                s[n / 3] = 8.0;
                s
            }
            Pattern::Rising => (0..n)
                .map(|j| (-16.0 + 16.0 * j as f64 / (n - 1) as f64) as f32)
                .collect(),
        }
    }
}

/// One kernel's result on one input, against the reference.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KernelCell {
    /// ‖o − o_ref‖ ÷ ‖o_ref‖.
    pub relative_error: f64,
    pub absorbed: usize,
    pub rescales: usize,
}

#[derive(Clone, Debug)]
pub struct SyntheticRow {
    pub pattern: Pattern,
    pub keys: usize,
    /// One cell per [`kernels`] entry.
    pub cells: Vec<KernelCell>,
}

/// A KV-cache configuration: the level of the keys and of the values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cache {
    pub name: &'static str,
    pub keys: Level,
    pub values: Level,
}

pub const CACHES: [Cache; 9] = [
    Cache {
        name: "fp32",
        keys: Level::Fp32,
        values: Level::Fp32,
    },
    Cache {
        name: "bf16",
        keys: Level::Bf16,
        values: Level::Bf16,
    },
    Cache {
        name: "fp8-e4m3",
        keys: Level::Fp8E4M3,
        values: Level::Fp8E4M3,
    },
    Cache {
        name: "mxfp4",
        keys: Level::Mxfp4,
        values: Level::Mxfp4,
    },
    Cache {
        name: "nvfp4",
        keys: Level::Nvfp4,
        values: Level::Nvfp4,
    },
    Cache {
        name: "mxfp4 keys, fp32 values",
        keys: Level::Mxfp4,
        values: Level::Fp32,
    },
    Cache {
        name: "fp32 keys, mxfp4 values",
        keys: Level::Fp32,
        values: Level::Mxfp4,
    },
    Cache {
        name: "nvfp4 keys, fp32 values",
        keys: Level::Nvfp4,
        values: Level::Fp32,
    },
    Cache {
        name: "fp32 keys, nvfp4 values",
        keys: Level::Fp32,
        values: Level::Nvfp4,
    },
];

#[derive(Clone, Debug)]
pub struct CacheRow {
    pub cache: Cache,
    /// sqrt(Σ ‖o − o_ref‖² ÷ Σ ‖o_ref‖²) over every head evaluation, per
    /// [`kernels`] entry.
    pub relative_error: Vec<f64>,
    /// Head evaluations whose highest-scoring key differs from the reference's.
    pub top_key_changed: usize,
    /// Mean over head evaluations of Σ_j |p_j − p_ref,j| ÷ 2 (binary64
    /// softmax of the cache's scores against the reference's).
    pub mean_total_variation: f64,
}

#[derive(Clone, Debug)]
pub struct AttnResult {
    pub config: AttnConfig,
    pub synthetic: Vec<SyntheticRow>,
    /// Head evaluations (layers × positions × query heads × sequences).
    pub evaluations: usize,
    /// The longest context among them.
    pub longest_context: usize,
    pub caches: Vec<CacheRow>,
}

fn norm_ratio(got: &[f64], want: &[f64]) -> (f64, f64) {
    let (mut num, mut den) = (0.0, 0.0);
    for (&g, &w) in got.iter().zip(want) {
        num += (g - w) * (g - w);
        den += w * w;
    }
    (num, den)
}

fn synthetic(c: &AttnConfig) -> Vec<SyntheticRow> {
    let mut rows = Vec::new();
    for pattern in Pattern::ALL {
        for &n in &c.synthetic_keys {
            let mut rng = SplitMix64::new(c.synthetic_seed ^ ((pattern as u64) << 32) ^ n as u64);
            let scores = pattern.scores(n, &mut rng);
            let values: Vec<f32> = (0..n * c.synthetic_dim).map(|_| rng.next_normalish() as f32).collect();
            let (want, _) = reference(&scores, &values, c.synthetic_dim);
            let cells = kernels(c.tile)
                .iter()
                .map(|&(f, form)| {
                    let (got, diag) = weighted_sum(f, form, &scores, &values, c.synthetic_dim);
                    let (num, den) = norm_ratio(&got, &want);
                    KernelCell {
                        relative_error: (num / den).sqrt(),
                        absorbed: diag.absorbed,
                        rescales: diag.rescales,
                    }
                })
                .collect();
            rows.push(SyntheticRow {
                pattern,
                keys: n,
                cells,
            });
        }
    }
    rows
}

/// Binary64 softmax of binary32 scores.
fn softmax(scores: &[f32]) -> Vec<f64> {
    let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f64> = scores
        .iter()
        .map(|&s| crate::decoder::mathf::exp((f64::from(s) - f64::from(m)).max(-700.0)))
        .collect();
    let z: f64 = e.iter().sum();
    e.into_iter().map(|x| x / z).collect()
}

fn record(c: &AttnConfig, w: &MasterWeights) -> Vec<Taps> {
    TASK.batch(c.seed, 0, c.sequences)
        .iter()
        .map(|symbols| {
            let mut m = PolicyModel::new(c.model, w, Policy::uniform(c.model.layers, Level::Fp32));
            m.taps = Some(Taps::new(c.model.layers));
            m.teacher_forced(&TASK.example(symbols).0);
            m.taps.take().expect("taps were set")
        })
        .collect()
}

/// The model's attention scores of one query head against stored keys.
fn scores(q: &[f32], keys: &[Vec<f32>], upto: usize, kv_head: usize, d: usize) -> Vec<f32> {
    let scale = 1.0f32 / (d as f32).sqrt();
    let qh: Vec<f64> = q.iter().map(|&a| f64::from(a)).collect();
    (0..=upto)
        .map(|j| {
            let kj: Vec<f64> = keys[j][kv_head * d..(kv_head + 1) * d]
                .iter()
                .map(|&a| f64::from(a))
                .collect();
            (fused_dot(Format::Fp32, &qh, &kj) as f32) * scale
        })
        .collect()
}

fn gather(values: &[Vec<f32>], upto: usize, kv_head: usize, d: usize) -> Vec<f32> {
    (0..=upto)
        .flat_map(|j| values[j][kv_head * d..(kv_head + 1) * d].iter().copied())
        .collect()
}

/// One layer's keys and values of every token, as a cache stores them.
type StoredLayer = (Vec<Vec<f32>>, Vec<Vec<f32>>);

fn caches(c: &AttnConfig, taps: &[Taps]) -> (Vec<CacheRow>, usize, usize) {
    let (d, group) = (c.model.head_dim, c.model.group());
    let list = kernels(c.tile);
    let mut rows: Vec<CacheRow> = CACHES
        .iter()
        .map(|&cache| CacheRow {
            cache,
            relative_error: vec![0.0; list.len()],
            top_key_changed: 0,
            mean_total_variation: 0.0,
        })
        .collect();
    let mut num = vec![vec![0.0f64; list.len()]; CACHES.len()];
    let mut den = 0.0f64;
    let (mut evaluations, mut longest) = (0usize, 0usize);
    for sequence in taps {
        for layer in &sequence.layers {
            let stored: Vec<StoredLayer> = CACHES
                .iter()
                .map(|cache| {
                    (
                        layer.k.iter().map(|k| stored_kv(cache.keys, k, d)).collect(),
                        layer.v.iter().map(|v| stored_kv(cache.values, v, d)).collect(),
                    )
                })
                .collect();
            for (t, q) in layer.q.iter().enumerate() {
                for head in 0..c.model.q_heads {
                    let kv_head = head / group;
                    let qh = &q[head * d..(head + 1) * d];
                    let ref_scores = scores(qh, &layer.k, t, kv_head, d);
                    let (want, ref_top) = reference(&ref_scores, &gather(&layer.v, t, kv_head, d), d);
                    let ref_probs = softmax(&ref_scores);
                    den += want.iter().map(|x| x * x).sum::<f64>();
                    evaluations += 1;
                    longest = longest.max(t + 1);
                    for (ci, (keys, values)) in stored.iter().enumerate() {
                        let s = scores(qh, keys, t, kv_head, d);
                        let v = gather(values, t, kv_head, d);
                        let mut top = 0;
                        for (j, &x) in s.iter().enumerate() {
                            if x > s[top] {
                                top = j;
                            }
                        }
                        rows[ci].top_key_changed += usize::from(top != ref_top);
                        let tv: f64 = softmax(&s).iter().zip(&ref_probs).map(|(a, b)| (a - b).abs()).sum();
                        rows[ci].mean_total_variation += tv / 2.0;
                        for (ki, &(f, form)) in list.iter().enumerate() {
                            let (got, _) = weighted_sum(f, form, &s, &v, d);
                            num[ci][ki] += norm_ratio(&got, &want).0;
                        }
                    }
                }
            }
        }
    }
    for (row, sums) in rows.iter_mut().zip(&num) {
        row.relative_error = sums.iter().map(|&n| (n / den).sqrt()).collect();
        row.mean_total_variation /= evaluations as f64;
    }
    (rows, evaluations, longest)
}

pub fn run(c: &AttnConfig, trained: &MasterWeights) -> AttnResult {
    let taps = record(c, trained);
    let (rows, evaluations, longest_context) = caches(c, &taps);
    AttnResult {
        config: c.clone(),
        synthetic: synthetic(c),
        evaluations,
        longest_context,
        caches: rows,
    }
}
