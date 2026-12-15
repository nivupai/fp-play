//! Per-tensor statistics of a checkpoint and R7b's storage study on it.
//!
//! Every floating-point tensor with two or more dimensions is a matrix:
//! the first dimension indexes rows, the remaining ones are flattened into
//! columns. For each, in binary64 over its binary32 values:
//!
//! * RMS, largest magnitude, and the fourth-moment ratio
//!   `n · Σ w⁴ ÷ (Σ w²)²` (3 for a zero-mean normal distribution; larger
//!   means heavier tails);
//! * a histogram of `floor(log2(|w| ÷ RMS))`, clamped to
//!   [`HIST_LO`] … [`HIST_HI`], with exact zeros counted apart;
//! * outlier channels: for rows and for columns, each channel's largest
//!   magnitude over the tensor's RMS, the largest such ratio and how many
//!   channels exceed [`OUTLIER_RATIO`];
//! * R7b's storage tallies (relative RMS error, zeroed and clipped
//!   elements, stored bits) for FP8 E4M3 with a scale per row, MXFP4 in
//!   blocks of 32 along each row, and NVFP4 with the tensor as one tensor
//!   and blocks of 16 along each row. When the column count is not a
//!   multiple of 16, NVFP4's blocks run along the flattened tensor and
//!   straddle rows; the report says so.
//!
//! A tensor with a NaN or an infinity gets its statistics over the finite
//! values and no storage tallies. Tensors with fewer than two dimensions,
//! with a zero dimension, or of a non-float dtype are listed as skipped.

use super::safetensors::{Dtype, SafeTensors};
use crate::precision::micro::{Micro, NvTensor};
use crate::precision::micro_experiment::{clipped, tally, Storage, Tally};
use crate::precision::model::MasterWeights;
use crate::precision::narrow::{self, Narrow};

pub const HIST_LO: i32 = -12;
pub const HIST_HI: i32 = 4;
/// A channel is an outlier channel when its largest magnitude exceeds this
/// many times the tensor's RMS.
pub const OUTLIER_RATIO: f64 = 8.0;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ChannelStats {
    pub channels: usize,
    /// The largest channel maximum ÷ tensor RMS, and its channel.
    pub max_ratio: f64,
    pub max_index: usize,
    /// Channels whose maximum exceeds [`OUTLIER_RATIO`] × RMS.
    pub outliers: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TensorStats {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub rows: usize,
    pub cols: usize,
    pub nonfinite: usize,
    pub zeros: usize,
    pub rms: f64,
    pub absmax: f64,
    pub fourth_moment_ratio: f64,
    /// Counts of `floor(log2(|w| ÷ RMS))` from [`HIST_LO`] to [`HIST_HI`].
    pub histogram: Vec<usize>,
    pub row_channels: ChannelStats,
    pub col_channels: ChannelStats,
    /// One tally per [`Storage::ALL`] entry; `None` if a value is not finite.
    pub storage: Option<Vec<Tally>>,
    pub nvfp4_straddles_rows: bool,
}

impl TensorStats {
    pub fn elements(&self) -> usize {
        self.rows * self.cols
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Skipped {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub reason: &'static str,
}

#[derive(Clone, Debug)]
pub struct CheckpointStats {
    pub metadata: Vec<(String, String)>,
    pub tensors: Vec<TensorStats>,
    pub skipped: Vec<Skipped>,
    /// Every tensor with storage tallies pooled, per [`Storage::ALL`] entry.
    pub pooled: Vec<Tally>,
    /// The pooled magnitude histogram and zero count.
    pub histogram: Vec<usize>,
    pub zeros: usize,
}

/// floor(log2 x) of a positive normal binary64.
fn floor_log2(x: f64) -> i32 {
    ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023
}

fn channels(maxima: &[f64], rms: f64) -> ChannelStats {
    let mut c = ChannelStats {
        channels: maxima.len(),
        ..ChannelStats::default()
    };
    if rms == 0.0 {
        return c;
    }
    for (i, &m) in maxima.iter().enumerate() {
        let ratio = m / rms;
        if ratio > c.max_ratio {
            c.max_ratio = ratio;
            c.max_index = i;
        }
        c.outliers += usize::from(ratio > OUTLIER_RATIO);
    }
    c
}

/// NVFP4 over the flattened tensor (the last block may be short).
fn nvfp4_flat(w: &[f32]) -> Tally {
    let size = Micro::Nvfp4.block();
    let tensor = NvTensor::new(w);
    let values = tensor.values();
    let mut t = Tally::default();
    for (i, block) in tensor.blocks.iter().enumerate() {
        let scale = narrow::decode(Narrow::E4M3, block.scale) * f64::from(tensor.global);
        for (j, &p) in block.elems.iter().enumerate() {
            let x = w[i * size + j];
            t.add(x, values[i * size + j]);
            t.clipped += usize::from(clipped(x, p, scale));
        }
    }
    t.zero_scale_blocks = tensor.zero_scale_blocks();
    t.stored_bits = Micro::Nvfp4.stored_bits(w.len());
    t
}

/// Statistics of one row-major `rows × cols` matrix of binary32 values.
pub fn tensor_stats(name: &str, dtype: Dtype, shape: &[usize], w: &[f32]) -> TensorStats {
    let rows = shape[0];
    let cols = w.len() / rows;
    assert!(rows > 0 && cols > 0 && rows * cols == w.len());
    let (mut sum2, mut sum4, mut absmax) = (0.0f64, 0.0f64, 0.0f64);
    let (mut nonfinite, mut zeros, mut finite) = (0usize, 0usize, 0usize);
    let mut row_max = vec![0.0f64; rows];
    let mut col_max = vec![0.0f64; cols];
    for (i, &v) in w.iter().enumerate() {
        if !v.is_finite() {
            nonfinite += 1;
            continue;
        }
        let a = f64::from(v).abs();
        finite += 1;
        zeros += usize::from(a == 0.0);
        sum2 += a * a;
        sum4 += (a * a) * (a * a);
        absmax = absmax.max(a);
        row_max[i / cols] = row_max[i / cols].max(a);
        col_max[i % cols] = col_max[i % cols].max(a);
    }
    let rms = if finite == 0 {
        0.0
    } else {
        (sum2 / finite as f64).sqrt()
    };
    let mut histogram = vec![0usize; (HIST_HI - HIST_LO + 1) as usize];
    if rms > 0.0 {
        for &v in w {
            let a = f64::from(v).abs();
            if v.is_finite() && a > 0.0 {
                let bin = floor_log2(a / rms).clamp(HIST_LO, HIST_HI);
                histogram[(bin - HIST_LO) as usize] += 1;
            }
        }
    }
    let nvfp4_straddles_rows = cols % Micro::Nvfp4.block() != 0;
    let storage = (nonfinite == 0).then(|| {
        Storage::ALL
            .iter()
            .map(|&s| {
                if s == Storage::Nvfp4 && nvfp4_straddles_rows {
                    nvfp4_flat(w)
                } else {
                    tally(s, rows, cols, w)
                }
            })
            .collect()
    });
    TensorStats {
        name: name.to_string(),
        dtype,
        shape: shape.to_vec(),
        rows,
        cols,
        nonfinite,
        zeros,
        rms,
        absmax,
        fourth_moment_ratio: if sum2 == 0.0 {
            0.0
        } else {
            finite as f64 * sum4 / (sum2 * sum2)
        },
        histogram,
        row_channels: channels(&row_max, rms),
        col_channels: channels(&col_max, rms),
        storage,
        nvfp4_straddles_rows,
    }
}

/// Analyze every tensor of a parsed file, in header order.
pub fn analyze(st: &SafeTensors) -> Result<CheckpointStats, String> {
    let mut out = CheckpointStats {
        metadata: st.metadata.clone(),
        tensors: Vec::new(),
        skipped: Vec::new(),
        pooled: vec![Tally::default(); Storage::ALL.len()],
        histogram: vec![0; (HIST_HI - HIST_LO + 1) as usize],
        zeros: 0,
    };
    for t in &st.tensors {
        let reason = if !t.dtype.is_float() {
            Some("not a floating-point tensor")
        } else if t.shape.len() < 2 {
            Some("fewer than two dimensions")
        } else if t.elements() == 0 {
            Some("a dimension is zero")
        } else {
            None
        };
        if let Some(reason) = reason {
            out.skipped.push(Skipped {
                name: t.name.clone(),
                dtype: t.dtype,
                shape: t.shape.clone(),
                reason,
            });
            continue;
        }
        let stats = tensor_stats(&t.name, t.dtype, &t.shape, &st.values(t)?);
        if let Some(storage) = &stats.storage {
            for (p, s) in out.pooled.iter_mut().zip(storage) {
                p.merge(s);
            }
        }
        for (a, b) in out.histogram.iter_mut().zip(&stats.histogram) {
            *a += b;
        }
        out.zeros += stats.zeros;
        out.tensors.push(stats);
    }
    Ok(out)
}

/// The tensor names [`export_master`] writes, in order, with their shapes.
pub fn master_tensors(w: &MasterWeights) -> Vec<(String, Vec<usize>, &[f32])> {
    let mut v = vec![(
        "embed.weight".to_string(),
        vec![w.embed.rows, w.embed.cols],
        &w.embed.w[..],
    )];
    for (l, layer) in w.layers.iter().enumerate() {
        for (name, m) in [
            ("attn.q", &layer.wq),
            ("attn.k", &layer.wk),
            ("attn.v", &layer.wv),
            ("attn.o", &layer.wo),
            ("mlp.gate", &layer.w_gate),
            ("mlp.up", &layer.w_up),
            ("mlp.down", &layer.w_down),
        ] {
            v.push((format!("layers.{l}.{name}.weight"), vec![m.rows, m.cols], &m.w[..]));
        }
    }
    for (l, layer) in w.layers.iter().enumerate() {
        v.push((
            format!("layers.{l}.attn_norm.weight"),
            vec![layer.attn_norm.len()],
            &layer.attn_norm[..],
        ));
        v.push((
            format!("layers.{l}.mlp_norm.weight"),
            vec![layer.mlp_norm.len()],
            &layer.mlp_norm[..],
        ));
    }
    v.push((
        "final_norm.weight".to_string(),
        vec![w.final_norm.len()],
        &w.final_norm[..],
    ));
    v
}

/// A model's weights as a `.safetensors` file (binary32): the matrices in
/// R7b's order, then the norm gains.
pub fn export_master(w: &MasterWeights, metadata: &[(&str, &str)]) -> Vec<u8> {
    let tensors = master_tensors(w);
    let refs: Vec<(&str, &[usize], &[f32])> = tensors.iter().map(|(n, s, v)| (n.as_str(), &s[..], *v)).collect();
    super::safetensors::write(&refs, metadata)
}
