//! The recorded R7 experiment (results/r7-microscaling.*): how much of each
//! weight matrix survives storage in FP8 E4M3, MXFP4 and NVFP4, for R4's
//! random master weights and the trained model, and how far one outlier
//! reaches inside a block.
//!
//! This measures stored weights only. It does not run the model: logit
//! drift under 4-bit levels needs the levels wired into the R4 policy
//! forward pass (planned, see `PLAN.md`).

use super::micro::{decode_e2m1, decode_ue8m0, Micro, MxBlock, NvTensor};
use super::model::{MasterMatrix, MasterWeights};
use super::narrow::{self, Narrow, ScaledMatrix};
use crate::rng::SplitMix64;

/// How a matrix is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    /// FP8 E4M3 with one binary32 scale per row (R4's `fp8-e4m3` level).
    Fp8E4M3,
    /// MXFP4 in blocks of 32 along each row.
    Mxfp4,
    /// NVFP4: the matrix is one tensor, blocks of 16 along each row.
    Nvfp4,
}

impl Storage {
    pub const ALL: [Storage; 3] = [Storage::Fp8E4M3, Storage::Mxfp4, Storage::Nvfp4];

    pub const fn name(self) -> &'static str {
        match self {
            Storage::Fp8E4M3 => "fp8-e4m3",
            Storage::Mxfp4 => "mxfp4",
            Storage::Nvfp4 => "nvfp4",
        }
    }
}

#[derive(Clone, Debug)]
pub struct MicroConfig {
    pub outlier_seed: u64,
    /// Blocks of 32 values pooled per outlier size.
    pub outlier_blocks: usize,
    /// The outlier is `4 · 2^k` for k = 0 … this.
    pub outlier_max_log2: u32,
}

impl Default for MicroConfig {
    fn default() -> Self {
        MicroConfig {
            outlier_seed: 0x0007_a000_0001,
            outlier_blocks: 256,
            outlier_max_log2: 10,
        }
    }
}

/// Error sums of stored values against the binary32 originals.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tally {
    pub elements: usize,
    pub sum_sq_error: f64,
    pub sum_sq: f64,
    /// Largest |stored − original|.
    pub max_abs_error: f64,
    /// Non-zero originals stored as zero.
    pub zeroed: usize,
    /// 4-bit formats: elements stored at ±6 times their scale whose
    /// magnitude is at least 7 times it (rounded up, they would need 8).
    pub clipped: usize,
    /// NVFP4: blocks whose scale is zero.
    pub zero_scale_blocks: usize,
    pub stored_bits: usize,
}

impl Tally {
    /// sqrt(Σ error² ÷ Σ original²); 0 when the originals are all zero.
    pub fn relative_rms(&self) -> f64 {
        if self.sum_sq == 0.0 {
            0.0
        } else {
            (self.sum_sq_error / self.sum_sq).sqrt()
        }
    }

    pub fn bits_per_element(&self) -> f64 {
        self.stored_bits as f64 / self.elements as f64
    }

    pub(crate) fn add(&mut self, original: f32, stored: f32) {
        let (w, d) = (f64::from(original), f64::from(stored));
        self.elements += 1;
        self.sum_sq_error += (d - w) * (d - w);
        self.sum_sq += w * w;
        self.max_abs_error = self.max_abs_error.max((d - w).abs());
        self.zeroed += usize::from(w != 0.0 && d == 0.0);
    }

    pub(crate) fn merge(&mut self, other: &Tally) {
        self.elements += other.elements;
        self.sum_sq_error += other.sum_sq_error;
        self.sum_sq += other.sum_sq;
        self.max_abs_error = self.max_abs_error.max(other.max_abs_error);
        self.zeroed += other.zeroed;
        self.clipped += other.clipped;
        self.zero_scale_blocks += other.zero_scale_blocks;
        self.stored_bits += other.stored_bits;
    }
}

/// `|original| ≥ 7 · scale` for an element stored at `±6 · scale` (the
/// products are exact in binary64).
pub(crate) fn clipped(original: f32, pattern: u8, scale: f64) -> bool {
    decode_e2m1(pattern).abs() == 6.0 && f64::from(original).abs() >= 7.0 * scale
}

/// Store a row-major `rows × cols` slice and tally the error.
pub fn tally(storage: Storage, rows: usize, cols: usize, w: &[f32]) -> Tally {
    assert_eq!(w.len(), rows * cols);
    let mut t = Tally::default();
    match storage {
        Storage::Fp8E4M3 => {
            let m = ScaledMatrix::new(Narrow::E4M3, rows, cols, w);
            for o in 0..rows {
                for (&x, d) in w[o * cols..(o + 1) * cols].iter().zip(m.row(o)) {
                    t.add(x, d);
                }
            }
            t.stored_bits = 8 * w.len() + 32 * rows;
        }
        Storage::Mxfp4 => {
            for row in w.chunks(cols) {
                for chunk in row.chunks(Micro::Mxfp4.block()) {
                    let block = MxBlock::new(chunk);
                    let scale = decode_ue8m0(block.scale);
                    for ((&x, v), &p) in chunk.iter().zip(block.values()).zip(&block.elems) {
                        t.add(x, v as f32);
                        t.clipped += usize::from(clipped(x, p, scale));
                    }
                }
                t.stored_bits += Micro::Mxfp4.stored_bits(cols);
            }
        }
        Storage::Nvfp4 => {
            let size = Micro::Nvfp4.block();
            assert_eq!(cols % size, 0, "NVFP4 blocks must not straddle rows");
            let tensor = NvTensor::new(w);
            let values = tensor.values();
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
        }
    }
    t
}

#[derive(Clone, Debug)]
pub struct MatrixRow {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    /// One tally per [`Storage::ALL`] entry.
    pub tallies: Vec<Tally>,
}

#[derive(Clone, Debug)]
pub struct ModelRows {
    pub model: &'static str,
    pub matrices: Vec<MatrixRow>,
    /// Every matrix pooled, one tally per [`Storage::ALL`] entry.
    pub pooled: Vec<Tally>,
}

#[derive(Clone, Debug)]
pub struct OutlierRow {
    /// The outlier is `4 · 2^log2`.
    pub log2: u32,
    /// The other 31 elements of every block pooled, per [`Storage::ALL`] entry.
    pub others: Vec<Tally>,
}

#[derive(Clone, Debug)]
pub struct MicroResult {
    pub config: MicroConfig,
    pub models: Vec<ModelRows>,
    pub outliers: Vec<OutlierRow>,
}

/// Every weight matrix with a name (the embedding is also the output head).
pub fn matrices(w: &MasterWeights) -> Vec<(String, &MasterMatrix)> {
    let mut v = vec![("embedding and head".to_string(), &w.embed)];
    for (l, layer) in w.layers.iter().enumerate() {
        for (name, m) in [
            ("Q", &layer.wq),
            ("K", &layer.wk),
            ("V", &layer.wv),
            ("O", &layer.wo),
            ("gate", &layer.w_gate),
            ("up", &layer.w_up),
            ("down", &layer.w_down),
        ] {
            v.push((format!("layer {l} {name}"), m));
        }
    }
    v
}

fn model_rows(model: &'static str, w: &MasterWeights) -> ModelRows {
    let mut pooled = vec![Tally::default(); Storage::ALL.len()];
    let matrices = matrices(w)
        .into_iter()
        .map(|(name, m)| {
            let tallies: Vec<Tally> = Storage::ALL.iter().map(|&s| tally(s, m.rows, m.cols, &m.w)).collect();
            for (p, t) in pooled.iter_mut().zip(&tallies) {
                p.merge(t);
            }
            MatrixRow {
                name,
                rows: m.rows,
                cols: m.cols,
                tallies,
            }
        })
        .collect();
    ModelRows {
        model,
        matrices,
        pooled,
    }
}

/// Blocks of 32 bell-shaped values (Irwin–Hall, bounded to ±6) whose first
/// element is replaced by `4 · 2^k`; the error of the other 31.
fn outlier_rows(c: &MicroConfig) -> Vec<OutlierRow> {
    let mut rng = SplitMix64::new(c.outlier_seed);
    let blocks: Vec<Vec<f32>> = (0..c.outlier_blocks)
        .map(|_| (0..32).map(|_| rng.next_normalish() as f32).collect())
        .collect();
    (0..=c.outlier_max_log2)
        .map(|k| {
            let others = Storage::ALL
                .iter()
                .map(|&s| {
                    let mut pooled = Tally::default();
                    for block in &blocks {
                        let mut x = block.clone();
                        x[0] = 4.0 * (1u32 << k) as f32;
                        for (&v, &d) in x.iter().zip(&stored_all(s, &x)).skip(1) {
                            pooled.add(v, d);
                        }
                    }
                    pooled
                })
                .collect();
            OutlierRow { log2: k, others }
        })
        .collect()
}

/// One row of 32 stored and decoded.
fn stored_all(s: Storage, x: &[f32]) -> Vec<f32> {
    match s {
        Storage::Fp8E4M3 => narrow::store(Narrow::E4M3, x),
        Storage::Mxfp4 => super::micro::store(Micro::Mxfp4, x),
        Storage::Nvfp4 => super::micro::store(Micro::Nvfp4, x),
    }
}

pub fn run(c: &MicroConfig, random: &MasterWeights, trained: &MasterWeights) -> MicroResult {
    MicroResult {
        config: c.clone(),
        models: vec![model_rows("random", random), model_rows("trained", trained)],
        outliers: outlier_rows(c),
    }
}
