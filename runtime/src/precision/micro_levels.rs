//! R7c: MXFP4 and NVFP4 as precision levels.
//!
//! # Stored matrix
//!
//! A `rows × cols` weight matrix is stored as in R7b: MXFP4 in blocks of 32
//! along each row (the last block of a row may be short), each with its own
//! power-of-two scale; NVFP4 as one tensor (one binary32 scale for the
//! whole matrix) with blocks of 16 along each row, which requires `cols` to
//! be a multiple of 16 so that no block straddles two rows.
//!
//! # Product with an activation vector
//!
//! The activation vector is converted the same way: MXFP4 blocks of 32, or
//! one NVFP4 tensor with blocks of 16. Weight block k of a row and
//! activation block k cover the same columns. For each such **block pair**
//! the dot product of the 4-bit elements,
//!
//! `D = Σ_i w_i · x_i`,
//!
//! is exact: every element is a multiple of ½ with magnitude at most 6, so
//! D is a multiple of ¼ with magnitude at most 32 · 36 = 1152 (13 bits). It
//! is then scaled and added to a binary32 accumulator with one rounding
//! (round to nearest, ties to even), block pairs in increasing column order
//! from +0:
//!
//! * MXFP4: `acc = fl32(acc + D · 2^(e_w + e_x))`; the output is `acc`.
//! * NVFP4: `acc = fl32(acc + D · (b_w · b_x))` with the two E4M3 block
//!   scales (their product has at most 8 significant bits and is exact);
//!   the output is `fl32(fl32(acc · g_w) · g_x)` with the two binary32
//!   tensor scales, as R4's FP8 level applies its two scales.
//!
//! A NaN or an infinity in the activation vector makes every output NaN.
//! This is one definition of a block-scaled dot product, chosen so that
//! each stored quantity and each accumulator update rounds exactly once; no
//! hardware or vendor kernel is claimed to compute it this way.
//!
//! `tests/micro_levels.rs` checks it against independent Python `Fraction`
//! vectors (`scripts/gen_micro_dot_vectors.py`).

use super::mac::mac;
use super::micro::{decode_e2m1, decode_ue8m0, mxfp4, Micro, NvTensor};
use super::narrow::{self, Narrow};
use crate::format::Format;

/// Twice the value of an E2M1 pattern: an integer in −12 … 12.
fn twice(pattern: u8) -> i8 {
    (decode_e2m1(pattern) * 2.0) as i8
}

/// A slice converted to a 4-bit block-scaled format: doubled elements, one
/// scale value per block and the tensor scale (1 for MXFP4).
#[derive(Clone, Debug)]
struct Blocks {
    /// The E2M1 patterns (they keep the sign of a zero).
    patterns: Vec<u8>,
    elems: Vec<i8>,
    scales: Vec<f64>,
    global: f32,
}

/// Convert `x`; `None` if it holds a NaN or an infinity.
fn blocks(f: Micro, x: &[f32]) -> Option<Blocks> {
    if x.iter().any(|v| !v.is_finite()) {
        return None;
    }
    Some(match f {
        Micro::Mxfp4 => {
            let b = mxfp4(x);
            let patterns: Vec<u8> = b.iter().flat_map(|b| b.elems.iter().copied()).collect();
            Blocks {
                elems: patterns.iter().map(|&p| twice(p)).collect(),
                patterns,
                scales: b.iter().map(|b| decode_ue8m0(b.scale)).collect(),
                global: 1.0,
            }
        }
        Micro::Nvfp4 => {
            let t = NvTensor::new(x);
            let patterns: Vec<u8> = t.blocks.iter().flat_map(|b| b.elems.iter().copied()).collect();
            Blocks {
                elems: patterns.iter().map(|&p| twice(p)).collect(),
                patterns,
                scales: t.blocks.iter().map(|b| narrow::decode(Narrow::E4M3, b.scale)).collect(),
                global: t.global,
            }
        }
    })
}

/// Options that the planted bugs flip (`planted-bugs` builds only).
#[derive(Clone, Copy, Default)]
struct Options {
    first_activation_scale: bool,
    nv_fused_tensor_scales: bool,
}

/// A weight matrix stored in a 4-bit block-scaled format.
#[derive(Clone, Debug)]
pub struct MicroMatrix {
    pub format: Micro,
    pub rows: usize,
    pub cols: usize,
    /// E2M1 patterns, row-major.
    patterns: Vec<u8>,
    /// Twice each element's value, row-major (the products use these).
    elems: Vec<i8>,
    /// Block scale values, `blocks_per_row` per row.
    scales: Vec<f64>,
    /// The NVFP4 tensor scale (1 for MXFP4).
    pub global: f32,
}

impl MicroMatrix {
    /// Store a row-major binary32 matrix (finite values).
    pub fn new(format: Micro, rows: usize, cols: usize, w: &[f32]) -> MicroMatrix {
        assert_eq!(w.len(), rows * cols);
        let stored = match format {
            Micro::Mxfp4 => {
                let mut all = Blocks {
                    patterns: Vec::with_capacity(w.len()),
                    elems: Vec::with_capacity(w.len()),
                    scales: Vec::new(),
                    global: 1.0,
                };
                for row in w.chunks(cols) {
                    let b = blocks(format, row).expect("finite weights");
                    all.patterns.extend(b.patterns);
                    all.elems.extend(b.elems);
                    all.scales.extend(b.scales);
                }
                all
            }
            Micro::Nvfp4 => {
                assert!(
                    cols % format.block() == 0,
                    "NVFP4 rows must be a whole number of blocks"
                );
                blocks(format, w).expect("finite weights")
            }
        };
        MicroMatrix {
            format,
            rows,
            cols,
            patterns: stored.patterns,
            elems: stored.elems,
            scales: stored.scales,
            global: stored.global,
        }
    }

    pub fn blocks_per_row(&self) -> usize {
        self.cols.div_ceil(self.format.block())
    }

    /// Row `o` decoded to binary32: exact for MXFP4, `fl32(q · b · g)` for NVFP4.
    pub fn row(&self, o: usize) -> Vec<f32> {
        let (size, per_row) = (self.format.block(), self.blocks_per_row());
        let g = f64::from(self.global);
        (0..self.cols)
            .map(|k| {
                let q = decode_e2m1(self.patterns[o * self.cols + k]);
                // q · b has at most 6 significant bits and g at most 24 (or
                // g = 1): the binary64 product is exact, the cast rounds once.
                (q * self.scales[o * per_row + k / size] * g) as f32
            })
            .collect()
    }

    /// The block-pair product with `x` (see the module documentation).
    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        self.apply_with(x, Options::default())
    }

    fn apply_with(&self, x: &[f32], o: Options) -> Vec<f32> {
        assert_eq!(x.len(), self.cols);
        let Some(xq) = blocks(self.format, x) else {
            return vec![f32::NAN; self.rows];
        };
        let (size, per_row) = (self.format.block(), self.blocks_per_row());
        (0..self.rows)
            .map(|r| {
                let row = &self.elems[r * self.cols..(r + 1) * self.cols];
                let mut acc = 0.0f64;
                for (b, (wb, xb)) in row.chunks(size).zip(xq.elems.chunks(size)).enumerate() {
                    let d: i32 = wb.iter().zip(xb).map(|(&a, &c)| i32::from(a) * i32::from(c)).sum();
                    let sx = xq.scales[if o.first_activation_scale { 0 } else { b }];
                    // d ÷ 4 has at most 13 significant bits and the scale
                    // product at most 8: `mac`'s product is exact.
                    acc = mac(
                        Format::Fp32,
                        acc,
                        f64::from(d) * 0.25,
                        self.scales[r * per_row + b] * sx,
                    );
                }
                match self.format {
                    Micro::Mxfp4 => acc as f32,
                    Micro::Nvfp4 if o.nv_fused_tensor_scales => {
                        // Planted: one rounding of acc · (g_w · g_x). The
                        // binary64 product of the scales may itself round.
                        (acc * (f64::from(self.global) * f64::from(xq.global))) as f32
                    }
                    Micro::Nvfp4 => ((acc as f32) * self.global) * xq.global,
                }
            })
            .collect()
    }
}

/// Deliberate bugs for the planted-bug tests (`planted-bugs` builds only).
#[cfg(feature = "planted-bugs")]
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MicroLevelMutation {
    /// Every block pair uses the scale of the activation's first block.
    FirstActivationScale,
    /// NVFP4 applies both tensor scales with a single rounding.
    NvFusedTensorScales,
}

#[cfg(feature = "planted-bugs")]
#[doc(hidden)]
pub fn apply_planted(m: &MicroMatrix, x: &[f32], bug: MicroLevelMutation) -> Vec<f32> {
    m.apply_with(
        x,
        Options {
            first_activation_scale: bug == MicroLevelMutation::FirstActivationScale,
            nv_fused_tensor_scales: bug == MicroLevelMutation::NvFusedTensorScales,
        },
    )
}

/// Compare with the Python `Fraction` vectors
/// (`tests/vectors/micro-dots.txt`): records
/// `<mxdot|nvdot> <rows> <cols> <w>… <x>… <y>…` with binary32 patterns in
/// hex, `w` row-major. `product` is `|m, x| m.apply(x)` (or a planted
/// variant). Returns the records checked as (mxdot, nvdot).
pub fn dot_vector_check(
    text: &str,
    product: impl Fn(&MicroMatrix, &[f32]) -> Vec<f32>,
) -> Result<(usize, usize), String> {
    let mut counts = (0, 0);
    for line in text.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        let format = match f.first().copied() {
            Some("mxdot") => Micro::Mxfp4,
            Some("nvdot") => Micro::Nvfp4,
            _ => continue,
        };
        let int = |s: &str| s.parse::<usize>().map_err(|_| format!("bad count in `{line}`"));
        let (rows, cols) = (int(f[1])?, int(f[2])?);
        let values = |from: usize, n: usize| -> Result<Vec<f32>, String> {
            f[from..from + n]
                .iter()
                .map(|s| {
                    u32::from_str_radix(s, 16)
                        .map(f32::from_bits)
                        .map_err(|e| format!("{s}: {e}"))
                })
                .collect()
        };
        if f.len() != 3 + rows * cols + cols + rows {
            return Err(format!("wrong field count in a {} record", f[0]));
        }
        let w = values(3, rows * cols)?;
        let x = values(3 + rows * cols, cols)?;
        let want = values(3 + rows * cols + cols, rows)?;
        let got = product(&MicroMatrix::new(format, rows, cols, &w), &x);
        let same = got
            .iter()
            .zip(&want)
            .all(|(g, w)| g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()));
        if !same {
            let hex = |v: &[f32]| v.iter().map(|a| format!("{:08x}", a.to_bits())).collect::<Vec<_>>();
            return Err(format!(
                "{} {rows}×{cols}: got {:?}, expected {:?}",
                f[0],
                hex(&got),
                hex(&want)
            ));
        }
        if format == Micro::Mxfp4 {
            counts.0 += 1;
        } else {
            counts.1 += 1;
        }
    }
    Ok(counts)
}
