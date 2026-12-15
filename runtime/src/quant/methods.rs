//! The five quantization methods (see the module documentation of
//! [`crate::quant`]). Each returns the effective row-major binary32 matrix.

use super::linalg::{fwht, quad_trace, spd_inverse};
use crate::decoder::mathf::exp;
use crate::precision::micro::{decode_e2m1, decode_ue8m0, Micro, MxBlock, NvTensor};
use crate::precision::narrow::{self, Narrow};
use crate::serving::detmath::ln;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Method {
    Rtn,
    ScaleMigration,
    ScaleSearch,
    Compensation,
    Hadamard,
}

impl Method {
    pub const ALL: [Method; 5] = [
        Method::Rtn,
        Method::ScaleMigration,
        Method::ScaleSearch,
        Method::Compensation,
        Method::Hadamard,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Method::Rtn => "rtn",
            Method::ScaleMigration => "scale-migration",
            Method::ScaleSearch => "scale-search",
            Method::Compensation => "error-compensation",
            Method::Hadamard => "hadamard",
        }
    }
}

/// The damping of the compensation Hessian: λ times its mean diagonal.
pub const DAMPING: f64 = 0.01;
/// The exponents the scale search tries, in tenths.
pub const SEARCH_TENTHS: std::ops::RangeInclusive<u32> = 0..=10;

/// Calibration statistics of one matrix input: per-channel largest and
/// mean magnitude, and the Gram matrix `XᵀX` of the `n` vectors.
#[derive(Clone, Debug)]
pub struct Calibration {
    pub n: usize,
    pub cols: usize,
    pub max_abs: Vec<f64>,
    pub mean_abs: Vec<f64>,
    pub gram: Vec<f64>,
}

impl Calibration {
    pub fn new(vectors: &[Vec<f32>]) -> Calibration {
        let n = vectors.len();
        let cols = vectors[0].len();
        let flat: Vec<f32> = vectors.iter().flatten().copied().collect();
        let mut max_abs = vec![0.0f64; cols];
        let mut sum_abs = vec![0.0f64; cols];
        for v in vectors {
            for (j, &x) in v.iter().enumerate() {
                let a = f64::from(x).abs();
                max_abs[j] = max_abs[j].max(a);
                sum_abs[j] += a;
            }
        }
        Calibration {
            n,
            cols,
            max_abs,
            mean_abs: sum_abs.into_iter().map(|s| s / n as f64).collect(),
            gram: super::linalg::gram(&flat, n, cols),
        }
    }
}

/// A row-major matrix stored in `f` with R7b's layout (MXFP4 blocks along
/// each row; NVFP4 one tensor, blocks of 16 along each row) and decoded.
pub fn store(f: Micro, cols: usize, w: &[f32]) -> Vec<f32> {
    match f {
        Micro::Mxfp4 => w
            .chunks(cols)
            .flat_map(|row| crate::precision::micro::store(f, row))
            .collect(),
        Micro::Nvfp4 => {
            assert_eq!(cols % f.block(), 0, "NVFP4 rows must be whole blocks");
            crate::precision::micro::store(f, w)
        }
    }
}

/// `Q(W · S) · S⁻¹` for per-column scales `s` (binary32): the product is
/// rounded once to binary32 before storage, the quotient once after.
fn scaled(f: Micro, cols: usize, w: &[f32], s: &[f32]) -> Vec<f32> {
    let moved: Vec<f32> = w.iter().enumerate().map(|(i, &v)| v * s[i % cols]).collect();
    store(f, cols, &moved)
        .into_iter()
        .enumerate()
        .map(|(i, v)| v / s[i % cols])
        .collect()
}

/// The scale-migration scales: `fl32(sqrt(max |x_j| ÷ max |W_·j|))`, or 1
/// where either maximum is zero.
pub fn migration_scales(rows: usize, cols: usize, w: &[f32], c: &Calibration) -> Vec<f32> {
    let mut wmax = vec![0.0f64; cols];
    for r in 0..rows {
        for (j, m) in wmax.iter_mut().enumerate() {
            *m = m.max(f64::from(w[r * cols + j]).abs());
        }
    }
    (0..cols)
        .map(|j| {
            if c.max_abs[j] == 0.0 || wmax[j] == 0.0 {
                1.0
            } else {
                (c.max_abs[j] / wmax[j]).sqrt() as f32
            }
        })
        .collect()
}

/// The scale-search scales for exponent `tenths ÷ 10`: `(mean |x_j|)^α`
/// through the crate's `exp` and `ln`, divided by `sqrt(max · min)`; 1 for
/// a channel that is always zero.
pub fn search_scales(c: &Calibration, tenths: u32) -> Vec<f32> {
    let alpha = f64::from(tenths) / 10.0;
    let raw: Vec<f64> = c
        .mean_abs
        .iter()
        .map(|&m| if m == 0.0 { 1.0 } else { exp(alpha * ln(m)) })
        .collect();
    let (lo, hi) = raw
        .iter()
        .fold((f64::INFINITY, 0.0f64), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let norm = (lo * hi).sqrt();
    raw.into_iter().map(|v| (v / norm) as f32).collect()
}

/// `Σ ‖(Ŵ − W) x‖²` over the vectors behind `gram`.
pub fn output_error(rows: usize, cols: usize, w: &[f32], effective: &[f32], gram: &[f64]) -> f64 {
    let d: Vec<f64> = effective
        .iter()
        .zip(w)
        .map(|(&a, &b)| f64::from(a) - f64::from(b))
        .collect();
    quad_trace(&d, rows, cols, gram)
}

/// The scale search: the effective matrix of the best exponent, and that
/// exponent in tenths (the smallest on a tie).
pub fn scale_search(f: Micro, rows: usize, cols: usize, w: &[f32], c: &Calibration) -> (Vec<f32>, u32) {
    let mut best: Option<(f64, u32, Vec<f32>)> = None;
    for tenths in SEARCH_TENTHS {
        let e = scaled(f, cols, w, &search_scales(c, tenths));
        let err = output_error(rows, cols, w, &e, &c.gram);
        if best.as_ref().map_or(true, |b| err < b.0) {
            best = Some((err, tenths, e));
        }
    }
    let (_, tenths, e) = best.expect("at least one exponent");
    (e, tenths)
}

/// The size of the Hadamard blocks for `cols` columns.
pub fn hadamard_block(cols: usize) -> usize {
    (1usize << cols.trailing_zeros()).min(256)
}

/// Each row's columns rotated in blocks by the orthonormal Walsh–Hadamard
/// matrix (which is its own transpose and inverse), in binary64.
fn rotate(cols: usize, w: &[f64], flip: bool) -> Vec<f64> {
    let block = hadamard_block(cols);
    let norm = (block as f64).sqrt();
    let mut out = w.to_vec();
    for row in out.chunks_mut(cols) {
        for part in row.chunks_mut(block) {
            fwht(part, flip);
            for v in part.iter_mut() {
                *v /= norm;
            }
        }
    }
    out
}

fn hadamard(f: Micro, cols: usize, w: &[f32], flip: bool) -> Vec<f32> {
    let wide: Vec<f64> = w.iter().map(|&v| f64::from(v)).collect();
    let rotated: Vec<f32> = rotate(cols, &wide, flip).into_iter().map(|v| v as f32).collect();
    let stored: Vec<f64> = store(f, cols, &rotated).into_iter().map(f64::from).collect();
    rotate(cols, &stored, flip).into_iter().map(|v| v as f32).collect()
}

/// The fixed scale of every element (row-major), from the round-to-nearest
/// conversion of `w`: `2^e` for MXFP4, `b · g` for NVFP4 (exact in
/// binary64), and NVFP4's tensor scale.
fn element_scales(f: Micro, cols: usize, w: &[f32]) -> (Vec<f64>, f64) {
    match f {
        Micro::Mxfp4 => (
            w.chunks(cols)
                .flat_map(|row| row.chunks(f.block()))
                .flat_map(|c| std::iter::repeat(decode_ue8m0(MxBlock::new(c).scale)).take(c.len()))
                .collect(),
            1.0,
        ),
        Micro::Nvfp4 => {
            let t = NvTensor::new(w);
            let g = f64::from(t.global);
            (
                t.blocks
                    .iter()
                    .flat_map(|b| std::iter::repeat(narrow::decode(Narrow::E4M3, b.scale) * g).take(b.elems.len()))
                    .collect(),
                g,
            )
        }
    }
}

/// The E2M1 value nearest to `q` in binary64 (ties to the even pattern),
/// saturating at ±6. Used only where the input is already a binary64
/// working value (the compensated weights).
pub fn nearest_e2m1(q: f64) -> f64 {
    let mag = q.abs();
    let mut best = 0u8;
    for raw in 1..8u8 {
        let (d, b) = ((decode_e2m1(raw) - mag).abs(), (decode_e2m1(best) - mag).abs());
        if d < b || (d == b && raw & 1 == 0) {
            best = raw;
        }
    }
    decode_e2m1(best).copysign(q)
}

/// Error compensation; with `propagate` false the columns are quantized
/// independently (the planted bug). Returns the element values (multiples
/// of ½, before scaling) and the effective matrix.
fn compensate(
    f: Micro,
    rows: usize,
    cols: usize,
    w: &[f32],
    c: &Calibration,
    propagate: bool,
) -> Result<(Vec<f64>, Vec<f32>), String> {
    let (scales, _) = element_scales(f, cols, w);
    let mut h: Vec<f64> = c.gram.iter().map(|&v| v / c.n as f64).collect();
    let mean_diag = (0..cols).map(|j| h[j * cols + j]).sum::<f64>() / cols as f64;
    for j in 0..cols {
        h[j * cols + j] += DAMPING * mean_diag;
    }
    let mut hinv = spd_inverse(&h, cols)?;
    let mut work: Vec<f64> = w.iter().map(|&v| f64::from(v)).collect();
    let mut elements = vec![0.0f64; rows * cols];
    for j in 0..cols {
        let pivot = hinv[j * cols + j];
        for r in 0..rows {
            let i = r * cols + j;
            let s = scales[i];
            let q = if s == 0.0 { 0.0 } else { nearest_e2m1(work[i] / s) };
            elements[i] = q;
            if propagate {
                let err = (work[i] - q * s) / pivot;
                for k in j + 1..cols {
                    work[r * cols + k] -= err * hinv[j * cols + k];
                }
            }
        }
        // Remove column j from the inverse (the trailing block is the
        // inverse of the Hessian without the quantized columns).
        for a in j + 1..cols {
            let factor = hinv[a * cols + j] / pivot;
            if factor != 0.0 {
                for b in j + 1..cols {
                    hinv[a * cols + b] -= factor * hinv[j * cols + b];
                }
            }
        }
    }
    // `q · s` is exact for MXFP4 and at most 30 bits for NVFP4: one rounding.
    let effective = elements.iter().zip(&scales).map(|(&q, &s)| (q * s) as f32).collect();
    Ok((elements, effective))
}

/// What a method produced for one matrix.
#[derive(Clone, Debug)]
pub struct Quantized {
    /// The effective matrix, row-major.
    pub effective: Vec<f32>,
    /// `scale-search` only: the chosen exponent in tenths.
    pub search_tenths: Option<u32>,
}

/// Apply `method` to a row-major `rows × cols` matrix.
pub fn quantize(
    method: Method,
    f: Micro,
    rows: usize,
    cols: usize,
    w: &[f32],
    c: &Calibration,
) -> Result<Quantized, String> {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(c.cols, cols);
    let plain = |effective| Quantized {
        effective,
        search_tenths: None,
    };
    Ok(match method {
        Method::Rtn => plain(store(f, cols, w)),
        Method::ScaleMigration => plain(scaled(f, cols, w, &migration_scales(rows, cols, w, c))),
        Method::ScaleSearch => {
            let (effective, tenths) = scale_search(f, rows, cols, w, c);
            Quantized {
                effective,
                search_tenths: Some(tenths),
            }
        }
        Method::Compensation => plain(compensate(f, rows, cols, w, c, true)?.1),
        Method::Hadamard => plain(hadamard(f, cols, w, false)),
    })
}

/// The compensation's element values for a matrix (for the vector check).
pub fn compensation_elements(
    f: Micro,
    rows: usize,
    cols: usize,
    w: &[f32],
    c: &Calibration,
) -> Result<Vec<f64>, String> {
    Ok(compensate(f, rows, cols, w, c, true)?.0)
}

/// Deliberate bugs for the planted-bug tests (`planted-bugs` builds only).
#[cfg(feature = "planted-bugs")]
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantMutation {
    /// The compensation never spreads a column's error.
    NoPropagation,
    /// The Hadamard butterfly has a wrong sign.
    FlippedButterfly,
}

#[cfg(feature = "planted-bugs")]
#[doc(hidden)]
pub fn compensation_elements_planted(
    f: Micro,
    rows: usize,
    cols: usize,
    w: &[f32],
    c: &Calibration,
) -> Result<Vec<f64>, String> {
    Ok(compensate(f, rows, cols, w, c, false)?.0)
}

#[cfg(feature = "planted-bugs")]
#[doc(hidden)]
pub fn hadamard_planted(f: Micro, cols: usize, w: &[f32]) -> Vec<f32> {
    hadamard(f, cols, w, true)
}

/// The unnormalized transform of a vector, for the vector check.
pub fn hadamard_transform(x: &[f64], flip: bool) -> Vec<f64> {
    let mut out = x.to_vec();
    fwht(&mut out, flip);
    out
}

fn hex32(text: &str) -> Result<f32, String> {
    u32::from_str_radix(text, 16)
        .map(f32::from_bits)
        .map_err(|e| format!("{text}: {e}"))
}

/// Compare with the Python reference (`tests/vectors/quant.txt`,
/// `scripts/gen_quant_vectors.py`):
///
/// * `fwht <n> <x>… <y>…`: the unnormalized transform of binary32 inputs,
///   exact integers-over-powers-of-two in the reference (`y` as binary64
///   hex);
/// * `mig <rows> <cols> <n> <w>… <x>… <s>…`: the scale-migration scales
///   (binary32 hex);
/// * `comp <rows> <cols> <n> <w>… <x>… <elements>`: the MXFP4
///   error-compensation elements from exact rational arithmetic, one hex
///   pattern digit per element, row-major.
///
/// Returns the records checked as (fwht, mig, comp).
pub fn vector_check(
    text: &str,
    transform: impl Fn(&[f64]) -> Vec<f64>,
    elements: impl Fn(usize, usize, &[f32], &Calibration) -> Result<Vec<f64>, String>,
) -> Result<(usize, usize, usize), String> {
    let mut counts = (0, 0, 0);
    for line in text.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        let int = |s: &str| s.parse::<usize>().map_err(|_| format!("bad count `{s}`"));
        let floats = |from: usize, n: usize| {
            f[from..from + n]
                .iter()
                .map(|s| hex32(s))
                .collect::<Result<Vec<_>, _>>()
        };
        match f.first().copied() {
            Some("fwht") => {
                let n = int(f[1])?;
                let x: Vec<f64> = floats(2, n)?.into_iter().map(f64::from).collect();
                let want = f[2 + n..2 + 2 * n]
                    .iter()
                    .map(|s| {
                        u64::from_str_radix(s, 16)
                            .map(f64::from_bits)
                            .map_err(|e| e.to_string())
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if transform(&x) != want {
                    return Err(format!("fwht of {n} values differs"));
                }
                counts.0 += 1;
            }
            Some("mig") | Some("comp") => {
                let (rows, cols, n) = (int(f[1])?, int(f[2])?, int(f[3])?);
                let w = floats(4, rows * cols)?;
                let x = floats(4 + rows * cols, n * cols)?;
                let c = Calibration::new(&x.chunks(cols).map(<[f32]>::to_vec).collect::<Vec<_>>());
                let at = 4 + rows * cols + n * cols;
                if f[0] == "mig" {
                    let want = floats(at, cols)?;
                    let got = migration_scales(rows, cols, &w, &c);
                    if got.iter().zip(&want).any(|(a, b)| a.to_bits() != b.to_bits()) {
                        return Err(format!("mig {rows}×{cols}: scales differ"));
                    }
                    counts.1 += 1;
                } else {
                    let want: Vec<f64> = f[at]
                        .chars()
                        .map(|ch| ch.to_digit(16).map(|d| decode_e2m1(d as u8)).ok_or("bad pattern"))
                        .collect::<Result<_, _>>()?;
                    let got = elements(rows, cols, &w, &c)?;
                    let same = got.len() == want.len() && got.iter().zip(&want).all(|(a, b)| a == b);
                    if !same {
                        let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                        return Err(format!("comp {rows}×{cols}: {differing} elements differ"));
                    }
                    counts.2 += 1;
                }
            }
            _ => {}
        }
    }
    Ok(counts)
}
