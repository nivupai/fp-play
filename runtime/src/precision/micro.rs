//! FP4 (E2M1) elements with block scales: MXFP4 and NVFP4.
//!
//! # Formats
//!
//! * **E2M1** (OCP FP4): 1 sign, 2 exponent (bias 1), 1 fraction bit.
//!   One subnormal magnitude; no infinities and no NaNs. The eight
//!   magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4 and 6.
//! * **UE8M0** (OCP MX scale, called E8M0 before MX v1.1): an unsigned
//!   8-bit exponent with bias 127, value `2^(raw − 127)` for raw 0…254;
//!   0xff is NaN. No zero and no infinity.
//! * **MXFP4** (OCP MX): blocks of 32 E2M1 elements, each block with one
//!   UE8M0 scale. 4.25 bits per element.
//! * **NVFP4**: blocks of 16 E2M1 elements, each block with one FP8 E4M3
//!   scale ([`super::narrow`]), and one binary32 scale for the whole
//!   tensor. 4.5 bits per element plus 32 bits per tensor.
//!
//! # MXFP4 conversion (OCP MX v1.1, section 6.3, with expAdj = 0)
//!
//! For a block V of binary32 values, `X = 2^(floor(log2(max |V_i|)) − 2)`
//! (2 is E2M1's largest exponent), clamped to 2⁻¹²⁷ … 2¹²⁷. Each element is
//! `P_i = Q(V_i ÷ X)`: the exact quotient rounded once to nearest, ties to
//! even, and clamped to ±6. The largest element lands in [4, 8), so values
//! in (6, 8) saturate: that is the format's rule, not a bug. The cases the
//! specification leaves to the implementation are decided here as: an
//! all-zero block gets X = 2⁰; a block with a NaN or an infinity gets
//! X = NaN and every element +0 (the block decodes as NaN).
//!
//! # NVFP4 conversion
//!
//! The two-level procedure of "Pretraining Large Language Models with
//! NVFP4" (arXiv:2509.25149, appendix B), with every intermediate exact so
//! that each stored quantity is rounded exactly once:
//!
//! * tensor scale `g = fl32(absmax ÷ 2688)` (2688 = 6 × 448; the paper's
//!   `s_dec`); 1 for an all-zero tensor; the smallest subnormal if the
//!   quotient underflows to zero;
//! * block scale `b = Q_E4M3((absmax_b ÷ 6) ÷ g)`, the exact quotient
//!   rounded once to nearest even and clamped to 448;
//! * element `q_i = Q_E2M1(x_i ÷ (b · g))`, the exact quotient rounded once
//!   to nearest even and clamped to ±6.
//!
//! The paper computes these with binary32 intermediates and does not say
//! how they round; this module does not model that. A block whose scale
//! rounds to zero (its largest element is below about 2⁻¹⁰ · 6 ÷ 2688 of the
//! tensor's) stores signed zeros: the block is lost. A tensor with a NaN or
//! an infinity gets `g = NaN`, every block scale NaN (0x7f) and every
//! element +0.
//!
//! # Decoding
//!
//! MXFP4: `P_i · X`, exact in binary32 for every block produced from
//! binary32 input. NVFP4: `fl32(q_i · b · g)`, the exact product rounded
//! once.
//!
//! `tests/micro.rs` checks all 16 E2M1 and all 256 UE8M0 patterns against
//! an independent table, every midpoint between adjacent E2M1 values, and
//! whole blocks and tensors (scales, element patterns and decoded bits)
//! against independent Python `Fraction` vectors
//! (`scripts/gen_micro_vectors.py`).

use super::narrow::{self, parts, pow2, Narrow};

/// A 4-bit block-scaled format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Micro {
    Mxfp4,
    Nvfp4,
}

impl Micro {
    pub const ALL: [Micro; 2] = [Micro::Mxfp4, Micro::Nvfp4];

    pub const fn name(self) -> &'static str {
        match self {
            Micro::Mxfp4 => "mxfp4",
            Micro::Nvfp4 => "nvfp4",
        }
    }

    /// Elements per block.
    pub const fn block(self) -> usize {
        match self {
            Micro::Mxfp4 => 32,
            Micro::Nvfp4 => 16,
        }
    }

    /// Stored bits for `n` elements: 4 per element, 8 per block (the last
    /// block may be short), and NVFP4's 32-bit tensor scale.
    pub const fn stored_bits(self, n: usize) -> usize {
        let blocks = n.div_ceil(self.block());
        let tensor = match self {
            Micro::Mxfp4 => 0,
            Micro::Nvfp4 => 32,
        };
        4 * n + 8 * blocks + tensor
    }
}

/// The largest E2M1 magnitude.
pub const E2M1_MAX: f64 = 6.0;

/// The value of an E2M1 pattern (0…15).
pub fn decode_e2m1(raw: u8) -> f64 {
    assert!(raw < 16, "E2M1 patterns are 4 bits");
    let sign = if raw & 8 != 0 { -1.0 } else { 1.0 };
    let field = i32::from((raw >> 1) & 3);
    let frac = f64::from(raw & 1);
    let mag = if field == 0 {
        frac * 0.5
    } else {
        (1.0 + frac * 0.5) * pow2(field - 1)
    };
    sign * mag
}

/// The E2M1 pattern of a value of the format (±0 kept). Panics if `v` is
/// not a value of the format.
pub fn encode_e2m1(v: f64) -> u8 {
    let sign = if v.is_sign_negative() { 8u8 } else { 0 };
    let raw = (0..8u8)
        .find(|&r| decode_e2m1(r) == v.abs())
        .unwrap_or_else(|| panic!("{v} is not an E2M1 value"));
    sign | raw
}

/// The value of a UE8M0 pattern: `2^(raw − 127)`, NaN for 0xff.
pub fn decode_ue8m0(raw: u8) -> f64 {
    if raw == 0xff {
        f64::NAN
    } else {
        pow2(i32::from(raw) - 127)
    }
}

/// The grids `round_ratio` rounds onto.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Grid {
    E2M1,
    E4M3,
}

impl Grid {
    /// (fraction bits, smallest normal exponent, largest magnitude).
    const fn shape(self) -> (i32, i32, f64) {
        match self {
            Grid::E2M1 => (1, 0, 6.0),
            Grid::E4M3 => (3, -6, 448.0),
        }
    }
}

/// How a quotient is rounded: to nearest, ties to even, unless a planted
/// bug sets a flag (`planted-bugs` builds only).
#[derive(Clone, Copy, Default)]
struct Rule {
    ties_away: bool,
    truncate: bool,
}

/// Conversion options (planted bugs flip these in `planted-bugs` builds).
#[derive(Clone, Copy, Default)]
struct Options {
    element: Rule,
    nv_scale: Rule,
    mx_ceil_exponent: bool,
}

/// `(num ÷ den) · 2^exp` rounded once onto `grid` and clamped to its largest
/// magnitude. `num` is positive and below 2²⁴, `den` positive and below 2⁴⁸
/// (the shifts below then stay far inside 128 bits).
fn round_ratio(num: u128, den: u128, exp: i32, grid: Grid, rule: Rule) -> f64 {
    assert!(num > 0 && den > 0 && num < 1 << 24 && den < 1 << 48);
    let (m, emin, max) = grid.shape();
    let bits = |v: u128| 127 - v.leading_zeros() as i32;
    let k = bits(num) - bits(den);
    let below = if k >= 0 { num < den << k } else { num << -k < den };
    // e = floor(log2 of the value).
    let e = k - i32::from(below) + exp;
    if e > 20 {
        return max;
    }
    let lsb = e.max(emin) - m;
    // Below half of the smallest quantum (strictly: the value is < 2^(e + 1)).
    if e < lsb - 1 {
        return 0.0;
    }
    let sh = exp - lsb;
    let (num, den) = if sh >= 0 { (num << sh, den) } else { (num, den << -sh) };
    let (mut n, r) = (num / den, num % den);
    let up = match (2 * r).cmp(&den) {
        _ if rule.truncate => false,
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => rule.ties_away || n % 2 == 1,
    };
    n += u128::from(up);
    (n as f64 * pow2(lsb)).min(max)
}

/// `Q(w ÷ s)` on the E2M1 grid: the exact quotient of two binary32 values
/// rounded once to nearest even and clamped to ±6. `s` must be finite and
/// positive; `w` must be finite.
pub fn quantize_e2m1(w: f32, s: f32) -> f64 {
    element(w, s, Rule::default())
}

fn element(w: f32, s: f32, rule: Rule) -> f64 {
    assert!(s.is_finite() && s > 0.0, "scale must be finite and positive");
    assert!(w.is_finite(), "element must be finite");
    let (mw, ew) = parts(w);
    let (ms, es) = parts(s);
    signed(
        w,
        if mw == 0 {
            0.0
        } else {
            round_ratio(mw, ms, ew - es, Grid::E2M1, rule)
        },
    )
}

fn signed(like: f32, mag: f64) -> f64 {
    if like.is_sign_negative() {
        -mag
    } else {
        mag
    }
}

/// The largest magnitude of a slice, or `None` if an element is NaN or infinite.
fn absmax(x: &[f32]) -> Option<f32> {
    let mut a = 0.0f32;
    for &v in x {
        if !v.is_finite() {
            return None;
        }
        a = a.max(v.abs());
    }
    Some(a)
}

/// One MXFP4 block: a UE8M0 scale pattern and up to 32 E2M1 patterns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MxBlock {
    pub scale: u8,
    pub elems: Vec<u8>,
}

impl MxBlock {
    /// Convert up to 32 binary32 values (see the module documentation).
    pub fn new(x: &[f32]) -> MxBlock {
        mx_block(x, Options::default())
    }

    /// The exact value of every element (NaN if the scale is NaN).
    pub fn values(&self) -> Vec<f64> {
        let x = decode_ue8m0(self.scale);
        self.elems.iter().map(|&p| decode_e2m1(p) * x).collect()
    }
}

fn mx_block(x: &[f32], o: Options) -> MxBlock {
    assert!(!x.is_empty() && x.len() <= Micro::Mxfp4.block());
    let Some(a) = absmax(x) else {
        return MxBlock {
            scale: 0xff,
            elems: vec![0; x.len()],
        };
    };
    let exponent = if a == 0.0 {
        0
    } else {
        let (m, e) = parts(a);
        let top = 127 - m.leading_zeros() as i32;
        let floor = top + e;
        let log = if o.mx_ceil_exponent && m != 1 << top {
            floor + 1
        } else {
            floor
        };
        (log - 2).clamp(-127, 127)
    };
    let elems = x
        .iter()
        .map(|&v| {
            let (mv, ev) = parts(v);
            let mag = if mv == 0 {
                0.0
            } else {
                round_ratio(mv, 1, ev - exponent, Grid::E2M1, o.element)
            };
            encode_e2m1(signed(v, mag))
        })
        .collect();
    MxBlock {
        scale: (exponent + 127) as u8,
        elems,
    }
}

/// Convert a slice to MXFP4 in blocks of 32 (the last block may be short).
pub fn mxfp4(x: &[f32]) -> Vec<MxBlock> {
    x.chunks(Micro::Mxfp4.block()).map(MxBlock::new).collect()
}

/// One NVFP4 block: an E4M3 scale pattern and up to 16 E2M1 patterns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NvBlock {
    pub scale: u8,
    pub elems: Vec<u8>,
}

/// An NVFP4 tensor: the binary32 tensor scale and its blocks.
#[derive(Clone, Debug)]
pub struct NvTensor {
    pub global: f32,
    pub blocks: Vec<NvBlock>,
}

impl NvTensor {
    /// Convert a slice in blocks of 16 (the last block may be short).
    pub fn new(x: &[f32]) -> NvTensor {
        nvfp4(x, Options::default())
    }

    /// Every element decoded to binary32: `fl32(q · b · g)`.
    pub fn values(&self) -> Vec<f32> {
        let g = f64::from(self.global);
        self.blocks
            .iter()
            .flat_map(|block| {
                let b = narrow::decode(Narrow::E4M3, block.scale);
                // q · b has at most 6 significant bits and g at most 24:
                // the binary64 product is exact, the cast rounds once.
                block.elems.iter().map(move |&p| (decode_e2m1(p) * b * g) as f32)
            })
            .collect()
    }

    /// Blocks whose scale is zero although the tensor is not all zeros.
    pub fn zero_scale_blocks(&self) -> usize {
        self.blocks.iter().filter(|b| b.scale & 0x7f == 0).count()
    }
}

fn nvfp4(x: &[f32], o: Options) -> NvTensor {
    let size = Micro::Nvfp4.block();
    let Some(a) = absmax(x) else {
        return NvTensor {
            global: f32::NAN,
            blocks: x
                .chunks(size)
                .map(|c| NvBlock {
                    scale: 0x7f,
                    elems: vec![0; c.len()],
                })
                .collect(),
        };
    };
    let global = if a == 0.0 {
        1.0
    } else {
        // One correctly rounded binary32 division.
        let g = a / 2688.0;
        if g == 0.0 {
            f32::from_bits(1)
        } else {
            g
        }
    };
    let (mg, eg) = parts(global);
    let blocks = x
        .chunks(size)
        .map(|c| {
            let ab = absmax(c).expect("finite");
            let b = if ab == 0.0 {
                0.0
            } else {
                let (mb, eb) = parts(ab);
                round_ratio(mb, 6 * mg, eb - eg, Grid::E4M3, o.nv_scale)
            };
            // b = nb · 2⁻⁹ with nb an integer (every E4M3 value is a multiple of 2⁻⁹).
            let nb = (b * 512.0) as u128;
            let elems = c
                .iter()
                .map(|&v| {
                    let (mv, ev) = parts(v);
                    let mag = if mv == 0 || nb == 0 {
                        0.0
                    } else {
                        round_ratio(mv, nb * mg, ev - eg + 9, Grid::E2M1, o.element)
                    };
                    encode_e2m1(signed(v, mag))
                })
                .collect();
            NvBlock {
                scale: narrow::encode(Narrow::E4M3, b),
                elems,
            }
        })
        .collect();
    NvTensor { global, blocks }
}

/// A slice stored in `f` and decoded back to binary32 (NaN where the
/// stored block or tensor is NaN).
pub fn store(f: Micro, x: &[f32]) -> Vec<f32> {
    match f {
        Micro::Mxfp4 => mxfp4(x)
            .iter()
            .flat_map(|b| b.values().into_iter().map(|v| v as f32))
            .collect(),
        Micro::Nvfp4 => NvTensor::new(x).values(),
    }
}

/// Deliberate bugs for the planted-bug tests (`planted-bugs` builds only).
#[cfg(feature = "planted-bugs")]
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MicroMutation {
    /// Exact element ties round away from zero instead of to even.
    TiesAwayFromZero,
    /// The MXFP4 scale uses ceil(log2 absmax) instead of floor.
    MxCeilExponent,
    /// The NVFP4 block scale is truncated instead of rounded to nearest.
    NvScaleTruncates,
}

#[cfg(feature = "planted-bugs")]
fn planted(m: MicroMutation) -> Options {
    Options {
        element: Rule {
            ties_away: m == MicroMutation::TiesAwayFromZero,
            truncate: false,
        },
        nv_scale: Rule {
            ties_away: false,
            truncate: m == MicroMutation::NvScaleTruncates,
        },
        mx_ceil_exponent: m == MicroMutation::MxCeilExponent,
    }
}

#[cfg(feature = "planted-bugs")]
#[doc(hidden)]
pub fn quantize_e2m1_planted(w: f32, s: f32, m: MicroMutation) -> f64 {
    element(w, s, planted(m).element)
}

#[cfg(feature = "planted-bugs")]
#[doc(hidden)]
pub fn mx_block_planted(x: &[f32], m: MicroMutation) -> MxBlock {
    mx_block(x, planted(m))
}

#[cfg(feature = "planted-bugs")]
#[doc(hidden)]
pub fn nvfp4_planted(x: &[f32], m: MicroMutation) -> NvTensor {
    nvfp4(x, planted(m))
}

/// The eight non-negative E2M1 values in increasing order.
pub fn positive_values() -> Vec<f64> {
    (0..8u8).map(decode_e2m1).collect()
}

/// The exhaustive midpoint check: for every pair of adjacent non-negative
/// E2M1 values the exact midpoint goes to the even pattern, the binary32
/// values just below and above it go down and up, each in both signs, with
/// scales 1, 2⁻³ and 3 · 2⁻⁵; everything at or above 6 saturates.
/// `quantizer` is [`quantize_e2m1`] (or a planted variant). Returns the
/// number of cases checked.
pub fn midpoint_check(quantizer: impl Fn(f32, f32) -> f64) -> Result<usize, String> {
    let grid = positive_values();
    let mut checked = 0;
    let mut expect = |w: f32, s: f32, want: f64| {
        for sign in [1.0f32, -1.0] {
            let got = quantizer(sign * w, s);
            let want = f64::from(sign) * want;
            if got.to_bits() != want.to_bits() {
                return Err(format!("Q({} / {s}) = {got}, expected {want}", sign * w));
            }
            checked += 1;
        }
        Ok(())
    };
    for s in [1.0f32, 0.125, 0.09375] {
        for pair in grid.windows(2) {
            let (lo, hi) = (pair[0], pair[1]);
            let mid = (lo + hi) / 2.0;
            let tie = if encode_e2m1(lo) & 1 == 0 { lo } else { hi };
            let m = (mid * f64::from(s)) as f32;
            assert_eq!(f64::from(m), mid * f64::from(s), "midpoints are binary32 values");
            expect(m, s, tie)?;
            expect(f32::from_bits(m.to_bits() - 1), s, lo)?;
            expect(f32::from_bits(m.to_bits() + 1), s, hi)?;
        }
        for w in [6.0, 6.5, 7.0, 7.5, 8.0, 1e30] {
            expect((w * f64::from(s)) as f32, s, E2M1_MAX)?;
        }
    }
    Ok(checked)
}

fn hex32(text: &str) -> Result<f32, String> {
    u32::from_str_radix(text, 16)
        .map(f32::from_bits)
        .map_err(|e| format!("{text}: {e}"))
}

fn patterns(text: &str) -> Result<Vec<u8>, String> {
    text.chars()
        .map(|c| c.to_digit(16).map(|d| d as u8).ok_or(format!("bad pattern {c}")))
        .collect()
}

/// Compare with the Python `Fraction` vectors (`tests/vectors/micro.txt`):
///
/// * `e <w> <s> <pattern>`: `Q(w ÷ s)` on the E2M1 grid;
/// * `mx <k> <x>… <scale> <patterns> <decoded>…`: one MXFP4 block;
/// * `nv <n> <x>… <global> <blocks> (<scale> <patterns>)… <decoded>…`: one
///   NVFP4 tensor.
///
/// Binary32 values and scales are raw patterns in hex; `<patterns>` is one
/// hex digit per element. Returns the records checked as (e, mx, nv).
pub fn vector_check(
    text: &str,
    element: impl Fn(f32, f32) -> f64,
    mx: impl Fn(&[f32]) -> MxBlock,
    nv: impl Fn(&[f32]) -> NvTensor,
) -> Result<(usize, usize, usize), String> {
    let mut counts = (0, 0, 0);
    for line in text.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        let bad = |what: &str| format!("`{line}`: {what}");
        match f.first().copied() {
            Some("e") => {
                let got = encode_e2m1(element(hex32(f[1])?, hex32(f[2])?));
                if vec![got] != patterns(f[3])? {
                    return Err(bad(&format!("got pattern {got:x}")));
                }
                counts.0 += 1;
            }
            Some("mx") => {
                let k: usize = f[1].parse().map_err(|_| bad("bad count"))?;
                let x = f[2..2 + k].iter().map(|s| hex32(s)).collect::<Result<Vec<_>, _>>()?;
                let block = mx(&x);
                let scale = u8::from_str_radix(f[2 + k], 16).map_err(|e| e.to_string())?;
                if block.scale != scale || block.elems != patterns(f[3 + k])? {
                    return Err(bad(&format!("got {block:x?}")));
                }
                let decoded: Vec<u32> = block.values().iter().map(|&v| (v as f32).to_bits()).collect();
                let want = f[4 + k..4 + 2 * k]
                    .iter()
                    .map(|s| hex32(s).map(f32::to_bits))
                    .collect::<Result<Vec<_>, _>>()?;
                if !same_bits(&decoded, &want) {
                    return Err(bad(&format!("decoded {decoded:x?}")));
                }
                counts.1 += 1;
            }
            Some("nv") => {
                let n: usize = f[1].parse().map_err(|_| bad("bad count"))?;
                let x = f[2..2 + n].iter().map(|s| hex32(s)).collect::<Result<Vec<_>, _>>()?;
                let t = nv(&x);
                let global = hex32(f[2 + n])?;
                let blocks: usize = f[3 + n].parse().map_err(|_| bad("bad block count"))?;
                if !same_bits(&[t.global.to_bits()], &[global.to_bits()]) || t.blocks.len() != blocks {
                    return Err(bad(&format!("got global {:08x}", t.global.to_bits())));
                }
                for (i, block) in t.blocks.iter().enumerate() {
                    let scale = u8::from_str_radix(f[4 + n + 2 * i], 16).map_err(|e| e.to_string())?;
                    if block.scale != scale || block.elems != patterns(f[5 + n + 2 * i])? {
                        return Err(bad(&format!("block {i}: got {block:x?}")));
                    }
                }
                let at = 4 + n + 2 * blocks;
                let decoded: Vec<u32> = t.values().iter().map(|v| v.to_bits()).collect();
                let want = f[at..at + n]
                    .iter()
                    .map(|s| hex32(s).map(f32::to_bits))
                    .collect::<Result<Vec<_>, _>>()?;
                if !same_bits(&decoded, &want) {
                    return Err(bad(&format!("decoded {decoded:x?}")));
                }
                counts.2 += 1;
            }
            _ => {}
        }
    }
    Ok(counts)
}

/// Equal raw patterns, with every NaN equal to every other NaN.
fn same_bits(got: &[u32], want: &[u32]) -> bool {
    let nan = |b: u32| f32::from_bits(b).is_nan();
    got.len() == want.len() && got.iter().zip(want).all(|(&g, &w)| g == w || (nan(g) && nan(w)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;

    /// `round_ratio` on the E4M3 grid agrees with the separately written
    /// FP8 quantizer of [`narrow`] on random binary32 quotients.
    #[test]
    fn e4m3_rounding_agrees_with_the_fp8_quantizer() {
        let mut rng = SplitMix64::new(0x6d69_6372);
        for _ in 0..200_000 {
            let mut draw = |lo: i32, span: u64| {
                let e = (lo + rng.below(span) as i32 + 127) as u32;
                f32::from_bits((e << 23) | (rng.next_u64() as u32 & 0x7f_ffff))
            };
            let (w, s) = (draw(-30, 50), draw(-25, 35));
            let (mw, ew) = parts(w);
            let (ms, es) = parts(s);
            let got = round_ratio(mw, ms, ew - es, Grid::E4M3, Rule::default());
            assert_eq!(got, narrow::quantize(Narrow::E4M3, w, s), "{w:e} / {s:e}");
        }
    }
}
