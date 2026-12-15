//! Dense binary64 linear algebra for R9, in a written operation order.

/// `G = XᵀX` for `n` row vectors of length `cols` (row-major `x`);
/// symmetric, row-major `cols × cols`. Sums run over the vectors in order.
pub fn gram(x: &[f32], n: usize, cols: usize) -> Vec<f64> {
    assert_eq!(x.len(), n * cols);
    let mut g = vec![0.0f64; cols * cols];
    for row in x.chunks(cols) {
        for (i, &a) in row.iter().enumerate() {
            if a == 0.0 {
                continue;
            }
            let a = f64::from(a);
            for (gij, &b) in g[i * cols + i..(i + 1) * cols].iter_mut().zip(&row[i..]) {
                *gij += a * f64::from(b);
            }
        }
    }
    for i in 0..cols {
        for j in 0..i {
            g[i * cols + j] = g[j * cols + i];
        }
    }
    g
}

/// `Σ_r d_rᵀ G d_r` for the rows `d_r` of a row-major `rows × cols`
/// matrix: the sum of `‖D x‖²` over the vectors behind `G`.
pub fn quad_trace(d: &[f64], rows: usize, cols: usize, g: &[f64]) -> f64 {
    assert_eq!(d.len(), rows * cols);
    assert_eq!(g.len(), cols * cols);
    let mut total = 0.0;
    for row in d.chunks(cols) {
        let mut acc = 0.0;
        for (i, &di) in row.iter().enumerate() {
            if di == 0.0 {
                continue;
            }
            let mut inner = 0.0;
            for (&gij, &dj) in g[i * cols..(i + 1) * cols].iter().zip(row) {
                inner += gij * dj;
            }
            acc += di * inner;
        }
        total += acc;
    }
    total
}

/// The inverse of a symmetric positive definite matrix by Cholesky
/// factorization (`A = L Lᵀ`, then `A⁻¹ = L⁻ᵀ L⁻¹`). Errors if a pivot is
/// not positive.
pub fn spd_inverse(a: &[f64], n: usize) -> Result<Vec<f64>, String> {
    assert_eq!(a.len(), n * n);
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if s <= 0.0 {
                    return Err(format!("matrix is not positive definite at pivot {i}"));
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    // M = L⁻¹ (lower triangular), column by column.
    let mut m = vec![0.0f64; n * n];
    for c in 0..n {
        m[c * n + c] = 1.0 / l[c * n + c];
        for i in c + 1..n {
            let mut s = 0.0;
            for k in c..i {
                s -= l[i * n + k] * m[k * n + c];
            }
            m[i * n + c] = s / l[i * n + i];
        }
    }
    // A⁻¹ = Mᵀ M.
    let mut inv = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = 0.0;
            for k in i..n {
                s += m[k * n + i] * m[k * n + j];
            }
            inv[i * n + j] = s;
            inv[j * n + i] = s;
        }
    }
    Ok(inv)
}

/// The in-place Walsh–Hadamard transform of a power-of-two-length slice
/// (unnormalized, natural order): `x ← H x`.
pub fn fwht(x: &mut [f64], flip: bool) {
    let n = x.len();
    assert!(n.is_power_of_two());
    let mut h = 1;
    while h < n {
        for start in (0..n).step_by(2 * h) {
            for i in start..start + h {
                let (a, b) = (x[i], x[i + h]);
                x[i] = a + b;
                // `flip` is the planted bug: a wrong butterfly sign.
                x[i + h] = if flip { b - a } else { a - b };
            }
        }
        h *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;

    #[test]
    fn inverse_times_matrix_is_the_identity() {
        let n = 24;
        let mut rng = SplitMix64::new(0x9a01);
        let x: Vec<f32> = (0..3 * n * n).map(|_| rng.next_normalish() as f32).collect();
        let mut a = gram(&x, 3 * n, n);
        for i in 0..n {
            a[i * n + i] += 0.5;
        }
        let inv = spd_inverse(&a, n).unwrap();
        for i in 0..n {
            for j in 0..n {
                let p: f64 = (0..n).map(|k| a[i * n + k] * inv[k * n + j]).sum();
                assert!((p - f64::from(u8::from(i == j))).abs() < 1e-10, "({i}, {j}) = {p}");
            }
        }
        assert!(spd_inverse(&[1.0, 2.0, 2.0, 1.0], 2).is_err());
    }

    #[test]
    fn quad_trace_is_the_sum_of_squared_outputs() {
        let (rows, cols, n) = (5, 12, 40);
        let mut rng = SplitMix64::new(0x9a02);
        let x: Vec<f32> = (0..n * cols).map(|_| rng.next_normalish() as f32).collect();
        let d: Vec<f64> = (0..rows * cols).map(|_| rng.next_normalish()).collect();
        let direct: f64 = x
            .chunks(cols)
            .map(|v| {
                d.chunks(cols)
                    .map(|r| r.iter().zip(v).map(|(&a, &b)| a * f64::from(b)).sum::<f64>().powi(2))
                    .sum::<f64>()
            })
            .sum();
        let got = quad_trace(&d, rows, cols, &gram(&x, n, cols));
        assert!((got - direct).abs() <= 1e-10 * direct, "{got} against {direct}");
    }
}
