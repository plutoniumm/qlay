//! Wigner and Husimi pictures of one mode, from rho = v v† with v (d, r) row by row.
//! A picture is (len p, len x) and adds up to 1 over dx dp.
// The points of a row read clearer by index.
#![allow(clippy::needless_range_loop)]
use qlay_core::{Err, C};
use rayon::prelude::*;
use std::f64::consts::{PI, SQRT_2};

/// Running values past this are scaled down by it and the scale kept, so hundreds of levels neither overflow nor underflow.
const BIG: f64 = 1e150;

/// W = sum over m = n + k of rho[m, n] (-1)^n <n|D(z)|m> / pi, z = sqrt 2 (x - i p).
pub fn wigner(v: &[C], d: usize, r: usize, x: &[f64], p: &[f64]) -> Result<Vec<f64>, Err> {
    let (rho, sq) = (diagonals(v, d, r)?, roots(d));
    picture(x, p, |xs, p| sum(&rho, &sq, true, xs, p))
}

/// Q = <a|rho|a> / 2 pi, a = (x + i p) / sqrt 2: from rho, or from the columns of v when that is fewer steps.
pub fn husimi(v: &[C], d: usize, r: usize, x: &[f64], p: &[f64]) -> Result<Vec<f64>, Err> {
    let (rho, sq) = (diagonals(v, d, r)?, roots(d));
    if rho.iter().map(Vec::len).sum::<usize>() < d * r {
        return picture(x, p, |xs, p| sum(&rho, &sq, false, xs, p));
    }
    let top = v.chunks(r).rposition(|row| row.iter().any(|v| v.norm() > tiny(d))).map_or(0, |n| n + 1);
    let iq: Vec<f64> = sq.iter().map(|s| 1.0 / s).collect();
    picture(x, p, |xs, p| columns(&v[..top * r], r, &iq, xs, p))
}

/// Elements this small cannot matter: all of them together move a picture by under 1e-13.
fn tiny(d: usize) -> f64 {
    1e-13 / (d * d) as f64
}

fn roots(d: usize) -> Vec<f64> {
    (0..=d).map(|j| (j as f64).sqrt()).collect()
}

/// rho[n + k, n] for each k, each cut after its last element that can matter. Built once, in parallel over k.
fn diagonals(v: &[C], d: usize, r: usize) -> Result<Vec<Vec<C>>, Err> {
    assert_eq!(v.len(), d * r, "v must hold d r numbers");
    let row = |n: usize| &v[n * r..][..r];
    (0..d)
        .into_par_iter()
        .map(|k| {
            qlay_core::go()?;
            let mut e: Vec<C> =
                (0..d - k).map(|n| row(n + k).iter().zip(row(n)).map(|(a, b)| a * b.conj()).sum()).collect();
            e.truncate(e.iter().rposition(|e| e.norm() > tiny(d)).map_or(0, |n| n + 1));
            Ok(e)
        })
        .collect()
}

/// Sum over k of rho's k-th diagonal against a recurrence in n with no factorials, for one row of points.
/// Wigner: s = |z|^2, start |z|^k e^(-s/2) / sqrt(k!), f(n+1) = ((s - 2n - k - 1) f(n) - sqrt(n (n+k)) f(n-1)) / sqrt((n+1)(n+k+1)).
/// Husimi: s = |a|^2, start |a|^k e^(-s) / sqrt(k!), f(n+1) = s f(n) / sqrt((n+1)(n+k+1)). Both carry the phase e^(i k arg(x - i p)).
/// The points are the inner loop, so each step is one pass over the row.
fn sum(rho: &[Vec<C>], sq: &[f64], wig: bool, x: &[f64], p: f64) -> Result<Vec<f64>, Err> {
    let nx = x.len();
    let s: Vec<f64> = x.iter().map(|x| (x * x + p * p) * if wig { 2.0 } else { 0.5 }).collect();
    let (rs, u): (Vec<f64>, Vec<C>) =
        x.iter().zip(&s).map(|(x, s)| (s.sqrt(), C::from_polar(1.0, (-p).atan2(*x)))).unzip();
    // the start of diagonal k is m BIG^e, with m kept between 1/BIG and BIG
    let lc: Vec<f64> = s.iter().map(|s| if wig { -s / 2.0 } else { -*s }).collect();
    let mut e: Vec<f64> = lc.iter().map(|l| (l / BIG.ln()).floor()).collect();
    let mut m: Vec<f64> = lc.iter().zip(&e).map(|(l, e)| (l - e * BIG.ln()).exp()).collect();
    let (mut ph, mut out) = (vec![C::ONE; nx], vec![0.0; nx]);
    let (mut f0, mut f1, mut sr, mut si, mut sc) = (vec![0.0; nx], m.clone(), vec![0.0; nx], vec![0.0; nx], e.clone());
    for (k, rho) in rho.iter().enumerate() {
        qlay_core::go()?;
        if k > 0 {
            for i in 0..nx {
                m[i] *= rs[i] / sq[k];
                ph[i] *= u[i];
                if m[i] > BIG {
                    (m[i], e[i]) = (m[i] / BIG, e[i] + 1.0);
                } else if m[i] < 1.0 / BIG && m[i] > 0.0 {
                    (m[i], e[i]) = (m[i] * BIG, e[i] - 1.0);
                }
            }
        }
        if rho.is_empty() {
            continue;
        }
        f0.fill(0.0);
        sr.fill(0.0);
        si.fill(0.0);
        f1.copy_from_slice(&m);
        sc.copy_from_slice(&e);
        for (n, rho) in rho.iter().enumerate() {
            let b = 1.0 / (sq[n + 1] * sq[n + k + 1]);
            let (a, c) = if wig { (-((2 * n + k + 1) as f64) * b, -sq[n] * sq[n + k] * b) } else { (0.0, 0.0) };
            let (g0, g1, sr, si, s) = (&mut f0[..nx], &f1[..nx], &mut sr[..nx], &mut si[..nx], &s[..nx]);
            for i in 0..nx {
                sr[i] = fma(rho.re, g1[i], sr[i]);
                si[i] = fma(rho.im, g1[i], si[i]);
                g0[i] = fma(fma(s[i], b, a), g1[i], c * g0[i]); // f(n+1) takes the place of f(n-1)
            }
            std::mem::swap(&mut f0, &mut f1);
            if n % 8 == 7 {
                for i in 0..nx {
                    let big = f1[i].abs().max(f0[i].abs()) > BIG;
                    let g = if big { 1.0 / BIG } else { 1.0 };
                    (f0[i], f1[i], sr[i], si[i]) = (f0[i] * g, f1[i] * g, sr[i] * g, si[i] * g);
                    sc[i] += if big { 1.0 } else { 0.0 };
                }
            }
        }
        let w = if k == 0 { 1.0 } else { 2.0 };
        for i in 0..nx {
            let g = if sc[i] == 0.0 { w } else { w * BIG.powi(sc[i] as i32) };
            out[i] += g * (ph[i].re * sr[i] - ph[i].im * si[i]);
        }
    }
    Ok(out.iter().map(|o| o / if wig { PI } else { 2.0 * PI }).collect())
}

/// a b + c, fused where every CPU of the target has it.
#[inline(always)]
fn fma(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// Q from the columns of v: <n|a> = e^(-|a|^2/2) a^n / sqrt(n!) by recurrence, then |<a|column>|^2 summed,
/// a = (x - i p) / sqrt 2. The points are the inner loop here too.
fn columns(v: &[C], r: usize, iq: &[f64], x: &[f64], p: f64) -> Result<Vec<f64>, Err> {
    let nx = x.len();
    let a: Vec<C> = x.iter().map(|x| C::new(*x, -p) / SQRT_2).collect();
    let mut sc: Vec<f64> = a.iter().map(|a| -a.norm_sqr() / 2.0).collect();
    let (mut k, mut acc) = (vec![C::ONE; nx], vec![C::ZERO; r * nx]);
    for (n, row) in v.chunks(r).enumerate() {
        for (acc, v) in acc.chunks_mut(nx).zip(row) {
            for i in 0..nx {
                acc[i] += k[i] * v;
            }
        }
        for i in 0..nx {
            k[i] *= a[i] * iq[n + 1];
        }
        if n % 8 == 7 {
            qlay_core::go()?;
            for i in 0..nx {
                if k[i].l1_norm() > BIG {
                    k[i] /= BIG;
                    sc[i] += BIG.ln();
                    acc.chunks_mut(nx).for_each(|acc| acc[i] /= BIG);
                }
            }
        }
    }
    let g: Vec<f64> = sc.iter().map(|s| s.exp()).collect();
    let mut out = vec![0.0; nx];
    for acc in acc.chunks(nx) {
        for i in 0..nx {
            out[i] += (acc[i].norm() * g[i]).powi(2) / (2.0 * PI);
        }
    }
    Ok(out)
}

/// f on each row p, rows in parallel. Each point is done by one thread in a fixed order, so the numbers are the same
/// on any thread count. f looks at the stop button now and then.
fn picture(x: &[f64], p: &[f64], f: impl Fn(&[f64], f64) -> Result<Vec<f64>, Err> + Sync) -> Result<Vec<f64>, Err> {
    if x.is_empty() {
        return Ok(Vec::new());
    }
    Ok(p.par_iter().map(|&p| f(x, p)).collect::<Result<Vec<_>, Err>>()?.concat())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wigner(v: &[C], d: usize, r: usize, x: &[f64], p: &[f64]) -> Vec<f64> {
        super::wigner(v, d, r, x, p).unwrap()
    }

    fn husimi(v: &[C], d: usize, r: usize, x: &[f64], p: &[f64]) -> Vec<f64> {
        super::husimi(v, d, r, x, p).unwrap()
    }

    type Pic = fn(&[C], usize, usize, &[f64], &[f64]) -> Vec<f64>;

    fn ket(d: usize, n: usize) -> Vec<C> {
        (0..d).map(|i| if i == n { C::ONE } else { C::ZERO }).collect()
    }

    fn grid(n: usize, h: f64) -> Vec<f64> {
        (0..n).map(|i| (i as f64 - (n / 2) as f64) * h).collect()
    }

    #[test]
    fn middle() {
        let at0 = |v: &[C], r| wigner(v, 4, r, &[0.0], &[0.0])[0] * PI;
        assert!((at0(&ket(4, 0), 1) - 1.0).abs() < 1e-12);
        assert!((at0(&ket(4, 1), 1) + 1.0).abs() < 1e-12);
        // 0.8 of ket(0) and 0.2 of ket(1), one per column
        let mix = [0.8f64.sqrt(), 0.0, 0.0, 0.2f64.sqrt(), 0.0, 0.0, 0.0, 0.0].map(C::from);
        assert!((at0(&mix, 2) - 0.6).abs() < 1e-12);
        assert!((husimi(&ket(4, 0), 4, 1, &[0.0], &[0.0])[0] * 2.0 * PI - 1.0).abs() < 1e-12);
        assert!(wigner(&ket(4, 0), 4, 1, &[], &[0.0]).is_empty() && husimi(&ket(4, 0), 4, 1, &[], &[0.0]).is_empty());
    }

    #[test]
    fn coherent() {
        // at d = 700 the start e^(-s/2) is far below the smallest f64 at the peak, so only the scaling gets it right
        for (d, a) in [(400, 15.0), (700, 20.0)] {
            let h = 0.25;
            let mut v = vec![C::from((-a * a / 2.0f64).exp())];
            for n in 1..d {
                v.push(v[n - 1] * a / (n as f64).sqrt());
            }
            let x: Vec<f64> = (0..=60).map(|i| (a * SQRT_2).floor() - 7.0 + h * i as f64).collect();
            let p: Vec<f64> = (-24..=24).map(|i| h * i as f64).collect();
            for w in [wigner(&v, d, 1, &x, &p), husimi(&v, d, 1, &x, &p)] {
                assert!(w.iter().all(|w| w.is_finite()));
                assert!((w.iter().sum::<f64>() * h * h - 1.0).abs() < 1e-6);
                let top = (0..w.len()).max_by(|&i, &j| w[i].total_cmp(&w[j])).unwrap();
                assert!((x[top % x.len()] - a * SQRT_2).abs() <= h);
            }
        }
    }

    #[test]
    fn thermal() {
        // p_n = nb^n / (1 + nb)^(n+1), one level per column: W and Q are e^(-(x^2 + p^2)/c) / (pi c), c = 2 nb + 1 and 2 nb + 2
        let (d, nb) = (200, 3.0f64);
        let mut v = vec![C::ZERO; d * d];
        for n in 0..d {
            v[n * d + n] = C::from((nb.powi(n as i32) / (1.0 + nb).powi(n as i32 + 1)).sqrt());
        }
        let (x, p) = (grid(41, 0.5), [-3.0, 0.0, 1.5]);
        let (w, q) = (wigner(&v, d, d, &x, &p), husimi(&v, d, d, &x, &p));
        for (i, (p, x)) in p.iter().flat_map(|p| x.iter().map(move |x| (p, x))).enumerate() {
            let g = |c: f64| (-(x * x + p * p) / c).exp() / (PI * c);
            assert!((w[i] - g(2.0 * nb + 1.0)).abs() < 1e-12);
            assert!((q[i] - g(2.0 * nb + 2.0)).abs() < 1e-12);
        }
    }

    #[test]
    fn mixed() {
        // the picture of v v† is the sum of the pictures of its columns
        let (d, r, x) = (40, 3, grid(23, 0.5));
        let v: Vec<C> = (0..d * r).map(|i| C::new((i as f64).sin(), (0.7 * i as f64).cos()) / 10.0).collect();
        for f in [wigner as Pic, husimi] {
            let all = f(&v, d, r, &x, &x);
            let cols: Vec<Vec<f64>> =
                (0..r).map(|j| f(&v.iter().skip(j).step_by(r).copied().collect::<Vec<_>>(), d, 1, &x, &x)).collect();
            for i in 0..all.len() {
                assert!((all[i] - cols.iter().map(|c| c[i]).sum::<f64>()).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn threads() {
        let v: Vec<C> = (0..60).map(|i| C::new((i as f64).sin(), (0.7 * i as f64).cos()) / 6.0).collect();
        let x = grid(37, 0.3);
        let run = |t| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap();
            pool.install(|| [wigner as Pic, husimi].map(|f| f(&v, 30, 2, &x, &x)))
        };
        assert_eq!(run(1), run(4));
    }
}
