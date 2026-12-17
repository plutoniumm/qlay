//! Where the matrices settle: `L X = 0` with `tr X_0 = 1`, by GMRES (Saad and Schultz 1986) with restarts. The trace
//! comes in by `A X = L X - k tr(X_0) 1/D` on `X_0`: as `L` keeps the trace, `A X = -k 1/D` has the answer alone as its
//! solution. Before each step `A` is undone about: the damping and H exactly, in the states of H, with each matrix damped as
//! well by what its links do to it when the others follow at once, in a sweep from the matrices farthest from `X_0` and back.
//!
//! First a random change of `X_0` is found back from `A` of it. That tells whether there is one settled state only, and
//! how large an error in `X_0` a residual can hide, which the answer is then judged by.
use crate::run::aos;
use crate::{half, tables, At, Hier, Out, Sys, ONE, ZERO};
use faer::{Mat, Side};
use qlay_core::{Err, C};
use rayon::prelude::*;

/// Vectors held at once: at least the first many, and up to the second while they take no more than 256 MB. Strong links take
/// hundreds.
const KEEP: [usize; 2] = [24, 400];
/// Steps before it gives up.
const STEPS: usize = 4000;

pub fn settle(j: &Hier, tol: f64) -> Result<Out, Err> {
    if j.p.h.iter().chain(j.p.l.iter().chain(&j.p.track).flatten()).any(crate::moves) {
        return Err(Err::Fail("something changes with time, so there is no state to settle in".into()));
    }
    if !(tol > 0.0 && tol < 1.0) {
        return Err(Err::Fail(format!("tol must be between 0 and 1, got {tol}")));
    }
    let s = Sys::new(j)?;
    rayon::scope(|_| Still::new(&s).run(tol))
}

struct Still<'s> {
    s: &'s Sys<'s>,
    at: At<'s>,
    /// `lam` and `deph` as what they add to the slope, entry by entry.
    diag: Vec<C>,
    /// The states of H as columns and their mirror, none when H is diagonal, and the energies.
    u: Option<[Vec<C>; 2]>,
    e: Vec<f64>,
    /// The `k` above.
    k: f64,
    /// What the links and the jumps damp each matrix by, at least about.
    soft: Vec<f64>,
}

impl<'s> Still<'s> {
    fn new(s: &'s Sys) -> Self {
        let (d, at) = (s.d, s.at(0.0));
        let h = tables(s.p, &s.p.h, ONE).pop().map_or(vec![ZERO; d * d], |h| h.1);
        let h = Mat::from_fn(d, d, |i, j| (h[i * d + j] + h[j * d + i].conj()) / 2.0);
        let off = (0..d * d).any(|i| i % (d + 1) != 0 && h[(i / d, i % d)] != ZERO);
        let (u, e) = match off.then(|| h.self_adjoint_eigen(Side::Lower).ok()).flatten() {
            Some(v) => {
                let u = [0, 1].map(|k| {
                    let at = |i: usize| if k == 0 { v.U()[(i / d, i % d)] } else { v.U()[(i % d, i / d)].conj() };
                    (0..d * d).map(at).collect()
                });
                (Some(u), (0..d).map(|i| v.S()[i].re).collect())
            }
            None => (None, (0..d).map(|i| h[(i, i)].re).collect()),
        };
        // how fast the jumps empty a level, at most
        let lose = s.lam.iter().map(|l| -2.0 * l.re).fold(0.0, f64::max);
        // half of what the links would do if all followed at once: the best of 0, 0.3, 0.5, 1 and 3 over weak and strong ones
        let soft: Vec<f64> = s.soft.iter().map(|x| x / 2.0 + lose).collect();
        let top = s.damp.iter().map(|x| x.norm()).fold(s.nu, f64::max);
        let k = [soft[0], top, 1.0].into_iter().find(|&k| k > 0.0).unwrap_or(1.0);
        Still { s, at, diag: s.exact(), u, e, k, soft }
    }

    /// `z - A y` in `z`, which holds the places from `lo` on, with the damping and H then undone if asked.
    fn less(&self, lo: usize, y: &[f64], z: &mut [C], undo: bool) {
        let (s, d, n) = (self.s, self.s.d, self.s.n);
        let slope = match n {
            4 => Sys::slope::<4>,
            9 => Sys::slope::<9>,
            _ => Sys::slope::<0>,
        };
        // z = a z b
        let turn = |a: &[C], b: &[C], z: &mut [C], tmp: &mut [C]| {
            let mul = |a: &[C], b: &[C], y: &mut [C]| {
                y.fill(ZERO);
                for (a, y) in a.chunks(d).zip(y.chunks_mut(d)) {
                    for (a, b) in a.iter().zip(b.chunks(d)) {
                        y.iter_mut().zip(b).for_each(|(y, b)| *y += a * b);
                    }
                }
            };
            mul(a, z, tmp);
            mul(tmp, b, z);
        };
        let one = |(tmp, w): &mut (Vec<C>, Vec<f64>), (i, z): (usize, &mut [C])| {
            let (a, (w, room)) = (lo + i, w.split_at_mut(2 * n));
            slope(s, &self.at, a, y, w, room);
            let y = |k: usize| C::new(y[2 * a * n + k], y[(2 * a + 1) * n + k]);
            for (k, z) in z.iter_mut().enumerate() {
                *z -= y(k) * (s.damp[a] + self.diag[k]) + C::new(w[k], w[n + k]);
            }
            if a == 0 {
                let tr: C = (0..d).map(|i| y(i * (d + 1))).sum();
                (0..d).for_each(|i| z[i * (d + 1)] += self.k / d as f64 * tr);
            }
            if !undo {
                return;
            }
            if let Some([u, t]) = &self.u {
                turn(t, u, z, tmp);
            }
            for (k, z) in z.iter_mut().enumerate() {
                let q = s.damp[a] - self.soft[a] - C::i() * (self.e[k / d] - self.e[k % d]);
                *z /= if q.norm() > 1e-3 * self.k { q } else { C::from(-self.k) };
            }
            if let Some([u, t]) = &self.u {
                turn(u, t, z, tmp);
            }
        };
        let all = z.par_chunks_mut(n).with_min_len(s.grain).enumerate();
        all.for_each_init(|| (vec![ZERO; n], vec![0.0; 6 * n]), one);
    }

    /// `A x`
    fn on(&self, x: &[C]) -> Vec<C> {
        let mut z = vec![ZERO; x.len()];
        self.less(0, &soa(x, self.s.n), &mut z, false);
        z.iter_mut().for_each(|z| *z = -*z);
        z
    }

    /// About `A⁻¹ x`: each distance from `X_0` in turn, from the far end to it and back, with the others as they are.
    fn near(&self, x: &[C]) -> Vec<C> {
        let (n, ends) = (self.s.n, &self.s.ends);
        let mut y = vec![0.0; 2 * x.len()];
        for i in (0..ends.len()).rev().chain(1..ends.len()) {
            let (lo, hi) = (if i == 0 { 0 } else { ends[i - 1] }, ends[i]);
            let mut z = x[lo * n..hi * n].to_vec();
            self.less(lo, &y, &mut z, true);
            y[2 * lo * n..].iter_mut().zip(soa(&z, n)).for_each(|(y, z)| *y += z);
        }
        y.chunks(2 * n).flat_map(aos).collect()
    }

    /// Steps of GMRES for `A z = b`, with `r = b - A z`, until `|r|` is under `goal` or there is no room for more vectors.
    fn cycle(&self, b: &[C], z: &mut [C], r: &mut Vec<C>, goal: f64, steps: &mut usize) -> Result<(), Err> {
        let (size, keep) = (norm(r), ((1 << 24) / r.len()).clamp(KEEP[0], KEEP[1]));
        let mut v = vec![r.iter().map(|r| r / size).collect::<Vec<C>>()];
        // the columns of R, the rotations that make them, and what is left of |r| on each vector
        let (mut h, mut turns, mut g): (Vec<Vec<C>>, Vec<(f64, C)>, _) = (vec![], vec![], vec![C::from(size)]);
        let mut top = 0.0f64;
        while v.len() <= keep && g[h.len()].norm() > goal {
            qlay_core::go()?;
            let mut w = self.on(&self.near(&v[v.len() - 1]));
            top = top.max(norm(&w));
            let mut c: Vec<C> = vec![];
            for v in &v {
                let k = dot(v, &w);
                axpy(-k, v, &mut w);
                c.push(k);
            }
            let next = norm(&w);
            for (i, &(p, q)) in turns.iter().enumerate() {
                (c[i], c[i + 1]) = (p * c[i] + q.conj() * c[i + 1], p * c[i + 1] - q * c[i]);
            }
            let (last, k) = (c[h.len()], h.len());
            let both = last.norm().hypot(next);
            if both <= 1e-14 * top {
                return many(); // A takes one of these to nothing
            }
            let (p, q) = match last.norm() {
                0.0 => (0.0, ONE),
                a => (a / both, next / both * (last / a).conj()),
            };
            c[k] = p * last + q.conj() * next;
            g.push(-q * g[k]);
            g[k] *= p;
            turns.push((p, q));
            h.push(c);
            *steps += 1;
            if next <= f64::EPSILON * both {
                break;
            }
            w.par_chunks_mut(PIECE).for_each(|w| w.iter_mut().for_each(|w| *w /= next));
            v.push(w);
        }
        let mut u = vec![ZERO; r.len()];
        let mut y = vec![ZERO; h.len()];
        for k in (0..h.len()).rev() {
            let s: C = (k + 1..h.len()).map(|j| h[j][k] * y[j]).sum();
            y[k] = (g[k] - s) / h[k][k];
            axpy(y[k], &v[k], &mut u);
        }
        drop(v);
        axpy(ONE, &self.near(&u), z);
        *r = self.on(z);
        r.par_iter_mut().zip(b).for_each(|(r, b)| *r = b - *r);
        *steps += 1;
        Ok(())
    }

    fn run(&self, tol: f64) -> Result<Out, Err> {
        let (d, n) = (self.s.d, self.s.n);
        let half = |x: &[C]| half(&soa(x, n), d);
        let long = |steps: usize, what: &str| {
            Err(Err::Fail(format!(
                "{what} after {steps} steps: try a larger tol or a smaller depth, or run it for a long time"
            )))
        };
        // a change of X_0 with every entry about 1, the same one every time
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut dice = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        };
        let mut x = vec![ZERO; self.s.damp.len() * n];
        x[..n].iter_mut().for_each(|x| *x = C::new(dice(), dice()));
        let (b, size, mut steps, mut z) = (self.on(&x), half(&x[..n]), 0, vec![ZERO; x.len()]);
        let (mut r, most, mut hides) = (b.clone(), norm(&b), 0.0f64);
        loop {
            // down by 100 at a time, to look at the error
            let goal = 1e-2 * norm(&r);
            self.cycle(&b, &mut z, &mut r, goal, &mut steps)?;
            let off: Vec<C> = x[..n].iter().zip(&z).map(|(x, z)| x - z).collect();
            let (off, left) = (half(&off), norm(&r));
            hides = hides.max(off / left.max(f64::MIN_POSITIVE));
            if off <= 0.1 / d as f64 * size {
                break;
            }
            if left <= 1e-11 * most {
                return many();
            }
            if steps > STEPS {
                return long(steps, "no sign of a steady state");
            }
        }
        let mut b = vec![ZERO; x.len()];
        (0..d).for_each(|i| b[i * (d + 1)] = C::from(-self.k / d as f64));
        x.fill(ZERO);
        let mut r = b.clone();
        // twice what it can hide, to be sure
        let err = |r: &[C]| 2.0 * hides * norm(r);
        while err(&r) > tol {
            if steps > STEPS {
                return long(
                    steps,
                    &format!("the steady state is known to {:.1e} only, not to tol = {tol:e},", err(&r)),
                );
            }
            self.cycle(&b, &mut x, &mut r, tol / (4.0 * hides), &mut steps)?;
        }
        Ok(Out { x1: x[..n].to_vec(), x: vec![self.s.plain(&soa(&x, n))], err: err(&r), steps })
    }
}

fn many<T>() -> Result<T, Err> {
    Err(Err::Fail("more than one steady state, or one that is reached only after an endless time".into()))
}

/// Sums are made in pieces of this length, so that they do not depend on the number of cores.
const PIECE: usize = 1 << 13;

fn dot(x: &[C], y: &[C]) -> C {
    let one = |(x, y): (&[C], &[C])| x.iter().zip(y).map(|(x, y)| x.conj() * y).sum::<C>();
    x.par_chunks(PIECE).zip(y.par_chunks(PIECE)).map(one).collect::<Vec<C>>().iter().sum()
}

fn norm(x: &[C]) -> f64 {
    dot(x, x).re.sqrt()
}

fn axpy(a: C, x: &[C], y: &mut [C]) {
    let one = |(y, x): (&mut [C], &[C])| y.iter_mut().zip(x).for_each(|(y, x)| *y += a * x);
    y.par_chunks_mut(PIECE).zip(x.par_chunks(PIECE)).for_each(one);
}

/// Matrices of `n` numbers with the real and the imaginary parts of each apart.
fn soa(x: &[C], n: usize) -> Vec<f64> {
    x.chunks(n).flat_map(|x| x.iter().map(|x| x.re).chain(x.iter().map(|x| x.im))).collect()
}
