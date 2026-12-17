//! Through time: Adams' method in its exponential form (Hochbruck and Ostermann, BIT 51, 889, 2011), of the order from 1 to 8
//! that gets farthest. The slope less the damping is followed as the polynomial through its last values, and what the damping
//! makes of that is exact, so matrices that are damped fast do not shorten the steps: the turning of what drives them does.
//! All is seen from a frame that turns with the diagonal of H.
use crate::{blend, half, mac, Hier, Out, Sys};
use qlay_core::{Err, Prog, Term, C};
use rayon::prelude::*;
use std::ops::{Add, Div, Mul, Sub};

/// The highest order.
const Q: usize = 8;

/// `x0` (m, D, D) from `t[0]` through the times `t`. `tol` is for `X_0`, in trace distance, at the last time.
pub fn hier(j: &Hier, x0: &[C], t: &[f64], tol: f64, keep: bool) -> Result<Out, Err> {
    let fail = |m: String| Err(Err::Fail(m));
    let s = Sys::new(j)?;
    if t.is_empty() || t.iter().any(|x| !x.is_finite()) || t.windows(2).any(|w| w[1] < w[0]) {
        return fail(format!("times must be finite and must not fall, got {t:?}"));
    }
    if !(tol > 0.0 && tol < 1.0) {
        return fail(format!("tol must be between 0 and 1, got {tol}"));
    }
    if x0.len() != j.m * s.n || x0.iter().any(|x| !x.is_finite()) {
        let (m, d, n) = (j.m, s.d, x0.len());
        return fail(format!("the start must be {m} finite matrices of ({d}, {d}), got {n} numbers"));
    }
    // inside the pool, where sharing work out costs no switch of threads
    rayon::scope(|_| match s.n {
        4 => run::<4>(&s, j, x0, t, tol, keep),
        9 => run::<9>(&s, j, x0, t, tol, keep),
        16 => run::<16>(&s, j, x0, t, tol, keep),
        _ => run::<0>(&s, j, x0, t, tol, keep),
    })
}

fn run<const N: usize>(s: &Sys, j: &Hier, x0: &[C], t: &[f64], tol: f64, keep: bool) -> Result<Out, Err> {
    let n = if N > 0 { 2 * N } else { 2 * s.n };
    let (moving, zero, last) = (moving(j, s), t[0], t[t.len() - 1]);
    let even = tol / (last - zero);
    let top = |x: &mut dyn Iterator<Item = f64>| x.fold(0.0, f64::max);
    let pull = s.nu + top(&mut s.pull.iter().copied());
    // at least how fast anything moves, for the first step
    let fast = pull + top(&mut s.damp.iter().chain(&s.lam).map(|x| 2.0 * x.norm()));
    let mut first = if fast > 0.0 { 0.1 / fast } else { f64::INFINITY };

    // x is in the frame, and y the same in the lab or room for the next x. past[0] is room for the slope at the end of a step,
    // and the rest are those before it, the latest first, all in the frame
    let mut x = s.load(x0);
    let (mut y, mut past) = (x.clone(), vec![vec![0.0; x.len()]; Q + 1]);
    let (mut out, mut next) = (Out::default(), 0);
    let see = |x: &[f64], next: &mut usize, out: &mut Out| {
        out.x1.extend(aos(&x[..n]));
        *next += 1;
        if keep || *next == t.len() {
            out.x.push(s.plain(x));
        }
    };
    while next < t.len() && t[next] <= zero {
        see(&x, &mut next, &mut out);
    }
    let (mut was, mut stuck, mut fails) = (f64::INFINITY, 0, 0);
    // the sum of the errors, and of each as a part of all there was then: they grow with what they are in
    let (mut err, mut part) = (0.0, 0.0);
    let (mut a, mut w, mut of) = (zero, vec![[0.0; 2 * ROW]; s.damp.len()], (0.0, vec![]));
    // no step crosses a mark, and before one nothing tells what comes after
    let stops = j.p.marks.iter().copied().filter(|&m| m > zero && m < last).chain([last]);
    let parts = stops.clone().count() as f64;
    for b in stops {
        // half of tol by time, and half of it alike for each stretch: one of a hair could never be right to its share of time
        let rate = even / 2.0 + tol / 2.0 / parts / (b - a);
        // the order, steps since it was chosen, whether it still rises from 1, and the last steps
        let (mut h, mut q, mut since, mut rising, mut gaps) = (first, 1, 0, true, vec![]);
        s.lab::<N>(&s.turn(a - zero), &x, &mut y);
        s.rate::<N>(a, &s.turn(zero - a), &y, &mut past[1]);
        while a < b {
            qlay_core::go()?;
            // the last step ends at its stop to the last bit, and the one before leaves it enough
            let left = b - a;
            let (mut step, mut to) = match left / h {
                r if r <= 1.01 => (left, b),
                r if r < 2.0 => (left / 2.0, a + left / 2.0),
                _ => (h, a + h),
            };
            let c = moving.as_ref().map_or(step, |p| p.clear(a, step, rate * step));
            qlay_core::passes(a, c, b)?;
            if c < step {
                (step, to, h) = (c, a + c, c);
            }
            // when the slope at the end and those of the past are, from here in steps
            let mut at = vec![1.0, 0.0];
            let mut sum = 0.0;
            at.extend(gaps.iter().map(|g: &f64| {
                sum -= g;
                sum / step
            }));
            let now = (step, at[..q + 1].to_vec());
            if of != now {
                // of the guess, then for what the new slope adds to it and for what the oldest added
                let mut l = lagrange(&at[1..q + 1]);
                l.resize(Q + 1, [0.0; Q + 1]);
                l.extend([zeros(&at[1..q + 1]), zeros(&at[..q])]);
                let rule = Rule::new(step, &l);
                w.par_iter_mut().with_min_len(256).zip(&s.damp).for_each(|(w, &v)| *w = rule.weights(v));
                of = now;
            }
            let (g, back) = (s.turn(to - zero), s.turn(zero - to));
            s.each(&mut y, |a, y, _| {
                let y = &mut y[..n];
                y.fill(0.0);
                weave(&w[a], 0, q + 1, |r| &if r == 0 { &x } else { &past[r] }[a * n..][..n], y);
                flow(&g, y);
            });
            s.rate::<N>(to, &back, &y, &mut past[0]);
            let top_ = high(&at[..q + 1]);
            let sizes = s.each(&mut y, |a, y, tmp| {
                let (y, tmp, w) = (&mut y[..n], &mut tmp[..n], &w[a]);
                flow(&back, y);
                tmp.fill(0.0);
                blend(top_.iter().zip(&past).map(|(h, k)| (*h, &k[a * n..][..n])), tmp);
                weave(w, Q + 2, 1, |_| &*tmp, y);
                [w[Q + 3].hypot(w[ROW + Q + 3]) * half(tmp, s.d), half(y, s.d)]
            });
            let sum = |k: usize| sizes.iter().map(|e| e[k] * e[k]).sum::<f64>().sqrt();
            let (est, size) = (sum(0), sum(1).max(f64::MIN_POSITIVE));
            let est = if est.is_nan() { f64::INFINITY } else { est };
            // an error at rounding level is as good as none
            let ok = (rate * step).max(16.0 * f64::EPSILON * size);
            // the error per unit time goes as h^q
            let fit = |est: f64, q: usize| (0.85 * (ok / est).powf(1.0 / q as f64)).clamp(0.1, 3.0);
            if est > ok {
                // an estimate that stops falling as the steps shrink has hit what this run can resolve
                (stuck, was) = (if est >= 0.9 * was { stuck + 1 } else { 0 }, est);
                if stuck > 3 {
                    return Err(Err::Fail(format!(
                        "near time {a:.4e}, tol = {tol:e} is finer than this run can resolve: try a larger tol, or the matrices grow without end"
                    )));
                }
                (h, since, rising, fails) = (step * fit(est, q).min(0.7), 0, q == 1, fails + 1);
                if fails > 2 && q > 1 {
                    // what is past tells nothing of what comes
                    (q, rising) = (1, true);
                    gaps.clear();
                }
                continue;
            }
            if q == 1 {
                first = step;
            }
            (was, stuck, fails) = (f64::INFINITY, 0, 0);
            let est = est + f64::EPSILON * size;
            (err, part) = (err + est, part + est / size);
            out.err = err.max(part * size);
            out.steps += 1;
            // asked times are read off the same polynomial
            while next < t.len() && t[next] <= to {
                let u = t[next] - a;
                let at: Vec<f64> = at[..q + 1].iter().map(|s| s * step / u).collect();
                let (rule, g) = (Rule::new(u, &lagrange(&at)), s.turn(t[next] - zero));
                let mut z = vec![0.0; if keep || next + 1 == t.len() { x.len() } else { n }];
                s.each(&mut z, |a, z, _| {
                    let all = |r: usize| &if r == 0 { &x } else { &past[r - 1] }[a * n..][..n];
                    weave(&rule.weights(s.damp[a]), 0, q + 2, all, z);
                    flow(&g, z);
                });
                see(&z, &mut next, &mut out);
            }
            // the order and the step that go farthest
            let (mut best, mut to_q) = (fit(est, q), q);
            since += 1;
            if rising {
                (best, to_q) = (best.min(2.0), q + 1);
                h = h.max(step * best);
                rising = to_q < 5;
            } else if since > q {
                since = 0;
                for p in [q - 1, q + 1] {
                    if p == 0 || p > Q || p >= at.len() {
                        continue;
                    }
                    let (rule, high) = (Rule::new(step, &[zeros(&at[..p])]), high(&at[..p + 1]));
                    let one = |a: usize| {
                        let mut y = vec![0.0; n];
                        blend(high.iter().zip(&past).map(|(h, k)| (*h, &k[a * n..][..n])), &mut y);
                        let w = rule.weights(s.damp[a]);
                        ((w[1] * w[1] + w[ROW + 1] * w[ROW + 1]).sqrt() * half(&y, s.d)).powi(2)
                    };
                    let all = (0..s.damp.len()).into_par_iter().with_min_len(s.grain).map(one).collect::<Vec<f64>>();
                    let far = fit(all.iter().sum::<f64>().sqrt(), p);
                    if far > best {
                        (best, to_q) = (far, p);
                    }
                }
                // not for less, as each new step takes new weights
                if best >= 1.2 {
                    h = h.max(step * best);
                }
            }
            q = to_q;
            std::mem::swap(&mut x, &mut y);
            a = to;
            // the slope at the corrected x, unless the links are too weak for that to matter
            if step * pull > 0.2 || a == b {
                s.lab::<N>(&g, &x, &mut y);
                s.rate::<N>(to, &back, &y, &mut past[0]);
                // settled: X_0 alone tells first whether the rest is worth a look. A tenth, as a flow with a memory may
                // carry a small motion further than it looks
                if moving.is_none() && s.motion(&x[..n], &past[0]) <= even / 10.0 {
                    let m = s.motion(&x, &past[0]);
                    if m <= even / 10.0 {
                        out.err += 10.0 * m * (last - a);
                        while next < t.len() {
                            see(&y, &mut next, &mut out);
                        }
                        return Ok(out);
                    }
                }
            }
            past.rotate_right(1);
            gaps.insert(0, step);
            gaps.truncate(Q - 1);
        }
    }
    Ok(out)
}

/// The polynomials that are 1 at one of `at` and 0 at the others, as what stands before 1, s, s^2, ...
fn lagrange(at: &[f64]) -> Vec<Poly> {
    let one = |&a: &f64| {
        let mut p = [0.0; Q + 1];
        p[0] = 1.0;
        for &b in at.iter().filter(|&&b| b != a) {
            // times (s - b) / (a - b)
            for k in (0..at.len()).rev() {
                p[k] = (if k > 0 { p[k - 1] } else { 0.0 } - b * p[k]) / (a - b);
            }
        }
        p
    };
    at.iter().map(one).collect()
}

/// The polynomial that is 0 at each of `at` and goes as 1 times its highest power.
fn zeros(at: &[f64]) -> Poly {
    let mut p = [0.0; Q + 1];
    p[0] = 1.0;
    at.iter().for_each(|b| (0..Q + 1).rev().for_each(|k| p[k] = if k > 0 { p[k - 1] } else { 0.0 } - b * p[k]));
    p
}

/// The weights of values at `at` in what stands before the highest power in the polynomial through them. One with `zeros` of the
/// others times that is what the last value adds to it.
fn high(at: &[f64]) -> Vec<f64> {
    at.iter().map(|a| at.iter().filter(|b| *b != a).map(|b| 1.0 / (a - b)).product()).collect()
}

type Poly = [f64; Q + 1];

/// `int_0^1 e^(z (1 - s)) s^k ds` for k up to Q. One follows from the next or from the one before, whichever loses nothing.
#[inline(always)]
fn moments<T>(z: T, e: T, size: f64) -> [T; Q + 1]
where
    T: Copy + From<f64> + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    let one = T::from(1.0);
    let mut m = [one; Q + 1];
    if size < 10.0 {
        let mut y = T::from(0.0);
        for k in (1..Q + 14 + (2.4 * size) as usize).rev() {
            y = (one + z * y) * T::from(1.0 / k as f64);
            if k <= Q + 1 {
                m[k - 1] = y;
            }
        }
    } else {
        m[0] = (e - one) / z;
        for k in 1..Q + 1 {
            m[k] = (T::from(k as f64) * m[k - 1] - one) / z;
        }
    }
    m
}

/// How many weights a matrix has at most: for X, for up to Q + 1 slopes, and two more. Their imaginary parts come after them.
const ROW: usize = Q + 4;

/// What becomes of X under the damping in a time h, `e^(v h)`, and of slopes that go as polynomials `l_r(s)`, with s from 0 to 1:
/// `h int_0^1 e^(v h (1 - s)) l_r(s) ds`.
struct Rule {
    h: f64,
    /// By power of s, the numbers before it in each polynomial, times h.
    by: Vec<[f64; ROW]>,
}

impl Rule {
    fn new(h: f64, l: &[Poly]) -> Rule {
        let mut by = vec![[0.0; ROW]; Q + 1];
        for (r, l) in l.iter().enumerate() {
            l.iter().zip(&mut by).for_each(|(l, by)| by[1 + r] = h * l);
        }
        Rule { h, by }
    }

    #[inline(always)]
    fn weights(&self, v: C) -> [f64; 2 * ROW] {
        let (z, mut w) = (v * self.h, [0.0; 2 * ROW]);
        let (re, im) = w.split_at_mut(ROW);
        if z.im == 0.0 {
            let e = z.re.exp();
            let m = moments(z.re, e, z.re.abs());
            blend(m.iter().zip(&self.by).map(|(m, by)| (*m, &by[..])), re);
            re[0] = e;
        } else {
            let e = z.exp();
            let m = moments(z, e, z.norm());
            blend(m.iter().zip(&self.by).map(|(m, by)| (m.re, &by[..])), re);
            blend(m.iter().zip(&self.by).map(|(m, by)| (m.im, &by[..])), im);
            (re[0], im[0]) = (e.re, e.im);
        }
        w
    }
}

/// `y += sum_r w_r x_r` with the weights from `at` on of one matrix, and real and imaginary parts apart.
#[inline(always)]
fn weave<'x>(w: &[f64], at: usize, len: usize, x: impl Fn(usize) -> &'x [f64] + Copy, y: &mut [f64]) {
    let (re, im) = (&w[at..][..len], &w[ROW + at..][..len]);
    blend(re.iter().enumerate().map(|(r, w)| (*w, x(r))), y);
    if im.iter().any(|w| *w != 0.0) {
        let n = y.len() / 2;
        let (yr, yi) = y.split_at_mut(n);
        blend(im.iter().enumerate().map(|(r, w)| (-w, &x(r)[n..])), yr);
        blend(im.iter().enumerate().map(|(r, w)| (*w, &x(r)[..n])), yi);
    }
}

/// Each number of a matrix times its own in `g`, from `Sys::turn`.
#[inline(always)]
fn flow(g: &Option<Vec<f64>>, y: &mut [f64]) {
    let Some(g) = g else { return };
    let n = y.len() / 2;
    let ((yr, yi), (gr, gi)) = (y.split_at_mut(n), g[..2 * n].split_at(n));
    for (((r, i), gr), gi) in yr.iter_mut().zip(yi).zip(gr).zip(gi) {
        (*r, *i) = (gr * *r - gi * *i, gr * *i + gi * *r);
    }
}

/// A matrix with its real and imaginary parts together again.
pub(crate) fn aos(x: &[f64]) -> Vec<C> {
    let (re, im) = x.split_at(x.len() / 2);
    re.iter().zip(im).map(|(&re, &im)| C::new(re, im)).collect()
}

/// The numbers a step must see move, if any does: those of H and the jumps, and those of the links, each as large as its
/// links make it.
fn moving(j: &Hier, s: &Sys) -> Option<Prog> {
    let mut w = vec![0.0; j.m];
    s.order.iter().zip(&s.w).for_each(|(&a, x)| w[a] = *x);
    let mut p = j.p.clone();
    for (o, k) in j.p.track.iter().enumerate() {
        let on = |l: &[i64; 4]| l[2] == o as i64 || l[3] == o as i64;
        let size = |(l, c): (&[i64; 4], &C)| if on(l) { c.norm() * w[l[1] as usize] / w[l[0] as usize] } else { 0.0 };
        let most = j.links.iter().zip(j.c).map(size).fold(0.0, f64::max);
        p.h.extend(k.iter().filter(|_| most > 0.0).map(|k| {
            let tape = [&k.tape[..], &[(0, p.num.len() as u32), (3, 0)]].concat();
            Term { f: k.f.clone(), tape }
        }));
        p.num.push(most);
    }
    p.h.iter().chain(p.l.iter().flatten()).any(crate::moves).then_some(p)
}

impl Sys<'_> {
    /// What `lam` and `deph` add to the slope of each entry.
    pub(crate) fn exact(&self) -> Vec<C> {
        let mut g: Vec<C> = (0..self.n).map(|k| self.lam[k / self.d] + self.lam[k % self.d].conj()).collect();
        if let Some(q) = &self.deph {
            g.iter_mut().zip(q).for_each(|(g, q)| *g += q);
        }
        g
    }

    /// How the frame has turned in a time `tau`, for each entry, real and imaginary parts apart. None when it stands still.
    fn turn(&self, tau: f64) -> Option<Vec<f64>> {
        let deph = self.deph.as_ref().filter(|q| q.iter().any(|q| q.im != 0.0));
        if deph.is_none() && self.lam.iter().all(|l| l.im == 0.0) {
            return None;
        }
        let u: Vec<C> = self.lam.iter().map(|l| C::cis(l.im * tau)).collect();
        let mut g: Vec<C> = u.iter().flat_map(|a| u.iter().map(move |b| a * b.conj())).collect();
        if let Some(q) = deph {
            g.iter_mut().zip(q).for_each(|(g, q)| *g *= C::cis(q.im * tau));
        }
        Some(g.iter().map(|g| g.re).chain(g.iter().map(|g| g.im)).collect())
    }

    /// `x` in the frame as `y` in the lab, with `g` from `turn`.
    fn lab<const N: usize>(&self, g: &Option<Vec<f64>>, x: &[f64], y: &mut [f64]) {
        let n = if N > 0 { 2 * N } else { 2 * self.n };
        self.each(y, |a, y, _| {
            let y = &mut y[..n];
            y.copy_from_slice(&x[a * n..][..n]);
            flow(g, y);
        });
    }

    /// The slope in the frame, less the damping, of `x` in the lab at time `t`, with `back` what turns the frame back.
    fn rate<const N: usize>(&self, t: f64, back: &Option<Vec<f64>>, x: &[f64], k: &mut [f64]) {
        let n = if N > 0 { N } else { self.n };
        let at = self.at(t);
        self.each(k, |a, k, tmp| {
            self.slope::<N>(&at, a, x, k, tmp);
            if !self.lose.is_empty() {
                let ((xr, xi), (kr, ki)) = (x[2 * a * n..][..2 * n].split_at(n), k.split_at_mut(n));
                mac(&self.lose, xr, kr);
                mac(&self.lose, xi, ki);
            }
            flow(back, &mut k[..2 * n]);
        });
    }

    /// How fast all of `x` moves in the lab, with `k` its slope from `rate`. The frame changes no length.
    fn motion(&self, x: &[f64], k: &[f64]) -> f64 {
        let (g, n) = (self.exact(), self.n);
        let one = |(a, (x, k)): (usize, (&[f64], &[f64]))| {
            let at = |i: usize| C::new(k[i], k[n + i]) + (self.damp[a] + C::new(0.0, g[i].im)) * C::new(x[i], x[n + i]);
            let y: Vec<C> = (0..n).map(at).collect();
            half(&y.iter().map(|y| y.re).chain(y.iter().map(|y| y.im)).collect::<Vec<_>>(), self.d).powi(2)
        };
        x.chunks(2 * n).zip(k.chunks(2 * n)).enumerate().map(one).sum::<f64>().sqrt()
    }
}
