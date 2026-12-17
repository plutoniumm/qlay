//! What a settled system answers at a frequency: `X` with `(i w - R) X = b`, `R` the right side of the master equation.
//!
//! The steady state answers for the trace of `b` alone, with `tr b / (i w)`, and is taken out of every step, so `w = 0`
//! is as good as any other. Small systems get every `w` from one sparse LU (`shared`). Where it does not fit, each `w`
//! takes GMRES on `S⁻¹ (R - i w)`, with `S X = A X + X A† - i w X` solved in the Schur basis of `A`, the same one for all.
use super::*;
use faer::c32;
use qlay_core::Cpu;

/// Krylov vectors before a restart
const BASIS: usize = 40;
/// And the most that one LU may need for every `w`
const SHARED: usize = 96;

/// `X` at each `w`, one after another (none unless `keep`), the mean of each tracked operator in it, and its error as a
/// part of its size
type Seen = (Vec<C>, Vec<C>, Vec<f64>);
/// The weights of basis vectors that make `X`, and the length of its error
type Fit = (Mat<C>, f64);
/// A basis, and what it answers at each `w`, if it does
type Fits = (Vec<Vec<C>>, Vec<Option<Fit>>);

/// At `w = 0` neither `b` nor `X` has a trace.
pub fn solve(p: &Prog, b: &[C], w: &[f64], tol: f64, keep: bool) -> Result<Seen, Err> {
    within(p, b, w, tol, keep, LU)
}

fn within(p: &Prog, b: &[C], w: &[f64], tol: f64, keep: bool, room: f64) -> Result<Seen, Err> {
    let made = ops(&Cpu, p);
    let s = Sys::new(&Cpu, p, &made);
    let (n, tr, goal) = (s.n, trace(b, s.n), FIN * tol);
    if w.contains(&0.0) && tr.norm() > tol * norm(b) {
        return Err(Err::Fail("at w = 0 the trace of b must be 0".into()));
    }
    let seen: Vec<_> = p.track.iter().map(|o| Cpu.op(p, &p.cap, o)).collect();
    let seen: Vec<_> = p.track.iter().zip(&seen).map(|(o, s)| (p.coef(o, 0.0), s)).collect();
    let settled = settle(&s, tol, room)?;
    let rho = full(&settled);
    let rho: Vec<C> = (0..n * n).map(|k| rho[(k / n, k % n)]).collect();
    let rest = |mut x: Vec<C>| {
        axpy(-trace(&x, n), &rho, &mut x);
        x
    };
    let b = rest(b.to_vec());
    let (q, fits) = shared(&s, &b, w, goal, room, &rest)?;
    let pre = if fits.iter().all(Option::is_some) {
        None
    } else {
        let mut pre = s.form(&s.mean(&rho))?;
        pre.shift();
        Some(pre)
    };

    // without the shared basis, by GMRES: X and the length of its error
    let alone = |w: f64| {
        let pre = pre.as_ref().expect("made when one is left");
        let (iw, mut a, mut seed) = (C::new(0.0, w), pre.t.clone(), 1);
        (0..n).for_each(|i| a[(i, i)] -= iw);
        // S⁻¹ ((R - i w) x + b)
        let step = |x: &[C], b: &[C]| {
            let mut y = s.rate(x);
            axpy(-iw, x, &mut y);
            axpy(C::ONE, b, &mut y);
            rest(pre.at(a.as_ref(), &y))
        };
        let (mut x, mut err, mut steps) = (vec![C::ZERO; n * n], f64::INFINITY, 0);
        while err > goal * norm(&x) && steps < STEPS {
            let (mut q, mut h, size) = (vec![], vec![], norm(&x));
            let r = push(&mut q, step(&x, &b), &mut [], &mut seed);
            for j in 0..BASIS {
                qlay_core::go()?;
                let new = step(&q[j], &[]);
                let last = grow(&mut q, &mut h, new, &mut seed) || j + 1 == BASIS;
                steps += 1;
                if let Some((y, far)) = fit(&table(&h, C::ONE, C::ZERO), -r, size, goal, last) {
                    q.iter().zip(y.col(0).iter()).for_each(|(q, y)| axpy(*y, q, &mut x));
                    err = far;
                    break;
                }
            }
        }
        if err.is_nan() || err > tol * norm(&x) {
            let far = err / norm(&x);
            return Err(Err::Fail(format!("no answer at w = {w:.3e}: error {far:.1e} after {steps} steps")));
        }
        Ok((x, err))
    };
    let one = |(&w, fit): (&f64, &Option<Fit>)| {
        let (mut x, far) = if let Some((y, far)) = fit {
            let mut x = vec![C::ZERO; n * n];
            q.iter().zip(y.col(0).iter()).for_each(|(q, y)| axpy(*y, q, &mut x));
            (x, *far)
        } else {
            alone(w)?
        };
        let kept = if w == 0.0 { C::ZERO } else { tr / C::new(0.0, w) };
        axpy(kept, &rho, &mut x);
        let err = (far + kept.norm() * settled.2) / norm(&x).max(f64::MIN_POSITIVE);
        let mean: Vec<C> = seen.iter().map(|o| trace(&s.op(o, false, &x), n)).collect();
        Ok((if keep { x } else { vec![] }, mean, err))
    };
    let (mut out, side) = ((vec![], vec![], vec![]), (1e9 / (16 * BASIS * n * n) as f64).max(1.0) as usize);
    // side by side while their bases stay under 1 GB
    for (w, fits) in w.chunks(side).zip(fits.chunks(side)) {
        for (x, mean, err) in w.par_iter().zip(fits).map(one).collect::<Result<Vec<_>, Err>>()? {
            out.0.extend(x);
            out.1.extend(mean);
            out.2.push(err);
        }
    }
    Ok(out)
}

/// All `w` from one LU. With `F = (c - R)⁻¹` at one `c` amid them, `(i w - R) X = b` is `(1 + (i w - c) F) X = F b`:
/// one Krylov space of `F` holds every `X`. Gives its basis and the fits found in it; none when the LU is past `room`.
fn shared(
    s: &Sys<Cpu>,
    b: &[C],
    w: &[f64],
    goal: f64,
    room: f64,
    rest: &dyn Fn(Vec<C>) -> Vec<C>,
) -> Result<Fits, Err> {
    let (n, (a, l), mut fits) = (s.n, s.columns(), vec![None; w.len()]);
    let most = a.iter().flatten().map(|e| e.1.norm()).fold(0.0, f64::max);
    let (lo, hi) = w.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &w| (a.min(w), b.max(w)));
    // off the axis, where the lines are, by as much as the farthest w
    let c = C::new(((hi - lo) / 2.0).max(1e-3 * most), (hi + lo) / 2.0);
    // c - R on the entries that b fills and those they feed
    let (mut at, mut e, mut t) = (vec![NEW; n * n], vec![], vec![]);
    let mut take = |k: usize, e: &mut Vec<usize>| {
        if at[k] == NEW {
            at[k] = e.len();
            e.push(k);
        }
        at[k]
    };
    (0..n * n).filter(|&k| b[k] != C::ZERO).for_each(|k| _ = take(k, &mut e));
    let mut k = 0;
    while k < e.len() {
        t.push(Triplet::new(k, k, c));
        for (i, j, v) in feeds(&a, &l, e[k] / n, e[k] % n) {
            t.push(Triplet::new(take(i * n + j, &mut e), k, -v));
        }
        if 56.0 * t.len() as f64 > room {
            return Ok((vec![], fits));
        }
        k += 1;
    }
    let ne = e.len();
    let made = aside(move || {
        let a = SparseColMat::try_new_from_triplets(ne, ne, &t).ok()?;
        drop(t);
        let cut = |x: C| c32::new(x.re as f32, x.im as f32);
        let back = |x: c32| C::new(x.re.into(), x.im.into());
        let lu = (8.0 * fill(&a, room)? <= room).then(|| Lu::new(&a, cut, back))??;
        Some((a, lu))
    })?;
    let Some((a, lu)) = made else { return Ok((vec![], fits)) };
    let f = |x: &[C]| {
        let y = lu.solve(&a, Mat::from_fn(ne, 1, |i, _| x[e[i]]), 1e-10)?.0;
        let mut x = vec![C::ZERO; n * n];
        e.iter().zip(y.col(0).iter()).for_each(|(&k, y)| x[k] = *y);
        Some(rest(x))
    };
    let (mut q, mut h, mut seed) = (vec![], vec![], 1);
    let Some(first) = f(b) else { return Ok((vec![], fits)) };
    let r = push(&mut q, first, &mut [], &mut seed);
    for j in 1..=SHARED {
        qlay_core::go()?;
        let Some(new) = f(&q[j - 1]) else { break };
        let last = grow(&mut q, &mut h, new, &mut seed);
        if last || j % 8 == 0 {
            fits.par_iter_mut().zip(w).filter(|(x, _)| x.is_none()).for_each(|(x, &w)| {
                *x = fit(&table(&h, C::new(0.0, w) - c, C::ONE), r, 0.0, goal, false);
            });
            if last || fits.iter().all(Option::is_some) {
                break;
            }
        }
    }
    Ok((q, fits))
}

/// Adds `new` to the basis `q`, and its parts along `q` to `h` as a column. True when `q` held it all.
fn grow(q: &mut Vec<Vec<C>>, h: &mut Vec<Vec<C>>, new: Vec<C>, seed: &mut u64) -> bool {
    let mut c = vec![C::ZERO; q.len()];
    let len = push(q, new, &mut c, seed);
    c.push(len.into());
    h.push(c);
    len == 0.0
}

/// `a h + b` as a matrix, `h` by column down to one below the diagonal
fn table(h: &[Vec<C>], a: C, b: C) -> Mat<C> {
    let at = |i: usize, k: usize| a * h[k].get(i).copied().unwrap_or_default() + if i == k { b } else { C::ZERO };
    Mat::from_fn(h.len() + 1, h.len(), at)
}

/// `y` that brings `h y` closest to `r e_0`, and the length of its error: what is left, through the slowest way out that
/// `h` has. None while that is over `goal` of `size` and `|y|`, unless it is the `last` try.
fn fit(h: &Mat<C>, r: f64, size: f64, goal: f64, last: bool) -> Option<Fit> {
    let to = Mat::from_fn(h.nrows(), 1, |i, _| C::from(if i == 0 { r } else { 0.0 }));
    let y = h.qr().solve_lstsq(&to);
    let (left, goal) = ((h * &y - &to).norm_l2(), goal * (size + y.norm_l2()));
    if !last && left > goal {
        return None;
    }
    let slow = h.singular_values().map_or(0.0, |s| s.iter().copied().fold(f64::INFINITY, f64::min));
    (last || left <= goal * slow).then(|| (y, if left == 0.0 { 0.0 } else { left / slow }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlay_core::Term;

    /// A mode at `w0` with loss `k (1 + nth)` and gain `k nth`, and `a†` tracked
    fn mode(d: usize, w0: f64, k: f64, nth: f64) -> Prog {
        let band = |off, f: &dyn Fn(usize) -> f64| Loc::Band { off, vals: (0..d).map(|i| f(i).into()).collect() };
        let term = |at| vec![Term { f: vec![(0, at)], tape: vec![(0, at as u32)] }];
        Prog {
            dims: vec![d],
            cap: vec![d],
            batch: 1,
            loc: vec![band(1, &|i| (i as f64 + 1.0).sqrt()), band(-1, &|i| (i as f64).sqrt()), band(0, &|i| i as f64)],
            h: term(2),
            l: vec![term(0), term(1)],
            track: vec![vec![Term { f: vec![(0, 1)], tape: vec![(0, 3)] }]],
            num: vec![(k * (1.0 + nth)).sqrt(), (k * nth).sqrt(), w0, 1.0],
            ..Default::default()
        }
    }

    /// `a rho` of a warm mode decays as `exp((i w0 - k / 2) t)`: a line at `w0`, `k` wide. Cold, a photon more does.
    #[test]
    fn lines_of_a_leaky_mode() {
        let units = [1.0, 2e9 * std::f64::consts::PI];
        for (s, room) in units.into_iter().flat_map(|s| [(s, LU), (s, 0.0)]) {
            for (d, nth, tol) in [(30, 0.3, 1e-9), (6, 0.0, 1e-9), (60, 2.0, 1e-5)] {
                let (w0, k) = (2.0 * s, 0.5 * s);
                let x: f64 = nth / (1.0 + nth);
                let p = |i: usize| if nth > 0.0 { x.powi(i as i32) * (1.0 - x) } else { (i == 1) as u8 as f64 };
                let mut b = vec![C::ZERO; d * d];
                (1..d).for_each(|i| b[(i - 1) * d + i] = C::from((i as f64).sqrt() * p(i)));
                let n: f64 = (0..d).map(|i| i as f64 * p(i)).sum();
                let w = [-1.0, 0.0, 1.9, 2.0, 40.0].map(|w| w * s);
                let (x, mean, err) = within(&mode(d, w0, k, nth), &b, &w, tol, true, room).unwrap();
                assert_eq!(x.len(), w.len() * d * d);
                for (i, w) in w.into_iter().enumerate() {
                    let want = n / C::new(k / 2.0, w - w0);
                    let far = (mean[i] - want).norm() / want.norm();
                    assert!(far < 10.0 * tol && err[i] <= tol, "nth {nth}, w {w}: {far:.1e} off, err {:.1e}", err[i]);
                }
            }
        }
    }

    /// The trace of `b` stays in the steady state, so at `w = 0` there must be none.
    #[test]
    fn trace_has_no_answer_at_rest() {
        let p = mode(4, 1.0, 1.0, 0.2);
        let mut b = vec![C::ZERO; 16];
        b[5] = C::ONE;
        let (x, ..) = solve(&p, &b, &[0.1], 1e-9, true).unwrap();
        assert!((trace(&x, 4) - 1.0 / C::new(0.0, 0.1)).norm() < 1e-8);
        assert!(matches!(solve(&p, &b, &[0.1, 0.0], 1e-9, true), Err(Err::Fail(why)) if why.contains("trace")));
    }
}
