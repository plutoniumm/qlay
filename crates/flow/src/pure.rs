//! Runs without noise: each column of `V` moves on its own by `dv/dt = -i H(t) v`, and none is ever mixed with another.
//!
//! An `H` fixed in time takes long steps of its exponential: a Chebyshev series (Tal-Ezer and Kosloff, J. Chem. Phys. 81,
//! 3967, 1984) that needs only `H` applied and an interval that holds its spectrum, or a Taylor series for an `H` that
//! is not Hermitian (`fall`). An `H` that changes with time goes by DOP853 (`rk`), or on a large state, where that
//! would hold too many copies, by the commutator-free Magnus step of order 4 (Blanes and Moan, Appl. Numer. Math. 56,
//! 1519, 2006), two such exponentials at the Gauss points, checked against two half steps: their difference over 15 is
//! the error of the halves, and adding it lifts them an order.
use crate::eigh;
use crate::size;
use faer::Mat;
use qlay_core::{Cpu, Dev, Err, Job, Loc, Out, Prog, Term, C, MOST};
use std::cell::RefCell;

const ONE: [C; 1] = [C::new(1.0, 0.0)];

/// Whether a term's number moves with time.
fn moves(k: &Term) -> bool {
    k.tape.iter().any(|&(c, _)| c == 1 || c == 10)
}

/// `b` unit matrices of size `n`, (b, n, n).
fn eye(b: usize, n: usize) -> Vec<C> {
    (0..b * n * n).map(|i| if (i % (n * n)).is_multiple_of(n + 1) { ONE[0] } else { C::default() }).collect()
}
/// The most `H` is applied in one exponential, about: past it a step is cut in pieces.
const LONG: f64 = 1000.0;
/// The most asked times a step of the series takes inside: with the start it was given and 4 states of its own, the
/// run holds 10 copies of the state at most.
const INSIDE: usize = 5;
/// The most numbers in a state that DOP853 steps: it holds up to 20 states, so 84 MB at most.
const FEW: usize = if cfg!(test) { 1 << 7 } else { 1 << 18 };
/// The longest step of DOP853, times the half-width of `H`: past it its estimate can come out short.
const LIMIT: f64 = 4.0;
/// A space this small runs on the host, as a card takes longer to start, and by one eigh when `H` is fixed in time.
const SMALL: usize = 32;
/// Up to this size an `H` fixed in time is diagonalised once, when its run is long or the space tiny.
const EIGH: usize = 200;

/// Runs `job`, whose prog has no jumps. Step errors and, when a part may grow, the cut each get an equal share of `tol`.
pub fn flow<D: Dev>(d: &D, job: &Job) -> Result<Out, Err> {
    let (p, t, tol, r) = (job.p, job.t, job.tol, job.r0);
    let (b, one) = (p.batch, p.dims.iter().product::<usize>() * r);
    if r == 0
        || p.dims.len() != p.cap.len()
        || p.dims.iter().zip(&p.cap).any(|(d, c)| d > c)
        || (job.v0.len() != one && job.v0.len() != one * b)
    {
        return Err(Err::Fail(format!(
            "the start has {} numbers, where dims {:?} (cap {:?}) with {r} columns need {one}, or {} for the batch",
            job.v0.len(),
            p.dims,
            p.cap,
            one * b
        )));
    }
    if d.bits() == 32 && p.cap.iter().product::<usize>() <= SMALL {
        return flow(&Cpu, job);
    }
    let mut w = Pure::new(d, p, r, p.dims.clone());
    let v0 = job.v0.repeat(b * one / job.v0.len());
    let mut v = d.load(&v0);
    let moving = p.h.iter().any(moves);
    let c0 = (!moving).then(|| p.coef(&p.h, t[0]));
    let rk = moving && b * r * p.cap.iter().product::<usize>() <= FEW;
    let (grows, room, last) = (size::room(p), p.cap != p.dims, t[t.len() - 1]);
    // shares of tol: the steps, the cut when a part may grow or shrink, and the asked times inside steps, small for
    // DOP853, where they land off by a few times what one step does; the last tenth for rounding, refused only when all
    // of it passes tol
    let within = match moving && t.len() > 2 {
        true if rk => 0.2,
        x => f64::from(x),
    };
    let share = 0.9 * tol / (1.0 + f64::from(room) + within);
    let rate = share / (last - t[0]);
    let mut out = Out { err: vec![0.0; b], ..Default::default() };
    (out.dims, out.r, out.v) = (vec![vec![]; b], vec![vec![]; b], vec![vec![]; b]);
    let (mut mean, mut extra, mut s, mut tau, mut k) = (vec![], vec![0.0; b], t[0], f64::INFINITY, 0);
    let mut slow = 0;
    let long = |x: f64| {
        Err::Fail(format!(
            "H times the run's length is {x:.0e}: 64-bit numbers cannot follow its phases that far. Shorten the run or make H smaller"
        ))
    };
    // an H fixed in time on a small space: one eigh gives every asked time at once, however long the run. Parts that may
    // grow do so until what the cut adds in the whole run is within its share, while all the eighs cost less than steps
    let (mut eig, mut cost, ask) = (None, 0.0, t.len() as f64);
    while let Some(c) = c0.as_ref().filter(|_| !p.fall && eig.is_none() && w.n <= EIGH) {
        let (n, (mid, rad)) = (w.n, w.span(c)?);
        // an eigh costs about 10 n^3 and n^2 r for each asked time, and Chebyshev's series rad (last - t0) + 10 products
        // for each asked time, of about n r for each term
        cost += (10 * n + t.len() * r) as f64 * (n * n) as f64;
        if n > SMALL && cost > (rad * (last - t[0]) + 10.0 * ask) * (p.h.len() * n * r) as f64 {
            break;
        }
        let eye = eye(b, n);
        let (mut g, v0) = (vec![C::default(); b * n * n], size::resize(&v0, &p.dims, &w.dims, r));
        Cpu.apply(p, &w.dims, &p.h, c, false, n, &eye, &mut g);
        let each = |j: usize| {
            let mut g = g[j * n * n..][..n * n].to_vec();
            (0..n).for_each(|i| g[i * (n + 1)] -= mid);
            let (e, u) = eigh(&g, n)?;
            let x: Vec<C> = (0..n * r)
                .map(|lc| (0..n).map(|i| u[(i, lc / r)].conj() * v0[(j * n + i) * r + lc % r]).sum())
                .collect();
            Ok((e, u, x))
        };
        let all = (0..b).map(each).collect::<Result<Vec<_>, Err>>()?;
        let gone =
            |q: usize, to: f64| all.iter().enumerate().map(|(j, a)| w.gone(c, j, a, q, to - t[0])).fold(0.0, f64::max);
        let part: Vec<f64> = (0..w.dims.len()).map(|q| if grows { gone(q, last) } else { 0.0 }).collect();
        let sum = part.iter().sum();
        if sum > share {
            // with no room left, the time its share is gone
            let late = |q: usize| {
                let half = |(a, b): (f64, f64), _| {
                    let m = (a + b) / 2.0;
                    if gone(q, m) > part[q] / sum * share {
                        (a, m)
                    } else {
                        (m, b)
                    }
                };
                Err::Full { part: q, t: (0..20).fold((t[0], last), half).0 }
            };
            let to = grown(p, &w.dims, &part).map_err(late)?;
            w = Pure::new(d, p, r, to);
        } else {
            (extra, v, eig) = (vec![sum; b], d.load(&v0), Some(all));
        }
    }
    if eig.is_none() && w.dims != p.dims {
        w = Pure::new(d, p, r, p.dims.clone());
    }
    let (n, (mid, rad)) = (w.n, c0.as_ref().map_or(Ok((0.0, 0.0)), |c| w.span(c))?);
    if eig.is_none() && rad * (last - t[0]) / LONG > MOST {
        return Err(long(rad * (last - t[0])));
    }
    // the last step tried, its length and error over what is allowed, and how fast the error goes with the length
    let (mut was, mut order) = ((f64::INFINITY, 1.0), 0.0);
    // what rounding and the cut have added so far
    let (mut rounding, mut cut) = (0.0, 0.0);
    // in 32 bits the message starts so that "auto" hands the run to the CPU
    let short = w.eps > f64::EPSILON;
    let floor = |s: f64, x: f64| {
        Err::Fail(match short {
            true => format!(
                "in 32 bits, rounding passes tol = {tol:e} near time {s:.3e}: use device=\"cpu\" or a larger tol"
            ),
            false => format!(
                "near time {s:.3e} tol = {tol:e} is below what rounding allows here, about {x:.0e}: try a larger tol"
            ),
        })
    };
    while k < t.len() {
        qlay_core::go()?;
        if t[k] <= s {
            w.record(&mut out, &mut mean, t[k], &v, job.keep || k == t.len() - 1);
            k += 1;
            continue;
        }
        if let Some(each) = &eig {
            let at = t[k] - t[0];
            // eigh holds H to a few rounding units of its width, and each phase drifts by that times the time
            let e = 4.0 * w.eps * (n as f64 + 2.0 * rad * at);
            if e > tol {
                return Err(if e < 1.0 { floor(t[k], e) } else { long(rad * at) });
            }
            let g = C::from_polar(1.0, -mid * at);
            let y = each.iter().flat_map(|(e, u, x)| {
                let ph: Vec<C> = e.iter().map(|e| C::from_polar(1.0, -e * at)).collect();
                (0..n * r).map(move |ic| (0..n).map(|l| u[(ic / r, l)] * ph[l] * x[l * r + ic % r]).sum::<C>() * g)
            });
            (s, v) = (t[k], d.load(&y.collect::<Vec<C>>()));
            out.err.iter_mut().for_each(|x| *x = x.max(e));
            out.steps += 1;
            continue;
        }
        let mark = p.marks.iter().copied().find(|&m| m > s && m < last).unwrap_or(last);
        // a fixed H by Chebyshev: asked times inside the step come from its series at no cost, as many as fit
        let cheb = !moving && !p.fall;
        let stop = match (moving, cheb) {
            (true, _) => mark,
            (_, true) => mark.min(t[(k + INSIDE).min(t.len() - 1)]),
            _ => mark.min(t[k]),
        };
        let h = tau.min(stop - s);
        let mut h = p.clear(s, h, rate * h);
        if let Some(c) = &c0 {
            h = h.min(LONG / w.span(c)?.1);
        }
        let mut fast = 0.0;
        if grows {
            // between two looks at what is about to leave, the terms that raise do at most 1. A step of DOP853 looks at 5
            // times, at most 0.37 h apart. The series looks up to 75 times, and holds the levels near an edge for each: 4
            // copies of the state at most, or 1 of a large one
            fast = (0..5).map(|i| w.edge.speed(&w.coef(s + h * i as f64 / 4.0), b)).fold(0.0, f64::max);
            let copies = if b * r * w.n <= FEW { 4 } else { 1 };
            h = h.min(if rk { 2.7 } else { 75f64.min((copies * w.n / w.edge.rows.len().max(1)) as f64) } / fast);
        }
        let mut big = 0.0;
        if rk {
            big = w.big(s, h)?;
            while h * big > LIMIT {
                h = 0.995 * LIMIT / big;
                big = w.big(s, h)?;
            }
        }
        qlay_core::passes(s, h, stop)?;
        let end = if h == stop - s { stop } else { s + h };
        // every step may err by a few rounding units, whatever its share: their sum is the floor, checked below
        let ok = (rate * h).max(w.round(0));
        let inside: Vec<f64> = t[k..].iter().take_while(|&&a| cheb && a < end).take(INSIDE).map(|a| a - s).collect();
        let st = match rk {
            true => w.rk(s, h, &v, ok, t[k] < end, LIMIT / h - big)?,
            false => w.step(&c0, s, h, &v, ok, &inside)?,
        };
        let (most, part) = w.seen.replace((vec![0.0; b], vec![0.0; p.dims.len()]));
        let ok = ok.max(w.round(st.work));
        let worst = st.err.iter().fold(0.0, |a: f64, &e| if e.is_nan() { f64::INFINITY } else { a.max(e) });
        let (own, ok) = (ok, if worst > ok { ok.max(p.blur(s, h)) } else { ok });
        if !worst.is_finite() {
            return Err(Err::Fail(format!(
                "near time {s:.3e} the state is no longer finite: a number in H may be too large"
            )));
        }
        // an asked time inside the step must land within its share
        let wide = if moving && t[k] < end { st.wide.iter().copied().fold(0.0, f64::max) } else { 0.0 };
        let wider = 0.9 * (0.9 * share * within / wide).powf(1.0 / (st.order + 1.0));
        // the error can fall off faster than its order when the state hardly holds the far ends of H: it goes as the last
        // two steps of different lengths show, or steps too long and too short take turns
        let q = (worst / ok).max(f64::MIN_POSITIVE);
        let len = (h / was.0).ln();
        if len.abs() > 0.1 {
            (was, order) = ((h, q), ((q / was.1).ln() / len).clamp(st.order, 5.0 * st.order));
        }
        let mut next = h * (0.9 * q.powf(-1.0 / order)).min(wider).clamp(0.1, 4.0);
        if worst > ok || wide > 0.9 * share * within {
            tau = next.min(h * 0.9);
            continue;
        }
        if grows {
            let top = most.iter().copied().fold(0.0, f64::max);
            if top > rate {
                let to = match grown(p, &w.dims, &part) {
                    Ok(to) => to,
                    // no room left: on in shorter steps, to say when
                    Err(_) if h * fast > 0.1 => {
                        tau = h / 2.0;
                        continue;
                    }
                    Err(part) => return Err(Err::Full { part, t: s }),
                };
                v = d.load(&size::resize(&d.read(&v), &w.dims, &to, r));
                w = Pure::new(d, p, r, to);
                continue;
            }
            out.err.iter_mut().zip(&most).for_each(|(e, m)| *e += m * h);
            cut += top * h;
        }
        // asked times inside a step: of a fixed H from its series, of a moving H from the slopes of DOP853, or by one
        // Magnus step from its start, whose error goes as its length^5
        let mut got = st.inside.iter();
        while k < t.len() && t[k] < end {
            let at = t[k] - s;
            let late = |extra: &mut [f64], f: f64, e: f64| {
                extra.iter_mut().zip(&st.wide).for_each(|(x, q)| *x = x.max(f * q + e));
            };
            let y = match got.next() {
                Some(y) => w.sum(ONE[0], Some(y), 0.0, &[], &[]),
                None if rk => {
                    late(&mut extra, 1.0, w.round(0));
                    w.inner(&v, &st, h, at)
                }
                None => {
                    let (y, e, work) = w.magnus(s, at, &v, ok / 64.0)?;
                    late(&mut extra, (at / h).powi(5), e + w.round(work));
                    y
                }
            };
            w.record(&mut out, &mut mean, t[k], &if p.fall { y } else { w.unit(&y) }, job.keep || k == t.len() - 1);
            k += 1;
        }
        (s, v) = (end, if p.fall { st.y } else { w.unit(&st.y) });
        rounding += w.round(st.work) + if worst > own { worst } else { 0.0 };
        out.err.iter_mut().zip(&st.err).for_each(|(e, x)| *e += x + w.round(st.work));
        if out.err.iter().zip(&extra).any(|(e, x)| e + x > tol) {
            // each share holds, and what rounding adds past them is twice its sum at most
            return Err(match 20.0 * rounding > tol {
                true => floor(s, 10.0 * rounding * (last - t[0]) / (s - t[0])),
                false => Err::Fail(format!("near time {s:.3e} the error passed tol = {tol:e}")),
            });
        }
        out.steps += 1;
        if moving {
            if rk {
                next = next.min(0.995 * LIMIT / big);
            }
            tau = next.max(2.0 * qlay_core::tick(s));
        }
        slow = if (last - s) / h > MOST { slow + 1 } else { 0 };
        if slow % 1000 == 999 {
            p.lasts(s, h, last)?;
        }
        if room {
            let (mut x, mut dims, mut cost) = (d.read(&v), w.dims.clone(), 0.0);
            // a shrink pays from the cut's share of the run so far, what the leak and earlier shrinks left of it
            while let Some((to, y, c)) = size::shrink(p, &dims, r, &x, rate * (s - t[0]) - cut - cost) {
                (dims, x, cost) = (to, y, cost + c);
            }
            if dims != w.dims {
                v = d.load(&x);
                w = Pure::new(d, p, r, dims);
                out.err.iter_mut().for_each(|e| *e += cost);
                cut += cost;
            }
        }
    }
    out.err.iter_mut().zip(&extra).for_each(|(e, x)| *e += x);
    let k = p.track.len();
    out.mean = (0..b).flat_map(|j| mean.iter().flat_map(move |m: &Vec<C>| m[j * k..(j + 1) * k].to_vec())).collect();
    out.sem = vec![0.0; out.mean.len()];
    Ok(out)
}

/// `dims` with the parts grown that leak the most, by `part`, or the one that has no room left.
fn grown(p: &Prog, dims: &[usize], part: &[f64]) -> Result<Vec<usize>, usize> {
    let top = part.iter().copied().fold(0.0, f64::max);
    let mut most = (0..part.len()).filter(|&q| part[q] > top / 4.0);
    most.try_fold(dims.to_vec(), |to, q| size::grow(p, &to, q).ok_or(q))
}

/// An exponential: the end, the states at times inside, what was left, and how many times `H` was applied.
type Expo<B> = (B, Vec<B>, f64, usize);

/// The run at one set of sizes: `H` and each tracked operator made ready once.
struct Pure<'a, D: Dev> {
    d: &'a D,
    p: &'a Prog,
    dims: Vec<usize>,
    n: usize,
    r: usize,
    /// `H` and each tracked operator made ready.
    op: D::Op,
    track: Vec<Option<D::Op>>,
    /// The tracked operators that are still diagonals, as those of every run are, have no `Op`: they are the columns of
    /// this table, (batch, D, columns).
    table: Vec<C>,
    /// The tapes of `H`, each once, and which of them each term has.
    tape: Vec<Term>,
    of: Vec<usize>,
    /// A bound on each term of `H` at `dims`, and its values when it is one diagonal, or none.
    size: Vec<f64>,
    diag: Vec<Option<&'a [C]>>,
    eps: f64,
    /// What `H` carries out of these sizes, and the most the looks of this step saw leave: by batch entry, and by part.
    edge: size::Edge,
    seen: RefCell<(Vec<f64>, Vec<f64>)>,
}

/// A step: the state at its end, the error by batch entry without rounding, and how many times `H` was applied.
struct Step<B> {
    y: B,
    err: Vec<f64>,
    work: usize,
    /// How far an asked time inside the step may land off, by batch entry.
    wide: Vec<f64>,
    /// The error over the step's length goes as its length to this power.
    order: f64,
    /// For an H fixed in time, the state at each asked time inside the step.
    inside: Vec<B>,
    /// The slopes of DOP853, and the number taken off `H` in them.
    k: Vec<B>,
    mid0: f64,
}

impl<'a, D: Dev> Pure<'a, D> {
    fn new(d: &'a D, p: &'a Prog, r: usize, dims: Vec<usize>) -> Self {
        // H is Hermitian without `fall`, so half of each term and its mirror: for a term that is zero twice in a row, as
        // one that raises a qubit is, the two act on spaces apart, and are together no larger than one
        let twice =
            |&(i, l): &(usize, usize)| matches!(p.loc[l], Loc::Band { off, .. } if 2 * off.unsigned_abs() >= dims[i]);
        let half = |k: &Term| if !p.fall && k.f.iter().any(twice) { 0.5 } else { 1.0 };
        let size = |k: &Term| k.f.iter().map(|&(i, l)| size::norm(&p.loc[l], dims[i])).product::<f64>() * half(k);
        let size = p.h.iter().map(size).collect();
        let diag =
            p.h.iter()
                .map(|k| match k.f[..] {
                    [] => Some(&ONE[..]),
                    [(i, l)] => match &p.loc[l] {
                        Loc::Band { off: 0, vals } => Some(&vals[..dims[i].min(vals.len())]),
                        _ => None,
                    },
                    _ => None,
                })
                .collect();
        let eps = if d.bits() == 32 { f32::EPSILON as f64 } else { f64::EPSILON };
        let n = dims.iter().product::<usize>();
        let flat = |k: &Term| !moves(k) && k.f.iter().all(|&(_, l)| matches!(p.loc[l], Loc::Band { off: 0, .. }));
        let flat = |o: &&Vec<Term>| p.track.len() * p.batch * n <= FEW && o.iter().all(flat);
        let cols: Vec<_> = p.track.iter().filter(flat).map(|o| (o, p.coef(o, 0.0))).collect();
        let value = |i: usize, f: &[(usize, usize)], c: C| {
            f.iter().fold(c, |c, &(q, l)| match &p.loc[l] {
                Loc::Band { vals, .. } => c * vals[i / dims[q + 1..].iter().product::<usize>() % dims[q]],
                Loc::Full { .. } => c,
            })
        };
        let row = |bi: usize| {
            let (b, i) = (bi / n, bi % n);
            cols.iter().map(move |(o, c)| {
                o.iter().zip(c.iter().skip(b).step_by(p.batch)).map(|(k, &c)| value(i, &k.f, c)).sum()
            })
        };
        let table = (0..p.batch * n).flat_map(row).collect();
        let track = p.track.iter().map(|o| (!flat(&o)).then(|| d.op(p, &dims, o))).collect();
        let op = d.op(p, &dims, &p.h);
        let mut tape: Vec<Term> = vec![];
        let place = |k: &Term| {
            tape.iter().position(|t| t.tape == k.tape).unwrap_or_else(|| {
                tape.push(Term { f: vec![], tape: k.tape.clone() });
                tape.len() - 1
            })
        };
        let of = p.h.iter().map(place).collect();
        let (edge, seen) = (size::Edge::new(p, &dims), RefCell::new((vec![0.0; p.batch], vec![0.0; dims.len()])));
        Pure { d, p, n, dims, r, op, track, table, tape, of, size, diag, eps, edge, seen }
    }

    /// The levels of `x` that `H` carries out, (batch, levels, r).
    // ponytail: a GPU sends the whole state for them: a pick on the device, when it matters
    fn near(&self, x: &D::Buf) -> Vec<C> {
        let (x, r) = (self.d.read(x), self.r);
        x.chunks(self.n * r).flat_map(|x| self.edge.rows.iter().flat_map(|i| &x[i * r..][..r])).copied().collect()
    }

    /// Looks at what leaves, where `c` are the numbers of `H` and `x` is what `near` gives.
    fn see(&self, c: &[C], x: &[C]) {
        let ((e, part), mut seen) = (self.edge.leak(c, self.p.batch, x, self.dims.len()), self.seen.borrow_mut());
        let top = |e: &[f64]| e.iter().copied().fold(0.0, f64::max);
        if top(&e) > top(&seen.0) {
            seen.1 = part;
        }
        seen.0.iter_mut().zip(e).for_each(|(a, e)| *a = e.max(*a));
    }

    fn watch(&self, c: &[C], x: &D::Buf) {
        if !self.edge.rows.is_empty() {
            self.see(c, &self.near(x));
        }
    }

    /// What the cut adds by time `t` through part `q` in batch entry `j` of a run by one eigh: twice the integral of
    /// `|Q H v|`, at most `2 sqrt(t int |Q H v|^2)`, where the integral is known for each pair of eigenvectors.
    fn gone(&self, c: &[C], j: usize, (e, u, x): &(Vec<f64>, Mat<C>, Vec<C>), q: usize, t: f64) -> f64 {
        let (n, r, mut g) = (self.n, self.r, vec![C::default(); self.n * self.n]);
        for w in self.edge.ways.chunk_by(|a, b| a.to == b.to).filter(|w| w[0].out >> q & 1 == 1) {
            let one =
                |l: usize| w.iter().map(|w| c[w.k * self.p.batch + j] * w.z * u[(self.edge.rows[w.from], l)]).sum();
            let y: Vec<C> = (0..n).map(one).collect();
            g.chunks_mut(n).zip(&y).for_each(|(g, a)| g.iter_mut().zip(&y).for_each(|(g, y)| *g += a.conj() * y));
        }
        let pair = |(lm, g): (usize, &C)| {
            let (l, m) = (lm / n, lm % n);
            let xx: C = (0..r).map(|i| x[l * r + i].conj() * x[m * r + i]).sum();
            // the mean of exp(i z) up to this z
            let z = (e[l] - e[m]) * t;
            let mean = if z.abs() < 1e-8 { ONE[0] } else { C::new(z.sin(), 1.0 - z.cos()) / z };
            (g * xx * mean).re
        };
        2.0 * t * g.iter().enumerate().map(pair).sum::<f64>().max(0.0).sqrt()
    }

    /// The numbers of `H` at time `t`, (terms, batch), working out each tape once.
    fn coef(&self, t: f64) -> Vec<C> {
        let (c, b) = (self.p.coef(&self.tape, t), self.p.batch);
        self.of.iter().flat_map(|&k| c[k * b..][..b].to_vec()).collect()
    }

    /// The largest half-width of `H` from `s` to `s + h`, about its middle at `s`.
    fn big(&self, s: f64, h: f64) -> Result<f64, Err> {
        let mid = self.span(&self.coef(s))?.0;
        (0..5).try_fold(0.0, |big: f64, i| {
            let (m, rad) = self.span(&self.coef(s + h * i as f64 / 4.0))?;
            Ok(big.max(rad + (m - mid).abs()))
        })
    }

    /// `a (x + h sum w k)`
    fn sum(&self, a: C, x: Option<&D::Buf>, h: f64, w: &[f64], k: &[D::Buf]) -> D::Buf {
        let zero = || self.d.zero(self.p.batch * self.n * self.r);
        let mut y = zero();
        if let Some(x) = x {
            self.d.axpy(&ONE, x, &mut y);
        }
        self.d.sum(&w.iter().map(|w| h * w).collect::<Vec<_>>(), k, &mut y);
        if a == ONE[0] {
            return y;
        }
        let mut z = zero();
        self.d.axpy(&[a], &y, &mut z);
        z
    }

    /// The middle and half-width of an interval that holds the spectrum of `sum c T` for every batch entry. Without
    /// `fall` the sum is Hermitian, so a diagonal term adds the range of the real parts of its values; another adds
    /// `-|c T|..|c T|`. With `fall` the half-width is a bound on the size of the sum.
    fn span(&self, c: &[C]) -> Result<(f64, f64), Err> {
        let b = self.p.batch;
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for j in 0..b {
            let (mut l, mut h) = (0.0, 0.0);
            for (k, z) in c.iter().skip(j).step_by(b).enumerate() {
                match self.diag[k] {
                    Some(v) if !self.p.fall => {
                        let re = v.iter().map(|v| (z * v).re);
                        l += re.clone().fold(f64::INFINITY, f64::min);
                        h += re.fold(f64::NEG_INFINITY, f64::max);
                    }
                    _ => {
                        l -= z.norm() * self.size[k];
                        h += z.norm() * self.size[k];
                    }
                }
            }
            (lo, hi) = (lo.min(l), hi.max(h));
        }
        match (lo + hi).is_finite() && hi >= lo {
            true => Ok(((lo + hi) / 2.0, (hi - lo) / 2.0)),
            false => Err(Err::Fail("a number in H is not finite".into())),
        }
    }

    /// A step of `h` from `s` with the target error `ok`: the exponential of `H` when its numbers `c0` are fixed, or else
    /// Magnus steps.
    fn step(
        &self,
        c0: &Option<Vec<C>>,
        s: f64,
        h: f64,
        x: &D::Buf,
        ok: f64,
        inside: &[f64],
    ) -> Result<Step<D::Buf>, Err> {
        let b = self.p.batch;
        if let Some(c) = c0 {
            let (y, inside, e, work) = self.expo(c, h, x, ok / 4.0, inside)?;
            let (err, wide) = (vec![e; b], vec![]);
            return Ok(Step { y, err, work, wide, order: 4.0, inside, k: vec![], mid0: 0.0 });
        }
        // the halves, the whole, and the halves lifted by their difference
        let tail = ok / 64.0;
        let (big, e1, w1) = self.magnus(s, h, x, tail)?;
        let (mid, e2, w2) = self.magnus(s, h / 2.0, x, tail)?;
        let (mut y, e3, w3) = self.magnus(s + h / 2.0, h / 2.0, &mid, tail)?;
        let mut z = self.d.zero(b * self.n * self.r);
        self.d.axpy(&vec![ONE[0]; b], &y, &mut z);
        self.d.axpy(&vec![-ONE[0]; b], &big, &mut z);
        self.d.axpy(&vec![C::new(1.0 / 15.0, 0.0); b], &z, &mut y);
        let work = w1 + w2 + w3;
        let diff = self.norms(&z);
        let err = diff.iter().map(|q| q / 15.0 + e1 + e2 + e3).collect();
        let wide = diff.iter().map(|q| q * 16.0 / 15.0).collect();
        let (inside, k) = (vec![], vec![]);
        Ok(Step { y, err, work, wide, order: 4.0, inside, k, mid0: 0.0 })
    }

    /// A step of `h` from `s` by Dormand and Prince's Runge-Kutta of order 8 (DOP853: Hairer, Nørsett and Wanner, Solving
    /// Ordinary Differential Equations I, II.10), with the four more slopes `inner` takes when times are asked `inside`.
    fn rk(&self, s: f64, h: f64, x: &D::Buf, ok: f64, inside: bool, room: f64) -> Result<Step<D::Buf>, Err> {
        let (d, b, r) = (self.d, self.p.batch, self.r);
        let slope = |i: usize, k: &[D::Buf], mid0: f64| {
            let t = s + NODE[i] * h;
            let c: Vec<C> = self.coef(t).iter().map(|z| z * C::new(0.0, -1.0)).collect();
            if c.iter().any(|z| !z.is_finite()) {
                return Err(Err::Fail(format!("a number in H is not finite at time {t:.3e}")));
            }
            let (y, mut k) = (self.sum(ONE[0], Some(x), h, A[i], k), d.zero(b * self.n * r));
            if matches!(i, 0 | 4 | 8 | 10) {
                self.watch(&c, &y);
            }
            d.on(&self.op, &c, false, r, &y, &mut k);
            if mid0 != 0.0 {
                d.axpy(&vec![C::new(0.0, mid0); b], &y, &mut k);
            }
            Ok(k)
        };
        // a number taken off H only turns the phase, put back at the end: the state's own energy, where it turns slowest,
        // as near as the half-width of H still leaves `room` for
        let (mid, mut first) = (self.span(&self.coef(s))?.0, slope(0, &[], 0.0)?);
        let sum = |y: &D::Buf| d.dots(x, y, self.n, r).iter().sum::<C>();
        let mid0 = mid + (-sum(&first).im / sum(x).re - mid).clamp(-room, room);
        d.axpy(&vec![C::new(0.0, mid0); b], x, &mut first);
        let mut k: Vec<D::Buf> = Vec::with_capacity(16);
        k.push(first);
        for i in 1..12 {
            k.push(slope(i, &k, mid0)?);
        }
        // DOP853 joins its estimates to one that goes as order 8, while the error goes as order 9 and the root of their
        // ratio as the step: 12 times both covered 99 % of 55000 random steps, and the sum of any few. It is at most twice
        // the first, as the ratio of two that are mere rounding is anything. Where e5 crosses zero by chance, what the
        // estimate of order 3 says of order 8. A time inside is off by at most 5 times the larger of the last two
        let [e5, e3] = [&E5, &E3].map(|e| self.norms(&self.sum(ONE[0], None, h, e, &k)));
        let est = |most: f64| {
            let one = |(&a, &b): (&f64, &f64)| match a {
                0.0 => 0.0,
                a => (a * a / (a * a + 0.01 * b * b).sqrt() * (most * (a / b).sqrt()).min(2.0)).max(0.1 * b * b),
            };
            e5.iter().zip(&e3).map(one).collect::<Vec<f64>>()
        };
        let err = est(12.0);
        let ok = if err.iter().any(|e| *e > ok) { ok.max(self.p.blur(s, h)) } else { ok };
        let wide = est(f64::INFINITY).iter().map(|e| 5.0 * e).collect();
        let y = self.sum(C::from_polar(1.0, -mid0 * h), Some(x), h, &B, &k);
        self.watch(&self.coef(s + h), &y);
        if inside && err.iter().all(|e| *e <= ok) {
            for i in 12..16 {
                k.push(slope(i, &k, mid0)?);
            }
        }
        // the slopes enter times h: about the rounding of one sum
        Ok(Step { y, err, work: 0, wide, order: 8.0, inside: vec![], k, mid0 })
    }

    /// The state `at` after the start `x` of a step of `rk`, from its slopes: the polynomial of order 7 that goes with it.
    fn inner(&self, x: &D::Buf, st: &Step<D::Buf>, h: f64, at: f64) -> D::Buf {
        let u = at / h;
        let z = u * (1.0 - u);
        let w = |i: usize| {
            let (b, first, end) = (B.get(i).copied().unwrap_or(0.0), f64::from(i == 0), f64::from(i == 12));
            let p = P[0][i] + u * P[1][i] + z * (P[2][i] + u * P[3][i]);
            b * u + (first - b) * z + (2.0 * b - first - end) * u * z + z * z * p
        };
        self.sum(C::from_polar(1.0, -st.mid0 * at), Some(x), h, &std::array::from_fn::<f64, 16, _>(w), &st.k)
    }

    /// The commutator-free Magnus step of order 4 from `s`: `exp` of `H` at its two Gauss points, mixed one way and then
    /// the other.
    fn magnus(&self, s: f64, h: f64, x: &D::Buf, tail: f64) -> Result<(D::Buf, f64, usize), Err> {
        let g = 3f64.sqrt() / 6.0;
        let (c1, c2) = (self.coef(s + (0.5 - g) * h), self.coef(s + (0.5 + g) * h));
        let mix = |a: f64, b: f64| -> Vec<C> { c1.iter().zip(&c2).map(|(x, y)| x * a + y * b).collect() };
        let (y, _, e1, w1) = self.expo(&mix(0.5 + 2.0 * g, 0.5 - 2.0 * g), h / 2.0, x, tail, &[])?;
        let (y, _, e2, w2) = self.expo(&mix(0.5 - 2.0 * g, 0.5 + 2.0 * g), h / 2.0, &y, tail, &[])?;
        Ok((y, e1 + e2, w1 + w2))
    }

    /// `exp(-i h sum c T) x`, its series cut where the rest is under `tail` times the size of `x`: with the same at
    /// each offset `inside` the step, what was left, and how many times `H` was applied.
    fn expo(&self, c: &[C], h: f64, x: &D::Buf, tail: f64, inside: &[f64]) -> Result<Expo<D::Buf>, Err> {
        let (d, b, r) = (self.d, self.p.batch, self.r);
        let all = |a: C| vec![a; b];
        let times = |x: &D::Buf, a: &[C]| {
            let mut y = d.zero(b * self.n * r);
            d.axpy(a, x, &mut y);
            y
        };
        // the terms without factors only turn each batch entry's phase: kept out of the products, where a large one
        // would cancel against mid
        let (mut c, mut one) = (c.to_vec(), vec![C::default(); b]);
        for (_, c) in self.p.h.iter().zip(c.chunks_mut(b)).filter(|(k, _)| k.f.is_empty()) {
            one.iter_mut().zip(c).for_each(|(o, z)| *o += std::mem::take(z));
        }
        self.watch(&c, x);
        let (mid, rad) = self.span(&c)?;
        let phase = |a: f64| -> Vec<C> { one.iter().map(|z| (C::new(0.0, -a) * (z + mid)).exp()).collect() };
        if rad * h == 0.0 {
            return Ok((times(x, &phase(h)), inside.iter().map(|&a| times(x, &phase(a))).collect(), 0.0, 0));
        }
        if self.p.fall {
            // Taylor's series in pieces of size 1 at most, each cut where 2 x^(m+1) / (m+1)! is under its share
            let pieces = (rad * h).ceil();
            let (dt, mut m, mut f) = (h / pieces, 0, 1.0);
            while 2.0 * f * rad * dt / (m + 1) as f64 > tail / pieces {
                m += 1;
                f *= rad * dt / m as f64;
            }
            let ch: Vec<C> = c.iter().map(|c| c * C::new(0.0, -dt)).collect();
            let mut y = times(x, &phase(h));
            for _ in 0..pieces as usize {
                qlay_core::go()?;
                let (mut sum, mut u, mut k) = (times(&y, &all(ONE[0])), y, 1.0);
                for j in 1..=m {
                    let mut next = d.zero(b * self.n * r);
                    d.on(&self.op, &ch, false, r, &u, &mut next);
                    k /= j as f64;
                    d.axpy(&all(C::new(k, 0.0)), &next, &mut sum);
                    u = next;
                }
                y = sum;
                self.watch(&c, &y);
            }
            return Ok((y, vec![], 2.0 * f * rad * dt / (m + 1) as f64 * pieces, m * pieces as usize));
        }
        // with Ĥ = (H - mid) / rad and q_k = 2 (-i)^k T_k(Ĥ) x for k > 0: q_(k+1) = q_(k-1) - 2i Ĥ q_k from q_0 = 2 x,
        // and the exponential is exp(-i mid h) (J_0 x + sum J_k q_k) with J_k Bessel's at rad h
        let looks = (self.edge.speed(&c, b) * h).ceil() as usize;
        // what leaves goes as `looks` times what is left
        let tail = tail / (1 + 4 * looks) as f64;
        let (j, rest) = bessel(rad * h, tail);
        // the levels near an edge at each look, from the same q_k, but for the phase
        let ls: Vec<Vec<f64>> = (1..=looks).map(|l| bessel(rad * h * l as f64 / looks as f64, tail).0).collect();
        let mut near = vec![vec![C::default(); b * self.edge.rows.len() * r]; looks];
        let mut look = |k: usize, cur: &D::Buf| {
            let x = if looks > 0 { self.near(cur) } else { vec![] };
            for (j, y) in ls.iter().zip(&mut near) {
                if let Some(jk) = j.get(k) {
                    y.iter_mut().zip(&x).for_each(|(y, x)| *y += x * jk);
                }
            }
        };
        // the asked times a inside the step: the same q_k, with Bessel's at rad a, each cut where its own rest is
        let js: Vec<(Vec<f64>, Vec<C>)> = inside.iter().map(|&a| (bessel(rad * a, tail).0, phase(a))).collect();
        let rest = inside.iter().map(|&a| bessel(rad * a, tail).1).fold(rest, f64::max);
        let at = |k: usize, cur: &D::Buf, ys: &mut Vec<D::Buf>| {
            for ((j, ph), y) in js.iter().zip(ys) {
                if let Some(jk) = j.get(k) {
                    d.axpy(&ph.iter().map(|p| p * jk).collect::<Vec<C>>(), cur, y);
                }
            }
        };
        let c2: Vec<C> = c.iter().map(|c| c * C::new(0.0, -2.0 / rad)).collect();
        let next = |from: &D::Buf, into: &mut D::Buf| {
            d.on(&self.op, &c2, false, r, from, into);
            if mid != 0.0 {
                d.axpy(&all(C::new(0.0, 2.0 * mid / rad)), from, into);
            }
        };
        // x, y, and the two last q_k: 4 states, and the ones inside
        let ph = phase(h);
        let mut y = times(x, &ph.iter().map(|p| p * j[0]).collect::<Vec<C>>());
        let mut ys: Vec<D::Buf> = inside.iter().map(|_| d.zero(b * self.n * r)).collect();
        at(0, x, &mut ys);
        look(0, x);
        if j.len() > 1 {
            let (mut prev, mut cur) = (times(x, &all(C::new(2.0, 0.0))), d.zero(b * self.n * r));
            next(x, &mut cur);
            for (k, jk) in j.iter().enumerate().skip(1) {
                if k > 1 {
                    qlay_core::go()?;
                    next(&cur, &mut prev);
                    std::mem::swap(&mut prev, &mut cur);
                }
                d.axpy(&ph.iter().map(|p| p * jk).collect::<Vec<C>>(), &cur, &mut y);
                at(k, &cur, &mut ys);
                look(k, &cur);
            }
        }
        near.iter().for_each(|x| self.see(&c, x));
        Ok((y, ys, rest, j.len() - 1))
    }

    /// What rounding adds in a step that applied `H` `work` times: about one unit of rounding for each.
    fn round(&self, work: usize) -> f64 {
        self.eps * (work + 4) as f64
    }

    /// The size of each batch entry.
    fn norms(&self, x: &D::Buf) -> Vec<f64> {
        let z = self.d.dots(x, x, self.n, self.r);
        z.chunks(self.r).map(|z| z.iter().map(|z| z.re).sum::<f64>().sqrt()).collect()
    }

    /// `x` with total chance 1 in each batch entry.
    fn unit(&self, x: &D::Buf) -> D::Buf {
        let a: Vec<C> = self.norms(x).iter().map(|q| C::new(1.0 / q, 0.0)).collect();
        let mut y = self.d.zero(a.len() * self.n * self.r);
        self.d.axpy(&a, x, &mut y);
        y
    }

    /// Keeps the means at time `t` and, with `keep`, the state.
    fn record(&self, out: &mut Out, mean: &mut Vec<Vec<C>>, t: f64, x: &D::Buf, keep: bool) {
        mean.push(self.look(t, x));
        if keep {
            for (j, x) in self.d.read(x).chunks(self.n * self.r).enumerate() {
                out.v[j].push(x.to_vec());
                out.r[j].push(self.r);
                out.dims[j].push(self.dims.clone());
            }
        }
    }

    /// The mean of each tracked operator at time `t`, (batch, track).
    fn look(&self, t: f64, v: &D::Buf) -> Vec<C> {
        let (d, p, b) = (self.d, self.p, self.p.batch);
        // each column of the table against the chance of each level
        let m = self.track.iter().filter(|o| o.is_none()).count();
        let mut flat = vec![C::default(); b * m];
        if m > 0 {
            let levels = d.read(v);
            for (i, (x, w)) in levels.chunks(self.r).zip(self.table.chunks(m)).enumerate() {
                let q: f64 = x.iter().map(|z| z.norm_sqr()).sum();
                flat[i / self.n * m..].iter_mut().zip(w).for_each(|(s, w)| *s += w * q);
            }
        }
        let mut col = 0..m;
        let ms: Vec<Vec<C>> = (p.track.iter().zip(&self.track))
            .map(|(o, op)| {
                let Some(op) = op else {
                    let k = col.next().expect("a column");
                    return flat.chunks(m).map(|f| f[k]).collect();
                };
                let c = p.coef(o, t);
                let mut y = d.zero(b * self.n * self.r);
                d.on(op, &c, false, self.r, v, &mut y);
                d.dots(v, &y, self.n, self.r).chunks(self.r).map(|z| z.iter().sum()).collect()
            })
            .collect();
        (0..b).flat_map(|j| ms.iter().map(move |m| m[j])).collect()
    }
}

// DOP853 as in Hairer, Nørsett and Wanner: the stages, then the end and three more for times inside, the weights, the
// nodes, the two error estimates, and the last four numbers of the polynomial inside
#[rustfmt::skip]
const A: [&[f64]; 16] = [
    &[],
    &[0.05260015195876773],
    &[0.0197250569845379, 0.0591751709536137],
    &[0.02958758547680685, 0.0, 0.08876275643042054],
    &[0.2413651341592667, 0.0, -0.8845494793282861, 0.924834003261792],
    &[0.037037037037037035, 0.0, 0.0, 0.17082860872947386, 0.12546768756682242],
    &[0.037109375, 0.0, 0.0, 0.17025221101954405, 0.06021653898045596, -0.017578125],
    &[0.03709200011850479, 0.0, 0.0, 0.17038392571223998, 0.10726203044637328, -0.015319437748624402, 0.008273789163814023],
    &[0.6241109587160757, 0.0, 0.0, -3.3608926294469414, -0.868219346841726, 27.59209969944671, 20.154067550477894, -43.48988418106996],
    &[0.47766253643826434, 0.0, 0.0, -2.4881146199716677, -0.590290826836843, 21.230051448181193, 15.279233632882423, -33.28821096898486, -0.020331201708508627],
    &[-0.9371424300859873, 0.0, 0.0, 5.186372428844064, 1.0914373489967295, -8.149787010746927, -18.52006565999696, 22.739487099350505, 2.4936055526796523, -3.0467644718982196],
    &[2.273310147516538, 0.0, 0.0, -10.53449546673725, -2.0008720582248625, -17.9589318631188, 27.94888452941996, -2.8589982771350235, -8.87285693353063, 12.360567175794303, 0.6433927460157636],
    &B,
    &[0.056167502283047954, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25350021021662483, -0.2462390374708025, -0.12419142326381637, 0.15329179827876568, 0.00820105229563469, 0.007567897660545699, -0.008298],
    &[0.03183464816350214, 0.0, 0.0, 0.0, 0.0, 0.028300909672366776, 0.053541988307438566, -0.05492374857139099, 0.0, 0.0, -0.00010834732869724932, 0.0003825710908356584, -0.00034046500868740456, 0.1413124436746325],
    &[-0.42889630158379194, 0.0, 0.0, 0.0, 0.0, -4.697621415361164, 7.683421196062599, 4.06898981839711, 0.3567271874552811, 0.0, 0.0, 0.0, -0.0013990241651590145, 2.9475147891527724, -9.15095847217987],
];
#[rustfmt::skip]
const B: [f64; 12] = [0.054293734116568765, 0.0, 0.0, 0.0, 0.0, 4.450312892752409, 1.8915178993145003, -5.801203960010585, 0.3111643669578199, -0.1521609496625161, 0.20136540080403034, 0.04471061572777259];
#[rustfmt::skip]
const NODE: [f64; 16] = [0.0, 0.05260015195876773, 0.0789002279381516, 0.1183503419072274, 0.2816496580927726, 0.3333333333333333, 0.25, 0.3076923076923077, 0.6512820512820513, 0.6, 0.8571428571428571, 1.0, 1.0, 0.1, 0.2, 0.7777777777777778];
#[rustfmt::skip]
const E5: [f64; 12] = [0.01312004499419488, 0.0, 0.0, 0.0, 0.0, -1.2251564463762044, -0.4957589496572502, 1.6643771824549864, -0.35032884874997366, 0.3341791187130175, 0.08192320648511571, -0.022355307863886294];
#[rustfmt::skip]
const E3: [f64; 12] = [-0.18980075407240762, 0.0, 0.0, 0.0, 0.0, 4.450312892752409, 1.8915178993145003, -5.801203960010585, -0.4226823213237919, -0.1521609496625161, 0.20136540080403034, 0.02265179219836082];

#[rustfmt::skip]
const P: [[f64; 16]; 4] = [
    [-8.428938276109013, 0.0, 0.0, 0.0, 0.0, 0.5667149535193777, -3.0689499459498917, 2.38466765651207, 2.117034582445028, -0.871391583777973, 2.2404374302607883, 0.6315787787694688, -0.08899033645133331, 18.148505520854727, -9.194632392478356, -4.436036387594894],
    [10.427508642579134, 0.0, 0.0, 0.0, 0.0, 242.28349177525817, 165.20045171727028, -374.5467547226902, -22.113666853125306, 7.733432668472264, -30.674084731089398, -9.332130526430229, 15.697238121770845, -31.139403219565178, -9.35292435884448, 35.81684148639408],
    [19.985053242002433, 0.0, 0.0, 0.0, 0.0, -387.0373087493518, -189.17813819516758, 527.8081592054236, -11.57390253995963, 6.8812326946963, -1.0006050966910838, 0.7777137798053443, -2.778205752353508, -60.19669523126412, 84.32040550667716, 11.99229113618279],
    [-25.69393346270375, 0.0, 0.0, 0.0, 0.0, -154.18974869023643, -231.5293791760455, 357.6391179106141, 93.40532418362432, -37.45832313645163, 104.0996495089623, 29.8402934266605, -43.53345659001114, 96.32455395918828, -39.17726167561544, -149.72683625798564],
];

/// `J_0(x) .. J_m(x)` by Miller's backward recurrence, with `m` the first order after which `sum 2 |J_k|` is under `tail`,
/// and that sum.
fn bessel(x: f64, tail: f64) -> (Vec<f64>, f64) {
    if x < 1e-6 {
        // (x / 2)^k / k!, within x^2 / 4 of each, and 1 - x^2 / 4
        let mut f = vec![1.0 - x * x / 4.0, x / 2.0];
        while 2.0 * f[f.len() - 1] > tail {
            f.push(f[f.len() - 1] * x / 2.0 / f.len() as f64);
        }
        let rest = 2.0 * f.pop().unwrap_or(0.0);
        return (f, rest);
    }
    let top = (x + 12.0 + 15.0 * x.cbrt()) as usize;
    let mut f = vec![0.0; top + 2];
    f[top] = 1.0;
    for k in (1..=top).rev() {
        f[k - 1] = 2.0 * k as f64 / x * f[k] - f[k + 1];
        if f[k - 1].abs() > 1e250 {
            f.iter_mut().for_each(|v| *v *= 1e-250);
        }
    }
    // J_0^2 + 2 sum J_k^2 = 1 gives the size, and J_0 + 2 sum J_2k = 1 the sign
    let big = f.iter().fold(0.0, |a: f64, v| a.max(v.abs()));
    f.iter_mut().for_each(|v| *v /= big);
    let sq = f[0] * f[0] + 2.0 * f[1..].iter().map(|v| v * v).sum::<f64>();
    let s = sq.sqrt().copysign(f[0] + 2.0 * f[2..].iter().step_by(2).sum::<f64>());
    f.iter_mut().for_each(|v| *v /= s);
    let (mut m, mut rest) = (top + 1, 0.0);
    while m > 0 && rest + 2.0 * f[m].abs() <= tail {
        rest += 2.0 * f[m].abs();
        m -= 1;
    }
    f.truncate(m + 1);
    (f, rest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eigh;
    use qlay_core::{Cpu, Term};

    const I: C = C::new(0.0, 1.0);

    fn term(f: Vec<(usize, usize)>, tape: Vec<(u8, u32)>) -> Term {
        Term { f, tape }
    }
    fn band(off: isize, d: usize, f: impl Fn(usize) -> f64) -> Loc {
        Loc::Band { off, vals: (0..d).map(|i| C::new(f(i), 0.0)).collect() }
    }
    /// `a`, `a†` and `n` of a mode of `d` levels.
    fn mode(d: usize) -> Vec<Loc> {
        let a = band(1, d, |i| if i + 1 < d { ((i + 1) as f64).sqrt() } else { 0.0 });
        vec![a, band(-1, d, |i| (i as f64).sqrt()), band(0, d, |i| i as f64)]
    }
    fn coherent(d: usize, a: C) -> Vec<C> {
        let mut v = vec![C::new((-a.norm_sqr() / 2.0).exp(), 0.0)];
        (1..d).for_each(|n| v.push(v[n - 1] * a / (n as f64).sqrt()));
        v
    }
    fn run(p: &Prog, v0: &[C], r0: usize, t: &[f64], tol: f64) -> Result<Out, Err> {
        flow(&Cpu, &Job { p, v0, r0, t, tol, keep: true })
    }
    /// `|v - w|`, at least the trace distance between `v v†` and `w w†`; with `free` after the phase of `w` is matched.
    fn dist(v: &[C], w: &[C], free: bool) -> f64 {
        let o: C = w.iter().zip(v).map(|(w, v)| w.conj() * v).sum();
        let ph = if free && o.norm() > 0.0 { o / o.norm() } else { ONE[0] };
        v.iter().zip(w).map(|(v, w)| (v - ph * w).norm_sqr()).sum::<f64>().sqrt()
    }
    /// Each kept state is within `err` of `want`, and `err` within `tol`.
    fn check(out: &Out, want: impl Fn(usize) -> Vec<C>, free: bool, tol: f64) {
        let e = out.err[0];
        for (i, v) in out.v[0].iter().enumerate() {
            let d = dist(v, &want(i), free);
            assert!(d <= e && e <= tol, "at {i}: distance {d:e}, err {e:e}, tol {tol:e}");
        }
    }

    /// `j` times a chain of `n` spins, `sum X X + Y Y + Z Z`, from up, down, up, ...
    fn chain(n: usize, j: f64) -> (Prog, Vec<C>) {
        let z = C::default();
        let loc = vec![
            Loc::Full { d: 2, vals: vec![z, ONE[0], ONE[0], z] },
            Loc::Full { d: 2, vals: vec![z, -I, I, z] },
            band(0, 2, |i| 1.0 - 2.0 * i as f64),
        ];
        let h = (0..n - 1).flat_map(|s| (0..3).map(move |l| term(vec![(s, l), (s + 1, l)], vec![(0, 0)]))).collect();
        let mut v0 = vec![z; 1 << n];
        v0[(0..n).filter(|k| k % 2 == 1).map(|k| 1 << (n - 1 - k)).sum::<usize>()] = ONE[0];
        (Prog { dims: vec![2; n], cap: vec![2; n], batch: 1, loc, h, num: vec![j], ..Default::default() }, v0)
    }

    /// `exp(-i H t) v` for `v` (D, r), from the eigenvectors of `H` made dense.
    fn exact(p: &Prog, v: &[C], r: usize, t: f64) -> Vec<C> {
        let n: usize = p.dims.iter().product();
        let eye: Vec<C> = (0..n * n).map(|i| if i % (n + 1) == 0 { ONE[0] } else { C::default() }).collect();
        let mut h = vec![C::default(); n * n];
        Cpu.apply(p, &p.dims, &p.h, &p.coef(&p.h, 0.0), false, n, &eye, &mut h);
        let (e, u) = eigh(&h, n).unwrap();
        let x: Vec<C> = (0..n * r)
            .map(|kj| {
                let k = kj / r;
                (0..n).map(|l| u[(l, k)].conj() * v[l * r + kj % r]).sum::<C>() * C::from_polar(1.0, -e[k] * t)
            })
            .collect();
        (0..n * r).map(|ij| (0..n).map(|k| u[(ij / r, k)] * x[k * r + ij % r]).sum()).collect()
    }

    #[test]
    fn a_chain_moves_as_its_exponential_in_any_units() {
        // more asked times than fit in one step, most of them inside steps
        let ts: Vec<f64> = (0..=12).map(|i| i as f64 / 4.0).collect();
        for (unit, tol) in [(1.0, 1e-3), (1.0, 1e-6), (1.0, 1e-10), (3e10, 1e-6), (3e10, 1e-10)] {
            let (p, v0) = chain(6, unit);
            let t: Vec<f64> = ts.iter().map(|t| t / unit).collect();
            let out = run(&p, &v0, 1, &t, tol).unwrap();
            check(&out, |i| exact(&chain(6, 1.0).0, &v0, 1, ts[i]), false, tol);
        }
    }

    #[test]
    fn a_propagator_keeps_its_columns_apart() {
        let (mut p, _) = chain(4, 0.7);
        // and a field along x on the first spin
        p.h.push(term(vec![(0, 0)], vec![(0, 1)]));
        p.num.push(0.4);
        let n = 16;
        let v0: Vec<C> = (0..n * n).map(|i| if i % (n + 1) == 0 { C::new(0.25, 0.0) } else { C::default() }).collect();
        let out = run(&p, &v0, n, &[0.0, 2.0], 1e-8).unwrap();
        check(&out, |i| exact(&p, &v0, n, [0.0, 2.0][i]), false, 1e-8);
    }

    /// `H = w n + e cos(f t) (a + a†)` for each `e` of the batch, in which a coherent state stays coherent.
    fn driven(w: f64, e: &[f64], f: f64) -> Prog {
        let cos = vec![(0, 1), (0, 2), (1, 0), (3, 0), (7, 0), (3, 0)];
        Prog {
            dims: vec![50],
            cap: vec![50],
            batch: e.len(),
            loc: mode(50),
            h: vec![term(vec![(0, 2)], vec![(0, 0)]), term(vec![(0, 0)], cos.clone()), term(vec![(0, 1)], cos)],
            num: [vec![w; e.len()], e.to_vec(), vec![f; e.len()]].concat(),
            ..Default::default()
        }
    }
    /// `alpha(t) = exp(-i w t) (a0 - i e int_0^t cos(f s) exp(i w s) ds)`
    fn alpha(a0: C, w: f64, e: f64, f: f64, t: f64) -> C {
        let part = |g: f64| ((I * g * t).exp() - 1.0) / (I * g);
        (-I * w * t).exp() * (a0 - I * e * 0.5 * (part(w + f) + part(w - f)))
    }

    #[test]
    fn a_driven_mode_stays_coherent_at_every_asked_time() {
        let t: Vec<f64> = (0..=60).map(|i| i as f64 / 10.0).collect();
        let a0 = C::new(1.0, 0.0);
        for tol in [1e-3, 1e-6, 1e-10] {
            let out = run(&driven(1.0, &[0.3], 1.5), &coherent(50, a0), 1, &t, tol).unwrap();
            check(&out, |i| coherent(50, alpha(a0, 1.0, 0.3, 1.5, t[i])), true, tol);
        }
    }

    #[test]
    fn a_batch_runs_side_by_side() {
        let (t, a0, es) = ([0.0, 1.0, 4.0], C::new(0.5, 0.5), [0.3, -0.5]);
        // and n tracked, whose mean is |alpha|^2
        let mut p = driven(1.0, &es, 0.7);
        p.num.extend([1.0; 2]);
        p.track = vec![vec![term(vec![(0, 2)], vec![(0, 3)])]];
        let out = run(&p, &coherent(50, a0), 1, &t, 1e-7).unwrap();
        for (b, &e) in es.iter().enumerate() {
            for (i, v) in out.v[b].iter().enumerate() {
                let a = alpha(a0, 1.0, e, 0.7, t[i]);
                let d = dist(v, &coherent(50, a), true);
                assert!(d <= out.err[b] && out.err[b] <= 1e-7, "{b} {i}: {d:e} {:e}", out.err[b]);
                assert!((out.mean[b * 3 + i] - a.norm_sqr()).norm() < 1e-5, "{b} {i}: {}", out.mean[b * 3 + i]);
            }
        }
    }

    /// `H = e exp(-(t - c)^2 / (2 s^2)) (a + a†)`: a short pulse in a long run pushes `alpha` by `-i e s sqrt(2 pi)`.
    #[test]
    fn a_short_pulse_between_marks_is_seen() {
        let (e, c, s) = (0.5, 50.0, 0.3);
        let g = vec![(1, 0), (0, 1), (2, 0), (0, 2), (5, 0), (0, 3), (3, 0), (8, 0), (0, 0), (3, 0)];
        let p = Prog {
            dims: vec![30],
            cap: vec![30],
            batch: 1,
            loc: mode(30),
            h: vec![term(vec![(0, 0)], g.clone()), term(vec![(0, 1)], g)],
            num: vec![e, -c, 2.0, -0.5 / (s * s), 1.0],
            marks: vec![c - 4.0 * s, c, c + 4.0 * s],
            track: vec![vec![term(vec![(0, 2)], vec![(0, 4)])]],
            ..Default::default()
        };
        let out = run(&p, &coherent(30, C::default()), 1, &[0.0, 100.0], 1e-8).unwrap();
        let a = -I * e * s * (2.0 * std::f64::consts::PI).sqrt();
        check(&out, |i| coherent(30, if i == 0 { C::default() } else { a }), true, 1e-8);
        assert!((out.mean[1] - a.norm_sqr()).norm() < 1e-6, "{}", out.mean[1]);
    }

    #[test]
    fn a_mode_with_loss_in_h_loses_its_chance() {
        // H = (w - i g / 2) n: each level turns and fades as exp(-(i w + g / 2) n t)
        let (w, g, a0) = (1.0, 0.4, C::new(1.5, 0.0));
        let p = Prog {
            dims: vec![40],
            cap: vec![40],
            batch: 1,
            loc: mode(40),
            h: vec![term(vec![(0, 2)], vec![(0, 0), (0, 1), (11, 0), (3, 0), (2, 0)])],
            num: vec![w, -g / 2.0],
            fall: true,
            ..Default::default()
        };
        let t = [0.0, 0.5, 3.0];
        let fade = |i: usize| -> Vec<C> {
            let v = coherent(40, a0);
            v.iter().enumerate().map(|(n, c)| c * (-(I * w + g / 2.0) * n as f64 * t[i]).exp()).collect()
        };
        for tol in [1e-4, 1e-9] {
            check(&run(&p, &coherent(40, a0), 1, &t, tol).unwrap(), fade, false, tol);
        }
    }

    /// `H = e (a + a†)` moves `alpha` by `-i e t`: from `4i` through the empty mode to `-4i`.
    #[test]
    fn a_free_mode_shrinks_and_grows_with_its_photons() {
        let (cap, e, tol) = (160, 2.0, 1e-6);
        let a = |t: f64| C::new(0.0, 4.0 - e * t);
        let t = [0.0, 2.0, 4.0];
        // by one eigh at one size, and with e + 0 t, which nothing sees through, by steps between marks
        for tape in [vec![(0, 0)], vec![(0, 0), (1, 0), (0, 1), (3, 0), (2, 0)]] {
            let (steps, num) = (tape.len() > 1, vec![e, 0.0]);
            let h = vec![term(vec![(0, 0)], tape.clone()), term(vec![(0, 1)], tape)];
            let marks = (1..8).map(|i| i as f64 / 2.0).collect();
            let p =
                Prog { dims: vec![60], cap: vec![cap], batch: 1, loc: mode(cap), h, num, marks, ..Default::default() };
            let out = run(&p, &coherent(60, a(0.0)), 1, &t, tol).unwrap();
            let dims: Vec<usize> = out.dims[0].iter().map(|d| d[0]).collect();
            assert!(!steps || dims[1] < 30 && dims[2] > dims[1], "{dims:?}");
            for (i, v) in out.v[0].iter().enumerate() {
                let mut v = v.clone();
                v.resize(cap, C::default());
                let d = dist(&v, &coherent(cap, a(t[i])), true);
                assert!(d <= out.err[0] && out.err[0] <= tol, "{i}: {d:e} {:e}", out.err[0]);
            }
        }
    }

    #[test]
    fn a_tol_below_rounding_says_so() {
        let (p, v0) = chain(4, 1.0);
        match run(&p, &v0, 1, &[0.0, 50.0], 1e-15) {
            Err(Err::Fail(m)) => assert!(m.contains("rounding"), "{m}"),
            x => panic!("{:?}", x.map(|o| o.err)),
        }
    }

    #[test]
    fn the_half_width_of_a_chain_is_that_of_its_bonds() {
        let wide = |p: &Prog| Pure::new(&Cpu, p, 1, p.dims.clone()).span(&p.coef(&p.h, 0.0)).unwrap().1;
        let mut p = chain(6, 1.0).0;
        assert_eq!(wide(&p), 15.0);
        // x x + y y, as twice a swap of one excitation
        p.loc = vec![band(1, 2, |_| 2.0), band(-1, 2, |_| 1.0)];
        p.h =
            (0..5).flat_map(|s| [(0, 1), (1, 0)].map(|(a, b)| term(vec![(s, a), (s + 1, b)], vec![(0, 0)]))).collect();
        assert_eq!(wide(&p), 10.0);
    }

    #[test]
    fn a_driven_chain_is_within_err_by_either_way() {
        // the chain commutes with the sum of x, so a field along it turns every spin by the angle it adds up to
        let t: Vec<f64> = (0..12).map(|i| i as f64 / 4.0).collect();
        for (n, tols) in [(7, &[1e-3, 1e-6, 1e-9][..]), (8, &[1e-3, 1e-5])] {
            let (mut p, v0) = chain(n, 0.7);
            let turned = |t: f64| {
                let (s, c) = (0.8 / 1.1 * (1.1 * t).sin()).sin_cos();
                let mut v = exact(&chain(n, 0.7).0, &v0, 1, t);
                for k in 0..n {
                    v = (0..v.len()).map(|i| v[i] * c - I * s * v[i ^ (1 << k)]).collect();
                }
                v
            };
            p.num.extend([0.8, 1.1]);
            p.h.extend((0..n).map(|s| term(vec![(s, 0)], vec![(0, 1), (0, 2), (1, 0), (3, 0), (7, 0), (3, 0)])));
            for &tol in tols {
                check(&run(&p, &v0, 1, &t, tol).unwrap(), |i| turned(t[i]), false, tol);
            }
        }
    }

    #[test]
    fn a_set_size_holds_the_state_or_is_full() {
        // a driven mode with one level of room, by one eigh, by its series beside 4 idle spins, and with a moving
        // drive: against 49 levels, the size and the steps together stay within err
        let t: Vec<f64> = (0..=40).map(|i| i as f64 / 4.0).collect();
        for (spins, f, tol) in [(0, 0.0, 1e-4), (4, 0.0, 1e-4), (0, 1.5, 1e-4), (4, 1.5, 1e-6)] {
            let go = |d: usize, room: usize, tol: f64| {
                let mut p = driven(1.0, &[0.6], f);
                if f == 0.0 {
                    p.h.iter_mut().for_each(|k| k.tape.truncate(1));
                    p.h[1].tape = vec![(0, 1)];
                    p.h[2].tape = vec![(0, 1)];
                }
                (p.dims, p.cap) = ([vec![d], vec![2; spins]].concat(), [vec![d + room], vec![2; spins]].concat());
                let v0: Vec<C> = (0..d << spins).map(|i| C::from(f64::from(i == 0))).collect();
                run(&p, &v0, 1, &t, tol)
            };
            let (a, b) = (go(24, 1, tol - 1e-9).unwrap(), go(49, 0, 1e-9).unwrap());
            check(
                &a,
                |i| {
                    let mut v = b.v[0][i].clone();
                    let rest = v.split_off(a.v[0][i].len());
                    assert!(dist(&rest, &vec![C::default(); rest.len()], false) < tol);
                    v
                },
                f != 0.0,
                tol,
            );
            match go(7, 1, tol) {
                Err(Err::Full { part, t }) => assert!(part == 0 && t > 0.0 && t < 10.0, "{part} {t}"),
                x => panic!("{:?}", x.map(|x| x.err)),
            }
        }
    }

    #[test]
    fn threads_do_not_change_a_byte() {
        let (p, v0) = chain(8, 1.0);
        let on = |n| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap();
            pool.install(|| run(&p, &v0, 1, &[0.0, 1.0], 1e-8).unwrap().v)
        };
        assert_eq!(on(1), on(4));
    }

    /// `step(1) - step(3)`, each step a ramp between two marks 1e-12 of its time apart: a pi pulse on a qubit, and a
    /// push of `alpha` by `-i e` times the area on a mode of 40 levels; at tol 1e-10, in plain numbers and in ns.
    #[test]
    fn a_sharp_step_is_a_square_pulse_at_tight_tol() {
        let e = std::f64::consts::FRAC_PI_4;
        let z = C::default();
        for unit in [1.0, 1e-9] {
            // the slope from the knots as stored, so that the top is 1 to rounding
            let at = |a: f64| [a * unit, a * unit * (1.0 + 1e-12)];
            let ramp = |a: f64| (at(a).to_vec(), vec![[z, C::new(1.0 / (at(a)[1] - at(a)[0]), 0.0), z, z]]);
            let marks = [at(1.0), at(3.0)].concat();
            // the angle: e times the area, each ramp half its width
            let th = e * (marks[2] - marks[1] + (marks[1] - marks[0]) / 2.0 + (marks[3] - marks[2]) / 2.0) / unit;
            let pulse = vec![(1, 0), (10, 0), (1, 0), (10, 1), (0, 1), (3, 0), (2, 0), (0, 0), (3, 0)];
            let base = Prog {
                batch: 1,
                num: vec![e / unit, -1.0],
                marks,
                data: vec![ramp(1.0), ramp(3.0)],
                ..Default::default()
            };
            let t = [0.0, 10.0 * unit];
            let x = Loc::Full { d: 2, vals: vec![z, ONE[0], ONE[0], z] };
            let p = Prog {
                dims: vec![2],
                cap: vec![2],
                loc: vec![x],
                h: vec![term(vec![(0, 0)], pulse.clone())],
                ..base.clone()
            };
            let out = run(&p, &[ONE[0], z], 1, &t, 1e-10).unwrap();
            check(&out, |i| vec![C::from((th * i as f64).cos()), -I * (th * i as f64).sin()], false, 1e-10);
            let h = vec![term(vec![(0, 0)], pulse.clone()), term(vec![(0, 1)], pulse)];
            let p = Prog { dims: vec![40], cap: vec![40], loc: mode(40), h, ..base };
            let out = run(&p, &coherent(40, z), 1, &t, 1e-10).unwrap();
            check(&out, |i| coherent(40, -I * th * i as f64), false, 1e-10);
        }
    }

    /// Every asked time inside a step of the series is within err, as its end is.
    #[test]
    fn asked_times_inside_a_step_are_within_err() {
        let (p, v0) = chain(8, 1.0);
        for (tol, end) in [(1e-4, 3.0), (1e-7, 0.5), (1e-10, 0.5), (1e-10, 0.01)] {
            let t: Vec<f64> = (0..8).map(|i| end * i as f64 / 7.0).collect();
            check(&run(&p, &v0, 1, &t, tol).unwrap(), |i| exact(&p, &v0, 1, t[i]), false, tol);
        }
    }

    /// With the start and the 4 states of the series, a step takes 5 asked times inside at most, within 10 copies of
    /// the state: 42 asked times take 7 steps.
    #[test]
    fn a_step_holds_five_asked_times_at_most() {
        let (p, v0) = chain(6, 1.0);
        let t: Vec<f64> = (0..=42).map(|i| i as f64 / 8.0).collect();
        assert!(run(&p, &v0, 1, &t, 1e-6).unwrap().steps >= 7);
    }

    /// A pulse of 3000 knots and then a long idle, on a qubit and on a mode of 40 levels: the steps left are counted
    /// at the present step, so it runs.
    #[test]
    fn a_long_idle_after_a_pulse_of_many_knots_runs() {
        let z = C::default();
        let x: Vec<f64> = (0..=3000).map(|i| i as f64 / 1000.0).collect();
        let y = |t: f64| 0.8 * (std::f64::consts::PI * t / 3.0).sin().powi(2);
        let cubics = x.windows(2).map(|w| [C::from(y(w[0])), C::from((y(w[1]) - y(w[0])) / (w[1] - w[0])), z, z]);
        let area: f64 = x.windows(2).map(|w| (y(w[0]) + y(w[1])) / 2.0 * (w[1] - w[0])).sum();
        let base = Prog { batch: 1, marks: x.clone(), data: vec![(x.clone(), cubics.collect())], ..Default::default() };
        let (f, t, tol) = (vec![(1, 0), (10, 0)], [0.0, 3e7], 1e-6);
        let p = Prog {
            dims: vec![2],
            cap: vec![2],
            loc: vec![Loc::Full { d: 2, vals: vec![z, ONE[0], ONE[0], z] }],
            h: vec![term(vec![(0, 0)], f.clone())],
            ..base.clone()
        };
        let out = run(&p, &[ONE[0], z], 1, &t, tol).unwrap();
        check(&out, |i| vec![C::from((area * i as f64).cos()), -I * (area * i as f64).sin()], false, tol);
        let h = vec![term(vec![(0, 0)], f.clone()), term(vec![(0, 1)], f)];
        let p = Prog { dims: vec![40], cap: vec![40], loc: mode(40), h, ..base };
        let out = run(&p, &coherent(40, z), 1, &t, tol).unwrap();
        check(&out, |i| coherent(40, -I * area * i as f64), false, tol);
        // and a drive far too fast for so long a run is still turned down early
        let p = Prog {
            dims: vec![2],
            cap: vec![2],
            batch: 1,
            loc: vec![Loc::Full { d: 2, vals: vec![z, ONE[0], ONE[0], z] }],
            h: vec![term(vec![(0, 0)], vec![(0, 0), (1, 0), (3, 0), (7, 0)])],
            num: vec![1e3],
            ..Default::default()
        };
        match run(&p, &[ONE[0], z], 1, &[0.0, 1e9], tol) {
            Err(Err::Fail(m)) => assert!(m.contains("too many"), "{m}"),
            x => panic!("{:?}", x.map(|o| o.steps)),
        }
    }

    /// `H = n + 2 (a + a†)` takes the empty mode around a circle out to `|alpha| = 4` and back, 400 times, growing and
    /// shrinking: each shrink pays from the cut's share, so the run stays within tol.
    #[test]
    fn a_mode_that_grows_and_shrinks_many_times_stays_within_tol() {
        let (cap, tol) = (200, 1e-4);
        let h = [(2, 0), (0, 1), (1, 1)].map(|(l, k)| term(vec![(0, l)], vec![(0, k)])).to_vec();
        let (dims, num) = (vec![8], vec![1.0, 2.0]);
        let p = Prog { dims, cap: vec![cap], batch: 1, loc: mode(cap), h, num, ..Default::default() };
        let out = run(&p, &coherent(8, C::default()), 1, &[0.0, 800.0 * std::f64::consts::PI], tol).unwrap();
        for v in &out.v[0] {
            let mut v = v.clone();
            v.resize(cap, C::default());
            let d = dist(&v, &coherent(cap, C::default()), true);
            assert!(d <= out.err[0] && out.err[0] <= tol, "{d:e} {:e}", out.err[0]);
        }
    }

    /// A large constant in `H` only turns the phase: kept out of the series, it costs nothing.
    #[test]
    fn a_large_constant_in_h_only_turns_the_phase() {
        let (mut p, v0) = chain(8, 1.0);
        p.h.push(term(vec![], vec![(0, 1)]));
        p.num.push(1e8);
        let (t, tol) = ([0.0, 1000.0], 1e-8);
        check(&run(&p, &v0, 1, &t, tol).unwrap(), |i| exact(&chain(8, 1.0).0, &v0, 1, t[i]), true, tol);
    }

    /// `H = w Z + e exp(-(t - 5)^2 / (2 s^2)) (a X + b Y)`, a strong pulse on a qubit, at a loose tol: within err of
    /// the run at a tight one.
    #[test]
    fn a_strong_pulse_on_a_qubit_is_within_err() {
        let (z, e, s) = (C::default(), 5.0, 0.3);
        let g = vec![(1, 0), (0, 1), (2, 0), (0, 2), (5, 0), (0, 3), (3, 0), (8, 0), (0, 0), (3, 0)];
        for (a, b) in [(0.3, 0.8), (0.6, 0.4)] {
            let p = Prog {
                dims: vec![2],
                cap: vec![2],
                batch: 1,
                loc: vec![
                    band(0, 2, |i| 1.0 - 2.0 * i as f64),
                    Loc::Full { d: 2, vals: vec![z, C::new(a, -b), C::new(a, b), z] },
                ],
                h: vec![term(vec![(0, 0)], vec![(0, 4)]), term(vec![(0, 1)], g.clone())],
                num: vec![e, -5.0, 2.0, -0.5 / (s * s), 0.7],
                marks: vec![5.0 - 4.0 * s, 5.0, 5.0 + 4.0 * s],
                ..Default::default()
            };
            let (v0, t) = ([C::new(0.6, 0.0), C::new(0.0, 0.8)], [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]);
            let (o, want) = (run(&p, &v0, 1, &t, 1e-3).unwrap(), run(&p, &v0, 1, &t, 1e-11).unwrap());
            check(&o, |i| want.v[0][i].clone(), false, 1e-3 - 1e-11);
        }
    }

    /// Random mixed starts of 2 to 8 columns move as their exponential, by eigh on a small space and by the series on
    /// a larger one, at loose to tight tol.
    #[test]
    fn random_mixed_starts_move_as_their_exponential() {
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        for spins in [4, 8] {
            let (p, _) = chain(spins, 1.0);
            let n = 1 << spins;
            for r in 2..=8 {
                for tol in [1e-4, 1e-7, 1e-10] {
                    let mut v0: Vec<C> = (0..n * r).map(|_| C::new(rnd(), rnd())).collect();
                    let s = v0.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
                    v0.iter_mut().for_each(|z| *z /= s);
                    let t = [0.0, 0.3, 2.0];
                    check(&run(&p, &v0, r, &t, tol).unwrap(), |i| exact(&p, &v0, r, t[i]), false, tol);
                }
            }
        }
    }

    /// An `H` fixed in time on a small space reaches any time at once; past what 64-bit numbers can follow, or past
    /// `MOST` steps, a run is refused at once.
    #[test]
    fn a_long_run_is_one_eigh_or_refused_at_once() {
        let z = C::default();
        let x = |e: f64| Prog {
            dims: vec![2],
            cap: vec![2],
            batch: 1,
            loc: vec![Loc::Full { d: 2, vals: vec![z, ONE[0], ONE[0], z] }],
            h: vec![term(vec![(0, 0)], vec![(0, 0)])],
            num: vec![e],
            ..Default::default()
        };
        let t = [0.0, 1e10];
        let out = run(&x(1.0), &[ONE[0], z], 1, &t, 1e-4).unwrap();
        check(&out, |i| vec![C::from(t[i].cos()), -I * t[i].sin()], false, 1e-4);
        for (p, v0, t) in [(x(1e300), vec![ONE[0], z], 1.0), (chain(8, 1e12).0, chain(8, 1.0).1, 1e3)] {
            match run(&p, &v0, 1, &[0.0, t], 1e-4) {
                Err(Err::Fail(m)) => assert!(m.contains("Shorten"), "{m}"),
                x => panic!("{:?}", x.map(|o| o.err)),
            }
        }
    }
}
