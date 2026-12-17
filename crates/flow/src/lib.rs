//! The main engine: a state `V`, with `rho = V V†`, through time.
//!
//! Appelö and Cheng, "Kraus is King" (arXiv 2409.08898): the classic RK4 on the integrating-factor form, on `V`
//! itself. With `A = -iH - sum L†L / 2` and `U` its flow, each stage is `U` of the start plus `sqrt(weight h)`
//! times each jump of an earlier stage. So `rho` stays a sum of `K rho K†` and chances never go negative. `U` is
//! exact for the constant part of `A`. A part that changes with time is stepped inside `U` by Lawson's RK4: as in
//! arXiv 2511.12012, `U` only has to be a linear map. The step size comes from RK4 against its order-3 partner.
mod full;
mod pure;
mod size;

use faer::Mat;
use qlay_core::{Cpu, Dev, Err, Job, Loc, Out, Prog, Term, C, MOST};
use rayon::prelude::*;
use std::sync::{Arc, Mutex};

/// Up to this size the flow of the constant part is a `D x D` matrix, kept by step size.
const DENSE: usize = 1024;
const ONE: C = C::new(1.0, 0.0);

/// Runs `job` from the sizes `dims`. Each step is `gap / 2^k`, for the gap between two asked times, or with `rho` for all
/// that is left, as its steps give the times inside them too. Step errors,
/// dropped columns and, when a part may grow, the cut (see `size`) each get an equal share of `tol` over the run.
/// A state that would cost more as `V` than as `rho` goes on as `rho` (see `full`).
pub fn flow<D: Dev>(d: &D, job: &Job) -> Result<Out, Err> {
    go(d, job, &Shared::default())
}

fn go<D: Dev>(d: &D, job: &Job, ops: &Shared<D::Op>) -> Result<Out, Err> {
    let (p, t, tol) = (job.p, job.t, job.tol);
    job.check()?;
    if p.l.is_empty() {
        return pure::flow(d, job);
    }
    if p.most > 0 && job.r0 > p.most {
        return Err(Err::Full { part: usize::MAX, t: t[0] });
    }
    let mut run = Run::new(d, p, ops, t[0], p.dims.clone())?;
    let v = run.start(job.v0, job.r0)?;
    let lv = run.jumps(t[0], &v, job.r0);
    // a 32-bit card's rounding takes half of tol off the top (`qlay_gpu::run` checks it before the run); in 64 bits it
    // gets a share. Then steps, dropped columns and, when a part can grow, the cut each get an equal share. A step
    // counts `grain` for rounding: in 32 bits 4e-9 as measured on an M4 Max (qlay_gpu's ROUND), about eps / 30, so
    // eps itself in 64 bits.
    let (grows, room, moving) = (run.grows(), p.cap != p.dims, !run.h1.is_empty() || !run.l1.is_empty());
    let wide = d.bits() == 64;
    let parts = if grows { 3.0 } else { 2.0 };
    let share = if wide { tol / (parts + 1.0) } else { tol / 2.0 / parts };
    let grain = if wide { f64::EPSILON } else { 4e-9 };
    let rate = share / (t[t.len() - 1] - t[0]);
    let mut s = if fuller(p, run.n, job.r0, tol) { run.to_full(&v, job.r0, t[0]) } else { S::Low(v, job.r0, lv) };
    let mut out = Out { err: vec![0.0; p.batch], ..Default::default() };
    (out.dims, out.r, out.v) = (vec![vec![]; p.batch], vec![vec![]; p.batch], vec![vec![]; p.batch]);
    let (mut mean, mut cast, mut i, mut a) = (vec![], vec![0.0f64; p.batch], 0, t[0]);
    // the state at asked time `i`
    let mut put = |run: &Run<D>, out: &mut Out, i: usize, s: &S<D::Buf>| {
        mean.push(match s {
            S::Low(v, r, _) => run.look(t[i], v, *r),
            S::Full(rho, _) => run.look_full(t[i], rho),
        });
        if job.keep || i == t.len() - 1 {
            let n = run.n;
            let least = if n > SMALL { share / 4.0 } else { f64::EPSILON * (n * n) as f64 };
            let vs: Vec<(Vec<C>, usize, f64)> = match s {
                S::Low(v, r, _) => d.read(v).chunks(n * r).map(|x| (x.to_vec(), *r, 0.0)).collect(),
                // the rest of the trace gets a quarter of the share of dropped columns, or of a small one only rounding
                S::Full(rho, _) => rho.chunks(n * n).map(|x| full::chol(x, n, least, !p.fall)).collect(),
            };
            for (b, (x, r, c)) in vs.into_iter().enumerate() {
                out.v[b].push(x);
                out.r[b].push(r);
                out.dims[b].push(run.dims.clone());
                cast[b] = cast[b].max(c);
            }
        }
    };
    // the first step about 1 / |A|, not the whole gap
    let last = 1.0 / run.nu.max(p.size(t[0]).0);
    let (mut last, mut seen, mut held) = (last, run.dims.clone(), vec![]);
    let mut gone = 0.0f64; // how much of the share of the cut is used: what is saved early is there for a late leak
    let mut slow = 0; // steps in a row so short that too many are left
    let mut spent = t[0]; // up to when the share of dropped columns is used: rho saves it up
    while i < t.len() {
        // no step crosses a mark, nor an asked time but with rho, which gives the times inside a step too; the first
        // after a mark starts small
        let (from, full) = (a, matches!(s, S::Full(..)));
        let end = if full { t[t.len() - 1] } else { t[i] };
        let b = p.marks.iter().copied().filter(|&m| m > a).fold(end, f64::min);
        let gap = b - a;
        if p.marks.contains(&a) {
            last = last.min(gap / 16.0);
        }
        let (mut k, mut n) = ((gap / last.max(2.0 * qlay_core::tick(a))).log2().round().clamp(0.0, 60.0) as u32, 0u64); // done: n gap / 2^k
        let (mut calm, mut was, mut stuck, mut best) = (true, f64::INFINITY, 0, f64::INFINITY);
        while gap > 0.0 && n < 1 << k && matches!(s, S::Full(..)) == full {
            qlay_core::go()?;
            let (h, at) = (gap / (1u64 << k) as f64, from + gap / (1u64 << k) as f64 * n as f64);
            // the step ends where the next begins, to the last bit, so that the slope it hands on is of that time
            let to = if n + 1 == 1 << k { b } else { from + gap / (1u64 << k) as f64 * (n + 1) as f64 };
            // only rounding over the run, and next to nothing against H and the noise: a small state waits for that, to
            // show weak noise
            let still = rate.min((64.0 * grain).max(tol / 1e6) * p.size(at).0 + 64.0 * grain * rate / share);
            // settled: what is left of the gap moves rho by less than its share, as e^(L t) never grows a distance
            if calm && (!moving || p.rests(at, b)) {
                calm = false;
                let mut m = run.motion(&s, at)?;
                let rate = if run.n > SMALL { rate } else { still };
                if grows && m.iter().all(|&m| m <= rate) {
                    m.iter_mut().zip(run.leaks(&s, at)).for_each(|(m, l)| *m += l);
                }
                if m.iter().all(|&m| m <= rate) {
                    out.err.iter_mut().zip(&m).for_each(|(e, m)| *e += m * (b - at));
                    a = b;
                    break;
                }
            }
            if grows && k < 60 && h > run.reach(&s, at, h, rate) {
                (k, n) = (k + 1, n * 2);
                continue;
            }
            // the asked times inside, as many as a step of rho has room for: few of a large one
            let mut ask: Vec<f64> = t[i..].iter().copied().take_while(|&x| x < to).collect();
            if ask.len() > ((1 << 19) / (p.batch * run.n * run.n)).max(4) && k < 60 {
                (k, n) = (k + 1, n * 2);
                continue;
            }
            // a step sees every number of H and L move
            let c = p.clear(at, h, rate * h);
            qlay_core::passes(at, c, b)?;
            if c < h && k < 60 {
                let j = ((h / c).log2().round() as u32).min(60 - k);
                (k, n) = (k + j, n << j);
                continue;
            }
            // an error at rounding level is as good as none: it is counted, and the run refused only when the sum
            // of them passes tol
            let (ok, cut) = ((rate * h).max(16.0 * grain), rate * h / 7.0);
            // grown or shrunk: rho may now cost more than V
            if run.dims != seen {
                seen = run.dims.clone();
                if let S::Full(rho, _) = &s {
                    let (low, lost) = run.to_low(rho, at, cut);
                    if matches!(low, S::Low(_, r, _) if !fuller(p, run.n, r, tol)) {
                        s = low;
                        out.err.iter_mut().zip(&lost).for_each(|(e, c)| *e += c);
                        continue;
                    }
                }
            }
            let st = match &s {
                S::Low(v, r, lv) => run.step(v, *r, lv, at, to - at, cut)?,
                S::Full(rho, k1) => {
                    // and the quarters, where `fits` looks for a leak
                    let asked = ask.len();
                    if grows {
                        ask.extend([0.25, 0.5, 0.75].map(|q| at + q * h));
                    }
                    let mut st = run.step_full(rho, k1, at, to - at, ok, &ask);
                    st.mid = st.inside.drain(asked.min(st.inside.len())..).map(|x| run.opened(&x)).collect();
                    st
                }
            };
            let worst = st.est.iter().fold(0.0, |w: f64, &e| if e.is_nan() { f64::INFINITY } else { w.max(e) });
            let ok = if worst > ok { ok.max(p.blur(at, to - at)) } else { ok };
            // the error per unit time goes as h^3 for V (order 4 against 3), h^7 for rho (see `full`)
            let order = if full { 7.0 } else { 3.0 };
            if worst > ok {
                let down = ((worst / ok).log2() / order).ceil().clamp(1.0, 10.0) as u32;
                // an estimate that stops falling as the steps shrink has hit what this run can resolve
                (stuck, was, best) = (if worst >= 0.9 * was { stuck + 1 } else { 0 }, worst, best.min(worst / ok));
                if stuck >= 3 || k + down > 60 {
                    // the tol the best of the step sizes tried would have met
                    let try_tol = if tol * best < 0.1 {
                        format!("try tol = {:.0e}", tol * best)
                    } else {
                        "something in the formula changes faster than the run can follow there".into()
                    };
                    return Err(Err::Fail(format!(
                        "near time {}, tol = {tol:e} is finer than this run can resolve (its error estimate stops falling at steps of {h:.1e}): {try_tol}",
                        short(at)
                    )));
                }
                (k, n) = (k + down, n << down);
                continue;
            }
            // rho that leaks first drops its thin tail, as V does at every step, with all it has saved
            let cut = (spent <= at).then_some(rate * (to - spent) / 2.0);
            // half as small, so that what `trim` halves does not grow back
            let least = if 2 * run.n > SMALL { (share - gone) / (t[t.len() - 1] - at) } else { still };
            let (fit, lost) =
                if grows { run.fits(&mut s, &st, at, to - at, least, cut)? } else { (true, vec![0.0; p.batch]) };
            if !fit {
                spent = to;
                out.err.iter_mut().zip(&lost).for_each(|(e, c)| *e += c);
                continue;
            }
            gone += lost.iter().copied().fold(0.0, f64::max);
            for x in &st.inside {
                put(&run, &mut out, i, &run.opened(x));
                i += 1;
            }
            (s, a, n, last, was, stuck, best) = (st.s, to, n + 1, h, f64::INFINITY, 0, f64::INFINITY);
            out.err
                .iter_mut()
                .zip(st.est.iter().zip(&st.drop).zip(&lost))
                .for_each(|(e, ((s, d), c))| *e += s + d + c + grain);
            out.steps += 1;
            slow = if (t[t.len() - 1] - to) / h > MOST { slow + 1 } else { 0 };
            if slow % 1000 == 999 {
                p.lasts(to, h, t[t.len() - 1])?;
            }
            held.push((to - t[0], st.cols));
            if p.most > 0 && size::ahead(&held, t[t.len() - 1] - t[0]) > p.most as f64 {
                return Err(Err::Full { part: usize::MAX, t: to });
            }
            if !wide && out.steps as f64 * grain > tol / 2.0 {
                return Err(Err::Fail(format!(
                    "in 32 bits, rounding passes half of tol = {tol:e} after {} steps: use device=\"cpu\" or a larger tol",
                    out.steps
                )));
            }
            if room && run.n > SMALL {
                let c = run.trim(&mut s, to, tol / 1000.0)?;
                out.err.iter_mut().for_each(|e| *e += c);
            }
            if let S::Low(v, r, _) = &s {
                if fuller(p, run.n, *r, tol) {
                    (s, spent) = (run.to_full(v, *r, to), to);
                }
            }
            while i < t.len() && t[i] <= a {
                put(&run, &mut out, i, &s);
                i += 1;
            }
            // look for a settled state now and then: after a calm step, or every 8th
            calm = worst < ok / 16.0 || out.steps.is_multiple_of(8);
            // far under its share, also twice as long: up to 8 times longer
            let easy = ok / f64::exp2(order + 1.0);
            if worst < easy {
                let up = ((easy / worst).log2() / order).floor().min(2.0) as u32 + 1;
                // also when this gap has no room for it: the next one starts there
                last = h * f64::from(1 << up);
                let up = up.min(k).min(n.trailing_zeros());
                (k, n) = (k - up, n >> up);
            }
        }
        while i < t.len() && t[i] <= a {
            put(&run, &mut out, i, &s);
            i += 1;
        }
    }
    out.err.iter_mut().zip(&cast).for_each(|(e, c)| *e += c);
    let k = p.track.len();
    out.mean =
        (0..p.batch).flat_map(|b| mean.iter().flat_map(move |m: &Vec<C>| m[b * k..(b + 1) * k].to_vec())).collect();
    out.sem = vec![0.0; out.mean.len()];
    Ok(out)
}

/// `x` to about 4 digits, for messages.
fn short(x: f64) -> String {
    if x == 0.0 || (1e-3..1e5).contains(&x.abs()) {
        format!("{}", (x * 1e4).round() / 1e4)
    } else {
        format!("{x:.3e}")
    }
}

/// Whether `rho` itself, `n` by `n`, costs less than `V` with `r` columns. Never with no jumps, where `V` keeps its
/// columns, nor with a limit on them, which is there because `rho` does not fit. A step of `V` works on about `5 r`
/// columns, so it costs `25 r^2 n`; one of `rho` costs `n^2` for each of its 12 slopes by the `w` numbers not 0 in a row of
/// `H` and the jumps, and 100 for its sums, and goes 4 times as far, or more (measured: 2 to 100). The steps of `V`
/// go as `tol^(1/3)`, those of `rho` as `tol^(1/7)`. With `K` jumps the columns grow by `1 + K` a step, so `rho` from
/// the start when `(1 + K)^3` reaches `n`, and while `rho` is small (67 MB) an eighth of it.
pub fn fuller(p: &Prog, n: usize, r: usize, tol: f64) -> bool {
    let (k, soon) = (p.l.len(), if n > 2048 { 1 } else { 8 });
    let dear = || {
        let row = |l: &Loc| match l {
            Loc::Full { d, vals } => vals.iter().filter(|v| **v != C::default()).count().div_ceil(*d),
            _ => 1,
        };
        let terms = p.l.iter().flatten().chain(&p.h);
        let w: usize = terms.map(|t| t.f.iter().map(|f| row(&p.loc[f.1])).product::<usize>()).sum();
        100.0 * (1e-4 / tol).powf(0.2) * (r * r) as f64 >= (n * (12 * w + 100)) as f64
    };
    k > 0 && p.most == 0 && (n < 64 || soon * (1 + k).pow(3) >= n || dear())
}

/// Up to how many levels a run keeps all but rounding, as it costs nothing there.
const SMALL: usize = 16;

/// `flow` on the CPU, where every batch entry is its own run, side by side: each has the bytes of that run alone.
pub fn each(job: &Job) -> Result<Out, Err> {
    let p = job.p;
    let one = p.dims.iter().product::<usize>() * job.r0;
    if p.batch == 1 || (job.v0.len() != one && job.v0.len() != one * p.batch) {
        // inside the pool, where work of one piece runs in place and wakes no thread
        return rayon::scope(|_| flow(&Cpu, job));
    }
    let ops = Shared::default();
    let entry = |b: usize| {
        let q = Prog { batch: 1, num: p.num.iter().skip(b).step_by(p.batch).copied().collect(), ..p.clone() };
        let v0 = if job.v0.len() == one { job.v0 } else { &job.v0[b * one..][..one] };
        go(&Cpu, &Job { p: &q, v0, ..*job }, &ops)
    };
    // Which Op merges hangs on one budget for the process, so it is decided from sizes alone: a run without noise holds
    // H and each tracked operator at most, twice while it changes size, and entries run side by side, 8 at a time,
    // when 8 of them fit the budget together; else one after another
    let held = match p.l.is_empty() {
        true => {
            let one = Prog { batch: 1, ..p.clone() };
            2 * std::iter::once(&p.h).chain(&p.track).map(|t| Cpu::merged_bytes(&one, &p.cap, t)).sum::<usize>()
        }
        false => 0,
    };
    let outs: Vec<Result<Out, Err>> = match 8 * held <= BUDGET {
        true => (0..p.batch)
            .collect::<Vec<_>>()
            .chunks(8)
            .flat_map(|c| c.par_iter().map(|&b| entry(b)).collect::<Vec<_>>())
            .collect(),
        false => (0..p.batch).map(entry).collect(),
    };
    let mut out = Out::default();
    for o in outs {
        let o = o?;
        out.dims.extend(o.dims);
        out.r.extend(o.r);
        out.v.extend(o.v);
        out.mean.extend(o.mean);
        out.sem.extend(o.sem);
        out.err.extend(o.err);
        out.steps += o.steps;
    }
    Ok(out)
}

/// The budget of merged matrices for the process, `MERGED` in core's cpu.rs.
const BUDGET: usize = 1 << 30;

/// The state: `V` with `r` columns and its jumps, or `rho` itself and its slope, folded (see `full`).
enum S<B> {
    Low(B, usize, B),
    Full(Vec<C>, Vec<C>),
}

struct Step<B> {
    s: S<B>,
    est: Vec<f64>,
    drop: Vec<f64>,
    /// The middle stage of `V`, or `rho` at the quarters of the step when a part may grow, each without its slope.
    mid: Vec<S<B>>,
    /// `rho` at each time asked for inside the step, folded (see `full`).
    inside: Vec<Vec<C>>,
    /// The columns it held at its end, 0 for `rho`.
    cols: usize,
}

/// Terms made ready once for their sizes, shared by the runs of one job: each is built once, in the order the runs ask
/// for them, on any number of threads. One no run holds any more is let go.
struct Shared<O>(Mutex<Vec<Made<O>>>);

/// Terms, their sizes, and what they make.
type Made<O> = (Vec<Term>, Vec<usize>, Arc<O>);

impl<O> Default for Shared<O> {
    fn default() -> Self {
        Shared(Default::default())
    }
}

/// A run's own list of what it took from `Shared`, by where the terms live (all of them as long as the run) and their
/// count.
struct Ops<'a, O> {
    all: &'a Shared<O>,
    mine: std::cell::RefCell<Vec<(usize, usize, Arc<O>)>>,
}

impl<O> Ops<'_, O> {
    fn get(&self, terms: &[Term], dims: &[usize], make: impl FnOnce() -> O) -> Arc<O> {
        let key = (terms.as_ptr() as usize, terms.len());
        if let Some(o) = self.mine.borrow().iter().find(|o| (o.0, o.1) == key) {
            return o.2.clone();
        }
        let same =
            |a: &[Term]| a.len() == terms.len() && a.iter().zip(terms).all(|(a, b)| a.f == b.f && a.tape == b.tape);
        let mut all = self.all.0.lock().expect("ops");
        all.retain(|o| Arc::strong_count(&o.2) > 1);
        let o = match all.iter().find(|o| o.1 == dims && same(&o.0)) {
            Some(o) => o.2.clone(),
            None => {
                let o = Arc::new(make());
                all.push((terms.to_vec(), dims.to_vec(), o.clone()));
                o
            }
        };
        self.mine.borrow_mut().push((key.0, key.1, o.clone()));
        o
    }
}

struct Run<'a, D: Dev> {
    d: &'a D,
    p: &'a Prog,
    /// The sizes now, and `n` their product.
    dims: Vec<usize>,
    n: usize,
    b: usize,
    /// The terms of `H` and the jumps that are constant (0) and that change with time (1).
    h0: Vec<Term>,
    h1: Vec<Term>,
    l0: Vec<Vec<Term>>,
    l1: Vec<Vec<Term>>,
    t0: f64,
    /// At least the size of the constant part of `A`.
    nu: f64,
    /// Whether the flow of the constant part of `A` is a matrix, up to size `DENSE`.
    dense: bool,
    /// The constant part of `A` when it is diagonal, (batch, D). Then `a` is not needed.
    diag: Option<Vec<C>>,
    /// `exp(A tau)` by `tau`.
    cache: Vec<(f64, D::Buf)>,
    fill: std::cell::OnceCell<full::Fill>,
    /// Terms made ready for the sizes now, and for one more level of each part that grows (`size::leak`).
    ops: Ops<'a, D::Op>,
    wide: Ops<'a, D::Op>,
}

impl<'a, D: Dev> Run<'a, D> {
    fn new(d: &'a D, p: &'a Prog, all: &'a Shared<D::Op>, t0: f64, dims: Vec<usize>) -> Result<Self, Err> {
        let moves = |k: &Term| k.tape.iter().any(|&(c, _)| c == 1 || c == 10);
        let (h1, h0) = p.h.iter().cloned().partition(|k| moves(k));
        let (l1, l0) = p.l.iter().cloned().partition(|l: &Vec<Term>| l.iter().any(moves));
        let n = dims.iter().product();
        let mut run = Run {
            d,
            p,
            dims,
            n,
            b: p.batch,
            h0,
            h1,
            l0,
            l1,
            t0,
            nu: 0.0,
            dense: false,
            diag: None,
            cache: vec![],
            fill: Default::default(),
            ops: Ops { all, mine: Default::default() },
            wide: Ops { all, mine: Default::default() },
        };
        run.nu = run.bound(&run.h0) + run.l0.iter().map(|l| run.bound(l).powi(2) / 2.0).sum::<f64>();
        if !run.nu.is_finite() {
            return Err(Err::Fail("a constant number in H or the noise is not finite".into()));
        }
        // diagonal when H's constant terms are and each constant jump is one product of bands
        let band = |k: &Term, off: bool| {
            k.f.iter().all(|&(_, l)| matches!(p.loc[l], Loc::Band { off: o, .. } if o == 0 || !off))
        };
        if run.nu > 0.0
            && run.h0.iter().all(|k| band(k, true))
            && run.l0.iter().all(|l| l.len() == 1 && band(&l[0], false))
        {
            run.diag = Some(d.read(&run.drift(false, t0, &d.load(&vec![ONE; p.batch * n]), 1)));
        } else if n <= DENSE && run.nu > 0.0 && p.batch * n * n <= 1 << 26 {
            run.dense = true;
        }
        Ok(run)
    }

    /// The start, padded from `p.dims` to the sizes now, at total chance 1 unless it may fall, for every batch entry.
    /// `Job::check` has seen it.
    fn start(&self, v0: &[C], r0: usize) -> Result<D::Buf, Err> {
        let p = self.p;
        let one = p.dims.iter().product::<usize>() * r0;
        let v = self.d.load(&size::resize(&v0.repeat(self.b * one / v0.len()), &p.dims, &self.dims, r0));
        Ok(self.one(&v, r0, &v, 0).0)
    }

    /// One step of size `h` from `s`, with `lv` the jumps of `v` at `s`. Each of its seven cuts drops at most `cut`.
    fn step(&mut self, v: &D::Buf, r: usize, lv: &D::Buf, s: f64, h: f64, cut: f64) -> Result<Step<D::Buf>, Err> {
        let k = self.p.l.len();
        let (mid, end, half) = (s + h / 2.0, s + h, h / 2.0);
        let (q2, q3, q6) = (half.sqrt(), (h / 3.0).sqrt(), (h / 6.0).sqrt());
        let a0 = self.prop(s, half, v, r);
        if k == 0 {
            // no jumps: no cuts, and every column stays where it is
            let b0 = self.prop(mid, half, &a0, r);
            let eu = self.twice(s, h, v, r, &b0);
            let (v, _, tr) = self.one(&b0, r, &b0, 0);
            let est = (0..self.b).map(|b| eu[b] + self.defect(tr[b], 0.0, self.n * r)).collect();
            return Ok(Step {
                s: S::Low(v, r, self.zero(0)),
                est,
                drop: vec![0.0; self.b],
                mid: vec![S::Low(a0, r, self.zero(0))],
                inside: vec![],
                cols: r,
            });
        }
        // stages 2 and 3, in the middle. A jump block loses the columns that weigh nothing before it is carried: often
        // most of its K r do
        let (lt, ml, dl) = self.thin(lv, k * r, half, cut)?;
        let aj = self.prop(s, half, &lt, ml);
        let (v2, r2, d2) = self.trunc(&self.cat(&[(&a0, r, 1.0), (&aj, ml, q2)]), cut)?;
        let (j2, m2, e2) = self.thin(&self.jumps(mid, &v2, r2), k * r2, half, cut)?;
        let (v3, r3, d3) = self.trunc(&self.cat(&[(&a0, r, 1.0), (&j2, m2, q2)]), cut)?;
        let (j3, m3, e3) = self.thin(&self.jumps(mid, &v3, r3), k * r3, h, cut)?;
        // stage 4, at the end
        let b0 = self.prop(mid, half, &a0, r);
        let bj = self.prop(mid, half, &aj, ml);
        let b2 = self.prop(mid, half, &j2, m2);
        let b3 = self.prop(mid, half, &j3, m3);
        let (v4, r4, d4) = self.trunc(&self.cat(&[(&b0, r, 1.0), (&b3, m3, h.sqrt())]), cut)?;
        let j4 = self.jumps(end, &v4, r4);
        let all = [(&b0, r, 1.0), (&bj, ml, q6), (&b2, m2, q3), (&b3, m3, q3), (&j4, k * r4, q6)];
        let all = self.cat(&all);
        if self.p.most > 0 && all.1 > self.p.most {
            return Err(Err::Full { part: usize::MAX, t: s });
        }
        let cols = all.1;
        let (v1, r1, d1) = self.trunc(&all, cut)?;
        let j1 = self.jumps(end, &v1, r1);
        // order 3 takes the jumps of the result in place of those of stage 4
        let (w, m) = self.cat(&[(&j4, k * r4, 1.0), (&j1, k * r1, 1.0)]);
        let (n, kp) = (self.n, k * r4);
        let diff: Vec<f64> = if m == 0 {
            vec![0.0; self.b]
        } else {
            let sign = |j: usize| (j, if j < kp { 1.0 } else { -1.0 });
            self.d.read(&w).chunks(n * m).map(|x| tn(x, n, m, &sign)).collect::<Result<_, _>>()?
        };
        // ponytail: the flow inside U is checked for the no-jump block only; the jump blocks are h |L|^2 smaller
        let (eu, turn) = (self.twice(s, h, v, r, &b0), self.turn(s, v, r, lv, h));
        let (v, lv, tr) = self.one(&v1, r1, &j1, k * r1);
        let drop: Vec<f64> = (0..self.b).map(|b| d1[b] + d2[b] + d3[b] + d4[b] + dl[b] + e2[b] + e3[b]).collect();
        let est = (0..self.b).map(|b| h / 6.0 * diff[b] + eu[b] + turn[b] + self.defect(tr[b], drop[b], self.n * r1));
        let mid = vec![S::Low(v3, r3, self.zero(0))];
        Ok(Step { s: S::Low(v, r1, lv), est: est.collect(), drop, mid, inside: vec![], cols })
    }

    /// `x` (`c` columns) at total chance 1 unless it may fall, `y` (`cy` columns) times the same, and the total
    /// chance `x` had, by batch entry.
    fn one(&self, x: &D::Buf, c: usize, y: &D::Buf, cy: usize) -> (D::Buf, D::Buf, Vec<f64>) {
        let tr = self.norm2(x, c);
        let a: Vec<C> = tr.iter().map(|t| C::new(if self.p.fall { 1.0 } else { t.sqrt().recip() }, 0.0)).collect();
        let (mut x1, mut y1) = (self.zero(c), self.zero(cy));
        self.d.axpy(&a, x, &mut x1);
        if cy > 0 {
            self.d.axpy(&a, y, &mut y1);
        }
        (x1, y1, tr)
    }

    /// The step error that total chance `tr`, a sum of `m` numbers, shows past its own rounding, where it must stay 1
    /// less what the step `drop`ped: that is counted on its own, and goes as `h`, so here it would keep every step as
    /// short as it is. NaN when it is gone.
    fn defect(&self, tr: f64, drop: f64, m: usize) -> f64 {
        let eps = if self.d.bits() == 64 { f64::EPSILON } else { f64::from(f32::EPSILON) };
        match () {
            _ if tr.is_nan() || tr <= 0.0 => f64::NAN,
            _ if self.p.fall => 0.0,
            _ => ((1.0 - tr - drop).max(tr - 1.0) - 4.0 * eps * (m as f64).sqrt()).max(0.0),
        }
    }

    /// What the step's Simpson rule on the jumps misses, by batch entry, which no partner on the same times sees:
    /// `h |L V|^2 (h w)^4 / 180` for each jump, at most `2 h |L V|^2`, with `w = |(H L - L H - c L) V| / |L V|` at the
    /// best number `c`: how fast the jump turns against `H`, as between levels with unequal steps.
    fn turn(&self, t: f64, v: &D::Buf, r: usize, lv: &D::Buf, h: f64) -> Vec<f64> {
        let (k, kr, n) = (self.p.l.len(), self.p.l.len() * r, self.n);
        let hx = |x: &D::Buf, c: usize| {
            let mut y = self.zero(c);
            self.op(&self.h0, ONE, t, false, x, c, &mut y);
            self.op(&self.h1, ONE, t, false, x, c, &mut y);
            y
        };
        let x = self.lin(kr, &[(1.0, &hx(lv, kr)), (-1.0, &self.jumps(t, &hx(v, r), r))]);
        let (ll, xl, xx) = (self.d.dots(lv, lv, n, kr), self.d.dots(lv, &x, n, kr), self.d.dots(&x, &x, n, kr));
        let one = |b: usize, j: usize| {
            let s = |z: &[C]| z[b * kr + j * r..b * kr + (j + 1) * r].iter().sum::<C>();
            let (n2, cx, x2) = (s(&ll).re, s(&xl), s(&xx).re);
            let w2 = if n2 > 0.0 { (x2 - cx.norm_sqr() / n2).max(0.0) / n2 } else { 0.0 };
            h * n2 * (h.powi(4) * w2 * w2 / 180.0).min(2.0)
        };
        (0..self.b).map(|b| (0..k).map(|j| one(b, j)).sum()).collect()
    }

    /// The error of `two`, `U v` by two steps of `h / 2` from `s`, from one step of `h`, as order 4 has it (by
    /// batch entry, in trace distance). Zero when `U` is exact.
    fn twice(&mut self, s: f64, h: f64, v: &D::Buf, r: usize, two: &D::Buf) -> Vec<f64> {
        if self.h1.is_empty() && self.l1.is_empty() {
            return vec![0.0; self.b];
        }
        let one = self.prop(s, h, v, r);
        self.norm2(&self.lin(r, &[(1.0, two), (-1.0, &one)]), r).iter().map(|x| 2.0 * x.sqrt() / 15.0).collect()
    }

    /// How fast `rho` moves at time `t`, at least, by batch entry: `|L rho|_1`. Only for an `L`
    /// that stays still.
    fn motion(&self, s: &S<D::Buf>, t: f64) -> Result<Vec<f64>, Err> {
        Ok(match s {
            S::Low(v, r, lv) => {
                // L rho = W S W† with W = (V | A V | L V), where S pairs V with A V, and each L V with itself
                let (n, r) = (self.n, *r);
                let av = self.drift(false, t, v, r);
                let (w, m) = self.cat(&[(v, r, 1.0), (&av, r, 1.0), (lv, self.p.l.len() * r, 1.0)]);
                let pair = |j: usize| {
                    (
                        if j < r {
                            j + r
                        } else if j < 2 * r {
                            j - r
                        } else {
                            j
                        },
                        1.0,
                    )
                };
                self.d.read(&w).chunks(n * m).map(|x| tn(x, n, m, &pair)).collect::<Result<_, _>>()?
            }
            S::Full(rho, k) => self.motion_full(rho, k),
        })
    }

    /// `U x` from `s` to `s + tau` on `c` columns.
    fn prop(&mut self, s: f64, tau: f64, x: &D::Buf, c: usize) -> D::Buf {
        if c == 0 {
            return self.zero(0);
        }
        if self.h1.is_empty() && self.l1.is_empty() {
            return self.expo(tau, x, c);
        }
        // Lawson's RK4: the classic RK4 after taking out the exact flow of the constant part
        let half = tau / 2.0;
        let k1 = self.drift(true, s, x, c);
        let a = self.expo(half, x, c);
        let ek1 = self.expo(half, &k1, c);
        let k2 = self.drift(true, s + half, &self.lin(c, &[(1.0, &a), (half, &ek1)]), c);
        let k3 = self.drift(true, s + half, &self.lin(c, &[(1.0, &a), (half, &k2)]), c);
        let y4 = self.lin(c, &[(1.0, &a), (tau, &k3)]);
        let y4 = self.expo(half, &y4, c);
        let k4 = self.drift(true, s + tau, &y4, c);
        let y = self.lin(c, &[(1.0, &a), (tau / 6.0, &ek1), (tau / 3.0, &k2), (tau / 3.0, &k3)]);
        let y = self.expo(half, &y, c);
        self.lin(c, &[(1.0, &y), (tau / 6.0, &k4)])
    }

    /// `exp(A0 tau) x` for the constant part `A0` of `A`.
    fn expo(&mut self, tau: f64, x: &D::Buf, c: usize) -> D::Buf {
        if self.nu == 0.0 {
            return self.lin(c, &[(1.0, x)]);
        }
        let mut y = self.zero(c);
        if let Some(diag) = &self.diag {
            // entry by entry: one diagonal term per batch entry, picked out by its number
            let b = self.b;
            let p = Prog {
                dims: vec![self.n],
                cap: vec![self.n],
                batch: b,
                loc: diag
                    .chunks(self.n)
                    .map(|z| Loc::Band { off: 0, vals: z.iter().map(|z| (z * tau).exp()).collect() })
                    .collect(),
                h: (0..b).map(|k| Term { f: vec![(0, k)], tape: vec![(0, k as u32)] }).collect(),
                num: (0..b * b).map(|i| if i % (b + 1) == 0 { 1.0 } else { 0.0 }).collect(),
                ..Default::default()
            };
            self.d.apply(&p, &p.cap, &p.h, &p.coef(&p.h, 0.0), false, c, x, &mut y);
            return y;
        }
        if self.dense {
            let i = self.mat(tau);
            self.d.mul(&self.cache[i].1, self.n, c, x, &mut y);
            return y;
        }
        // ponytail: a Taylor series in pieces of size 2 at most. Krylov would need fewer `apply` calls.
        let pieces = (self.nu * tau / 2.0).ceil().max(1.0);
        let dt = tau / pieces;
        y = self.lin(c, &[(1.0, x)]);
        for _ in 0..pieces as usize {
            let mut term = self.lin(c, &[(1.0, &y)]);
            for j in 1..=degree(self.nu * dt) {
                term = self.lin(c, &[(dt / j as f64, &self.drift(false, self.t0, &term, c))]);
                self.d.axpy(&vec![ONE; self.b], &term, &mut y);
            }
        }
        y
    }

    /// Where `exp(A0 tau)` is kept, after making it if needed. Keeps the levels from `tau / 2` to `2 tau`, the
    /// ones a step of `2 tau` and its halves use, so that at most a few `D x D` blocks are held.
    fn mat(&mut self, tau: f64) -> usize {
        let same = |e: &(f64, D::Buf)| (e.0 - tau).abs() <= 1e-12 * tau;
        if let Some(i) = self.cache.iter().position(same) {
            return i;
        }
        // the longest kept level that squares up to tau
        let up = |e: &(f64, D::Buf)| {
            let j = (tau / e.0).log2().round();
            j >= 1.0 && (e.0 * j.exp2() - tau).abs() <= 1e-12 * tau
        };
        let from = self.cache.iter().filter(|e| up(e)).map(|e| e.0).fold(0.0, f64::max);
        let near = |e: &(f64, D::Buf)| e.0 >= tau / 2.0 * (1.0 - 1e-12) && e.0 <= tau * 2.0 * (1.0 + 1e-12);
        self.cache.retain(|e| near(e) || e.0 == from);
        let new = self.make(tau, from);
        self.cache.retain(near);
        self.cache.extend(new);
        self.cache.iter().position(same).expect("just made")
    }

    /// `exp(A0 tau)`, and `exp(A0 tau / 2)` when it is made on the way: the kept level `from` squared up, or else
    /// `taylor` at `tau / 2^q` squared `q` times.
    fn make(&self, tau: f64, from: f64) -> Vec<(f64, D::Buf)> {
        let n = self.n;
        let square = |e: &D::Buf| {
            let mut y = self.zero(n);
            self.d.mul(e, n, n, e, &mut y);
            y
        };
        let (mut s, mut e) = match self.cache.iter().find(|e| from > 0.0 && e.0 == from) {
            Some(k) => (2.0 * from, square(&k.1)),
            None => {
                let q = (2.0 * self.nu * tau).log2().ceil().max(0.0) as i32;
                let s = tau / 2f64.powi(q);
                (s, self.d.load(&self.taylor(s)))
            }
        };
        let mut out = vec![];
        while s < tau * (1.0 - 1e-12) {
            let next = square(&e);
            if s >= tau / 2.0 * (1.0 - 1e-12) {
                out.push((s, e));
            }
            (s, e) = (2.0 * s, next);
        }
        out.push((tau, e));
        out
    }

    /// `exp(A0 s)` for `s |A0| <= 1/2`, (batch, D, D): its Taylor series on the identity through `apply`, 64 columns
    /// at a time, so that no `D x D` block but the answer is held and no product of two is taken.
    fn taylor(&self, s: f64) -> Vec<C> {
        let (n, b) = (self.n, self.b);
        let mut out = vec![C::default(); b * n * n];
        for j in (0..n).step_by(64) {
            let w = (n - j).min(64);
            let mut e = vec![C::default(); b * n * w];
            (0..b * w).for_each(|i| e[(i / w * n + j + i % w) * w + i % w] = ONE);
            let (mut term, mut sum) = (self.d.load(&e), self.d.load(&e));
            for k in 1..=degree(self.nu * s) {
                term = self.lin(w, &[(s / k as f64, &self.drift(false, self.t0, &term, w))]);
                self.d.axpy(&vec![ONE; b], &term, &mut sum);
            }
            let y = self.d.read(&sum);
            for (row, y) in out.chunks_mut(n).zip(y.chunks(w)) {
                row[j..j + w].copy_from_slice(y);
            }
        }
        out
    }

    /// `A x` for the part of `A` that changes with time (`moving`), or for the rest.
    fn drift(&self, moving: bool, t: f64, x: &D::Buf, c: usize) -> D::Buf {
        let (h, ls) = if moving { (&self.h1, &self.l1) } else { (&self.h0, &self.l0) };
        let mut y = self.zero(c);
        self.op(h, C::new(0.0, -1.0), t, false, x, c, &mut y);
        for l in ls {
            let mut z = self.zero(c);
            self.op(l, ONE, t, false, x, c, &mut z);
            self.op(l, C::new(-0.5, 0.0), t, true, &z, c, &mut y);
        }
        y
    }

    /// The jumps of `x` at time `t`, side by side: `K c` columns.
    fn jumps(&self, t: f64, x: &D::Buf, c: usize) -> D::Buf {
        let mut ys: Vec<D::Buf> = self
            .p
            .l
            .iter()
            .map(|l| {
                let mut y = self.zero(c);
                self.op(l, ONE, t, false, x, c, &mut y);
                y
            })
            .collect();
        if ys.len() == 1 {
            return ys.remove(0);
        }
        self.cat(&ys.iter().map(|y| (y, c, 1.0)).collect::<Vec<_>>()).0
    }

    /// `terms`, made ready once.
    fn ready(&self, p: &Prog, dims: &[usize], terms: &[Term]) -> Arc<D::Op> {
        self.ops.get(terms, dims, || self.d.op(p, dims, terms))
    }

    /// `y += s T x` for the terms at time `t`, or for their mirror.
    #[allow(clippy::too_many_arguments)]
    fn op(&self, terms: &[Term], s: C, t: f64, dag: bool, x: &D::Buf, c: usize, y: &mut D::Buf) {
        if !terms.is_empty() && c > 0 {
            let k: Vec<C> = self.p.coef(terms, t).into_iter().map(|k| k * s).collect();
            self.d.on(&self.ready(self.p, &self.dims, terms), &k, dag, c, x, y);
        }
    }

    /// `trunc` of the `c` columns of `x`, which go into `rho` times `w`.
    fn thin(&self, x: &D::Buf, c: usize, w: f64, cut: f64) -> Result<(D::Buf, usize, Vec<f64>), Err> {
        let (y, m, drop) = self.trunc(&self.cat(&[(x, c, 1.0)]), cut / w)?;
        Ok((y, m, drop.iter().map(|d| d * w).collect()))
    }

    /// The blocks side by side, each times its number, and how many columns that makes.
    fn cat(&self, parts: &[(&D::Buf, usize, f64)]) -> (D::Buf, usize) {
        let m = parts.iter().map(|p| p.1).sum();
        let (mut y, mut o) = (self.zero(m), 0);
        for &(x, c, s) in parts.iter().filter(|p| p.1 > 0) {
            let mut w = vec![C::default(); self.b * c * m];
            for (b, j) in (0..self.b).flat_map(|b| (0..c).map(move |j| (b, j))) {
                w[(b * c + j) * m + o + j] = C::new(s, 0.0);
            }
            self.d.axpy(&vec![ONE; self.b], &self.d.comb(x, c, &w, m), &mut y);
            o += c;
        }
        (y, m)
    }

    /// The fewest columns of `x` that keep all but `cut` of `rho` in every batch entry, and what each dropped.
    fn trunc(&self, (x, m): &(D::Buf, usize), cut: f64) -> Result<(D::Buf, usize, Vec<f64>), Err> {
        // the smaller side: x† x, or with more columns than rows rho = x x† itself
        let (m, wide) = (*m, *m > self.n);
        let side = if wide { self.n } else { m };
        let g = if wide { self.rho(x, m, m) } else { self.d.gram(x, x, self.n, m) };
        let es = g.chunks(side * side).map(|g| eigh(g, side)).collect::<Result<Vec<_>, _>>()?;
        // the eigenvalues rise, so drop from the front
        let off = |s: &[f64]| {
            let mut sum = 0.0;
            s.iter()
                .take_while(|&&e| {
                    sum += e.max(0.0);
                    sum <= cut
                })
                .count()
        };
        let k = side - es.iter().map(|(s, _)| off(s)).min().unwrap_or(0).min(side - 1);
        // each kept eigenvector with its largest entry real and positive, so the columns do not depend on faer's choice
        let w: Vec<C> = es
            .iter()
            .flat_map(|(s, u)| {
                let ph: Vec<C> = (side - k..side)
                    .rev()
                    .map(|j| {
                        let top =
                            (0..side)
                                .map(|i| u[(i, j)])
                                .fold(C::default(), |a, z| if z.norm() > a.norm() { z } else { a });
                        top.conj() / top.norm() * if wide { s[j].max(0.0).sqrt() } else { 1.0 }
                    })
                    .collect();
                (0..side).flat_map(move |i| (0..k).map(|j| u[(i, side - 1 - j)] * ph[j]).collect::<Vec<_>>())
            })
            .collect();
        let drop = es.iter().map(|(s, _)| s[..side - k].iter().map(|e| e.max(0.0)).sum()).collect();
        Ok((if wide { self.d.load(&w) } else { self.d.comb(x, m, &w, k) }, k, drop))
    }

    /// `x S x†` on the host, (batch, D, D), with `S` 1 on the first `kp` of the `m` columns and -1 on the rest.
    fn rho(&self, x: &D::Buf, m: usize, kp: usize) -> Vec<C> {
        let n = self.n;
        let one = |a: &[C], b: &[C]| {
            a.iter().zip(b).enumerate().map(|(l, (a, b))| a * b.conj() * if l < kp { 1.0 } else { -1.0 }).sum()
        };
        self.d
            .read(x)
            .chunks(n * m)
            .flat_map(|x| (0..n * n).map(|ij| one(&x[ij / n * m..][..m], &x[ij % n * m..][..m])).collect::<Vec<C>>())
            .collect()
    }

    /// The mean of each tracked operator at time `t`, (batch, track).
    fn look(&self, t: f64, v: &D::Buf, r: usize) -> Vec<C> {
        let ms: Vec<Vec<C>> = self
            .p
            .track
            .iter()
            .map(|o| {
                let mut y = self.zero(r);
                self.op(o, ONE, t, false, v, r, &mut y);
                self.d.dots(v, &y, self.n, r).chunks(r).map(|z| z.iter().sum()).collect()
            })
            .collect();
        (0..self.b).flat_map(|b| ms.iter().map(move |m| m[b])).collect()
    }

    /// At least the size of these terms' sum: the most `sum |c| prod |loc|` reaches over the batch.
    fn bound(&self, terms: &[Term]) -> f64 {
        let size = |l: &Loc| match l {
            Loc::Band { vals, .. } => vals.iter().map(|v| v.norm()).fold(0.0, f64::max),
            Loc::Full { vals, .. } => vals.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt(),
        };
        let c = self.p.coef(terms, self.t0);
        if c.iter().any(|c| !c.is_finite()) {
            return f64::NAN;
        }
        let one = |b: usize| -> f64 {
            terms
                .iter()
                .enumerate()
                .map(|(k, f)| {
                    c[k * self.b + b].norm() * f.f.iter().map(|&(_, l)| size(&self.p.loc[l])).product::<f64>()
                })
                .sum()
        };
        (0..self.b).map(one).fold(0.0, f64::max)
    }

    fn zero(&self, c: usize) -> D::Buf {
        self.d.zero(self.b * self.n * c)
    }

    /// `sum a x`, each with `c` columns.
    fn lin(&self, c: usize, xs: &[(f64, &D::Buf)]) -> D::Buf {
        let mut y = self.zero(c);
        for &(a, x) in xs {
            self.d.axpy(&vec![C::new(a, 0.0); self.b], x, &mut y);
        }
        y
    }

    /// The total chance by batch entry.
    fn norm2(&self, x: &D::Buf, c: usize) -> Vec<f64> {
        self.d.dots(x, x, self.n, c).chunks(c).map(|z| z.iter().map(|z| z.re).sum()).collect()
    }
}

/// How many terms of the Taylor series of `exp` reach 1e-17 at size `x`.
fn degree(x: f64) -> usize {
    let (mut m, mut term) = (0, 1.0);
    while term > 1e-17 {
        m += 1;
        term *= x / m as f64;
    }
    m
}

/// Eigenvalues, rising, and eigenvectors of the Hermitian `m x m` matrix `g`.
fn eigh(g: &[C], m: usize) -> Result<(Vec<f64>, Mat<C>), Err> {
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::evd::{self_adjoint_evd, self_adjoint_evd_scratch, ComputeEigenvectors};
    let bad = || Err::Fail("the state is no longer finite: a number in H or the noise may be infinite".into());
    if g.iter().any(|x| !x.is_finite()) {
        return Err(bad());
    }
    // one thread: these are small, and it gives the same bytes anywhere
    let par = faer::Par::Seq;
    let (mut u, mut s) = (Mat::zeros(m, m), faer::diag::Diag::zeros(m));
    let mut buf = MemBuffer::new(self_adjoint_evd_scratch::<C>(m, ComputeEigenvectors::Yes, par, Default::default()));
    let a = Mat::from_fn(m, m, |i, j| g[i * m + j]);
    self_adjoint_evd(a.as_ref(), s.as_mut(), Some(u.as_mut()), par, MemStack::new(&mut buf), Default::default())
        .map_err(|_| bad())?;
    Ok(((0..m).map(|i| s.column_vector()[i].re).collect(), u))
}

/// The trace norm of `X S X†` for `x` (n, m), where `S` takes column `j` to `s(j)` = (column, sign) and is
/// symmetric: with `X = Q R`, that of `R S R†`. A QR keeps the condition of `X`, where `X† X` would square it.
fn tn(x: &[C], n: usize, m: usize, s: &dyn Fn(usize) -> (usize, f64)) -> Result<f64, Err> {
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::qr::no_pivoting::factor::{qr_in_place, qr_in_place_scratch, recommended_block_size};
    let (q, par) = (n.min(m), faer::Par::Seq);
    if q == 0 {
        return Ok(0.0);
    }
    let (mut a, bs) = (Mat::from_fn(n, m, |i, j| x[i * m + j]), recommended_block_size::<C>(n, m));
    let mut coeff = Mat::zeros(bs, q);
    let mut buf = MemBuffer::new(qr_in_place_scratch::<C>(n, m, bs, par, Default::default()));
    qr_in_place(a.as_mut(), coeff.as_mut(), par, MemStack::new(&mut buf), Default::default());
    let r = Mat::from_fn(q, m, |i, j| if j >= i { a[(i, j)] } else { C::default() });
    let rs = Mat::from_fn(q, m, |i, j| {
        let (c, sign) = s(j);
        r[(i, c)] * sign
    });
    let g = &rs * r.adjoint();
    let (e, _) = eigh(&(0..q * q).map(|i| g[(i / q, i % q)]).collect::<Vec<_>>(), q)?;
    Ok(e.iter().map(|x| x.abs()).sum())
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlay_core::Cpu;

    fn band(off: isize, d: usize, f: impl Fn(usize) -> f64) -> Loc {
        Loc::Band { off, vals: (0..d).map(|i| C::new(f(i), 0.0)).collect() }
    }
    fn low(d: usize) -> Loc {
        band(1, d, |i| if i + 1 < d { ((i + 1) as f64).sqrt() } else { 0.0 })
    }
    fn up(d: usize) -> Loc {
        band(-1, d, |i| (i as f64).sqrt())
    }
    fn num(d: usize) -> Loc {
        band(0, d, |i| i as f64)
    }
    fn term(f: Vec<(usize, usize)>, tape: Vec<(u8, u32)>) -> Term {
        Term { f, tape }
    }
    fn coherent(d: usize, a: C) -> Vec<C> {
        let mut v = vec![C::new((-a.norm_sqr() / 2.0).exp(), 0.0)];
        (1..d).for_each(|n| v.push(v[n - 1] * a / (n as f64).sqrt()));
        v
    }
    /// The trace distance from `V V†` (V is n x r) to `|w><w|`.
    fn dist(v: &[C], r: usize, w: &[C]) -> f64 {
        let x: Vec<C> = (0..w.len() * (r + 1))
            .map(|i| if i % (r + 1) < r { v[i / (r + 1) * r + i % (r + 1)] } else { w[i / (r + 1)] })
            .collect();
        tn(&x, w.len(), r + 1, &|j| (j, if j < r { 1.0 } else { -1.0 })).unwrap() / 2.0
    }
    fn run(p: &Prog, v0: &[C], t: &[f64], tol: f64) -> Out {
        faer::set_global_parallelism(faer::Par::rayon(8));
        flow(&Cpu, &Job { p, v0, r0: 1, t, tol, keep: true }).unwrap()
    }
    #[test]
    fn more_columns_than_most_is_full_at_no_part() {
        // loss, gain and dephasing fill the rank of a coherent state: past 2 columns the run hands over
        let mut p = pushed(30);
        p.most = 2;
        let v = coherent(30, C::new(1.0, 0.0));
        match flow(&Cpu, &Job { p: &p, v0: &v, r0: 1, t: &[0.0, 1.0], tol: 1e-6, keep: false }) {
            Err(Err::Full { part, .. }) => assert_eq!(part, usize::MAX),
            x => panic!("{:?}", x.map(|o| o.r)),
        }
        // with loss alone `V` keeps 1 column, and a step holds 5
        p.l.truncate(1);
        for (most, fits) in [(4, false), (5, true)] {
            p.most = most;
            let o = flow(&Cpu, &Job { p: &p, v0: &v, r0: 1, t: &[0.0, 1.0], tol: 1e-6, keep: false });
            assert_eq!(o.is_ok(), fits);
        }
    }

    /// Loss at a tenth of what a run may drop per unit time, so that every step drops the jump, and its chance with it:
    /// what it drops on purpose is no step error, and the steps grow again after a ramp 1e-12 wide. The energy goes as t.
    #[test]
    fn a_chance_dropped_on_purpose_does_not_hold_the_steps_short() {
        let (tol, b) = (1e-4f64, 0.5 + 1e-12);
        let end = b + 1e-5;
        let p = Prog {
            dims: vec![2],
            cap: vec![2],
            batch: 1,
            loc: vec![low(2), num(2)],
            h: vec![term(vec![(0, 1)], vec![(1, 0)])],
            l: vec![vec![term(vec![(0, 0)], vec![(0, 0)])]],
            num: vec![(0.1 * tol / 3.0 / end).sqrt()],
            marks: vec![0.5, b],
            most: 100, // or so few levels go as rho, which drops nothing
            ..Default::default()
        };
        let out = run(&p, &[C::default(), ONE], &[0.0, end], tol);
        assert!(out.steps < 200, "{} steps", out.steps);
    }

    /// A number too fast for 64-bit times is refused, with noise and without, and an output one float after a mark is not.
    #[test]
    fn a_step_that_cannot_move_time_is_refused() {
        for (l, most) in [
            (vec![], 0),
            (vec![vec![term(vec![(0, 0)], vec![(0, 1)])]], 0),
            (vec![vec![term(vec![(0, 0)], vec![(0, 1)])]], 100),
        ] {
            let mut p = Prog {
                dims: vec![2],
                cap: vec![2],
                batch: 1,
                loc: vec![low(2), up(2)],
                h: (0..2).map(|k| term(vec![(0, k)], vec![(0, 0), (1, 0), (3, 0), (7, 0)])).collect(),
                l,
                num: vec![1e20, 0.3],
                marks: vec![1.5],
                most,
                ..Default::default()
            };
            let t = [1.0, 1.5, 1.5 + f64::EPSILON, 2.0];
            match flow(&Cpu, &Job { p: &p, v0: &[ONE, C::default()], r0: 1, t: &t, tol: 1e-4, keep: false }) {
                Err(Err::Fail(m)) => assert!(m.contains("64-bit times"), "{m}"),
                x => panic!("{x:?}"),
            }
            p.num[0] = 1.0;
            run(&p, &[ONE, C::default()], &t, 1e-4);
        }
    }

    /// A pushed mode with loss, gain and dephasing.
    fn pushed(d: usize) -> Prog {
        Prog {
            dims: vec![d],
            cap: vec![d],
            batch: 1,
            loc: vec![low(d), up(d), num(d)],
            h: vec![
                term(vec![(0, 2)], vec![(0, 0)]),
                term(vec![(0, 0)], vec![(0, 1)]),
                term(vec![(0, 1)], vec![(0, 1)]),
            ],
            l: vec![
                vec![term(vec![(0, 0)], vec![(0, 2)])],
                vec![term(vec![(0, 1)], vec![(0, 3)])],
                vec![term(vec![(0, 2)], vec![(0, 4)])],
            ],
            num: vec![1.0, 0.3, 0.2f64.sqrt(), 0.05f64.sqrt(), 0.02f64.sqrt()],
            ..Default::default()
        }
    }

    /// A driven leaky mode, `H = w n + e (a + a†)` with loss `k`: in it a coherent state stays coherent.
    fn driven(d: usize, parts: usize, w: f64, e: f64, k: f64) -> Prog {
        Prog {
            dims: vec![d, 2][..parts].to_vec(),
            cap: vec![d, 2][..parts].to_vec(),
            batch: 1,
            loc: vec![low(d), up(d), num(d)],
            h: vec![
                term(vec![(0, 2)], vec![(0, 0)]),
                term(vec![(0, 0)], vec![(0, 1)]),
                term(vec![(0, 1)], vec![(0, 1)]),
            ],
            l: vec![vec![term(vec![(0, 0)], vec![(0, 2)])]],
            num: vec![w, e, k.sqrt()],
            ..Default::default()
        }
    }
    /// `alpha` at time `t`: it relaxes to `-i e / (i w + k / 2)`.
    fn alpha(a: C, w: f64, e: f64, k: f64, t: f64) -> C {
        let (g, i) = (C::new(k / 2.0, w), C::i());
        let fix = -i * e / g;
        fix + (a - fix) * (-g * t).exp()
    }

    /// Dephasing and a turning phase, still or moving, under many asked times: `rho` is right at each, also where its
    /// fastest entries die inside a step, and the times take no steps of their own.
    #[test]
    fn asked_times_inside_a_step_are_right() {
        let d = 12;
        let t: Vec<f64> = (0..=400).map(|i| i as f64 / 80.0).collect();
        for moving in [false, true] {
            let p = Prog {
                dims: vec![d],
                cap: vec![d],
                batch: 1,
                loc: vec![band(0, d, |i| (i * i) as f64), num(d)],
                h: vec![term(vec![(0, 0)], if moving { vec![(0, 0), (1, 0), (3, 0)] } else { vec![(0, 0)] })],
                l: vec![vec![term(vec![(0, 1)], vec![(0, 1)])]],
                num: vec![0.02, 0.5f64.sqrt()],
                ..Default::default()
            };
            let out = run(&p, &vec![C::from((d as f64).sqrt().recip()); d], &t, 1e-6);
            for (i, &t) in t.iter().enumerate() {
                let (v, r, turn) = (&out.v[0][i], out.r[0][i], 0.02 * if moving { t * t / 2.0 } else { t });
                for (a, b) in (0..d).flat_map(|a| (0..d).map(move |b| (a as f64, b as f64))) {
                    let want = C::new(-0.25 * (a - b).powi(2) * t, (b * b - a * a) * turn).exp() / d as f64;
                    let got: C = (0..r).map(|k| v[a as usize * r + k] * v[b as usize * r + k].conj()).sum();
                    assert!((got - want).norm() < 1e-6, "moving {moving}, t {t}, {a} {b}: {got}, not {want}");
                }
            }
            assert!(out.steps < 130, "moving {moving}: {} steps", out.steps);
        }
    }

    #[test]
    fn many_jumps_or_columns_go_as_rho() {
        let of = |d: usize, cap: usize, k: usize, r: usize| {
            let l = vec![vec![term(vec![(0, 0)], vec![(0, 0)])]; k];
            let h = vec![term(vec![(0, 1)], vec![(0, 0)])];
            let p = Prog {
                dims: vec![d],
                cap: vec![cap],
                batch: 1,
                loc: vec![low(cap), up(cap)],
                h,
                l,
                num: vec![1.0],
                ..Default::default()
            };
            fuller(&p, d, r, 1e-6)
        };
        let go = |d, cap, k| of(d, cap, k, 1);
        assert!(go(676, 676, 7) && go(60, 60, 1) && go(60, 900, 1));
        assert!(go(200, 900, 2) && !go(200, 200, 1) && !go(4096, 4096, 10));
        assert!(of(200, 200, 1, 12) && of(200, 900, 1, 12) && !of(200, 900, 1, 4));
        // a matrix kept in full, as for spins, weighs by what is in it: one number a row here, or all of them
        for (all, rho) in [(0.0, true), (1.0, false)] {
            let vals = (0..200 * 200).map(|q| C::from(if q / 200 == q % 200 { 1.0 } else { all })).collect();
            let p = Prog {
                dims: vec![200],
                cap: vec![200],
                batch: 1,
                loc: vec![Loc::Full { d: 200, vals }],
                l: vec![vec![term(vec![(0, 0)], vec![(0, 0)])]],
                num: vec![1.0],
                ..Default::default()
            };
            assert_eq!(fuller(&p, 200, 20, 1e-4), rho);
        }
    }

    /// A flash: 14 spins up (15 levels) share a leaky mode that starts empty. It grows as `rho`, in few steps, to the
    /// same end as with more than enough levels from the start.
    #[test]
    fn a_flash_grows_as_rho() {
        let end = |d: usize, tol: f64| {
            let j = |i: usize| ((i * (15 - i.min(15))) as f64).sqrt();
            let both = |a, b| term(vec![(0, a), (1, b)], vec![(0, 0)]);
            let p = Prog {
                dims: vec![d, 15],
                cap: vec![64, 15],
                batch: 1,
                loc: vec![low(64), up(64), band(1, 15, |i| j(i + 1)), band(-1, 15, j), num(64)],
                h: vec![both(0, 3), both(1, 2)],
                l: vec![vec![term(vec![(0, 0)], vec![(0, 1)])]],
                num: vec![1.0, 10f64.sqrt()],
                track: vec![vec![term(vec![(0, 4)], vec![(0, 0)])]],
                ..Default::default()
            };
            let v0: Vec<C> = (0..15 * d).map(|i| C::from(f64::from(i == 14))).collect();
            let out = run(&p, &v0, &[0.0, 0.5, 1.0], tol);
            (out.mean[1].re, out.mean[2].re, out.steps)
        };
        let ((a, b, steps), (x, y, _)) = (end(1, 1e-4), end(40, 1e-8));
        assert!((a - x).abs() < 1e-3 && (b - y).abs() < 1e-3 && x > 0.5, "{a} {b}, not {x} {y}");
        assert!(steps < 100, "{steps} steps");
    }

    /// Three photons at a time against loss: a thin tail reaches far up, and 240 levels are right to 3e-8 in trace
    /// distance. The run stops growing where `tol` is met.
    #[test]
    fn a_three_photon_drive_at_a_tight_tol_stops_growing() {
        let cap = 2048;
        let up3 = |i: usize| ((i * i.saturating_sub(1) * i.saturating_sub(2)) as f64).sqrt();
        let p = Prog {
            dims: vec![8],
            cap: vec![cap],
            batch: 1,
            loc: vec![low(cap), band(3, cap, |i| if i + 3 < cap { up3(i + 3) } else { 0.0 }), band(-3, cap, up3)],
            h: vec![term(vec![(0, 1)], vec![(0, 1)]), term(vec![(0, 2)], vec![(0, 1)])],
            l: vec![vec![term(vec![(0, 0)], vec![(0, 0)])]],
            num: vec![1.0, 0.05],
            ..Default::default()
        };
        let out = run(&p, &coherent(8, C::default()), &[0.0, 2.8], 1e-6);
        assert!(out.dims[0][1][0] <= 512 && out.err[0] <= 1e-6, "{:?} {:e}", out.dims[0][1], out.err[0]);
    }

    /// Units change nothing: with every number of H and of the noise 3e10 times larger, and the time as much shorter, a
    /// run takes the same steps, with numbers that matter and with weak ones. As `rho` (3 levels) and as `V` (64).
    #[test]
    fn units_change_no_step() {
        for (d, weak) in [(3, 1.0), (3, 1e-3), (64, 1.0), (64, 1e-3)] {
            let steps = |u: f64| {
                let sin = |k: u32| vec![(0, k), (0, 0), (1, 0), (3, 0), (6, 0), (3, 0)];
                let p = Prog {
                    dims: vec![d],
                    cap: vec![d],
                    batch: 1,
                    loc: vec![low(d), num(d), up(d)],
                    h: vec![term(vec![(0, 1)], vec![(0, 3)]), term(vec![(0, 0)], sin(1)), term(vec![(0, 2)], sin(1))],
                    l: vec![vec![term(vec![(0, 0)], sin(2))]],
                    num: vec![5.0 * u, 0.2 * weak * u, (0.3 * weak * u).sqrt(), u],
                    ..Default::default()
                };
                run(&p, &coherent(d, C::from(0.1)), &[0.0, 4.0 / u], 1e-4).steps
            };
            assert_eq!(steps(1.0), steps(3e10), "{d} {weak}");
        }
    }

    /// Rates `0.3 (1 + sin 2t)`, which touches 0, and `0.3 (|sin 2t| + sin 2t)`, which rests there: the jump holds their
    /// root, with a kink, and level 1 decays by their integral. As `rho` (3 levels) and as `V` (64).
    #[test]
    fn a_rate_that_touches_zero_is_followed() {
        use std::f64::consts::PI;
        let (sin, t) = ([(0, 0), (1, 0), (3, 0), (6, 0)], [0.0, 2.0, 5.5, 9.0]);
        let touch = [&[(0, 1)], &sin[..], &[(2, 0)]].concat();
        let rest = [&sin[..], &sin, &sin, &[(3, 0), (0, 2), (5, 0), (2, 0)]].concat();
        let halves = |t: f64| if t % PI < PI / 2.0 { 1.0 - (2.0 * t).cos() } else { 2.0 };
        let touched = |t: f64| t + (1.0 - (2.0 * t).cos()) / 2.0;
        let rested = |t: f64| 2.0 * (t / PI).floor() + halves(t);
        for (tape, all) in [(touch, &touched as &dyn Fn(f64) -> f64), (rest, &rested)] {
            for (d, tol) in [(3, 1e-4), (3, 1e-6), (3, 1e-9), (64, 1e-4), (64, 1e-6)] {
                let p = Prog {
                    dims: vec![d],
                    cap: vec![d],
                    batch: 1,
                    loc: vec![low(d), num(d)],
                    h: vec![term(vec![(0, 1)], vec![(0, 1)])],
                    l: vec![vec![term(vec![(0, 0)], [&tape[..], &[(0, 3), (3, 0), (0, 2), (5, 0)]].concat())]],
                    track: vec![vec![term(vec![(0, 1)], vec![(0, 1)])]],
                    num: vec![2.0, 1.0, 0.5, 0.3],
                    ..Default::default()
                };
                let v0: Vec<C> = (0..d).map(|i| C::from(f64::from(i == 1))).collect();
                let out = run(&p, &v0, &t, tol);
                for (t, m) in t.iter().zip(&out.mean) {
                    let off = (m.re - (-0.3 * all(*t)).exp()).abs();
                    assert!(
                        off <= out.err[0] + 1e-13 && out.err[0] <= tol,
                        "{d} {tol:e} {t}: {off:e} {:e}",
                        out.err[0]
                    );
                }
            }
        }
    }

    /// Loss on levels 0, 1000, 1970: `rho01` is fed from `rho12`, which turns at the anharmonicity, 30, against it. With
    /// weak loss the steps grow long, and Simpson's rule on the jumps must not miss that turn. As `rho` (3 levels) and
    /// as `V` (64).
    #[test]
    fn loss_between_uneven_levels_keeps_its_coherences() {
        for d in [3, 64] {
            let (g, e) = (0.01f64, |n: usize| 1000.0 * n as f64 - 15.0 * (n * n.saturating_sub(1)) as f64);
            let p = Prog {
                dims: vec![d],
                cap: vec![d],
                batch: 1,
                loc: vec![low(d), band(0, d, e), band(-1, d, |i| f64::from(u8::from(i == 1)))],
                h: vec![term(vec![(0, 1)], vec![(0, 0)])],
                l: vec![vec![term(vec![(0, 0)], vec![(0, 1)])]],
                track: vec![vec![term(vec![(0, 2)], vec![(0, 0)])]],
                num: vec![1.0, g.sqrt()],
                ..Default::default()
            };
            let v: Vec<C> = (0..d).map(|i| C::from(if i < 3 { 3f64.sqrt().recip() } else { 0.0 })).collect();
            let t: Vec<f64> = (0..=10).map(f64::from).collect();
            let out = run(&p, &v, &t, 1e-9);
            // d rho_mn = (-i (E_m - E_n) - g (m + n) / 2) rho_mn + g sqrt((m + 1)(n + 1)) rho_(m+1)(n+1)
            let l = |m: usize, n: usize| C::new(-g * (m + n) as f64 / 2.0, e(n) - e(m));
            let (r01, r12) = (C::from(1.0 / 3.0), C::from(1.0 / 3.0));
            for (i, &t) in t.iter().enumerate() {
                let feed = g * 2f64.sqrt() * r12 * (((l(1, 2) - l(0, 1)) * t).exp() - 1.0) / (l(1, 2) - l(0, 1));
                let want = (l(0, 1) * t).exp() * (r01 + feed);
                let got = out.mean[i];
                assert!((got - want).norm() < 1e-8, "{d} levels at {t}: {got}, not {want}, {} steps", out.steps);
            }
        }
    }

    /// A lossy cat at a tight tol: the steps do not collapse. As `rho` (30 levels) and as `V` (64).
    #[test]
    fn a_lossy_cat_at_a_tight_tol_takes_few_steps() {
        for d in [30, 64] {
            let mut p = driven(d, 1, 0.0, 0.0, 0.5);
            p.h = vec![];
            p.track = vec![vec![term(vec![(0, 2)], vec![(0, 3)])]];
            p.num.push(1.0);
            let (a, b) = (coherent(d, C::from(2.0)), coherent(d, C::from(-2.0)));
            let cat: Vec<C> = a.iter().zip(&b).map(|(a, b)| (a + b) / (2.0 * (1.0 + (-8f64).exp())).sqrt()).collect();
            let t = [0.0, 0.5, 1.0, 1.5, 2.0];
            let out = run(&p, &cat, &t, 1e-8);
            for (i, &t) in t.iter().enumerate() {
                let want = 4.0 * 4f64.tanh() * (-0.5 * t).exp();
                assert!((out.mean[i].re - want).abs() < 1e-8, "{d} levels at {t}: {}, not {want}", out.mean[i].re);
            }
            assert!(out.steps < 3000, "{d} levels: {} steps", out.steps);
        }
    }

    /// A warm mode left for a long time settles, and is not stepped through to the end.
    #[test]
    fn a_settled_run_skips_ahead() {
        for d in [40, 70] {
            let (k, g) = (0.5, 0.1f64);
            let mut p = driven(d, 1, 1.0, 0.0, k);
            p.l.push(vec![term(vec![(0, 1)], vec![(0, 3)])]);
            p.track = vec![vec![term(vec![(0, 2)], vec![(0, 4)])]];
            p.num.extend([g.sqrt(), 1.0]);
            let out = run(&p, &coherent(d, C::default()), &[0.0, 1000.0], 1e-6);
            let n = out.mean[1].re;
            assert!((n - g / (k - g)).abs() < 1e-6 && out.steps < 2000, "{d}: {n} in {} steps", out.steps);
        }
    }

    /// As `rho` (40 levels) and as `V` (64).
    #[test]
    fn a_leaky_coherent_state_stays_coherent() {
        for d in [40, 64] {
            let (w, e, k, a) = (1.0, 0.5, 0.5, C::new(2.0, 0.0));
            let t = [0.0, 0.5, 1.0, 2.0];
            let out = run(&driven(d, 1, w, e, k), &coherent(d, a), &t, 1e-6);
            for (i, &t) in t.iter().enumerate() {
                let got = dist(&out.v[0][i], out.r[0][i], &coherent(d, alpha(a, w, e, k, t)));
                assert!(got < 1e-6, "{d} levels at {t}: {got}, {} steps", out.steps);
            }
        }
    }

    /// A driven mode with loss `k` and gain `g`: `<a>` moves as with loss `k - g` alone, and `<n> - |<a>|^2` warms to
    /// `g / (k - g)` at rate `k - g`. At 40 and 70 levels, and from 4 with room for 64.
    #[test]
    fn a_warm_driven_mode_relaxes_as_it_should() {
        for (d, cap, a) in [(40, 40, C::new(1.0, 0.5)), (70, 70, C::new(1.0, 0.5)), (4, 64, C::default())] {
            let (w, e, k, g) = (1.0, 0.5, 0.5, 0.1f64);
            let mut p = driven(cap, 1, w, e, k);
            p.dims = vec![d];
            p.l.push(vec![term(vec![(0, 1)], vec![(0, 3)])]);
            p.track = vec![vec![term(vec![(0, 0)], vec![(0, 4)])], vec![term(vec![(0, 2)], vec![(0, 4)])]];
            p.num.extend([g.sqrt(), 1.0]);
            let t = [0.0, 0.5, 1.0, 2.0];
            let out = run(&p, &coherent(d, a), &t, 1e-7);
            for (i, &t) in t.iter().enumerate() {
                let (m, n) = (out.mean[2 * i], out.mean[2 * i + 1].re);
                let want = alpha(a, w, e, k - g, t);
                let warm = want.norm_sqr() + g / (k - g) * (1.0 - (-(k - g) * t).exp());
                assert!((m - want).norm() < 1e-5 && (n - warm).abs() < 1e-5, "{d}: at {t} {m} {n}, not {want} {warm}");
                // and the kept state says the same
                let r = out.r[0][i];
                let kept: f64 = out.v[0][i]
                    .chunks(r)
                    .enumerate()
                    .map(|(j, x)| j as f64 * x.iter().map(|z| z.norm_sqr()).sum::<f64>())
                    .sum();
                assert!((kept - warm).abs() < 1e-5 && out.err[0] < 1e-7, "{d}: at {t} {kept}, not {warm}");
            }
        }
    }

    #[test]
    fn a_batch_entry_has_the_bytes_of_its_run_alone() {
        let mut p = pushed(12);
        (p.batch, p.num) = (2, p.num.iter().flat_map(|&x| [x, 1.5 * x]).collect());
        let v0 = coherent(12, ONE);
        let t = [0.0, 1.0, 2.0];
        let both = each(&Job { p: &p, v0: &v0, r0: 1, t: &t, tol: 1e-6, keep: true }).unwrap();
        for b in 0..2 {
            let q = Prog { batch: 1, num: p.num.iter().skip(b).step_by(2).copied().collect(), ..p.clone() };
            let one = flow(&Cpu, &Job { p: &q, v0: &v0, r0: 1, t: &t, tol: 1e-6, keep: true }).unwrap();
            assert!(both.v[b] == one.v[0] && both.r[b] == one.r[0] && both.err[b] == one.err[0]);
        }
    }

    /// `H = w n + (W / 2)(e^{-iwt} a† + e^{iwt} a)` is `(W / 2) x` in the frame turning with `w`, so `P1 = sin²(W t / 2)`.
    #[test]
    fn a_driven_qubit_turns_over_at_the_rabi_rate() {
        let wave = |w: u32| vec![(11, 0), (0, w), (3, 0), (1, 0), (3, 0), (8, 0), (0, 2), (3, 0)];
        // alone, as rho, and beside an idle mode, as V
        for idle in [1, 32] {
            let p = Prog {
                dims: vec![2, idle],
                cap: vec![2, idle],
                batch: 1,
                loc: vec![low(2), up(2), num(2)],
                h: vec![term(vec![(0, 2)], vec![(0, 0)]), term(vec![(0, 1)], wave(1)), term(vec![(0, 0)], wave(0))],
                track: vec![vec![term(vec![(0, 2)], vec![(0, 3)])]],
                num: vec![3.0, -3.0, 0.5, 1.0],
                ..Default::default()
            };
            let t: Vec<f64> = (0..7).map(f64::from).collect();
            let v0: Vec<C> = (0..2 * idle).map(|i| if i == 0 { ONE } else { C::default() }).collect();
            let out = run(&p, &v0, &t, 1e-6);
            for (i, &t) in t.iter().enumerate() {
                let got = out.mean[i].re - (t / 2.0).sin().powi(2);
                assert!(got.abs() < 1e-6 && out.r[0][i] == 1, "{idle}: at {t}: off by {got}, {} steps", out.steps);
            }
        }
    }

    #[test]
    fn total_chance_stays_one_over_a_long_run() {
        let d = 12;
        let t: Vec<f64> = (0..11).map(|i| 10.0 * i as f64).collect();
        let out = run(&pushed(d), &coherent(d, ONE), &t, 1e-4);
        for (i, v) in out.v[0].iter().enumerate().skip(1) {
            let total: f64 = v.iter().map(|z| z.norm_sqr()).sum();
            assert!((total - 1.0).abs() < 1e-12, "at {}: {total}", t[i]);
        }
    }

    #[test]
    fn threads_do_not_change_a_byte() {
        let d = 12;
        let go = |n| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
                .install(|| run(&pushed(d), &coherent(d, ONE), &[0.0, 1.0, 2.0], 1e-6))
        };
        let (a, b) = (go(1), go(8));
        assert!(a.v == b.v && a.mean == b.mean && a.err == b.err);
    }

    /// Above `DENSE`, the flow comes from `apply`: a driven leaky coherent state next to an idle qubit.
    #[test]
    fn a_big_leaky_coherent_state_stays_coherent() {
        let (d, e, k, a) = (513, 0.5, 0.2, C::new(2.0, 0.0));
        let pad = |v: Vec<C>| v.into_iter().flat_map(|x| [x, C::default()]).collect::<Vec<_>>();
        let out = run(&driven(d, 2, 0.0, e, k), &pad(coherent(d, a)), &[0.0, 1.0], 1e-6);
        let got = dist(&out.v[0][1], out.r[0][1], &pad(coherent(d, alpha(a, 0.0, e, k, 1.0))));
        assert!(got < 1e-6, "{got}, {} steps", out.steps);
    }
}
