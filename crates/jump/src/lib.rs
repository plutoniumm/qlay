//! Random runs: one column per run, all sharing one step. A run jumps when its weight falls under its random number.
use qlay_core::{Cpu, Dev, Err, Job, Loc, Out, Prog, Term, C, MOST};
use rayon::prelude::*;
use std::any::Any;

// Dormand and Prince: order 5, checked against order 4 from the same stages. The last row gives the new state.
const NODE: [f64; 7] = [0.0, 0.2, 0.3, 0.8, 8.0 / 9.0, 1.0, 1.0];
const RK: [&[f64]; 7] = [
    &[],
    &[0.2],
    &[3.0 / 40.0, 9.0 / 40.0],
    &[44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0],
    &[19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0],
    &[9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0],
    &[35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0],
];
/// What a step may err by whatever its share of tol: rounding. A pulse's edge is so short that its times are coarse.
const FLOOR: f64 = 16.0 * f64::EPSILON;
/// The shortest step, as a part of the run, where the numbers of H and the noise stay still, and at an edge, as of a
/// `q.step`, which is 1e-12 wide.
const LEAST: [f64; 2] = [1e-12, 1e-18];
const ERR: [f64; 7] =
    [71.0 / 57600.0, 0.0, -71.0 / 16695.0, 71.0 / 1920.0, -17253.0 / 339200.0, 22.0 / 525.0, -1.0 / 40.0];

/// `shots` runs from `job.v0`. `mean` is the average over runs, `sem` its error bar, `v` all runs over `sqrt(shots)`.
/// It runs on a worker of the thread pool, so that the work it shares out does not wait for a thread to wake.
pub fn jump<D: Dev + 'static>(d: &D, job: &Job, shots: usize, seed: u64) -> Result<Out, Err> {
    clicks(d, job, shots, seed).map(|o| o.0)
}

/// The jumps of one run: (time, which `L`).
pub type Clicks = Vec<(f64, usize)>;

/// As `jump`, with the jumps of each shot of each sweep entry: a fair sample, so some of them have none.
pub fn clicks<D: Dev + 'static>(d: &D, job: &Job, shots: usize, seed: u64) -> Result<(Out, Vec<Clicks>), Err> {
    job.check()?;
    rayon::scope(|_| runs(d, job, shots, seed))
}

fn runs<D: Dev + 'static>(d: &D, job: &Job, shots: usize, seed: u64) -> Result<(Out, Vec<Clicks>), Err> {
    let (p0, t, tol, r0) = (job.p, job.t, job.tol, job.r0);
    let (per, n) = (p0.dims.iter().product::<usize>() * r0, p0.cap.iter().product::<usize>());
    let len = job.v0.len();
    if shots == 0 {
        return Err(Err::Fail("jump needs at least 1 shot".into()));
    }
    // 10 copies of every run of every sweep entry, as bytes: a run that cannot fit would abort the whole process. run.py
    // stops far earlier, at 1 GB, but whoever calls the core gets a message.
    let bytes = shots.checked_add(r0).and_then(|s| s.checked_mul(n)?.checked_mul(160)?.checked_mul(p0.batch));
    if bytes.is_none_or(|b| b > 1 << 34) {
        return Err(Err::Fail(format!("{shots} runs of {n} numbers need more than 16 GB: ask for fewer shots")));
    }
    // With chance left to fall, loss built into H would be counted as jumps: refused when H x and H† x differ for a
    // fixed x at a time asked for or a mark (where every pulse is). ponytail: sample between them if loss hides there.
    if p0.fall {
        let size = per / r0 * p0.batch;
        let x: Vec<C> = (0..size).map(|i| C::new((i as f64 * 0.618).fract(), (i as f64 * 0.414).fract())).collect();
        let hop = Cpu.op(p0, &p0.dims, &p0.h);
        let h = |t: f64, dag: bool| {
            let mut y = vec![C::default(); size];
            Cpu.on(&hop, &p0.coef(&p0.h, t), dag, 1, &x, &mut y);
            y
        };
        let off = |t: f64| {
            let (a, b) = (h(t, false), h(t, true));
            let (diff, big) =
                a.iter().zip(&b).fold((0.0, 0.0), |(d, s), (a, b)| (d + (a - b).norm_sqr(), s + a.norm_sqr()));
            diff > 1e-20 * big
        };
        if t.iter().chain(&p0.marks).any(|&t| off(t)) {
            return Err(Err::Fail(
                "jump cannot let total chance fall (norm=False) with an H that is not Hermitian, as its loss would be counted as jumps: use method=\"exact\"".into(),
            ));
        }
    }
    let (span, g) = (t[t.len() - 1] - t[0], d.cols(n).max(1));
    // ponytail: runs at the cap from the start and never grows. Grow like flow if big caps cost too much.
    let at_cap = |b: usize| {
        let num = p0.num.iter().skip(b).step_by(p0.batch).copied().collect();
        Prog { dims: p0.cap.clone(), batch: 1, num, ..p0.clone() }
    };
    // One set of operators for every thread and sweep entry, made before any thread starts, so the same ones get
    // merged on any thread count. A run redone alone uses it too on the CPU; a GPU's runs get the CPU's own.
    let (shared, own);
    shared = ops(d, &at_cap(0), &p0.dims);
    let cpu: &Ops<Cpu> = match (&shared as &dyn Any).downcast_ref() {
        Some(o) => o,
        None => {
            own = ops(&Cpu, &Prog { track: vec![], ..at_cap(0) }, &p0.cap);
            &own
        }
    };
    // each entry of a sweep is its own run with the same seed, as if alone
    let entry = |b: usize| -> Result<(Out, Vec<Clicks>), Err> {
        let mut out = Out::default();
        let p = at_cap(b);
        let v0 = &job.v0[if len == per { 0 } else { b * per }..][..per];
        let w: Vec<f64> = (0..r0).map(|k| v0.iter().skip(k).step_by(r0).map(|v| v.norm_sqr()).sum()).collect();
        let a = effective(&p);
        let (o, one) = (Ready { p: &p, a: &a, o: &shared }, Ready { p: &p, a: &a, o: cpu });
        // start column `k` at the cap, rescaled to weight 1
        let col = |k: usize| {
            let mut x = vec![C::default(); n];
            v0.iter().skip(k).step_by(r0).enumerate().for_each(|(i, v)| x[at(i, &p0.dims, &p0.cap)] = v / w[k].sqrt());
            x
        };
        // Each start column's run without a jump, first to the end alone: its weight there is p0, its chance of never
        // jumping.
        let ks: Vec<usize> = (0..r0).filter(|&k| w[k] > 0.0).collect();
        let quiet = || -> Vec<Group> {
            let run = |&k: &usize| (col(k), Run { key: [0; 2], n: 0, u: 0.0, hits: vec![] });
            let one = |ks: &[usize]| Group { ln: vec![0.0; ks.len()], ..group(ks.iter().map(run).collect(), span) };
            ks.chunks(g).map(one).collect()
        };
        let kept = |gs: &[Group]| gs.iter().flat_map(Group::kept).collect::<Vec<f64>>();
        let mut first = quiet();
        let done = first.par_iter_mut().map(|gr| gr.go(d, &o, &one, tol, span, t[0], t[t.len() - 1]));
        done.collect::<Vec<_>>().into_iter().collect::<Result<(), Err>>()?;
        let (a, quiets) = (ks.len(), first.len());
        let p0s: Vec<f64> = kept(&first).into_iter().map(|k| if p.l.is_empty() { 1.0 } else { k.min(1.0) }).collect();
        let lost: Vec<f64> = ks.iter().zip(&p0s).map(|(&k, p0)| w[k] * (1.0 - p0)).collect();
        // Every shot jumps at least once: it starts by the weight each column loses, and its first number lies above p0.
        // A loss under a quarter of tol is left out, as an error (the steps take about 0.6 of tol), and no run jumps.
        let s = if lost.iter().sum::<f64>() > tol / 4.0 { shots } else { 0 };
        let shot = |j: usize| {
            let mut run = Run { key: [seed, j as u64], n: 0, u: 0.0, hits: vec![] };
            let i = pick(&lost, run.roll());
            run.u = p0s[i] + (1.0 - p0s[i]) * run.roll();
            (col(ks[i]), run)
        };
        let mut groups = quiet();
        groups.extend((0..s).step_by(g).map(|j0| group((j0..s.min(j0 + g)).map(shot).collect(), span)));
        let m = a + s;
        let mut now = t[0];
        let (mut dims, mut r, mut v, mut bars) = (vec![], vec![], vec![], vec![]);
        for (i, &ti) in t.iter().enumerate() {
            // The groups go to `ti` side by side on the cores, one at a time on each, and each then gives its runs'
            // weights and what each tracked O gives: no copy of every run at once. The first error in order, not the
            // first in time: the same on any thread count.
            let seen = groups.par_iter_mut().map(|gr| {
                gr.go(d, &o, &one, tol, span, now, ti)?;
                let (sg, x) = (gr.runs.len(), d.load(&gr.x));
                let w = d.dots(&x, &x, n, sg);
                let os = shared.track.iter().zip(&p.track).map(|(ol, l)| {
                    let mut y = d.zero(n * sg);
                    d.on(ol, &p.coef(l, ti), false, sg, &x, &mut y);
                    d.dots(&x, &y, n, sg).iter().zip(&w).map(|(o, w)| o / w.re).collect::<Vec<C>>()
                });
                Ok::<_, Err>((os.collect::<Vec<_>>(), w.iter().map(|w| w.re).collect::<Vec<f64>>()))
            });
            let (mut wt, mut os) = (vec![], vec![vec![]; p.track.len()]);
            for (o, w) in seen.collect::<Vec<_>>().into_iter().collect::<Result<Vec<_>, Err>>()? {
                os.iter_mut().zip(o).for_each(|(os, o)| os.extend(o));
                wt.extend(w);
            }
            now = ti;
            // The chance of no jump by now is known: the quiet runs stand for it, and the shots that jumped by now (two
            // draws at the start, two at each jump) for the rest. Before any has, the quiet runs stand for all.
            let q: Vec<f64> = ks.iter().zip(kept(&groups[..quiets])).map(|(&k, kept)| w[k] * kept).collect();
            let gone = ks.iter().map(|&k| w[k]).sum::<f64>() - q.iter().sum::<f64>();
            let jumped: Vec<bool> = groups[quiets..].iter().flat_map(|gr| gr.runs.iter().map(|r| r.n > 2)).collect();
            let nj = jumped.iter().filter(|&&j| j).count();
            let c = ks.iter().zip(&q).map(|(&k, &q)| if nj > 0 { q } else { w[k] });
            let c: Vec<f64> =
                c.chain(jumped.iter().map(|&j| if j { gone.max(0.0) / nj as f64 } else { 0.0 })).collect();
            for o in &os {
                out.mean.push(o.iter().zip(&c).map(|(o, c)| o * c).sum());
                let oj: Vec<C> = o[a..].iter().zip(&jumped).filter(|(_, &j)| j).map(|(o, _)| *o).collect();
                let mean = oj.iter().sum::<C>() / nj as f64;
                let spread = (oj.iter().map(|o| (o - mean).norm_sqr()).sum::<f64>() / (nj as f64 - 1.0)).sqrt();
                // how far the jumped runs are from the quiet ones: what the weight gone moves when none has jumped
                let oq = o[..a].iter().zip(&q).map(|(o, q)| o * q).sum::<C>() / q.iter().sum::<f64>();
                bars.push((gone, nj, spread, (mean - oq).norm()));
            }
            if job.keep || i + 1 == t.len() {
                let host =
                    (0..n).flat_map(|i| groups.iter().flat_map(move |gr| &gr.x[i * gr.runs.len()..][..gr.runs.len()]));
                v.push(host.enumerate().map(|(i, v)| v * (c[i % m] / wt[i % m]).sqrt()).collect());
                dims.push(p0.cap.clone());
                r.push(m);
            }
        }
        // A bar is at least what one unseen shot could move: the weight gone by then, over the shots that stand for it,
        // times the largest spread of the run or distance from the quiet runs. Before 2 shots have jumped, that is the
        // bar (the spread is NaN, which max drops). Without shots it is 0.
        let k = p.track.len().max(1);
        let most: Vec<f64> = (0..k)
            .map(|l| bars.iter().skip(l).step_by(k).filter(|b| b.1 > 1).map(|b| b.2.max(b.3)).fold(f64::NAN, f64::max))
            .collect();
        out.sem.extend(bars.iter().enumerate().map(|(i, &(gone, nj, spread, _))| {
            let least = gone * most[i % k] / nj.max(1) as f64;
            if s == 0 {
                0.0
            } else {
                (gone * spread / (nj as f64).sqrt()).max(least)
            }
        }));
        out.steps += first.iter().chain(&groups).map(|gr| gr.steps).sum::<usize>();
        out.dims.push(dims);
        out.r.push(r);
        out.v.push(v);
        // a loss left out is an error of its own
        let out_err = groups.iter().map(|gr| gr.err).fold(0.0, f64::max);
        out.err.push(out_err + if s == 0 { lost.iter().sum() } else { 0.0 });
        // Every shot above jumps. In a fair sample one has no jump with the quiet runs' chance, by dice of its own.
        let quiet = 1.0 - lost.iter().sum::<f64>() / w.iter().sum::<f64>();
        let mut hits = vec![vec![]; shots];
        for (j, run) in groups.into_iter().skip(quiets).flat_map(|gr| gr.runs).enumerate() {
            if (Run { key: [!seed, j as u64], n: 0, u: 0.0, hits: vec![] }).roll() >= quiet {
                hits[j] = run.hits;
            }
        }
        Ok((out, hits))
    };
    let (mut out, mut hits) = (Out::default(), vec![]);
    // the entries side by side on the cores
    let outs: Vec<_> = (0..p0.batch).into_par_iter().map(entry).collect();
    for (o, h) in outs.into_iter().collect::<Result<Vec<_>, Err>>()? {
        hits.extend(h);
        out.dims.extend(o.dims);
        out.r.extend(o.r);
        out.v.extend(o.v);
        out.mean.extend(o.mean);
        out.sem.extend(o.sem);
        out.err.extend(o.err);
        out.steps += o.steps;
    }
    Ok((out, hits))
}

/// Runs as one group: `x` is (D, runs), its columns side by side.
fn group(cols: Vec<(Vec<C>, Run)>, span: f64) -> Group {
    let n = cols.first().map_or(0, |c| c.0.len());
    let x = (0..n).flat_map(|i| cols.iter().map(move |c| c.0[i])).collect();
    Group { x, runs: cols.into_iter().map(|c| c.1).collect(), h: span / 64.0, err: 0.0, steps: 0, ln: vec![] }
}

/// Runs that step together: `x` is (D, runs), with its own step `h`, error and count of steps.
struct Group {
    x: Vec<C>,
    runs: Vec<Run>,
    h: f64,
    err: f64,
    steps: usize,
    /// For runs that never jump: the ln of the weight each lost when it was set back to 1.
    ln: Vec<f64>,
}

impl Group {
    /// For runs that never jump: the weight of each, exp(ln) times its weight now.
    fn kept(&self) -> Vec<f64> {
        let s = self.runs.len();
        let now = |j: usize| self.x.iter().skip(j).step_by(s).map(|v| v.norm_sqr()).sum::<f64>();
        self.ln.iter().enumerate().map(|(j, ln)| ln.exp() * now(j)).collect()
    }

    /// Steps from `now` to `end`, never across a mark. A run whose weight falls under its `u` in a step is redone alone.
    #[allow(clippy::too_many_arguments)]
    fn go<'a, D: Dev>(
        &mut self,
        d: &D,
        o: &Ready<'a, D>,
        one: &Ready<'a, Cpu>,
        tol: f64,
        span: f64,
        mut now: f64,
        end: f64,
    ) -> Result<(), Err> {
        let (s, p) = (self.runs.len(), o.p);
        let (n, mut x) = (self.x.len() / s, d.load(&self.x));
        let mut slow = 0;
        while now < end {
            qlay_core::go()?;
            // no step crosses a mark
            let stop = p.marks.get(p.marks.partition_point(|&m| m <= now)).copied().filter(|&m| m < end).unwrap_or(end);
            let hh = p.clear(now, self.h.min(stop - now), tol);
            qlay_core::passes(now, hh, stop)?;
            let (mut y, e) = step(d, o, s, now, hh, &x);
            let (goal, worst) = (
                (tol * hh / span).max(FLOOR),
                e.iter().fold(0.0, |m: f64, &e| if e.is_nan() { f64::INFINITY } else { m.max(e) }),
            );
            let goal = if worst > goal { goal.max(p.blur(now, hh)) } else { goal };
            self.h = hh * (0.9 * (goal / worst).powf(0.2)).clamp(0.2, 5.0);
            slow = if (end - now) / hh > MOST { slow + 1 } else { 0 };
            if slow % 1000 == 999 {
                p.lasts(now, hh, end)?;
            }
            if worst > goal {
                if self.h < LEAST[usize::from(!p.rests(now, now + hh))] * span {
                    return Err(Err::Fail(format!("jump: the step fell to {:e} at t = {now}", self.h)));
                }
                continue;
            }
            let w = d.dots(&y, &y, n, s);
            let hit: Vec<usize> = (0..s).filter(|&j| !p.l.is_empty() && w[j].re < self.runs[j].u).collect();
            if !hit.is_empty() {
                let (old, mut new) = (d.read(&x), d.read(&y));
                let runs = &self.runs;
                let done = hit.into_par_iter().map(|j| {
                    let (col, mut run) = (old.iter().skip(j).step_by(s).copied().collect(), runs[j].clone());
                    lone(one, tol, span, now, hh, col, &mut run).map(|col| (j, col, run))
                });
                for (j, col, run) in done.collect::<Vec<_>>().into_iter().collect::<Result<Vec<_>, Err>>()? {
                    new.iter_mut().skip(j).step_by(s).zip(col).for_each(|(a, c)| *a = c);
                    self.runs[j] = run;
                }
                y = d.load(&new);
            }
            // A run that never jumps is set back to weight 1 when its weight nears the floor of the numbers, and the ln of
            // what it lost is kept.
            let low = |w: f64| w > 0.0 && w < if d.bits() < 64 { 1e-20 } else { 1e-100 };
            if !self.ln.is_empty() && w.iter().any(|w| low(w.re)) {
                let one = |w: f64| C::from(if low(w) { 1.0 / w.sqrt() } else { 1.0 });
                let scale: Vec<C> =
                    (0..s * s).map(|i| if i % (s + 1) == 0 { one(w[i / s].re) } else { C::default() }).collect();
                self.ln.iter_mut().zip(&w).filter(|(_, w)| low(w.re)).for_each(|(ln, w)| *ln += w.re.ln());
                y = d.comb(&y, s, &scale, s);
            }
            // after every step, as a part may fill and empty again within a few: no state goes on from one cut off
            full(d, o.o, &y, n, s, tol, now + hh)?;
            (x, self.err, now) = (y, self.err + worst, if hh == stop - now { stop } else { now + hh });
            self.h = self.h.max(2.0 * qlay_core::tick(now));
            self.steps += 1;
        }
        self.x = d.read(&x);
        Ok(())
    }
}

/// Full when a part past its start size holds more than tol of a run of `y` in its top levels, as a distance: the
/// square root of a chance, since what is cut there moves the rest by that. run.py then starts again with it twice as
/// big.
fn full<D: Dev>(d: &D, o: &Ops<D>, y: &D::Buf, n: usize, s: usize, tol: f64, t: f64) -> Result<(), Err> {
    if o.top.is_empty() {
        return Ok(());
    }
    let w = d.dots(y, y, n, s);
    for (k, top) in &o.top {
        let mut z = d.zero(n * s);
        d.on(top, &[C::from(1.0)], false, s, y, &mut z);
        if d.dots(y, &z, n, s).iter().zip(&w).any(|(z, w)| z.re > tol * tol * w.re) {
            return Err(Err::Full { part: *k, t });
        }
    }
    Ok(())
}

/// The operators of a job on a device: `A = -iH - sum L†L / 2` merged into one, each `L`, each tracked `O`, and for
/// each part past its start size the projector on its top levels: as many as the widest hop of a term, so that none
/// leaps over them, but at least 2, and at most half (a dense matrix reaches everywhere).
struct Ops<D: Dev> {
    a: D::Op,
    l: Vec<D::Op>,
    track: Vec<D::Op>,
    top: Vec<(usize, D::Op)>,
}

/// `p` at its cap, `dims` the parts' sizes at the start.
fn ops<D: Dev>(d: &D, p: &Prog, dims: &[usize]) -> Ops<D> {
    let (a, op) = (effective(p), |l: &Vec<Term>| d.op(p, &p.dims, l));
    let hop = |&(_, l): &(usize, usize)| match &a.loc[l] {
        Loc::Band { off, .. } => off.unsigned_abs(),
        Loc::Full { d, vals } => {
            let big = vals.iter().map(|v| v.norm()).fold(0.0, f64::max);
            let there = (0..d * d).filter(|&i| vals[i].norm() > 1e-12 * big);
            there.map(|i| (i / d).abs_diff(i % d)).max().unwrap_or(0)
        }
    };
    let top = dims.iter().zip(&p.dims).enumerate().filter(|(_, (d0, cap))| cap > d0).map(|(k, (_, &cap))| {
        let on = a.h.iter().chain(a.l.iter().flatten()).flat_map(|m| &m.f).filter(|f| f.0 == k);
        let far = on.map(hop).max().unwrap_or(0).min(cap / 2).max(2);
        let loc = vec![Loc::Band { off: 0, vals: (0..cap).map(|i| C::from(f64::from(i + far >= cap))).collect() }];
        let q = Prog { dims: p.dims.clone(), cap: p.dims.clone(), batch: 1, loc, num: vec![1.0], ..Default::default() };
        (k, d.op(&q, &p.dims, &[Term { f: vec![(k, 0)], tape: vec![(0, 0)] }]))
    });
    let (l, track) = (p.l.iter().map(op).collect(), p.track.iter().map(op).collect());
    Ops { a: d.op(&a, &p.dims, &a.h), l, track, top: top.collect() }
}

/// One sweep entry `p` (at its cap) with its `A` as `a`, and the job's operators.
struct Ready<'a, D: Dev> {
    p: &'a Prog,
    a: &'a Prog,
    o: &'a Ops<D>,
}

/// `p` (one batch entry, at its cap) with `h` holding the terms of `A = -iH - sum L†L / 2`. Each `L†L` is a sum of
/// products of the cut factors, written out per part: one band for two bands, else a Full block.
fn effective(p: &Prog) -> Prog {
    let mut a = p.clone();
    let (neg, half) = (a.num.len() as u32, a.num.len() as u32 + 1);
    a.num.extend([-1.0, -0.5]);
    for t in &mut a.h {
        t.tape.extend([(11, 0), (3, 0), (0, neg), (3, 0)]);
    }
    // a Loc at size n as a dense (n, n) matrix, the identity for none
    let dense = |f: Option<&(usize, usize)>, n: usize| -> Vec<C> {
        (0..n * n)
            .map(|q| (q / n, q % n))
            .map(|(i, j)| match f.map(|f| &p.loc[f.1]) {
                None => C::from(f64::from(i == j)),
                Some(Loc::Band { off, vals }) if j as isize == i as isize + off => vals[i],
                Some(Loc::Band { .. }) => C::default(),
                Some(Loc::Full { d, vals }) => vals[i * d + j],
            })
            .collect()
    };
    // a factor as one band (off, vals), the identity for none; None for a Full one
    let band = |f: Option<&(usize, usize)>, n: usize| match f.map(|f| &p.loc[f.1]) {
        None => Some((0, vec![C::from(1.0); n])),
        Some(Loc::Band { off, vals }) => Some((*off, vals.clone())),
        Some(Loc::Full { .. }) => None,
    };
    for l in &p.l {
        for (x, y) in l.iter().flat_map(|x| l.iter().map(move |y| (x, y))) {
            let mut f = vec![];
            for (part, &n) in p.dims.iter().enumerate() {
                let (fx, fy) = (x.f.iter().find(|f| f.0 == part), y.f.iter().find(|f| f.0 == part));
                if fx.is_some() || fy.is_some() {
                    f.push((part, a.loc.len()));
                    a.loc.push(match (band(fx, n), band(fy, n)) {
                        // (X† Y v)[i] = conj(x[i - ox]) y[i - ox] v[i - ox + oy]
                        (Some((ox, x)), Some((oy, y))) => Loc::Band {
                            off: oy - ox,
                            vals: (0..n as isize)
                                .map(|i| i - ox)
                                .map(|j| {
                                    if (0..n as isize).contains(&j) {
                                        x[j as usize].conj() * y[j as usize]
                                    } else {
                                        C::default()
                                    }
                                })
                                .collect(),
                        },
                        _ => {
                            let (mx, my) = (dense(fx, n), dense(fy, n));
                            let vals =
                                (0..n * n).map(|q| (0..n).map(|k| mx[k * n + q / n].conj() * my[k * n + q % n]).sum());
                            Loc::Full { d: n, vals: vals.collect() }
                        }
                    });
                }
            }
            let tape = [&x.tape[..], &[(9, 0)], &y.tape[..], &[(3, 0), (0, half), (3, 0)]].concat();
            a.h.push(Term { f, tape });
        }
    }
    a
}

/// One run's dice: `key` is (seed, shot), `n` counts its draws, `u` is where its weight jumps. `hits` are its jumps.
#[derive(Clone)]
struct Run {
    key: [u64; 2],
    n: u64,
    u: f64,
    hits: Clicks,
}

impl Run {
    /// The next number in [0, 1): a hash of (seed, shot, draw), so no thread or earlier call matters.
    fn roll(&mut self) -> f64 {
        self.n += 1;
        let mix = |mut z: u64| {
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let [seed, shot] = self.key;
        let z = [shot, self.n].iter().fold(mix(seed), |z, &x| mix(z ^ mix(x.wrapping_add(0x9e37_79b9_7f4a_7c15))));
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// One run from `t` over `h` on the CPU, as one column is too small for a GPU. It jumps each time its weight falls
/// under `run.u`, at a moment found by halving, and goes in pieces whose error is under `tol * piece / span`.
fn lone(o: &Ready<Cpu>, tol: f64, span: f64, mut t: f64, h: f64, mut x: Vec<C>, run: &mut Run) -> Result<Vec<C>, Err> {
    let (n, end, mut piece) = (x.len(), t + h, h);
    let go = |x: &Vec<C>, t: f64, h: f64| {
        let (y, e) = step(&Cpu, o, 1, t, h, x);
        (Cpu.dots(&y, &y, n, 1)[0].re, e[0], y)
    };
    let mut slow = 0;
    while t < end {
        let h = piece.min(end - t);
        qlay_core::passes(t, h, end)?;
        slow = if (end - t) / h > MOST { slow + 1 } else { 0 };
        if slow % 1000 == 999 {
            o.p.lasts(t, h, end)?;
        }
        let (w, e, y) = go(&x, t, h);
        let goal = (tol * h / span).max(FLOOR);
        if e.is_nan() || e > goal && e > o.p.blur(t, h) {
            piece = h / 2.0;
            if piece < LEAST[usize::from(!o.p.rests(t, t + h))] * span {
                return Err(Err::Fail(format!("jump: the step fell to {piece:e} at t = {t}")));
            }
            continue;
        }
        let next = |dt: f64| if dt == end - t { end } else { t + dt };
        if w >= run.u {
            (x, t, piece) = (y, next(h), 2.0 * h);
            continue;
        }
        let (mut lo, mut hi) = (0.0, h);
        for _ in 0..60 {
            if hi - lo <= tol * h {
                break;
            }
            let mid = (lo + hi) / 2.0;
            *if go(&x, t, mid).0 < run.u { &mut hi } else { &mut lo } = mid;
        }
        let (y, hit) = kick(&Cpu, o, t + hi, &go(&x, t, hi).2, run.roll());
        x = y;
        run.hits.extend(hit.map(|k| (next(hi), k)));
        (run.u, t) = (run.roll(), next(hi));
    }
    Ok(x)
}

/// The jump at `t`: one `L` picked by its weight `|L x|^2` with `u`, then rescaled to weight 1. When every `L x` is 0
/// (a rate of 0), the weight fell under `u` only by rounding: nothing jumps, and `x` is rescaled. Also which one it was.
fn kick<D: Dev>(d: &D, o: &Ready<D>, t: f64, x: &D::Buf, u: f64) -> (D::Buf, Option<usize>) {
    let p = o.p;
    let n = p.dims.iter().product();
    let ys: Vec<D::Buf> = p.l.iter().zip(&o.o.l).map(|(l, ol)| on(d, p, ol, &p.coef(l, t), 1, x)).collect();
    let w: Vec<f64> = ys.iter().map(|y| d.dots(y, y, n, 1)[0].re).collect();
    let k = pick(&w, u);
    let hit = (w[k] > 0.0).then_some(k);
    let (x, w) = if w[k] > 0.0 { (&ys[k], w[k]) } else { (x, d.dots(x, x, n, 1)[0].re) };
    let mut y = d.zero(n);
    d.axpy(&[C::from(w.sqrt().recip())], x, &mut y);
    (y, hit)
}

/// One step of size `h` from `t` for `r` columns: the new columns, and each one's error over its size.
fn step<D: Dev>(d: &D, o: &Ready<D>, r: usize, t: f64, h: f64, x: &D::Buf) -> (D::Buf, Vec<f64>) {
    let n = o.p.dims.iter().product::<usize>() * r;
    let add = |a: &[f64], k: &[D::Buf], y: &mut D::Buf| d.sum(&a.iter().map(|a| h * a).collect::<Vec<_>>(), k, y);
    let stage = |a: &[f64], k: &[D::Buf]| {
        let mut y = d.zero(n);
        d.axpy(&[C::from(1.0)], x, &mut y);
        add(a, k, &mut y);
        y
    };
    let mut k: Vec<D::Buf> = Vec::with_capacity(7);
    for (a, c) in RK.iter().zip(NODE).take(6) {
        let y = stage(a, &k);
        k.push(deriv(d, o, r, t + c * h, &y));
    }
    // the last stage is the new state
    let y = stage(RK[6], &k);
    k.push(deriv(d, o, r, t + h, &y));
    let mut e = d.zero(n);
    add(&ERR, &k, &mut e);
    let (e, w) = (d.dots(&e, &e, n / r, r), d.dots(&y, &y, n / r, r));
    (y, e.iter().zip(&w).map(|(e, w)| (e.re / w.re).sqrt()).collect())
}

/// `A x` with `A = -iH - sum L†L / 2`, in one pass.
fn deriv<D: Dev>(d: &D, o: &Ready<D>, r: usize, t: f64, x: &D::Buf) -> D::Buf {
    on(d, o.p, &o.o.a, &o.a.coef(&o.a.h, t), r, x)
}

fn on<D: Dev>(d: &D, p: &Prog, o: &D::Op, c: &[C], r: usize, x: &D::Buf) -> D::Buf {
    let mut y = d.zero(p.dims.iter().product::<usize>() * r);
    d.on(o, c, false, r, x, &mut y);
    y
}

/// The index whose share of `w` holds `u` in [0, 1). Zero weights are never picked.
fn pick(w: &[f64], u: f64) -> usize {
    let mut left = u * w.iter().sum::<f64>();
    w.iter()
        .position(|&w| {
            left -= w;
            left < 0.0
        })
        .unwrap_or_else(|| w.iter().rposition(|&w| w > 0.0).unwrap_or(0))
}

/// Index `i` at sizes `dims` as an index at sizes `cap`.
fn at(mut i: usize, dims: &[usize], cap: &[usize]) -> usize {
    let (mut j, mut stride) = (0, 1);
    for (&d, &c) in dims.iter().zip(cap).rev() {
        j += i % d * stride;
        i /= d;
        stride *= c;
    }
    j
}
#[cfg(test)]
mod tests {
    use super::*;
    use qlay_core::{Cpu, Loc, Term};

    fn apply<D: Dev>(d: &D, p: &Prog, terms: &[Term], c: &[C], dag: bool, r: usize, x: &D::Buf) -> D::Buf {
        let mut y = d.zero(p.dims.iter().product::<usize>() * r);
        d.apply(p, &p.dims, terms, c, dag, r, x, &mut y);
        y
    }

    const ONE: C = C::new(1.0, 0.0);
    const ZERO: C = C::new(0.0, 0.0);

    /// A qubit: `a`, `n`, `a†`. Noise `num[0] a`, track `num[1] n` and `num[1] a`, drive `num[2] (a + a†)`.
    fn qubit(batch: usize, num: Vec<f64>) -> Prog {
        let one = |k: usize, c: u32| vec![Term { f: vec![(0, k)], tape: vec![(0, c)] }];
        Prog {
            dims: vec![2],
            cap: vec![2],
            batch,
            loc: vec![
                Loc::Band { off: 1, vals: vec![ONE, ZERO] },
                Loc::Band { off: 0, vals: vec![ZERO, ONE] },
                Loc::Band { off: -1, vals: vec![ZERO, ONE] },
            ],
            h: [one(0, 2), one(2, 2)].concat(),
            l: vec![one(0, 0)],
            track: vec![one(1, 1), one(0, 1)],
            num,
            ..Default::default()
        }
    }

    /// A drive too fast for 64-bit times, late, where their steps are 1e-10: refused, not tried for ever.
    #[test]
    fn a_step_that_cannot_move_time_is_refused() {
        let mut p = qubit(1, vec![0.5, 1.0, 1e7, 1e20]);
        p.h.iter_mut().for_each(|k| k.tape = vec![(0, 2), (0, 3), (1, 0), (3, 0), (7, 0), (3, 0)]);
        let job = Job { p: &p, v0: &[ZERO, ONE], r0: 1, t: &[1e6, 1e6 + 1e-3], tol: 1e-4, keep: false };
        match jump(&Cpu, &job, 20, 1) {
            Err(Err::Fail(m)) => assert!(m.contains("64-bit times"), "{m}"),
            x => panic!("{x:?}"),
        }
    }

    /// Leaks at rate 1/4 from |1>, and at rate 1 from half |0>, half |1>: the mean of 2000 runs is within 5 error bars.
    #[test]
    fn leaky_qubit() {
        let (p, s) = (qubit(2, vec![0.5, 1.0, 1.0, 1.0, 0.0, 0.0]), std::f64::consts::FRAC_1_SQRT_2);
        let v0 = [ZERO, ZERO, ONE, ZERO, C::from(s), ZERO, ZERO, C::from(s)];
        let t: Vec<f64> = (0..6).map(|i| i as f64 * 0.5).collect();
        let out = jump(&Cpu, &Job { p: &p, v0: &v0, r0: 2, t: &t, tol: 1e-6, keep: false }, 2000, 7).unwrap();
        for (b, (k, start)) in [(0.25, 1.0), (1.0, 0.5)].into_iter().enumerate() {
            for (i, t) in t.iter().enumerate() {
                let (m, e) = (out.mean[(b * 6 + i) * 2], out.sem[(b * 6 + i) * 2]);
                let want: f64 = start * (-k * t).exp();
                // where every run has jumped there is no random error left, only the steps' (tol)
                let ok = (m.re - want).abs() <= 5.0 * e + 1e-6 && m.im == 0.0;
                assert!(ok, "batch {b} t {t}: {m} against {want} +- {e}");
            }
            // every shot, plus the run that never jumps from each start column
            let v = &out.v[b][0];
            assert_eq!((v.len(), out.r[b][0]), (2 * (2001 + b), 2001 + b));
            assert!((v.iter().map(|v| v.norm_sqr()).sum::<f64>() - 1.0).abs() < 1e-12);
        }
    }

    /// Without noise every run is the exact state: from |0>, driven by `(a + a†) / 2`, `<n> = sin^2(t / 2)`, `<a> = -i sin(t) / 2`.
    #[test]
    fn rabi() {
        let p = qubit(1, vec![0.0, 1.0, 0.5]);
        let t = [0.0, 1.0, 2.5];
        let out = jump(&Cpu, &Job { p: &p, v0: &[ONE, ZERO], r0: 1, t: &t, tol: 1e-8, keep: false }, 3, 0).unwrap();
        for (i, t) in t.iter().enumerate() {
            let want = [C::from((t / 2.0).sin().powi(2)), C::new(0.0, -t.sin() / 2.0)];
            for (k, want) in want.iter().enumerate() {
                assert!((out.mean[i * 2 + k] - want).norm() < 1e-7, "t {t}: {} against {want}", out.mean[i * 2 + k]);
            }
        }
        let leaky = qubit(1, vec![1.0, 1.0, 0.5]);
        let one = jump(&Cpu, &Job { p: &leaky, v0: &[ONE, ZERO], r0: 1, t: &t[1..], tol: 1e-8, keep: false }, 1, 0);
        assert!(one.unwrap().sem.iter().all(|e| e.is_nan()), "one run that may jump has no error bar");
        assert!(out.sem.iter().all(|&e| e == 0.0), "no run jumps, so there is no random error: {:?}", out.sem);
        for shots in [1_000_000_000, 1_000_000_000_000_000, usize::MAX] {
            let huge = jump(&Cpu, &Job { p: &leaky, v0: &[ONE, ZERO], r0: 1, t: &t, tol: 1e-8, keep: false }, shots, 0);
            assert!(matches!(huge, Err(Err::Fail(_))), "{shots} shots are refused, not a crash");
        }
        let back = Job { p: &p, v0: &[ONE, ZERO], r0: 1, t: &[0.0, 2.0, 1.0], tol: 1e-8, keep: false };
        assert!(matches!(jump(&Cpu, &back, 3, 0), Err(Err::Fail(_))), "times that fall are refused");
    }

    /// A driven qubit with weak, middling and strong loss: a run never jumps by t = 1 with chance p0 = 0.999, 0.5 and
    /// 0.001. Over 100 seeds the error bars of `<n>` are honest: about 68% of answers within 1 bar and 95% within 2.
    #[test]
    fn honest_bars() {
        let t = [0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0];
        for (k, p0) in [(0.0020967, 0.999), (1.4526694, 0.5), (13.763646, 0.001)] {
            let p = qubit(1, vec![f64::sqrt(k), 1.0, 10.0]);
            let want = exact(&p, &t, 1e-3);
            let (mut one, mut two, mut all) = (0, 0, 0);
            for seed in 0..100 {
                let job = Job { p: &p, v0: &[ONE, ZERO], r0: 1, t: &t, tol: 1e-8, keep: false };
                let out = jump(&Cpu, &job, 100, seed).unwrap();
                for i in (2..t.len() * 2).step_by(2) {
                    let (miss, e) = ((out.mean[i] - want[i]).norm(), out.sem[i]);
                    (all, one, two) = (all + 1, one + usize::from(miss <= e), two + usize::from(miss <= 2.0 * e));
                }
            }
            let (one, two) = (one as f64 / all as f64, two as f64 / all as f64);
            assert!(
                (0.58..0.8).contains(&one) && (0.9..0.99).contains(&two),
                "p0 {p0}: {one} within 1 bar, {two} within 2"
            );
        }
    }

    /// A drive `sin(2 pi 45 t)^2` is 0 at every time the first steps look at, from steps of 1. Checked by `clear`, the
    /// steps see it: its area turns the qubit by pi over the run of 64.
    #[test]
    fn hidden_drive() {
        let mut p = qubit(1, vec![0.0, 1.0, std::f64::consts::PI / 64.0, 90.0 * std::f64::consts::PI, 2.0]);
        let drive = vec![(0, 3), (1, 0), (3, 0), (6, 0), (0, 4), (5, 0), (0, 2), (3, 0)];
        p.h.iter_mut().for_each(|h| h.tape = drive.clone());
        let out = jump(&Cpu, &Job { p: &p, v0: &[ONE, ZERO], r0: 1, t: &[0.0, 64.0], tol: 1e-6, keep: false }, 10, 0);
        let n = out.unwrap().mean[2].re;
        assert!((n - 1.0).abs() < 1e-4, "{n}");
    }

    /// With `fall` (norm=False) an H that is not Hermitian is refused, as its loss would be counted as jumps. A Hermitian H
    /// gives the same bytes as without `fall`.
    #[test]
    fn fall() {
        let t = [0.0, 1.0];
        let go = |p: &Prog| {
            let job = Job { p, v0: &[ONE, ZERO], r0: 1, t: &t, tol: 1e-6, keep: true };
            jump(&Cpu, &job, 20, 3).map(|o| format!("{:?}", (o.mean, o.sem, o.v)))
        };
        let p = qubit(1, vec![1.0, 1.0, 0.5]);
        assert_eq!(go(&Prog { fall: true, ..p.clone() }).unwrap(), go(&p).unwrap());
        let lossy = Prog { fall: true, h: vec![p.h[0].clone()], ..p };
        assert!(matches!(go(&lossy), Err(Err::Fail(m)) if m.contains("method=\"exact\"")));
    }

    /// Runs that jump into |0> meet a phase too fast to follow (H = 1e12 |0><0|), so every group's step falls, each at
    /// its own time. The error given is the first group's, the same on any thread count.
    #[test]
    fn same_error_on_any_threads() {
        let mut p = qubit(1, vec![1.0, 1.0, 1e12]);
        p.loc.push(Loc::Band { off: 0, vals: vec![ONE, ZERO] });
        p.h = vec![Term { f: vec![(0, 3)], tape: vec![(0, 2)] }];
        let go = |threads| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let job = Job { p: &p, v0: &[ZERO, ONE], r0: 1, t: &[0.0, 2.0], tol: 1e-6, keep: false };
            match pool.install(|| jump(&Cpu, &job, 40000, 5)) {
                Err(Err::Fail(m)) => m,
                _ => panic!("the step falls"),
            }
        };
        let one = go(1);
        for _ in 0..5 {
            assert_eq!(go(8), one);
        }
    }

    /// A sweep of 3 on the CPU gives, entry by entry, the same bytes as each entry alone: its own run with the same
    /// seed. The entries take different steps.
    #[test]
    fn sweep_is_lone_runs() {
        let t = [0.0, 0.5, 2.0];
        let go =
            |p: &Prog| jump(&Cpu, &Job { p, v0: &[ONE, ZERO], r0: 1, t: &t, tol: 1e-6, keep: true }, 50, 9).unwrap();
        let all = go(&qubit(3, vec![0.2, 1.0, 3.0, 1.0, 1.0, 1.0, 0.5, 2.0, 6.0]));
        let mut steps = vec![];
        for (b, (k, w)) in [(0.2, 0.5), (1.0, 2.0), (3.0, 6.0)].into_iter().enumerate() {
            let one = go(&qubit(1, vec![k, 1.0, w]));
            let n = t.len() * 2;
            let sweep = (&all.mean[b * n..][..n], &all.sem[b * n..][..n], &all.v[b], &all.r[b], all.err[b]);
            let alone = (&one.mean[..], &one.sem[..], &one.v[0], &one.r[0], one.err[0]);
            assert_eq!(format!("{sweep:?}"), format!("{alone:?}"), "entry {b}");
            steps.push(one.steps);
        }
        assert_eq!(all.steps, steps.iter().sum::<usize>());
        assert!(steps[0] != steps[2], "{steps:?}");
    }

    /// A qubit decays from |1> at rate 1, seen at fine early times when few shots or none have jumped: every answer is
    /// within 2 bars of exp(-t), and no bar is 0 where the answer could be off.
    #[test]
    fn early_decay() {
        let p = qubit(1, vec![1.0, 1.0, 0.0]);
        let t = [0.0, 0.001, 0.005, 0.01, 0.1, 1.0, 5.0];
        for seed in 0..20 {
            let job = Job { p: &p, v0: &[ZERO, ONE], r0: 1, t: &t, tol: 1e-6, keep: false };
            let out = jump(&Cpu, &job, 100, seed).unwrap();
            for (i, t) in t.iter().enumerate().skip(1) {
                let (miss, e) = ((out.mean[i * 2].re - (-t).exp()).abs(), out.sem[i * 2]);
                assert!(miss <= 2.0 * e + 1e-6 && e > 0.0, "seed {seed} t {t}: off by {miss}, bar {e}");
            }
        }
    }

    /// A free mode from 1 level: `H = num[0] n + num[1] n^2 + num[2] (a + a†)`, noise `num[3] a` and `num[4] n`, track
    /// `num[5] n`.
    fn mode(cap: usize, num: Vec<f64>) -> Prog {
        let band = |off, v: fn(f64) -> f64| Loc::Band { off, vals: (0..cap).map(|i| C::from(v(i as f64))).collect() };
        let term = |o: usize, c: u32| Term { f: vec![(0, o)], tape: vec![(0, c)] };
        Prog {
            dims: vec![1],
            cap: vec![cap],
            batch: 1,
            loc: vec![band(1, |i| (i + 1.0).sqrt()), band(-1, f64::sqrt), band(0, |i| i), band(0, |i| i * i)],
            h: vec![term(2, 0), term(3, 1), term(0, 2), term(1, 2)],
            l: vec![vec![term(0, 3)], vec![term(2, 4)]],
            track: vec![vec![term(2, 5)]],
            num,
            ..Default::default()
        }
    }

    /// As run.py does: a run that comes back Full starts again with that part twice as big. Gives it and its sizes.
    fn grown(prog: impl Fn(&[usize]) -> Prog, mut cap: Vec<usize>, v0: &[C], t: f64, seed: u64) -> (Out, Vec<usize>) {
        loop {
            let job = Job { p: &prog(&cap), v0, r0: 1, t: &[0.0, t], tol: 1e-4, keep: false };
            match jump(&Cpu, &job, 200, seed) {
                Err(Err::Full { part, .. }) => cap[part] *= 2,
                out => return (out.unwrap(), cap),
            }
        }
    }

    /// 13 random driven modes with random Kerr, loss and dephasing, seen at [0, T] only: each grows past 8 levels and
    /// comes back near the vacuum by T. Then <n> at T is within 4 bars (and 1e-3) of RK4 on rho at 64 levels, where none
    /// of them reaches the top.
    #[test]
    fn free_mode_grows() {
        let mut z = 7u64;
        let mut r = || {
            z = z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (z >> 11) as f64 / (1u64 << 53) as f64
        };
        for case in 0..13 {
            // detuned so that <n> peaks at 8 to 25 half way and comes back near 0 by T, with a little Kerr and noise
            let (det, peak) = (0.8 + 0.7 * r(), 8.0 + 17.0 * r());
            let (f, kerr, k, g) = (det * peak.sqrt() / 2.0, 0.005 * r(), 0.05 * r(), 0.02 * r());
            let t = std::f64::consts::TAU / det * (0.95 + 0.1 * r());
            let prog = |cap: usize| mode(cap, vec![det, kerr, f, k.sqrt(), g.sqrt(), 1.0]);
            let (out, cap) = grown(|cap| prog(cap[0]), vec![8], &[ONE], t, case);
            let want = exact(&Prog { dims: vec![64], ..prog(64) }, &[0.0, t], 0.002)[1];
            let (m, e) = (out.mean[1], out.sem[1]);
            assert!((m - want).norm() <= 4.0 * e + 1e-3, "case {case} at {cap:?} levels: {m} against {want} +- {e}");
        }
    }

    /// A driven mode that is back at the vacuum after each of 60 turns, its top levels under tol of chance at 8 levels:
    /// the little that each turn cuts there would pile up to 4 tol.
    #[test]
    fn cuts_do_not_pile_up() {
        let prog = |cap: &[usize]| mode(cap[0], vec![1.0, 0.0, 0.42, 0.0, 0.0, 1.0]);
        let (out, cap) = grown(prog, vec![8], &[ONE], 60.0 * std::f64::consts::TAU, 0);
        assert!(out.mean[1].norm() < 1e-4, "{} at {cap:?} levels, not 0", out.mean[1]);
    }

    /// `a†^4 b + a^4 b†` from |0, 2> fills only levels 0, 4 and 8 of a: at 8 levels it leaps over the top two, and must
    /// grow all the same. Half a turn of those three states leaves `<n>` at 8 times the chance of |8, 0>.
    #[test]
    fn a_wide_hop_is_seen() {
        let prog = |cap: &[usize]| {
            let up = |s: f64| {
                (0..cap[0])
                    .map(|i| C::from((1..5).map(|k| i as f64 - s + f64::from(k)).product::<f64>().sqrt()))
                    .collect()
            };
            let band = |off, vals: [f64; 3]| Loc::Band { off, vals: vals.map(C::from).to_vec() };
            let loc = vec![
                Loc::Band { off: -4, vals: up(4.0) },
                Loc::Band { off: 4, vals: up(0.0) },
                band(1, [1.0, f64::sqrt(2.0), 0.0]),
                band(-1, [0.0, 1.0, f64::sqrt(2.0)]),
                Loc::Band { off: 0, vals: (0..cap[0]).map(|i| C::from(i as f64)).collect() },
            ];
            let term = |f: &[(usize, usize)]| Term { f: f.to_vec(), tape: vec![(0, 0)] };
            Prog {
                dims: vec![1, 3],
                cap: cap.to_vec(),
                batch: 1,
                loc,
                h: vec![term(&[(0, 0), (1, 2)]), term(&[(0, 1), (1, 3)])],
                track: vec![vec![term(&[(0, 4)])]],
                num: vec![1.0],
                ..Default::default()
            }
        };
        let (x, y) = (48.0, 1680.0); // the squares of the two couplings
        let t = std::f64::consts::PI / f64::sqrt(x + y);
        let (out, cap) = grown(prog, vec![8, 3], &[ZERO, ZERO, ONE], t, 0);
        let want = 8.0 * 4.0 * x * y / (x + y).powi(2);
        assert!((out.mean[1] - want).norm() < 1e-3, "{} at {cap:?} levels against {want}", out.mean[1]);
    }

    /// A start of NaN or all zeros is refused with the message of `Job::check`, as in flow.
    #[test]
    fn bad_starts() {
        let p = qubit(1, vec![1.0, 1.0, 0.5]);
        for v0 in [[C::new(f64::NAN, 0.0), ZERO], [ZERO; 2]] {
            let job = Job { p: &p, v0: &v0, r0: 1, t: &[0.0, 1.0], tol: 1e-4, keep: false };
            let (Err(Err::Fail(got)), Err(Err::Fail(want))) = (jump(&Cpu, &job, 3, 0), job.check()) else {
                panic!("{v0:?} is not refused")
            };
            assert_eq!(got, want);
        }
    }

    /// A free mode pushed so hard that its top two levels fill only in its last steps is still Full.
    #[test]
    fn fills_at_the_end() {
        let job = Job {
            p: &mode(8, vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0]),
            v0: &[ONE],
            r0: 1,
            t: &[0.0, 1.0],
            tol: 1e-4,
            keep: false,
        };
        assert!(matches!(jump(&Cpu, &job, 10, 0), Err(Err::Full { part: 0, .. })));
    }

    /// A qubit that decays for 1000 lifetimes: the run that never jumps is kept at weight 1, so nothing underflows.
    #[test]
    fn long_decay() {
        let p = qubit(1, vec![1.0, 1.0, 0.0]);
        let out = jump(&Cpu, &Job { p: &p, v0: &[ZERO, ONE], r0: 1, t: &[0.0, 1000.0], tol: 1e-6, keep: false }, 10, 0);
        let n = out.unwrap().mean[2];
        assert!(n.norm() < 1e-12, "{n}");
    }

    /// A pi pulse 0.003 wide, half way through a run of 10: with its marks no step crosses it, and the qubit flips.
    #[test]
    fn short_pulse() {
        let (t0, s) = (5.03, 0.003);
        let height = std::f64::consts::PI / (2.0 * s * (2.0 * std::f64::consts::PI).sqrt());
        let mut p = qubit(1, vec![0.0, 1.0, height, -t0, 2.0, -0.5 / (s * s)]);
        let gauss = vec![(1, 0), (0, 3), (2, 0), (0, 4), (5, 0), (0, 5), (3, 0), (8, 0), (0, 2), (3, 0)];
        p.h.iter_mut().for_each(|h| h.tape = gauss.clone());
        p.marks = vec![t0 - 4.0 * s, t0, t0 + 4.0 * s];
        let out = jump(&Cpu, &Job { p: &p, v0: &[ONE, ZERO], r0: 1, t: &[0.0, 10.0], tol: 1e-6, keep: false }, 10, 0);
        let n = out.unwrap().mean[2].re;
        assert!((n - 1.0).abs() < 1e-5, "{n}");
    }

    /// `Tr(O rho)` for each tracked `O` at each time, from RK4 on the whole rho with a small fixed step.
    fn exact(p: &Prog, t: &[f64], dt: f64) -> Vec<C> {
        let n: usize = p.dims.iter().product();
        let dag = |x: &[C]| (0..n * n).map(|i| x[i % n * n + i / n].conj()).collect::<Vec<C>>();
        let f = |x: &Vec<C>, t: f64| {
            let hx = apply(&Cpu, p, &p.h, &p.coef(&p.h, t), false, n, x);
            let mut y: Vec<C> = hx.iter().zip(dag(&hx)).map(|(a, b)| -C::i() * (a - b)).collect();
            for l in &p.l {
                let c = p.coef(l, t);
                let lx = apply(&Cpu, p, l, &c, false, n, x);
                let (llx, lxl) = (apply(&Cpu, p, l, &c, true, n, &lx), apply(&Cpu, p, l, &c, false, n, &dag(&lx)));
                let xll = dag(&llx);
                (0..n * n).for_each(|i| y[i] += lxl[i] - 0.5 * (llx[i] + xll[i]));
            }
            y
        };
        let add = |x: &Vec<C>, a: f64, k: &Vec<C>| x.iter().zip(k).map(|(x, k)| x + a * k).collect::<Vec<C>>();
        let (mut x, mut now, mut out) = (vec![ZERO; n * n], t[0], vec![]);
        x[0] = ONE;
        for &ti in t {
            while now < ti - 1e-12 {
                let h = dt.min(ti - now);
                let k1 = f(&x, now);
                let k2 = f(&add(&x, h / 2.0, &k1), now + h / 2.0);
                let k3 = f(&add(&x, h / 2.0, &k2), now + h / 2.0);
                let k4 = f(&add(&x, h, &k3), now + h);
                x = (0..n * n).map(|i| x[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])).collect();
                x = x.iter().zip(dag(&x)).map(|(a, b)| (a + b) / 2.0).collect(); // f assumes rho = rho†
                now += h;
            }
            for l in &p.track {
                let o = apply(&Cpu, p, l, &p.coef(l, ti), false, n, &x);
                out.push((0..n).map(|i| o[i * n + i]).sum());
            }
        }
        out
    }

    /// A qubit and a warm leaky cavity from |0, 0>: every run starts slow, so the shared step grows before the first
    /// runs jump into fast motion. Both `<n>` stay within 4 error bars of the exact answer at all 65 times.
    #[test]
    fn warm_cavity() {
        let d = 6;
        let band = |off, vals: Vec<f64>| Loc::Band { off, vals: vals.into_iter().map(C::from).collect() };
        let sq = |s: usize| (0..d).map(|i| ((i + s) as f64).sqrt()).collect();
        let term = |f: Vec<(usize, usize)>, c: u32| Term { f, tape: vec![(0, c)] };
        let p = Prog {
            dims: vec![2, d],
            cap: vec![2, d],
            batch: 1,
            loc: vec![
                band(1, vec![1.0, 0.0]),
                band(-1, vec![0.0, 1.0]),
                band(0, vec![0.0, 1.0]),
                band(1, sq(1)),
                band(-1, sq(0)),
                band(0, (0..d).map(|i| i as f64).collect()),
            ],
            h: vec![term(vec![(0, 0), (1, 4)], 0), term(vec![(0, 1), (1, 3)], 0)],
            l: vec![vec![term(vec![(1, 3)], 1)], vec![term(vec![(1, 4)], 2)]],
            track: vec![vec![term(vec![(0, 2)], 3)], vec![term(vec![(1, 5)], 3)]],
            num: vec![5.0, 1.5f64.sqrt(), 0.5f64.sqrt(), 1.0],
            ..Default::default()
        };
        let t: Vec<f64> = (0..65).map(f64::from).collect();
        let mut v0 = vec![ZERO; 2 * d];
        v0[0] = ONE;
        let out = jump(&Cpu, &Job { p: &p, v0: &v0, r0: 1, t: &t, tol: 1e-4, keep: false }, 2000, 7).unwrap();
        for (i, (m, want)) in out.mean.iter().zip(exact(&p, &t, 0.002)).enumerate() {
            let e = out.sem[i];
            assert!((m - want).norm() <= 4.0 * e, "t {} part {}: {m} against {want} +- {e}", i / 2, i % 2);
        }
    }

    /// A rate of 0, alone and inside a sweep, gives the same answer as no noise at all, with no NaN.
    #[test]
    fn rate_zero() {
        let t: Vec<f64> = (0..6).map(|i| i as f64 * 10.0).collect();
        let go = |p: &Prog| jump(&Cpu, &Job { p, v0: &[ONE, ZERO], r0: 1, t: &t, tol: 1e-2, keep: false }, 2000, 1);
        let none = go(&Prog { l: vec![], ..qubit(1, vec![0.0, 1.0, 0.5]) }).unwrap();
        let alone = go(&qubit(1, vec![0.0, 1.0, 0.5])).unwrap();
        let sweep = go(&qubit(2, vec![0.0, 0.3, 1.0, 1.0, 0.5, 0.5])).unwrap();
        for (i, m) in none.mean.iter().enumerate() {
            assert!((alone.mean[i] - m).norm() < 1e-6 && (sweep.mean[i] - m).norm() < 1e-6, "{i}: {m}");
        }
        assert!(sweep.mean.iter().all(|m| m.is_finite()) && sweep.sem.iter().all(|e| e.is_finite()));
    }

    /// The same seed gives the same bytes with 1 and with 8 threads, on a block big enough for threads. Another seed
    /// gives other bytes.
    #[test]
    fn same_seed_same_bytes() {
        let p = qubit(1, vec![1.0, 1.0, 0.3]);
        let t = [0.0, 1.0, 2.0];
        let go = |threads, seed| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let job = Job { p: &p, v0: &[ZERO, ONE], r0: 1, t: &t, tol: 1e-6, keep: true };
            let out = pool.install(|| jump(&Cpu, &job, 40000, seed)).unwrap(); // past the CPU's 1 << 16 for threads
            format!("{:?}", (out.mean, out.sem, out.v, out.err, out.steps))
        };
        assert_eq!(go(1, 3), go(8, 3));
        assert_ne!(go(1, 3), go(1, 4));
    }
}
