//! Watched runs: each shot draws its own record, what its detectors show, and follows the state that goes with it.
//!
//! A step of `h` is `exp(h B / 2) W exp(h B / 2)` with `B = -iH - sum L†L / 2`, and `W` takes the jumps one by one, each by
//! its exact Kraus map: a current that shows `y` is `sum_n (sqrt(h) L)^n He_n(y / sqrt(h)) / n!`, `n` clicks are `L^n`, and
//! what is not seen adds a column `L^n V` for each `n`. So no chance goes below 0 (Rouchon and Ralph 2015, here in a
//! symmetric form). `y` and `n` are drawn from their exact chances. Only the splitting errs: by `h^2` in every average
//! over the shots, of the state and the record together, and by `h` along one given record.
//!
//! A record that is given is read the same way, with no dice: see `follow`.
use faer::Mat;
use qlay_core::{Cpu, Dev, Err, Job, Loc, Out, Prog, Term, C};
use rayon::prelude::*;

type Op = <Cpu as Dev>::Op;

/// The most terms of one jump's series. A step that needs more is taken in halves.
const TERMS: usize = 24;
/// Steps between two looks at the error: when every number is still, and when one moves.
const LEG: [usize; 2] = [32, 8];
/// Shots looked at each time.
const LOOK: usize = 4;
/// The share of tol that the mean map of the steps aims at. The draws, right to the same order, miss up to 3 times that.
const SHARE: f64 = 0.25;
/// What a step may err by whatever its share of tol: rounding.
const FLOOR: f64 = 16.0 * f64::EPSILON;
/// Up to this many levels `exp(h B)` is one matrix, made once for all shots.
const DENSE: usize = 128;
/// Up to this many levels a state that fills up is carried as its density matrix, while all of them fit in 1 GB.
const WHOLE: usize = 256;
/// The most numbers the states of a run may hold: 4 GB. Entries of a sweep that run at once share it.
const ROOM: usize = 1 << 28;
/// The most states a replay may hold at once: one for each number of clicks so far between two times.
const MANY: f64 = 64.0;
/// The first size of a part that may grow.
const FIRST: usize = 8;
const ZERO: C = C::new(0.0, 0.0);
const ONE: C = C::new(1.0, 0.0);

/// The clicks of one run: (time, watched jump).
pub type Clicks = Vec<(f64, usize)>;

/// What watched runs give: the averages over the shots as every engine does, the record (batch, shots, kind, times - 1),
/// each shot's tracked means (batch, shots, time, track) and its clicks.
#[derive(Default)]
pub struct Seen {
    pub out: Out,
    pub record: Vec<f64>,
    pub runs: Vec<C>,
    pub clicks: Vec<Clicks>,
}

/// `shots` watched runs from `job.v0`. The first jumps of the program are watched: `kind` 0 is a current, 1 is clicks, and
/// `eff` is the share seen. With a `record`, as a run gives it, no dice: the states that it tells of.
pub fn watch(
    job: &Job,
    shots: usize,
    seed: u64,
    kind: &[u8],
    eff: &[f64],
    record: Option<&[f64]>,
) -> Result<Seen, Err> {
    job.check()?;
    let (p, gaps) = (job.p, job.t.len() - 1);
    let bad = kind.iter().any(|&k| k > 1) || eff.iter().any(|e| !(0.0..=1.0).contains(e));
    if shots == 0 || bad || kind.len() != eff.len() || kind.len() > p.l.len() {
        return Err(Err::Fail(
            "watch needs at least 1 shot, and for each watched jump a kind 0 or 1 and a share".into(),
        ));
    }
    let (room, per) = (ROOM / p.batch.min(16), p.dims.iter().product::<usize>() * job.r0);
    if (per + job.t.len() * (kind.len() + 2 * p.track.len())).saturating_mul(shots) > room {
        return Err(Err::Fail(format!("{shots} watched runs need more than 4 GB: ask for fewer shots or times")));
    }
    let size = shots * kind.len() * gaps;
    if record.is_some_and(|y| y.len() != p.batch * size || y.iter().any(|y| !y.is_finite())) {
        return Err(Err::Fail("a record is a finite number for each shot, watched jump and time step".into()));
    }
    // on a worker of the pool, so that the work it shares out does not wait for a thread to wake
    rayon::scope(|_| {
        let one = |b| match record {
            Some(y) => told(job, b, kind, eff, &y[b * size..][..size], shots),
            None => entry(job, b, shots, seed, kind, eff),
        };
        let outs: Vec<_> = (0..p.batch).into_par_iter().map(one).collect();
        let mut all = Seen::default();
        for o in outs.into_iter().collect::<Result<Vec<_>, Err>>()? {
            all.out.dims.extend(o.out.dims);
            all.out.r.extend(o.out.r);
            all.out.v.extend(o.out.v);
            all.out.mean.extend(o.out.mean);
            all.out.sem.extend(o.out.sem);
            all.out.err.extend(o.out.err);
            all.out.steps += o.out.steps;
            all.record.extend(o.record);
            all.runs.extend(o.runs);
            all.clicks.extend(o.clicks);
        }
        Ok(all)
    })
}

/// One sweep entry: its program at any sizes, the sizes its parts begin at, and its start there. A part that may grow
/// starts small.
#[allow(clippy::type_complexity)]
fn begin<'a>(job: &'a Job, b: usize) -> Result<(impl Fn(&[usize]) -> Prog + 'a, Vec<usize>, Block), Err> {
    let (p, r0) = (job.p, job.r0);
    let num: Vec<f64> = p.num.iter().skip(b).step_by(p.batch).copied().collect();
    let dims: Vec<usize> = p.dims.iter().zip(&p.cap).map(|(&d, &cap)| d.max(cap.min(FIRST))).collect();
    let per = p.dims.iter().product::<usize>() * r0;
    let v0 = &job.v0[if job.v0.len() == per { 0 } else { b * per }..][..per];
    let mut one = Block { x: v0.to_vec(), n: per / r0, g: 1, c: r0, whole: false };
    one.grow(&p.dims, &dims);
    one.unit()?;
    Ok((move |dims: &[usize]| Prog { dims: dims.to_vec(), batch: 1, num: num.clone(), ..p.clone() }, dims, one))
}

/// One entry of a sweep, as if alone. All its shots share their steps, which depend on the states of a few of them in
/// turn, never on the number of threads.
fn entry(job: &Job, b: usize, shots: usize, seed: u64, kind: &[u8], eff: &[f64]) -> Result<Seen, Err> {
    let (p0, t, r0, rows) = (job.p, job.t, job.r0, kind.len());
    let room = ROOM / p0.batch.min(16);
    let (prog, mut dims, one) = begin(job, b)?;
    let make = |dims: &[usize]| Sys::new(prog(dims), &p0.dims, kind, eff, job);
    let mut s = make(&dims);
    let most: usize = p0.cap.iter().product();
    let g = (Cpu.cols(most) / if s.mixes() { most } else { r0 }).clamp(4, 64);
    let group = |j: usize| {
        let g = g.min(shots - j);
        let x = one.x.chunks(one.c).flat_map(|row| row.repeat(g)).collect();
        let dice = (j..j + g).map(|j| Dice { key: [seed, j as u64], n: 0 }).collect();
        Group { b: Block { x, g, ..one }, log: Log { dice, y: vec![0.0; g * rows], hits: vec![vec![]; g] } }
    };
    let mut groups: Vec<Group> = (0..shots).step_by(g).map(group).collect();

    let (mut now, mut pace, mut since, mut looks) =
        (t[0], Pace { h: f64::INFINITY, grow: 1.0, miss: 0.0 }, usize::MAX, 0);
    let (mut out, mut made, mut err) = (Out::default(), vec![], 0.0);
    let (mut record, mut runs, mut rare) = (vec![vec![]; t.len() - 1], vec![], vec![]);
    let every = LEG[usize::from(s.moving)];
    for (i, &ti) in t.iter().enumerate() {
        while now < ti {
            qlay_core::go()?;
            let stop = s.stop(now, ti);
            let edge = s.p.marks.iter().any(|&m| same(m, now));
            if since >= every || edge {
                if edge {
                    pace.h = f64::INFINITY; // a number may leap here, as a switch does: begin anew
                }
                pace = s.look(&groups, looks, now, stop, every, pace)?;
                (since, looks) = (0, looks + 1);
            }
            let mut beats = vec![];
            while now < stop && since < every {
                let h = s.beat(now, stop, pace.h)?;
                beats.push((now, h));
                err += pace.miss * h.powi(3) / SHARE;
                now = if h >= stop - now { stop } else { now + h };
                since += 1;
            }
            out.steps += beats.len() * shots;
            loop {
                let held: usize = groups.iter().map(|gr| gr.b.x.len()).sum();
                if held > room {
                    let m = format!("{shots} watched runs of {} levels need more than 4 GB: ask for fewer shots", s.n);
                    return Err(Err::Fail(m));
                }
                let leg = s.leg(&beats, s.n <= DENSE && (!s.moving || held >= s.n * s.n), &[], &mut made)?;
                let kept = if s.top.iter().any(|k| dims[k.0] < p0.cap[k.0]) { groups.clone() } else { vec![] };
                // the first error in order, not the first in time: the same on any thread count
                let done: Vec<_> = groups.par_iter_mut().map(|gr| s.walk(&leg, gr, shots)).collect();
                match done.into_iter().collect::<Result<(), Err>>() {
                    Err(Err::Full { part, .. }) if dims[part] < p0.cap[part] => {
                        let old = dims.clone();
                        dims[part] = (dims[part] * 3 / 2).min(p0.cap[part]);
                        (s, groups, made) = (make(&dims), kept, vec![]);
                        groups.par_iter_mut().for_each(|gr| gr.b.grow(&old, &dims));
                    }
                    done => break done?,
                }
            }
        }
        if i > 0 {
            let dt = ti - t[i - 1];
            for gr in &mut groups {
                let y = gr.log.y.iter().enumerate().map(|(k, y)| if kind[k % rows] == 0 { y / dt } else { *y });
                record[i - 1].extend(y);
                gr.log.y.fill(0.0);
            }
        }
        let seen: Vec<Vec<C>> = groups.par_iter().map(|gr| s.means(&gr.b, ti)).collect();
        runs.push(seen.concat()); // (shots, track)
        rare.push(i > 0 && kind.contains(&1) && groups.iter().all(|gr| gr.log.hits.iter().all(Vec::is_empty)));
    }
    let record = (0..shots * rows).flat_map(|j| record.iter().map(move |y| y[j])).collect();
    let (blocks, hits): (Vec<Block>, Vec<_>) = groups.into_iter().map(|gr| (gr.b, gr.log.hits)).unzip();
    let mut clicks = hits.concat();
    // two counters that share a step
    clicks.iter_mut().for_each(|c| c.sort_by(|a, b| a.0.total_cmp(&b.0)));
    let (v, r) = mixture(&blocks, s.n, shots)?;
    (out.v, out.r, out.dims, out.err) = (vec![vec![v]], vec![vec![r]], vec![vec![dims]], vec![err]);
    Ok(Seen { runs: tally(&mut out, &runs, shots, &rare), out, record, clicks })
}

/// One entry of a sweep whose `record` is given, (shots, kind, times - 1). Each run goes alone, in steps of its own.
fn told(job: &Job, b: usize, kind: &[u8], eff: &[f64], record: &[f64], shots: usize) -> Result<Seen, Err> {
    let (p0, size) = (job.p, record.len() / shots);
    let (prog, small, first) = begin(job, b)?;
    let mut dims = small.clone();
    let all = 'sizes: loop {
        let (s, mut one, mut all) = (Sys::new(prog(&dims), &p0.dims, kind, eff, job), first.clone(), vec![]);
        one.grow(&small, &dims);
        let run = |j: usize| s.follow(job.t, &one, &record[j * size..][..size], kind, eff, j);
        for from in (0..shots).step_by(64) {
            // the first error in order, not the first in time: the same on any thread count
            let done: Vec<_> = (from..shots.min(from + 64)).into_par_iter().map(run).collect();
            match done.into_iter().collect::<Result<Vec<Told>, Err>>() {
                Err(Err::Full { part, .. }) if dims[part] < p0.cap[part] => {
                    dims[part] = (dims[part] * 3 / 2).min(p0.cap[part]);
                    continue 'sizes;
                }
                more => all.extend(more?),
            }
            if all.iter().map(|a| a.b.x.len()).sum::<usize>() > ROOM / p0.batch.min(16) {
                let m = format!("{shots} watched runs of {} levels need more than 4 GB: give fewer of them", s.n);
                return Err(Err::Fail(m));
            }
        }
        break all;
    };
    let mut out = Out { steps: all.iter().map(|a| a.steps).sum(), ..Default::default() };
    let err = all.iter().map(|a| a.err).fold(0.0, f64::max);
    let runs: Vec<Vec<C>> = (0..job.t.len()).map(|i| all.iter().flat_map(|a| &a.means[i]).copied().collect()).collect();
    let blocks: Vec<Block> = all.into_iter().map(|a| a.b).collect();
    let (v, r) = mixture(&blocks, dims.iter().product(), shots)?;
    (out.v, out.r, out.dims, out.err) = (vec![vec![v]], vec![vec![r]], vec![vec![dims]], vec![err]);
    let runs = tally(&mut out, &runs, shots, &vec![false; job.t.len()]);
    Ok(Seen { out, record: vec![], runs, clicks: vec![] })
}

/// Puts into `out` the mean over the shots and its error bar, from `runs`, (shots, track) at each time, and gives those as
/// (shots, time, track). While clicks are `rare`, as none has come yet, a bar is at least what one unseen click could
/// move: the farthest any shot was at any time, over the shots.
fn tally(out: &mut Out, runs: &[Vec<C>], shots: usize, rare: &[bool]) -> Vec<C> {
    let (k, count) = (runs[0].len() / shots, shots as f64);
    let mut far = vec![0.0; k];
    for m in runs {
        for (q, far) in far.iter_mut().enumerate() {
            let one = || m.iter().skip(q).step_by(k);
            let mean = m[q] + one().map(|o| o - m[q]).sum::<C>() / count; // runs that are equal have a bar of 0
            *far = one().map(|o| (o - mean).norm()).fold(*far, f64::max);
            out.mean.push(mean);
            out.sem.push((one().map(|o| (o - mean).norm_sqr()).sum::<f64>() / (count - 1.0) / count).sqrt());
        }
    }
    for (i, e) in out.sem.iter_mut().enumerate().filter(|(i, e)| rare[i / k] && !e.is_nan()) {
        *e = e.max(far[i % k] / count);
    }
    (0..shots).flat_map(|j| runs.iter().flat_map(move |m| &m[j * k..][..k])).copied().collect()
}

/// The mean state over all shots as one `V`, and its columns.
fn mixture(blocks: &[Block], n: usize, shots: usize) -> Result<(Vec<C>, usize), Err> {
    let cols: usize = blocks.iter().map(|b| b.g * b.c).sum();
    if !blocks.iter().any(|b| b.whole) && n > WHOLE.min(cols) {
        let x = (0..n).flat_map(|i| blocks.iter().flat_map(move |b| &b.x[i * b.g * b.c..][..b.g * b.c]));
        return Ok((x.map(|x| x / (shots as f64).sqrt()).collect(), cols));
    }
    let mut rho = vec![ZERO; n * n];
    for b in blocks {
        let r = b.g * b.c;
        for (i, x) in b.x.chunks(r).enumerate() {
            for (k, rho) in rho[i * n..][..n].iter_mut().enumerate() {
                *rho += match b.whole {
                    true => (0..b.g).map(|j| x[j * n + k]).sum::<C>(),
                    false => x.iter().zip(&b.x[k * r..][..r]).map(|(x, y)| x * y.conj()).sum(),
                } / shots as f64;
            }
        }
    }
    let (e, u) = eigh(&rho, n)?;
    let keep: Vec<usize> = (0..n).rev().filter(|&j| e[j] > 1e-13).collect();
    let v = (0..n).flat_map(|i| keep.iter().map(move |&j| (i, j))).map(|(i, j)| u[(i, j)] * e[j].sqrt()).collect();
    Ok((v, keep.len()))
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Current,
    Clicks,
    Unseen,
}

/// A share of jump `l`, seen in line `row` of the record or not at all.
struct Chan {
    l: usize,
    kind: Kind,
    share: f64,
    row: usize,
}

/// `g` states side by side, each `c` columns wide: its `V`, or when `whole` its density matrix.
#[derive(Clone)]
struct Block {
    x: Vec<C>,
    n: usize,
    g: usize,
    c: usize,
    whole: bool,
}

#[derive(Clone)]
struct Group {
    b: Block,
    log: Log,
}

/// What each state's detectors show.
#[derive(Clone)]
struct Log {
    dice: Vec<Dice>,
    /// since the last output time, (state, row)
    y: Vec<f64>,
    hits: Vec<Clicks>,
}

/// A run that its record tells: its last state, its tracked means at each time, and what it may be off by.
struct Told {
    b: Block,
    means: Vec<Vec<C>>,
    err: f64,
    steps: usize,
}

/// The step, how much longer the next may be, and what a step misses by over its cube.
struct Pace {
    h: f64,
    grow: f64,
    miss: f64,
}

/// Every number of H, times -i, and of each L, at one time.
struct Nums {
    h: Vec<C>,
    l: Vec<Vec<C>>,
    /// for each L a current that is known: `sqrt(eff)` times it, and `eff`. Empty without.
    told: Vec<(f64, f64)>,
}

/// `exp(h B)`: one matrix, or the numbers for its series.
enum Move {
    Dense(Vec<C>),
    Series(Nums, f64),
}

/// The moves and jumps of some steps: a first move, then for each step its numbers, length and end, and the move after.
struct Leg {
    first: Move,
    beats: Vec<(Nums, f64, f64, Move)>,
}

impl Block {
    /// One of its states.
    fn one(&self, j: usize) -> Block {
        let x = self.x.chunks(self.g * self.c).flat_map(|row| &row[j * self.c..][..self.c]).copied().collect();
        Block { x, g: 1, ..*self }
    }

    /// Each state as its density matrix.
    fn rho(&self) -> Block {
        let (n, g, c) = (self.n, self.g, self.c);
        let row = |i: usize, j: usize| &self.x[(i * g + j) * c..][..c];
        let dot =
            |(i, jk): (usize, usize)| row(i, jk / n).iter().zip(row(jk % n, jk / n)).map(|(a, b)| a * b.conj()).sum();
        let x = (0..n * n * g).map(|q| dot((q / (n * g), q % (n * g)))).collect();
        Block { x, n, g, c: n, whole: true }
    }

    /// The same states with parts of sizes `old` padded to sizes `new`.
    fn grow(&mut self, old: &[usize], new: &[usize]) {
        let n = new.iter().product::<usize>();
        let pad = |b: &Block, x: &[C], c: usize| {
            let mut y = vec![ZERO; n * b.g * c];
            for (i, row) in x.chunks(b.g * c).enumerate() {
                y[at(i, old, new) * b.g * c..][..b.g * c].copy_from_slice(row);
            }
            y
        };
        self.x = pad(self, &self.x, self.c);
        if self.whole {
            let (g, m) = (self.g, self.n);
            // (new, g, old) turned into (old, g, new)
            let turned: Vec<C> =
                (0..m * g * n).map(|q| self.x[(q % n * g + q / n % g) * m + q / (n * g)].conj()).collect();
            self.x = pad(self, &turned, n);
            self.c = n;
        }
        self.n = n;
    }

    /// The total chance in each state.
    fn weigh(&self) -> Vec<f64> {
        match self.whole {
            true => trace(&self.x, self.n, self.g).iter().map(|w| w.re).collect(),
            false => dots(&self.x, &self.x, self),
        }
    }

    /// Rescales a single state to total chance 1, and gives the log of what it was.
    fn scale(&mut self) -> Result<f64, Err> {
        let w = self.weigh()[0];
        self.unit()?;
        Ok(w.ln())
    }

    /// Rescales each state to total chance 1.
    fn unit(&mut self) -> Result<(), Err> {
        let w = self.weigh();
        if w.iter().any(|w| !(w.is_finite() && *w > 0.0)) {
            return Err(Err::Fail(
                "a watched state is no longer finite: a number in H or the noise may be infinite".into(),
            ));
        }
        let f: Vec<f64> = w.iter().map(|w| 1.0 / if self.whole { *w } else { w.sqrt() }).collect();
        for row in self.x.chunks_mut(self.g * self.c) {
            row.chunks_mut(self.c).zip(&f).for_each(|(x, f)| x.iter_mut().for_each(|x| *x *= f));
        }
        Ok(())
    }

    /// The mirror of each density matrix.
    fn flip(&self, x: &[C]) -> Vec<C> {
        let (n, r) = (self.n, self.n * self.g);
        (0..n * r).map(|q| (q / r, q % r)).map(|(i, jk)| x[jk % n * r + jk / n * n + i].conj()).collect()
    }

    /// `sum_n f[state][n] w[n]`, state by state.
    fn blend(&self, w: &[Vec<C>], f: &[f64]) -> Vec<C> {
        let (r, mut y) = (self.g * self.c, vec![ZERO; self.x.len()]);
        for (k, w) in w.iter().enumerate() {
            for (y, w) in y.chunks_mut(r).zip(w.chunks(r)) {
                for (j, (y, x)) in y.chunks_mut(self.c).zip(w.chunks(self.c)).enumerate() {
                    let f = f[j * (f.len() / self.g) + k];
                    y.iter_mut().zip(x).for_each(|(y, x)| *y += x * f);
                }
            }
        }
        y
    }

    /// The distance, from 0 to 1, between two single states of one form.
    fn apart(&self, two: &Block) -> Result<f64, Err> {
        let (one, n, c) = (self, self.n, self.c);
        let (d, m) = if one.whole {
            (one.x.iter().zip(&two.x).map(|(a, b)| a - b).collect::<Vec<C>>(), n)
        } else {
            // the trace norm of `X S X†`, with `X` the columns of both and `S` their signs, is that of `R S R†` with `X = Q R`
            let x = Mat::from_fn(n, c + two.c, |i, j| if j < c { one.x[i * c + j] } else { two.x[i * two.c + j - c] });
            let r = x.qr().thin_R().to_owned();
            let rs = Mat::from_fn(r.nrows(), r.ncols(), |i, j| if j < c { r[(i, j)] } else { -r[(i, j)] });
            let (d, m) = (&rs * r.adjoint(), r.nrows());
            ((0..m * m).map(|q| d[(q / m, q % m)]).collect(), m)
        };
        Ok(eigh(&d, m)?.0.iter().map(|e| e.abs()).sum::<f64>() / 2.0)
    }

    /// The fewest columns that keep all but `cut` of each `V`, as many for all states.
    fn thin(&mut self, cut: f64) -> Result<(), Err> {
        let (n, c, wide) = (self.n, self.c, self.c > self.n);
        #[allow(clippy::type_complexity)]
        let of = |j: usize| -> Result<(Vec<f64>, Mat<C>, Vec<C>), Err> {
            let one = self.one(j);
            let (e, u) = if wide { eigh(&one.rho().x, n)? } else { eigh(&Cpu.gram(&one.x, &one.x, n, c), c)? };
            Ok((e, u, one.x))
        };
        let all = (0..self.g).map(of).collect::<Result<Vec<_>, Err>>()?;
        let side = n.min(c);
        // the eigenvalues rise, so drop from the front
        let off = |e: &[f64]| {
            let mut sum = 0.0;
            e.iter().take_while(|e| (sum += e.max(0.0), sum <= cut).1).count()
        };
        let k = side - all.iter().map(|(e, ..)| off(e)).min().unwrap_or(0).min(side - 1);
        let parts = all.into_iter().map(|(e, u, x)| {
            let w = (0..side * k).map(|q| (q / k, side - 1 - q % k));
            match wide {
                true => w.map(|(i, j)| u[(i, j)] * e[j].max(0.0).sqrt()).collect::<Vec<C>>(),
                false => Cpu.comb(&x, c, &w.map(|(i, j)| u[(i, j)]).collect::<Vec<C>>(), k),
            }
        });
        let parts: Vec<Vec<C>> = parts.collect();
        self.x = (0..n).flat_map(|i| parts.iter().flat_map(move |x| &x[i * k..][..k])).copied().collect();
        self.c = k;
        Ok(())
    }
}

/// One sweep entry at its cap, its operators made ready, and what the detectors do.
struct Sys {
    p: Prog,
    n: usize,
    h: Op,
    l: Vec<Op>,
    track: Vec<Op>,
    chans: Vec<Chan>,
    rows: usize,
    /// a number in H or the noise moves with time
    moving: bool,
    /// some jumps do not commute, so each step takes them there and back
    back: bool,
    /// for each part that may grow, the rows of its top levels
    top: Vec<(usize, Vec<usize>)>,
    batch: usize,
    tol: f64,
    span: f64,
    /// `lin[n][m][k]`: how much of the Hermite function `n + m - 2k` is in the product of `n` and `m`
    lin: Vec<Vec<Vec<f64>>>,
}

impl Sys {
    fn new(p: Prog, dims: &[usize], kind: &[u8], eff: &[f64], job: &Job) -> Sys {
        let op = |l: &Vec<Term>| Cpu.op(&p, &p.dims, l);
        let (kinds, seen) = ([Kind::Current, Kind::Clicks], kind.iter().zip(eff).enumerate());
        let mut chans: Vec<Chan> =
            seen.map(|(l, (&k, &share))| Chan { l, kind: kinds[k as usize], share, row: l }).collect();
        let lost = (0..p.l.len()).map(|l| (l, 1.0 - eff.get(l).copied().unwrap_or(0.0)));
        chans.extend(lost.filter(|l| l.1 > 0.0).map(|(l, share)| Chan { l, kind: Kind::Unseen, share, row: 0 }));
        let f: Vec<f64> = (0..=2 * TERMS).scan(1.0, |f, n| (*f *= n.max(1) as f64, Some(*f)).1).collect();
        let lin = |n: usize, m: usize| {
            let one = |k: usize| (f[n] * f[m] * f[n + m - 2 * k]).sqrt() / (f[k] * f[n - k] * f[m - k]);
            (0..=m).map(one).collect()
        };
        let mut s = Sys {
            n: p.dims.iter().product(),
            h: op(&p.h),
            l: p.l.iter().map(op).collect(),
            track: p.track.iter().map(op).collect(),
            rows: kind.len(),
            moving: p.h.iter().chain(p.l.iter().flatten()).any(moves),
            back: false,
            top: tops(&p, dims),
            batch: job.p.batch,
            tol: job.tol,
            span: job.t[job.t.len() - 1] - job.t[0],
            lin: (0..=TERMS).map(|n| (0..=n).map(|m| lin(n, m)).collect()).collect(),
            chans,
            p,
        };
        s.back = s.clash(job.t[0] + 0.4142 * s.span);
        s
    }

    /// Whether the maps of some two jumps do not commute, tried on one uneven vector. Where neither shows a current, the
    /// two may differ by a phase, as `a` and `z` of a qubit do.
    fn clash(&self, t: f64) -> bool {
        let ls: Vec<usize> = (0..self.l.len()).filter(|&l| self.chans.iter().any(|c| c.l == l)).collect();
        if ls.len() > 1 && ls.iter().any(|&l| self.p.l[l].len() > 1 && self.p.l[l].iter().any(moves)) {
            return true;
        }
        let x: Vec<C> =
            (0..self.n).map(|i| C::new((i as f64 * 0.618).fract() + 0.1, (i as f64 * 0.414).fract())).collect();
        let c = self.nums(t);
        let on = |l: usize, x: &Vec<C>| self.raise(l, &c, 1.0, 0.0, 1, x);
        let apart = |&(i, j): &(usize, usize)| {
            let (u, v) = (on(i, &on(j, &x)), on(j, &on(i, &x)));
            let dot = |u: &Vec<C>, v: &Vec<C>| Cpu.dots(u, v, self.n, 1)[0];
            let (uu, vv, uv) = (dot(&u, &u).re, dot(&v, &v).re, dot(&u, &v));
            let shows = self.chans.iter().any(|c| c.kind == Kind::Current && (c.l == i || c.l == j));
            // |u - v|^2, or the least of it over a phase
            uu + vv - 2.0 * if shows { uv.re } else { uv.norm() } > 1e-12 * (uu + vv)
        };
        ls.iter().flat_map(|&i| ls.iter().map(move |&j| (i, j))).filter(|(i, j)| i < j).any(|ij| apart(&ij))
    }

    fn nums(&self, t: f64) -> Nums {
        let h = self.p.coef(&self.p.h, t).iter().map(|c| c * -C::i()).collect();
        Nums { h, l: self.p.l.iter().map(|l| self.p.coef(l, t)).collect(), told: vec![] }
    }

    /// `(s L + k) x` for `r` columns.
    fn raise(&self, l: usize, c: &Nums, s: f64, k: f64, r: usize, x: &Vec<C>) -> Vec<C> {
        let mut y = vec![ZERO; x.len()];
        Cpu.on(&self.l[l], &c.l[l], false, r, x, &mut y);
        y.iter_mut().zip(x).for_each(|(y, x)| *y = *y * s + x * k);
        y
    }

    /// `B x`. A current `I` that is known adds `I sqrt(eff) L - eff L^2 / 2` to `B`: `exp` of that is its exact map.
    /// ponytail: 1 + 2 passes a jump; one merged operator, as jump's, once core offers it
    fn pull(&self, c: &Nums, r: usize, x: &Vec<C>) -> Vec<C> {
        let mut y = vec![ZERO; x.len()];
        for (k, (l, cl)) in self.l.iter().zip(&c.l).enumerate() {
            let mut z = vec![ZERO; x.len()];
            Cpu.on(l, cl, false, r, x, &mut z);
            Cpu.on(l, cl, true, r, &z, &mut y);
            if let Some(&(i, eff)) = c.told.get(k).filter(|t| t.1 > 0.0) {
                Cpu.on(l, &cl.iter().map(|c| c * eff).collect::<Vec<_>>(), false, r, &z, &mut y);
                y.iter_mut().zip(&z).for_each(|(y, z)| *y -= 2.0 * i * z);
            }
        }
        y.iter_mut().for_each(|y| *y *= -0.5);
        Cpu.on(&self.h, &c.h, false, r, x, &mut y);
        y
    }

    /// `exp(h B) x` by its series, in halves when that would be long.
    fn expo(&self, c: &Nums, h: f64, r: usize, x: &Vec<C>) -> Result<Vec<C>, Err> {
        let size = |x: &Vec<C>| x.iter().map(|x| x.norm_sqr()).sum::<f64>();
        let (full, mut y, mut k) = (size(x), x.clone(), x.clone());
        for m in 1..40 {
            k = self.pull(c, r, &k);
            k.iter_mut().for_each(|k| *k *= h / m as f64);
            let w = size(&k);
            if !w.is_finite() {
                return Err(Err::Fail("a number in H or the noise is too large, or not finite".into()));
            }
            if m == 1 && w > 4.0 * full {
                break;
            }
            y.iter_mut().zip(&k).for_each(|(y, k)| *y += k);
            if w <= 1e-26 * full {
                return Ok(y);
            }
        }
        self.expo(c, h / 2.0, r, &self.expo(c, h / 2.0, r, x)?)
    }

    /// `exp(h B)` as a matrix: of a short step, then squared.
    fn dense(&self, c: &Nums, h: f64) -> Result<Vec<C>, Err> {
        let (n, one) = (self.n, unit(self.n));
        let b = self.pull(c, n, &one).iter().map(|b| b.norm_sqr()).sum::<f64>().sqrt();
        let k = (h * b).log2().ceil().clamp(0.0, 60.0) as i32;
        let mut u = self.expo(c, h / 2f64.powi(k), n, &one)?;
        for _ in 0..k {
            let mut y = vec![ZERO; n * n];
            Cpu.mul(&u, n, n, &u, &mut y);
            u = y;
        }
        Ok(u)
    }

    fn go(&self, a: &Move, b: &mut Block) -> Result<(), Err> {
        let r = b.g * b.c;
        let one = |x: &Vec<C>| match a {
            Move::Series(c, h) => self.expo(c, *h, r, x),
            Move::Dense(u) => {
                let mut y = vec![ZERO; x.len()];
                Cpu.mul(u, self.n, r, x, &mut y);
                Ok(y)
            }
        };
        b.x = one(&b.x)?;
        if b.whole {
            b.x = one(&b.flip(&b.x))?;
        }
        Ok(())
    }

    /// The steps `beats` made ready. The half moves of two steps in a row join into one. `made` keeps the last few
    /// matrices of a system that stays the same. `told` are the currents that are known.
    fn leg(
        &self,
        beats: &[(f64, f64)],
        dense: bool,
        told: &[(f64, f64)],
        made: &mut Vec<(f64, Vec<C>)>,
    ) -> Result<Leg, Err> {
        let nums = |t: f64| Nums { told: told.to_vec(), ..self.nums(t) };
        let &(t0, h0) = beats.first().expect("a step");
        let mut spans = vec![(t0, h0 / 2.0)];
        for (i, (t, h)) in beats.iter().enumerate() {
            spans.push((t + h / 2.0, (h + beats.get(i + 1).map_or(0.0, |b| b.1)) / 2.0));
        }
        let mut moves: Vec<Move> = if dense && self.moving {
            let one = |&(t, h): &(f64, f64)| self.dense(&nums(t + h / 2.0), h).map(Move::Dense);
            spans.par_iter().map(one).collect::<Vec<_>>().into_iter().collect::<Result<_, Err>>()?
        } else if dense {
            let mut out = vec![];
            for (t, h) in spans {
                // even steps differ by rounding
                let i = match made.iter().position(|m| (m.0 - h).abs() <= 1e-9 * h) {
                    Some(i) => i,
                    None => {
                        made.truncate(7);
                        made.insert(0, (h, self.dense(&nums(t), h)?));
                        0
                    }
                };
                out.push(Move::Dense(made[i].1.clone()));
            }
            out
        } else {
            spans.iter().map(|&(t, h)| Move::Series(nums(t + h / 2.0), h)).collect()
        };
        let rest = moves.split_off(1);
        let beats = beats.iter().zip(rest).map(|(&(t, h), a)| (self.nums(t + h / 2.0), h, t + h, a)).collect();
        Ok(Leg { first: moves.remove(0), beats })
    }

    /// The end of the steps from `now`: the next mark, as no step crosses one, or `end`.
    fn stop(&self, now: f64, end: f64) -> f64 {
        let next = self.p.marks.iter().copied().find(|&m| m > now && !same(m, now));
        next.filter(|&m| m < end && !same(m, end)).unwrap_or(end)
    }

    /// A step from `now` of at most `h` that ends at `stop` after a whole number of them, and sees every number move.
    fn beat(&self, now: f64, stop: f64, h: f64) -> Result<f64, Err> {
        let mut h = (stop - now) / ((stop - now) / h).ceil().max(1.0);
        if self.moving {
            h = self.p.clear(now, h, self.tol);
        }
        qlay_core::passes(now, h, stop)?;
        Ok(h)
    }

    fn mixes(&self) -> bool {
        self.chans.iter().any(|c| c.kind == Kind::Unseen)
    }

    fn walk(&self, leg: &Leg, gr: &mut Group, shots: usize) -> Result<(), Err> {
        let whole =
            self.mixes() && self.n <= WHOLE && shots.saturating_mul(self.n * self.n) <= ROOM / self.batch.min(16) / 4;
        self.go(&leg.first, &mut gr.b)?;
        for (c, h, end, a) in &leg.beats {
            if whole && !gr.b.whole && 8 * gr.b.c > self.n {
                gr.b = gr.b.rho();
            }
            self.kraus(c, *h, &mut gr.b, Some((&mut gr.log, end - h)))?;
            self.go(a, &mut gr.b)?;
            gr.b.unit()?;
            self.full(&gr.b, *end)?;
        }
        Ok(())
    }

    /// Full when a part that may grow holds more than tol of a state in its top levels, as a distance: the square
    /// root of a chance. run.py then starts again with it twice as big.
    fn full(&self, b: &Block, t: f64) -> Result<(), Err> {
        for (part, rows) in &self.top {
            let held = |j: usize| -> f64 {
                let row = |i: usize| &b.x[(i * b.g + j) * b.c..][..b.c];
                match b.whole {
                    true => rows.iter().map(|&i| row(i)[i].re).sum(),
                    false => rows.iter().flat_map(|&i| row(i)).map(|x| x.norm_sqr()).sum(),
                }
            };
            if (0..b.g).any(|j| held(j) > self.tol * self.tol) {
                return Err(Err::Full { part: *part, t });
            }
        }
        Ok(())
    }

    /// What a step may leave out of a state: a hundredth of what it may err by.
    fn eps(&self, h: f64) -> f64 {
        (0.01 * SHARE * self.tol * h / self.span).max(1e-16)
    }

    /// The jumps of a step `h` in turn, each with where in the step its part begins, and how long that is.
    fn turns(&self, h: f64) -> impl Iterator<Item = (&Chan, f64, f64)> {
        let (m, back) = (self.chans.len(), self.back);
        let there = (0..m).map(move |i| (i, 0.0, if back && i + 1 < m { h / 2.0 } else { h }));
        let again = (0..if back { m - 1 } else { 0 }).rev().map(move |i| (i, h / 2.0, h / 2.0));
        there.chain(again).map(|(i, from, h)| (&self.chans[i], from, h))
    }

    /// Every jump over a step `h`, at the numbers `c`. With a log, and the time the step begins, the watched ones are
    /// seen. Without, the map is the mean over every record.
    fn kraus(&self, c: &Nums, h: f64, b: &mut Block, mut seen: Option<(&mut Log, f64)>) -> Result<(), Err> {
        let mut due = vec![-h / 2.0; self.l.len()];
        for (ch, from, h) in self.turns(h) {
            match &mut seen {
                Some((log, t)) if ch.kind != Kind::Unseen => self.seen(ch, c, (*t + from, h), b, log, &mut due)?,
                // `L + k` for `L` is the mean with each record weighed by `exp(k y)`, so it errs where the record does
                _ => self.unseen(ch, c, h, if ch.kind == Kind::Current { self.span.sqrt().recip() } else { 0.0 }, b)?,
            }
            if seen.is_none() || ch.kind == Kind::Unseen {
                due[ch.l] += h * ch.share;
            }
        }
        Ok(())
    }

    /// `x, s L x, (s L)^2 x / sqrt(2)...` with `s = sqrt(h share)`, until the next weighs nothing in every state: each with
    /// what `dots` needs on its left. None when the step is too long for it.
    #[allow(clippy::type_complexity)]
    fn series(&self, ch: &Chan, c: &Nums, h: f64, k: f64, b: &Block) -> Result<Option<[Vec<Vec<C>>; 2]>, Err> {
        let (s, k, r) = ((h * ch.share).sqrt(), k * h.sqrt(), b.g * b.c);
        let (mut w, mut left) = (vec![b.x.clone()], if b.whole { vec![unit(b.n)] } else { vec![] });
        for n in 1..=TERMS {
            let next = |x: &Vec<C>, r: usize| -> Vec<C> {
                let f = (n as f64).sqrt().recip();
                self.raise(ch.l, c, s * f, k * f, r, x)
            };
            let x = next(&w[n - 1], r);
            if b.whole {
                left.push(next(&left[n - 1], b.n));
            }
            let big = dots(if b.whole { &left[n] } else { &x }, &x, b).into_iter().fold(0.0, f64::max);
            if !big.is_finite() {
                return Err(Err::Fail("a number in the noise is too large, or not finite".into()));
            }
            if big <= self.eps(h) {
                return Ok(Some([w, left]));
            }
            if n == 1 && big > 0.5 {
                break;
            }
            w.push(x);
        }
        Ok(None)
    }

    /// A watched jump over `h` from `t`: draws what each state's detector shows, logs it, and gives the states after it. A
    /// click may come anywhere in `h`, so its time is drawn evenly.
    ///
    /// The chance of a draw counts the rest of the step too, which weighs the states by `1 - sum due L†L`. Without that
    /// the averages err by `h`, not `h^2`.
    fn seen(
        &self,
        ch: &Chan,
        c: &Nums,
        (t, h): (f64, f64),
        b: &mut Block,
        log: &mut Log,
        due: &mut [f64],
    ) -> Result<(), Err> {
        let Some([w, left]) = self.series(ch, c, h, 0.0, b)? else {
            self.seen(ch, c, (t, h / 2.0), b, log, due)?;
            return self.seen(ch, c, (t + h / 2.0, h / 2.0), b, log, due);
        };
        due[ch.l] += h * ch.share;
        let (m, left) = (w.len(), if b.whole { &left } else { &w });
        let mut gram = vec![0.0; b.g * m * m];
        for (i, k) in (0..m).flat_map(|i| (0..=i).map(move |k| (i, k))) {
            if i == k || ch.kind == Kind::Current {
                dots(&left[k], &w[i], b).iter().enumerate().for_each(|(j, d)| gram[(j * m + i) * m + k] = *d);
            }
        }
        for (l, due) in due.iter().enumerate().filter(|d| d.1.abs() > 1e-9 * h) {
            let on = |x: &Vec<C>| self.raise(l, c, 1.0, 0.0, x.len() / b.n, x);
            let w: Vec<_> = w.iter().take(3).map(on).collect();
            let left: Vec<_> = if b.whole { left.iter().take(3).map(on).collect() } else { vec![] };
            let left = if b.whole { &left } else { &w };
            for (i, k) in (0..w.len()).flat_map(|i| (0..=i).map(move |k| (i, k))) {
                dots(&left[k], &w[i], b).iter().enumerate().for_each(|(j, d)| gram[(j * m + i) * m + k] -= due * d);
            }
        }
        // how much of each term each state takes
        let mut f = vec![0.0; b.g * m];
        for (j, (f, dice)) in f.chunks_mut(m).zip(&mut log.dice).enumerate() {
            let (g, y) = (&gram[j * m * m..][..m * m], &mut log.y[j * self.rows + ch.row]);
            if ch.kind == Kind::Current {
                let x = self.draw(g, m, dice.bell());
                hermite(x, f);
                *y += x * h.sqrt();
            } else {
                let k = pick(&(0..m).map(|i| g[i * m + i].max(0.0)).collect::<Vec<_>>(), dice.roll());
                f[k] = 1.0;
                *y += k as f64;
                log.hits[j].extend((0..k).map(|_| (t + h * (1.0 - dice.roll()), ch.row)));
            }
        }
        b.x = b.blend(&w, &f);
        if b.whole {
            let mut w = vec![b.flip(&b.x)];
            for n in 1..m {
                w.push(self.raise(ch.l, c, (h * ch.share / n as f64).sqrt(), 0.0, b.g * b.c, &w[n - 1]));
            }
            b.x = b.blend(&w, &f);
        }
        b.unit()
    }

    /// A jump over `h` that nobody sees: every number of events, side by side.
    fn unseen(&self, ch: &Chan, c: &Nums, h: f64, k: f64, b: &mut Block) -> Result<(), Err> {
        if b.whole {
            let (s, shift, r) = ((h * ch.share).sqrt(), k * h.sqrt(), b.g * b.c);
            let mut x = b.x.clone();
            for n in 1..1000 {
                let f = (n as f64).sqrt().recip();
                let on = |x: &Vec<C>| self.raise(ch.l, c, s * f, shift * f, r, x);
                x = on(&b.flip(&on(&x)));
                b.x.iter_mut().zip(&x).for_each(|(y, x)| *y += x);
                let big = trace(&x, b.n, b.g).iter().fold(0.0, |m: f64, w| m.max(w.re));
                if big <= self.eps(h) {
                    return Ok(());
                }
            }
            return Err(Err::Fail("a number in the noise is too large, or not finite".into()));
        }
        let Some([w, _]) = self.series(ch, c, h, k, b)? else {
            self.unseen(ch, c, h / 2.0, k, b)?;
            return self.unseen(ch, c, h / 2.0, k, b);
        };
        if w.len() > 1 {
            let (g, c, w) = (b.g, b.c, &w);
            let cell = |q: usize| w.iter().flat_map(move |w| &w[q * c..][..c]);
            b.x = (0..b.n * g).flat_map(cell).copied().collect();
            b.c = c * w.len();
            b.thin(self.eps(h).max(1e-15))?;
        }
        Ok(())
    }

    /// Where a bell curve's draw `z` falls on the curve a detector has: the bell times `sum_j b_j He_j(x) / sqrt(j!)`, from
    /// the products `g` of the terms of its series. The share of both curves below the draw is the same.
    fn draw(&self, g: &[f64], m: usize, z: f64) -> f64 {
        let mut b = vec![0.0; 2 * m - 1];
        for (i, k) in (0..m).flat_map(|i| (0..=i).map(move |k| (i, k))) {
            let w = g[i * m + k] * if i == k { 1.0 } else { 2.0 };
            self.lin[i][k].iter().enumerate().for_each(|(q, f)| b[i + k - 2 * q] += w * f);
        }
        let (goal, all) = (below(z), b[0]);
        let (mut lo, mut hi, mut x) = (-40.0, 40.0, z + b.get(1).unwrap_or(&0.0) / all);
        let mut he = vec![0.0; b.len()];
        for _ in 0..200 {
            hermite(x, &mut he);
            let bell = (-x * x / 2.0).exp() / std::f64::consts::TAU.sqrt() / all;
            let past: f64 = (1..b.len()).map(|j| b[j] * he[j - 1] / (j as f64).sqrt()).sum();
            let off = below(x) - bell * past - goal;
            *if off > 0.0 { &mut hi } else { &mut lo } = x;
            let newton = x - off / (bell * b.iter().zip(&he).map(|(b, h)| b * h).sum::<f64>());
            let next = if newton > lo && newton < hi { newton } else { (lo + hi) / 2.0 };
            if (next - x).abs() < 1e-8 {
                return next;
            }
            x = next;
        }
        x
    }

    /// The mean of each tracked operator in each state.
    fn means(&self, b: &Block, t: f64) -> Vec<C> {
        let one = |(o, l): (&Op, &Vec<Term>)| {
            let mut y = vec![ZERO; b.x.len()];
            Cpu.on(o, &self.p.coef(l, t), false, b.g * b.c, &b.x, &mut y);
            if b.whole {
                return trace(&y, b.n, b.g);
            }
            let all = Cpu.dots(&b.x, &y, b.n, b.g * b.c);
            all.chunks(b.c).map(|c| c.iter().sum()).collect::<Vec<C>>()
        };
        let all: Vec<Vec<C>> = self.track.iter().zip(&self.p.track).map(one).collect();
        (0..b.g).flat_map(|j| all.iter().map(move |m| m[j])).collect()
    }

    /// The step from `now`: the longest found whose mean map is close enough to that of its two halves, on a few shots in
    /// turn, each a bit later when numbers move. What it misses by is kept, and adds up to the error of the run.
    fn look(&self, groups: &[Group], turn: usize, now: f64, stop: f64, every: usize, was: Pace) -> Result<Pace, Err> {
        let (g, shots) = (groups[0].b.g, groups.iter().map(|gr| gr.b.g).sum::<usize>());
        let some: Vec<Block> = (0..LOOK.min(shots))
            .map(|q| (turn * LOOK + q) % shots)
            .map(|j| groups[j / g].b.one(j % g))
            .map(|b| if !b.whole && b.n <= DENSE / 2 { b.rho() } else { b })
            .collect();
        let mut h = was.h * was.grow;
        if h.is_infinite() {
            // the first step: a tenth of the time in which something moves
            let (c, mut fast) = (self.nums(now), 0.0);
            for b in &some {
                let size = |x: &Vec<C>| x.iter().map(|x| x.norm_sqr()).sum::<f64>();
                fast = f64::max(fast, (size(&self.pull(&c, b.c, &b.x)) / size(&b.x)).sqrt());
            }
            h = 0.1 / fast;
        }
        loop {
            h = h.min(stop - now);
            let one = |(q, b): (usize, &Block)| {
                let t = (now + h * (every * q / LOOK) as f64).min(stop - h);
                self.miss(b, t, h)
            };
            let all: Vec<_> = some.par_iter().enumerate().map(one).collect();
            let miss = all.into_iter().collect::<Result<Vec<f64>, Err>>()?.into_iter().fold(0.0, f64::max);
            let goal = (SHARE * self.tol * h / self.span).max(FLOOR);
            let grow = (0.9 * (goal / miss).sqrt()).clamp(0.1, 4.0);
            if miss <= goal {
                return Ok(Pace { h, grow, miss: miss / h.powi(3) });
            }
            h *= grow.min(0.7);
            if h < 1e-12 * (stop - now) {
                return Err(Err::Fail(format!("watch: the step fell to {h:e} at t = {now}")));
            }
        }
    }

    /// How far the mean over every record of one step from `t` is off: its distance to two half steps, whose own error is a
    /// quarter of it.
    fn miss(&self, b: &Block, t: f64, h: f64) -> Result<f64, Err> {
        let mean = |b: &mut Block, t: f64, h: f64| {
            self.go(&Move::Series(self.nums(t + h / 4.0), h / 2.0), b)?;
            self.kraus(&self.nums(t + h / 2.0), h, b, None)?;
            self.go(&Move::Series(self.nums(t + 0.75 * h), h / 2.0), b)
        };
        let (mut one, mut two) = (b.clone(), b.clone());
        mean(&mut one, t, h)?;
        mean(&mut two, t, h / 2.0)?;
        mean(&mut two, t + h / 2.0, h / 2.0)?;
        Ok(one.apart(&two)? * 4.0 / 3.0)
    }

    /// Run `run` as its record `y`, (kind, times - 1), tells it, with no dice. In each gap between two times a current is
    /// taken as even, and a click may have come at any moment: the state is the mean over those. Each gap is done again in
    /// half the steps until that changes nothing.
    fn follow(&self, t: &[f64], start: &Block, y: &[f64], kind: &[u8], eff: &[f64], run: usize) -> Result<Told, Err> {
        // ponytail: with a counter always columns, slow for hundreds of levels full of noise
        let whole = self.mixes() && !kind.contains(&1) && self.n <= WHOLE;
        let (mut b, gaps, mut fine) = (if whole { start.rho() } else { start.clone() }, t.len() - 1, 0);
        let (mut means, mut err, mut steps) = (vec![self.means(&b, t[0])], 0.0, 0);
        for (i, ends) in t.windows(2).enumerate() {
            let (now, end) = (ends[0], ends[1]);
            let shown =
                |k: u8| kind.iter().enumerate().map(move |(r, &of)| if of == k { y[r * gaps + i] } else { 0.0 });
            let hits: Vec<usize> = shown(1).map(|n| n as usize).collect();
            let seen = |r: usize| if kind[r] == 0 { eff[r] } else { 0.0 };
            let told: Vec<(f64, f64)> = shown(0).enumerate().map(|(r, y)| (y * seen(r).sqrt(), seen(r))).collect();
            let clicks = hits.iter().sum::<usize>() as f64;
            if hits.iter().map(|&n| n as f64 + 1.0).product::<f64>() > MANY {
                return Err(Err::Fail(format!(
                    "This record has {clicks} clicks in run {run} between t[{i}] and t[{}], too many to place: it has to have more times",
                    i + 1
                )));
            }
            let mut c = self.nums(now);
            c.told.clone_from(&told);
            let size = |x: &Vec<C>| x.iter().map(|x| x.norm_sqr()).sum::<f64>();
            let fast = (size(&self.pull(&c, b.c, &b.x)) / size(&b.x)).sqrt();
            let (most, mut beats, mut at) = ((0.3 / fast).min((end - now) / (clicks + 1.0)), vec![], now);
            while at < end {
                qlay_core::go()?;
                let stop = self.stop(at, end);
                let h = self.beat(at, stop, most)?;
                beats.push((at, h));
                at = if h >= stop - at { stop } else { at + h };
            }
            let mut made = vec![];
            let mut tell = |k: usize| {
                let (cut, h) = (1 << k, |h: f64| h / (1 << k) as f64);
                let all: Vec<(f64, f64)> =
                    beats.iter().flat_map(|&(t, l)| (0..cut).map(move |q| (t + h(l) * q as f64, h(l)))).collect();
                steps += all.len();
                self.tell(&b, &all, &told, &hits, &mut made)
            };
            let goal = (SHARE * self.tol * (end - now) / self.span).max(FLOOR);
            fine = usize::saturating_sub(fine, 2);
            let mut one = tell(fine)?;
            let (fit, next) = loop {
                fine += 1;
                let two = tell(fine)?;
                let off = match (&one, &two) {
                    (Some(a), Some(b)) => a.1.apart(&b.1)? / 3.0,
                    (None, None) => break (f64::NEG_INFINITY, b),
                    _ => 1.0,
                };
                if let (true, Some(two)) = (off <= goal, &two) {
                    err += off;
                    break two.clone();
                }
                if fine > 30 || beats.len() << fine > 1 << 24 {
                    return Err(Err::Fail(format!("the steps between t[{i}] and t[{}] got too short", i + 1)));
                }
                one = two;
            };
            // its chance, set against that of a current at its most likely: 10 standard errors off, or 1e-13 for each click
            let fit = fit
                - shown(0).zip(eff).map(|(y, e)| if *e > 0.0 { y * y } else { 0.0 }).sum::<f64>() * (end - now) / 2.0;
            if fit.is_nan() || fit < -50.0 - 30.0 * clicks {
                let what = format!(
                    "This record can't be: what run {run} shows between t[{i}] and t[{}] has no chance there",
                    i + 1
                );
                return Err(Err::Fail(
                    what + ". Check that H, start, noise, the detectors and the times are those it was made with",
                ));
            }
            b = next;
            means.push(self.means(&b, end));
        }
        Ok(Told { b, means, err, steps })
    }

    /// The state after the steps `beats` that show the currents `told` and `hits` clicks of each counter, with the log of
    /// how likely that was. Each number of clicks so far has a state of its own. None when they can not come.
    fn tell(
        &self,
        b: &Block,
        beats: &[(f64, f64)],
        told: &[(f64, f64)],
        hits: &[usize],
        made: &mut Vec<(f64, Vec<C>)>,
    ) -> Result<Option<(f64, Block)>, Err> {
        let mut all = vec![None; hits.iter().map(|n| n + 1).product()];
        // one matrix for all steps, where it is no larger than the states
        let dense = !self.moving && self.n <= DENSE && all.len() * b.c >= self.n;
        let leg = self.leg(beats, dense, told, made)?;
        all[0] = Some((0.0, b.clone()));
        let go = |all: &mut Vec<Option<(f64, Block)>>, a: &Move| {
            for (w, b) in all.iter_mut().flatten() {
                self.go(a, b)?;
                *w += b.scale()?;
            }
            Ok(())
        };
        go(&mut all, &leg.first)?;
        for (c, h, end, a) in &leg.beats {
            qlay_core::go()?;
            for (ch, _, h) in self.turns(*h) {
                match ch.kind {
                    Kind::Unseen => all.iter_mut().flatten().try_for_each(|(_, b)| self.unseen(ch, c, h, 0.0, b))?,
                    Kind::Clicks if hits[ch.row] > 0 => all = self.click(ch, c, h, all, hits)?,
                    _ => {}
                }
            }
            go(&mut all, a)?;
            all.iter().flatten().try_for_each(|(_, b)| self.full(b, *end))?;
        }
        Ok(all.pop().flatten())
    }

    /// Any number of clicks of one counter in `h`: `n` of them are `(sqrt(h) L)^n / sqrt(n!)`, and lead to the state with
    /// `n` more.
    fn click(
        &self,
        ch: &Chan,
        c: &Nums,
        h: f64,
        all: Vec<Option<(f64, Block)>>,
        hits: &[usize],
    ) -> Result<Vec<Option<(f64, Block)>>, Err> {
        let (most, hop) = (hits[ch.row], hits[..ch.row].iter().map(|n| n + 1).product::<usize>());
        let mut new = vec![vec![]; all.len()];
        for (i, (mut w, mut b)) in all.into_iter().enumerate().filter_map(|(i, b)| Some((i, b?))) {
            for n in 0..=most - i / hop % (most + 1) {
                if n > 0 {
                    b.x = self.raise(ch.l, c, (h * ch.share / n as f64).sqrt(), 0.0, b.c, &b.x);
                    if b.weigh()[0] == 0.0 {
                        break;
                    }
                    w += b.scale()?;
                }
                new[i + n * hop].push((w, b.clone()));
            }
        }
        let join = |from: Vec<(f64, Block)>| {
            let top = from.iter().map(|b| b.0).fold(f64::NEG_INFINITY, f64::max);
            let Some(((_, b), more)) = from.split_first() else { return Ok(None) };
            if more.is_empty() {
                return Ok(from.into_iter().next());
            }
            let row = |i: usize| {
                from.iter()
                    .flat_map(move |(w, b)| b.x[i * b.c..][..b.c].iter().map(move |x| x * ((w - top) / 2.0).exp()))
            };
            let mut b = Block { x: (0..b.n).flat_map(row).collect(), c: from.iter().map(|b| b.1.c).sum(), ..*b };
            b.thin(self.eps(h).max(1e-15))?;
            let w = top + b.scale()?;
            Ok(Some((w, b)))
        };
        new.into_iter().map(join).collect()
    }
}

/// Whether two times are one but for rounding, as a mark at 1.5 - 0.8 and an output time of 0.7.
fn same(a: f64, b: f64) -> bool {
    (a - b).abs() <= 2.0 * qlay_core::tick(b)
}

/// Whether the number of a term moves with time.
fn moves(t: &Term) -> bool {
    t.tape.iter().any(|&(o, _)| o == 1 || o == 10)
}

/// For each part that may grow the rows of its top levels: as many as the widest hop of a term, so that none leaps
/// over them, but at least 2, and at most half (a dense matrix reaches everywhere).
fn tops(p: &Prog, dims: &[usize]) -> Vec<(usize, Vec<usize>)> {
    let hop = |l: usize| match &p.loc[l] {
        Loc::Band { off, .. } => off.unsigned_abs(),
        Loc::Full { d, vals } => {
            let big = vals.iter().map(|v| v.norm()).fold(0.0, f64::max);
            let there = (0..d * d).filter(|&i| vals[i].norm() > 1e-12 * big);
            there.map(|i| (i / d).abs_diff(i % d)).max().unwrap_or(0)
        }
    };
    let grows = p.dims.iter().enumerate().filter(|&(k, _)| p.cap[k] > dims[k]);
    let rows = grows.map(|(k, &cap)| {
        let on = p.h.iter().chain(p.l.iter().flatten()).flat_map(|m| &m.f).filter(|f| f.0 == k);
        let far = on.map(|f| hop(f.1)).max().unwrap_or(0).min(cap / 2).max(2);
        let (n, below) = (p.dims.iter().product::<usize>(), p.dims[k + 1..].iter().product::<usize>());
        (k, (0..n).filter(|i| i / below % cap + far >= cap).collect())
    });
    rows.collect()
}

fn unit(n: usize) -> Vec<C> {
    (0..n * n).map(|i| if i % (n + 1) == 0 { ONE } else { ZERO }).collect()
}

/// The trace of each of `g` square matrices side by side.
fn trace(x: &[C], n: usize, g: usize) -> Vec<C> {
    (0..g).map(|j| (0..n).map(|i| x[(i * g + j) * n + i]).sum()).collect()
}

/// The real part of `tr(a† x)` for each state of `b`, where `a` is as wide as `x`, or one state wide and the same for all.
fn dots(a: &[C], x: &[C], b: &Block) -> Vec<f64> {
    let (wide, mut out) = (a.len() / b.n, vec![0.0; b.g]);
    for (a, x) in a.chunks(wide).zip(x.chunks(b.g * b.c)) {
        for ((x, a), out) in x.chunks(b.c).zip(a.chunks(b.c).cycle()).zip(&mut out) {
            *out += a.iter().zip(x).map(|(a, x)| a.re * x.re + a.im * x.im).sum::<f64>();
        }
    }
    out
}

/// `He_n(x) / sqrt(n!)` for each `n`.
fn hermite(x: f64, f: &mut [f64]) {
    f[0] = 1.0;
    for n in 1..f.len() {
        let old = if n > 1 { f[n - 2] * ((n - 1) as f64).sqrt() } else { 0.0 };
        f[n] = (x * f[n - 1] - old) / (n as f64).sqrt();
    }
}

/// The share of a bell curve below `x`, by the series around 0.
fn below(x: f64) -> f64 {
    if x.abs() > 8.5 {
        return f64::from(x > 0.0);
    }
    let (mut sum, mut term, mut n) = (x, x, 1.0);
    while term.abs() > 1e-17 * sum.abs() {
        n += 2.0;
        term *= x * x / n;
        sum += term;
    }
    0.5 + sum * (-x * x / 2.0).exp() / std::f64::consts::TAU.sqrt()
}

/// One shot's dice, as in jump: a hash of (seed, shot, draw), so no thread or earlier call matters.
#[derive(Clone)]
struct Dice {
    key: [u64; 2],
    n: u64,
}

impl Dice {
    /// The next number in [0, 1).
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

    /// The next number from a bell curve of width 1 (Box and Muller).
    fn bell(&mut self) -> f64 {
        let (u, v) = (1.0 - self.roll(), self.roll());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// The index whose share of `w` holds `u` in [0, 1).
fn pick(w: &[f64], u: f64) -> usize {
    let mut left = u * w.iter().sum::<f64>();
    w.iter().position(|&w| (left -= w, left < 0.0).1).unwrap_or(0)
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

/// Eigenvalues, rising, and eigenvectors of the Hermitian `m x m` matrix `g`. On one thread: they are small, and it gives
/// the same bytes anywhere.
fn eigh(g: &[C], m: usize) -> Result<(Vec<f64>, Mat<C>), Err> {
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::evd::{self_adjoint_evd, self_adjoint_evd_scratch, ComputeEigenvectors};
    let bad = || Err::Fail("a watched state is no longer finite: a number in H or the noise may be infinite".into());
    if g.iter().any(|x| !x.is_finite()) {
        return Err(bad());
    }
    let (mut u, mut s, par) = (Mat::zeros(m, m), faer::diag::Diag::zeros(m), faer::Par::Seq);
    let mut buf = MemBuffer::new(self_adjoint_evd_scratch::<C>(m, ComputeEigenvectors::Yes, par, Default::default()));
    let a = Mat::from_fn(m, m, |i, j| g[i * m + j]);
    self_adjoint_evd(a.as_ref(), s.as_mut(), Some(u.as_mut()), par, MemStack::new(&mut buf), Default::default())
        .map_err(|_| bad())?;
    Ok(((0..m).map(|i| s.column_vector()[i].re).collect(), u))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A part of `n` levels with `a`, its number and `z = 1 - 2n`. H = `num[0] (a + a†)`, noise `num[1]` times `l`, track `num[2] n`.
    fn part(n: usize, cap: usize, l: usize, num: [f64; 3]) -> Prog {
        let band = |off, v: fn(f64) -> f64| Loc::Band { off, vals: (0..cap).map(|i| C::from(v(i as f64))).collect() };
        let mut loc =
            vec![band(1, |i| (i + 1.0).sqrt()), band(-1, f64::sqrt), band(0, |i| i), band(0, |i| 1.0 - 2.0 * i)];
        if let Loc::Band { vals, .. } = &mut loc[0] {
            vals[cap - 1] = ZERO;
        }
        let one = |k: usize, c: u32| vec![Term { f: vec![(0, k)], tape: vec![(0, c)] }];
        Prog {
            dims: vec![n],
            cap: vec![cap],
            batch: 1,
            loc,
            h: [one(0, 0), one(1, 0)].concat(),
            l: vec![one(l, 1)],
            track: vec![one(2, 2)],
            num: num.to_vec(),
            ..Default::default()
        }
    }

    fn go(p: &Prog, v0: &[C], t: &[f64], shots: usize, kind: u8, eff: f64) -> Result<Seen, Err> {
        watch(&Job { p, v0, r0: 1, t, tol: 1e-4, keep: false }, shots, 3, &[kind], &[eff], None)
    }

    /// A driven qubit that leaks, watched in every way, gives the same bytes on 1 and on 4 threads.
    #[test]
    fn same_on_any_threads() {
        let p = part(2, 2, 0, [1.0, 1.0, 1.0]);
        for (kind, eff) in [(0, 1.0), (0, 0.5), (1, 0.5)] {
            let on = |threads| {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                let t = [0.0, 0.5, 1.0];
                pool.install(|| {
                    let a = go(&p, &[ONE, ZERO], &t, 100, kind, eff).unwrap();
                    let job = Job { p: &p, v0: &[ONE, ZERO], r0: 1, t: &t, tol: 1e-4, keep: false };
                    let b = watch(&job, 100, 3, &[kind], &[eff], Some(&a.record)).unwrap();
                    format!(
                        "{:?}",
                        (a.out.v, a.out.mean, a.out.sem, a.out.err, a.runs, a.clicks, b.out.v, b.out.err, b.runs)
                    )
                })
            };
            assert_eq!(on(1), on(4));
        }
    }

    /// A meter on z leaves each run in |0> or |1>, with the chances of the start, and its current says which.
    #[test]
    fn a_meter_decides() {
        let p = part(2, 2, 3, [0.0, 1.0, 1.0]);
        let Seen { record: y, runs: m, .. } =
            go(&p, &[C::from(0.3f64.sqrt()), C::from(0.7f64.sqrt())], &[0.0, 8.0], 4000, 0, 1.0).unwrap();
        let ones = (0..4000).filter(|j| m[2 * j + 1].re > 0.5).count() as f64 / 4000.0;
        assert!((ones - 0.7).abs() < 4.0 * (0.21f64 / 4000.0).sqrt(), "{ones}");
        for j in 0..4000 {
            let n = m[2 * j + 1].re;
            assert!(n.min(1.0 - n) < 1e-3 && (y[j] > 0.0) == (n < 0.5), "run {j}: n {n}, current {}", y[j]);
        }
    }

    /// Light of 4 quanta leaks at rate 1 for a time 1: the clicks are Poisson, so their mean and spread are both 4 (1 - 1/e).
    #[test]
    fn clicks_are_poisson() {
        let next =
            |x: &mut f64, i: usize| (*x *= if i > 0 { 2.0 / (i as f64).sqrt() } else { 1.0 }, Some(C::from(*x))).1;
        let v0: Vec<C> = (0..30).scan((-2.0f64).exp(), next).collect();
        let y = go(&part(30, 30, 0, [0.0, 1.0, 1.0]), &v0, &[0.0, 1.0], 4000, 1, 1.0).unwrap().record;
        let (want, mean) = (4.0 * (1.0 - (-1.0f64).exp()), y.iter().sum::<f64>() / 4000.0);
        let var = y.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / 3999.0;
        assert!((mean - want).abs() < 4.0 * (want / 4000.0).sqrt(), "{mean} against {want}");
        assert!((var / want - 1.0).abs() < 4.0 * (2.0f64 / 4000.0).sqrt(), "{var} against {want}");
    }

    /// What a record tells, where it is known in closed form. A level that empties at rate 1 and shows no click by `t`
    /// still holds `p exp(-t) / (1 - p + p exp(-t))`. After one click it is empty, and two can not come.
    /// On a meter of z that shows the mean current `y`, the chances of 0 and 1 change by `exp(4 y t)`.
    #[test]
    fn a_record_tells() {
        let v0 = [C::from(0.3f64.sqrt()), C::from(0.7f64.sqrt())];
        let on = |l, kind, y: [f64; 2]| {
            let p = part(2, 2, l, [0.0, 1.0, 1.0]);
            let job = Job { p: &p, v0: &v0, r0: 1, t: &[0.0, 0.5, 1.0], tol: 1e-6, keep: false };
            watch(&job, 1, 0, &[kind], &[1.0], Some(&y)).map(|a| a.runs[2].re)
        };
        let near = |x: Result<f64, Err>, want: f64| assert!((x.unwrap() - want).abs() < 1e-6, "{want}");
        near(on(0, 1, [0.0, 0.0]), 0.7 * (-1.0f64).exp() / (0.3 + 0.7 * (-1.0f64).exp()));
        near(on(0, 1, [0.0, 1.0]), 0.0);
        near(on(3, 0, [0.5, -0.1]), 0.7 / (0.7 + 0.3 * (4.0 * 0.4 / 2.0f64).exp()));
        for bad in [on(0, 1, [1.0, 1.0]), on(0, 1, [2.0, 0.0]), on(3, 0, [100.0, 0.0])] {
            assert!(matches!(bad, Err(Err::Fail(m)) if m.starts_with("This record")));
        }
    }

    /// A push that fills the levels: it grows to what it needs under a big cap, and is Full at a small one. Bad input is
    /// refused.
    #[test]
    fn full_and_refused() {
        let p = |cap| part(1, cap, 0, [2.0, 1.0, 1.0]);
        assert!(matches!(go(&p(8), &[ONE], &[0.0, 2.0], 5, 0, 1.0), Err(Err::Full { part: 0, .. })));
        let o = go(&p(200), &[ONE], &[0.0, 2.0], 5, 0, 1.0).unwrap().out;
        let want = 16.0 * (1.0 - (-1.0f64).exp()).powi(2); // a = -4i (1 - exp(-t / 2))
        assert!(o.dims[0][0][0] < 100 && (o.mean[1].re - want).abs() < 1e-3, "{} at {:?}", o.mean[1], o.dims);
        for (shots, kind, eff) in [(0, 0, 1.0), (5, 2, 1.0), (5, 0, 1.5), (5, 0, f64::NAN), (usize::MAX / 64, 0, 1.0)] {
            assert!(
                matches!(go(&p(30), &[ONE], &[0.0, 1.0], shots, kind, eff), Err(Err::Fail(_))),
                "{shots} {kind} {eff}"
            );
        }
    }
}
