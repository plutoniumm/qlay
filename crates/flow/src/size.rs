//! Parts that grow and shrink during a run. Method: Etienney, Robin and Rouchon, arXiv 2501.09607.
//!
//! At sizes `dims` a run follows the cut generator `L_N`. Its distance from the true state grows by at most
//! `|(L - L_N) rho|_1` per unit time, which `leak` measures a little above `dims`. Only parts with `cap > dims` at the
//! start change, and they stay short of `cap` by the widest raise of their terms, so that a leak is still seen there.
use crate::full::both;
use crate::{Ops, Run, Step, S};
use qlay_core::{Dev, Err, Loc, Prog, Term, C};
use std::ops::Range;

fn grows(p: &Prog, k: usize) -> bool {
    p.cap[k] > p.dims[k]
}

/// The fewest and the most levels `loc` `l` moves a part up by.
fn shift(p: &Prog, l: usize) -> (isize, isize) {
    match &p.loc[l] {
        Loc::Band { off, .. } => (-off, -off),
        Loc::Full { d, vals } => {
            let top = vals.iter().map(|v| v.norm_sqr()).fold(0.0, f64::max);
            (0..vals.len())
                .filter(|&i| vals[i].norm_sqr() > 1e-24 * top)
                .map(|i| (i / d) as isize - (i % d) as isize)
                .fold(None, span)
                .unwrap_or((0, 0))
        }
    }
}

fn span(s: Option<(isize, isize)>, x: isize) -> Option<(isize, isize)> {
    Some(s.map_or((x, x), |(a, b)| (a.min(x), b.max(x))))
}

/// How many levels `terms` can raise part `k` by, as a sum in `H` or as one `jump`, where `L† L` raises too: it does
/// for a sum such as `a + 1`, not for `a` alone.
fn climb(p: &Prog, terms: &[Term], jump: bool, k: usize) -> usize {
    let one = |t: &Term| t.f.iter().find(|f| f.0 == k).map_or((0, 0), |f| shift(p, f.1));
    let (lo, hi) = terms.iter().map(one).fold(None, |s, (a, b)| span(span(s, a), b)).unwrap_or((0, 0));
    if jump { hi.max(hi - lo) } else { hi }.max(0) as usize
}

/// Whether `terms` can raise one of the parts `ks` that may grow.
fn up(p: &Prog, terms: &[Term], jump: bool, mut ks: Range<usize>) -> bool {
    ks.any(|k| grows(p, k) && climb(p, terms, jump, k) > 0)
}

/// The widest raise of each part in `H` and the jumps, at least 1.
fn raises(p: &Prog) -> Vec<usize> {
    let jumps = |k: usize| p.l.iter().map(move |l| climb(p, l, true, k));
    (0..p.dims.len()).map(|k| jumps(k).fold(climb(p, &p.h, false, k), usize::max).max(1)).collect()
}

/// At least the size of `l` cut to `n` levels: 0 when nothing of it is left there.
pub(super) fn norm(l: &Loc, n: usize) -> f64 {
    match l {
        Loc::Band { off, vals } => {
            let inside = |&(i, _): &(usize, &C)| (0..n as isize).contains(&(i as isize + off));
            vals.iter().take(n).enumerate().filter(inside).map(|(_, v)| v.norm()).fold(0.0, f64::max)
        }
        Loc::Full { d, vals } => {
            // the smaller of two bounds: by all the numbers, or by a row and a column, exact for x and y of a qubit
            let (mut all, mut row, mut col) = (0.0, vec![0.0; n], vec![0.0; n]);
            for (i, r) in vals.chunks(*d).take(n).enumerate() {
                for (j, v) in r.iter().take(n).enumerate() {
                    all += v.norm_sqr();
                    row[i] += v.norm();
                    col[j] += v.norm();
                }
            }
            let most = |x: Vec<f64>| x.into_iter().fold(0.0, f64::max);
            (most(row) * most(col)).min(all).sqrt()
        }
    }
}

/// The total chance of each block of `n` numbers.
fn norms(x: &[C], n: usize) -> Vec<f64> {
    x.chunks(n).map(|x| x.iter().map(|x| x.norm_sqr()).sum()).collect()
}

/// Where `leak` looks: each growing part half again larger, or by its widest raise when that is more, at most `cap`.
fn big(p: &Prog, dims: &[usize]) -> Vec<usize> {
    let w = raises(p);
    dims.iter()
        .enumerate()
        .map(|(k, &d)| if grows(p, k) { p.cap[k].min(d + d.div_ceil(2).max(w[k])) } else { d })
        .collect()
}

/// `dims` with part `k` grown, at most to `cap` less its widest raise, or `None` when it has no room left.
pub(super) fn grow(p: &Prog, dims: &[usize], k: usize) -> Option<Vec<usize>> {
    let d = big(p, dims)[k].min(p.cap[k].saturating_sub(raises(p)[k]));
    (d > dims[k]).then(|| {
        let mut to = dims.to_vec();
        to[k] = d;
        to
    })
}

/// Whether some part may grow: it has room, and a term can raise it.
pub(super) fn room(p: &Prog) -> bool {
    let ks = 0..p.dims.len();
    up(p, &p.h, false, ks.clone()) || p.l.iter().any(|l| up(p, l, true, ks.clone()))
}

/// At most what `loc` `l` does to each of `d` levels, or to one within `w` of it, where a second jump may meet it.
fn sizes(p: &Prog, l: usize, d: usize, w: usize) -> Vec<f64> {
    match &p.loc[l] {
        Loc::Band { off, vals } => {
            let w = w + off.unsigned_abs();
            let near = |i: usize| vals[i.saturating_sub(w)..vals.len().min(i + w + 1)].iter().map(|v| v.norm());
            (0..d).map(|i| near(i).fold(0.0, f64::max)).collect()
        }
        full => vec![norm(full, d + w); d],
    }
}

/// The columns a step will hold at `end`, if every doubling of the time adds as many as the last one did. `held`: the end
/// of each step so far, from the start of the run, and the columns it held.
// ponytail: rank comes in stairs (none, one, two jumps), so a run that ends on the first stair can look worse than it is
pub(super) fn ahead(held: &[(f64, usize)], end: f64) -> f64 {
    let Some(&(s, m)) = held.last() else { return 0.0 };
    let half = held.partition_point(|x| x.0 <= s / 2.0).saturating_sub(1);
    m as f64 + m.saturating_sub(held[half].1) as f64 * (end / s).log2()
}

/// How much the terms that raise one of the parts `ks` do to each state of `dims` per unit time, at most, at quarters of
/// a step of `h` from `s`, for the fastest batch entry: `sum |c| prod |loc|`, squared for a jump.
fn speed(p: &Prog, dims: &[usize], s: f64, h: f64, ks: Range<usize>) -> Vec<f64> {
    let (n, w) = (dims.iter().product::<usize>(), raises(p));
    let rows = |k: &Term| {
        let mut x = vec![1.0; n];
        for &(i, l) in &k.f {
            let (f, step) = (sizes(p, l, dims[i], w[i]), dims[i + 1..].iter().product::<usize>());
            x.iter_mut().enumerate().for_each(|(a, x)| *x *= f[a / step % dims[i]]);
        }
        x
    };
    // each sum with its terms by row: one for H, one for each jump
    let h_up = p.h.iter().filter(|&k| up(p, std::slice::from_ref(k), false, ks.clone())).cloned().collect();
    let jumps = p.l.iter().filter(|l| up(p, l, true, ks.clone())).cloned();
    let sums: Vec<(Vec<Term>, Vec<Vec<f64>>)> = std::iter::once(h_up)
        .chain(jumps)
        .map(|l: Vec<Term>| (l.iter().map(rows).collect(), l))
        .map(|(x, l)| (l, x))
        .collect();
    let mut out = vec![0.0f64; n];
    for j in 0..5 {
        let cs: Vec<Vec<C>> = sums.iter().map(|(l, _)| p.coef(l, s + h * j as f64 / 4.0)).collect();
        for (b, a) in (0..p.batch).flat_map(|b| (0..n).map(move |a| (b, a))) {
            let sum = |i: usize| -> f64 {
                sums[i].1.iter().enumerate().map(|(k, x)| cs[i][k * p.batch + b].norm() * x[a]).sum()
            };
            out[a] = out[a].max(sum(0) + (1..sums.len()).map(|i| sum(i).powi(2)).sum::<f64>());
        }
    }
    out
}

impl<'a, D: Dev> Run<'a, D> {
    /// Whether some part may grow.
    pub(super) fn grows(&self) -> bool {
        room(self.p)
    }

    /// The longest step of `s` from `t` while parts may grow: `fits` takes the leak at quarters of the step, or halves with
    /// nothing that changes with time. Only the levels it holds count, less the fastest with so little chance that they
    /// leak next to nothing wherever they go. No limit for `rho`: what raises it is in its step error.
    pub(super) fn reach(&self, s: &S<D::Buf>, t: f64, h: f64, rate: f64) -> f64 {
        let S::Low(v, r, _) = s else { return f64::INFINITY };
        let speed = speed(self.p, &self.dims, t, h, 0..self.dims.len());
        let (v, mut by) = (self.d.read(v), (0..self.n).collect::<Vec<_>>());
        by.sort_by(|&a, &b| speed[b].total_cmp(&speed[a]));
        let little = (rate / (80.0 * speed[by[0]])).powi(2);
        let mut left = vec![0.0; self.b];
        let first = by.into_iter().find(|i| {
            left.iter_mut().zip(v.chunks(self.n * r)).for_each(|(q, v)| *q += norms(&v[i * r..][..*r], *r)[0]);
            left.iter().any(|&q| q > little)
        });
        let every = if self.h1.is_empty() && self.l1.is_empty() { 2.0 } else { 4.0 };
        every / first.map_or(0.0, |i| speed[i])
    }

    /// Whether row `i` is within the raise `w` of the edge of part `k`, which may grow.
    fn edge(&self, i: usize, k: usize, w: &[usize]) -> bool {
        let (d, step) = (self.dims[k], self.dims[k + 1..].iter().product::<usize>());
        grows(self.p, k) && i / step % d + w[k] >= d
    }

    /// At most how fast `looks`, states of a step of `h` from `t`, leak, the largest batch entry. Only the levels `T` within
    /// a raise of the edge leak, by `5 |S T rho|_1` at most with `S` their `speed`, and that is under the lengths of the
    /// rows of `S T rho`, or under `sum |S T v| |v|` over the columns of `V`.
    fn spill(&self, looks: &[&S<D::Buf>], t: f64, h: f64) -> f64 {
        let (p, n, w) = (self.p, self.n, raises(self.p));
        let one = |k: usize| {
            let speed = speed(p, &self.dims, t, h, k..k + 1);
            let edge: Vec<usize> = (0..n).filter(|&i| self.edge(i, k, &w)).collect();
            let most = |s: &&S<D::Buf>| match s {
                S::Full(rho, _) => rho
                    .chunks(n * n)
                    .map(|x| edge.iter().map(|&i| speed[i] * norms(&x[i * n..][..n], n)[0].sqrt()).sum())
                    .fold(0.0, f64::max),
                S::Low(v, r, _) => {
                    let all = |x: &[C], j: usize| -> f64 { (0..n).map(|i| x[i * r + j].norm_sqr()).sum() };
                    let top = |x: &[C], j: usize| -> f64 {
                        edge.iter().map(|&i| speed[i].powi(2) * x[i * r + j].norm_sqr()).sum()
                    };
                    let len = |x: &[C]| (0..*r).map(|j| (all(x, j) * top(x, j)).sqrt()).sum();
                    self.d.read(v).chunks(n * r).map(len).fold(0.0, f64::max)
                }
            };
            5.0 * looks.iter().map(most).fold(0.0, f64::max)
        };
        (0..w.len()).filter(|&k| grows(p, k)).map(one).sum()
    }

    /// After a step of `h` from `s` that gave `next`: the cut error it added, by batch entry, from the largest leak at
    /// the times the step samples the drive: of the start at `s` and `s + h/4`, of the middle stage at `s + h/2` and
    /// `s + 3h/4`, of the end at `s + h`; of `rho` at each of these times. Or, when one passes `rate`, `false`: the part it
    /// leaks through most has grown, and `cur` is padded to step again. `Full` when that part has no room left.
    /// `rho` with a `cut` first drops columns of that weight, at the cost given back, and steps again as large.
    ///
    /// `spill` comes first: while it is next to nothing, the leak is not needed.
    pub(super) fn fits(
        &mut self,
        cur: &mut S<D::Buf>,
        next: &Step<D::Buf>,
        s: f64,
        h: f64,
        rate: f64,
        cut: Option<f64>,
    ) -> Result<(bool, Vec<f64>), Err> {
        let (d, p) = (self.d, self.p);
        let looks: Vec<&S<D::Buf>> = std::iter::once(&*cur).chain(&next.mid).chain([&next.s]).collect();
        let (mut top, mut part) = (self.spill(&looks, s, h), 0);
        let mut most = vec![top; p.batch];
        if top > rate / 16.0 {
            let looks: Vec<Pair> = looks.into_iter().map(|s| self.block(s)).collect();
            (most, top) = (vec![0.0; p.batch], 0.0);
            // with nothing that changes with time, the quarters see the same as their neighbours
            let moving = !self.h1.is_empty() || !self.l1.is_empty();
            for j in (0..5).filter(|&j| moving || j % 2 == 0 || looks.len() == 5) {
                let y = &looks[if looks.len() == 5 { j } else { j / 2 }];
                let (e, k) = leak_by(d, p, &self.dims, s + h * j as f64 / 4.0, y, &self.wide);
                let m = e.iter().copied().fold(0.0, f64::max);
                if m > top {
                    (top, part) = (m, k);
                }
                most.iter_mut().zip(e).for_each(|(a, b)| *a = b.max(*a));
            }
        }
        if top <= rate {
            return Ok((true, most.iter().map(|e| e * h).collect()));
        }
        if let (S::Full(rho, _), Some(cut)) = (&*cur, cut) {
            let (low, lost) = self.to_low(rho, s, cut);
            if let S::Low(v, r, _) = &low {
                *cur = self.to_full(v, *r, s);
            }
            return Ok((false, lost));
        }
        let to = grow(p, &self.dims, part).ok_or(Err::Full { part, t: s })?;
        let from = std::mem::replace(self, Run::new(d, p, self.ops.all, self.t0, to)?).dims;
        *cur = self.moved(cur, &from, s, |x| x);
        Ok((false, vec![0.0; p.batch]))
    }

    /// Halves parts while their top half holds almost nothing, as `shrink` does, with `cur` cut to match at time `t`.
    /// Gives what it cost.
    pub(super) fn trim(&mut self, cur: &mut S<D::Buf>, t: f64, small: f64) -> Result<f64, Err> {
        let (d, p) = (self.d, self.p);
        let (mut x, r) = self.rows(cur);
        let (mut dims, mut cost) = (self.dims.clone(), 0.0);
        while let Some((to, w, c)) = shrink(p, &dims, r, &x, small) {
            (dims, x, cost) = (to, w, cost + c);
        }
        if dims != self.dims {
            let from = std::mem::replace(self, Run::new(d, p, self.ops.all, self.t0, dims)?).dims;
            *cur = self.moved(cur, &from, t, |_| x.clone());
        }
        Ok(cost)
    }

    /// `V` and its columns, or for `rho` one column whose rows, as `shrink` counts them, cost no less than those of
    /// `rho`: cutting `T` moves it by at most `2 |T rho|_1`, and `|T rho|_1` is under `sqrt(D)` times the length of
    /// `T rho`. The chance alone would not do: what is left of it is rounding, far under `rho`'s but not under its square.
    fn rows(&self, s: &S<D::Buf>) -> (Vec<C>, usize) {
        match s {
            S::Low(v, r, _) => (self.d.read(v), *r),
            S::Full(rho, _) => {
                (norms(rho, self.n).into_iter().map(|q| C::from((q * self.n as f64).sqrt())).collect(), 1)
            }
        }
    }

    /// `s` for `leak_by`: `V` twice, or for `rho` only the levels `T` near an edge, as nothing else leaks: `T rho` is the
    /// sum of `|j><j| rho` over them, each with its length shared out evenly.
    fn block(&self, s: &S<D::Buf>) -> Pair {
        let (n, w) = (self.n, raises(self.p));
        let S::Full(rho, _) = s else {
            let (v, r) = self.rows(s);
            return (v.clone(), v, r);
        };
        let ts: Vec<usize> = (0..n).filter(|&i| (0..w.len()).any(|k| self.edge(i, k, &w))).collect();
        let r = ts.len();
        let (mut x, mut v) = (vec![C::default(); self.b * n * r], vec![C::default(); self.b * n * r]);
        for ((x, v), rho) in x.chunks_mut(n * r).zip(v.chunks_mut(n * r)).zip(rho.chunks(n * n)) {
            for (j, &t) in ts.iter().enumerate() {
                let row = &rho[t * n..][..n];
                let len = norms(row, n)[0].powf(0.25);
                if len > 0.0 {
                    x[t * r + j] = C::from(len);
                    row.iter().enumerate().for_each(|(i, z)| v[i * r + j] = z.conj() / len);
                }
            }
        }
        (x, v, r)
    }

    /// The leak of `s` at time `t`, by batch entry.
    pub(super) fn leaks(&self, s: &S<D::Buf>, t: f64) -> Vec<f64> {
        leak_by(self.d, self.p, &self.dims, t, &self.block(s), &self.wide).0
    }

    /// `cur`, made at sizes `from`, at the sizes now, with its jumps or its slope at time `t` and total chance 1. `low`
    /// may replace `V` once it is resized.
    fn moved(&self, cur: &S<D::Buf>, from: &[usize], t: f64, low: impl Fn(Vec<C>) -> Vec<C>) -> S<D::Buf> {
        let (d, n) = (self.d, self.n);
        match cur {
            S::Low(v, r, _) => {
                let v = d.load(&low(resize(&d.read(v), from, &self.dims, *r)));
                let lv = self.jumps(t, &v, *r);
                S::Low(v, *r, lv)
            }
            S::Full(rho, _) => {
                let rho = both(rho, from, &self.dims);
                let tr = |x: &[C]| if self.p.fall { 1.0 } else { (0..n).map(|a| x[a * n + a].re).sum() };
                let rho: Vec<C> = rho.chunks(n * n).flat_map(|x| x.iter().map(move |y| y / tr(x))).collect();
                let k = self.slope(t, &rho);
                S::Full(rho, k)
            }
        }
    }
}

/// `v`, blocks of (D, r) at `from`, padded with zeros or cut to `to`.
pub(super) fn resize(v: &[C], from: &[usize], to: &[usize], r: usize) -> Vec<C> {
    let (n, m) = (from.iter().product::<usize>() * r, to.iter().product::<usize>() * r);
    let mut out = vec![C::default(); v.len() / n * m];
    for (v, out) in v.chunks(n).zip(out.chunks_mut(m)) {
        'next: for (i, &x) in v.iter().enumerate() {
            let (mut i, mut j, mut s) = (i / r, i % r, r);
            for (&f, &t) in from.iter().zip(to).rev() {
                if i % f >= t {
                    continue 'next;
                }
                (j, s, i) = (j + i % f * s, s * t, i / f);
            }
            out[j] = x;
        }
    }
    out
}

/// What `H` carries out of `dims`, made ready once for a run with no jumps, which looks often.
pub(super) struct Edge {
    /// The levels it carries out.
    pub rows: Vec<usize>,
    /// The ways out, in the order of where they lead.
    pub ways: Vec<Way>,
    /// The largest number each term has there.
    most: Vec<f64>,
}

/// Term `k` takes the level `rows[from]` to the place `to`, outside in the parts whose bits `out` has, with the number `z`.
pub(super) struct Way {
    pub to: usize,
    pub out: u64,
    pub from: usize,
    pub k: usize,
    pub z: C,
}

impl Edge {
    pub(super) fn new(p: &Prog, dims: &[usize]) -> Self {
        let (to, mut e) = (big(p, dims), Edge { rows: vec![], ways: vec![], most: vec![0.0; p.h.len()] });
        let steps: Vec<usize> = (0..dims.len()).map(|q| dims[q + 1..].iter().product()).collect();
        // the growing parts each term raises, by how much
        let raised = |k| (0..dims.len()).filter(|&q| grows(p, q)).map(move |q| (q, climb(p, k, false, q)));
        let ups: Vec<Vec<_>> =
            p.h.iter().map(std::slice::from_ref).map(|k| raised(k).filter(|u| u.1 > 0).collect()).collect();
        for i in 0..dims.iter().product() {
            let at = |q: usize| i / steps[q] % dims[q];
            for (k, _) in ups.iter().enumerate().filter(|(_, u)| u.iter().any(|&(q, w)| at(q) + w >= dims[q])) {
                // the places the term takes level i to, one factor after another
                let mut ends = vec![((0..dims.len()).map(at).collect::<Vec<_>>(), C::from(1.0))];
                for &(q, l) in &p.h[k].f {
                    let hit = |x: usize| match &p.loc[l] {
                        Loc::Band { off, vals } if x as isize + off == at(q) as isize => vals.get(x).copied(),
                        Loc::Full { d, vals } if x < *d => Some(vals[x * d + at(q)]),
                        _ => None,
                    };
                    let hits: Vec<(usize, C)> = (0..to[q]).filter_map(|x| Some((x, hit(x)?))).collect();
                    let put = |(a, z): (Vec<usize>, C)| {
                        let one = move |&(x, y): &(usize, C)| {
                            let mut a = a.clone();
                            a[q] = x;
                            (a, z * y)
                        };
                        hits.iter().filter(|h| h.1 != C::default()).map(one).collect::<Vec<_>>()
                    };
                    ends = ends.into_iter().flat_map(put).collect();
                }
                for (a, z) in ends {
                    let out = (0..a.len()).filter(|&q| a[q] >= dims[q]).map(|q| 1 << q).sum();
                    if out > 0 {
                        if e.rows.last() != Some(&i) {
                            e.rows.push(i);
                        }
                        e.most[k] = e.most[k].max(z.norm());
                        let to = a.iter().zip(&to).fold(0, |s, (a, n)| s * n + a);
                        e.ways.push(Way { to, out, from: e.rows.len() - 1, k, z });
                    }
                }
            }
        }
        e.ways.sort_by_key(|w| w.to);
        e
    }

    /// How fast the cut error grows, `2 |Q H v|` by batch entry, where `c` are the numbers of `H` and `v`, of size 1, is given
    /// at `rows` alone, (batch, rows, r). And the square of `|Q H v|` by the part it leaks through.
    pub(super) fn leak(&self, c: &[C], b: usize, v: &[C], parts: usize) -> (Vec<f64>, Vec<f64>) {
        let (m, mut part) = (v.len() / b, vec![0.0; parts]);
        let r = m / self.rows.len();
        let one = |(j, v): (usize, &[C])| {
            let mut sum = 0.0;
            for w in self.ways.chunk_by(|a, b| a.to == b.to) {
                let col = |i: usize| w.iter().map(|w| c[w.k * b + j] * w.z * v[w.from * r + i]).sum::<C>().norm_sqr();
                let x: f64 = (0..r).map(col).sum();
                sum += x;
                part.iter_mut().enumerate().filter(|(q, _)| w[0].out >> q & 1 == 1).for_each(|(_, p)| *p += x);
            }
            2.0 * sum.sqrt()
        };
        (v.chunks(m).enumerate().map(one).collect(), part)
    }

    /// How much the terms that carry levels out do per unit time, at most, for the fastest batch entry.
    pub(super) fn speed(&self, c: &[C], b: usize) -> f64 {
        let one = |j: usize| self.most.iter().enumerate().map(|(k, m)| c[k * b + j].norm() * m).sum();
        (0..b).map(one).fold(0.0, f64::max)
    }
}

/// `X`, `V` and their columns, where `X V†` is `rho` as far as it can leak.
type Pair = (Vec<C>, Vec<C>, usize);

/// How fast the cut error grows for each batch entry, and the part most of it leaks through. With `u = L V`,
/// `(L - L_N) V V† = X V† + V X† + sum u u† - (P u)(P u)†` where `X = -i Q H V - sum (Q L† u + P L† Q u) / 2`,
/// and `|X V†|_1 <= sum |x_j| |v_j|` over the columns: so a column of weight `w` leaks as `w`, not as `sqrt w`.
/// For a `Pair`, where `rho = V V†` is `X = V`, with the terms made ready in `ops`.
fn leak_by<D: Dev>(dev: &D, p: &Prog, dims: &[usize], t: f64, (x, v, r): &Pair, ops: &Ops<D::Op>) -> (Vec<f64>, usize) {
    let (to, r) = (big(p, dims), *r);
    let n = to.iter().product::<usize>() * r;
    // the parts, as bits, that each entry of a block at `to` lies outside `dims` in
    let out: Vec<u64> = (0..n)
        .map(|i| {
            let (mut i, mut m) = (i / r, 0);
            for k in (0..to.len()).rev() {
                m |= u64::from(i % to[k] >= dims[k]) << k;
                i /= to[k];
            }
            m
        })
        .collect();
    let block = |x: &[C]| dev.load(&resize(x, dims, &to, r));
    let (x, v, same) = (block(x), block(v), x == v);
    let run = |terms: &[Term], dag: bool, x: &D::Buf| {
        let mut y = dev.zero(n * p.batch);
        dev.on(&ops.get(terms, &to, || dev.op(p, &to, terms)), &p.coef(terms, t), dag, r, x, &mut y);
        dev.read(&y)
    };
    let cut = |x: &[C], inside: bool| -> Vec<C> {
        x.iter().zip(out.iter().cycle()).map(|(&x, &m)| if (m == 0) == inside { x } else { C::default() }).collect()
    };
    // the squared length of each column of each batch entry
    let cols = |x: &[C]| -> Vec<f64> {
        let mut c = vec![0.0; p.batch * r];
        x.iter().enumerate().for_each(|(i, z)| c[i / n * r + i % r] += z.norm_sqr());
        c
    };
    let mut part = vec![0.0; to.len()];
    let mut weigh = |x: &[C]| {
        for (x, &m) in x.iter().zip(out.iter().cycle()) {
            (0..to.len()).filter(|k| m >> k & 1 == 1).for_each(|k| part[k] += x.norm_sqr());
        }
    };
    let hv = run(&p.h, false, &x);
    weigh(&hv);
    let mut big_x: Vec<C> = cut(&hv, false).iter().map(|h| -C::i() * h).collect();
    let mut rate = vec![0.0; p.batch];
    for l in &p.l {
        let u = run(l, false, &x);
        weigh(&u);
        let uq = cut(&u, false);
        let a = cut(&run(l, true, &dev.load(&u)), false);
        let b = cut(&run(l, true, &dev.load(&uq)), true);
        big_x.iter_mut().zip(a.iter().zip(&b)).for_each(|(x, (a, b))| *x -= (a + b) * 0.5);
        // |Q L X (L V)†| and twice what it has in common with the inside
        let uv = if same { u } else { run(l, false, &v) };
        let (q, p) = (cols(&cut(&uv, false)), cols(&cut(&uv, true)));
        for (k, x) in cols(&uq).into_iter().enumerate() {
            rate[k / r] += (x * q[k]).sqrt() + 2.0 * (x * p[k]).sqrt();
        }
    }
    for (k, (x, v)) in cols(&big_x).into_iter().zip(cols(&dev.read(&v))).enumerate() {
        rate[k / r] += 2.0 * (x * v).sqrt();
    }
    (rate, (0..to.len()).max_by(|&a, &b| part[a].total_cmp(&part[b])).unwrap_or(0))
}

/// Halves the first growing part whose top half holds almost nothing: dropping a chance `q` costs at most
/// `2 sqrt(q) + 2 q` of trace distance, and that must stay under `small`. Gives the new sizes, `v` at them with its
/// total chance kept, and the cost.
pub(super) fn shrink(p: &Prog, dims: &[usize], r: usize, v: &[C], small: f64) -> Option<(Vec<usize>, Vec<C>, f64)> {
    let n = dims.iter().product::<usize>() * r;
    (0..dims.len()).filter(|&k| grows(p, k) && dims[k] >= 4).find_map(|k| {
        let mut to = dims.to_vec();
        to[k] = dims[k].div_ceil(2);
        let mut w = resize(v, dims, &to, r);
        let m = w.len() / (v.len() / n);
        let (a, b) = (norms(v, n), norms(&w, m));
        // the rows cut, added up on their own: a - b would lose what is under rounding of the total
        let step = dims[k + 1..].iter().product::<usize>() * r;
        let cut = |x: &[C]| {
            x.iter().enumerate().filter(|(i, _)| i / step % dims[k] >= to[k]).map(|(_, z)| z.norm_sqr()).sum()
        };
        let cost = v.chunks(n).map(cut).map(|q: f64| 2.0 * q.sqrt() + 2.0 * q).fold(0.0, f64::max);
        (cost <= small).then(|| {
            for (w, (a, b)) in w.chunks_mut(m).zip(a.iter().zip(&b)) {
                let s = (a / b).sqrt();
                w.iter_mut().for_each(|w| *w *= s);
            }
            (to, w, cost)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlay_core::{Cpu, Job, Out};
    use std::f64::consts::PI;

    /// `u (a + a†)` on one mode
    fn push(dims: usize, cap: usize, u: f64) -> Prog {
        let sq = |i: usize| C::from((i as f64).sqrt());
        Prog {
            dims: vec![dims],
            cap: vec![cap],
            batch: 1,
            loc: vec![
                Loc::Band { off: 1, vals: (1..=cap).map(sq).collect() },
                Loc::Band { off: -1, vals: (0..cap).map(sq).collect() },
            ],
            h: vec![Term { f: vec![(0, 0)], tape: vec![(0, 0)] }, Term { f: vec![(0, 1)], tape: vec![(0, 0)] }],
            num: vec![u],
            ..Default::default()
        }
    }

    /// `amp exp(-(t - t0)^2 / (2 s^2))` as a tape, its numbers added to `num`
    fn gauss(num: &mut Vec<f64>, amp: f64, t0: f64, s: f64) -> Vec<(u8, u32)> {
        let k = num.len() as u32;
        num.extend([-t0, 2.0, -0.5 / (s * s), amp]);
        vec![(1, 0), (0, k), (2, 0), (0, k + 1), (5, 0), (0, k + 2), (3, 0), (8, 0), (0, k + 3), (3, 0)]
    }

    fn coherent(d: usize, a: C) -> Vec<C> {
        let mut v = vec![C::from((-a.norm_sqr() / 2.0).exp())];
        (1..d).for_each(|n| v.push(v[n - 1] * a / (n as f64).sqrt()));
        v
    }

    /// The trace distance from the last state of `out`, pure, to `w` at sizes `to`
    fn far(out: &Out, to: &[usize], w: &[C]) -> f64 {
        assert_eq!(out.r[0][0], 1);
        let o: C = resize(&out.v[0][0], &out.dims[0][0], to, 1).iter().zip(w).map(|(a, b)| a.conj() * b).sum();
        (1.0 - o.norm_sqr()).max(0.0).sqrt()
    }

    /// `k (a² + a†²)` on one mode
    fn squeeze(dims: usize, cap: usize, k: f64) -> Prog {
        let mut p = push(dims, cap, k);
        let two = |i: usize| C::from(((i * (i + 1)) as f64).sqrt());
        p.loc = vec![
            Loc::Band { off: 2, vals: (1..=cap).map(two).collect() },
            Loc::Band { off: -2, vals: (0..cap).map(|i| C::from(((i * i.saturating_sub(1)) as f64).sqrt())).collect() },
        ];
        p
    }

    fn run(p: &Prog, v0: &[C], t: &[f64]) -> Result<Out, Err> {
        faer::set_global_parallelism(faer::Par::rayon(8));
        crate::flow(&Cpu, &Job { p, v0, r0: 1, t, tol: 1e-5, keep: false })
    }

    /// The empty state at size `d`
    fn empty(d: usize) -> Vec<C> {
        (0..d).map(|i| C::from(f64::from(u8::from(i == 0)))).collect()
    }

    #[test]
    fn a_cut_that_costs_less_than_rounding_in_the_total_is_still_counted() {
        // 2 (a + a†) from |0> to t = 4 ends coherent at -8i; its cut rows weigh less than 1e-16 of the total
        let (d, tol) = (200, 1e-10);
        let p = push(1, d, 2.0);
        let out = crate::flow(&Cpu, &Job { p: &p, v0: &empty(1), r0: 1, t: &[0.0, 4.0], tol, keep: false }).unwrap();
        let (v, w) = (resize(&out.v[0][0], &out.dims[0][0], &[d], 1), coherent(d, C::new(0.0, -8.0)));
        let o: C = v.iter().zip(&w).map(|(a, b)| a.conj() * b).sum();
        let e = v.iter().zip(&w).map(|(a, b)| (a * o / o.norm() - b).norm_sqr()).sum::<f64>().sqrt();
        assert!(e < 10.0 * tol, "{e} at {:?}", out.dims);
    }

    #[test]
    fn a_pulse_from_the_empty_mode_grows() {
        // gauss(10, 1)(a + a†), nothing at either end of the run: the mode ends coherent at -i sqrt(2 pi)
        let mut p = push(1, 64, 0.0);
        let g = gauss(&mut p.num, 1.0, 10.0, 1.0);
        p.h.iter_mut().for_each(|k| k.tape = g.clone());
        let out = run(&p, &empty(1), &[0.0, 20.0]).unwrap();
        let d = far(&out, &[64], &coherent(64, C::new(0.0, -(2.0 * PI).sqrt())));
        assert!(d < 1e-5, "{d} at {:?}", out.dims);
    }

    #[test]
    fn a_pulsed_swap_grows_the_empty_mode() {
        // 2 gauss(5, 0.5)(a† b + a b†) turns by sqrt(2 pi): a at alpha 3 and b empty go to 3 cos and -3i sin
        let mut p = push(40, 60, 0.0);
        let g = gauss(&mut p.num, 2.0, 5.0, 0.5);
        (p.dims, p.cap) = (vec![40, 1], vec![60, 60]);
        p.h = vec![Term { f: vec![(0, 1), (1, 0)], tape: g.clone() }, Term { f: vec![(0, 0), (1, 1)], tape: g }];
        let out = run(&p, &coherent(40, C::from(3.0)), &[0.0, 10.0]).unwrap();
        let (c, s) = ((2.0 * PI).sqrt().cos(), (2.0 * PI).sqrt().sin());
        let (a, b) = (coherent(60, C::from(3.0 * c)), coherent(60, C::new(0.0, -3.0 * s)));
        let w: Vec<C> = a.iter().flat_map(|x| b.iter().map(move |y| x * y)).collect();
        let d = far(&out, &[60, 60], &w);
        assert!(d < 1e-5 && out.dims[0][0][1] > 1, "{d} at {:?}", out.dims);
    }

    #[test]
    fn a_weak_pulse_still_grows() {
        // 0.02 sin²(pi t / 10)(a + a†), nothing at either end: from |0> at 2 levels to coherent at -0.1i
        let mut p = push(2, 64, 0.0);
        p.num = vec![PI / 10.0, 2.0, 0.02];
        let tape = vec![(0, 0), (1, 0), (3, 0), (6, 0), (0, 1), (5, 0), (0, 2), (3, 0)];
        p.h.iter_mut().for_each(|k| k.tape = tape.clone());
        let out = run(&p, &empty(2), &[0.0, 10.0]).unwrap();
        let d = far(&out, &[64], &coherent(64, C::new(0.0, -0.1)));
        assert!(d < 1e-5, "{d} at {:?}", out.dims);
    }

    #[test]
    fn squeezing_from_the_empty_mode_grows() {
        // a² raises by 2, so 1 level must look 2 ahead
        let want = run(&squeeze(160, 160, 0.3), &empty(160), &[0.0, 1.0]).unwrap();
        let out = run(&squeeze(1, 160, 0.3), &empty(1), &[0.0, 1.0]).unwrap();
        let d = far(&out, &[160], &want.v[0][0]);
        assert!(d < 1e-5 && out.dims[0][0][0] > 1, "{d} at {:?}", out.dims);
    }

    #[test]
    fn squeezing_with_no_room_is_full() {
        // it needs about 70 levels here; odd levels stay empty, so the leak must be seen two above
        match run(&squeeze(1, 16, 0.3), &empty(1), &[0.0, 1.0]) {
            Err(Err::Full { part, .. }) => assert_eq!(part, 0),
            x => panic!("{x:?}"),
        }
    }

    #[test]
    fn the_leak_of_a_push_is_exact() {
        // Etienney, Robin and Rouchon, eq. 29: |[H - H_N, rho]|_1 = 2 |u| sqrt(N) |<N - 1|psi>| for a pure state
        let p = push(10, 40, 0.7);
        let v: Vec<C> = (0..10).map(|i| C::new(1.0 / (i + 1) as f64, 0.3)).collect();
        let s = v.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
        let v: Vec<C> = v.iter().map(|x| x / s).collect();
        let leak = |p: &Prog| {
            let ops = Ops { all: &crate::Shared::default(), mine: Default::default() };
            leak_by(&Cpu, p, &[10], 0.0, &(v.clone(), v.clone(), 1), &ops)
        };
        let (e, k) = leak(&p);
        assert!((e[0] - 2.0 * 0.7 * 10f64.sqrt() * v[9].norm()).abs() < 1e-12 && k == 0, "{e:?}");
        // gain sqrt(g) a† and no H: |Q u| = sqrt(g N) |psi_N-1|, X = -g N psi_N-1 |N-1> / 2
        let (g, mut p) = (0.3f64, push(10, 40, 0.0));
        p.l = vec![vec![Term { f: vec![(0, 1)], tape: vec![(0, 1)] }]];
        p.num.push(g.sqrt());
        let (q, pu) = (
            (g * 10.0).sqrt() * v[9].norm(),
            g.sqrt() * (1..10).map(|i| i as f64 * v[i - 1].norm_sqr()).sum::<f64>().sqrt(),
        );
        let e = leak(&p).0[0];
        assert!((e - g * 10.0 * v[9].norm() - q * q - 2.0 * q * pu).abs() < 1e-12, "{e}");
    }

    #[test]
    fn the_edge_of_two_modes_leaks_as_their_whole_h() {
        // a b + a† b† and a drive on a, from 5 by 4 levels: the table against H on more levels
        let (mut p, f) = (push(5, 20, 0.7), |q, l, x| Term { f: vec![(0, q), (1, l)], tape: vec![(0, x)] });
        (p.dims, p.cap) = (vec![5, 4], vec![20, 20]);
        p.h.extend([f(0, 0, 1), f(1, 1, 1)]);
        p.num.push(0.3);
        let v: Vec<C> = (0..20).map(|i| C::new((i % 7) as f64 - 3.0, (i % 3) as f64) / 10.0).collect();
        let s = v.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
        let v: Vec<C> = v.iter().map(|x| x / s).collect();
        let ops = Ops { all: &crate::Shared::default(), mine: Default::default() };
        let (want, _) = leak_by(&Cpu, &p, &p.dims, 0.0, &(v.clone(), v.clone(), 1), &ops);
        let e = Edge::new(&p, &p.dims);
        let near: Vec<C> = e.rows.iter().map(|&i| v[i]).collect();
        let (got, part) = e.leak(&p.coef(&p.h, 0.0), 1, &near, 2);
        assert!(
            e.rows.len() == 8 && (got[0] - want[0]).abs() < 1e-12 && part[0] > part[1],
            "{got:?} {want:?} {part:?}"
        );
    }

    #[test]
    fn a_push_to_40_photons_matches_120_levels() {
        // from the empty mode for time 2: |alpha|^2 = 4 u^2 = 40 photons. The same bytes on 1 and 8 threads
        let (u, t) = (10f64.sqrt(), [0.0, 2.0]);
        let go = |n| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
                .install(|| run(&push(4, 120, u), &empty(4), &t))
        };
        let (a, b) = (go(1).unwrap(), go(8).unwrap());
        assert!(a.dims == b.dims && a.v == b.v && a.r[0][0] == 1);
        let want = run(&push(120, 120, u), &empty(120), &t).unwrap();
        let dims = &a.dims[0][0];
        let o: C = resize(&a.v[0][0], dims, &[120], 1).iter().zip(&want.v[0][0]).map(|(a, b)| a.conj() * b).sum();
        assert!((40..120).contains(&dims[0]), "{dims:?}");
        assert!((1.0 - o.norm_sqr()).max(0.0).sqrt() < 1e-5, "{o} at {dims:?}");
    }

    #[test]
    fn a_push_seen_only_mid_step_still_grows() {
        // in 2 levels e (a + a†) is e x, which brings |0> back at t = pi / e. In truth the mode ends coherent at -i pi
        let e = 0.5;
        let out = run(&push(2, 64, e), &empty(2), &[0.0, std::f64::consts::PI / e]).unwrap();
        let a = C::new(0.0, -std::f64::consts::PI);
        let mut w = vec![C::from((-a.norm_sqr() / 2.0).exp())];
        (1..out.dims[0][0][0]).for_each(|n| w.push(w[n - 1] * a / (n as f64).sqrt()));
        let o: C = out.v[0][0].iter().zip(&w).map(|(x, y)| x.conj() * y).sum();
        assert!((1.0 - o.norm_sqr()).max(0.0).sqrt() < 1e-5, "{o} at {:?}", out.dims);
    }

    /// What lowers a part does not raise it, also not through `L† L`, unless the jump is a sum.
    #[test]
    fn loss_does_not_raise() {
        let mut p = push(8, 16, 0.2);
        let shift = |by: usize| (0..256).map(move |i| C::from(f64::from(u8::from(i % 16 == i / 16 + by))));
        p.loc.push(Loc::Full { d: 16, vals: shift(2).collect() });
        let t = |l: &[usize]| l.iter().map(|&l| Term { f: vec![(0, l)], tape: vec![(0, 1)] }).collect::<Vec<_>>();
        let one = Term { f: vec![], tape: vec![(0, 1)] };
        for (l, n) in [(t(&[0]), 0), (t(&[1]), 1), (t(&[2]), 0), (t(&[0, 2]), 1), ([t(&[0]), vec![one]].concat(), 1)] {
            assert_eq!(climb(&p, &l, true, 0), n, "{l:?}");
        }
    }

    /// A two-photon drive with two-photon loss, a mode that warms up to 2 photons and van der Pol, from 1 level at 51
    /// times: about a right size, and about the steps of a run fixed at the size it ends with.
    #[test]
    fn a_mode_that_sizes_itself_takes_the_steps_of_a_fixed_one() {
        let cap = 128;
        let band = |off: isize, f: &dyn Fn(f64) -> f64| Loc::Band {
            off,
            vals: (0..cap)
                .map(|i| C::from(if i as isize + off < cap as isize { f(i as f64).max(0.0).sqrt() } else { 0.0 }))
                .collect(),
        };
        let (a, up, n) = (band(1, &|i| i + 1.0), band(-1, &|i| i), band(0, &|i| i * i));
        let (aa, uu) = (band(2, &|i| (i + 1.0) * (i + 2.0)), band(-2, &|i| i * (i - 1.0)));
        let t = |l: usize, c: u32| Term { f: vec![(0, l)], tape: vec![(0, c)] };
        let two = (
            vec![t(3, 0), t(4, 0)],
            vec![vec![t(3, 1)], vec![t(0, 2)]],
            vec![1.0, 0.5f64.sqrt(), 0.1f64.sqrt()],
            5.0,
            30,
        );
        let warm = (vec![t(2, 0)], vec![vec![t(0, 1)], vec![t(1, 2)]], vec![1.0, 1.5f64.sqrt(), 1.0], 10.0, 60);
        // van der Pol: gain, and loss of pairs
        let pol = (vec![t(2, 0)], vec![vec![t(1, 0)], vec![t(3, 1)]], vec![1.0, 0.2f64.sqrt()], 20.0, 30);
        let loc = vec![a, up, n, aa, uu];
        for (h, l, num, end, fixed) in [two, warm, pol] {
            let times: Vec<f64> = (0..51).map(|i| end * i as f64 / 50.0).collect();
            let steps = |d: usize, cap: usize| {
                let (loc, h, l, num) = (loc.clone(), h.clone(), l.clone(), num.clone());
                let p = Prog { dims: vec![d], cap: vec![cap], batch: 1, loc, h, l, num, ..Default::default() };
                let o = run(&p, &empty(d), &times).unwrap();
                (o.steps, o.dims[0][0][0])
            };
            let (auto, d) = steps(1, cap);
            let right = steps(d, d).0;
            assert!(2 * d <= 3 * fixed && 2 * auto <= 3 * right, "{auto} steps to {d} levels, {right} fixed there");
        }
    }

    #[test]
    fn random_jumps_on_an_empty_mode_match_a_big_fixed_size() {
        // H = n and one jump of up to three of 1, a, a†, n, a², a†², with weights from -0.3 to 0.3, from |0> at 1 level
        let (d, mut seed) = (60, 7u64);
        let mut rand = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let s = |i: usize| C::from((i as f64).sqrt());
        let band = |off: isize, f: &dyn Fn(usize) -> C| Loc::Band {
            off,
            vals: (0..d).map(|i| if (i as isize + off) < d as isize { f(i) } else { C::default() }).collect(),
        };
        let loc = vec![
            band(0, &|_| C::from(1.0)),
            band(1, &|i| s(i + 1)),
            band(-1, &s),
            band(0, &|i| C::from(i as f64)),
            band(2, &|i| s((i + 1) * (i + 2))),
            band(-2, &|i| s(i * i.saturating_sub(1))),
        ];
        // first a + 1, whose L† L = n + a + a† + 1 raises though L does not
        for case in 0..13 {
            let (mut num, mut l) = (vec![1.0], vec![]);
            for k in 0..6 {
                if case == 0 && (k == 0 || k == 1) || case > 0 && rand() < 0.5 {
                    l.push(Term { f: vec![(0, k)], tape: vec![(0, num.len() as u32)] });
                    // what raises kept weak, so that the mode stays well inside 60 levels
                    let w = if k == 2 || k == 5 { 0.2 } else { 0.6 };
                    num.push(if case == 0 { 1.0 } else { w * rand() - w / 2.0 });
                }
            }
            let h = vec![Term { f: vec![(0, 3)], tape: vec![(0, 0)] }];
            let p = |n| Prog {
                dims: vec![n],
                cap: vec![d],
                batch: 1,
                loc: loc.clone(),
                h: h.clone(),
                l: vec![l.clone()],
                num: num.clone(),
                ..Default::default()
            };
            let b = run(&p(d), &empty(d), &[0.0, 1.0]).unwrap_or_else(|e| panic!("{e:?} for {l:?} {num:?}"));
            let a = run(&p(1), &empty(1), &[0.0, 1.0])
                .unwrap_or_else(|e| panic!("{e:?} for {l:?} {num:?} vs {:?}", b.dims));
            let (ra, rb) = (a.r[0][0], b.r[0][0]);
            let va = resize(&a.v[0][0], &a.dims[0][0], &[d], ra);
            let x: Vec<C> = (0..d * (ra + rb))
                .map(|i| {
                    let (row, j) = (i / (ra + rb), i % (ra + rb));
                    if j < ra {
                        va[row * ra + j]
                    } else {
                        b.v[0][0][row * rb + j - ra]
                    }
                })
                .collect();
            let e = crate::tn(&x, d, ra + rb, &|j| (j, if j < ra { 1.0 } else { -1.0 })).unwrap() / 2.0;
            assert!(e < 2e-5, "{e} at {:?} for {l:?} {num:?}", a.dims);
        }
    }

    #[test]
    fn an_emptying_mode_ends_smaller() {
        // coherent alpha = 3 in 30 levels with room for 60, and loss 1 for time 12
        let mut p = push(30, 60, 0.0);
        (p.h, p.l) = (vec![], vec![vec![Term { f: vec![(0, 0)], tape: vec![(0, 0)] }]]);
        p.num = vec![1.0];
        let mut v = vec![C::from((-4.5f64).exp())];
        (1..30).for_each(|n| v.push(v[n - 1] * 3.0 / (n as f64).sqrt()));
        let out = run(&p, &v, &[0.0, 12.0]).unwrap();
        assert!(out.dims[0][0][0] < 30, "{:?}", out.dims);
    }

    #[test]
    fn a_push_with_no_room_is_full_before_the_photons_pass_8() {
        // a qubit, then u (a + a†) on a mode with room for 8: the photons pass 8 at t = sqrt(8)
        let mut p = push(4, 8, 1.0);
        (p.dims, p.cap) = (vec![2, 4], vec![2, 8]);
        p.h.iter_mut().for_each(|k| k.f[0].0 = 1);
        match run(&p, &empty(8), &[0.0, 9.0]) {
            Err(Err::Full { part, t }) => assert!(part == 1 && t < 8f64.sqrt(), "{t}"),
            x => panic!("{x:?}"),
        }
    }

    #[test]
    fn columns_ahead_tell_a_rank_that_runs_away_from_one_that_settles() {
        let past = |held: &[(f64, usize)], end: f64| (1..=held.len()).find(|&i| ahead(&held[..i], end) > 500.0);
        // 12 qubits with loss, 561 columns at 0.42 of 1: known once the first jumps count
        assert_eq!(past(&[(0.01, 16), (0.05, 16), (0.07, 21), (0.1, 171), (0.13, 202)], 1.0), Some(4));
        // two cavities and a qubit, 103 columns at most, falling from 8 of 20 on
        let held = [(0.0125, 7), (0.025, 12), (0.2, 21), (0.39, 25), (0.76, 40), (1.5, 60), (7.6, 103), (8.7, 91)];
        assert_eq!(past(&held, 20.0), None);
        assert_eq!(ahead(&[(1.0, 5), (2.0, 5)], 1e6), 5.0);
    }
}
