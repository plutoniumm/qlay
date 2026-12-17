use crate::{Dev, Loc, Prog, Term, C};
use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};
use rayon::prelude::*;
use std::ops::Mul;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

/// 64-bit, on the CPU, on every core once a block is large.
pub struct Cpu;

impl Cpu {
    /// The bytes `op` takes for `terms` at `dims` when it merges them, from sizes alone, or 0 when it walks: when
    /// merging costs more memory than two (D, D) states (and 1/16 of `MERGED` is always allowed, but never over 1/4
    /// of it), or more work than the walk, as a product of several Full factors has a row's worth of each in every
    /// row. A caller can plan from it how many runs go side by side.
    pub fn merged_bytes(p: &Prog, dims: &[usize], terms: &[Term]) -> usize {
        let d: usize = dims.iter().product();
        // a factor's widest row of nonzeros, and what the walk pays for each number it makes
        let wide = |f: &(usize, usize)| match &p.loc[f.1] {
            Loc::Full { d: m, vals } => {
                let n = dims[f.0];
                (0..n).map(|i| vals[i * m..][..n].iter().filter(|v| **v != C::default()).count()).max().unwrap_or(0)
            }
            Loc::Band { .. } => 1,
        };
        let cost = |f: &(usize, usize)| if matches!(p.loc[f.1], Loc::Full { .. }) { dims[f.0] } else { 1 };
        let add = usize::saturating_add;
        let each: Vec<usize> = terms.iter().map(|t| t.f.iter().map(wide).fold(d, usize::saturating_mul)).collect();
        let kept = groups(terms).iter().map(|g| g.iter().map(|&k| each[k]).fold(0, add).min(d * d)).fold(0, add);
        let each = each.into_iter().fold(0, add);
        let work: usize = terms.iter().map(|t| d * t.f.iter().map(cost).sum::<usize>().max(1)).sum();
        // bytes: each term's own entries, then the pattern, places and values of two merged matrices for each part
        let bytes = (56 + 64 * p.batch).saturating_mul(kept).saturating_add(each.saturating_mul(24));
        let fits = bytes <= (32 * d * d).clamp(MERGED >> 4, MERGED >> 2);
        if kept <= work && fits {
            bytes
        } else {
            0
        }
    }
}

/// Work is cut into fixed pieces of at least this many elements, so that no sum depends on the thread count
/// and small blocks stay on one thread. Tests use tiny pieces to cross every boundary.
const CH: usize = if cfg!(test) { 16 } else { 1 << 16 };
/// The fewest rows in one piece of a faer product.
const ROWS: usize = if cfg!(test) { 5 } else { 64 };
/// The bytes the merged matrices of the process are planned for, far under a job's 16 GB. One alone stays under 2
/// states of the whole space, or 1/16 of this, and under 1/4 of it.
const MERGED: usize = 1 << 30;
/// The bytes of the merged matrices alive now: only counted, never part of the choice, so that no answer depends on
/// what else runs.
static HELD: AtomicUsize = AtomicUsize::new(0);
const ONE: C = C::new(1.0, 0.0);
/// Numbers in a block that stays in a core's cache beside the few others a step needs.
const CACHE: usize = 1 << 13;

/// `y += c(s) O x`, or with `O†`, on one part: `x` and `y` are (left, d, w), and `s` is where a (d, w) slab starts.
/// `O` is the top-left (d, d) block of the `Loc`. Fixed chunks of whole rows, or of one row when rows are longer.
fn factor(o: &Loc, dag: bool, d: usize, w: usize, x: &[C], y: &mut [C], c: impl Fn(usize) -> C + Sync) {
    let ch = if w < CH { CH / w * w } else { CH };
    // the nonzeros of a full matrix by output row, found once: most of them are nearly empty on a large part
    let full: Vec<Vec<(usize, C)>> = match o {
        Loc::Band { .. } => vec![],
        Loc::Full { d: m, vals } => {
            let at = |i: usize, j: usize| if dag { vals[j * m + i].conj() } else { vals[i * m + j] };
            let row = |i| (0..d).map(|j| (j, at(i, j))).filter(|e| e.1 != C::default()).collect();
            (0..d).map(row).collect()
        }
    };
    y.par_chunks_mut(ch).enumerate().for_each(|(k, mut y)| {
        let mut g = k * ch;
        while !y.is_empty() {
            // rows i.. of the slab at s from column q: whole rows to the slab's end, or a piece of one row
            let (s, i, q) = (g - g % (d * w), g / w % d, g % w);
            let len = if q > 0 || y.len() < w { (w - q).min(y.len()) } else { ((d - i) * w).min(y.len()) };
            let (n, (seg, rest)) = (len.min(w), std::mem::take(&mut y).split_at_mut(len));
            let (x, c) = (&x[s..][..d * w], c(s));
            match o {
                Loc::Band { off, vals } => {
                    // output row i reads row i + e, for the rows where that exists
                    let e = if dag { -off } else { *off };
                    let (lo, hi) = (i.max((-e).max(0) as usize), (i + len / n).min((d as isize - e).max(0) as usize));
                    if lo < hi {
                        let j = (lo as isize + e) as usize;
                        let v = if dag { &vals[j..] } else { &vals[lo..] };
                        let rows = seg[(lo - i) * n..(hi - i) * n].chunks_mut(n).zip(x[j * w + q..].chunks(w)).zip(v);
                        for ((y, x), v) in rows {
                            let v = c * if dag { v.conj() } else { *v };
                            y.iter_mut().zip(x).for_each(|(y, x)| *y += v * x);
                        }
                    }
                }
                Loc::Full { .. } => {
                    for (y, row) in seg.chunks_mut(n).zip(&full[i..]) {
                        for &(j, v) in row {
                            let v = c * v;
                            y.iter_mut().zip(&x[j * w + q..]).for_each(|(y, x)| *y += v * x);
                        }
                    }
                }
            }
            (y, g) = (rest, g + len);
        }
    });
}

/// `y = a b`, row-major with `a` (n, k) and `b` (k, m), by faer on fixed chunks of rows.
fn prod(y: &mut [C], a: &[C], b: &[C], k: usize, m: usize) {
    let (rows, b) = ((CH / k.max(m)).max(ROWS), MatRef::from_row_major_slice(b, k, m));
    y.par_chunks_mut(rows * m).zip(a.par_chunks(rows * k)).for_each(|(y, a)| {
        let n = y.len() / m;
        let (y, a) = (MatMut::from_row_major_slice_mut(y, n, m), MatRef::from_row_major_slice(a, n, k));
        matmul(y, Accum::Replace, a, b, C::new(1.0, 0.0), Par::Seq);
    });
}

/// Today's walk: `y += sum_k c[k, b] T_k x` (or its mirror), one factor at a time on the block, the last one added
/// straight into `y`. No kron, no (D, D) table.
#[allow(clippy::too_many_arguments)]
fn walk(p: &Prog, dims: &[usize], terms: &[Term], c: &[C], dag: bool, r: usize, x: &[C], y: &mut [C]) {
    let size = dims.iter().product::<usize>() * r;
    let (mut cur, mut next) = (Vec::new(), Vec::new());
    for (k, term) in terms.iter().enumerate() {
        let c = |s: usize| if dag { c[k * p.batch + s / size].conj() } else { c[k * p.batch + s / size] };
        if term.f.is_empty() {
            for (b, (y, x)) in y.chunks_mut(size).zip(x.chunks(size)).enumerate() {
                y.iter_mut().zip(x).for_each(|(y, x)| *y += c(b * size) * x);
            }
        }
        for (n, &(part, loc)) in term.f.iter().enumerate() {
            let (o, d, w) = (&p.loc[loc], dims[part], dims[part + 1..].iter().product::<usize>() * r);
            let x: &[C] = if n == 0 { x } else { &cur };
            if n + 1 < term.f.len() {
                next.clear();
                next.resize(x.len(), C::default());
                factor(o, dag, d, w, x, &mut next, |_| C::new(1.0, 0.0));
                std::mem::swap(&mut cur, &mut next);
            } else {
                factor(o, dag, d, w, x, y, c);
            }
        }
    }
}

/// Terms made ready once: merged into sparse matrices, or kept for the walk when merging would cost more.
#[allow(clippy::large_enum_variant)] // few of them, each made once
pub enum Op {
    /// The locs and batch of the program, the sizes and the terms.
    Walk(Prog, Vec<usize>, Vec<Term>),
    Merged(Merged),
}

/// The terms merged into sparse matrices: one for all still terms, and one for each number that moves with time, which
/// only scales it.
pub struct Merged {
    d: usize,
    batch: usize,
    parts: Vec<Part>,
    /// the bytes counted in `HELD`, taken off on drop
    bytes: usize,
}

/// The union pattern of some terms, by rows of `T` and of `T†`, with each term's numbers kept so that a new `c`
/// only adds them up again.
struct Part {
    /// its terms by place in the list, and whether they share one number that moves
    of: Vec<usize>,
    moving: bool,
    /// for `T`, then `T†`: where each row starts in `col`, and the columns
    start: [Vec<usize>; 2],
    col: [Vec<u32>; 2],
    /// where each entry of `T†` sits in `T`
    at: Vec<u32>,
    /// each term's (place in `T`, value)
    terms: Vec<Vec<(u32, C)>>,
    /// the last numbers of the terms, and their merged matrix
    last: Mutex<(Vec<C>, Arc<Comp>)>,
}

impl Drop for Merged {
    fn drop(&mut self) {
        HELD.fetch_sub(self.bytes, Relaxed);
    }
}

/// Row `i` of the product of factors `f` at sizes `dims`, as (column, value), without exact zeros.
fn kron(
    p: &Prog,
    dims: &[usize],
    f: &[(usize, usize)],
    i: usize,
    out: &mut Vec<(usize, C)>,
    tmp: &mut Vec<(usize, C)>,
) {
    out.clear();
    out.push((i, C::new(1.0, 0.0)));
    for &(part, loc) in f {
        let (d, s) = (dims[part], dims[part + 1..].iter().product::<usize>());
        let ip = i / s % d;
        std::mem::swap(out, tmp);
        out.clear();
        for &(j, v) in tmp.iter() {
            let j = j - ip * s;
            match &p.loc[loc] {
                Loc::Band { off, vals } => {
                    let jp = ip as isize + off;
                    if (0..d as isize).contains(&jp) && vals[ip] != C::default() {
                        out.push((j + jp as usize * s, v * vals[ip]));
                    }
                }
                Loc::Full { d: m, vals } => {
                    let row = vals[ip * m..][..d].iter().enumerate().filter(|(_, w)| **w != C::default());
                    out.extend(row.map(|(jp, w)| (j + jp * s, v * w)));
                }
            }
        }
    }
}

/// The terms of each `Part`, by place in the list: the still ones, then those of each moving tape.
fn groups(terms: &[Term]) -> Vec<Vec<usize>> {
    let mut of: Vec<Vec<usize>> = vec![vec![]];
    for (k, t) in terms.iter().enumerate() {
        let moving = t.tape.iter().any(|&(o, _)| o == 1 || o == 10);
        let same = || (1..of.len()).find(|&i| terms[of[i][0]].tape == t.tape).unwrap_or(of.len());
        let i = if moving { same() } else { 0 };
        if i == of.len() {
            of.push(vec![]);
        }
        of[i].push(k);
    }
    of
}

impl Merged {
    fn new(p: &Prog, dims: &[usize], terms: &[Term]) -> Merged {
        let parts = groups(terms).into_iter().enumerate().filter(|(_, of)| !of.is_empty());
        let parts = parts.map(|(i, of)| Part::new(p, dims, terms, of, i > 0)).collect();
        Merged { d: dims.iter().product(), batch: p.batch, parts, bytes: 0 }
    }

    /// `y += M x`, or `M† x`, for the merged `M`: one pass over the rows, in fixed chunks of rows with about `CH`
    /// multiply-adds each, four times as many as a block of plain sums, as waiting for another core costs about that.
    fn on(&self, c: &[C], dag: bool, r: usize, x: &[C], y: &mut [C]) {
        let (d, k) = (self.d, dag as usize);
        // each part's matrix, and what it is times in each batch entry
        let part = |q: &Part| {
            let m = q.comp(c, self.batch);
            let f = if let Val::Real(f, _) = m.val[k] { f } else { ONE };
            let s = (0..self.batch).map(|b| if q.moving { c[q.of[0] * self.batch + b] } else { ONE });
            let s: Vec<C> = s.map(|s| f * if dag { s.conj() } else { s }).collect();
            (m, s)
        };
        let parts: Vec<(Arc<Comp>, Vec<C>)> = self.parts.iter().map(part).collect();
        let n: usize = parts.iter().map(|m| m.0.col[k].len()).sum();
        let ch = (4 * CH / (r * n.div_ceil(d).max(1))).max(1) * r;
        for (b, (y, x)) in y.chunks_mut(d * r).zip(x.chunks(d * r)).enumerate() {
            y.par_chunks_mut(ch).enumerate().for_each(|(q, y)| {
                for (m, s) in &parts {
                    let (start, col) = (&m.start[k][q * ch / r..], &m.col[k]);
                    match &m.val[k] {
                        Val::Real(_, v) => rows(start, col, &v[b * col.len()..], x, r, s[b], y),
                        Val::Any(v) => rows(start, col, &v[b * col.len()..], x, r, s[b], y),
                    }
                }
            });
        }
    }
}

/// `y += s M x` for the rows `y` of `r` columns, 8 columns at a time so that the sums stay in registers.
fn rows<T>(start: &[usize], col: &[u32], v: &[T], x: &[C], r: usize, s: C, y: &mut [C])
where
    T: Copy + Mul<C, Output = C>,
{
    let row = |e: &[usize]| v[e[0]..e[1]].iter().zip(&col[e[0]..e[1]]);
    if r == 1 {
        for (y, e) in y.iter_mut().zip(start.windows(2)) {
            *y += s * row(e).fold(C::default(), |a, (&v, &j)| a + v * x[j as usize]);
        }
        return;
    }
    for (y, e) in y.chunks_mut(r).zip(start.windows(2)) {
        for (q, y) in y.chunks_mut(8).enumerate() {
            let mut a = [C::default(); 8];
            if let Ok(y) = <&mut [C; 8]>::try_from(&mut *y) {
                for (&v, &j) in row(e) {
                    let x: &[C; 8] = x[j as usize * r + 8 * q..][..8].try_into().expect("8 columns");
                    a.iter_mut().zip(x).for_each(|(a, &x)| *a += v * x);
                }
                y.iter_mut().zip(a).for_each(|(y, a)| *y += s * a);
                continue;
            }
            for (&v, &j) in row(e) {
                a.iter_mut().zip(&x[j as usize * r + 8 * q..][..y.len()]).for_each(|(a, &x)| *a += v * x);
            }
            y.iter_mut().zip(a).for_each(|(y, a)| *y += s * a);
        }
    }
}

impl Part {
    fn new(p: &Prog, dims: &[usize], terms: &[Term], of: Vec<usize>, moving: bool) -> Part {
        let d: usize = dims.iter().product();
        let (mut start, mut col, mut each) = (vec![0], vec![], vec![vec![]; of.len()]);
        let (mut row, mut a, mut b) = (vec![], vec![], vec![]);
        for i in 0..d {
            row.clear();
            for (k, &t) in of.iter().enumerate() {
                kron(p, dims, &terms[t].f, i, &mut a, &mut b);
                row.extend(a.iter().map(|&(j, v)| (j as u32, k, v)));
            }
            // stable, so each column keeps its terms in order
            row.sort_by_key(|e| e.0);
            for &(j, k, v) in &row {
                if col.len() == start[i] || col.last() != Some(&j) {
                    col.push(j);
                }
                each[k].push((col.len() as u32 - 1, v));
            }
            start.push(col.len());
        }
        // T† by counting the columns of T
        let mut tstart = vec![0; d + 1];
        col.iter().for_each(|&j| tstart[j as usize + 1] += 1);
        (0..d).for_each(|i| tstart[i + 1] += tstart[i]);
        let (mut tcol, mut at, mut fill) = (vec![0; col.len()], vec![0; col.len()], tstart.clone());
        for (i, w) in start.windows(2).enumerate() {
            for (e, &j) in (w[0]..w[1]).zip(&col[w[0]..w[1]]) {
                let j = j as usize;
                (tcol[fill[j]], at[fill[j]]) = (i as u32, e as u32);
                fill[j] += 1;
            }
        }
        Part { of, moving, start: [start, tstart], col: [col, tcol], at, terms: each, last: Default::default() }
    }

    /// The merged matrix for `c`, or for a moving part, whose number scales it later, for ones: the last one again when
    /// the numbers are the last ones. It is built under the lock, so a part holds two at most, while the last one is
    /// still in use.
    fn comp(&self, c: &[C], batch: usize) -> Arc<Comp> {
        let n = self.col[0].len();
        let c = self.of.iter().flat_map(|&k| &c[k * batch..][..batch]).map(|&c| if self.moving { ONE } else { c });
        let mut last = self.last.lock().unwrap();
        if last.0.iter().copied().eq(c.clone()) {
            return last.1.clone();
        }
        let c: Vec<C> = c.collect();
        let mut v = vec![C::default(); batch * n];
        for (t, c) in self.terms.iter().zip(c.chunks(batch)) {
            for (v, c) in v.chunks_mut(n.max(1)).zip(c) {
                t.iter().for_each(|&(e, w)| v[e as usize] += c * w);
            }
        }
        // without the entries that came to exactly zero, as terms that cancel do
        let keep: Vec<bool> = (0..n).map(|e| (0..batch).any(|b| v[b * n + e] != C::default())).collect();
        let mut m = Comp::default();
        for k in 0..2 {
            let (start, col) = (&self.start[k], &self.col[k]);
            let mut at = vec![];
            m.start[k].push(0);
            for w in start.windows(2) {
                for (e, &j) in (w[0]..w[1]).zip(&col[w[0]..w[1]]) {
                    let a = if k == 0 { e } else { self.at[e] as usize };
                    if keep[a] {
                        m.col[k].push(j);
                        at.push(a);
                    }
                }
                m.start[k].push(at.len());
            }
            let all = (0..batch).flat_map(|b| at.iter().map(move |&a| b * n + a)).map(|a| v[a]);
            m.val[k] = match (all.clone().all(|v| v.im == 0.0), all.clone().all(|v| v.re == 0.0)) {
                (true, _) => Val::Real(ONE, all.map(|v| v.re).collect()),
                (_, true) => Val::Real(if k == 0 { C::i() } else { -C::i() }, all.map(|v| v.im).collect()),
                _ => Val::Any(all.map(|v| if k == 0 { v } else { v.conj() }).collect()),
            };
        }
        *last = (c, Arc::new(m));
        last.1.clone()
    }
}

/// The merged matrix for one `c`, by rows of `M` and of `M†`: where each row starts, the columns, and the values
/// (batch, entries).
#[derive(Default)]
struct Comp {
    start: [Vec<usize>; 2],
    col: [Vec<u32>; 2],
    val: [Val; 2],
}

/// The values of a merged matrix: real ones times one number when they are all real or all imaginary, as those of most
/// `H` are, at half the work.
enum Val {
    Real(C, Vec<f64>),
    Any(Vec<C>),
}

impl Default for Val {
    fn default() -> Val {
        Val::Any(vec![])
    }
}

impl Dev for Cpu {
    type Buf = Vec<C>;

    fn bits(&self) -> u32 {
        64
    }

    fn load(&self, x: &[C]) -> Vec<C> {
        x.to_vec()
    }

    fn read(&self, x: &Vec<C>) -> Vec<C> {
        x.clone()
    }

    fn zero(&self, n: usize) -> Vec<C> {
        vec![C::default(); n]
    }

    type Op = Op;

    /// Merges the terms when `merged_bytes` says so.
    fn op(&self, p: &Prog, dims: &[usize], terms: &[Term]) -> Op {
        match Cpu::merged_bytes(p, dims, terms) {
            0 => Op::Walk(
                Prog { loc: p.loc.clone(), batch: p.batch, ..Default::default() },
                dims.to_vec(),
                terms.to_vec(),
            ),
            bytes => {
                HELD.fetch_add(bytes, Relaxed);
                let mut m = Merged::new(p, dims, terms);
                m.bytes = bytes;
                Op::Merged(m)
            }
        }
    }

    fn on(&self, o: &Op, c: &[C], dag: bool, r: usize, x: &Vec<C>, y: &mut Vec<C>) {
        match o {
            Op::Walk(p, dims, terms) => walk(p, dims, terms, c, dag, r, x, y),
            Op::Merged(m) => m.on(c, dag, r, x, y),
        }
    }

    fn cols(&self, d: usize) -> usize {
        (CACHE / d.max(1)).max(1)
    }

    fn axpy(&self, a: &[C], x: &Vec<C>, y: &mut Vec<C>) {
        let n = x.len() / a.len();
        for ((a, x), y) in a.iter().zip(x.chunks(n)).zip(y.chunks_mut(n)) {
            let (y, x) = (y.par_chunks_mut(CH), x.par_chunks(CH));
            y.zip(x).for_each(|(y, x)| {
                if a.im == 0.0 {
                    // a real `a`, as in an integrator's steps, scales both parts alike: half the work
                    y.iter_mut().zip(x).for_each(|(y, x)| (y.re, y.im) = (y.re + a.re * x.re, y.im + a.re * x.im));
                } else {
                    y.iter_mut().zip(x).for_each(|(y, x)| *y += a * x);
                }
            });
        }
    }

    /// In the order of one `axpy` after another, so with the same bytes, but four to a pass over `y`.
    fn sum(&self, w: &[f64], k: &[Vec<C>], y: &mut Vec<C>) {
        let all: Vec<(f64, &Vec<C>)> = w.iter().copied().zip(k).filter(|(w, _)| *w != 0.0).collect();
        y.par_chunks_mut(CH).enumerate().for_each(|(q, y)| {
            let at = q * CH..q * CH + y.len();
            for four in all.chunks(4) {
                if let [(a, s), (b, t), (c, u), (d, v)] = *four {
                    let k = s[at.clone()].iter().zip(&t[at.clone()]).zip(&u[at.clone()]).zip(&v[at.clone()]);
                    for (y, (((s, t), u), v)) in y.iter_mut().zip(k) {
                        y.re = y.re + a * s.re + b * t.re + c * u.re + d * v.re;
                        y.im = y.im + a * s.im + b * t.im + c * u.im + d * v.im;
                    }
                    continue;
                }
                for (w, k) in four {
                    let k = &k[at.clone()];
                    y.iter_mut().zip(k).for_each(|(y, k)| (y.re, y.im) = (y.re + w * k.re, y.im + w * k.im));
                }
            }
        });
    }

    fn mul(&self, m: &Vec<C>, d: usize, r: usize, x: &Vec<C>, y: &mut Vec<C>) {
        for ((m, x), y) in m.chunks(d * d).zip(x.chunks(d * r)).zip(y.chunks_mut(d * r)) {
            prod(y, m, x, d, r);
        }
    }

    fn comb(&self, x: &Vec<C>, r: usize, w: &[C], k: usize) -> Vec<C> {
        let n = x.len() / (w.len() / (r * k));
        let mut y = vec![C::default(); x.len() / r * k];
        for ((x, w), y) in x.chunks(n).zip(w.chunks(r * k)).zip(y.chunks_mut(n / r * k)) {
            prod(y, x, w, r, k);
        }
        y
    }

    /// One partial sum per fixed chunk of rows, added up in order.
    fn gram(&self, x: &Vec<C>, y: &Vec<C>, d: usize, r: usize) -> Vec<C> {
        let rows = (CH / r).max(ROWS) * r;
        let mut g = Vec::with_capacity(x.len() / d * r);
        for (x, y) in x.chunks(d * r).zip(y.chunks(d * r)) {
            let parts: Vec<Vec<C>> = x
                .par_chunks(rows)
                .zip(y.par_chunks(rows))
                .map(|(x, y)| {
                    let (mut g, n) = (vec![C::default(); r * r], x.len() / r);
                    let (x, y) = (MatRef::from_row_major_slice(x, n, r), MatRef::from_row_major_slice(y, n, r));
                    matmul(
                        MatMut::from_row_major_slice_mut(&mut g, r, r),
                        Accum::Replace,
                        x.adjoint(),
                        y,
                        C::new(1.0, 0.0),
                        Par::Seq,
                    );
                    g
                })
                .collect();
            g.extend(
                parts
                    .into_iter()
                    .reduce(|mut a, b| {
                        a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                        a
                    })
                    .unwrap(),
            );
        }
        g
    }

    fn dots(&self, x: &Vec<C>, y: &Vec<C>, d: usize, r: usize) -> Vec<C> {
        let mut g = Vec::with_capacity(x.len() / d);
        for (x, y) in x.chunks(d * r).zip(y.chunks(d * r)) {
            // one column as 8 sums side by side, which the core adds at once
            let w = if r == 1 { 8 } else { r };
            let mut s = vec![C::default(); w];
            for (x, y) in x.chunks(w).zip(y.chunks(w)) {
                s.iter_mut().zip(x).zip(y).for_each(|((s, x), y)| *s += x.conj() * y);
            }
            g.extend(s.chunks(w / r).map(|s| s.iter().sum::<C>()));
        }
        g
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIMS: [usize; 3] = [2, 3, 4];
    const D: usize = 24;
    const B: usize = 2;
    const R: usize = 3;

    /// Numbers in the square [-1, 1) + i [-1, 1) that look random, the same on every run.
    fn rand(n: usize, seed: u64) -> Vec<C> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut f = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        };
        (0..n).map(|_| C::new(f(), f())).collect()
    }

    /// Band -2, 0, 1 and Full on each part, each larger than its part, and every product of them, half listed backwards.
    fn setup() -> (Prog, Vec<C>) {
        let mut seed = 0;
        let mut next = |n| {
            seed += 1;
            rand(n, seed)
        };
        let cap = [3, 5, 6];
        let mut loc = vec![];
        for &n in &cap {
            for off in [-2, 0, 1] {
                loc.push(Loc::Band { off, vals: next(n) });
            }
            loc.push(Loc::Full { d: n, vals: next(n * n) });
        }
        let h = (0..8)
            .flat_map(|mask: usize| {
                (0..4).map(move |kind| {
                    let mut f: Vec<_> =
                        (0..3).filter(|p| (mask >> p) & 1 == 1).map(|p| (p, 4 * p + (kind + p) % 4)).collect();
                    if kind % 2 == 1 {
                        f.reverse();
                    }
                    Term { f, tape: vec![] }
                })
            })
            .collect::<Vec<_>>();
        let c = next(h.len() * B);
        (Prog { dims: DIMS.to_vec(), cap: cap.to_vec(), batch: B, loc, h, ..Default::default() }, c)
    }

    /// Equal to 1e-12 of the larger size.
    fn close(a: &[C], b: &[C]) {
        assert_eq!(a.len(), b.len());
        let scale = b.iter().map(|b| b.norm()).fold(1.0, f64::max);
        let e = a.iter().zip(b).map(|(a, b)| (a - b).norm()).fold(0.0, f64::max);
        assert!(e < 1e-12 * scale, "off by {e} at scale {scale}");
    }

    /// The walk and the merged matrix for `p.h`.
    fn ops(p: &Prog) -> [Op; 2] {
        [Op::Walk(p.clone(), p.dims.clone(), p.h.clone()), Op::Merged(Merged::new(p, &p.dims, &p.h))]
    }

    /// On random programs the merged matrix gives what the walk gives: batches, both ways, r from 1 to 500, a wide
    /// part and parts of one level, terms with no factor, and a new `c` after the last one.
    #[test]
    fn merged_is_the_walk() {
        let mut seed = 200;
        let mut next = |n| {
            seed += 1;
            rand(n, seed)
        };
        let shapes = [
            (vec![3, 1], vec![4, 2], 2, 1),
            (vec![40], vec![40], 1, 7),
            (vec![2, 5, 1], vec![2, 6, 1], 3, 500),
            (vec![1], vec![1], 1, 2),
            (vec![6, 2], vec![6, 2], 2, 3),
        ];
        for (dims, cap, batch, r) in shapes {
            let mut loc = vec![];
            for &n in &cap {
                for off in [-1, 0, 2] {
                    loc.push(Loc::Band { off, vals: next(n) });
                }
                loc.push(Loc::Full { d: n, vals: next(n * n) });
            }
            let f = |k: usize| {
                (0..dims.len()).filter(move |p| !(k + p).is_multiple_of(3)).map(move |p| (p, 4 * p + (7 * k + p) % 4))
            };
            let terms: Vec<Term> = (0..12).map(|k| Term { f: f(k).collect(), tape: vec![] }).collect();
            let p = Prog { dims: dims.clone(), cap, batch, loc, ..Default::default() };
            let n = batch * dims.iter().product::<usize>() * r;
            let (x, y, mut c, mut c2) = (next(n), next(n), next(12 * batch), next(12 * batch));
            // alone in its batch: real numbers, then imaginary ones
            let mut p = p;
            if batch == 1 {
                for l in &mut p.loc {
                    let (Loc::Band { vals, .. } | Loc::Full { vals, .. }) = l;
                    vals.iter_mut().for_each(|v| v.im = 0.0);
                }
                c.iter_mut().for_each(|c| c.im = 0.0);
                c2.iter_mut().for_each(|c| c.re = 0.0);
            }
            let m = Op::Merged(Merged::new(&p, &dims, &terms));
            for (dag, c) in [(false, &c), (true, &c), (false, &c2), (true, &c)] {
                let (mut a, mut b) = (y.clone(), y.clone());
                walk(&p, &dims, &terms, c, dag, r, &x, &mut a);
                Cpu.on(&m, c, dag, r, &x, &mut b);
                close(&b, &a);
            }
        }
    }

    /// An operator with no entries, from no terms or from zeros only, adds nothing.
    #[test]
    fn empty_operators_add_nothing() {
        let (mut p, _) = setup();
        p.loc[0] = Loc::Band { off: 0, vals: vec![C::default(); 3] };
        let x = rand(B * D * R, 7);
        for terms in [vec![], vec![Term { f: vec![(0, 0)], tape: vec![] }]] {
            let c = vec![C::new(1.0, 2.0); terms.len() * B];
            for o in [Op::Walk(p.clone(), p.dims.clone(), terms.clone()), Op::Merged(Merged::new(&p, &p.dims, &terms))]
            {
                for dag in [false, true] {
                    let mut y = x.clone();
                    Cpu.on(&o, &c, dag, R, &x, &mut y);
                    assert_eq!(y, x);
                }
            }
        }
    }

    /// Terms whose numbers move with time are added to the still ones on each call, whatever `c` comes, both ways: two
    /// by two they share a tape, and so their number.
    #[test]
    fn moving_terms_follow_c() {
        let (mut p, c0) = setup();
        p.h.iter_mut().step_by(3).enumerate().for_each(|(i, t)| t.tape = vec![(1, 0), (0, i as u32 / 2), (3, 0)]);
        let pair = |mut c: Vec<C>| {
            (3..p.h.len()).step_by(6).for_each(|k| c.copy_within((k - 3) * B..(k - 2) * B, k * B));
            c
        };
        let c0 = pair(c0);
        let m = Merged::new(&p, &p.dims, &p.h);
        assert_eq!(m.parts.len(), 7);
        let x = rand(B * D * R, 9);
        // only moving numbers change: the still matrix is kept
        let mut c1 = c0.clone();
        c1.iter_mut().step_by(3 * B).for_each(|c| *c = -*c);
        assert!(Arc::ptr_eq(&m.parts[0].comp(&c0, B), &m.parts[0].comp(&c1, B)));
        for c in [&c0, &c1, &c0, &pair(rand(c0.len(), 11))] {
            for dag in [false, true] {
                let (mut a, mut b) = (vec![C::default(); x.len()], vec![C::default(); x.len()]);
                m.on(c, dag, R, &x, &mut a);
                walk(&p, &p.dims, &p.h, c, dag, R, &x, &mut b);
                close(&a, &b);
            }
        }
    }

    /// Four dense one-part terms at D = 65536 would take gigabytes merged: they are walked.
    #[test]
    fn big_dense_terms_are_walked() {
        let full = || Loc::Full { d: 256, vals: rand(256 * 256, 3) };
        let t = |part: usize| Term { f: vec![(part, part)], tape: vec![] };
        let p = Prog {
            dims: vec![256, 256],
            cap: vec![256, 256],
            batch: 1,
            loc: vec![full(), full()],
            ..Default::default()
        };
        assert!(matches!(Cpu.op(&p, &p.dims, &[t(0), t(1), t(0), t(1)]), Op::Walk(..)));
    }

    /// Terms that cancel leave no entries in the merged matrix, and add nothing.
    #[test]
    fn cancelled_terms_leave_nothing() {
        let (p, _) = setup();
        let m = Merged::new(&p, &p.dims, &[p.h[29].clone(), p.h[29].clone()]);
        let (a, x) = (C::new(0.5, 1.0), rand(B * D * R, 7));
        let c = [a, a, -a, -a];
        let q = &m.parts[0];
        assert!(q.comp(&c, B).col.iter().all(|c| c.is_empty()) && !q.col[0].is_empty());
        let mut y = vec![C::default(); x.len()];
        Cpu.on(&Op::Merged(m), &c, true, R, &x, &mut y);
        assert!(y.iter().all(|y| *y == C::default()));
    }

    /// Bands and single Full factors merge. A product of Full factors on large parts is walked.
    #[test]
    fn op_merges_unless_it_costs_more() {
        let full = |n: usize| Loc::Full { d: n, vals: rand(n * n, 9) };
        let p = Prog { dims: vec![8, 8], cap: vec![8, 8], batch: 1, loc: vec![full(8), full(8)], ..Default::default() };
        let one = vec![Term { f: vec![(0, 0)], tape: vec![] }, Term { f: vec![(1, 1)], tape: vec![] }];
        let both = vec![Term { f: vec![(0, 0), (1, 1)], tape: vec![] }];
        assert!(matches!(Cpu.op(&p, &p.dims, &one), Op::Merged(_)));
        assert!(matches!(Cpu.op(&p, &p.dims, &both), Op::Walk(..)));
        // a Full with zeros counts its widest row: a shift on 256 levels merges at D = 65536
        let vals = (0..256 * 256).map(|a| C::from(f64::from(a % 256 == (a / 256 + 1) % 256))).collect();
        let q = Prog {
            dims: vec![256, 256],
            cap: vec![256, 256],
            batch: 1,
            loc: vec![Loc::Full { d: 256, vals }],
            ..Default::default()
        };
        let t = [Term { f: vec![(0, 0)], tape: vec![] }];
        // the choice is from sizes alone, whatever else is held
        let o = Cpu.op(&q, &q.dims, &t);
        let took = if let Op::Merged(m) = &o { m.bytes } else { 0 };
        assert!(took > 0 && took == Cpu::merged_bytes(&q, &q.dims, &t));
    }

    /// A term as a dense (D, D) matrix: the top-left block of each factor, the identity on other parts.
    fn dense(p: &Prog, t: &Term) -> Vec<C> {
        let mut m = vec![C::new(1.0, 0.0); D * D];
        for (a, m) in m.iter_mut().enumerate() {
            let (mut i, mut j) = (a / D, a % D);
            for part in (0..3).rev() {
                let (d, ip, jp) = (DIMS[part], i % DIMS[part], j % DIMS[part]);
                (i, j) = (i / d, j / d);
                *m *= match t.f.iter().find(|f| f.0 == part).map(|f| &p.loc[f.1]) {
                    None if ip == jp => C::new(1.0, 0.0),
                    None => C::default(),
                    Some(Loc::Band { off, vals }) if jp as isize == ip as isize + off => vals[ip],
                    Some(Loc::Band { .. }) => C::default(),
                    Some(Loc::Full { d: n, vals }) => vals[ip * n + jp],
                };
            }
        }
        m
    }

    #[test]
    fn apply_is_a_sum_of_products() {
        let (p, c) = setup();
        let (x, y) = (rand(B * D * R, 100), rand(B * D * R, 101));
        for dag in [false, true] {
            let mut want = y.clone();
            for (k, t) in p.h.iter().enumerate() {
                let m = dense(&p, t);
                for b in 0..B {
                    let c = if dag { c[k * B + b].conj() } else { c[k * B + b] };
                    for i in 0..D {
                        for j in 0..D {
                            let m = if dag { m[j * D + i].conj() } else { m[i * D + j] };
                            for col in 0..R {
                                want[(b * D + i) * R + col] += c * m * x[(b * D + j) * R + col];
                            }
                        }
                    }
                }
            }
            for o in ops(&p) {
                let mut got = y.clone();
                Cpu.on(&o, &c, dag, R, &x, &mut got);
                close(&got, &want);
            }
        }
    }

    /// `<y, T x> = <T† y, x>`
    #[test]
    fn the_mirror_is_the_mirror() {
        let (p, c) = setup();
        let (x, y) = (rand(B * D * R, 102), rand(B * D * R, 103));
        for o in ops(&p) {
            let (mut a, mut b) = (Cpu.zero(x.len()), Cpu.zero(x.len()));
            Cpu.on(&o, &c, false, R, &x, &mut a);
            Cpu.on(&o, &c, true, R, &y, &mut b);
            close(&Cpu.dots(&y, &a, D, R), &Cpu.dots(&b, &x, D, R));
        }
    }

    #[test]
    fn the_rest_are_plain_loops() {
        let (x, y, a, m, w) =
            (rand(B * D * R, 1), rand(B * D * R, 2), rand(B, 3), rand(B * D * D, 4), rand(B * R * 2, 5));
        assert_eq!((Cpu.bits(), Cpu.read(&Cpu.load(&x)), Cpu.zero(2)), (64, x.clone(), vec![C::default(); 2]));

        let mut got = y.clone();
        Cpu.axpy(&a, &x, &mut got);
        close(&got, &(0..B * D * R).map(|n| y[n] + a[n / (D * R)] * x[n]).collect::<Vec<_>>());

        let k: Vec<Vec<C>> = (6..13).map(|s| rand(B * D * R, s)).collect();
        for w in [&[0.3, 0.0, -1.7, 2.0, 0.1, 0.0, 5.0][..], &[0.3, 0.7], &[]] {
            let (mut got, mut want) = (y.clone(), y.clone());
            Cpu.sum(w, &k, &mut got);
            w.iter().zip(&k).for_each(|(w, k)| Cpu.axpy(&[C::from(*w)], k, &mut want));
            assert_eq!(got, want);
        }

        let mut got = y.clone();
        Cpu.mul(&m, D, R, &x, &mut got);
        let mut want = vec![C::default(); B * D * R];
        for b in 0..B {
            for i in 0..D {
                for j in 0..D {
                    for k in 0..R {
                        want[(b * D + i) * R + k] += m[(b * D + i) * D + j] * x[(b * D + j) * R + k];
                    }
                }
            }
        }
        close(&got, &want);

        let mut want = vec![C::default(); B * D * 2];
        for b in 0..B {
            for i in 0..D {
                for j in 0..2 {
                    for l in 0..R {
                        want[(b * D + i) * 2 + j] += x[(b * D + i) * R + l] * w[(b * R + l) * 2 + j];
                    }
                }
            }
        }
        close(&Cpu.comb(&x, R, &w, 2), &want);

        let (mut gram, mut dots) = (vec![C::default(); B * R * R], vec![C::default(); B * R]);
        for b in 0..B {
            for l in 0..D {
                for i in 0..R {
                    for j in 0..R {
                        gram[(b * R + i) * R + j] += x[(b * D + l) * R + i].conj() * y[(b * D + l) * R + j];
                    }
                    dots[b * R + i] += x[(b * D + l) * R + i].conj() * y[(b * D + l) * R + i];
                }
            }
        }
        close(&Cpu.gram(&x, &y, D, R), &gram);
        close(&Cpu.dots(&x, &y, D, R), &dots);
    }

    /// The tapes of tests/test_core.py::test_tape, at t = 1.5.
    #[test]
    fn every_tape_code() {
        let tapes: [(C, &[(u8, u32)]); 11] = [
            (C::new(0.25, 0.0), &[(0, 0)]),
            (C::new(1.5, 0.0), &[(1, 0)]),
            (C::new(1.75, 0.0), &[(0, 0), (1, 0), (2, 0)]),
            (C::new(0.375, 0.0), &[(0, 0), (1, 0), (3, 0)]),
            (C::new(1.0 / 6.0, 0.0), &[(0, 0), (1, 0), (4, 0)]),
            (C::new(0.125, 0.0), &[(0, 0), (1, 0), (5, 0)]),
            (C::new(1.5f64.sin(), 0.0), &[(1, 0), (6, 0)]),
            (C::new(1.5f64.cos(), 0.0), &[(1, 0), (7, 0)]),
            (C::new(0.0, 1.5).exp(), &[(11, 0), (1, 0), (3, 0), (8, 0)]),
            (C::new(0.0, -1.0), &[(11, 0), (9, 0)]),
            (C::new(1.25, 0.0), &[(1, 0), (10, 0)]),
        ];
        // t, then 1 + (t - 1)^2
        let cubic = [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0]].map(|c| c.map(C::from)).to_vec();
        let p = Prog { batch: 1, num: vec![0.25], data: vec![(vec![0.0, 1.0, 2.0], cubic)], ..Default::default() };
        let terms: Vec<Term> = tapes.iter().map(|(_, t)| Term { f: vec![], tape: t.to_vec() }).collect();
        close(&p.coef(&terms, 1.5), &tapes.map(|t| t.0));
    }

    #[test]
    fn threads_do_not_change_the_bytes() {
        let (mut p, c) = setup();
        p.h[1].tape = vec![(1, 0)];
        let (x, m, w) = (rand(B * D * R, 104), rand(B * D * D, 105), rand(B * R * 2, 106));
        let run = |n| {
            rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| {
                let (mut y, mut z) = (x.clone(), Cpu.zero(x.len()));
                for o in ops(&p) {
                    Cpu.on(&o, &c, false, R, &x, &mut y);
                    Cpu.on(&o, &c, true, R, &x, &mut y);
                }
                Cpu.mul(&m, D, R, &y, &mut z);
                let all = [Cpu.gram(&x, &z, D, R), Cpu.dots(&x, &z, D, R), Cpu.comb(&z, R, &w, 2), z].concat();
                all.iter().flat_map(|z| [z.re.to_bits(), z.im.to_bits()]).collect::<Vec<_>>()
            })
        };
        let one = run(1);
        assert!([2, 3, 4, 8].into_iter().all(|n| run(n) == one));
    }
}
