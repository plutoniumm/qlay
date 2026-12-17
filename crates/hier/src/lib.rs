//! Several (D, D) matrices `X_a` coupled in a line, through time ([`hier`]) or where they settle ([`settle`]):
//!
//! `dX_a/dt = -i[H, X_a] + sum_L D[L] X_a + damp_a X_a + sum over links (a, b, l, r, c) of c O_l X_b O_r`
//!
//! A bath with a memory (HEOM), Redfield and rates below 0 are all this, so no `X_a` need be Hermitian or positive.
//!
//! Each `X_a` is carried in a unit of its own: the one in which a link from a to b is as strong as the one back. A small
//! error then weighs about the same in each, whatever the units of H and however deep the matrix lies. They are kept in
//! order of their distance from `X_0`, real and imaginary parts apart. The links into a matrix are summed first, by
//! operator, and each operator acts once on its sum: the links are many and the operators few.
mod run;
mod settle;

pub use run::hier;
pub use settle::settle;

use qlay_core::{Cpu, Dev, Err, Prog, Term, C};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

const ZERO: C = C::new(0.0, 0.0);
const ONE: C = C::new(1.0, 0.0);

/// H, the jumps and the operators of the links (`p.track`), at `p.dims`, for `m` matrices.
pub struct Hier<'a> {
    pub p: &'a Prog,
    pub m: usize,
    /// One for each matrix.
    pub damp: &'a [C],
    /// `[a, b, l, r]` for each link, where l or r = -1 is nothing there, and its `c`.
    pub links: &'a [[i64; 4]],
    pub c: &'a [C],
}

#[derive(Debug, Default)]
pub struct Out {
    /// (m, D, D) at each kept time.
    pub x: Vec<Vec<C>>,
    /// `X_0` at every time, (time, D, D).
    pub x1: Vec<C>,
    pub err: f64,
    pub steps: usize,
}

type Tape = Vec<(u8, u32)>;

/// `y += a x`
#[inline(always)]
fn axpy(a: f64, x: &[f64], y: &mut [f64]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y = fma(a, *x, *y));
}

/// `y += sum a x` over many `(a, x)`, 8 numbers at a time so that they stay in registers.
#[inline(always)]
fn blend<'x>(terms: impl Iterator<Item = (f64, &'x [f64])> + Clone, y: &mut [f64]) {
    let (whole, rest) = y.as_chunks_mut::<8>();
    let at = 8 * whole.len();
    for (k, y) in whole.iter_mut().enumerate() {
        let mut s = *y;
        for (a, x) in terms.clone() {
            let x: &[f64; 8] = x[8 * k..][..8].try_into().expect("8 numbers");
            s.iter_mut().zip(x).for_each(|(s, x)| *s = fma(a, *x, *s));
        }
        *y = s;
    }
    if !rest.is_empty() {
        terms.for_each(|(a, x)| axpy(a, &x[at..], rest));
    }
}

/// `y += v x`, entry by entry
#[inline(always)]
fn mac(v: &[f64], x: &[f64], y: &mut [f64]) {
    y.iter_mut().zip(x).zip(v).for_each(|((y, x), v)| *y = fma(*v, *x, *y));
}

/// `a b + c`, in one go where the chip can.
#[inline(always)]
fn fma(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// One diagonal of a matrix: how far it is off the middle, its first row, and its numbers as real parts, imaginary
/// parts and those with the sign turned. Parts that are all zero are left empty.
#[derive(Clone)]
struct Band {
    off: isize,
    lo: usize,
    re: Vec<f64>,
    im: Vec<f64>,
    mi: Vec<f64>,
}

/// A matrix as its diagonals that are not all zero. It acts on matrices with real and imaginary parts apart.
#[derive(Clone, Default)]
struct Dia(Vec<Band>);

impl Band {
    fn new(off: isize, lo: usize, v: &[C]) -> Band {
        let part = |f: &dyn Fn(&C) -> f64| {
            let x: Vec<f64> = v.iter().map(f).collect();
            if x.iter().all(|x| *x == 0.0) {
                vec![]
            } else {
                x
            }
        };
        Band { off, lo, re: part(&|v| v.re), im: part(&|v| v.im), mi: part(&|v| -v.im) }
    }

    /// Its numbers, and the first column.
    fn all(&self) -> (Vec<C>, usize) {
        let at = |x: &[f64], k: usize| x.get(k).copied().unwrap_or(0.0);
        let len = self.re.len().max(self.im.len());
        ((0..len).map(|k| C::new(at(&self.re, k), at(&self.im, k))).collect(), (self.lo as isize + self.off) as usize)
    }
}

impl Dia {
    /// From its diagonals `v[row]` by how far they are off the middle.
    fn new(all: impl IntoIterator<Item = (isize, Vec<C>)>) -> Dia {
        let one = |(off, v): (isize, Vec<C>)| {
            let (lo, hi) = (v.iter().position(|v| *v != ZERO)?, v.iter().rposition(|v| *v != ZERO)?);
            Some(Band::new(off, lo, &v[lo..=hi]))
        };
        Dia(all.into_iter().filter_map(one).collect())
    }

    /// From a (d, d) table, row by row.
    fn read(d: usize, x: &[C]) -> Dia {
        let d1 = d as isize;
        let at =
            |i: isize, off: isize| if (0..d1).contains(&(i + off)) { x[(i * d1 + i + off) as usize] } else { ZERO };
        Dia::new((1 - d1..d1).map(|off| (off, (0..d1).map(|i| at(i, off)).collect())))
    }

    fn times(&self, c: C) -> Dia {
        Dia(self
            .0
            .iter()
            .map(|b| Band::new(b.off, b.lo, &b.all().0.iter().map(|v| c * v).collect::<Vec<_>>()))
            .collect())
    }

    fn dag(&self) -> Dia {
        let flip = |b: &Band| {
            let (v, lo) = b.all();
            Band::new(-b.off, lo, &v.iter().map(|v| v.conj()).collect::<Vec<_>>())
        };
        Dia(self.0.iter().map(flip).collect())
    }

    /// `y += self x` for `x` and `y` of n numbers.
    #[inline(always)]
    fn on(&self, n: usize, x: &[f64], y: &mut [f64]) {
        let ((xr, xi), (yr, yi)) = (x.split_at(n), y.split_at_mut(n));
        for b in &self.0 {
            let (xr, xi) = (&xr[(b.lo as isize + b.off) as usize..], &xi[(b.lo as isize + b.off) as usize..]);
            let (yr, yi) = (&mut yr[b.lo..], &mut yi[b.lo..]);
            mac(&b.re, xr, yr);
            mac(&b.re, xi, yi);
            mac(&b.mi, xi, yr);
            mac(&b.im, xr, yi);
        }
    }

    /// `y += self x` for (d, d) matrices.
    fn left(&self, d: usize, x: &[f64], y: &mut [f64]) {
        let ((xr, xi), (yr, yi)) = (x.split_at(d * d), y.split_at_mut(d * d));
        for b in &self.0 {
            let from = (b.lo as isize + b.off) as usize * d;
            let rows = |v: &[f64], x: &[f64], y: &mut [f64]| {
                let rows = y[b.lo * d..].chunks_mut(d).zip(x[from..].chunks(d)).zip(v);
                rows.for_each(|((y, x), v)| axpy(*v, x, y));
            };
            rows(&b.re, xr, yr);
            rows(&b.re, xi, yi);
            rows(&b.mi, xi, yr);
            rows(&b.im, xr, yi);
        }
    }

    /// `y += x self` for (d, d) matrices.
    fn right(&self, d: usize, x: &[f64], y: &mut [f64]) {
        let ((xr, xi), (yr, yi)) = (x.split_at(d * d), y.split_at_mut(d * d));
        for (((xr, xi), yr), yi) in xr.chunks(d).zip(xi.chunks(d)).zip(yr.chunks_mut(d)).zip(yi.chunks_mut(d)) {
            for b in &self.0 {
                let to = (b.lo as isize + b.off) as usize;
                let (xr, xi, yr, yi) = (&xr[b.lo..], &xi[b.lo..], &mut yr[to..], &mut yi[to..]);
                mac(&b.re, xr, yr);
                mac(&b.re, xi, yi);
                mac(&b.mi, xi, yr);
                mac(&b.im, xr, yi);
            }
        }
    }

    /// At least its norm: the root of its largest row sum times its largest column sum.
    fn size(&self, d: usize) -> f64 {
        let (mut row, mut col) = (vec![0.0; d], vec![0.0; d]);
        for b in &self.0 {
            let (v, c) = b.all();
            for (k, v) in v.iter().enumerate() {
                row[b.lo + k] += v.norm();
                col[c + k] += v.norm();
            }
        }
        let top = |x: Vec<f64>| x.into_iter().fold(0.0, f64::max);
        (top(row) * top(col)).sqrt()
    }
}

/// A part of what acts on a matrix: `x -> l x r`, times the number of its tape, or as it is when that is empty. None is 1.
type Part = (Tape, Option<Dia>, Option<Dia>);
type Side = (Option<Dia>, Option<Dia>);

/// The same made ready: as one table on all the numbers of a matrix, by its diagonals or, for a small one, by those columns
/// of it as a real table that are not zero, or as the two sides one after the other.
#[derive(Clone)]
enum Map {
    Table(Dia),
    Small(Vec<(usize, Vec<f64>)>),
    Sides(Vec<Side>),
}

/// The numbers a table may hold to stay in a core's nearest cache.
const TABLE: usize = 1 << 11;

/// The sum of `parts` with each tape made ready.
fn maps(d: usize, parts: Vec<Part>) -> Vec<(Tape, Map)> {
    let mut by: BTreeMap<Tape, Vec<Side>> = BTreeMap::new();
    parts.into_iter().for_each(|(t, l, r)| by.entry(t).or_default().push((l, r)));
    let eye = Dia::new([(0, vec![ONE; d])]);
    let n = d as isize;
    let ready = |sides: Vec<Side>| {
        let both = |s: &Side| {
            let (l, r) = (s.0.as_ref().unwrap_or(&eye), s.1.as_ref().unwrap_or(&eye));
            l.0.iter().flat_map(|l| r.0.iter().map(|r| (l.clone(), r.clone()))).collect::<Vec<_>>()
        };
        let bands = |x: &Option<Dia>| x.as_ref().map_or(0, |x| x.0.len());
        let apart: usize = sides.iter().map(|s| bands(&s.0) + bands(&s.1)).sum();
        let offs: BTreeSet<isize> = sides.iter().flat_map(both).map(|(l, r)| l.off * n - r.off).collect();
        if offs.len() * d * d > TABLE && offs.len() >= apart {
            return Map::Sides(sides);
        }
        // entry (i, j) of l x r, at place i d + j, reads x at (i + l.off, j - r.off)
        let mut all: BTreeMap<isize, Vec<C>> = BTreeMap::new();
        for (l, r) in sides.iter().flat_map(both) {
            let v = all.entry(l.off * n - r.off).or_insert_with(|| vec![ZERO; d * d]);
            let (rv, to) = r.all();
            for (i, a) in l.all().0.iter().enumerate() {
                rv.iter().enumerate().for_each(|(j, b)| v[(l.lo + i) * d + to + j] += a * b);
            }
        }
        Map::ready(d * d, Dia::new(all))
    };
    by.into_iter().map(|(t, s)| (t, ready(s))).collect()
}

impl Map {
    /// The quicker of the two ways for a table of `n` rows, by about how many cycles each takes.
    fn ready(n: usize, x: Dia) -> Map {
        let runs = x.0.iter().flat_map(|b| [&b.re, &b.im]).map(|v| if v.is_empty() { 0 } else { 2 * (8 + v.len()) });
        let runs: usize = runs.sum();
        let one = |k: usize| {
            let (mut e, mut y) = (vec![0.0; 2 * n], vec![0.0; 2 * n]);
            e[k] = 1.0;
            x.on(n, &e, &mut y);
            (k, y)
        };
        let cols = (0..2 * n).map(one).filter(|c| c.1.iter().any(|y| *y != 0.0));
        let cols = if n <= 16 { cols.collect() } else { vec![] };
        match n <= 16 && cols.len() * n / 4 < runs {
            true => Map::Small(cols),
            false => Map::Table(x),
        }
    }

    fn times(&self, c: C) -> Map {
        match self {
            Map::Table(x) => Map::Table(x.times(c)),
            Map::Small(x) => {
                let one = |x: &Vec<f64>| {
                    let (re, im) = x.split_at(x.len() / 2);
                    let at = |f: fn(C) -> f64| re.iter().zip(im).map(move |(&re, &im)| f(c * C::new(re, im)));
                    at(|z| z.re).chain(at(|z| z.im)).collect()
                };
                Map::Small(x.iter().map(|(k, x)| (*k, one(x))).collect())
            }
            Map::Sides(s) => {
                let one = |(l, r): &Side| match (l, r) {
                    (None, Some(r)) => (None, Some(r.times(c))),
                    (l, r) => (l.as_ref().map(|l| l.times(c)), r.clone()),
                };
                Map::Sides(s.iter().map(one).collect())
            }
        }
    }

    /// `y += self x`. `tmp` is room for one matrix.
    #[inline(always)]
    fn on(&self, d: usize, n: usize, x: &[f64], y: &mut [f64], tmp: &mut [f64]) {
        match self {
            Map::Table(t) => t.on(n, x, y),
            Map::Small(t) => blend(t.iter().map(|(k, t)| (x[*k], &t[..])), &mut y[..2 * n]),
            Map::Sides(s) => s.iter().for_each(|s| match s {
                (Some(l), None) => l.left(d, x, y),
                (None, Some(r)) => r.right(d, x, y),
                (Some(l), Some(r)) => {
                    tmp.fill(0.0);
                    l.left(d, x, tmp);
                    r.right(d, tmp, y);
                }
                (None, None) => axpy(1.0, x, y),
            }),
        }
    }
}

fn moves(k: &Term) -> bool {
    k.tape.iter().any(|&(c, _)| c == 1 || c == 10)
}

/// `k` times the sum of `terms` as (D, D) tables: the still ones as one, then each that changes with time.
fn tables(p: &Prog, terms: &[Term], k: C) -> Vec<(Tape, Vec<C>)> {
    let d: usize = p.dims.iter().product();
    let table = |terms: &[Term], c: &[C]| {
        let eye: Vec<C> = (0..d * d).map(|i| if i % (d + 1) == 0 { k } else { ZERO }).collect();
        let mut y = vec![ZERO; d * d];
        Cpu.apply(p, &p.dims, terms, c, false, d, &eye, &mut y);
        y
    };
    let (moving, still): (Vec<Term>, Vec<Term>) = terms.iter().cloned().partition(moves);
    let still = (!still.is_empty()).then(|| (vec![], table(&still, &p.coef(&still, 0.0))));
    still.into_iter().chain(moving.into_iter().map(|k| (k.tape.clone(), table(&[k], &[ONE])))).collect()
}

/// The product of two numbers as a tape.
fn both(a: &Tape, b: &Tape) -> Tape {
    let end: &[_] = if a.is_empty() || b.is_empty() { &[] } else { &[(3, 0)] };
    [a, b, end].concat()
}

fn conj(a: &Tape) -> Tape {
    if a.is_empty() {
        vec![]
    } else {
        [&a[..], &[(9, 0)]].concat()
    }
}

/// What the links of one kind into a matrix do with their sum `u` of `c X_b`. Most links come as a left and a right one with c
/// and -c, so one-sided ones are split into Turn and Join, of which such a pair needs only the first.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    /// `u`
    Plain,
    /// `O u - u O`
    Turn(usize),
    /// `O u + u O`
    Join(usize),
    /// `O_l u O_r`
    Both(usize, usize),
}

/// The links of one kind into a matrix: `maps[map]`, or nothing for `usize::MAX`, acts on the sum over `from[lo..hi]`, whose `c` are
/// real when `real` (an i that all of them share is in the map).
struct Group {
    map: usize,
    real: bool,
    lo: usize,
    hi: usize,
}

/// The whole right side, made ready once.
struct Sys<'a> {
    p: &'a Prog,
    d: usize,
    /// D^2
    n: usize,
    /// Which matrix each place holds, and where those at most 0, 1, 2, ... links from the first end.
    order: Vec<usize>,
    ends: Vec<usize>,
    damp: Vec<C>,
    /// A matrix is `w` times what its place holds. The first has 1.
    w: Vec<f64>,
    /// What turns and damps entry (i, j) of every matrix alike, and is exact: `lam_i + conj(lam_j)` of the still part of
    /// `A = -iH - sum L†L / 2`, and the still jumps that are diagonal.
    lam: Vec<C>,
    deph: Option<Vec<C>>,
    /// The real part of both for each entry, empty when all 0.
    lose: Vec<f64>,
    /// The rest of `A` and the other jumps, then what the links need.
    maps: Vec<Vec<(Tape, Map)>>,
    /// The groups of place a are `groups[start[a]..start[a + 1]]`.
    start: Vec<usize>,
    groups: Vec<Group>,
    from: Vec<(u32, C)>,
    /// How strongly the links drive each matrix, and how fast that damps it if the others follow it at once.
    pull: Vec<f64>,
    soft: Vec<f64>,
    /// How strongly the first map drives any.
    nu: f64,
    /// The fewest matrices worth a core's while.
    grain: usize,
}

/// The maps of a `Sys` at one time.
type At<'s> = Vec<Vec<Cow<'s, Map>>>;

impl<'a> Sys<'a> {
    fn new(j: &Hier<'a>) -> Result<Self, Err> {
        let (p, m, d) = (j.p, j.m, j.p.dims.iter().product::<usize>());
        let fail = |m: String| Err(Err::Fail(m));
        if p.batch != 1 || m == 0 || d == 0 {
            let b = p.batch;
            return fail(format!(
                "this engine takes one run of at least one matrix, got a batch of {b}, m = {m}, D = {d}"
            ));
        }
        if j.damp.len() != m || j.links.len() != j.c.len() {
            let (a, b, c) = (j.damp.len(), j.links.len(), j.c.len());
            return fail(format!("{a} damps for m = {m} matrices, and {b} links with {c} numbers"));
        }
        let (blocks, ops) = (0..m as i64, -1..p.track.len() as i64);
        let wrong =
            |k: &&[i64; 4]| !(k[..2].iter().all(|k| blocks.contains(k)) && k[2..].iter().all(|k| ops.contains(k)));
        if let Some(k) = j.links.iter().find(wrong) {
            return fail(format!(
                "link {k:?} names a matrix or an operator past the last: m = {m}, {} operators",
                ops.end
            ));
        }
        // A part by part, and the jumps
        let n = d * d;
        let mut a = tables(p, &p.h, -C::i());
        let (mut local, mut deph, mut nu): (Vec<Part>, Option<Vec<C>>, f64) = (vec![], None, 0.0);
        for k in &p.l {
            let x = tables(p, k, ONE);
            for ((tx, x), (ty, y)) in x.iter().flat_map(|a| x.iter().map(move |b| (a, b))) {
                // -x† y / 2
                let mut z = vec![ZERO; n];
                for (x, y) in x.chunks(d).zip(y.chunks(d)) {
                    for (x, z) in x.iter().zip(z.chunks_mut(d)).filter(|x| *x.0 != ZERO) {
                        z.iter_mut().zip(y).for_each(|(z, y)| *z -= 0.5 * x.conj() * y);
                    }
                }
                a.push((both(&conj(tx), ty), z));
            }
            let s: Vec<(Tape, Dia)> = x.iter().map(|(t, x)| (t.clone(), Dia::read(d, x))).collect();
            if s.iter().all(|(t, x)| t.is_empty() && x.0.iter().all(|x| x.off == 0)) {
                let at = |i: usize| x.first().map_or(ZERO, |x| x.1[i * d + i]);
                let g = deph.get_or_insert_with(|| vec![ZERO; n]);
                (0..n).for_each(|k| g[k] += at(k / d) * at(k % d).conj());
                continue;
            }
            nu += s.iter().map(|x| x.1.size(d)).sum::<f64>().powi(2);
            for ((tx, x), (ty, y)) in s.iter().flat_map(|a| s.iter().map(move |b| (a, b))) {
                local.push((both(tx, &conj(ty)), Some(x.clone()), Some(y.dag())));
            }
        }
        let mut still = vec![ZERO; n];
        a.iter().filter(|x| x.0.is_empty()).flat_map(|x| x.1.iter().enumerate()).for_each(|(k, x)| still[k] += x);
        a.retain(|x| !x.0.is_empty());
        let lam: Vec<C> = (0..d).map(|i| std::mem::take(&mut still[i * d + i])).collect();
        a.push((vec![], still));
        for (t, x) in &a {
            let x = Dia::read(d, x);
            nu += 2.0 * x.size(d);
            local.extend([(conj(t), None, Some(x.dag())), (t.clone(), Some(x), None)]);
        }
        let track = |k: &Vec<Term>| tables(p, k, ONE).iter().map(|(t, x)| (t.clone(), Dia::read(d, x))).collect();
        let o: Vec<Vec<(Tape, Dia)>> = p.track.iter().map(track).collect();

        // units and order
        let sizes: Vec<f64> = o.iter().map(|o| o.iter().map(|x| x.1.size(d)).sum()).collect();
        let at = |k: i64| if k < 0 { 1.0 } else { sizes[k as usize] };
        let pulls: Vec<f64> = j.links.iter().zip(j.c).map(|(k, c)| c.norm() * at(k[2]) * at(k[3])).collect();
        if !(j.damp.iter().chain(&lam).all(|x| x.is_finite()) && nu.is_finite() && pulls.iter().all(|x| x.is_finite()))
        {
            return fail("a number in H, the noise, the damping or the links is not finite".into());
        }
        let turn = 2.0 * lam.iter().fold(nu, |m, x| m.max(x.norm()));
        let rate: Vec<f64> = j.damp.iter().map(|x| x.norm() + turn).collect();
        let (order, ends, w, pull, soft) = balance(j.links, &pulls, &rate);
        let mut place = vec![0; m];
        order.iter().enumerate().for_each(|(k, &a)| place[a] = k);

        // links by place, kind and source, a one-sided one as its shares of Turn and Join
        let mut all: Vec<(usize, Kind, u32, C)> = vec![];
        for (k, c) in j.links.iter().zip(j.c) {
            let (a, b) = (k[0] as usize, k[1] as usize);
            let c = c * (w[b] / w[a]);
            let (l, r) = (k[2] as usize, k[3] as usize);
            let mut add = |kind: Kind, c: C| all.push((place[a], kind, place[b] as u32, c));
            match (k[2], k[3]) {
                (-1, -1) => add(Kind::Plain, c),
                (_, -1) => [Kind::Turn(l), Kind::Join(l)].into_iter().for_each(|k| add(k, c / 2.0)),
                (-1, _) => {
                    [(Kind::Turn(r), -c / 2.0), (Kind::Join(r), c / 2.0)].into_iter().for_each(|(k, c)| add(k, c))
                }
                _ => add(Kind::Both(l, r), c),
            }
        }
        all.sort_by_key(|k| (k.0, k.1, k.2));
        let (mut start, mut groups, mut from) = (vec![0], vec![], vec![]);
        // the maps in use, by kind and whether they hold an i
        let mut used: BTreeMap<(Kind, bool), usize> = BTreeMap::new();
        for g in all.chunk_by(|x, y| (x.0, x.1) == (y.0, y.1)) {
            start.resize(g[0].0 + 1, groups.len());
            let lo = from.len();
            let add = g.chunk_by(|x, y| x.2 == y.2).map(|g| (g[0].2, g.iter().map(|g| g.3).sum::<C>()));
            from.extend(add.filter(|k| k.1 != ZERO));
            let (hi, kind) = (from.len(), g[0].1);
            let turned = kind != Kind::Plain && from[lo..].iter().all(|k| k.1.re == 0.0);
            if turned {
                from[lo..].iter_mut().for_each(|k| k.1 = C::from(k.1.im));
            }
            let real = from[lo..].iter().all(|k| k.1.im == 0.0);
            if lo < hi {
                let next = used.len() + 1;
                let map = if kind == Kind::Plain { usize::MAX } else { *used.entry((kind, turned)).or_insert(next) };
                groups.push(Group { map, real, lo, hi });
            }
        }
        start.resize(m + 1, groups.len());
        let mut ready = vec![maps(d, local)];
        ready.resize(used.len() + 1, vec![]);
        for ((kind, turned), at) in used {
            let c = if turned { C::i() } else { ONE };
            let sides = |o: &[(Tape, Dia)], s: f64| -> Vec<Part> {
                let two = |(t, x): &(Tape, Dia)| {
                    [(t.clone(), Some(x.times(c)), None), (t.clone(), None, Some(x.times(s * c)))]
                };
                o.iter().flat_map(two).collect()
            };
            let parts = match kind {
                Kind::Plain => vec![],
                Kind::Turn(k) => sides(&o[k], -1.0),
                Kind::Join(k) => sides(&o[k], 1.0),
                Kind::Both(l, r) => {
                    let pairs = o[l].iter().flat_map(|x| o[r].iter().map(move |y| (x, y)));
                    pairs.map(|(x, y)| (both(&x.0, &y.0), Some(x.1.times(c)), Some(y.1.clone()))).collect()
                }
            };
            ready[at] = maps(d, parts);
        }
        // a piece of work takes about 60 microseconds
        let work = 100 + n * ((from.len() + 4 * groups.len()) / m + 20);
        let by = |x: &[f64]| order.iter().map(|&a| x[a]).collect::<Vec<f64>>();
        let mut s = Sys {
            p,
            d,
            n,
            ends,
            damp: order.iter().map(|&a| j.damp[a]).collect(),
            w: by(&w),
            pull: by(&pull),
            soft: by(&soft),
            order,
            lam,
            deph,
            lose: vec![],
            maps: ready,
            start,
            groups,
            from,
            nu,
            grain: (1 << 17) / work + 1,
        };
        s.lose = s.exact().iter().map(|g| g.re).collect();
        if s.lose.iter().all(|g| *g == 0.0) {
            s.lose.clear();
        }
        Ok(s)
    }

    fn at(&self, t: f64) -> At<'_> {
        let one = |(tape, x): &'_ (Tape, Map)| -> Option<Map> {
            (!tape.is_empty()).then(|| x.times(self.p.coef(&[Term { f: vec![], tape: tape.clone() }], t)[0]))
        };
        self.maps.iter().map(|k| k.iter().map(|k| one(k).map_or(Cow::Borrowed(&k.1), Cow::Owned)).collect()).collect()
    }

    /// `y = dX_a/dt` at place `a`, for `x` from the first place on, less what `lam`, `deph` and `damp` do. `tmp` is room for two.
    /// `N` is `n` where that is known when compiled, which makes small ones twice as fast, else 0.
    #[inline(always)]
    fn slope<const N: usize>(&self, at: &At, a: usize, x: &[f64], y: &mut [f64], tmp: &mut [f64]) {
        let n = if N > 0 { N } else { self.n };
        let (d, (u, tmp), y) = (self.d, tmp.split_at_mut(2 * n), &mut y[..2 * n]);
        y.fill(0.0);
        at[0].iter().for_each(|m| m.on(d, n, &x[2 * a * n..][..2 * n], y, tmp));
        let sum = |g: &Group, y: &mut [f64]| {
            let from = &self.from[g.lo..g.hi];
            blend(from.iter().map(|&(b, c)| (c.re, &x[2 * b as usize * n..][..2 * n])), &mut y[..2 * n]);
            for &(b, c) in if g.real { &[] } else { from } {
                let ((xr, xi), (yr, yi)) = (x[2 * b as usize * n..][..2 * n].split_at(n), y.split_at_mut(n));
                axpy(-c.im, xi, yr);
                axpy(c.im, xr, yi);
            }
        };
        for g in &self.groups[self.start[a]..self.start[a + 1]] {
            let Some(map) = at.get(g.map) else {
                sum(g, y);
                continue;
            };
            u.fill(0.0);
            sum(g, u);
            map.iter().for_each(|m| m.on(d, n, u, y, tmp));
        }
    }

    /// `f(a, y_a, room for two matrices)` for the place of each matrix in `y`, shared out over the cores when there is enough to
    /// do.
    // ponytail: one matrix stays on one core, so a single large one gains nothing from more. Split its rows if that matters
    fn each<T: Send>(&self, y: &mut [f64], f: impl Fn(usize, &mut [f64], &mut [f64]) -> T + Sync) -> Vec<T> {
        let all = y.par_chunks_mut(2 * self.n).with_min_len(self.grain).enumerate();
        all.map_init(|| vec![0.0; 4 * self.n], |tmp, (a, y)| f(a, y, tmp)).collect()
    }

    /// Plain matrices as they are carried, and back.
    fn load(&self, x: &[C]) -> Vec<f64> {
        let mut y = vec![0.0; 2 * x.len()];
        for ((y, &a), w) in y.chunks_mut(2 * self.n).zip(&self.order).zip(&self.w) {
            let (re, im) = y.split_at_mut(self.n);
            re.iter_mut().zip(im).zip(&x[a * self.n..]).for_each(|((re, im), x)| (*re, *im) = (x.re / w, x.im / w));
        }
        y
    }

    fn plain(&self, x: &[f64]) -> Vec<C> {
        let mut y = vec![ZERO; x.len() / 2];
        for ((x, &a), w) in x.chunks(2 * self.n).zip(&self.order).zip(&self.w) {
            let (re, im) = x.split_at(self.n);
            y[a * self.n..].iter_mut().zip(re.iter().zip(im)).for_each(|(y, (re, im))| *y = C::new(re * w, im * w));
        }
        y
    }
}

/// Half the sum of the lengths of the rows of a matrix: at least its trace distance from 0.
fn half(x: &[f64], d: usize) -> f64 {
    let (re, im) = x.split_at(d * d);
    let row = |(x, y): (&[f64], &[f64])| x.iter().zip(y).map(|(x, y)| x * x + y * y).sum::<f64>().sqrt();
    re.chunks(d).zip(im.chunks(d)).map(row).sum::<f64>() / 2.0
}

/// Two matrices a and b, how strongly b drives a, and a drives b.
type Edge = (usize, usize, f64, f64);
/// The places, where each distance from the first ends, the units, `pull` and `soft` (by matrix, not by place).
type Plan = (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>, Vec<f64>);

/// The matrices in order of their distance from the first, and a unit for each in which a link from a to b is as strong
/// as the one back. In those units, what drives each matrix in all (`pull`) and how fast that damps it (`soft`). `s` is the
/// strength of each link, and `rate` how fast each matrix moves by itself, which gives the unit where a link has no way
/// back.
fn balance(links: &[[i64; 4]], s: &[f64], rate: &[f64]) -> Plan {
    let mut e: Vec<Edge> = vec![];
    for (k, &s) in links.iter().zip(s).filter(|x| *x.1 > 0.0) {
        let (a, b) = (k[0] as usize, k[1] as usize);
        e.push((a, b, s, 0.0));
        e.push((b, a, 0.0, s));
    }
    e.sort_by_key(|e| (e.0, e.1));
    e.dedup_by(|x, y| {
        let same = (x.0, x.1) == (y.0, y.1);
        if same {
            (y.2, y.3) = (y.2 + x.2, y.3 + x.3);
        }
        same
    });
    let of = |a: usize| &e[e.partition_point(|e| e.0 < a)..e.partition_point(|e| e.0 <= a)];
    let (mut w, mut order, mut ends) = (vec![0.0; rate.len()], vec![], vec![]);
    for root in 0..w.len() {
        if w[root] > 0.0 {
            continue;
        }
        w[root] = 1.0;
        let mut next = VecDeque::from([(root, ends.len())]);
        while let Some((a, far)) = next.pop_front() {
            order.push(a);
            ends.resize(far + 1, 0);
            ends[far] = order.len();
            for &(_, b, to_a, to_b) in of(a) {
                if w[b] > 0.0 {
                    continue;
                }
                let up = match (to_a > 0.0, to_b > 0.0) {
                    (true, true) => (to_b / to_a).sqrt(),
                    (true, false) => rate[a] / to_a,
                    _ => to_b / rate[b],
                };
                w[b] = (w[a] * if up > 0.0 && up.is_finite() { up } else { 1.0 }).clamp(1e-300, 1e300);
                next.push_back((b, far + 1));
            }
        }
    }
    let all = |f: &dyn Fn(&Edge) -> f64| (0..w.len()).map(|a| of(a).iter().map(f).sum()).collect();
    let pull = all(&|&(a, b, s, _)| s * w[b] / w[a]);
    let soft = all(&|&(a, b, s, t)| if a == b { s } else { s * t / rate[b].max(f64::MIN_POSITIVE) });
    (order, ends, w, pull, soft)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlay_core::Loc;

    const D: usize = 3;
    const M: usize = 5;

    fn rand(n: usize, seed: u64) -> Vec<C> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        };
        (0..n).map(|_| C::new(next(), next())).collect()
    }

    fn mul(a: &[C], b: &[C]) -> Vec<C> {
        (0..D * D).map(|k| (0..D).map(|i| a[k / D * D + i] * b[i * D + k % D]).sum()).collect()
    }

    fn adj(a: &[C]) -> Vec<C> {
        (0..D * D).map(|k| a[k % D * D + k / D].conj()).collect()
    }

    /// Everything at once, with every rate times `u`: a still and a moving H, jumps that are diagonal, not, and moving,
    /// links of every kind (some back to their own matrix, some one way only) and operators that move.
    fn setup(u: f64) -> (Prog, Vec<C>, Vec<[i64; 4]>, Vec<C>) {
        let h = rand(D * D, 1);
        let h: Vec<C> = h.iter().zip(adj(&h)).map(|(a, b)| a + b).collect();
        let full = |vals: Vec<C>| Loc::Full { d: D, vals };
        let loc = vec![
            full(h),
            Loc::Band { off: 0, vals: rand(D, 2) },
            Loc::Band { off: 1, vals: rand(D, 3) },
            full(rand(D * D, 4)),
            Loc::Band { off: -1, vals: rand(D, 5) },
        ];
        // num: u, sqrt(u), 1
        let t = |loc: usize, tape: Vec<(u8, u32)>| Term { f: vec![(0, loc)], tape };
        let cos = |k: u32| vec![(0, k), (0, 0), (1, 0), (3, 0), (7, 0), (3, 0)];
        let p = Prog {
            dims: vec![D],
            cap: vec![D],
            batch: 1,
            loc,
            h: vec![t(0, vec![(0, 0)]), t(1, cos(0)), t(2, vec![(0, 0)]), t(2, cos(0))],
            l: vec![
                vec![t(1, vec![(0, 1)])],
                vec![t(2, vec![(0, 1)]), t(1, vec![(0, 1)])],
                vec![t(4, cos(1)), t(3, vec![(0, 1)])],
            ],
            track: vec![vec![t(3, vec![(0, 2)])], vec![t(1, cos(2)), t(4, vec![(0, 2)])]],
            num: vec![u, u.sqrt(), 1.0],
            ..Default::default()
        };
        let links = vec![
            [0, 1, 0, -1],
            [0, 1, -1, 0],
            [1, 0, 0, -1],
            [1, 0, -1, 0],
            [1, 2, 1, -1],
            [2, 1, -1, 1],
            [2, 2, 0, 1],
            [0, 3, -1, -1],
            [4, 0, 1, 1],
            [2, 1, 1, -1],
            [2, 1, 1, -1],
        ];
        let c = rand(links.len(), 6).iter().map(|c| c * u).collect();
        let damp = rand(M, 7).iter().map(|c| (c - 3.0) * u).collect();
        (p, damp, links, c)
    }

    /// The right side straight from the formula.
    fn plain(p: &Prog, damp: &[C], links: &[[i64; 4]], c: &[C], t: f64, x: &[C]) -> Vec<C> {
        let one = |terms: &[Term]| {
            let mut y = vec![ZERO; D * D];
            for (k, w) in terms.iter().zip(p.coef(terms, t)) {
                for i in 0..D {
                    match &p.loc[k.f[0].1] {
                        Loc::Full { vals, .. } => (0..D).for_each(|j| y[i * D + j] += w * vals[i * D + j]),
                        Loc::Band { off, vals } => {
                            let j = i as isize + off;
                            if (0..D as isize).contains(&j) {
                                y[i * D + j as usize] += w * vals[i];
                            }
                        }
                    }
                }
            }
            y
        };
        let eye: Vec<C> = (0..D * D).map(|i| if i % (D + 1) == 0 { ONE } else { ZERO }).collect();
        let (h, l, o) = (one(&p.h), p.l.iter().map(|l| one(l)), p.track.iter().map(|l| one(l)));
        let (l, o): (Vec<_>, Vec<_>) = (l.collect(), o.collect());
        let mut y = vec![ZERO; x.len()];
        for (a, y) in y.chunks_mut(D * D).enumerate() {
            let xa = &x[a * D * D..][..D * D];
            let mut add = |c: C, z: &[C]| y.iter_mut().zip(z).for_each(|(y, z)| *y += c * z);
            add(-C::i(), &mul(&h, xa));
            add(C::i(), &mul(xa, &adj(&h))); // as the other engines have it for an H with loss built in
            add(damp[a], xa);
            for l in &l {
                let ll = mul(&adj(l), l);
                add(ONE, &mul(&mul(l, xa), &adj(l)));
                add(C::from(-0.5), &mul(&ll, xa));
                add(C::from(-0.5), &mul(xa, &ll));
            }
            for (k, c) in links.iter().zip(c).filter(|k| k.0[0] == a as i64) {
                let of = |k: i64| if k < 0 { &eye } else { &o[k as usize] };
                add(*c, &mul(&mul(of(k[2]), &x[k[1] as usize * D * D..][..D * D]), of(k[3])));
            }
        }
        y
    }

    fn far(a: &[C], b: &[C]) -> f64 {
        a.iter().zip(b).map(|(a, b)| (a - b).norm()).fold(0.0, f64::max)
    }

    #[test]
    fn every_kind_of_link_is_the_formula() {
        let (p, damp, links, c) = setup(1.0);
        let s = Sys::new(&Hier { p: &p, m: M, damp: &damp, links: &links, c: &c }).unwrap();
        let (x, g) = (rand(M * D * D, 8), s.exact());
        assert_eq!((s.order[0], &s.ends[..]), (0, &[1, 4, 5][..]));
        for t in [0.0, 0.7] {
            let z = s.load(&x);
            let (mut y, at) = (vec![0.0; z.len()], s.at(t));
            s.each(&mut y, |a, y, tmp| {
                s.slope::<{ D * D }>(&at, a, &z, y, tmp);
                let mut same = vec![0.0; y.len()];
                s.slope::<0>(&at, a, &z, &mut same, tmp);
                assert_eq!(same, y);
                let (n, z) = (D * D, &z[a * y.len()..]);
                for (k, g) in g.iter().enumerate() {
                    let q = (g + s.damp[a]) * C::new(z[k], z[n + k]);
                    (y[k], y[n + k]) = (y[k] + q.re, y[n + k] + q.im);
                }
            });
            assert!(far(&s.plain(&y), &plain(&p, &damp, &links, &c, t, &x)) < 1e-12);
        }
    }

    /// Against small steps of the classic RK4, in two sets of units.
    #[test]
    fn a_run_follows_the_formula_in_any_units() {
        let x0 = rand(M * D * D, 9);
        let mut steps = vec![];
        for u in [1.0, 3e10] {
            let (p, damp, links, c) = setup(u);
            let f = |t: f64, x: &[C]| plain(&p, &damp, &links, &c, t, x);
            let on = |x: &[C], k: &[C], h: f64| x.iter().zip(k).map(|(x, k)| x + h * k).collect::<Vec<C>>();
            let (mut x, h) = (x0.clone(), 1.0 / u / 2000.0);
            for i in 0..2000 {
                let t = i as f64 * h;
                let a = f(t, &x);
                let b = f(t + h / 2.0, &on(&x, &a, h / 2.0));
                let c = f(t + h / 2.0, &on(&x, &b, h / 2.0));
                let d = f(t + h, &on(&x, &c, h));
                x = on(&on(&on(&on(&x, &a, h / 6.0), &b, h / 3.0), &c, h / 3.0), &d, h / 6.0);
            }
            let j = Hier { p: &p, m: M, damp: &damp, links: &links, c: &c };
            let o = hier(&j, &x0, &[0.0, 0.3 / u, 1.0 / u], 1e-7, false).unwrap();
            assert!(far(&o.x[0], &x) < 1e-6, "{}", far(&o.x[0], &x));
            assert_eq!((o.x.len(), o.x1.len()), (1, 3 * D * D));
            assert_eq!(o.x1[2 * D * D..], o.x[0][..D * D]);
            steps.push(o.steps);
        }
        // not quite the same: `Prog::clear` weighs a small number by (1 + its size), which has a unit
        assert!(steps[0].abs_diff(steps[1]) <= steps[0] / 10, "{steps:?}");
    }

    #[test]
    fn threads_do_not_change_the_bytes() {
        let (p, damp, links, c) = setup(1.0);
        let j = Hier { p: &p, m: M, damp: &damp, links: &links, c: &c };
        let run = |n| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap();
            let o = pool.install(|| hier(&j, &rand(M * D * D, 9), &[0.0, 1.0], 1e-6, true)).unwrap();
            o.x.concat().iter().flat_map(|z| [z.re.to_bits(), z.im.to_bits()]).collect::<Vec<_>>()
        };
        assert!([2, 4].into_iter().all(|n| run(n) == run(1)));
    }
}
