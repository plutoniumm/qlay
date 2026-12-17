//! A state that fills up, carried as `rho` itself, (batch, D, D). Its flow is `V + V† + sum L rho L†` with
//! `V = A rho` and `A = -iH - sum L†L / 2`, made ready once on the CPU, where `rho` lives. Only the upper half is worked
//! out and kept (see `rows`), so a step's numbers are Hermitian to the last bit, or rounding would grow at the rate of
//! `|L|^2`.
//!
//! A flow that stays still is a Taylor series in the step. Nothing in it grows a trace distance, so what is cut off is at
//! most the first term left out, and every time inside the step comes from the same terms.
//!
//! Any other, or one whose diagonal is far larger than the rest, takes Dormand and Prince's 8(5, 3) pair (DOP853, Hairer,
//! Norsett and Wanner, Solving ODEs I, 1993), with its dense output, in Lawson's form: `rho_ab` turns and decays exactly
//! by `e^(tau lam_a) conj(e^(tau lam_b))`. `lam` is the diagonal of the constant part of `A` plus `sum |l|^2 / 2` for the
//! diagonal `l` of each constant jump: what is left of the diagonal of the whole flow, `-sum |l_a - l_b|^2 / 2`, only
//! decays, so a dephased `rho` is not stiff. The step error: the differences to orders 5 and 3, each in trace norm at
//! most the sum of the lengths of its rows, joined as DOP853 joins them.
use crate::size::resize;
use crate::{eigh, Run, Step, ONE, S};
use qlay_core::{Cpu, Dev, Loc, Prog, Term, C};
use rayon::prelude::*;

/// DOP853 as (stage, weight) rows: the nodes, the stages, the order-8 weights, the weights of the differences to orders
/// 3 and 5, and the rest of its dense output. Stage 12 is the slope at the end; 13 to 15 are for the dense output only.
type Row = &'static [(usize, f64)];
#[rustfmt::skip]
const C8: [f64; 16] = [
    0.0, 0.05260015195876773, 0.0789002279381516, 0.1183503419072274, 0.2816496580927726,
    0.3333333333333333, 0.25, 0.3076923076923077, 0.6512820512820513, 0.6, 0.8571428571428571,
    1.0, 1.0, 0.1, 0.2, 0.7777777777777778,
];
#[rustfmt::skip]
const A8: [Row; 16] = [
    &[],
    &[(0, 0.05260015195876773)],
    &[(0, 0.0197250569845379), (1, 0.0591751709536137)],
    &[(0, 0.02958758547680685), (2, 0.08876275643042054)],
    &[(0, 0.2413651341592667), (2, -0.8845494793282861), (3, 0.924834003261792)],
    &[(0, 0.037037037037037035), (3, 0.17082860872947386), (4, 0.12546768756682242)],
    &[(0, 0.037109375), (3, 0.17025221101954405), (4, 0.06021653898045596), (5, -0.017578125)],
    &[
        (0, 0.03709200011850479), (3, 0.17038392571223998), (4, 0.10726203044637328), (5, -0.015319437748624402),
        (6, 0.008273789163814023),
    ],
    &[
        (0, 0.6241109587160757), (3, -3.3608926294469414), (4, -0.868219346841726), (5, 27.59209969944671),
        (6, 20.154067550477894), (7, -43.48988418106996),
    ],
    &[
        (0, 0.47766253643826434), (3, -2.4881146199716677), (4, -0.590290826836843), (5, 21.230051448181193),
        (6, 15.279233632882423), (7, -33.28821096898486), (8, -0.020331201708508627),
    ],
    &[
        (0, -0.9371424300859873), (3, 5.186372428844064), (4, 1.0914373489967295), (5, -8.149787010746927),
        (6, -18.52006565999696), (7, 22.739487099350505), (8, 2.4936055526796523), (9, -3.0467644718982196),
    ],
    &[
        (0, 2.273310147516538), (3, -10.53449546673725), (4, -2.0008720582248625), (5, -17.9589318631188),
        (6, 27.94888452941996), (7, -2.8589982771350235), (8, -8.87285693353063), (9, 12.360567175794303),
        (10, 0.6433927460157636),
    ],
    B8,
    &[
        (0, 0.056167502283047954), (6, 0.25350021021662483), (7, -0.2462390374708025), (8, -0.12419142326381637),
        (9, 0.15329179827876568), (10, 0.00820105229563469), (11, 0.007567897660545699), (12, -0.008298),
    ],
    &[
        (0, 0.03183464816350214), (5, 0.028300909672366776), (6, 0.053541988307438566), (7, -0.05492374857139099),
        (10, -0.00010834732869724932), (11, 0.0003825710908356584), (12, -0.00034046500868740456),
        (13, 0.1413124436746325),
    ],
    &[
        (0, -0.42889630158379194), (5, -4.697621415361164), (6, 7.683421196062599), (7, 4.06898981839711),
        (8, 0.3567271874552811), (12, -0.0013990241651590145), (13, 2.9475147891527724), (14, -9.15095847217987),
    ],
];
#[rustfmt::skip]
const B8: Row = &[
    (0, 0.054293734116568765), (5, 4.450312892752409), (6, 1.8915178993145003), (7, -5.801203960010585),
    (8, 0.3111643669578199), (9, -0.1521609496625161), (10, 0.20136540080403034), (11, 0.04471061572777259),
];
#[rustfmt::skip]
const E3: Row = &[
    (0, -0.18980075407240762), (5, 4.450312892752409), (6, 1.8915178993145003), (7, -5.801203960010585),
    (8, -0.4226823213237919), (9, -0.1521609496625161), (10, 0.20136540080403034), (11, 0.02265179219836082),
];
#[rustfmt::skip]
const E5: Row = &[
    (0, 0.01312004499419488), (5, -1.2251564463762044), (6, -0.4957589496572502), (7, 1.6643771824549864),
    (8, -0.35032884874997366), (9, 0.3341791187130175), (10, 0.08192320648511571), (11, -0.022355307863886294),
];
#[rustfmt::skip]
const D8: [Row; 4] = [
    &[
        (0, -8.428938276109013), (5, 0.5667149535193777), (6, -3.0689499459498917), (7, 2.38466765651207),
        (8, 2.117034582445028), (9, -0.871391583777973), (10, 2.2404374302607883), (11, 0.6315787787694688),
        (12, -0.08899033645133331), (13, 18.148505520854727), (14, -9.194632392478356), (15, -4.436036387594894),
    ],
    &[
        (0, 10.427508642579134), (5, 242.28349177525817), (6, 165.20045171727028), (7, -374.5467547226902),
        (8, -22.113666853125306), (9, 7.733432668472264), (10, -30.674084731089398), (11, -9.332130526430229),
        (12, 15.697238121770845), (13, -31.139403219565178), (14, -9.35292435884448), (15, 35.81684148639408),
    ],
    &[
        (0, 19.985053242002433), (5, -387.0373087493518), (6, -189.17813819516758), (7, 527.8081592054236),
        (8, -11.57390253995963), (9, 6.8812326946963), (10, -1.0006050966910838), (11, 0.7777137798053443),
        (12, -2.778205752353508), (13, -60.19669523126412), (14, 84.32040550667716), (15, 11.99229113618279),
    ],
    &[
        (0, -25.69393346270375), (5, -154.18974869023643), (6, -231.5293791760455), (7, 357.6391179106141),
        (8, 93.40532418362432), (9, -37.45832313645163), (10, 104.0996495089623), (11, 29.8402934266605),
        (12, -43.53345659001114), (13, 96.32455395918828), (14, -39.17726167561544), (15, -149.72683625798564),
    ],
];
/// The spread of `lam` over the rest of the flow up to which the series is the cheaper way.
const LEAN: f64 = 4.0;

/// What the full way needs at the sizes now.
pub(super) struct Fill {
    /// Whether steps are Taylor series: then `lam` is zero.
    series: bool,
    /// (batch, D)
    lam: Vec<C>,
    /// `A` as the terms of a program, made ready.
    a: (Prog, <Cpu as Dev>::Op),
    /// The jumps that stay still, by batch entry.
    l: Vec<Vec<Sparse>>,
}

/// A jump: where each row starts, and its entries as (row, column, value).
struct Sparse(Vec<usize>, Vec<(u32, u32, C)>);

impl Sparse {
    /// `out += (L z L†)[r, r..]`, with room `w` for a row of `z`.
    fn add(&self, r: usize, z: &[C], w: &mut [C], out: &mut [C]) {
        let (n, row, rest) = (w.len(), &self.1[self.0[r]..self.0[r + 1]], &self.1[self.0[r]..]);
        // each entry of the row on its own, or the row of L z first: whichever is less work
        if row.len().saturating_sub(1) * self.1.len() < 2 * n * row.len() {
            for &(_, c, l) in row {
                let z = &z[c as usize * n..][..n];
                rest.iter().for_each(|&(b, d, m)| out[b as usize - r] += l * m.conj() * z[d as usize]);
            }
        } else {
            w.fill(C::default());
            for &(_, c, l) in row {
                w.iter_mut().zip(&z[c as usize * n..]).for_each(|(w, z)| *w += l * z);
            }
            rest.iter().for_each(|&(b, d, m)| out[b as usize - r] += m.conj() * w[d as usize]);
        }
    }
}

/// The upper half of a Hermitian (D, D) matrix is kept folded: rows `i` and `D - 1 - i`, each from its diagonal on, side
/// by side in a row of `D + 1`. These are the rows in fold `i`, and where each starts. The middle one of an odd D is alone.
fn rows(i: usize, n: usize) -> impl Iterator<Item = (usize, usize)> {
    [(i, 0), (n - 1 - i, n - i)].into_iter().take(if 2 * i + 1 == n { 1 } else { 2 })
}

/// How many folds one piece of parallel work takes: a small matrix is one piece.
fn piece(n: usize) -> usize {
    (4096 / n).max(n / 32).max(16)
}

impl<D: Dev> Run<'_, D> {
    fn fill(&self) -> &Fill {
        self.fill.get_or_init(|| {
            let (n, b) = (self.n, self.b);
            let l: Vec<Vec<Sparse>> = self.l0.iter().map(|l| self.sparse(l, self.t0)).collect();
            // the diagonal of the constant part of A, and the largest sum of sizes in a column of the rest of it
            let (mut lam, mut off) = (vec![C::default(); b * n], 0.0f64);
            for j in (0..n).step_by(64) {
                let w = (n - j).min(64);
                let y = self.d.read(&self.drift(false, self.t0, &self.d.load(&self.unit(j, w)), w));
                let mut sum = vec![0.0; b * w];
                for (i, y) in y.iter().enumerate() {
                    let (bb, r, c) = (i / w / n, i / w % n, i % w);
                    match r == j + c {
                        true => lam[bb * n + r] = *y,
                        false => sum[bb * w + c] += y.norm(),
                    }
                }
                off = sum.into_iter().fold(off, f64::max);
            }
            // the series pays for the whole spread of the flow, the pair for what is left of it without lam: A off its
            // diagonal, and what the jumps feed, at most the largest decay
            let (lo, hi) = lam.iter().fold((f64::MAX, f64::MIN), |(l, h), x| (l.min(x.im), h.max(x.im)));
            let rest = 2.0 * (off + lam.iter().map(|l| -l.re).fold(0.0, f64::max));
            let series = self.h1.is_empty() && self.l1.is_empty() && hi - lo <= LEAN * rest;
            for (bb, l) in l.iter().flat_map(|l| l.iter().enumerate()) {
                l.1.iter().filter(|e| e.0 == e.1).for_each(|e| lam[bb * n + e.0 as usize] += e.2.norm_sqr() / 2.0);
            }
            if series {
                lam.fill(C::default());
            }
            let (p, k, dims) = (self.p, self.dims.len(), &self.dims[..]);
            // the factor of term `t` on `part` at its size now as a dense (n, n) matrix, the identity for none
            let dense = |t: &Term, part: usize| -> Vec<C> {
                let n = dims[part];
                let f = t.f.iter().find(|f| f.0 == part).map(|f| &p.loc[f.1]);
                (0..n * n)
                    .map(|q| (q / n, q % n))
                    .map(|(i, j)| match f {
                        None => C::from(f64::from(i == j)),
                        Some(Loc::Band { off, vals }) if j as isize == i as isize + off => vals[i],
                        Some(Loc::Band { .. }) => C::default(),
                        Some(Loc::Full { d, vals }) => vals[i * d + j],
                    })
                    .collect()
            };
            // A: -i on each term of H, and each L†L written out part by part
            let mut a = p.clone();
            let (neg, b) = ((a.num.len() / a.batch) as u32, a.batch);
            a.num.extend([vec![-1.0; b], vec![-0.5; b]].concat());
            a.h.iter_mut().for_each(|t| t.tape.extend([(11, 0), (3, 0), (0, neg), (3, 0)]));
            for (x, y) in p.l.iter().flat_map(|l| l.iter().flat_map(move |x| l.iter().map(move |y| (x, y)))) {
                let mut f = vec![];
                for q in (0..k).filter(|&q| x.f.iter().chain(&y.f).any(|f| f.0 == q)) {
                    let (n, mx, my) = (dims[q], dense(x, q), dense(y, q));
                    let mut vals = vec![C::default(); n * n];
                    for (x, y) in mx.chunks(n).zip(my.chunks(n)) {
                        for (i, x) in x.iter().enumerate().filter(|x| *x.1 != C::default()) {
                            vals[i * n..].iter_mut().zip(y).for_each(|(v, y)| *v += x.conj() * y);
                        }
                    }
                    f.push((q, a.loc.len()));
                    a.loc.push(Loc::Full { d: n, vals });
                }
                a.h.push(Term {
                    f,
                    tape: [&x.tape[..], &[(9, 0)], &y.tape[..], &[(3, 0), (0, neg + 1), (3, 0)]].concat(),
                });
            }
            let op = Cpu.op(&a, dims, &a.h);
            Fill { series, lam, a: (a, op), l }
        })
    }

    /// Columns `j..j + w` of the identity, for each batch entry.
    fn unit(&self, j: usize, w: usize) -> Vec<C> {
        let mut e = vec![C::default(); self.b * self.n * w];
        (0..self.b * w).for_each(|i| e[(i / w * self.n + j + i % w) * w + i % w] = ONE);
        e
    }

    /// Jump `l` at time `t`, by batch entry.
    fn sparse(&self, l: &[Term], t: f64) -> Vec<Sparse> {
        let (n, mut e) = (self.n, vec![vec![]; self.b]);
        for j in (0..n).step_by(64) {
            let w = (n - j).min(64);
            let mut y = Cpu.zero(self.b * n * w);
            Cpu.apply(self.p, &self.dims, l, &self.p.coef(l, t), false, w, &self.unit(j, w), &mut y);
            for (i, y) in y.into_iter().enumerate().filter(|y| y.1 != C::default()) {
                e[i / w / n].push(((i / w % n) as u32, (j + i % w) as u32, y));
            }
        }
        let each = |mut e: Vec<(u32, u32, C)>| {
            e.sort_by_key(|e| e.0);
            Sparse((0..=n).map(|r| e.partition_point(|e| (e.0 as usize) < r)).collect(), e)
        };
        e.into_iter().map(each).collect()
    }

    /// `rho` from `V` with `r` columns, and its slope at time `t`.
    pub(super) fn to_full(&self, v: &D::Buf, r: usize, t: f64) -> S<D::Buf> {
        let rho = self.rho(v, r, r);
        let k = self.slope(t, &rho);
        S::Full(rho, k)
    }

    /// `V` from `rho`, each batch entry dropping at most `share` (see `chol`), padded to one width, with its jumps at
    /// time `t`; and what that cost in trace distance.
    pub(super) fn to_low(&self, rho: &[C], t: f64, share: f64) -> (S<D::Buf>, Vec<f64>) {
        let n = self.n;
        let vs: Vec<(Vec<C>, usize, f64)> = rho.chunks(n * n).map(|x| chol(x, n, share, !self.p.fall)).collect();
        let r = vs.iter().map(|v| v.1).max().unwrap_or(0).max(1);
        let mut x = vec![C::default(); self.b * n * r];
        for (x, (v, k, _)) in x.chunks_mut(n * r).zip(&vs) {
            (0..n * k).for_each(|i| x[i / k * r + i % k] = v[i]);
        }
        let v = self.d.load(&x);
        let lv = self.jumps(t, &v, r);
        (S::Low(v, r, lv), vs.iter().map(|v| v.2).collect())
    }

    /// The slope of Hermitian `z` at time `t`, less the part of `lam`, folded.
    pub(super) fn slope(&self, t: f64, z: &Vec<C>) -> Vec<C> {
        let mut y = self.folded();
        self.slope_to(t, z, &mut Cpu.zero(z.len()), &mut y);
        y
    }

    /// `slope` into `y`, with room `v` for `A z`.
    fn slope_to(&self, t: f64, z: &Vec<C>, v: &mut Vec<C>, y: &mut [C]) {
        let (n, f, k) = (self.n, self.fill(), piece(self.n));
        v.fill(C::default());
        Cpu.on(&f.a.1, &f.a.0.coef(&f.a.0.h, t), false, n, z, v);
        let moving: Vec<Vec<Sparse>> = self.l1.iter().map(|l| self.sparse(l, t)).collect();
        for (b, y) in y.chunks_mut(n.div_ceil(2) * (n + 1)).enumerate() {
            let (z, v, lam) = (&z[b * n * n..][..n * n], &v[b * n * n..][..n * n], &f.lam[b * n..][..n]);
            y.par_chunks_mut(k * (n + 1)).enumerate().for_each(|(q, y)| {
                let mut w = vec![C::default(); n];
                for (j, y) in y.chunks_mut(n + 1).enumerate() {
                    for (r, o) in rows(q * k + j, n) {
                        let (y, z, v) = (&mut y[o..][..n - r], &z[r * n + r..], &v[r * n + r..]);
                        match f.series {
                            true => y.copy_from_slice(&v[..n - r]),
                            false => y
                                .iter_mut()
                                .zip(z)
                                .zip(v)
                                .zip(&lam[r..])
                                .for_each(|(((y, z), v), l)| *y = v - (lam[r] + l.conj()) * z),
                        }
                    }
                }
                // V†, a whole row of V at a time for all the rows here, so that reading across V stays in cache
                for (c, v) in v.chunks(n).enumerate() {
                    for (j, y) in y.chunks_mut(n + 1).enumerate() {
                        rows(q * k + j, n).filter(|x| x.0 <= c).for_each(|(r, o)| y[o + c - r] += v[r].conj());
                    }
                }
                for (j, y) in y.chunks_mut(n + 1).enumerate() {
                    for (r, o) in rows(q * k + j, n) {
                        let y = &mut y[o..][..n - r];
                        f.l.iter().chain(&moving).for_each(|l| l[b].add(r, z, &mut w, y));
                        y[0].im = 0.0;
                    }
                }
            });
        }
    }

    /// Room for a folded matrix by batch entry.
    fn folded(&self) -> Vec<C> {
        vec![C::default(); self.b * self.n.div_ceil(2) * (self.n + 1)]
    }

    /// A folded matrix made whole in `y`, (batch, D, D).
    fn whole(&self, x: &[C], y: &mut [C]) {
        let (n, m, k) = (self.n, self.n.div_ceil(2), piece(self.n));
        for (x, y) in x.chunks(m * (n + 1)).zip(y.chunks_mut(n * n)) {
            y.par_chunks_mut(k * n).enumerate().for_each(|(q, y)| {
                let (lo, hi) = (q * k, q * k + y.len() / n);
                for r in 0..hi {
                    let row = &x[if r < m { r * (n + 1) } else { (n - 1 - r) * (n + 1) + r + 1 }..][..n - r];
                    if r >= lo {
                        y[(r - lo) * n + r..][..n - r].copy_from_slice(row);
                    }
                    (lo.max(r + 1)..hi).for_each(|a| y[(a - lo) * n + r] = row[a - r].conj());
                }
            });
        }
    }

    /// A state inside a step (see `Step`) as `rho`.
    pub(super) fn opened(&self, x: &[C]) -> S<D::Buf> {
        let mut rho = vec![C::default(); self.b * self.n * self.n];
        self.whole(x, &mut rho);
        S::Full(rho, vec![])
    }

    /// `sum w E(tau) x` over `(w, tau, x)`, folded, where `E(tau)_ab = e^(tau lam_a) conj(e^(tau lam_b))` and each `x` is
    /// folded or whole.
    fn mix(&self, xs: &[(f64, f64, &[C])]) -> Vec<C> {
        let (n, m, lam, whole) = (self.n, self.n.div_ceil(2), &self.fill().lam, self.b * self.n * self.n);
        let e: Vec<Vec<C>> = xs.iter().map(|&(_, tau, _)| lam.iter().map(|l| (l * tau).exp()).collect()).collect();
        let mut y = self.folded();
        y.par_chunks_mut(n + 1).with_min_len(piece(n)).enumerate().for_each(|(q, y)| {
            for (r, o) in rows(q % m, n) {
                let a = q / m * n + r;
                for (&(w, _, x), e) in xs.iter().zip(&e) {
                    let x = if x.len() == whole { &x[a * n + r..] } else { &x[q * (n + 1) + o..] };
                    let s = w * e[a];
                    y[o..][..n - r].iter_mut().zip(x).zip(&e[a..]).for_each(|((y, x), e)| *y += s * e.conj() * x);
                }
            }
        });
        y
    }

    /// At least the trace norm of a folded matrix, by batch entry: the sum of the lengths of its rows.
    fn len(&self, x: &[C]) -> Vec<f64> {
        let n = self.n;
        let one = |x: &[C]| {
            let mut s = vec![0.0; n];
            for (i, x) in x.chunks(n + 1).enumerate() {
                for (r, o) in rows(i, n) {
                    let mut own = x[o].norm_sqr();
                    for (s, x) in s[r + 1..].iter_mut().zip(&x[o + 1..]) {
                        own += x.norm_sqr();
                        *s += x.norm_sqr();
                    }
                    s[r] += own;
                }
            }
            s.iter().map(|s| s.sqrt()).sum()
        };
        x.chunks(n.div_ceil(2) * (n + 1)).map(one).collect()
    }

    /// The traces of a folded matrix, by batch entry.
    fn traces(&self, x: &[C]) -> Vec<f64> {
        let n = self.n;
        let one = |x: &[C]| x.chunks(n + 1).enumerate().flat_map(|(i, x)| rows(i, n).map(|r| x[r.1].re)).sum();
        x.chunks(n.div_ceil(2) * (n + 1)).map(one).collect()
    }

    /// The end of a step: `y`, its slope `k` and the states `inside`, all folded, brought back to total chance 1, where a
    /// change in it is step error too.
    fn done(&self, mut y: Vec<C>, mut k: Vec<C>, est: Vec<f64>, mut inside: Vec<Vec<C>>) -> Step<D::Buf> {
        let (tr, size) = (self.traces(&y), y.len() / self.b);
        let est = est.iter().zip(&tr).map(|(e, &t)| e + self.defect(t, 0.0, self.n)).collect();
        let one = |x: &mut [C], tr: &[f64]| {
            if !self.p.fall {
                x.chunks_mut(size).zip(tr).for_each(|(x, t)| x.iter_mut().for_each(|x| *x /= t));
            }
        };
        one(&mut y, &tr);
        one(&mut k, &tr);
        for x in &mut inside {
            let tr = self.traces(x);
            one(x, &tr);
        }
        let S::Full(rho, _) = self.opened(&y) else { unreachable!() };
        Step { s: S::Full(rho, k), est, drop: vec![0.0; self.b], mid: vec![], inside, cols: 0 }
    }

    /// One step of `rho`, whose slope at `s` is `k1`, to `s + h`: `rho` and its slope there, the state at each time of
    /// `ask` inside, and an estimate of the step's error by batch entry, which is wanted under `ok`. Working memory: at
    /// most 10 copies of `rho`, with 4 times inside.
    pub(super) fn step_full(&self, rho: &[C], k1: &[C], s: f64, h: f64, ok: f64, ask: &[f64]) -> Step<D::Buf> {
        match self.fill().series {
            true => self.series(rho, k1, s, h, ok, ask),
            false => self.pair(rho, k1, s, h, ok, ask),
        }
    }

    /// A step turned down, with an error that asks for half of it.
    fn half(&self, ok: f64) -> Step<D::Buf> {
        Step {
            s: S::Full(vec![], vec![]),
            est: vec![2.0 * ok; self.b],
            drop: vec![],
            mid: vec![],
            inside: vec![],
            cols: 0,
        }
    }

    /// The step by the Taylor series of a flow that stays still.
    fn series(&self, rho: &[C], k1: &[C], s: f64, h: f64, ok: f64, ask: &[f64]) -> Step<D::Buf> {
        let (mut y, mut x, size) = (self.mix(&[(1.0, 0.0, rho)]), k1.to_vec(), k1.len());
        let mut inside = y.repeat(ask.len());
        let (mut z, mut v) = (Cpu.zero(rho.len()), Cpu.zero(rho.len()));
        let most = |x: &[C]| self.len(x).into_iter().sum::<f64>();
        // terms that grow far past rho cancel each other, and leave their rounding: kept far under ok, as is the first
        // term left out
        let small = ok / 1024.0;
        let (first, limit) = (most(&y), (small / f64::EPSILON).clamp(10.0, 1e6));
        let mut top = 0.0f64;
        let mut k = 0;
        let e = loop {
            k += 1;
            let w = h / k as f64;
            let ch = piece(self.n) * (self.n + 1);
            y.par_chunks_mut(ch).zip(x.par_chunks_mut(ch)).for_each(|(y, x)| {
                y.iter_mut().zip(x).for_each(|(y, x)| {
                    *x *= w;
                    *y += *x;
                });
            });
            let e = most(&x);
            inside.par_chunks_mut(size).zip(ask).with_min_len((1 << 15) / size + 1).for_each(|(y, a)| {
                let w = ((a - s) / h).powi(k);
                // early in the step the terms soon count for nothing
                if w * e > small / 64.0 {
                    y.iter_mut().zip(&x).for_each(|(y, x)| *y += w * x);
                }
            });
            if e <= small {
                break e;
            }
            if e.is_nan() || e > limit * first {
                return self.half(ok);
            }
            top = e.max(top);
            self.whole(&x, &mut z);
            self.slope_to(s, &z, &mut v, &mut x);
        };
        // a step twice as long squares the growth, and more
        let hold = if top > limit.sqrt() / 4.0 * first { ok / 256.0 } else { 0.0 };
        self.whole(&y, &mut z);
        self.slope_to(s + h, &z, &mut v, &mut x);
        drop((z, v));
        self.done(y, x, vec![(2.0 * e).max(hold); self.b], inside.chunks(size).map(|x| x.to_vec()).collect())
    }

    /// The step by DOP853.
    fn pair(&self, rho: &[C], k1: &[C], s: f64, h: f64, ok: f64, ask: &[f64]) -> Step<D::Buf> {
        // a time inside takes slopes back over part of the step, where what decays would grow
        let fast = self.fill().lam.iter().map(|l| -l.re).fold(0.0, f64::max);
        if !ask.is_empty() && 2.0 * h * fast > 6.0 {
            return self.half(ok.max(self.p.blur(s, h)));
        }
        // E(c h) rho, if `with`, and sum_j h w_j E((c - c_j) h) k_j
        let sum = |ks: &[Vec<C>], w: &[(usize, f64)], c: f64, with: bool| {
            let mut xs: Vec<(f64, f64, &[C])> = if with { vec![(1.0, c * h, rho)] } else { vec![] };
            xs.extend(w.iter().map(|&(j, w)| (h * w, (c - C8[j]) * h, if j == 0 { k1 } else { &ks[j][..] })));
            self.mix(&xs)
        };
        let (mut z, mut v) = (Cpu.zero(rho.len()), Cpu.zero(rho.len()));
        let mut slope = |x: Vec<C>, c: f64| {
            self.whole(&x, &mut z);
            let mut x = x;
            self.slope_to(s + c * h, &z, &mut v, &mut x);
            x
        };
        let mut ks: Vec<Vec<C>> = vec![vec![]; 16];
        for i in 1..12 {
            ks[i] = slope(sum(&ks, A8[i], C8[i], true), C8[i]);
            // a stage's slope is kept until the last sum that reads it
            let read = |j: usize| A8[i + 1..].iter().chain([&E3, &E5]).any(|r| r.iter().any(|x| x.0 == j));
            (1..i).filter(|&j| !read(j)).for_each(|j| ks[j] = vec![]);
        }
        // joined as DOP853 does, so that the estimate goes as the order-8 error
        let (e5, e3) = (self.len(&sum(&ks, E5, 1.0, false)), self.len(&sum(&ks, E3, 1.0, false)));
        let est = e5.iter().zip(e3).map(|(&a, b)| if a > 0.0 { a * a / (a * a + 0.01 * b * b).sqrt() } else { a });
        let mut est: Vec<f64> = est.collect();
        let ok = if est.iter().any(|&e| e > ok) { ok.max(self.p.blur(s, h)) } else { ok };
        let y = sum(&ks, B8, 1.0, true);
        ks[12] = slope(y.clone(), 1.0);
        if !ask.is_empty() && est.iter().all(|&e| e <= ok) {
            for i in 13..16 {
                ks[i] = slope(sum(&ks, A8[i], C8[i], true), C8[i]);
            }
            // what decays fast may be right at the end and far off inside. The size of the last piece there is 800 times
            // the error, which is not carried on, so 8 times `ok` will do
            let last = self.len(&sum(&ks, D8[3], 1.0, false));
            est.iter_mut().zip(last).for_each(|(e, l)| *e = e.max(l / 6400.0));
        }
        let ask = if est.iter().all(|&e| e <= ok) { ask } else { &[] };
        drop((z, v));
        // the dense output's polynomial in the share of the step as a weight for each stage
        let at = |a: &f64| {
            let u = (a - s) / h;
            let of = |r: Row, j: usize| r.iter().find(|x| x.0 == j).map_or(0.0, |x| x.1);
            let weight = |j: usize| {
                let (b, one, end) = (of(B8, j), f64::from(j == 0), f64::from(j == 12));
                let f = [b, one - b, 2.0 * b - one - end, of(D8[0], j), of(D8[1], j), of(D8[2], j), of(D8[3], j)];
                f.iter().enumerate().rev().fold(0.0, |y, (i, f)| (y + f) * if i % 2 == 0 { u } else { 1.0 - u })
            };
            let w: Vec<(usize, f64)> = (0..16).map(|j| (j, weight(j))).filter(|w| w.1 != 0.0).collect();
            sum(&ks, &w, u, true)
        };
        let inside = ask.iter().map(at).collect();
        self.done(y, std::mem::take(&mut ks[12]), est, inside)
    }

    /// At least `|L rho|_1` for `rho` with slope `k`, by batch entry.
    pub(super) fn motion_full(&self, rho: &[C], k: &[C]) -> Vec<f64> {
        let (n, m, lam, mut k) = (self.n, self.n.div_ceil(2), &self.fill().lam, k.to_vec());
        for (q, k) in k.chunks_mut(n + 1).enumerate() {
            for (r, o) in rows(q % m, n) {
                let a = q / m * n + r;
                let row = k[o..][..n - r].iter_mut().zip(&rho[a * n + r..]).zip(&lam[a..]);
                row.for_each(|((k, x), l)| *k += (lam[a] + l.conj()) * x);
            }
        }
        self.len(&k)
    }

    /// The mean of each tracked operator in `rho` at time `t`, (batch, track).
    pub(super) fn look_full(&self, t: f64, rho: &[C]) -> Vec<C> {
        let (n, x) = (self.n, self.d.load(rho));
        let ms: Vec<Vec<C>> = self
            .p
            .track
            .iter()
            .map(|o| {
                let mut y = self.zero(n);
                self.op(o, ONE, t, false, &x, n, &mut y);
                self.d.read(&y).chunks(n * n).map(|y| (0..n).map(|a| y[a * n + a]).sum()).collect()
            })
            .collect();
        (0..self.b).flat_map(|b| ms.iter().map(move |m| m[b])).collect()
    }
}

/// `V` with `V V† = rho`, (n, n), by pivoted Cholesky, stopping once the rest is under `share`. Gives `V`, at trace 1
/// with `norm`, its columns, and what that costs in trace distance: at most twice a bound on the rest's trace norm, the
/// sum of the lengths of its rows, which counts its negative part too. A `rho` a little under 0, as between two steps,
/// may have a next to empty level whose row is not, which Cholesky blows up: then `V` is the positive part of `rho`.
pub(super) fn chol(rho: &[C], n: usize, share: f64, norm: bool) -> (Vec<C>, usize, f64) {
    // the columns so far, each as a row of conj(V), the diagonal of the rest, and its rows not yet taken
    let (mut v, mut d): (Vec<C>, Vec<f64>) = (vec![], (0..n).map(|i| rho[i * n + i].re).collect());
    let (mut left, mut next): (Vec<usize>, f64) = ((0..n).collect(), f64::INFINITY);
    // row i of the rest
    let row = |v: &[C], i: usize| {
        let mut c = rho[i * n..][..n].to_vec();
        for v in v.chunks(n) {
            let w = v[i].conj();
            c.iter_mut().zip(v).for_each(|(c, v)| *c -= w * v);
        }
        c
    };
    let mut rest = loop {
        // the trace of the rest is cheap, and at most its trace norm: the bound is worked out only once that is small
        let tr: f64 = left.iter().map(|&i| d[i].abs()).sum();
        let p = left.iter().copied().max_by(|&i, &j| d[i].total_cmp(&d[j])).filter(|&p| d[p] > 0.0);
        if p.is_none() || tr <= share.min(next) {
            let len = |&i: &usize| {
                let c = row(&v, i);
                left.iter().map(|&j| c[j].norm_sqr()).sum::<f64>().sqrt()
            };
            // no threads for a small one, where handing over costs more than the work
            let rest: f64 = match n < 200 {
                true => left.iter().map(len).sum(),
                false => left.par_iter().map(len).collect::<Vec<_>>().iter().sum(),
            };
            if p.is_none() || rest <= share {
                break rest;
            }
            next = tr / 4.0;
        }
        let p = p.expect("a row is left");
        let (mut c, s) = (row(&v, p), d[p].sqrt().recip());
        c.iter_mut().for_each(|c| *c *= s);
        d.iter_mut().zip(&c).for_each(|(d, c)| *d -= c.norm_sqr());
        left.retain(|&i| i != p);
        v.extend(c);
    };
    if rest > share {
        if let Ok((s, u)) = eigh(rho, n) {
            // the eigenvalues rise: those in front, under 0 or next to nothing, go
            let (mut k, mut off) = (0, 0.0);
            while k < n - 1 && (s[k] <= 0.0 || off + s[k] <= share) {
                (k, off) = (k + 1, off + s[k].abs());
            }
            let root = |j: usize| s[j].max(0.0).sqrt();
            v = (0..n * (n - k)).map(|q| u[(q % n, n - 1 - q / n)].conj() * root(n - 1 - q / n)).collect();
            rest = off;
        }
    }
    let r = v.len() / n;
    let s = if norm { v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt().recip() } else { 1.0 };
    ((0..n * r).map(|i| v[i % r * n + i / r].conj() * s).collect(), r, 2.0 * rest)
}

/// `rho`, (batch, D, D) at sizes `from`, padded with zeros or cut to `to` on both sides.
pub(super) fn both(rho: &[C], from: &[usize], to: &[usize]) -> Vec<C> {
    let (f, t): (usize, usize) = (from.iter().product(), to.iter().product());
    let flip = |x: &[C], r: usize, c: usize| -> Vec<C> {
        x.chunks(r * c).flat_map(|x| (0..r * c).map(move |i| x[i % r * c + i / r])).collect()
    };
    flip(&resize(&flip(&resize(rho, from, to, f), t, f), from, to, t), t, t)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `V V†` is `rho` to within what `chol` says it costs, under `share`, with no more columns than the rank.
    #[test]
    fn chol_costs_what_it_says() {
        for (n, r) in [(1, 1), (5, 5), (40, 7), (210, 3)] {
            // column k has weight 10^-k
            let v: Vec<C> = (0..n * r)
                .map(|q| C::from_polar(0.1f64.powi((q % r) as i32), ((q + 1) * (q + 3)) as f64) / (n as f64).sqrt())
                .collect();
            let full = |v: &[C], r: usize| -> Vec<C> {
                (0..n * n).map(|q| (0..r).map(|k| v[q / n * r + k] * v[q % n * r + k].conj()).sum()).collect()
            };
            let rho = full(&v, r);
            for share in [1e-3, 1e-9] {
                let (x, k, cost) = chol(&rho, n, share, false);
                let (y, mut off) = (full(&x, k), 0.0);
                (0..n).for_each(|i| {
                    off += (0..n).map(|j| (y[i * n + j] - rho[i * n + j]).norm_sqr()).sum::<f64>().sqrt()
                });
                assert!(
                    k <= r.min(n) + 1 && cost <= 2.0 * share && off <= cost + 1e-12,
                    "{n} {r} {share}: {k} {cost} {off}"
                );
            }
        }
    }

    /// Inside a step `rho` may be a little under 0: `V` is still as near to it as its positive part is.
    #[test]
    fn chol_of_a_rho_a_little_under_0() {
        for (n, seed) in (2..9).flat_map(|n| (1..200).map(move |s| (n, s))) {
            let x = |q: usize, s: f64| C::from_polar(1.0, (q * q + 1) as f64 * s * seed as f64);
            let off = |i: usize, j: usize| 1e-8 * (x(i * n + j, 0.37) + x(j * n + i, 0.37).conj());
            let pure = |i: usize, j: usize| x(i, 0.71) * x(j, 0.71).conj() / n as f64;
            let rho: Vec<C> = (0..n * n).map(|q| pure(q / n, q % n) + off(q / n, q % n)).collect();
            let cost = chol(&rho, n, 1e-7, true).2;
            assert!(cost < 1e-6, "{n} {seed}: {cost:e}");
        }
    }

    /// Strong random jumps over a long run: `rho` stays Hermitian to rounding, at trace 1, and bounded.
    #[test]
    fn strong_random_jumps_keep_rho_hermitian() {
        let r = |k: usize, s: f64| (0..k).map(|i| C::new((i as f64 * s).sin(), (i as f64 * s * 1.3).cos())).collect();
        let n = 6;
        let mut h: Vec<C> = r(n * n, 0.9);
        (0..n * n).for_each(|q| h[q] = (h[q] + h[q % n * n + q / n].conj()) * 0.5);
        let p = Prog {
            dims: vec![n],
            cap: vec![n],
            batch: 1,
            loc: vec![
                Loc::Full { d: n, vals: h },
                Loc::Full { d: n, vals: r(n * n, 1.7) },
                Loc::Full { d: n, vals: r(n * n, 2.9) },
            ],
            h: vec![Term { f: vec![(0, 0)], tape: vec![(0, 0)] }],
            l: vec![
                vec![Term { f: vec![(0, 1)], tape: vec![(0, 1)] }],
                vec![Term { f: vec![(0, 2)], tape: vec![(0, 1)] }],
            ],
            num: vec![1.0, 3.0],
            ..Default::default()
        };
        let all = Default::default();
        let run = Run::new(&Cpu, &p, &all, 0.0, vec![n]).unwrap();
        let v: Vec<C> = (0..n * n).map(|q| C::from(f64::from(q / n == q % n) / (n as f64).sqrt())).collect();
        for way in [Run::series, Run::pair] {
            let S::Full(mut rho, mut k) = run.to_full(&v, n, 0.0) else { panic!() };
            let h = 1e-3;
            for i in 0..20_000 {
                let S::Full(y, ky) = way(&run, &rho, &k, i as f64 * h, h, 1e-9, &[]).s else { panic!() };
                (rho, k) = (y, ky);
            }
            let off = (0..n * n).map(|q| (rho[q] - rho[q % n * n + q / n].conj()).norm()).fold(0.0, f64::max);
            let tr = (0..n).map(|a| rho[a * n + a].re).sum::<f64>();
            let big = rho.iter().map(|x| x.norm()).fold(0.0, f64::max);
            assert!(off < 1e-13 && (tr - 1.0).abs() < 1e-9 && big <= 1.0, "off Hermitian {off}, {tr}, {big}");
        }
    }

    /// The slope and the diagonal part `lam` add up to the flow of a dense `H` and dense jumps at the sizes now:
    /// two parts, one cut below its cap, bands and Fulls, jumps of two terms with complex and moving numbers, batch 2.
    #[test]
    fn slope_and_lam_make_the_flow() {
        let r = |k: usize, s: f64| (0..k).map(|i| C::new((i as f64 * s).sin(), (i as f64 * s * 1.7).cos())).collect();
        let loc = vec![
            Loc::Band { off: 1, vals: r(4, 0.3) },
            Loc::Band { off: -1, vals: r(4, 0.7) },
            Loc::Full { d: 4, vals: r(16, 1.1) },
            Loc::Full { d: 2, vals: r(4, 1.9) },
            Loc::Band { off: 0, vals: r(2, 2.3) },
        ];
        let t = |f: Vec<(usize, usize)>, tape: Vec<(u8, u32)>| Term { f, tape };
        let p = Prog {
            dims: vec![4, 2],
            cap: vec![4, 2],
            batch: 2,
            loc,
            h: vec![
                t(vec![(0, 0), (1, 3)], vec![(0, 0)]),
                t(vec![(0, 2)], vec![(0, 1), (1, 0), (3, 0)]),
                t(vec![(1, 4)], vec![(0, 2)]),
            ],
            l: vec![
                vec![t(vec![(0, 0)], vec![(0, 1)]), t(vec![(0, 2), (1, 4)], vec![(0, 2), (11, 0), (3, 0)])],
                vec![t(vec![(1, 3)], vec![(0, 0), (7, 0), (1, 0), (3, 0)]), t(vec![(0, 1), (1, 4)], vec![(0, 3)])],
            ],
            num: vec![0.3, -0.4, 0.7, 0.2, 1.1, 0.5, 0.9, -0.6],
            ..Default::default()
        };
        let dims = vec![3, 2];
        let (n, b, at) = (6, 2, 0.4);
        let all = Default::default();
        let run = Run::new(&Cpu, &p, &all, 0.0, dims.clone()).unwrap();
        // each term as a dense (n, n) matrix by the core's apply, and the sum of terms by batch entry
        let id: Vec<C> = (0..n * n).map(|q| C::from(f64::from(q / n == q % n))).collect();
        let sum = |ts: &[Term], bb: usize| {
            let c = p.coef(ts, at);
            let mut y = vec![C::default(); n * n];
            for (k, t) in ts.iter().enumerate() {
                let mut one = Prog { batch: 1, ..p.clone() };
                one.num = p.num.iter().skip(bb).step_by(b).copied().collect();
                Cpu.apply(&one, &dims, std::slice::from_ref(t), &[c[k * b + bb]], false, n, &id, &mut y);
            }
            y
        };
        let mul = |x: &[C], y: &[C]| -> Vec<C> {
            (0..n * n).map(|q| (0..n).map(|k| x[q / n * n + k] * y[k * n + q % n]).sum()).collect()
        };
        let dag = |x: &[C]| -> Vec<C> { (0..n * n).map(|q| x[q % n * n + q / n].conj()).collect() };
        let z: Vec<C> = (0..b * n * n)
            .map(|q| {
                let (i, j) = (q % (n * n) / n, q % n);
                let w = C::new((i * 7 + j * 3 + q / 36) as f64 * 0.1, 0.0).sin();
                if i == j {
                    C::from(w.re)
                } else if i < j {
                    w * C::new(0.3, 0.8)
                } else {
                    (C::new(((j * 7 + i * 3 + q / 36) as f64 * 0.1).sin(), 0.0) * C::new(0.3, 0.8)).conj()
                }
            })
            .collect();
        let S::Full(got, _) = run.opened(&run.slope(at, &z)) else { panic!() };
        let lam = &run.fill().lam;
        for bb in 0..b {
            let zb = &z[bb * n * n..][..n * n];
            let h = sum(&p.h, bb);
            // A z + z A† + sum L z L†, with A = -iH - sum L†L / 2: the flow, for any H
            let (hz, zh) = (mul(&h, zb), mul(zb, &dag(&h)));
            let mut want: Vec<C> = (0..n * n).map(|q| C::new(0.0, -1.0) * (hz[q] - zh[q])).collect();
            for l in &p.l {
                let l = sum(l, bb);
                let (ll, lzl) = (mul(&dag(&l), &l), mul(&mul(&l, zb), &dag(&l)));
                let (llz, zll) = (mul(&ll, zb), mul(zb, &ll));
                (0..n * n).for_each(|q| want[q] += lzl[q] - 0.5 * (llz[q] + zll[q]));
            }
            for q in 0..n * n {
                let (i, j) = (q / n, q % n);
                let have = got[bb * n * n + q] + (lam[bb * n + i] + lam[bb * n + j].conj()) * zb[q];
                assert!((have - want[q]).norm() < 1e-12, "batch {bb} entry {q}: {have} against {}", want[q]);
            }
        }
    }
}
