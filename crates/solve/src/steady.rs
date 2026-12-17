//! Where an open system settles: `A rho + rho A† + sum L rho L† = 0`, with `A = -i H - sum L†L / 2` as in `flow`.
//!
//! `S rho = A rho + rho A†` is solved exactly in the Schur basis of `A` (eigenvectors of a driven, damped mode are too
//! close to parallel to use). The map `rho -> rho - S⁻¹ R rho`, with `R` the whole right side applied term by term,
//! keeps exactly the steady states fixed, so `S` only steers. A short block Arnoldi loop finds the fixed points; a
//! second one means more than one steady state. When `A` has an undamped state, `S` uses `A` shifted a little, which
//! `R` corrects for by itself.
//!
//! Small systems skip the loop: a sparse LU of the whole equation is quicker there (`direct`).
use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::evd::{hessenberg, ComputeEigenvectors};
use faer::linalg::gevd::{qz_cplx, GeneralizedSchurParams};
use faer::linalg::householder;
use faer::linalg::matmul::matmul;
use faer::prelude::*;
use faer::sparse::linalg::qr::factorize_symbolic_qr;
use faer::sparse::linalg::solvers;
use faer::sparse::{SparseColMat, Triplet};
use faer::traits::ComplexField;
use faer::{Accum, Auto, Conj, Side};
use qlay_core::{Dev, Err, Loc, Out, Prog, C};
use rayon::prelude::*;
use std::sync::mpsc::{channel, RecvTimeoutError};

pub use solve::solve;
mod solve;

/// Krylov vectors added per restart. Two more are held: the block it starts from.
const M: usize = 12;
/// The first cycle's
const FIRST: usize = 6;
/// Ritz vectors kept at a restart
const KEEP: usize = 6;
/// How closely the answer is found before the mean of each `L` is read off it.
const ROUGH: f64 = 1e-2;
/// The least damping `S` is given, as a share of the most.
const SHIFT: f64 = 1e-4;
/// Bytes the LU may take on the QR fill bound, a little under what it holds, shared by the entries settled at once. Past
/// it, the map. In 64 bits it would hold more than QuTiP does on 200 levels, so there it must do with 32.
const LU: f64 = 9e8;
/// An answer: `V` row by row, its columns, its error and the map steps taken
type Answer = (Vec<C>, usize, f64, usize);
/// One entry of a real system
type Entry = Triplet<usize, usize, f64>;
/// The nonzero entries of a column
type Column = Vec<(usize, C)>;
/// Marks for the entries of `rho` in `system`: not met yet, or left out
const NEW: usize = usize::MAX;
const OUT: usize = usize::MAX - 1;
/// Map steps before it gives up.
const STEPS: usize = 1000;
/// The final goal, as a part of tol: means are read closer than the distance between states.
const FIN: f64 = 0.1;

/// Levels in all, half of them in one part, from which a part that is too small is asked whether it runs away. Alone, a
/// mode with 440 quanta or so still passes.
const GROWN: usize = 256;

/// Each batch entry's steady state at full size, with `H` and the noise at `t = 0`. `Full` at time infinity when a part
/// that could grow is too small, at NaN when it would be at any size.
pub fn steady<D: Dev>(d: &D, p: &Prog, tol: f64) -> Result<Out, Err> {
    if p.l.is_empty() {
        return Err(Err::Fail("no noise, so no single steady state".into()));
    }
    let mut o = Out::default();
    let count = p.num.len() / p.batch;
    // the same with a quarter less of each part sized by qlay
    let cap = (0..p.cap.len()).map(|k| {
        let c = p.cap[k];
        if c > p.dims[k] {
            c.saturating_sub(reach(p, k).max(c / 4)).max(1)
        } else {
            c
        }
    });
    let cap: Vec<_> = cap.collect();
    let less = Prog { dims: cap.clone(), cap, ..p.clone() };
    let (ops, less_ops) = (ops(d, p), (less.cap != p.cap).then(|| ops(d, &less)));
    let room = LU / rayon::current_num_threads().min(p.batch).max(1) as f64;
    // swept values side by side, each settled on its own
    let mut each: Vec<Result<Answer, Err>> = (0..p.batch)
        .into_par_iter()
        .map(|b| {
            let one =
                |p: &Prog| Prog { batch: 1, num: (0..count).map(|i| p.num[i * p.batch + b]).collect(), ..p.clone() };
            let s = one(p);
            let out = settle(&Sys::new(d, &s, &ops), tol, room)?;
            let Some(ops) = &less_ops else { return Ok(out) };
            // A part that could grow is too small when cutting it moves the state: in gain stronger than loss at any size.
            let (rho, goal) = (full(&out), (1.0 - FIN) * tol);
            let over = small(&s, |i, j| rho[(i, j)], goal);
            let less = one(&less);
            let cut = if over.is_some_and(|k| rho.nrows() < GROWN || 2 * s.cap[k] < GROWN) {
                None
            } else {
                match settle(&Sys::new(d, &less, ops), tol, room) {
                    Ok(o) => Some((full(&o), o.2)),
                    Err(Err::Fail(_)) => None,
                    Err(e) => return Err(e),
                }
            };
            let (part, t) = match (over, cut) {
                // It runs away when its top levels hold the same share at both sizes. The share of a real state rises
                // just before a size holds it, and falls after.
                (Some(k), Some((cut, _))) if (top(&s, &rho, k) / top(&less, &cut, k) - 1.0).abs() < 0.09 => {
                    (over, f64::NAN)
                }
                // A slow system moves by more than the cut takes off. How much more, it shows with a quarter less.
                (None, Some((cut, err))) => {
                    (small(&s, |i, j| rho[(i, j)], goal / pull(&s, &rho, &less, &cut, out.2 + err)), f64::INFINITY)
                }
                _ => (over, f64::INFINITY),
            };
            part.map_or(Ok(out), |part| Err(Err::Full { part, t }))
        })
        .collect();
    let gone = |e: &Result<_, Err>| matches!(e, Err(Err::Full { t, .. }) if t.is_nan());
    if let Some(k) = each.iter().position(gone) {
        each.swap(0, k);
    }
    for e in each {
        let (v, r, err, steps) = e?;
        o.dims.push(vec![p.cap.clone()]);
        o.r.push(vec![r]);
        o.v.push(vec![v]);
        o.err.push(err);
        o.steps += steps;
    }
    Ok(o)
}

/// `H` and each `L` made ready once, for all swept values: built before the threads start, so which of them merge
/// does not depend on how many there are.
fn ops<D: Dev>(d: &D, p: &Prog) -> (Option<D::Op>, Vec<D::Op>) {
    let one = Prog { batch: 1, num: vec![], ..p.clone() };
    ((!p.h.is_empty()).then(|| d.op(&one, &p.cap, &p.h)), p.l.iter().map(|l| d.op(&one, &p.cap, l)).collect())
}

/// One batch entry: `H` and each `L` with their numbers, on `(n, n)` matrices row by row.
struct Sys<'a, D: Dev> {
    d: &'a D,
    p: &'a Prog,
    n: usize,
    /// `-i` times the numbers of `H`, and `H` (none when it has no terms)
    h: (Vec<C>, Option<&'a D::Op>),
    l: Vec<(Vec<C>, &'a D::Op)>,
}

impl<'a, D: Dev> Sys<'a, D> {
    fn new(d: &'a D, p: &'a Prog, (h, l): &'a (Option<D::Op>, Vec<D::Op>)) -> Self {
        let c = p.coef(&p.h, 0.0).iter().map(|c| -C::i() * c).collect();
        let l = p.l.iter().zip(l).map(|(t, o)| (p.coef(t, 0.0), o)).collect();
        Sys { d, p, n: p.cap.iter().product(), h: (c, h.as_ref()), l }
    }

    /// `sum_k c_k T_k x`, or its mirror, on the device
    fn op(&self, (c, o): &(Vec<C>, &D::Op), dag: bool, x: &D::Buf) -> D::Buf {
        let mut y = self.d.zero(self.n * self.n);
        self.d.on(o, c, dag, self.n, x, &mut y);
        y
    }

    /// `A x`
    fn a(&self, x: &D::Buf) -> D::Buf {
        let mut y = self.d.zero(self.n * self.n);
        if let (c, Some(o)) = &self.h {
            self.d.on(o, c, false, self.n, x, &mut y);
        }
        for l in &self.l {
            self.d.axpy(&[C::from(-0.5)], &self.op(l, true, &self.op(l, false, x)), &mut y);
        }
        y
    }

    /// `R x = A x + x A† + sum L x L†`, the right side of the master equation. `x A† = (A x†)†`, `L x L† = L (L x†)†`.
    fn rate(&self, x: &[C]) -> Vec<C> {
        let (d, n) = (self.d, self.n);
        let mut y = d.read(&self.a(&d.load(x)));
        let xt = d.load(&adj(x, n));
        add_adj(&mut y, &d.read(&self.a(&xt)), n);
        for l in &self.l {
            let lx = d.load(&adj(&d.read(&self.op(l, false, &xt)), n));
            axpy(C::ONE, &d.read(&self.op(l, false, &lx)), &mut y);
        }
        y
    }

    fn eye(&self) -> D::Buf {
        let n = self.n;
        self.d.load(&(0..n * n).map(|k| C::from((k / n == k % n) as u8 as f64)).collect::<Vec<_>>())
    }

    /// `A` and each `L`, by column
    fn columns(&self) -> (Vec<Column>, Vec<Vec<Column>>) {
        let cols = |x: Vec<C>| {
            let mut c = vec![vec![]; self.n];
            let some = x.into_iter().enumerate().filter(|(_, v)| *v != C::ZERO);
            some.for_each(|(k, v)| c[k % self.n].push((k / self.n, v)));
            c
        };
        let eye = self.eye();
        (cols(self.d.read(&self.a(&eye))), self.each(&eye).map(cols).collect())
    }

    /// The Schur form of `A` once each `L` gives way to `L - m`, which leaves the master equation as it is
    fn form(&self, m: &[C]) -> Result<Pre, Err> {
        let (n, eye) = (self.n, self.eye());
        let mut a = self.a(&eye);
        for (l, m) in self.l.iter().zip(m) {
            self.d.axpy(&[m.conj()], &self.op(l, false, &eye), &mut a);
        }
        drop(eye);
        let half: f64 = m.iter().map(|m| m.norm_sqr() / 2.0).sum();
        let a = self.d.read(&a);
        let (z, t) = aside(move || schur(&Mat::from_fn(n, n, |i, j| a[i * n + j] - if i == j { half } else { 0.0 })))?;
        Ok(Pre { z, t })
    }

    /// Each `L x`, one at a time
    fn each<'b>(&'b self, x: &'b D::Buf) -> impl Iterator<Item = Vec<C>> + 'b {
        self.l.iter().map(move |l| self.d.read(&self.op(l, false, x)))
    }

    /// The mean of each `L` in `x`
    fn mean(&self, x: &[C]) -> Vec<C> {
        let u = self.d.load(x);
        self.l.iter().map(|l| trace(&self.d.read(&self.op(l, false, &u)), self.n) / trace(x, self.n)).collect()
    }
}

/// `A = z t z†` with `z` unitary and `t` upper triangular: faer's QZ on the pair `(A, 1)`.
///
/// It gives up without a word when equal eigenvalues, as identical parts have, leave entries just over its idea of zero:
/// eps times the largest entry. So a larger one goes in, as a level of its own that touches no other. Never by blocks:
/// those measure block by block, past this help, and 7 equal modes (330 levels) took 269 s to come out as NaN.
fn schur(a: &Mat<C>) -> (Mat<C>, Mat<C>) {
    let n = a.nrows() + 1;
    let big = 8.0 * a.norm_l2();
    let at =
        |i: usize, j: usize| if i > 0 && j > 0 { a[(i - 1, j - 1)] } else { C::from(if i == j { big } else { 0.0 }) };
    let par = faer::get_global_parallelism();
    let bs = faer::linalg::qr::no_pivoting::factor::recommended_block_size::<C>(n - 1, n - 1);
    let qz = GeneralizedSchurParams { blocking_threshold: usize::MAX, ..Auto::<C>::auto() };
    let mut buf = MemBuffer::new(StackReq::any_of(&[
        hessenberg::hessenberg_in_place_scratch::<C>(n, bs, par, default()),
        householder::apply_block_householder_sequence_on_the_right_in_place_scratch::<C>(n - 1, bs, n - 1),
        qz_cplx::hessenberg_to_qz_scratch::<C>(n, par, qz),
    ]));
    let stack = MemStack::new(&mut buf);
    let (mut h, mut hh, mut q) = (Mat::from_fn(n, n, at), Mat::zeros(bs, n - 1), Mat::<C>::identity(n, n));
    hessenberg::hessenberg_in_place(h.as_mut(), hh.as_mut(), par, stack, default());
    householder::apply_block_householder_sequence_on_the_right_in_place_with_conj(
        h.as_ref().submatrix(1, 0, n - 1, n - 1),
        hh.as_ref(),
        Conj::No,
        q.as_mut().submatrix_mut(1, 1, n - 1, n - 1),
        par,
        stack,
    );
    (0..n).for_each(|j| (j + 2..n).for_each(|i| h[(i, j)] = C::ZERO));
    let (mut b, mut al, mut be) = (Mat::identity(n, n), Col::zeros(n), Col::zeros(n));
    let (h2, b2) = (h.as_mut(), b.as_mut());
    qz_cplx::hessenberg_to_qz(
        h2,
        b2,
        Some(q.as_mut()),
        None,
        al.as_mut(),
        be.as_mut(),
        ComputeEigenvectors::Yes,
        par,
        qz,
        stack,
    );
    drop((h, b));
    let q = q.submatrix(1, 1, n - 1, n - 1).to_owned();
    let mut t = q.adjoint() * a;
    t = &t * &q;
    (0..n - 1).for_each(|j| (j + 1..n - 1).for_each(|i| t[(i, j)] = C::ZERO));
    (q, t)
}

/// Solves `a x + x b† = y` in place, with `a` and `b` upper triangular: Bartels-Stewart, cut in halves so the work is
/// matmuls.
fn sylvester(a: MatRef<C>, b: MatRef<C>, mut y: MatMut<C>) {
    let (m, n) = (a.nrows(), b.nrows());
    if m.max(n) <= 32 {
        for j in (0..n).rev() {
            for i in (0..m).rev() {
                let mut s = y[(i, j)];
                for k in i + 1..m {
                    s -= a[(i, k)] * y[(k, j)];
                }
                for k in j + 1..n {
                    s -= y[(i, k)] * b[(j, k)].conj();
                }
                y[(i, j)] = s / (a[(i, i)] + b[(j, j)].conj());
            }
        }
    } else if m >= n {
        let (a1, a12, _, a2) = a.split_at(m / 2, m / 2);
        let (mut y1, mut y2) = y.split_at_row_mut(m / 2);
        sylvester(a2, b, y2.rb_mut());
        matmul(y1.rb_mut(), Accum::Add, a12, y2.rb(), -C::ONE, faer::get_global_parallelism());
        sylvester(a1, b, y1);
    } else {
        let (b1, b12, _, b2) = b.split_at(n / 2, n / 2);
        let (mut y1, mut y2) = y.split_at_col_mut(n / 2);
        sylvester(a, b2, y2.rb_mut());
        matmul(y1.rb_mut(), Accum::Add, y2.rb(), b12.adjoint(), -C::ONE, faer::get_global_parallelism());
        sylvester(a, b1, y1);
    }
}

/// `S⁻¹ y` with `S x = A x + x A†` and `A = z t z†`.
struct Pre {
    z: Mat<C>,
    t: Mat<C>,
}

impl Pre {
    /// An undamped state would make S singular. A small shift keeps near-dark states slow, as they are: a large one hid
    /// the slow modes of a jump-fed dark space behind Ritz values of 0.999.
    fn shift(&mut self) {
        let damp: Vec<f64> = (0..self.t.nrows()).map(|i| -self.t[(i, i)].re).collect();
        let (least, most) = damp.iter().fold((f64::INFINITY, 0.0f64), |(a, b), &d| (a.min(d), b.max(d)));
        (0..damp.len()).for_each(|i| self.t[(i, i)] -= (SHIFT * most - least).max(0.0));
    }

    fn solve(&self, y: &[C]) -> Vec<C> {
        self.at(self.t.as_ref(), y)
    }

    /// As `solve`, with `a` for `t` on the left
    fn at(&self, a: MatRef<C>, y: &[C]) -> Vec<C> {
        let n = self.t.nrows();
        let mut x = self.z.adjoint() * MatRef::from_row_major_slice(y, n, n);
        x = &x * &self.z;
        sylvester(a, self.t.as_ref(), x.as_mut());
        x = &self.z * &x;
        let mut out = vec![C::ZERO; n * n];
        let to = MatMut::from_row_major_slice_mut(&mut out, n, n);
        matmul(to, Accum::Replace, &x, self.z.adjoint(), C::ONE, faer::get_global_parallelism());
        out
    }
}

/// The steady state as `V` `(n, r)`, its `r`, its estimated error and the map steps taken.
fn settle<D: Dev>(s: &Sys<D>, tol: f64, room: f64) -> Result<Answer, Err> {
    let n = s.n;
    if n == 1 {
        return Ok((vec![C::ONE], 1, 0.0, 0));
    }
    if let Some(out) = direct(s, tol, room)? {
        return Ok(out);
    }
    let many = || Err(Err::Fail("more than one steady state".into()));
    let (mut q, mut seed, mut steps) = (vec![], 0x9E37_79B9_7F4A_7C15u64, 0);
    // The start below can lie in one of these pieces, and the map never leaves it, so count them first.
    if pieces(n, std::iter::once(s.d.read(&s.a(&s.eye()))).chain(s.each(&s.eye()))) > 1 {
        return many();
    }
    // The mean of each L. Swapping L for L - m leaves the master equation as it is but makes jumps rarer. m comes from
    // the least damped state of A, then from a rough answer, and S is made again whenever it moves. A strong drive makes
    // A so far from normal that this state is noise at first: 225 photons took 3 rounds, and 300 s with one.
    let mut m = vec![C::ZERO; s.l.len()];
    let mut two = None;
    let moved =
        |a: &[C], b: &[C], most: f64| a.iter().zip(b).map(|(a, b)| (a - b).norm_sqr()).sum::<f64>() > 1e-2 * most;
    'pass: for pass in 0..9 {
        qlay_core::go()?;
        let start = q.is_empty();
        let Pre { z, t } = s.form(&m)?;
        // least damped first
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| t[(j, j)].re.total_cmp(&t[(i, i)].re));
        let most = -t[(order[n - 1], order[n - 1])].re;
        // as small next to the rest of A and the mean of each L as round-off: every state of H stays
        let big = (0..n).map(|i| t[(i, i)].norm()).fold(0.0, f64::max) + m.iter().map(|m| m.norm_sqr()).sum::<f64>();
        if most <= 1e-12 * big {
            return Err(Err::Fail("more than one steady state: the noise is zero".into()));
        }
        // Start from the two least damped states of A, where the no-jump evolution lingers: eigenvectors of t, in z.
        for &k in if start { &order[..2] } else { &[][..] } {
            let mut v = vec![C::ZERO; n];
            v[k] = C::ONE;
            for i in (0..k).rev() {
                let gap = t[(i, i)] - t[(k, k)];
                let s: C = (i + 1..=k).map(|l| t[(i, l)] * v[l]).sum();
                v[i] = -s / if gap.norm() > 1e-12 * most { gap } else { C::from(1e-12 * most) };
            }
            let u: Vec<C> = (0..n).map(|i| (0..=k).map(|l| z[(i, l)] * v[l]).sum()).collect();
            let h = &mut vec![C::ZERO; q.len()];
            push(&mut q, (0..n * n).map(|i| u[i / n] * u[i % n].conj()).collect(), h, &mut seed);
        }
        // How jumps move chance between the states z_j, as rates: the populations alone.
        let c = {
            let mut c = Mat::from_fn(n, n, |i, j| C::from(if i == j { 2.0 * t[(j, j)].re } else { 0.0 }));
            let zb = s.d.load(&(0..n * n).map(|k| z[(k / n, k % n)]).collect::<Vec<_>>());
            for (lz, m) in s.each(&zb).zip(&m) {
                let lz = z.adjoint() * MatRef::from_row_major_slice(&lz, n, n);
                c += Mat::from_fn(n, n, |i, j| C::from((lz[(i, j)] - if i == j { *m } else { C::ZERO }).norm_sqr()));
            }
            c
        };
        let mut pre = Pre { z, t };
        pre.shift();
        // The populations in z set so that the rates between them balance. Where chance spreads slowly over many
        // levels, as in a warm mode or a laser, this settles them at once. Where the populations do not move on their
        // own, as in a driven atom, it throws the map off, so it is taken only when it brings the start much closer.
        // The rates keep the total, so their first row gives way to the total of the change, none, on their scale.
        // Several steady states of the rates leave this singular, or nearly: then it is not used.
        let lu = Some(Mat::from_fn(n, n, |i, j| if i == 0 { C::from(most) } else { c[(i, j)] }).partial_piv_lu())
            .filter(|lu| {
                let p = noise(&mut seed, n);
                let mut b = Mat::from_fn(n, 1, |i, _| p[i]);
                lu.solve_in_place(b.as_mut());
                b.norm_l2() * most < 1e10 * norm(&p)
            });
        let coarse = |x: &[C]| {
            let lu = lu.as_ref().expect("made while it may be taken");
            let rz = MatRef::from_row_major_slice(&s.rate(x), n, n) * &pre.z;
            let mut b = Mat::from_fn(n, 1, |j, _| (0..n).map(|i| pre.z[(i, j)].conj() * rz[(i, j)]).sum::<C>());
            b[(0, 0)] = C::ZERO;
            lu.solve_in_place(b.as_mut());
            let zb = Mat::from_fn(n, n, |i, j| pre.z[(i, j)] * b[(j, 0)]);
            let mut y = x.to_vec();
            let to = MatMut::from_row_major_slice_mut(&mut y, n, n);
            matmul(to, Accum::Add, &zb, pre.z.adjoint(), -C::ONE, faer::get_global_parallelism());
            y
        };
        if start && pass < 6 {
            let m0 = s.mean(&q[0]);
            if moved(&m0, &m, most) {
                (m, q) = (m0, vec![]);
                continue;
            }
        }
        qlay_core::go()?;
        let off = |x: &[C]| norm(&pre.solve(&s.rate(x)));
        // taken when it brings the start much closer
        let helps = |x: &[C]| lu.is_some() && 30.0 * off(&coarse(x)) < off(x);
        let two = *two.get_or_insert_with(|| helps(&q[0])) && lu.is_some();
        let with = |two: bool, x: &[C]| {
            let x = if two { coarse(x) } else { x.to_vec() };
            let mut y = pre.solve(&s.rate(&x));
            y.iter_mut().zip(&x).for_each(|(y, x)| *y = x - *y);
            y
        };
        let step = |x: &[C]| with(two, x);
        // roughly first, while S may still be made again from the answer's mean of each L, then to tol / 10
        let rough = ROUGH.max(FIN * tol);
        for goal in [rough, FIN * tol] {
            let (x, x2, tr, err) = arnoldi(&step, &mut q, n, goal, &mut steps, &mut seed)?;
            // tol / 10 is an aim: short of it is still enough
            if err >= goal.max(tol) {
                return Err(stuck(s.p, &x, tr, tol, (err, steps, goal.max(tol))));
            }
            if goal == FIN * tol {
                // Again from two states with populations only, spread at random over every z_j: they reach every
                // steady state, so landing elsewhere means more than one. Roughly first; its error can be short of
                // the truth, so only a landing elsewhere at tol / 10 counts.
                q.clear();
                for _ in 0..2 {
                    let (y, h) = (spread(&pre.z, &mut seed), &mut vec![C::ZERO; q.len()]);
                    push(&mut q, y, h, &mut seed);
                }
                // the populations carry it there at once, but may miss at the end
                for (g, two) in [(rough, lu.is_some()), (goal, helps(&q[0]))] {
                    let (y, y2, ty, ey) = arnoldi(&|x: &[C]| with(two, x), &mut q, n, g, &mut steps, &mut seed)?;
                    if x.iter().zip(&y).map(|(x, y)| (x / tr - y / ty).norm_sqr()).sum::<f64>().sqrt()
                        <= 2.0 * (tol + ey)
                    {
                        break;
                    }
                    if g == goal {
                        return many();
                    }
                    q.clear();
                    push(&mut q, y, &mut [], &mut seed);
                    push(&mut q, y2, &mut [C::ZERO], &mut seed);
                }
                let out = split(n, &x, tr, tol, err, steps)?;
                return if out.2 <= tol { Ok(out) } else { Err(stuck(s.p, &x, tr, tol, (out.2, steps, tol))) };
            }
            // a part too small shows already, to `steady` too: the rough answer is far enough off to tell
            if small(s.p, |i, j| x[i * n + j] / tr, tol + 10.0 * err).is_some() {
                return split(n, &x, tr, tol, err, steps);
            }
            let mx = s.mean(&x);
            q.clear();
            push(&mut q, x, &mut [], &mut seed);
            push(&mut q, x2, &mut [C::ZERO], &mut seed);
            if pass < 8 && moved(&mx, &m, most) {
                m = mx;
                continue 'pass;
            }
        }
    }
    unreachable!("the last pass returns")
}

/// The master equation as a sparse real system, `Re rho_km` at `k n + m` and `Im rho_km` at `m n + k` for `k < m`, with
/// the row of `rho_00` given to the trace, solved by LU as QuTiP does: quick while the LU stays within `room`. None past
/// it, or when the system is singular, or nearly, as with more than one steady state: the map then tells which.
fn direct<D: Dev>(s: &Sys<D>, tol: f64, room: f64) -> Result<Option<Answer>, Err> {
    qlay_core::go()?;
    let (n, (a, l)) = (s.n, s.columns());
    let w = a.iter().flatten().map(|e| e.1.norm()).fold(0.0, f64::max);
    // Only the entries the populations feed, and those they feed in turn: the steady state lies among them.
    let mut at = vec![NEW; n * n];
    let Some((e, t)) = system(n, &a, &l, w, &mut at, (0..n).map(|i| i * n + i).collect(), room) else {
        return Ok(None);
    };
    let near = FIN * tol / (2.0 * n as f64).sqrt();
    let Some((y, last)) = lu(e.len(), t, w, near, room)? else { return Ok(None) };
    let mut x = vec![C::ZERO; n * n];
    for (&k, &y) in e.iter().zip(y.col(0).iter()) {
        let (r, c) = (k / n, k % n);
        // the real part of rho_rc and rho_cr, or the imaginary part of rho_cr and minus that of rho_rc
        let v = if r <= c { C::from(y) } else { C::new(0.0, y) };
        x[c * n + r] += v;
        if r != c {
            x[k] += if r < c { v } else { -v };
        }
    }
    let tr = trace(&x, n);
    let err = (2.0 * n as f64).sqrt() * last / tr.norm();
    if e.len() < n * n {
        if small(s.p, |i, j| x[i * n + j] / tr, tol).is_some() {
            return split(n, &x, tr, tol, err, 1).map(Some); // `steady` sees that a part is too small
        }
        // The rest must not settle on its own, or there is a second steady state.
        e.iter().for_each(|&k| at[k] = OUT);
        let rest = (0..n * n).filter(|&k| at[k] == NEW).collect();
        let Some((e, t)) = system(n, &a, &l, w, &mut at, rest, room) else { return Ok(None) };
        if lu(e.len(), t, w, near, room)?.is_none() {
            return Ok(None);
        }
    }
    split(n, &x, tr, tol, err, 1).map(Some)
}

/// The entries `(i, j)` that `rho_km` feeds, and how much: `A rho`, `rho A†` and each `L rho L†`
fn feeds(a: &[Column], l: &[Vec<Column>], k: usize, m: usize) -> Vec<(usize, usize, C)> {
    let mut to: Vec<_> = a[k].iter().map(|&(i, v)| (i, m, v)).collect();
    to.extend(a[m].iter().map(|&(j, v)| (k, j, v.conj())));
    for l in l {
        for &(i, u) in &l[k] {
            to.extend(l[m].iter().map(|&(j, v)| (i, j, u * v.conj())));
        }
    }
    to
}

/// The real rows and columns of the master equation for the entries `e` of `rho` and those they feed, leaving out those
/// `at` marks OUT; `at` gives where each one is taken. The trace takes row 0 when `rho_00` comes first.
fn system(
    n: usize,
    a: &[Column],
    l: &[Vec<Column>],
    w: f64,
    at: &mut [usize],
    seeds: Vec<usize>,
    room: f64,
) -> Option<(Vec<usize>, Vec<Entry>)> {
    let (mut e, mut t) = (vec![], vec![]);
    let take = |k: usize, e: &mut Vec<usize>, at: &mut [usize]| {
        for k in [k, (k % n) * n + k / n] {
            if at[k] == NEW {
                at[k] = e.len();
                e.push(k);
            }
        }
    };
    seeds.into_iter().for_each(|k| take(k, &mut e, at));
    let trace = e.first() == Some(&0);
    let mut c = 0;
    while c < e.len() {
        let (k, m) = (e[c] / n, e[c] % n);
        // rho_km = Re + s i Im, with both parts at these columns
        let (re, im, s) = if k <= m { (k * n + m, m * n + k, 1.0) } else { (m * n + k, k * n + m, -1.0) };
        for (i, j, v) in feeds(a, l, k, m) {
            take(i * n + j, &mut e, at);
            if i > j || at[i * n + j] == OUT {
                continue;
            }
            let mut put = |r: usize, x: usize, v: f64| {
                if v != 0.0 && !(trace && r == 0) {
                    t.push(Triplet::new(r, at[x], v));
                }
            };
            let (rr, ri) = (at[i * n + j], at[j * n + i]);
            put(rr, re, v.re);
            if k != m {
                put(rr, im, -s * v.im);
            }
            if i < j {
                put(ri, re, v.im);
                if k != m {
                    put(ri, im, s * v.re);
                }
            }
        }
        if trace && k == m {
            t.push(Triplet::new(0, at[re], w));
        }
        // a stop leaves it to the map, which stops at once
        if 40.0 * t.len() as f64 > room || c % 4096 == 0 && qlay_core::go().is_err() {
            return None;
        }
        c += 1;
    }
    Some((e, t))
}

/// `x` with `A x = w e_0` for the real `(ne, ne)` matrix `t`, by LU, and the length of the last step it took. In 32 bits
/// when they are enough: half the memory, and refinement gives the digits back. None past `room` on the QR fill bound.
fn lu(ne: usize, t: Vec<Entry>, w: f64, near: f64, room: f64) -> Result<Option<(Mat<f64>, f64)>, Err> {
    aside(move || {
        let a = SparseColMat::try_new_from_triplets(ne, ne, &t).ok()?;
        drop(t);
        let len = fill(&a, room)?;
        let x = (4.0 * len <= room).then(|| lone(&a, &Lu::new(&a, |x| x as f32, f64::from)?, w, near))?;
        x.or_else(|| (8.0 * len <= room).then(|| lone(&a, &Lu::new(&a, |x| x, |x: f64| x)?, w, near))?)
    })
}

/// The QR bound on the entries an LU of `a` fills. All of them, when they fit in `room` anyway.
fn fill<S>(a: &SparseColMat<usize, S>, room: f64) -> Option<f64> {
    let all = (a.nrows() * a.nrows()) as f64;
    if 8.0 * all <= room {
        return Some(all);
    }
    Some(factorize_symbolic_qr(a.symbolic(), Default::default()).ok()?.len_val() as f64)
}

/// As `lu`, once factored. None where a random right side finds `a` singular.
fn lone<T: ComplexField>(a: &SparseColMat<usize, f64>, lu: &Lu<f64, T>, w: f64, near: f64) -> Option<(Mat<f64>, f64)> {
    let p = noise(&mut 0x9E37_79B9_7F4A_7C15, a.nrows());
    let p = Mat::from_fn(p.len(), 1, |i, _| p[i].re);
    let most = 1e10 * p.norm_l2();
    if lu.solve(a, p, 1e-2)?.0.norm_l2() * w >= most {
        return None;
    }
    lu.solve(a, Mat::from_fn(a.nrows(), 1, |i, _| if i == 0 { w } else { 0.0 }), near)
}

/// The LU of a sparse matrix of `S`, in the shorter `T`
struct Lu<S, T> {
    lu: solvers::Lu<usize, T>,
    cut: fn(S) -> T,
    back: fn(T) -> S,
}

impl<S: ComplexField<Real = f64> + Copy, T: ComplexField> Lu<S, T> {
    fn new(a: &SparseColMat<usize, S>, cut: fn(S) -> T, back: fn(T) -> S) -> Option<Self> {
        let v = a.val().iter().map(|&a| cut(a)).collect();
        Some(Lu { lu: SparseColMat::new(a.symbolic().to_owned().ok()?, v).sp_lu().ok()?, cut, back })
    }

    /// `x` with `a x = b`, refined until a step is under `near` of the whole, and the length of that step. None where
    /// the steps stop shrinking.
    fn solve(&self, a: &SparseColMat<usize, S>, b: Mat<S>, near: f64) -> Option<(Mat<S>, f64)> {
        let (n, mut was) = (a.nrows(), f64::INFINITY);
        let mut x = Mat::zeros(n, 1);
        loop {
            let r = &b - a * &x;
            let mut d = Mat::from_fn(n, 1, |i, _| (self.cut)(r[(i, 0)]));
            self.lu.solve_in_place(d.as_mut());
            let d = Mat::from_fn(n, 1, |i, _| (self.back)(d[(i, 0)].clone()));
            x += &d;
            let step = d.norm_l2();
            if step <= near * x.norm_l2() {
                return Some((x, step));
            }
            if step.is_nan() || step > was / 2.0 {
                return None;
            }
            was = step;
        }
    }
}

/// `f` on its own thread, so that a stop returns at once. Entries settled side by side wait in the pool's threads, so
/// there `f` gets a pool of its own.
fn aside<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Result<T, Err> {
    let pool = rayon::current_thread_index()
        .map(|_| rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("a thread can start"));
    let (tx, rx) = channel();
    std::thread::spawn(move || tx.send(if let Some(pool) = pool { pool.install(f) } else { f() }));
    loop {
        qlay_core::go()?;
        match rx.recv_timeout(std::time::Duration::from_millis(10)) {
            Ok(out) => return Ok(out),
            Err(RecvTimeoutError::Timeout) => {}
            Err(_) => return Err(Err::Fail("a thread died".into())),
        }
    }
}

/// Out of steps: `Full` when a part sized by qlay is too small for `x`, else it did not settle.
fn stuck(p: &Prog, x: &[C], tr: C, tol: f64, (err, steps, goal): (f64, usize, f64)) -> Err {
    let n: usize = p.cap.iter().product();
    match small(p, |i, j| x[i * n + j] / tr, tol) {
        Some(part) => Err::Full { part, t: f64::INFINITY },
        None => Err::Fail(format!("did not settle: error {err:.1e} after {steps} steps, wanted {goal:.0e}")),
    }
}

/// The part sized by qlay (`cap > dims`) whose top levels matter most: the distance `rho` would move without them, when
/// that is more than `tol`. It goes as the square root of their chance where they hang together with the rest.
fn small(p: &Prog, rho: impl Fn(usize, usize) -> C, tol: f64) -> Option<usize> {
    let mut most = (None, tol);
    for (k, (_, &c)) in p.dims.iter().zip(&p.cap).enumerate().filter(|(_, (d, c))| c > d) {
        let stride: usize = p.cap[k + 1..].iter().product();
        let (top, rest): (Vec<_>, Vec<_>) =
            (0..p.cap.iter().product()).partition(|i: &usize| i / stride % c + reach(p, k) >= c);
        let side = Mat::from_fn(rest.len(), top.len(), |i, j| rho(rest[i], top[j])).singular_values();
        let far = top.iter().map(|&i| rho(i, i).re).sum::<f64>() + side.map_or(f64::INFINITY, |s| s.iter().sum());
        if far > most.1 {
            most = (Some(k), far);
        }
    }
    most.0
}

/// The most levels of part `k` that one term crosses, at least 2: with `a†³` two out of three can be empty.
fn reach(p: &Prog, k: usize) -> usize {
    let off = |&(part, loc): &(usize, usize)| match &p.loc[loc] {
        Loc::Band { off, .. } if part == k => off.unsigned_abs(),
        _ => 0,
    };
    p.h.iter().chain(p.l.iter().flatten()).flat_map(|t| &t.f).map(off).fold(2, usize::max)
}

/// The chance of the top quarter of part `k`'s levels
fn top(p: &Prog, rho: &Mat<C>, k: usize) -> f64 {
    let (c, stride) = (p.cap[k], p.cap[k + 1..].iter().product::<usize>());
    (0..rho.nrows()).filter(|i| 4 * (i / stride % c) >= 3 * c).map(|i| rho[(i, i)].re).sum()
}

/// How far `rho` moved when its system was cut to the sizes of `less`, against what the cut takes off it: at least 1.
/// `err` of the move may be error.
fn pull(p: &Prog, rho: &Mat<C>, less: &Prog, cut: &Mat<C>, err: f64) -> f64 {
    // where each level of the whole is in the smaller one
    let at = |mut i: usize| {
        let (mut j, mut stride) = (0, 1);
        for (&c, &m) in p.cap.iter().zip(&less.cap).rev() {
            if i % c >= m {
                return None;
            }
            j += i % c * stride;
            stride *= m;
            i /= c;
        }
        Some(j)
    };
    let at: Vec<_> = (0..rho.nrows()).map(at).collect();
    let (mut moved, mut off) = (0.0, 0.0);
    for (j, b) in at.iter().enumerate() {
        for (i, a) in at.iter().enumerate() {
            let x = rho[(i, j)];
            if let (Some(a), Some(b)) = (a, b) {
                moved += (x - cut[(*a, *b)]).norm_sqr();
            } else {
                off += x.norm_sqr();
            }
        }
    }
    (((moved + off).sqrt() - err) / off.sqrt()).max(1.0)
}

/// `V V†` of an answer
fn full((v, r, ..): &Answer) -> Mat<C> {
    let v = MatRef::from_row_major_slice(v, v.len() / r, *r);
    v * v.adjoint()
}

/// Block Arnoldi on `step` from the two vectors in `q`, restarted from the Ritz vectors nearest 1 and what M does to
/// them, until the one nearest moves less than `goal`. Gives the two nearest, the first one's trace and its error.
fn arnoldi(
    step: &dyn Fn(&[C]) -> Vec<C>,
    q: &mut Vec<Vec<C>>,
    n: usize,
    goal: f64,
    steps: &mut usize,
    seed: &mut u64,
) -> Result<(Vec<C>, Vec<C>, C, f64), Err> {
    // a short first cycle for the many systems that settle at once, longer ones after
    let big = M.min(n * n - 2);
    let mut m = FIRST.min(big);
    let keep = KEEP.min(m);
    // Column j holds M q_j along q. The first `known` come from the restart.
    let (mut h, mut known) = (vec![vec![C::ZERO; big + 2]; big + 2], 0);
    loop {
        // Up to m, M q_j brings a new direction q_{j+2}; the last two leave in `r` what q misses: M Q = Q H + R E.
        let mut r = vec![];
        for j in known..m + 2 {
            qlay_core::go()?;
            let mut w = step(&q[j]);
            if j < m {
                h[j][j + 2] = push(q, w, &mut h[j][..j + 2], seed).into();
            } else {
                against(q, &mut w, &mut h[j]);
                r.push(w);
            }
        }
        *steps += m + 2 - known;
        let hm = Mat::from_fn(m + 2, m + 2, |i, j| h[j][i]);
        let ritz = hm.eigen().map_err(|_| Err::Fail("Arnoldi failed".into()))?;
        let th: Vec<C> = (0..m + 2).map(|i| ritz.S().column_vector()[i]).collect();
        let mut k: Vec<usize> = (0..m + 2).collect();
        k.sort_by(|&a, &b| (th[a] - 1.0).norm().total_cmp(&(th[b] - 1.0).norm()));
        // a Ritz vector of unit length, and how far M moves it off its Ritz value
        let pair = |i: usize| {
            let y: Vec<C> = (0..m + 2)
                .map(|j| ritz.U()[(j, i)] / norm(&ritz.U().col(i).iter().copied().collect::<Vec<_>>()))
                .collect();
            let (mut x, mut res) = (vec![C::ZERO; n * n], vec![C::ZERO; n * n]);
            q.iter().zip(&y).for_each(|(q, y)| axpy(*y, q, &mut x));
            r.iter().zip(&y[m..]).for_each(|(r, y)| axpy(*y, r, &mut res));
            (x, norm(&res))
        };
        let ((x, r1), (x2, r2)) = (pair(k[0]), pair(k[1]));
        if r1 < 1e-6 && r2 < 1e-6 && (th[k[1]] - 1.0).norm() < 1e-6 {
            return Err(Err::Fail("more than one steady state".into()));
        }
        let tr = trace(&x, n);
        // twice the length of the change it would take: a trace distance, which can be longer
        let gap = (1.0 - th[k[1]].norm()).max(1e-6) / 2.0;
        let mut err = (r1 + (th[k[0]] - 1.0).norm()) / tr.norm() / gap;
        if err < goal || *steps >= STEPS {
            if known > 0 {
                // a restart keeps M Q = Q H + R E only as well as the Ritz vectors are known: measure it once
                let mut w = step(&x);
                *steps += 1;
                axpy(-C::ONE, &x, &mut w);
                err = norm(&w) / tr.norm() / gap;
            }
            if err < goal || *steps >= STEPS {
                return Ok((x, x2, tr, err));
            }
        }
        drop((x, x2));
        // Keep the Ritz values nearest 1 as Y = Q u, u the Schur vectors of H that lead to them: H u = u t, so
        // M Y = Y t + R E u needs no new steps.
        let (mut u, mut t) = schur(&hm);
        for p in 0..keep {
            let near = |a: &usize| (t[(*a, *a)] - 1.0).norm();
            let at = (p..m + 2).min_by(|a, b| near(a).total_cmp(&near(b))).expect("p < m + 2");
            (p..at).rev().for_each(|k| swap(&mut u, &mut t, k));
        }
        let y: Vec<Vec<C>> = (0..keep)
            .map(|c| {
                let mut y = vec![C::ZERO; n * n];
                q.iter().enumerate().for_each(|(i, q)| axpy(u[(i, c)], q, &mut y));
                y
            })
            .collect();
        *q = y;
        // R, at right angles to Q, made of unit length: r_l = sum_i g[l][i] q_i
        let mut g = vec![vec![C::ZERO; keep + 2]; 2];
        for (l, r) in r.into_iter().enumerate() {
            g[l][keep + l] = push(q, r, &mut g[l][..keep + l], seed).into();
        }
        h = vec![vec![C::ZERO; big + 2]; big + 2];
        for (c, h) in h.iter_mut().enumerate().take(keep) {
            (0..keep).for_each(|i| h[i] = t[(i, c)]);
            (0..keep + 2).for_each(|i| h[i] += g[0][i] * u[(m, c)] + g[1][i] * u[(m + 1, c)]);
        }
        (known, m) = (keep, big);
    }
}

/// `z t z†` kept with `t`'s diagonal entries `k` and `k + 1` swapped, by one rotation (LAPACK's ztrexc)
fn swap(z: &mut Mat<C>, t: &mut Mat<C>, k: usize) {
    let (a, b) = (t[(k, k)], t[(k + 1, k + 1)]);
    let (f, g) = (t[(k, k + 1)], b - a);
    let r = (f.norm_sqr() + g.norm_sqr()).sqrt();
    if r == 0.0 {
        return;
    }
    let (c, s) = if f == C::ZERO { (0.0, g.conj() / g.norm()) } else { (f.norm() / r, f / f.norm() * g.conj() / r) };
    for j in k + 2..t.ncols() {
        let (x, y) = (t[(k, j)], t[(k + 1, j)]);
        (t[(k, j)], t[(k + 1, j)]) = (x * c + s * y, y * c - s.conj() * x);
    }
    let cols = |m: &mut Mat<C>, rows: usize| {
        for i in 0..rows {
            let (x, y) = (m[(i, k)], m[(i, k + 1)]);
            (m[(i, k)], m[(i, k + 1)]) = (x * c + s.conj() * y, y * c - s * x);
        }
    };
    cols(t, k);
    cols(z, z.nrows());
    (t[(k, k)], t[(k + 1, k + 1)]) = (b, a);
}

fn trace(x: &[C], n: usize) -> C {
    (0..n).map(|i| x[i * n + i]).sum()
}

/// `x / tr` made Hermitian, as `V` with the largest weights first. Weights under `tol / 100` in total are dropped: the
/// top levels of a mode weigh little but count much in its photon number.
fn split(n: usize, x: &[C], tr: C, tol: f64, err: f64, steps: usize) -> Result<Answer, Err> {
    let rho = Mat::from_fn(n, n, |i, j| (x[i * n + j] / tr + (x[j * n + i] / tr).conj()) / 2.0);
    let e = aside(move || rho.self_adjoint_eigen(Side::Lower).expect("a Hermitian matrix has eigenvectors"))?;
    let w: Vec<f64> = (0..n).map(|i| e.S().column_vector()[i].re).collect();
    let (mut cut, mut k0) = (0.0, 0);
    while k0 < n - 1 && (w[k0] <= 0.0 || cut + w[k0] <= 0.01 * tol) {
        cut += w[k0].abs();
        k0 += 1;
    }
    let keep: Vec<usize> = (k0..n).rev().collect();
    let total: f64 = keep.iter().map(|&k| w[k]).sum();
    // each column scaled to its weight, with its largest entry made real and positive so the bytes are fixed
    let u = e.U();
    let scale: Vec<C> = keep
        .iter()
        .map(|&k| {
            let big = (0..n).map(|i| u[(i, k)]).fold(C::ZERO, |a, b| if b.norm() > a.norm() { b } else { a });
            big.conj() / big.norm() * (w[k] / total).sqrt()
        })
        .collect();
    let v = (0..n).flat_map(|i| keep.iter().zip(&scale).map(move |(&k, s)| u[(i, k)] * s)).collect();
    // with the rounding of the eigenvectors
    Ok((v, keep.len(), err + cut + n as f64 * f64::EPSILON, steps))
}

/// `z w z†` with random weights `w` over every `z_j`
fn spread(z: &Mat<C>, seed: &mut u64) -> Vec<C> {
    let n = z.nrows();
    let w: Vec<f64> = noise(seed, n).iter().map(|w| w.norm()).collect();
    let y = Mat::from_fn(n, n, |i, j| z[(i, j)] * w[j]) * z.adjoint();
    (0..n * n).map(|k| y[(k / n, k % n)]).collect()
}

/// Adds `w`, made of unit length and at right angles to `q`, with its parts along `q` added to `h`. Returns its length
/// before. A `w` already inside `q` is swapped for a fixed random direction, with length 0.
fn push(q: &mut Vec<Vec<C>>, mut w: Vec<C>, h: &mut [C], seed: &mut u64) -> f64 {
    let big = norm(&w);
    let mut len = against(q, &mut w, h);
    let out = if len > 1e-10 * big {
        len
    } else {
        w = noise(seed, w.len());
        len = against(q, &mut w, &mut vec![C::ZERO; q.len()]);
        0.0
    };
    w.iter_mut().for_each(|w| *w /= len);
    q.push(w);
    out
}

/// Takes `w` against every `q`, twice, and adds the amounts to `h`. Returns the length left.
fn against(q: &[Vec<C>], w: &mut [C], h: &mut [C]) -> f64 {
    for _ in 0..2 {
        for (q, h) in q.iter().zip(h.iter_mut()) {
            let c: C = q.iter().zip(w.iter()).map(|(q, w)| q.conj() * w).sum();
            *h += c;
            axpy(-c, q, w);
        }
    }
    norm(w)
}

/// Sets of levels that `H` and the `L` (as `(n, n)` matrices) never link: the evolution keeps each one apart, and each
/// settles on its own.
fn pieces(n: usize, ops: impl Iterator<Item = Vec<C>>) -> usize {
    fn root(up: &mut [usize], mut i: usize) -> usize {
        while up[i] != i {
            up[i] = up[up[i]];
            i = up[i];
        }
        i
    }
    let mut up: Vec<usize> = (0..n).collect();
    for o in ops {
        // rounding, say from splitting a two-part operator, leaves links far below the rest: they link nothing
        let big = o.iter().fold(0.0f64, |m, o| m.max(o.norm()));
        for (k, _) in o.iter().enumerate().filter(|(_, o)| o.norm() > 1e-13 * big) {
            let (i, j) = (root(&mut up, k / n), root(&mut up, k % n));
            up[i] = j;
        }
    }
    (0..n).filter(|&i| up[i] == i).count()
}

fn noise(seed: &mut u64, n: usize) -> Vec<C> {
    let mut f = || {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    (0..n).map(|_| C::new(f(), f())).collect()
}

fn norm(x: &[C]) -> f64 {
    x.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt()
}

fn axpy(a: C, x: &[C], y: &mut [C]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y += a * x);
}

/// `y += w†` for `(n, n)` row by row
fn add_adj(y: &mut [C], w: &[C], n: usize) {
    y.iter_mut().enumerate().for_each(|(k, y)| *y += w[(k % n) * n + k / n].conj());
}

/// `x†` for `(n, n)` row by row
fn adj(x: &[C], n: usize) -> Vec<C> {
    (0..n * n).map(|k| x[(k % n) * n + k / n].conj()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Par;
    use qlay_core::{Cpu, Term};

    fn band(off: isize, vals: impl Iterator<Item = f64>) -> Loc {
        Loc::Band { off, vals: vals.map(C::from).collect() }
    }

    fn term(part: usize, loc: usize, num: u32) -> Term {
        Term { f: vec![(part, loc)], tape: vec![(0, num)] }
    }

    /// One mode of `d` levels: `a`, `a†` and `n`, then the given terms and numbers.
    fn mode(d: usize, batch: usize, h: Vec<Term>, l: Vec<Vec<Term>>, num: Vec<f64>) -> Prog {
        let loc = vec![
            band(1, (1..=d).map(|i| (i as f64).sqrt())),
            band(-1, (0..d).map(|i| (i as f64).sqrt())),
            band(0, (0..d).map(|i| i as f64)),
        ];
        Prog { dims: vec![d], cap: vec![d], batch, loc, h, l, num, ..Default::default() }
    }

    /// One fixed faer setting, as the module has when it loads. The same system in rad/s at GHz, `H` times `s` and
    /// each `L` times `sqrt s`, gives the same answer.
    fn run(p: &Prog, tol: f64) -> Result<Out, Err> {
        faer::set_global_parallelism(Par::rayon(8));
        let o = steady(&Cpu, p, tol);
        let (s, mut u) = (2e9 * std::f64::consts::PI, p.clone());
        for (t, f) in p.h.iter().map(|t| (t, s)).chain(p.l.iter().flatten().map(|t| (t, s.sqrt()))) {
            for k in t.tape.iter().map(|&(_, k)| k as usize * p.batch) {
                (k..k + p.batch).for_each(|k| u.num[k] = p.num[k] * f);
            }
        }
        let kind = |e: &Err| match e {
            Err::Fail(why) => why.split(':').next().unwrap_or_default().to_string(),
            e => format!("{e:?}"),
        };
        match (&o, &steady(&Cpu, &u, tol)) {
            (Ok(o), Ok(u)) => (0..o.v.len()).for_each(|b| {
                let w = rho(u, b);
                close(&rho(o, b), |i, j| w[(i, j)], 2.0 * tol + 1e-12);
            }),
            (Err(a), Err(b)) => assert_eq!(kind(a), kind(b)),
            (a, b) => panic!("plain {a:?}, in GHz {b:?}"),
        }
        o
    }

    fn rho(o: &Out, b: usize) -> Mat<C> {
        let (v, r) = (&o.v[b][0], o.r[b][0]);
        let n = v.len() / r;
        Mat::from_fn(n, n, |i, j| (0..r).map(|k| v[i * r + k] * v[j * r + k].conj()).sum())
    }

    fn close(got: &Mat<C>, want: impl Fn(usize, usize) -> C, tol: f64) {
        for i in 0..got.nrows() {
            for j in 0..got.ncols() {
                assert!((got[(i, j)] - want(i, j)).norm() < tol, "({i}, {j}): {} against {}", got[(i, j)], want(i, j));
            }
        }
    }

    /// `H = n`, `L = sqrt(1 + nth) a` and `sqrt(nth) a†`: a geometric thermal state. Two entries: warm, and cold, where
    /// the empty mode is undamped.
    #[test]
    fn warm_leaky_mode() {
        let (d, nth) = (30, [0.5f64, 0.0]);
        let num = [nth.map(|x| (1.0 + x).sqrt()), nth.map(f64::sqrt), [1.0; 2]].concat();
        let o =
            run(&mode(d, 2, vec![term(0, 2, 2)], vec![vec![term(0, 0, 0)], vec![term(0, 1, 1)]], num), 1e-10).unwrap();
        for (b, nth) in nth.into_iter().enumerate() {
            let x = nth / (1.0 + nth);
            close(&rho(&o, b), |i, j| C::from(if i == j { x.powi(i as i32) * (1.0 - x) } else { 0.0 }), 1e-8);
            assert!(o.err[b] < 1e-10, "{}", o.err[b]);
        }
        assert_eq!(o.dims, [[[d]], [[d]]]);
    }

    /// `H = det n + f (a + a†)`, `L = sqrt(k) a`: the coherent state `alpha = -i f / (k / 2 + i det)`. A's eigenvectors
    /// are nearly parallel here, so this needs the Schur basis.
    #[test]
    fn driven_leaky_mode() {
        let (d, det, f, k) = (60, 0.3, 1.0, 1.0f64);
        let h = vec![term(0, 2, 0), term(0, 0, 1), term(0, 1, 1)];
        let o = run(&mode(d, 1, h, vec![vec![term(0, 0, 2)]], vec![det, f, k.sqrt()]), 1e-10).unwrap();
        let alpha = -C::i() * f / C::new(k / 2.0, det);
        let mut c = vec![C::from((-alpha.norm_sqr() / 2.0).exp())];
        (1..d).for_each(|i| c.push(c[i - 1] * alpha / (i as f64).sqrt()));
        close(&rho(&o, 0), |i, j| c[i] * c[j].conj(), 1e-8);
    }

    /// `H = -det n + (rabi / 2) x`, `L = sqrt(g) a`: the optical Bloch equations' steady state.
    #[test]
    fn driven_leaky_qubit() {
        let (det, rabi, g) = (0.3, 0.8, 0.5f64);
        let p = Prog {
            dims: vec![2],
            cap: vec![2],
            batch: 1,
            loc: vec![
                band(1, [1.0, 0.0].into_iter()),
                band(-1, [0.0, 1.0].into_iter()),
                band(0, [0.0, 1.0].into_iter()),
            ],
            h: vec![term(0, 2, 0), term(0, 0, 1), term(0, 1, 1)],
            l: vec![vec![term(0, 0, 2)]],
            num: vec![-det, rabi / 2.0, g.sqrt()],
            ..Default::default()
        };
        let o = run(&p, 1e-12).unwrap();
        let ee = rabi * rabi / 4.0 / (det * det + g * g / 4.0 + rabi * rabi / 2.0);
        let eg = C::new(det, -g / 2.0) * (rabi / 2.0) * (1.0 - 2.0 * ee) / (det * det + g * g / 4.0);
        let want = [[C::from(1.0 - ee), eg.conj()], [eg, C::from(ee)]];
        close(&rho(&o, 0), |i, j| want[i][j], 1e-10);
    }

    /// A qubit at `w` with loss `g`, cold and warm, also in rad/s at GHz: `<n> = nth / (1 + 2 nth)`.
    #[test]
    fn qubit_in_units() {
        let (ghz, mhz, us) = (2e9 * std::f64::consts::PI, 2e6 * std::f64::consts::PI, 1e-6);
        let rates = [(1.0, 0.01), (1.0, 1e-6), (5.0 * ghz, 0.05 / us), (5.0 * ghz, 1.0 / us), (5.0 * ghz, mhz)];
        for (w, g) in rates.into_iter().chain([(100.0, 0.01), (1e4, 1.0), (1e5, 1.0)]) {
            for nth in [0.0f64, 0.1] {
                let (l, num) =
                    (vec![vec![term(0, 0, 0)], vec![term(0, 1, 1)]], [g * (1.0 + nth), g * nth].map(f64::sqrt));
                let o = run(&mode(2, 1, vec![term(0, 2, 2)], l, [&num[..], &[w]].concat()), 1e-8).unwrap();
                let p1 = nth / (1.0 + 2.0 * nth);
                close(
                    &rho(&o, 0),
                    |i, j| {
                        C::from(if i != j {
                            0.0
                        } else if i == 1 {
                            p1
                        } else {
                            1.0 - p1
                        })
                    },
                    1e-8,
                );
            }
        }
    }

    /// Two modes that lose and gain only through `a + b`, swapped by `H = a† b + a b†`: the dark mode `a - b` keeps its
    /// photons, so each number of them settles on its own.
    #[test]
    fn dark_mode_has_many() {
        let d = 6;
        let both = |loc: usize, k: u32| vec![term(0, loc, k), term(1, loc, k)];
        let swap = |a: usize, b: usize| Term { f: vec![(0, a), (1, b)], tape: vec![(0, 2)] };
        let mut p = mode(
            d,
            1,
            vec![swap(1, 0), swap(0, 1)],
            vec![both(0, 0), both(1, 1)],
            vec![0.5f64.sqrt(), 0.1f64.sqrt(), 1.0],
        );
        (p.dims, p.cap) = (vec![d, d], vec![d, d]);
        match run(&p, 1e-6) {
            Err(Err::Fail(why)) => assert_eq!(why, "more than one steady state"),
            other => panic!("{other:?}"),
        }
    }

    /// The dark mode `a - b` of the pair above, drained slowly through a qubit: one steady state, though the second run
    /// from random states settles it only late.
    #[test]
    fn dark_mode_drained_by_a_qubit_has_one() {
        // a, a† and n of the modes, then of the qubit
        let p = Prog {
            dims: vec![4, 4, 2],
            cap: vec![4, 4, 2],
            batch: 1,
            loc: [4, 2]
                .iter()
                .flat_map(|&d| {
                    [
                        band(1, (1..=d).map(|i| (i as f64).sqrt())),
                        band(-1, (0..d).map(|i| (i as f64).sqrt())),
                        band(0, (0..d).map(|i| i as f64)),
                    ]
                })
                .collect(),
            h: vec![
                Term { f: vec![(0, 1), (1, 0)], tape: vec![(0, 0)] },
                Term { f: vec![(0, 0), (1, 1)], tape: vec![(0, 0)] },
                term(2, 5, 1),
                Term { f: vec![(2, 4), (0, 0)], tape: vec![(0, 2)] },
                Term { f: vec![(2, 3), (0, 1)], tape: vec![(0, 2)] },
            ],
            l: vec![vec![term(0, 0, 3), term(1, 0, 3)], vec![term(0, 1, 4), term(1, 1, 4)], vec![term(2, 3, 5)]],
            num: vec![1.0, 0.9, 0.01, 0.1f64.sqrt(), 0.02f64.sqrt(), 1e-3f64.sqrt()],
            ..Default::default()
        };
        for tol in [1e-4, 1e-7] {
            let o = run(&p, tol).unwrap_or_else(|e| panic!("tol {tol:.0e}: {e:?}"));
            assert!(o.err[0] <= tol, "{}", o.err[0]);
        }
    }

    /// A strong drive, `4 (a + a†)` against loss 1: 64 photons, found to 3e-8 though the map stops short of 3e-9.
    #[test]
    fn strong_drive_to_tight_tol() {
        let (d, f) = (160, 4.0);
        let o = run(&mode(d, 1, vec![term(0, 0, 0), term(0, 1, 0)], vec![vec![term(0, 0, 1)]], vec![f, 1.0]), 3e-8)
            .unwrap();
        let alpha = C::new(0.0, -2.0 * f);
        let mut c = vec![C::from((-alpha.norm_sqr() / 2.0).exp())];
        (1..d).for_each(|i| c.push(c[i - 1] * alpha / (i as f64).sqrt()));
        close(&rho(&o, 0), |i, j| c[i] * c[j].conj(), 1e-7);
    }

    /// Too large for the LU, the map is quick: a drive of 225 photons, where the start is noise at first, and a driven pair,
    /// where random populations over 80 levels must all come down before the answer is known to be the only one.
    #[test]
    fn map_takes_few_steps() {
        faer::set_global_parallelism(Par::rayon(8));
        let drive = mode(450, 1, vec![term(0, 0, 0), term(0, 1, 0)], vec![vec![term(0, 0, 1)]], vec![7.5, 1.0]);
        let swap = |a: usize, b: usize| Term { f: vec![(0, a), (1, b)], tape: vec![(0, 1)] };
        let h = vec![swap(1, 3), swap(0, 4), term(0, 0, 0), term(0, 1, 0)];
        let l = vec![vec![term(0, 0, 2)], vec![term(1, 3, 3)]];
        let mut pair = mode(80, 1, h, l, vec![0.5, 1.0, 0.5f64.sqrt(), 0.1f64.sqrt()]);
        pair.loc.extend([band(1, [1.0, 0.0].into_iter()), band(-1, [0.0, 1.0].into_iter())]);
        (pair.dims, pair.cap) = (vec![80, 2], vec![80, 2]);
        for (p, most) in [(drive, 40), (pair, 120)] {
            let out = settle(&Sys::new(&Cpu, &p, &ops(&Cpu, &p)), 1e-4, 0.0).unwrap();
            assert!(out.2 <= 1e-4 && out.3 <= most, "error {:.1e} after {} steps", out.2, out.3);
        }
    }

    /// Equal eigenvalues, as identical parts have: 8 qubits, and random ones.
    #[test]
    fn schur_of_equal_levels() {
        faer::set_global_parallelism(Par::rayon(8));
        let mut seed = 11;
        let mut all = vec![Mat::from_fn(256, 256, |i, j| match (i ^ j).count_ones() {
            0 => C::from(-0.5 * i.count_ones() as f64),
            1 => C::new(0.0, -0.7),
            _ => C::ZERO,
        })];
        for n in 3..60 {
            let (z, e) = (noise(&mut seed, n * n), noise(&mut seed, 1 + n / 8));
            let u = Mat::from_fn(n, n, |i, j| z[i * n + j]).qr().compute_Q();
            all.push(&u * Mat::from_fn(n, n, |i, j| if i == j { e[i % e.len()] } else { C::ZERO }) * u.adjoint());
        }
        for a in all {
            let (z, t) = schur(&a);
            let off = (&z * &t * z.adjoint() - &a).norm_l2() / a.norm_l2();
            assert!(off < 1e-12, "{} levels: {off:.1e}", a.nrows());
        }
    }

    /// Dephasing alone keeps every mix of `|0>` and `|1>`.
    #[test]
    fn dephased_qubit_has_many() {
        let p = Prog {
            dims: vec![2],
            cap: vec![2],
            batch: 1,
            loc: vec![band(0, [1.0, -1.0].into_iter()), band(0, [0.0, 1.0].into_iter())],
            h: vec![term(0, 0, 0)],
            l: vec![vec![term(0, 1, 1)]],
            num: vec![0.7, (2.0f64 * 0.3).sqrt()],
            ..Default::default()
        };
        match run(&p, 1e-8) {
            Err(Err::Fail(why)) => assert_eq!(why, "more than one steady state"),
            other => panic!("{other:?}"),
        }
    }

    /// Dispersive readout, `H = chi n n_q + f (a + a†)` with loss on the cavity only: the qubit's level is kept, so each
    /// one settles on its own. Both least damped states of A have the qubit in |1>, so the start alone never sees it.
    #[test]
    fn dispersive_readout_has_many() {
        let d = 20;
        for (chi, f) in [(3.0, 2.0), (5.0, 3.0), (3.0, 0.4)] {
            let mut p = mode(d, 1, vec![term(0, 0, 1), term(0, 1, 1)], vec![vec![term(0, 0, 2)]], vec![chi, f, 1.0]);
            (p.dims, p.cap) = (vec![d, 2], vec![d, 2]);
            p.loc.push(band(0, [0.0, 1.0].into_iter()));
            p.h.push(Term { f: vec![(0, 2), (1, 3)], tape: vec![(0, 0)] });
            match run(&p, 1e-6) {
                Err(Err::Fail(why)) => assert_eq!(why, "more than one steady state"),
                other => panic!("chi {chi}, f {f}: {other:?}"),
            }
        }
    }

    /// `H = det n + chi n X + f (a + a†)` with loss on the cavity only keeps X, a sector in a rotated basis: level groups
    /// cannot see it, the second run from a state that reaches every sector does.
    #[test]
    fn rotated_sector_has_many() {
        let d = 20;
        for (det, chi, f) in [(0.0, 3.0, 2.0), (1.0, 3.0, 2.0), (1.0, 5.0, 3.0), (0.5, 3.0, 0.4)] {
            let h =
                vec![term(0, 2, 0), term(0, 0, 2), term(0, 1, 2), Term { f: vec![(0, 2), (1, 3)], tape: vec![(0, 1)] }];
            let mut p = mode(d, 1, h, vec![vec![term(0, 0, 3)]], vec![det, chi, f, 1.0]);
            (p.dims, p.cap) = (vec![d, 2], vec![d, 2]);
            p.loc.push(Loc::Full { d: 2, vals: [0.0, 1.0, 1.0, 0.0].map(C::from).to_vec() });
            match run(&p, 1e-6) {
                Err(Err::Fail(why)) => assert_eq!(why, "more than one steady state"),
                other => panic!("det {det}, chi {chi}, f {f}: {other:?}"),
            }
        }
    }

    /// The error it gives covers the true distance, for a slow and a fast mode (7 GHz against a 1 MHz loss), or it fails.
    #[test]
    fn error_covers_the_distance() {
        let (d, nth) = (30, 0.1f64);
        for (w, tol) in [(1.0, 1e-4), (7e3, 1e-8), (1.0, 1e-10)] {
            let num = vec![(1.0 + nth).sqrt(), nth.sqrt(), w];
            let o =
                match run(&mode(d, 1, vec![term(0, 2, 2)], vec![vec![term(0, 0, 0)], vec![term(0, 1, 1)]], num), tol) {
                    Ok(o) => o,
                    // rounding in the map stops it near 1e-9 here, and it says so
                    Err(Err::Fail(why)) if tol < 1e-9 && why.starts_with("did not settle") => continue,
                    other => panic!("{other:?}"),
                };
            let x = nth / (1.0 + nth);
            let want = |i: usize| x.powi(i as i32) * (1.0 - x) / (1.0 - x.powi(d as i32));
            let got = rho(&o, 0);
            let diff = Mat::from_fn(d, d, |i, j| got[(i, j)] - C::from(if i == j { want(i) } else { 0.0 }));
            let dist: f64 =
                diff.self_adjoint_eigenvalues(Side::Lower).unwrap().iter().map(|e| e.abs()).sum::<f64>() / 2.0;
            assert!(
                dist <= o.err[0] && o.err[0] <= tol,
                "w {w}: distance {dist:.1e}, err {:.1e}, tol {tol:.0e}",
                o.err[0]
            );
        }
    }

    /// Gain alone, or gain stronger than loss, has no steady state: a mode that could grow is full. A fixed one is not.
    #[test]
    fn gain_fills_a_mode_that_could_grow() {
        for (gain, loss, start) in [(0.1f64, 0.0f64, 2), (1.0, 0.5, 2), (0.1, 0.0, 20)] {
            let l = vec![vec![term(0, 1, 0)], vec![term(0, 0, 1)]];
            let mut p = mode(20, 1, vec![term(0, 2, 2)], l, vec![gain.sqrt(), loss.sqrt(), 1.0]);
            p.dims = vec![start];
            match run(&p, 1e-6) {
                Err(Err::Full { part: 0, .. }) if start < 20 => {}
                Ok(o) if start == 20 => {
                    close(&rho(&o, 0), |i, j| C::from(if i == 19 && j == 19 { 1.0 } else { 0.0 }), 1e-6)
                }
                other => panic!("{other:?}"),
            }
        }
    }

    /// A warm mode with 50 quanta on average, cut at 32 or 64 levels and sized by qlay: too small, so it asks for more
    /// levels, also where it does not settle.
    #[test]
    fn warm_mode_cut_too_small_asks_for_more() {
        let nth = 50.0f64;
        let l = vec![vec![term(0, 0, 0)], vec![term(0, 1, 1)]];
        for (d, tol) in [(32, 1e-4), (32, 1e-8), (64, 1e-4)] {
            let mut p = mode(d, 1, vec![term(0, 2, 2)], l.clone(), vec![(1.0 + nth).sqrt(), nth.sqrt(), 1.0]);
            p.dims = vec![d / 2];
            let got = run(&p, tol);
            assert!(matches!(got, Err(Err::Full { part: 0, .. })), "{d} levels, tol {tol:.0e}: {got:?}");
        }
    }

    /// `H = w n + s a†² + f a† + h.c.`, loss 1 and `nth` quanta around
    fn gaussian(dims: usize, cap: usize, s: C, f: C, w: f64, nth: f64) -> Prog {
        let mut p = mode(cap, 1, vec![], vec![vec![term(0, 0, 0)], vec![term(0, 1, 1)]], vec![]);
        let root = |i: usize| ((i + 1) as f64 * (i + 2) as f64).sqrt();
        p.loc.push(band(2, (0..cap).map(root)));
        p.loc.push(band(-2, (0..cap).map(|i| if i < 2 { 0.0 } else { root(i - 2) })));
        // (code 11 is i): w n, then each of s a†², s* a², f a† and f* a as a real and an imaginary term
        p.h.push(term(0, 2, 2));
        for (loc, re, im) in [(4, 3, 4), (3, 3, 5), (1, 6, 7), (0, 6, 8)] {
            p.h.push(term(0, loc, re));
            p.h.push(Term { f: vec![(0, loc)], tape: vec![(0, im), (11, 0), (3, 0)] });
        }
        p.num = vec![(1.0 + nth).sqrt(), nth.sqrt(), w, s.re, s.im, -s.im, f.re, f.im, -f.im];
        p.dims = vec![dims];
        p
    }

    /// Squeezing past its threshold, `|s| = 1/4`, has no steady state and says so from the share at the top. Just under
    /// it, or with a drive that fills the mode with 200 quanta, a larger size is asked for.
    #[test]
    fn squeezing_past_threshold_runs_away() {
        for (s, f, away) in
            [(0.5, 0.0, true), (0.27, 1.0, true), (0.249, 0.0, false), (0.0, 200f64.sqrt() / 2.0, false)]
        {
            match steady(&Cpu, &gaussian(1, 256, C::new(0.0, s), f.into(), 0.0, 0.0), 1e-4) {
                Err(Err::Full { part: 0, t }) => assert_eq!(t.is_nan(), away, "s {s}, f {f}"),
                o => panic!("s {s}, f {f}: {:?}", o.map(|o| o.err)),
            }
        }
    }

    /// Twenty random Gaussian modes, sized by qlay. Where they settle is known from `<a>`, `<a†a>` and `<aa>`, which a size that is large enough gives.
    #[test]
    fn gaussian_modes_find_their_size() {
        let (mut seed, i) = (7, C::i());
        let mut shorts = 0;
        for _ in 0..20 {
            let r = noise(&mut seed, 3);
            let (s, f, w, nth) = (0.3 * r[0], r[1], r[2].re, (r[2].im * 0.8).max(0.0));
            let (s, u) = (if s.norm() > 0.17 { s * (0.17 / s.norm()) } else { s }, C::new(0.5, w));
            let sys = |dims, cap| gaussian(dims, cap, s, f, w, nth);
            let far = rho(&steady(&Cpu, &sys(120, 120), 1e-10).unwrap(), 0);
            // the moments as the equations of motion of a and of its square give them
            let a = (-i * f * u.conj() + 2.0 * s * f.conj()) / (u.norm_sqr() - 4.0 * s.norm_sqr());
            let g = 8.0 * s.norm_sqr() / (1.0 + 4.0 * w * w);
            let n = (nth + g) / (1.0 - 2.0 * g);
            let aa = -2.0 * i * s * (2.0 * n + 1.0) / C::new(1.0, 2.0 * w);
            let mean = |k: usize, v: &dyn Fn(f64) -> f64| (k..120).map(|j| far[(j, j - k)] * v(j as f64)).sum::<C>();
            for (got, want) in [
                (mean(1, &f64::sqrt), a),
                (mean(0, &|j| j), C::from(n + a.norm_sqr())),
                (mean(2, &|j| (j * (j - 1.0)).sqrt()), aa + a * a),
            ] {
                assert!((got - want).norm() < 1e-8, "{got} against {want}");
            }
            for tol in [1e-4, 1e-6, 1e-8] {
                let mut cap = 8;
                let got = loop {
                    match steady(&Cpu, &sys(1, cap), tol) {
                        Err(Err::Full { .. }) => cap *= 2,
                        o => break rho(&o.unwrap(), 0),
                    }
                };
                let diff = Mat::from_fn(120, 120, |i, j| {
                    far[(i, j)] - if i.max(j) < got.nrows() { got[(i, j)] } else { C::ZERO }
                });
                let dist =
                    diff.self_adjoint_eigenvalues(Side::Lower).unwrap().iter().map(|e| e.abs()).sum::<f64>() / 2.0;
                assert!(dist < tol, "s {s}, f {f}, w {w}, nth {nth}: {dist:.1e} off at {cap} levels, tol {tol:.0e}");
                shorts += (cap < 64) as usize;
            }
        }
        assert!(shorts > 20, "only {shorts} of 60 took under 64 levels");
    }

    /// More swept values than threads: each waits in a thread of the pool for its LU, which must not need that pool.
    /// Two modes, since faer shares out only large blocks.
    #[test]
    fn sweep_wider_than_the_pool_ends() {
        let many = 2 * rayon::current_num_threads();
        let num = [(0..many).map(|b| 0.1 + 0.2 * b as f64 / many as f64).collect(), vec![0.2; many], vec![1.0; many]];
        let h = vec![term(0, 2, 2), term(0, 0, 0), term(0, 1, 0)];
        let mut p = mode(6, many, h, vec![vec![term(0, 0, 2)], vec![term(1, 0, 2)]], num.concat());
        (p.dims, p.cap) = (vec![6, 6], vec![6, 6]);
        for f in [[(0, 0), (1, 1)], [(0, 1), (1, 0)]] {
            p.h.push(Term { f: f.to_vec(), tape: vec![(0, 1)] });
        }
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            faer::set_global_parallelism(Par::rayon(8));
            tx.send(steady(&Cpu, &p, 1e-4).unwrap().v.len())
        });
        assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(60)), Ok(many));
    }

    /// The same bytes on 1 and 4 threads (4 is the most a job here may use).
    #[test]
    fn same_on_any_thread_count() {
        let h = vec![term(0, 2, 0), term(0, 0, 1), term(0, 1, 1)];
        let p = mode(40, 1, h, vec![vec![term(0, 0, 2)], vec![term(0, 1, 3)]], vec![0.3, 0.7, 1.0, 0.4]);
        let on =
            |k| rayon::ThreadPoolBuilder::new().num_threads(k).build().unwrap().install(|| run(&p, 1e-8).unwrap().v);
        assert_eq!(on(1), on(4));
    }

    /// The answer straight from the full table of `R`, with one row swapped for the trace: for small tests only.
    fn direct(p: &Prog) -> Mat<C> {
        let ops = ops(&Cpu, p);
        let s = Sys::new(&Cpu, p, &ops);
        let n = s.n;
        let mut r = Mat::<C>::zeros(n * n, n * n);
        for k in 0..n * n {
            let mut e = vec![C::ZERO; n * n];
            e[k] = C::ONE;
            s.rate(&e).iter().enumerate().for_each(|(i, v)| r[(i, k)] = *v);
        }
        (0..n * n).for_each(|k| r[(0, k)] = C::from((k / n == k % n) as u8 as f64));
        let mut b = Mat::<C>::zeros(n * n, 1);
        b[(0, 0)] = C::ONE;
        r.partial_piv_lu().solve_in_place(b.as_mut());
        Mat::from_fn(n, n, |i, j| b[(i * n + j, 0)])
    }

    /// A warm mode with 20 quanta on average in 64 levels: chance spreads slowly over all of them, which the map alone
    /// took more than 1000 steps for.
    #[test]
    fn very_warm_mode() {
        let (d, nth) = (64, 20.0f64);
        let l = vec![vec![term(0, 0, 0)], vec![term(0, 1, 1)]];
        let o = run(&mode(d, 1, vec![term(0, 2, 2)], l, vec![(1.0 + nth).sqrt(), nth.sqrt(), 1.0]), 1e-9).unwrap();
        let x = nth / (1.0 + nth);
        let z = (1.0 - x.powi(d as i32)) / (1.0 - x);
        close(&rho(&o, 0), |i, j| C::from(if i == j { x.powi(i as i32) / z } else { 0.0 }), 1e-8);
    }

    /// The one-atom laser of QuTiP's lecture 2B, with the terms that do not keep the number of quanta: a mode of 16
    /// levels and an atom pumped hard, against the full table.
    #[test]
    fn laser() {
        let (d, w, g, k, pump) = (16, std::f64::consts::TAU, 0.1 * std::f64::consts::PI, 0.04f64, 9.0f64);
        let loc = vec![
            band(1, (1..=d).map(|i| (i as f64).sqrt())),
            band(-1, (0..d).map(|i| (i as f64).sqrt())),
            band(0, (0..d).map(|i| i as f64)),
            band(1, [1.0, 0.0].into_iter()),
            band(-1, [0.0, 1.0].into_iter()),
            band(0, [0.0, 1.0].into_iter()),
        ];
        let two = |a, b, num| Term { f: vec![(0, a), (1, b)], tape: vec![(0, num)] };
        let h = vec![term(0, 2, 0), term(1, 5, 0), two(0, 3, 1), two(0, 4, 1), two(1, 3, 1), two(1, 4, 1)];
        let l = vec![vec![term(0, 0, 2)], vec![term(1, 4, 3)]];
        let num = vec![w, g, k.sqrt(), pump.sqrt()];
        let p = Prog { dims: vec![d, 2], cap: vec![d, 2], batch: 1, loc, h, l, num, ..Default::default() };
        let want = direct(&p);
        close(&rho(&run(&p, 1e-9).unwrap(), 0), |i, j| want[(i, j)], 1e-8);
    }

    /// A random system of three parts with one steady state and decays a million times slower than others, from a
    /// fuzzer: the map stalled on it at its tol.
    #[test]
    fn slow_random_system() {
        let full = |d: usize, v: &[(f64, f64)]| Loc::Full { d, vals: v.iter().map(|&(a, b)| C::new(a, b)).collect() };
        let mut b = vec![(0.0, 0.0); 9];
        (b[3], b[7]) = ((-0.28, -0.45), (2.12, -0.89));
        let f = [(0.5, -0.35), (0.29, -0.61), (0.13, -0.12), (-0.49, 0.29)];
        let g = [(-0.21, 0.36), (-0.06, 1.31), (-0.12, 0.23), (-0.19, -0.42)];
        let loc = vec![full(3, &b), full(2, &f), full(2, &g)];
        let l = vec![vec![Term { f: vec![(1, 1), (2, 2)], tape: vec![(0, 0)] }, term(0, 0, 1)]];
        let p = Prog {
            dims: vec![3, 2, 2],
            cap: vec![3, 2, 2],
            batch: 1,
            loc,
            l,
            num: vec![-0.19, 0.5],
            ..Default::default()
        };
        let want = direct(&p);
        close(&rho(&run(&p, 1e-5).unwrap(), 0), |i, j| want[(i, j)], 1e-5);
    }

    /// A warm mode with 2 quanta on average, driven, against the full table.
    #[test]
    fn driven_warm_mode() {
        let (d, nth) = (32, 2.0f64);
        let l = vec![vec![term(0, 0, 0)], vec![term(0, 1, 1)]];
        let h = vec![term(0, 2, 2), term(0, 0, 3), term(0, 1, 3)];
        let p = mode(d, 1, h, l, vec![(1.0 + nth).sqrt(), nth.sqrt(), 1.0, 0.7]);
        let want = direct(&p);
        close(&rho(&run(&p, 1e-9).unwrap(), 0), |i, j| want[(i, j)], 1e-8);
    }
}
