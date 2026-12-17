//! The lowest energies of `H`, with every part at its largest size, and their states.
use faer::linalg::matmul::matmul;
use faer::linalg::solvers::Solve;
use faer::sparse::linalg::cholesky::factorize_symbolic_cholesky;
use faer::sparse::linalg::solvers::Llt;
use faer::sparse::{SparseColMat, Triplet};
use faer::{Accum, Mat, MatMut, MatRef, Par, Side};
use qlay_core::{Cpu, Dev, Err, Loc, Prog, C};
use rayon::prelude::*;

/// Up to this size `H` is solved whole: there it costs what Lanczos does for about 10 levels.
const DENSE: usize = 800;
/// Up to this size `H` is solved whole too where Lanczos does not settle.
const WHOLE: usize = 2048;
/// Lanczos gives up after this many products.
const STEPS: usize = 5000;
/// Rows summed together, in a fixed order, so no sum hangs on the thread count.
const ROWS: usize = 4096;

/// The `k` lowest energies, (batch, k), and their states, (batch, D, k), of `H` at `t = 0` and `cap`.
/// Each pair is checked before it is returned: `|H v - e v|` within `tol` of the size of `H`, else `Fail`.
pub fn eig(p: &Prog, k: usize, tol: f64) -> Result<(Vec<f64>, Vec<C>), Err> {
    let d: usize = p.cap.iter().product();
    let k = k.clamp(1, d);
    let c = p.coef(&p.h, 0.0);
    // H made ready once for all batch entries. Past 512 levels they go one at a time: each holds a (D, D) matrix or
    // a Lanczos basis.
    let o = Cpu.op(&Prog { loc: p.loc.clone(), batch: 1, ..Default::default() }, &p.cap, &p.h);
    // Lanczos keeps 3 k + 20 states
    let m = (3 * k + 20).min(d);
    let all = (0..p.batch)
        .into_par_iter()
        .with_min_len(if d > 512 { p.batch } else { 1 })
        .map(|b| {
            let cb: Vec<C> = (0..p.h.len()).map(|t| c[t * p.batch + b]).collect();
            // H x, x (D, r)
            let h = |x: &Vec<C>, r: usize| {
                let mut y = Cpu.zero(d * r);
                Cpu.on(&o, &cb, false, r, x, &mut y);
                y
            };
            qlay_core::go()?;
            let found = if d <= DENSE {
                dense(d, k, h)
            } else if let Some((s, size, a)) = under(p, &cb, k) {
                // 1 / (s - H) has the states of H, the lowest still lowest but now far from the rest: however wide H
                // is, they settle in a few steps. Tighter, since H makes what is left of the rest larger again.
                let inv = |x: &Vec<C>, _| {
                    let mut y: Vec<C> = x.iter().map(|x| -x).collect();
                    a.solve_in_place(MatMut::from_column_major_slice_mut(&mut y, d, 1));
                    y
                };
                lanczos(d, k, 0.01 * tol, m, inv).map(|(e, v, _)| (e.iter().map(|e| s - 1.0 / e).collect(), v, size))
            } else {
                lanczos(d, k, tol, m, h)
            };
            qlay_core::go()?;
            let (e, v, size) = if d <= WHOLE { found.or_else(|_| dense(d, k, h))? } else { found? };
            // what tol allows, or rounding over D sums
            let ok = 10.0 * tol.max(1e-12).max(d as f64 * f64::EPSILON) * size;
            for (i, e) in e.iter().enumerate() {
                let x = v.iter().skip(i).step_by(k).copied().collect();
                let r = h(&x, 1).iter().zip(&x).map(|(y, x)| (y - e * x).norm_sqr()).sum::<f64>().sqrt();
                if r.is_nan() || r > ok {
                    return Err(Err::Fail(format!(
                        "eig: energy {i} came out wrong: |H v - e v| is {:.1e} of the size of H",
                        r / size
                    )));
                }
            }
            Ok((e, v))
        })
        .collect::<Result<Vec<_>, Err>>()?;
    // no copy for one entry
    let all = all.into_iter().reduce(|(mut e, mut v), (f, w)| {
        e.extend(f);
        v.extend(w);
        (e, v)
    });
    Ok(all.unwrap_or_default())
}

/// Energies from the lowest up, and their states as columns, of the Hermitian (n, n) matrix `f(i, j)`, of which
/// only i >= j is read. faer loses digits on large numbers (1e-6 of the size once they pass about 4e9, as GHz in
/// rad/s do), so it solves the matrix times a power of 2 that brings it near 1.
fn herm(n: usize, f: impl Fn(usize, usize) -> C) -> Result<(Vec<f64>, Mat<C>), Err> {
    let big = (0..n).flat_map(|j| (j..n).map(move |i| (i, j))).fold(0.0, |b: f64, (i, j)| b.max(f(i, j).norm()));
    let s = if big > 0.0 { big.log2().round().exp2() } else { 1.0 };
    let es = Mat::from_fn(n, n, |i, j| if i >= j { f(i, j) / s } else { C::default() })
        .self_adjoint_eigen(Side::Lower)
        .map_err(|e| Err::Fail(format!("eig: the energies were not found ({e:?})")))?;
    Ok((es.S().column_vector().iter().map(|x| x.re * s).collect(), es.U().to_owned()))
}

/// `H` written out, as `H` on every basis state at once, and solved whole; with the size of `H`.
fn dense(d: usize, k: usize, h: impl Fn(&Vec<C>, usize) -> Vec<C>) -> Result<(Vec<f64>, Vec<C>, f64), Err> {
    let m = h(&(0..d * d).map(|i| if i % (d + 1) == 0 { C::ONE } else { C::default() }).collect(), d);
    let (e, u) = herm(d, |i, j| m[i * d + j])?;
    drop(m);
    let u = u.as_ref();
    let v = (0..d).flat_map(|i| (0..k).map(move |j| u[(i, j)])).collect();
    Ok((e[..k].to_vec(), v, e[0].abs().max(e[d - 1].abs())))
}

/// A shift `s` under the lowest level of `H`, the size of `H`, and `H - s` factored. None when the factor would hold
/// over 100 numbers a row: past that, as for a chain of qubits, plain Lanczos is quicker.
fn under(p: &Prog, c: &[C], k: usize) -> Option<(f64, f64, Llt<usize, C>)> {
    let d: usize = p.cap.iter().product();
    // row i of H, as (column, value)
    let row = |i: usize| {
        let of = |(t, c): (&qlay_core::Term, &C)| {
            t.f.iter().fold(vec![(i, *c)], |row, &(part, loc)| {
                let (n, w) = (p.cap[part], p.cap[part + 1..].iter().product::<usize>());
                let a = i / w % n;
                let to: Vec<(usize, C)> = match &p.loc[loc] {
                    Loc::Band { off, vals } => a.checked_add_signed(*off).map(|b| (b, vals[a])).into_iter().collect(),
                    Loc::Full { d, vals } => vals[a * d..][..n].iter().copied().enumerate().collect(),
                };
                let to = to.iter().filter(|e| e.0 < n && e.1 != C::default());
                to.flat_map(|&(b, y)| row.iter().map(move |&(j, x)| (j + b * w - a * w, x * y))).collect()
            })
        };
        p.h.iter().zip(c).flat_map(of).collect::<Vec<_>>()
    };
    // sure to fill up, so not worth a look
    if d > 1000 * p.cap.iter().max()? || row(d / 2).len() > 200 {
        return None;
    }
    let rows: Vec<_> = (0..d).into_par_iter().map(row).collect();
    let on = |i: usize| rows[i].iter().filter(|e| e.0 == i).map(|e| e.1.re).sum::<f64>();
    let size = rows.iter().map(|row| row.iter().map(|e| e.1.norm()).sum()).fold(0.0, f64::max);
    let less = |s: f64| {
        let all = rows.iter().enumerate().flat_map(|(i, row)| {
            row.iter().map(move |&(j, x)| Triplet::new(i, j, x)).chain([Triplet::new(i, i, C::from(-s))])
        });
        SparseColMat::try_new_from_triplets(d, d, &all.collect::<Vec<_>>()).ok()
    };
    let a = less(0.0)?;
    let fill = factorize_symbolic_cholesky(a.symbolic(), Side::Lower, Default::default(), Default::default()).ok()?;
    if fill.len_val() > 100 * d {
        return None;
    }
    // H - s factors only where s is under every level. No number on the diagonal is, so from the least of them down in
    // growing steps, then half a step back up at a time, to about what the k levels span or 1/20 of the way down: near
    // enough that they stand out, and not so near that one hides the others
    let llt = |s: f64| less(s)?.sp_cholesky(Side::Lower).ok();
    let mut on: Vec<f64> = (0..d).map(on).collect();
    on.sort_by(f64::total_cmp);
    let span = (on[k.min(d - 1)] - on[0]).max(1e-9 * size);
    let (mut top, mut by) = (on[0], span);
    while llt(top - by).is_none() {
        if by.is_nan() || by >= 100.0 * size {
            return None;
        }
        (top, by) = (top - by, 4.0 * by);
    }
    for _ in 0..6 {
        if by > span {
            by /= 2.0;
            top -= if llt(top - by).is_none() { by } else { 0.0 };
        }
    }
    let s = top - 2.0 * by;
    Some((s, size, llt(s)?))
}

/// Lanczos from one random state with a fixed seed. The basis is (D, m) by rows, each new state made orthogonal to
/// all before it, twice. When it is full the lowest Ritz states stay with the state still to expand (a thick
/// restart), so it never holds more than m. One start reaches one state of each level, so once the k lowest settle
/// they are kept, all else is dropped, and the search goes on from a new random state as long as the first start
/// took: a second state of a level shows up there. It ends when that changes none of the k lowest. Gives the size of
/// `H` too, as the widest Ritz energy.
fn lanczos(
    d: usize,
    k: usize,
    tol: f64,
    m: usize,
    h: impl Fn(&Vec<C>, usize) -> Vec<C>,
) -> Result<(Vec<f64>, Vec<C>, f64), Err> {
    let (mut q, mut len, mut seed) = (vec![C::default(); d * m], 0, 7);
    // t[j][i] = <q_i|H|q_j>, exact up to i = j; past it only the rows of the states still to expand, for how far
    // each Ritz state is from exact
    let mut t: Vec<Vec<C>> = Vec::new();
    // a zero state, so a random one
    add(&mut q, m, &mut len, vec![C::default(); d], &mut seed);
    // steps: products H x; first: those the first start took
    let (mut next, mut steps, mut first, mut wait, mut wide) = (0, 0, 0, 0, 0.0f64);
    // the k lowest when they last settled
    let mut last: Vec<f64> = Vec::new();
    loop {
        qlay_core::go()?;
        // H on the state not yet expanded
        let j = t.len();
        if len > j {
            let x = q.par_chunks(m).map(|r| r[j]).collect();
            steps += 1;
            t.push(add(&mut q, m, &mut len, h(&x, 1), &mut seed));
        }
        // n states expanded, b (0 or 1) still to expand; full: no room for the next one
        let (n, b) = (t.len(), len - t.len());
        let full = m < d && len + b > m;
        if n < k || (n < next && b > 0 && !full) {
            continue;
        }
        next = n + n / 8;
        let (e, s) = herm(n, |i, j| t[i][j].conj())?;
        // how far each Ritz state is from being exact: the part of H Q s outside Q, rows n.. of T s
        let row = |l: usize, i: usize| (0..n).map(|j| t[j].get(l).copied().unwrap_or_default() * s[(j, i)]).sum::<C>();
        let off = |i: usize| (n..len).map(|l| row(l, i).norm_sqr()).sum::<f64>().sqrt();
        // tol is relative to the energies asked for and the next one, so a lowest energy of 0 still has a size,
        // but never tighter than rounding allows in H, whose size the widest Ritz energy soon reaches
        let size = e[0].abs().max(e[k.min(n - 1)].abs());
        wide = wide.max(e[0].abs()).max(e[n - 1].abs());
        let settled = (0..k).all(|i| off(i) <= (tol * size).max(1e-12 * wide));
        let same = !last.is_empty() && last.iter().zip(&e).all(|(a, e)| (a - e).abs() <= tol * size);
        if settled && (b == 0 || steps >= wait && same) {
            let mut v = vec![C::default(); d * k];
            v.par_chunks_mut(k * ROWS).zip(q.par_chunks(m * ROWS)).for_each(|(v, r)| {
                let y = mul(r, m, n, s.as_ref().subcols(0, k));
                v.iter_mut().enumerate().for_each(|(x, v)| *v = y[(x / k, x % k)]);
            });
            return Ok((e[..k].to_vec(), v, wide));
        }
        if steps >= STEPS {
            return Err(Err::Fail(format!(
                "eig: the {k} lowest energies did not settle in {STEPS} steps. Ask for fewer, or give each part a size"
            )));
        }
        let new = settled && steps >= wait;
        if full || new {
            // keep the p lowest Ritz states, Q s, and after them the states to expand, with T to match; for a new
            // start only the k lowest
            let (p, b) = if new { (k, 0) } else { ((m / 2).max(k).min(m - 2 * b).min(n), b) };
            let tp: Vec<Vec<C>> = (0..p)
                .map(|i| {
                    let mut c = vec![C::default(); p + b];
                    c[i] = e[i].into();
                    (0..b).for_each(|l| c[p + l] = row(n + l, i));
                    c
                })
                .collect();
            q.par_chunks_mut(m * ROWS).for_each(|r| {
                let y = mul(r, m, n, s.as_ref().subcols(0, p));
                for (i, r) in r.chunks_mut(m).enumerate() {
                    r.copy_within(n..n + b, p);
                    r[..p].iter_mut().enumerate().for_each(|(j, x)| *x = y[(i, j)]);
                }
            });
            (t, len) = (tp, p + b);
            if new {
                // each new start runs as long as the first did
                if wait == 0 {
                    first = steps;
                }
                (last, wait) = (e[..k].to_vec(), steps + first);
                add(&mut q, m, &mut len, vec![C::default(); d], &mut seed);
            }
        }
    }
}

/// Makes `w` orthogonal to the first `len` states of `q` (D, m), twice, and puts it after them if it fits in D.
/// Gives what it was made of: `<q_i|w>` for each state before it, its own length last. A `w` that is already in
/// the space is replaced by a random one.
fn add(q: &mut [C], m: usize, len: &mut usize, mut w: Vec<C>, seed: &mut u64) -> Vec<C> {
    let (d, at) = (q.len() / m, *len);
    let size = |w: &[C]| w.par_chunks(ROWS).map(|w| w.iter().map(|x| x.norm_sqr()).sum()).collect::<Vec<f64>>();
    let before = size(&w).iter().sum::<f64>().sqrt();
    let mut c = proj(q, m, at, &mut w);
    let mut r = size(&w).iter().sum::<f64>().sqrt();
    if r > 1e-10 * before {
        c.push(r.into());
    } else {
        // H q is in the space already: go on from a new direction
        w = (0..d).map(|_| C::new(rand(seed), rand(seed))).collect();
        proj(q, m, at, &mut w);
        r = size(&w).iter().sum::<f64>().sqrt();
    }
    if at < d {
        q.par_chunks_mut(m).zip(&w).for_each(|(q, w)| q[at] = w / r);
        *len += 1;
    }
    c
}

/// `w` less its part along the first `len` states of `q` (D, m), twice: what it took, `<q_i|w>`. By blocks of rows,
/// each a product of its own, added in order.
fn proj(q: &[C], m: usize, len: usize, w: &mut [C]) -> Vec<C> {
    let mut c = vec![C::default(); len];
    for _ in 0..if len > 0 { 2 } else { 0 } {
        let parts = q.par_chunks(m * ROWS).zip(w.par_chunks(ROWS)).map(|(q, w)| {
            let mut s = Mat::<C>::zeros(len, 1);
            let q = MatRef::from_row_major_slice(q, w.len(), m).subcols(0, len);
            matmul(&mut s, Accum::Replace, q.adjoint(), MatRef::from_row_major_slice(w, w.len(), 1), C::ONE, Par::Seq);
            (0..len).map(|i| s[(i, 0)]).collect()
        });
        let s = total(parts.collect(), len);
        let sm = MatRef::from_row_major_slice(&s, len, 1);
        w.par_chunks_mut(ROWS).zip(q.par_chunks(m * ROWS)).for_each(|(w, q)| {
            let q = MatRef::from_row_major_slice(q, w.len(), m).subcols(0, len);
            matmul(MatMut::from_row_major_slice_mut(w, w.len(), 1), Accum::Add, q, sm, -C::ONE, Par::Seq);
        });
        c.iter_mut().zip(&s).for_each(|(c, s)| *c += s);
    }
    c
}

/// `Q[:, :n] s` for one block of rows of the basis `q` (rows, m).
fn mul(q: &[C], m: usize, n: usize, s: MatRef<C>) -> Mat<C> {
    let mut y = Mat::zeros(q.len() / m, s.ncols());
    matmul(&mut y, Accum::Replace, MatRef::from_row_major_slice(q, q.len() / m, m).subcols(0, n), s, C::ONE, Par::Seq);
    y
}

/// The parts added up in order, each `n` numbers: the same on any thread count.
fn total(parts: Vec<Vec<C>>, n: usize) -> Vec<C> {
    parts.iter().fold(vec![C::default(); n], |a, p| a.iter().zip(p).map(|(a, p)| a + p).collect())
}

/// The next number in [-1, 1) from a fixed sequence.
fn rand(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*seed >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlay_core::{Loc, Term};
    use std::f64::consts::PI;

    fn prog(dims: Vec<usize>, loc: Vec<Loc>, h: Vec<Vec<(usize, usize)>>) -> Prog {
        // as crates/py/src/lib.rs does when the module loads
        faer::set_global_parallelism(faer::Par::rayon(8));
        let h = h.into_iter().map(|f| Term { f, tape: vec![(0, 0)] }).collect();
        Prog { cap: dims.clone(), dims, batch: 1, loc, h, num: vec![1.0], ..Default::default() }
    }

    /// The band `off` above the diagonal (below when negative): `f(i)` in row `i`, 0 where it leaves the matrix.
    fn band(off: isize, d: usize, f: impl Fn(usize) -> f64) -> Loc {
        let at = |i: usize| (0..d as isize).contains(&(i as isize + off));
        Loc::Band { off, vals: (0..d).map(|i| C::from(if at(i) { f(i) } else { 0.0 })).collect() }
    }

    fn n(d: usize) -> Loc {
        band(0, d, |i| i as f64)
    }

    /// n, a and a dag of a mode
    fn mode(d: usize) -> [Loc; 3] {
        [n(d), band(1, d, |i| ((i + 1) as f64).sqrt()), band(-1, d, |i| (i as f64).sqrt())]
    }

    /// An open chain of m spins, S.S between neighbours.
    fn chain(m: usize) -> Prog {
        let s = |m: [[C; 2]; 2]| Loc::Full { d: 2, vals: m.concat() };
        let (o, h, i) = (C::default(), C::new(0.5, 0.0), C::new(0.0, 0.5));
        let loc = vec![s([[o, h], [h, o]]), s([[o, -i], [i, o]]), s([[h, o], [o, -h]])];
        prog(vec![2; m], loc, (0..m - 1).flat_map(|i| (0..3).map(move |k| vec![(i, k), (i + 1, k)])).collect())
    }

    fn close(a: &[f64], b: &[f64], tol: f64) {
        assert!(a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() < tol), "{a:?} {b:?}");
    }

    /// The energies and states of `p`, after checking that those of `p` with every number times 2 pi 1e9 (GHz in
    /// rad/s) are the same times that, to `tol`.
    fn units(p: &Prog, k: usize, tol: f64) -> (Vec<f64>, Vec<C>) {
        let ghz = 2.0 * PI * 1e9;
        let (e, v) = eig(p, k, 1e-10).unwrap();
        let big = eig(&Prog { num: p.num.iter().map(|x| x * ghz).collect(), ..p.clone() }, k, 1e-10).unwrap().0;
        close(&big.iter().map(|x| x / ghz).collect::<Vec<_>>(), &e, tol);
        (e, v)
    }

    /// H of `p` on x (D, r), made ready once.
    fn ham(p: &Prog) -> impl Fn(&Vec<C>, usize) -> Vec<C> + '_ {
        let (o, c, d) = (Cpu.op(p, &p.cap, &p.h), p.coef(&p.h, 0.0), p.cap.iter().product::<usize>());
        move |x: &Vec<C>, r: usize| {
            let mut y = Cpu.zero(d * r);
            Cpu.on(&o, &c, false, r, x, &mut y);
            y
        }
    }

    #[test]
    fn a_mode_counts_up() {
        let (e, v) = units(&prog(vec![10], vec![n(10)], vec![vec![(0, 0)]]), 3, 1e-12);
        close(&e, &[0.0, 1.0, 2.0], 1e-12);
        assert!((v[0].norm() - 1.0).abs() < 1e-12 && v.len() == 30);
    }

    /// Twelve equal qubits are past DENSE, so this is Lanczos: the level 1 is there twelve times.
    #[test]
    fn equal_qubits_give_their_double_level_twice() {
        let qubits = |m: usize| prog(vec![2; m], vec![n(2)], (0..m).map(|i| vec![(i, 0)]).collect());
        close(&units(&qubits(2), 4, 1e-12).0, &[0.0, 1.0, 1.0, 2.0], 1e-12);
        let mut want = vec![1.0; 14];
        (want[0], want[13]) = (0.0, 2.0);
        close(&units(&qubits(12), 14, 1e-9).0, &want, 1e-9);
    }

    /// Two equal qubits beside a mode, 2400 levels: each level of the pair is found twice by Lanczos too.
    #[test]
    fn two_equal_qubits_and_a_mode() {
        let [nc, ..] = mode(600);
        let p = prog(vec![600, 2, 2], vec![nc, n(2)], vec![vec![(0, 0)], vec![(1, 1)], vec![(2, 1)]]);
        let e = units(&p, 6, 1e-9).0;
        close(&e, &[0.0, 1.0, 1.0, 1.0, 2.0, 2.0], 1e-9);
    }

    /// A soft Kerr mode, n + n^2 / 100 + 0.3 (a + a dag), at 4000 levels, and n + (a + a dag)^4 / 20 at 1500 and 3000:
    /// too wide for plain Lanczos to settle.
    #[test]
    fn wide_modes() {
        let kerr = |d: usize| {
            let x = |off: isize| band(off, d, move |i| 0.3 * (i.max(i.wrapping_add_signed(off)) as f64).sqrt());
            let loc = vec![band(0, d, |i| i as f64 + (i * i) as f64 / 100.0), x(1), x(-1)];
            prog(vec![d], loc, vec![vec![(0, 0)], vec![(0, 1)], vec![(0, 2)]])
        };
        close(&units(&kerr(4000), 6, 1e-9).0, &units(&kerr(100), 6, 1e-11).0, 1e-9);
        let quartic = |d: usize| {
            let x = |off: isize| {
                let up = move |n: f64| match off.abs() {
                    2 => (4.0 * n + 6.0) * ((n + 1.0) * (n + 2.0)).sqrt(),
                    _ => ((n + 1.0) * (n + 2.0) * (n + 3.0) * (n + 4.0)).sqrt(),
                };
                band(off, d, move |i| up(i.min(i.wrapping_add_signed(off)) as f64) / 20.0)
            };
            let on = band(0, d, |i| i as f64 + (6 * i * i + 6 * i + 3) as f64 / 20.0);
            prog(vec![d], vec![on, x(2), x(-2), x(4), x(-4)], (0..5).map(|l| vec![(0, l)]).collect())
        };
        let want = units(&quartic(100), 6, 1e-9).0;
        for d in [1500, 3000] {
            close(&units(&quartic(d), 6, 1e-6).0, &want, 1e-6);
        }
    }

    /// Ten qubits, 8^i z + 0.7 x on the i-th: the factor fills up and plain Lanczos does not settle, so `H` is solved
    /// whole.
    #[test]
    fn wide_qubits() {
        let z = |i: usize| band(0, 2, move |n| 8f64.powi(i as i32) * (1.0 - 2.0 * n as f64));
        let x = Loc::Full { d: 2, vals: [0.0, 0.7, 0.7, 0.0].map(C::from).to_vec() };
        let loc = (0..10).map(z).chain([x]).collect();
        let p = prog(vec![2; 10], loc, (0..10).flat_map(|i| [vec![(i, i)], vec![(i, 10)]]).collect());
        let r: Vec<f64> = (0..10).map(|i| 8f64.powi(i).hypot(0.7)).collect();
        let low = -r.iter().sum::<f64>();
        let e = eig(&p, 4, 1e-10).unwrap().0;
        close(&e, &[low, low + 2.0 * r[0], low + 2.0 * r[1], low + 2.0 * (r[0] + r[1])], 1e-4);
    }

    /// A transmon's `d` lowest levels from 0, and its charge between them (d, d), from 61 charge states.
    fn transmon(ej: f64, ec: f64, d: usize) -> (Vec<f64>, Vec<C>) {
        let q = |i: usize| i as f64 - 30.0;
        let loc =
            vec![band(0, 61, |i| 4.0 * ec * q(i) * q(i)), band(1, 61, |_| -ej / 2.0), band(-1, 61, |_| -ej / 2.0)];
        let (e, v) = eig(&prog(vec![61], loc, vec![vec![(0, 0)], vec![(0, 1)], vec![(0, 2)]]), d, 1e-12).unwrap();
        let charge = (0..d * d).map(|ab| (0..61).map(|i| v[i * d + ab / d].conj() * q(i) * v[i * d + ab % d]).sum());
        (e.iter().map(|x| x - e[0]).collect(), charge.collect())
    }

    /// Two transmons on a bus of `m` levels, in GHz: 7 c.n + A.H + B.H + 0.08 (c.a + c.a dag)(A.charge + B.charge).
    fn bus(m: usize) -> Prog {
        let (d, (ea, qa), (eb, qb)) = (6, transmon(18.0, 0.25, 6), transmon(22.0, 0.25, 6));
        let g = |q: Vec<C>| Loc::Full { d, vals: q.iter().map(|q| q * 0.08).collect() };
        let [nc, a, ad] = mode(m);
        let loc =
            vec![band(0, m, |i| 7.0 * i as f64), a, ad, band(0, d, |i| ea[i]), band(0, d, |i| eb[i]), g(qa), g(qb)];
        let _ = nc;
        let h = vec![vec![(0, 0)], vec![(1, 3)], vec![(2, 4)], vec![(0, 1), (1, 5)], vec![(0, 2), (1, 5)]];
        let h = [h, vec![vec![(0, 1), (2, 6)], vec![(0, 2), (2, 6)]]].concat();
        prog(vec![m, d, d], loc, h)
    }

    /// The ZZ shift between the two transmons, E11 - E10 - E01 + E00 with the cavity empty, labelled by the largest
    /// part of each state: -406.3 kHz, as numpy finds. Solved whole (504 levels) and by Lanczos (2160).
    #[test]
    fn zz_of_two_transmons_through_a_bus() {
        for m in [14, 60] {
            let (e, v) = units(&bus(m), 8, 1e-9);
            let at = |c: usize, a: usize, b: usize| {
                let i = (c * 6 + a) * 6 + b;
                e[(0..8).max_by(|&x, &y| v[i * 8 + x].norm().total_cmp(&v[i * 8 + y].norm())).unwrap()]
            };
            let zz = at(0, 1, 1) - at(0, 1, 0) - at(0, 0, 1) + at(0, 0, 0);
            assert!((zz * 1e6 + 406.3).abs() < 0.1, "{m} levels: {} kHz", zz * 1e6);
        }
    }

    /// Open chain of 12 spins: D = 4096, so Lanczos, against the dense answer, its multiplets whole.
    #[test]
    fn heisenberg_chain_agrees_with_dense() {
        let p = chain(12);
        let (e, v) = units(&p, 4, 1e-8);
        let h = ham(&p);
        close(&e, &dense(4096, 4, &h).unwrap().0, 1e-8);
        close(&e[..2], &[-5.14209063, -4.86114794], 1e-7);
        // each state is one: H v = e v
        for (j, e) in e.iter().enumerate() {
            let x: Vec<C> = v.iter().skip(j).step_by(4).copied().collect();
            assert!(h(&x, 1).iter().zip(&x).map(|(a, b)| (a - e * b).norm_sqr()).sum::<f64>() < 1e-12);
        }
    }

    /// An open ferromagnet's lowest level is there once per spin and once more, so a start finds only some of them:
    /// all of them come out, then the first magnon, in both units.
    #[test]
    fn a_ferromagnet_gives_its_whole_lowest_level() {
        for (m, k) in [(12, 13), (12, 14)] {
            let g = -(m as f64 - 1.0) / 4.0;
            let mut want = vec![g; m + 1];
            want.push(g + 1.0 - (PI / m as f64).cos());
            close(&units(&Prog { num: vec![-1.0], ..chain(m) }, k, 1e-9).0, &want[..k], 1e-9);
        }
    }

    /// A basis of 16 states for 4 energies of 4096 levels: restarted again and again, it finds what eig finds.
    #[test]
    fn a_small_basis_restarts_to_the_same_energies() {
        let p = chain(12);
        let (e, _, _) = lanczos(4096, 4, 1e-10, 16, ham(&p)).unwrap();
        close(&e, &eig(&p, 4, 1e-10).unwrap().0, 1e-9);
    }

    /// faer alone loses digits on large numbers; through herm a random matrix gives the same energies at any scale.
    #[test]
    fn herm_is_right_at_any_scale() {
        let mut seed = 3;
        let x: Vec<C> = (0..40000).map(|_| C::new(rand(&mut seed), rand(&mut seed))).collect();
        let m = |i: usize, j: usize| x[i * 200 + j] + x[j * 200 + i].conj();
        let one = herm(200, m).unwrap().0;
        for s in [1e-12, 2.0 * PI * 1e9, 1e12] {
            let e = herm(200, |i, j| m(i, j) * s).unwrap().0;
            close(&e.iter().map(|e| e / s).collect::<Vec<_>>(), &one, 1e-12);
        }
    }

    /// Same bytes on 1, 3 and 7 threads: solved whole (512 levels), by plain Lanczos (4096) and from a shift (2160).
    #[test]
    fn the_thread_count_does_not_matter() {
        for p in [chain(9), chain(12), bus(60)] {
            let on = |n| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| eig(&p, 3, 1e-10));
            let one = on(1).unwrap();
            assert!([3, 7].into_iter().all(|n| on(n).unwrap() == one), "{:?}", p.dims);
        }
    }
}
