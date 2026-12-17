//! Every `Dev` method gives the CPU's numbers on the GPU: to 1e-5 of the largest entry at 32 bits, 1e-12 at 64.
use qlay_core::Err as E;
use qlay_core::{Cpu, Dev, Loc, Prog, Term, C};
use qlay_gpu::{gpu, note, run, solo};
use std::panic::{catch_unwind, AssertUnwindSafe};

/// Numbers that look random and are the same on every run.
fn blk(n: usize, seed: usize) -> Vec<C> {
    (0..n).map(|i| (i * 7 + seed * 131) as f64).map(|x| C::new((x * 1.37).sin(), (x * 0.71).cos())).collect()
}

fn same(what: &str, got: &[C], want: &[C], tol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    let big = want.iter().map(|z| z.norm()).fold(1.0, f64::max);
    let err = got.iter().zip(want).map(|(a, b)| (a - b).norm()).fold(0.0, f64::max);
    assert!(err <= tol * big, "{what}: off by {err:e} of {big}");
}

#[test]
fn every_method_gives_the_cpus_numbers() {
    let Some(g) = gpu() else {
        return println!("skipped: {}", note());
    };
    let tol = if g.bits() == 64 { 1e-12 } else { 1e-5 };
    // Three parts below their caps, both kinds of operator, a term on two parts and a term with no operator.
    let p = Prog {
        dims: vec![3, 4, 2],
        cap: vec![4, 5, 2],
        batch: 2,
        loc: vec![
            Loc::Band { off: 1, vals: blk(4, 1) },
            Loc::Band { off: -2, vals: blk(5, 2) },
            Loc::Full { d: 5, vals: blk(25, 3) },
            Loc::Full { d: 2, vals: blk(4, 4) },
        ],
        ..Default::default()
    };
    let term = |f: Vec<(usize, usize)>| Term { f, tape: vec![] };
    let terms = [term(vec![(0, 0), (1, 2)]), term(vec![(1, 1)]), term(vec![(2, 3), (0, 0)]), term(vec![])];
    let (d, r, k) = (24, 3, 2);
    let n = p.batch * d * r;
    let (c, x, y) = (blk(terms.len() * p.batch, 5), blk(n, 6), blk(n, 7));
    let (gx, gy) = (g.load(&x), g.load(&y));

    same("load and read", &g.read(&gx), &x, tol);
    same("zero", &g.read(&g.zero(n)), &vec![C::default(); n], 0.0);
    for dag in [false, true] {
        let (mut a, mut b) = (y.clone(), g.load(&y));
        Cpu.apply(&p, &p.dims, &terms, &c, dag, r, &x, &mut a);
        g.apply(&p, &p.dims, &terms, &c, dag, r, &gx, &mut b);
        same(if dag { "apply, mirrored" } else { "apply" }, &g.read(&b), &a, tol);
    }
    let w = blk(p.batch, 8);
    let (mut a, mut b) = (y.clone(), g.load(&y));
    Cpu.axpy(&w, &x, &mut a);
    g.axpy(&w, &gx, &mut b);
    same("axpy", &g.read(&b), &a, tol);

    let m = blk(p.batch * d * d, 9);
    let (mut a, mut b) = (y.clone(), g.load(&y));
    Cpu.mul(&m, d, r, &x, &mut a);
    g.mul(&g.load(&m), d, r, &gx, &mut b);
    same("mul", &g.read(&b), &a, tol);

    let w = blk(p.batch * r * k, 10);
    same("comb", &g.read(&g.comb(&gx, r, &w, k)), &Cpu.comb(&x, r, &w, k), tol);
    same("gram", &g.gram(&gx, &gy, d, r), &Cpu.gram(&x, &y, d, r), tol);
    same("dots", &g.dots(&gx, &gy, d, r), &Cpu.dots(&x, &y, d, r), tol);
    let big = blk((1 << 18) + 3, 12);
    same("load and read, in pieces", &g.read(&g.load(&big)), &big, tol);
    let long = blk(1 << 15, 11);
    let gl = g.load(&long);
    same("dots, long", &g.dots(&gl, &gl, 1 << 15, 1), &Cpu.dots(&long, &long, 1 << 15, 1), tol);
    assert!(catch_unwind(AssertUnwindSafe(|| g.zero(1 << 50))).is_err(), "a block too big for the card panics here");
}

#[test]
fn a_small_single_run_gets_one_thread() {
    let at = |batch, size| solo(batch, size, rayon::current_thread_index);
    assert_eq!([at(1, 1 << 14), at(1, (1 << 14) + 1), at(2, 2)], [Some(0), None, None]);
}

#[test]
fn the_choice_is_a_fixed_rule() {
    let on = |dev, size, steps| run(dev, size, steps, 1e-4, |g| Ok(g.bits()), || Ok(0)).ok();
    assert_eq!(run("cpu", usize::MAX, 0, 1e-4, |_| Ok(1), || Ok(0)).ok(), Some((0, "CPU".into())));
    assert!(run("CPU", 0, 0, 1e-4, |_| Ok(1), || Ok(0)).is_err(), "only \"auto\", \"cpu\" and \"gpu\"");
    assert_eq!(on("auto", 10, 0).map(|o| o.0), Some(0), "a tiny job stays on the CPU");
    let Some(bits) = gpu().map(|g| g.bits()) else {
        return println!("skipped: {}", note());
    };
    assert_eq!(on("auto", 1 << 24, 10).map(|o| o.0), Some(bits));
    assert_eq!(on("auto", 1 << 50, 10).map(|o| o.0), Some(0), "a block too big for the card stays on the CPU");
    assert_eq!(
        on("auto", 1 << 24, 1 << 30).map(|o| o.0),
        Some(if bits == 64 { 64 } else { 0 }),
        "32 bits only while rounding fits"
    );
    let fell = run("auto", 1 << 24, 10, 1e-4, |_| Err(E::Fail("rounding".into())), || Ok(0));
    assert_eq!(
        fell.ok().map(|o| o.0),
        (bits == 32).then_some(0),
        "a 32-bit card that misses tol hands auto's job back"
    );
    let tight = run("gpu", 0, 100, 1e-8, |_| Ok(()), || Ok(()));
    assert_eq!(matches!(&tight, Err(E::Fail(m)) if m.contains("tol=1.0e-6")), bits == 32, "{tight:?}");
}
