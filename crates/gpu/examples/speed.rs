//! Times each `Dev` method on an Ising chain of n qubits, CPU against GPU, after a warm-up:
//! `cargo run --release -p qlay-gpu --example speed -- n`
use qlay_core::{Cpu, Dev, Loc, Prog, Term, C};
use std::time::Instant;

fn main() {
    let n: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(14);
    let one = |x: f64| C::new(x, 0.0);
    let p = Prog {
        dims: vec![2; n],
        cap: vec![2; n],
        batch: 1,
        loc: vec![
            Loc::Full { d: 2, vals: vec![one(0.0), one(1.0), one(1.0), one(0.0)] },
            Loc::Band { off: 0, vals: vec![one(1.0), one(-1.0)] },
        ],
        ..Default::default()
    };
    let term = |f| Term { f, tape: vec![] };
    let h: Vec<Term> =
        (0..n).map(|i| term(vec![(i, 0)])).chain((0..n - 1).map(|i| term(vec![(i, 1), (i + 1, 1)]))).collect();
    let c = vec![one(0.5); h.len()];
    let d = 1 << n;
    let x: Vec<C> = (0..d).map(|i| C::new((i as f64).sin(), (i as f64).cos())).collect();
    time("CPU", &Cpu, &p, &h, &c, &x);
    if let Some(g) = qlay_gpu::gpu() {
        time(&g.name(), g, &p, &h, &c, &x);
    }
}

fn time<D: Dev>(name: &str, dev: &D, p: &Prog, h: &[Term], c: &[C], x: &[C]) {
    let (n, k) = (x.len(), 100);
    let op = dev.op(p, &p.dims, h);
    let xb = dev.load(x);
    let mut y = dev.zero(n);
    dev.on(&op, c, false, 1, &xb, &mut y);
    dev.read(&y);
    let clock = Instant::now();
    for _ in 0..k {
        dev.on(&op, c, false, 1, &xb, &mut y);
    }
    dev.read(&y);
    let on = clock.elapsed().as_secs_f64() / k as f64;
    let clock = Instant::now();
    for _ in 0..k {
        dev.axpy(&[C::new(0.5, 0.0)], &xb, &mut y);
    }
    dev.read(&y);
    let axpy = clock.elapsed().as_secs_f64() / k as f64;
    let clock = Instant::now();
    for _ in 0..k {
        dev.dots(&xb, &y, n, 1);
    }
    let dots = clock.elapsed().as_secs_f64() / k as f64;
    let clock = Instant::now();
    for _ in 0..k {
        dev.zero(n);
    }
    dev.read(&y);
    let zero = clock.elapsed().as_secs_f64() / k as f64;
    println!(
        "{name}: {} numbers, on {:.3} ms, axpy {:.3} ms, dots {:.3} ms, zero {:.3} ms",
        n,
        on * 1e3,
        axpy * 1e3,
        dots * 1e3,
        zero * 1e3
    );
}
