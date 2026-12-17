//! The proof: the cat job from the design, a cat state (alpha = 2) in a cavity that loses photons at rate 0.1, at 200
//! levels to time 2, in fixed RK4 steps on the GPU and on the CPU, each against the exact answer.
//!
//! `cargo run --release -p qlay-gpu --example cat -- [levels] [time] [steps]`
//!
//! rho is one vector of D x D numbers here, rho_ij with i first, so an operator on i acts from the left and one on j
//! from the right: `d rho/dt = k a rho a† - k/2 (n rho + rho n)` is `k a⊗a - k/2 (n⊗1 + 1⊗n)`, as a and n are real.
use qlay_core::{Cpu, Dev, Loc, Prog, Term, C};
use std::time::Instant;

const ALPHA: f64 = 2.0;
const K: f64 = 0.1;

fn main() {
    let arg = |i: usize, or: f64| std::env::args().nth(i).and_then(|s| s.parse().ok()).unwrap_or(or);
    let (d, t, steps) = (arg(1, 200.0) as usize, arg(2, 2.0), arg(3, 100.0) as usize);
    let band = |off, f: fn(f64) -> f64| Loc::Band { off, vals: (0..d).map(|i| C::new(f(i as f64), 0.0)).collect() };
    let term = |f| Term { f, tape: vec![] };
    let p = Prog {
        dims: vec![d, d],
        cap: vec![d, d],
        batch: 1,
        loc: vec![band(1, |i| (i + 1.0).sqrt()), band(0, |i| i)],
        h: vec![term(vec![(0, 0), (1, 0)]), term(vec![(0, 1)]), term(vec![(1, 1)])],
        ..Default::default()
    };
    let c = [K, -K / 2.0, -K / 2.0];
    let (start, exact) = (cat(d, 0.0), cat(d, t));
    let (zero, plus) = ([1.0, 0.0, 0.0, 0.0].map(|x| C::new(x, 0.0)), [C::new(0.5, 0.0); 4]);
    assert!((distance(&zero, &plus, 2) - 0.5f64.sqrt()).abs() < 1e-12, "the trace distance is wrong");

    println!("cat job: {d} levels, time {t}, {steps} steps of RK4, {} numbers a block", d * d);
    let (secs, cpu) = rk4(&Cpu, &p, &c, &start, t, steps);
    println!("CPU, 64-bit: {secs:.3} s, distance to exact {:.1e}", distance(&cpu, &exact, d));
    if !qlay_gpu::note().is_empty() {
        println!("note: {}", qlay_gpu::note());
    }
    let Some(g) = qlay_gpu::gpu() else {
        return println!("GPU: none");
    };
    rk4(g, &p, &c, &start, t, 1); // compiles the kernels
    let (secs, gpu) = rk4(g, &p, &c, &start, t, steps);
    let (to_exact, to_cpu) = (distance(&gpu, &exact, d), distance(&gpu, &cpu, d));
    let name = format!("{} ({}, {}-bit)", g.name(), g.kind(), g.bits());
    println!("{name}: {secs:.3} s, distance to exact {to_exact:.1e}, to the CPU {to_cpu:.1e}");
}

/// Fixed RK4 steps of `d rho/dt = L rho` with L fixed, by Horner's rule: x + h L (x + h/2 L (x + h/3 L (x + h/4 L x))).
fn rk4<D: Dev>(dev: &D, p: &Prog, c: &[f64], rho: &[C], t: f64, steps: usize) -> (f64, Vec<C>) {
    let clock = Instant::now();
    let h = t / steps as f64;
    let mut x = dev.load(rho);
    for _ in 0..steps {
        let level = |v: &D::Buf, m: f64| {
            let mut w = dev.zero(rho.len());
            dev.axpy(&[C::new(1.0, 0.0)], &x, &mut w);
            let k: Vec<C> = c.iter().map(|c| C::new(c * h / m, 0.0)).collect();
            dev.apply(p, &p.dims, &p.h, &k, false, 1, v, &mut w);
            w
        };
        let mut v = level(&x, 4.0);
        for m in [3.0, 2.0, 1.0] {
            v = level(&v, m);
        }
        x = v;
    }
    let out = dev.read(&x);
    (clock.elapsed().as_secs_f64(), out)
}

/// The exact state at time t: the two halves shrink to ±alpha e^(-kt/2), and their coherence fades as
/// exp(-2 alpha² (1 - e^(-kt))).
fn cat(d: usize, t: f64) -> Vec<C> {
    let ket = |a: f64| {
        let mut c = vec![(-a * a / 2.0).exp(); d];
        for n in 1..d {
            c[n] = c[n - 1] * a / (n as f64).sqrt();
        }
        c
    };
    let a = ALPHA * (-K * t / 2.0).exp();
    let (p, m) = (ket(a), ket(-a));
    let f = (-2.0 * ALPHA * ALPHA * (1.0 - (-K * t).exp())).exp();
    let norm = 2.0 + 2.0 * (-2.0 * ALPHA * ALPHA).exp();
    let rho = |i: usize, j: usize| (p[i] * p[j] + m[i] * m[j] + f * (p[i] * m[j] + m[i] * p[j])) / norm;
    (0..d * d).map(|q| C::new(rho(q / d, q % d), 0.0)).collect()
}

/// Trace distance: half the sum of |eigenvalues| of x - y. Its Hermitian part A + iB is taken as the real
/// [[A, -B], [B, A]], which has each eigenvalue twice.
fn distance(x: &[C], y: &[C], d: usize) -> f64 {
    let n = 2 * d;
    let mut m = vec![0.0; n * n];
    for i in 0..d {
        for j in 0..d {
            let z = (x[i * d + j] - y[i * d + j] + (x[j * d + i] - y[j * d + i]).conj()) / 2.0;
            m[i * n + j] = z.re;
            m[(i + d) * n + j + d] = z.re;
            m[i * n + j + d] = -z.im;
            m[(i + d) * n + j] = z.im;
        }
    }
    eig(m, n).iter().map(|e| e.abs()).sum::<f64>() / 4.0
}

/// Eigenvalues of a real symmetric matrix, by cyclic Jacobi rotations.
fn eig(mut a: Vec<f64>, n: usize) -> Vec<f64> {
    let total: f64 = a.iter().map(|x| x * x).sum();
    for _ in 0..50 {
        let off: f64 = (0..n * n).filter(|q| q / n != q % n).map(|q| a[q] * a[q]).sum();
        if off <= 1e-30 * total {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let (c, s) = (1.0 / (t * t + 1.0).sqrt(), t / (t * t + 1.0).sqrt());
                for k in 0..n {
                    let (x, y) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * x - s * y;
                    a[k * n + q] = s * x + c * y;
                }
                for k in 0..n {
                    let (x, y) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * x - s * y;
                    a[q * n + k] = s * x + c * y;
                }
            }
        }
    }
    (0..n).map(|i| a[i * n + i]).collect()
}
