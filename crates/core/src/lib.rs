//! What every engine shares: the program Python hands over, and the place where numbers live. See docs/contract.md.
mod cpu;
mod prog;

pub use cpu::Cpu;
pub use prog::{Loc, Prog, Term, MOST};

pub type C = num_complex::Complex64;

#[derive(Debug)]
pub enum Err {
    /// A part hit its largest size at time `t`.
    Full {
        part: usize,
        t: f64,
    },
    Fail(String),
}

/// What a run gives back. `dims`, `r` and `v` are by batch entry, then by kept time.
#[derive(Debug, Default)]
pub struct Out {
    pub dims: Vec<Vec<Vec<usize>>>,
    pub r: Vec<Vec<usize>>,
    pub v: Vec<Vec<Vec<C>>>,
    /// (batch, time, track)
    pub mean: Vec<C>,
    pub sem: Vec<f64>,
    pub err: Vec<f64>,
    pub steps: usize,
}

pub struct Job<'a> {
    pub p: &'a Prog,
    /// (D, r0), or (batch, D, r0), at `p.dims`
    pub v0: &'a [C],
    pub r0: usize,
    pub t: &'a [f64],
    pub tol: f64,
    pub keep: bool,
}

/// Where numbers live and get combined: the CPU (here) or a GPU (crates/gpu). A block is (batch, D, r).
#[allow(clippy::too_many_arguments)]
pub trait Dev: Sync {
    /// A handle: never assume a clone is a copy.
    type Buf;
    /// 32 or 64
    fn bits(&self) -> u32;
    fn load(&self, x: &[C]) -> Self::Buf;
    fn read(&self, x: &Self::Buf) -> Vec<C>;
    fn zero(&self, n: usize) -> Self::Buf;
    /// `y += sum_k c[k, b] T_k x`, or with each `c` and `T` mirrored when `dag`: `op`, then `on`.
    fn apply(
        &self,
        p: &Prog,
        dims: &[usize],
        terms: &[Term],
        c: &[C],
        dag: bool,
        r: usize,
        x: &Self::Buf,
        y: &mut Self::Buf,
    ) {
        self.on(&self.op(p, dims, terms), c, dag, r, x, y)
    }
    /// Terms made ready once. The CPU merges them into one sparse matrix.
    type Op: Sync;
    fn op(&self, p: &Prog, dims: &[usize], terms: &[Term]) -> Self::Op;
    /// As `apply`, for the terms of `o`.
    fn on(&self, o: &Self::Op, c: &[C], dag: bool, r: usize, x: &Self::Buf, y: &mut Self::Buf);
    /// How many columns a block of `d` rows should hold at most to be quick: the CPU keeps a block in its cache and
    /// works on several side by side. A GPU takes them all.
    fn cols(&self, _d: usize) -> usize {
        usize::MAX
    }
    /// `y += a[b] x`
    fn axpy(&self, a: &[C], x: &Self::Buf, y: &mut Self::Buf);
    /// `y += sum_j w_j k_j`, without those where `w_j` is 0.
    fn sum(&self, w: &[f64], k: &[Self::Buf], y: &mut Self::Buf) {
        w.iter().zip(k).filter(|(w, _)| **w != 0.0).for_each(|(w, k)| self.axpy(&[C::from(*w)], k, y));
    }
    /// `y = m x` with `m` (batch, D, D)
    fn mul(&self, m: &Self::Buf, d: usize, r: usize, x: &Self::Buf, y: &mut Self::Buf);
    /// `x w` with `w` (batch, r, k)
    fn comb(&self, x: &Self::Buf, r: usize, w: &[C], k: usize) -> Self::Buf;
    /// `x† y`, (batch, r, r)
    fn gram(&self, x: &Self::Buf, y: &Self::Buf, d: usize, r: usize) -> Vec<C>;
    /// `x† y` column by column, (batch, r)
    fn dots(&self, x: &Self::Buf, y: &Self::Buf, d: usize, r: usize) -> Vec<C>;
}

/// The shortest step sure to move a 64-bit time from `t`.
pub fn tick(t: f64) -> f64 {
    f64::EPSILON * t.abs()
}

/// Fails when a step of `h` from `t` is under a `tick` and does not reach `end`: time may stand still, for ever.
pub fn passes(t: f64, h: f64, end: f64) -> Result<(), Err> {
    if h >= tick(t).min(end - t) {
        return Ok(());
    }
    Err(Err::Fail(format!(
        "near time {t:.3e} H or the noise changes faster than 64-bit times can follow, in steps of {h:.0e}: a pulse there is too narrow, or a number too large"
    )))
}

static STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The stop button: `stop(true)` asks every running engine, on every thread, to give up at its next step.
/// `stop(false)` lets them run again.
pub fn stop(on: bool) {
    STOP.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Each engine asks this once a step: `Err::Fail("stopped")` while the stop button is down.
pub fn go() -> Result<(), Err> {
    match STOP.load(std::sync::atomic::Ordering::Relaxed) {
        true => Err(Err::Fail("stopped".into())),
        false => Ok(()),
    }
}
