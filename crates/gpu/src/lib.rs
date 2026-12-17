//! The same numbers as `qlay_core::Cpu` on a GPU: CUDA, else wgpu (Metal on a Mac, Vulkan elsewhere), from one
//! CubeCL source. A block lives on the card as (re, im) pairs, in 64-bit where the card has it and 32-bit where it does
//! not (Apple's GPUs).
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::std::tensor::TensorHandle;
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
use cubecl::{calculate_cube_count_elemwise, CubeElement};
use qlay_core::{Cpu, Dev, Loc, Prog, Term, C};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

/// A GPU that gave the CPU's numbers in its test.
pub enum Gpu {
    #[cfg(not(target_os = "macos"))]
    Cuda(ComputeClient<cubecl::cuda::CudaRuntime>),
    /// With the card's name.
    Wgpu(ComputeClient<WgpuRuntime>, String),
}

/// `f::<_, f64>` on a 64-bit card, else `f::<_, f32>`.
macro_rules! on {
    ($g:ident, $f:ident($($a:expr),*)) => {
        match $g {
            #[cfg(not(target_os = "macos"))]
            Gpu::Cuda(c) => $f::<_, f64>(c, $($a),*),
            Gpu::Wgpu(c, _) if $g.bits() == 64 => $f::<_, f64>(c, $($a),*),
            Gpu::Wgpu(c, _) => $f::<_, f32>(c, $($a),*),
        }
    };
}

/// `auto` takes the GPU for a block (batch x D x r) of at least this many numbers. On an M4 Max (32-bit) with the CPU
/// at 4 threads, Metal lost every job under it by 1.7 to 30 times (random runs of 8 and 10 qubits, noisy and swept
/// jobs, pure states of 16 and 18 qubits) but one, pure states of 19 qubits (1.25 times faster). Above it, it won pure
/// states (3 times at 20 qubits, 7 at 22) and random runs (1.25 times at 12 qubits). Right at it, `rho` of 10 noisy
/// qubits was even. A 64-bit card was not measured: the same line is a guess on the careful side. `examples/speed.rs`
/// times each method.
const SIZE: usize = 1 << 20;
/// 32 bits put the answer (steps + 30) x ROUND from `Cpu`'s, in trace distance, at most: in `examples/cat.rs` on an
/// M4 Max's GPU it was 1.1e-7 at 1 step, 1.3e-7 at 10, 3.6e-7 at 100, 1.4e-6 at 1000 and 8.3e-6 at 10000.
const ROUND: f64 = 4e-9;

/// Runs a job on the right device: the only place that chooses. `size` is batch x D x r. Gives the answer and the
/// device's name. `"cpu"` never takes the GPU. `"gpu"` takes it, or is `Err::Fail` when there is none or when it is
/// 32-bit and its rounding would pass half of `tol`. `"auto"` takes it for blocks from `SIZE` numbers up to what the
/// card holds, a 32-bit one only while its rounding stays under half of `tol`. Any other `dev` is `Err::Fail`. A GPU
/// that panics mid-run (a block too big for it, a read that does not come back in 30 s) hands the job to the CPU, is
/// noted once for `device()` and is not used again. `Err::Full` and `Err::Fail` from `gpu` are answers, and pass through.
pub fn run<T>(
    dev: &str,
    size: usize,
    steps: usize,
    tol: f64,
    gpu: impl Fn(&Gpu) -> Result<T, qlay_core::Err>,
    cpu: impl Fn() -> Result<T, qlay_core::Err>,
) -> Result<(T, String), qlay_core::Err> {
    use qlay_core::Err::Fail;
    let reach = 2.0 * (steps as f64 + 30.0) * ROUND;
    let card = match dev {
        "cpu" => None,
        "gpu" => match crate::gpu() {
            None => return Err(Fail(format!("device=\"gpu\", but there is none: {}", note()))),
            Some(g) if g.bits() == 32 && reach >= tol => {
                let name = g.name();
                return Err(Fail(format!(
                    "{name} is 32-bit: in {steps} steps it reaches tol={reach:.1e}, not {tol:e}"
                )));
            }
            g => g,
        },
        "auto" => crate::gpu().filter(|g| SIZE <= size && size <= on!(g, most()) && (g.bits() == 64 || reach < tol)),
        _ => return Err(Fail(format!("device={dev:?}: use \"auto\", \"cpu\" or \"gpu\""))),
    };
    if let Some(g) = card {
        match catch_unwind(AssertUnwindSafe(|| gpu(g))) {
            // a 32-bit card that "auto" took may find in the run that its rounding cannot reach tol: the CPU can
            Ok(Err(Fail(_))) if dev == "auto" && g.bits() == 32 => {}
            Ok(out) => return out.map(|t| (t, g.name())),
            Err(why) if !LOST.swap(true, Ordering::Relaxed) => {
                let why =
                    why.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| why.downcast_ref::<String>().cloned());
                say(&format!(
                    "{} failed in a run ({}), so the CPU ran it, and qlay stops using this GPU",
                    g.name(),
                    why.unwrap_or_default()
                ));
            }
            Err(_) => {}
        }
    }
    cpu().map(|t| (t, "CPU".into()))
}

/// Runs `f`, a job of `batch` entries and `size` numbers in all, in a pool of one thread when it is a small single run:
/// there every `par_iter` runs in place, and none hands work to another thread. On a busy M4 Max one thread won by
/// 2 to 5 times for `rho` of 4 to 128 levels, and was about even for random runs and pure states, all up to 1 << 14
/// numbers. Above, and in sweeps, 4 threads won by up to 2 times. Steady states and energies gained nothing.
// ponytail: one such pool, so small runs from several Python threads take turns; a pool for each if that hurts
pub fn solo<T: Send>(batch: usize, size: usize, f: impl FnOnce() -> T + Send) -> T {
    if batch > 1 || size > 1 << 14 {
        return f();
    }
    pool(1).install(f)
}

/// Runs `f`, in a forked process inside a pool of its own.
pub fn own<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    if forked() {
        pool(0).install(f)
    } else {
        f()
    }
}

/// This process's pool of `n` threads, or one a core for 0. A forked process has none of its parent's threads, and a
/// pool from there waits for ever. That one is left as it is: to drop it would signal threads that are gone.
fn pool(n: usize) -> &'static rayon::ThreadPool {
    static POOLS: Mutex<Vec<(u32, usize, &rayon::ThreadPool)>> = Mutex::new(vec![]);
    let (mut all, me) = (POOLS.lock().unwrap(), std::process::id());
    if let Some(p) = all.iter().find(|p| (p.0, p.1) == (me, n)) {
        return p.2;
    }
    let new = Box::leak(Box::new(rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap()));
    all.push((me, n, new));
    new
}

/// Whether this process was forked from one that had used qlay.
fn forked() -> bool {
    static FIRST: OnceLock<u32> = OnceLock::new();
    *FIRST.get_or_init(std::process::id) != std::process::id()
}

/// The GPU qlay uses: none when there is none, once it failed in a run, or in a forked process.
pub fn gpu() -> Option<&'static Gpu> {
    if forked() {
        return None;
    }
    GPU.get_or_init(find).as_ref().filter(|_| !LOST.load(Ordering::Relaxed))
}

/// Why there is no GPU, or why it is not the best one; empty when all is well.
pub fn note() -> String {
    if forked() {
        return "this process was forked from one that had used qlay, and a GPU does not outlive a fork: start workers \
                with multiprocessing.get_context(\"spawn\")"
            .into();
    }
    GPU.get_or_init(find);
    lock(&NOTE).clone()
}

impl Gpu {
    /// The card, as it names itself.
    pub fn name(&self) -> String {
        match self {
            #[cfg(not(target_os = "macos"))]
            Gpu::Cuda(_) => "CUDA device 0".into(),
            Gpu::Wgpu(_, name) => name.clone(),
        }
    }

    /// "cuda", "metal" or "vulkan"
    pub fn kind(&self) -> &'static str {
        match self {
            #[cfg(not(target_os = "macos"))]
            Gpu::Cuda(_) => "cuda",
            Gpu::Wgpu(..) if cfg!(target_os = "macos") => "metal",
            Gpu::Wgpu(..) => "vulkan",
        }
    }
}

static GPU: OnceLock<Option<Gpu>> = OnceLock::new();
/// Set once the GPU failed in a run.
static LOST: AtomicBool = AtomicBool::new(false);
static NOTE: Mutex<String> = Mutex::new(String::new());
static PANIC: Mutex<String> = Mutex::new(String::new());

fn lock(m: &Mutex<String>) -> std::sync::MutexGuard<'_, String> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn say(why: &str) {
    let mut note = lock(&NOTE);
    let sep = if note.is_empty() { "" } else { ". " };
    *note = format!("{note}{sep}{why}");
}

/// CUDA, else wgpu on the same card, a discrete card before an integrated one, never a software one. A runtime that
/// cannot start panics inside CubeCL: the message goes to the note, not the screen.
fn find() -> Option<Gpu> {
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|info| *lock(&PANIC) = info.to_string()));
    #[cfg(not(target_os = "macos"))]
    let cuda = cuda();
    #[cfg(target_os = "macos")]
    let cuda = None;
    let gpu = cuda.or_else(|| [WgpuDevice::DiscreteGpu(0), WgpuDevice::IntegratedGpu(0)].into_iter().find_map(wgpu));
    std::panic::set_hook(hook);
    if gpu.is_none() && lock(&NOTE).is_empty() {
        say("no GPU was found, so qlay runs on the CPU");
    }
    gpu
}

/// No driver is no GPU, and no note. A card that starts but fails its test, as one without NVRTC does, is said.
#[cfg(not(target_os = "macos"))]
fn cuda() -> Option<Gpu> {
    let c = catch_unwind(|| cubecl::cuda::CudaRuntime::client(&Default::default())).ok()?;
    let g = test(Gpu::Cuda(c));
    if g.is_none() {
        say("NVRTC comes with NVIDIA's CUDA toolkit, not the driver: install the toolkit to use CUDA");
    }
    g
}

fn wgpu(d: WgpuDevice) -> Option<Gpu> {
    let setup =
        catch_unwind(|| cubecl::wgpu::init_setup::<cubecl::wgpu::AutoGraphicsApi>(&d, Default::default())).ok()?;
    let name = setup.adapter.get_info().name;
    let c =
        catch_unwind(AssertUnwindSafe(|| WgpuRuntime::client(&cubecl::wgpu::init_device(setup, Default::default()))));
    test(Gpu::Wgpu(c.ok()?, name))
}

/// The card, if one small `apply` on it gives the CPU's numbers.
fn test(g: Gpu) -> Option<Gpu> {
    let p = Prog {
        dims: vec![5],
        cap: vec![5],
        batch: 1,
        loc: vec![Loc::Band { off: 1, vals: (1..6).map(|i| C::new((i as f64).sqrt(), 0.0)).collect() }],
        h: vec![Term { f: vec![(0, 0)], tape: vec![] }],
        ..Default::default()
    };
    let (x, c) = ((0..5).map(|i| C::new(i as f64, 1.0)).collect::<Vec<_>>(), [C::new(0.5, -1.0)]);
    let mut want = Cpu.zero(5);
    Cpu.apply(&p, &p.dims, &p.h, &c, false, 1, &x, &mut want);
    let got = catch_unwind(AssertUnwindSafe(|| {
        let mut y = g.zero(5);
        g.apply(&p, &p.dims, &p.h, &c, false, 1, &g.load(&x), &mut y);
        g.read(&y)
    }));
    match got {
        Ok(y) if y.iter().zip(&want).all(|(a, b)| (a - b).norm() < 1e-5) => return Some(g),
        Ok(_) => say(&format!("{} gave wrong numbers in its test, so qlay does not use it", g.name())),
        Err(_) => say(&format!(
            "{} failed its test ({}), so qlay does not use it",
            g.name(),
            lock(&PANIC).lines().last().unwrap_or("")
        )),
    }
    None
}

/// f32 or f64, on the card and in Rust.
trait Real: Float + CubeElement {}
impl<F: Float + CubeElement> Real for F {}

/// Terms made ready on the card for `k::walk`: the factors' numbers for T and for T†, the factor and term tables,
/// and how many terms there are.
pub struct Walk {
    m: [Block; 2],
    fac: (Handle, usize),
    term: (Handle, usize),
    terms: usize,
}

/// `n` complex numbers on the card. A clone is the same memory.
#[derive(Clone)]
pub struct Block {
    h: Handle,
    n: usize,
}

impl Dev for Gpu {
    type Buf = Block;

    fn bits(&self) -> u32 {
        match self {
            #[cfg(not(target_os = "macos"))]
            Gpu::Cuda(_) => 64,
            Gpu::Wgpu(c, _) if c.properties().supports_type(f64::cube_type()) => 64,
            Gpu::Wgpu(..) => 32,
        }
    }

    fn load(&self, x: &[C]) -> Block {
        on!(self, up(x))
    }

    fn read(&self, x: &Block) -> Vec<C> {
        on!(self, down(x))
    }

    fn zero(&self, n: usize) -> Block {
        on!(self, zero(n))
    }

    type Op = Walk;

    fn op(&self, p: &Prog, dims: &[usize], terms: &[Term]) -> Walk {
        on!(self, ready(p, dims, terms))
    }

    fn on(&self, o: &Walk, c: &[C], dag: bool, r: usize, x: &Block, y: &mut Block) {
        on!(self, apply(o, c, dag, r, x, y))
    }

    fn axpy(&self, a: &[C], x: &Block, y: &mut Block) {
        on!(self, axpy(a, x, y))
    }

    fn mul(&self, m: &Block, d: usize, r: usize, x: &Block, y: &mut Block) {
        on!(self, mul(m, d, r, x, y))
    }

    fn comb(&self, x: &Block, r: usize, w: &[C], k: usize) -> Block {
        on!(self, comb(x, r, w, k))
    }

    fn gram(&self, x: &Block, y: &Block, d: usize, r: usize) -> Vec<C> {
        on!(self, gram(x, y, d, r, false))
    }

    fn dots(&self, x: &Block, y: &Block, d: usize, r: usize) -> Vec<C> {
        on!(self, gram(x, y, d, r, true))
    }
}

/// The most complex numbers one block holds on the card. CubeCL allocates on a thread of its own and drops a failure
/// there, leaving a handle to nothing, so `new` and `up` check first.
fn most<R: Runtime, F: Real>(c: &ComputeClient<R>) -> usize {
    c.properties().memory.max_page_size as usize / (2 * size_of::<F>())
}

/// Room for `n` complex numbers, unset.
fn new<R: Runtime, F: Real>(c: &ComputeClient<R>, n: usize) -> Block {
    assert!(n <= most::<R, F>(c), "a block of {n} numbers is more than this GPU holds");
    Block { h: c.empty(2 * n * size_of::<F>()), n }
}

/// As a kernel's slice of floats.
fn arg<R: Runtime, F: Real>(b: &Block) -> ArrayArg<R> {
    TensorHandle::<R>::new_contiguous([2 * b.n], b.h.clone(), F::cube_type()).into_arg().into_array_arg()
}

/// One thread a complex number.
fn grid<R: Runtime>(c: &ComputeClient<R>, n: usize) -> (CubeCount, CubeDim) {
    let dim = CubeDim::new_1d(256);
    (calculate_cube_count_elemwise(c, n, dim), dim)
}

fn up<R: Runtime, F: Real>(c: &ComputeClient<R>, x: &[C]) -> Block {
    assert!(x.len() <= most::<R, F>(c), "a block of {} numbers is more than this GPU holds", x.len());
    let v: Vec<F> = x.iter().flat_map(|z| [z.re, z.im]).map(|x| F::from(x).unwrap()).collect();
    Block { h: c.create_from_slice(F::as_bytes(&v)), n: x.len() }
}

/// A read on this thread: CubeCL gives each thread a stream of its own, and a thread for each read kept a staging page
/// for each (2 GB after 125 reads of 16 MB). Some drivers never finish one (Mesa's on a UHD 630, in qliff): after 30 s
/// it panics, and `run` retires the card.
fn down<R: Runtime, F: Real>(c: &ComputeClient<R>, b: &Block) -> Vec<C> {
    let bytes = wait(c.read_async(vec![b.h.clone()])).expect("a GPU read failed").remove(0);
    F::from_bytes(&bytes)[..2 * b.n].chunks(2).map(|z| C::new(z[0].to_f64().unwrap(), z[1].to_f64().unwrap())).collect()
}

/// `f`, polled on this thread, or a panic after 30 s.
fn wait<T>(f: impl std::future::Future<Output = T>) -> T {
    struct Unpark(std::thread::Thread);
    impl std::task::Wake for Unpark {
        fn wake(self: std::sync::Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = std::task::Waker::from(std::sync::Arc::new(Unpark(std::thread::current())));
    let (mut f, end) = (std::pin::pin!(f), std::time::Instant::now() + Duration::from_secs(30));
    loop {
        if let std::task::Poll::Ready(out) = f.as_mut().poll(&mut std::task::Context::from_waker(&waker)) {
            return out;
        }
        let left = end.saturating_duration_since(std::time::Instant::now());
        assert!(!left.is_zero(), "a GPU read did not come back in 30 s");
        std::thread::park_timeout(left);
    }
}

fn zero<R: Runtime, F: Real>(c: &ComputeClient<R>, n: usize) -> Block {
    let y = new::<R, F>(c, n);
    let (cc, cd) = grid(c, 2 * n);
    k::fill::launch::<F, R>(c, cc, cd, arg::<R, F>(&y));
    y
}

/// The tables of `k::walk`, uploaded once.
fn ready<R: Runtime, F: Real>(c: &ComputeClient<R>, p: &Prog, dims: &[usize], terms: &[Term]) -> Walk {
    let (mut m, mut fac, mut term) = ([vec![C::default()], vec![C::default()]], vec![0u32; 6], vec![]);
    for t in terms {
        let (first, mut rows) = (fac.len() as u32 / 6, 1);
        for &(part, loc) in &t.f {
            let (d, at) = (dims[part], m[0].len() as u32);
            let right = dims[part + 1..].iter().product::<usize>() as u32;
            match &p.loc[loc] {
                // The mirror of a band is a band the other way: (O† v)[i] = conj(vals[i - off]) v[i - off].
                Loc::Band { off, vals } => {
                    let s = |off: isize| (off + d as isize).clamp(0, 2 * d as isize) as u32;
                    for i in 0..d as isize {
                        m[0].push(vals.get(i as usize).copied().unwrap_or_default());
                        m[1].push(vals.get((i - off) as usize).map_or(C::default(), |z| z.conj()));
                    }
                    fac.extend([right, d as u32, 1, s(*off), s(-off), at]);
                }
                Loc::Full { d: w, vals } => {
                    m[0].extend((0..d * d).map(|q| vals[q / d * w + q % d]));
                    m[1].extend((0..d * d).map(|q| vals[q % d * w + q / d].conj()));
                    fac.extend([right, d as u32, 0, 0, 0, at]);
                    rows *= d as u32;
                }
            }
        }
        term.extend([first, fac.len() as u32 / 6, rows]);
    }
    let ints = |v: &[u32]| (c.create_from_slice(u32::as_bytes(v)), v.len());
    let (fac, term) = (ints(&fac), ints(if term.is_empty() { &[0, 0, 0] } else { &term }));
    Walk { m: m.map(|m| up::<R, F>(c, &m)), fac, term, terms: terms.len() }
}

/// `y += sum_t k[t, b] T_t x`, every term in one pass.
fn apply<R: Runtime, F: Real>(c: &ComputeClient<R>, o: &Walk, k: &[C], dag: bool, r: usize, x: &Block, y: &Block) {
    if o.terms == 0 {
        return;
    }
    let a = up::<R, F>(c, &k.iter().map(|&z| if dag { z.conj() } else { z }).collect::<Vec<_>>());
    let ints = |(h, n): &(Handle, usize)| {
        TensorHandle::<R>::new_contiguous([*n], h.clone(), u32::cube_type()).into_arg().into_array_arg()
    };
    let ((cc, cd), per) = (grid(c, x.n), x.n / (k.len() / o.terms));
    let (xv, m, av, yv) = (arg::<R, F>(x), arg::<R, F>(&o.m[dag as usize]), arg::<R, F>(&a), arg::<R, F>(y));
    k::walk::launch::<F, R>(c, cc, cd, xv, m, av, ints(&o.fac), ints(&o.term), yv, per as u32, r as u32, dag as u32);
}

fn axpy<R: Runtime, F: Real>(c: &ComputeClient<R>, a: &[C], x: &Block, y: &Block) {
    let (cc, cd) = grid(c, x.n);
    let (av, xv, yv) = (arg::<R, F>(&up::<R, F>(c, a)), arg::<R, F>(x), arg::<R, F>(y));
    k::axpy::launch::<F, R>(c, cc, cd, av, xv, yv, (x.n / a.len()) as u32);
}

fn mul<R: Runtime, F: Real>(c: &ComputeClient<R>, m: &Block, d: usize, r: usize, x: &Block, y: &Block) {
    let (cc, cd) = grid(c, x.n);
    k::mul::launch::<F, R>(c, cc, cd, arg::<R, F>(m), arg::<R, F>(x), arg::<R, F>(y), d as u32, r as u32);
}

fn comb<R: Runtime, F: Real>(c: &ComputeClient<R>, x: &Block, r: usize, w: &[C], k: usize) -> Block {
    let batch = w.len() / (r * k);
    let d = x.n / (batch * r);
    let y = new::<R, F>(c, batch * d * k);
    let (cc, cd) = grid(c, y.n);
    k::comb::launch::<F, R>(
        c,
        cc,
        cd,
        arg::<R, F>(x),
        arg::<R, F>(&up::<R, F>(c, w)),
        arg::<R, F>(&y),
        d as u32,
        r as u32,
        k as u32,
    );
    y
}

/// `x† y`, (batch, r, r), or only its diagonal, (batch, r): each entry in `parts` partial sums over strided rows,
/// so that about `1 << 14` threads share the work, added up here in 64 bits.
fn gram<R: Runtime, F: Real>(c: &ComputeClient<R>, x: &Block, y: &Block, d: usize, r: usize, diag: bool) -> Vec<C> {
    let e = x.n / d * if diag { 1 } else { r };
    let parts = ((1 << 14) / e).clamp(1, d);
    let g = new::<R, F>(c, e * parts);
    let (cc, cd) = grid(c, g.n);
    k::gram::launch::<F, R>(
        c,
        cc,
        cd,
        arg::<R, F>(x),
        arg::<R, F>(y),
        arg::<R, F>(&g),
        d as u32,
        r as u32,
        diag as u32,
        parts as u32,
    );
    down::<R, F>(c, &g).chunks(parts).map(|s| s.iter().sum()).collect()
}

/// The kernels: one thread for each complex number written, stored as (re, im).
mod k {
    use cubecl::prelude::*;

    #[cube(launch)]
    pub fn fill<F: Float>(y: &mut Array<F>) {
        if ABSOLUTE_POS < y.len() {
            y[ABSOLUTE_POS] = F::new(0.0);
        }
    }

    /// `y += sum_t c[t, b] T_t x`, `per` numbers to a batch entry, `r` columns. Each T is a product of factors on
    /// different parts, a band (one number a row, at shift `s - d`) or a full (d, d) matrix. `fac` holds six numbers a
    /// factor: the size of the parts after it, d, 1 for a band, its shift for T and for T†, and where its numbers start
    /// in `m`. `term` holds three a term: its first factor, the one after its last, and how many products a row sums.
    #[cube(launch)]
    pub fn walk<F: Float>(
        x: &Array<F>,
        m: &Array<F>,
        c: &Array<F>,
        fac: &Array<u32>,
        term: &Array<u32>,
        y: &mut Array<F>,
        per: u32,
        r: u32,
        dag: u32,
    ) {
        let p = ABSOLUTE_POS;
        if p * 2 < y.len() {
            let nt = term.len() / 3;
            let b = p / per as usize;
            let batch = c.len() / (2 * nt);
            let mut yr = y[2 * p];
            let mut yi = y[2 * p + 1];
            for t in 0..nt {
                let mut sr = F::new(0.0);
                let mut si = F::new(0.0);
                for q in 0..term[3 * t + 2] as usize {
                    let mut wr = F::new(1.0);
                    let mut wi = F::new(0.0);
                    let mut at = p;
                    let mut rest = q;
                    let mut ok = true;
                    for f in term[3 * t] as usize..term[3 * t + 1] as usize {
                        let right = fac[6 * f] as usize * r as usize;
                        let d = fac[6 * f + 1] as usize;
                        let i = (p / right) % d;
                        let mut j = rest % d;
                        let mut e = fac[6 * f + 5] as usize + i * d + j;
                        if fac[6 * f + 2] == 1 {
                            let k = i + fac[6 * f + 3 + dag as usize] as usize;
                            ok = ok && k >= d && k < 2 * d;
                            j = select(ok, k - d, i);
                            e = fac[6 * f + 5] as usize + i;
                        } else {
                            rest /= d;
                        }
                        let (mr, mi) = (m[2 * e], m[2 * e + 1]);
                        let nr = wr * mr - wi * mi;
                        wi = wr * mi + wi * mr;
                        wr = nr;
                        at = at - i * right + j * right;
                    }
                    if ok {
                        sr += wr * x[2 * at] - wi * x[2 * at + 1];
                        si += wr * x[2 * at + 1] + wi * x[2 * at];
                    }
                }
                let a = (t * batch + b) * 2;
                yr += c[a] * sr - c[a + 1] * si;
                yi += c[a] * si + c[a + 1] * sr;
            }
            y[2 * p] = yr;
            y[2 * p + 1] = yi;
        }
    }

    /// `y += a[b] x`, `per` numbers to a batch entry.
    #[cube(launch)]
    pub fn axpy<F: Float>(a: &Array<F>, x: &Array<F>, y: &mut Array<F>, per: u32) {
        let p = ABSOLUTE_POS;
        if p * 2 < y.len() {
            let b = p / per as usize * 2;
            let xr = x[2 * p];
            let xi = x[2 * p + 1];
            y[2 * p] = y[2 * p] + a[b] * xr - a[b + 1] * xi;
            y[2 * p + 1] = y[2 * p + 1] + a[b] * xi + a[b + 1] * xr;
        }
    }

    /// `y = m x`, m (batch, d, d), x and y (batch, d, r).
    #[cube(launch)]
    pub fn mul<F: Float>(m: &Array<F>, x: &Array<F>, y: &mut Array<F>, d: u32, r: u32) {
        let p = ABSOLUTE_POS;
        if p * 2 < y.len() {
            let dd = d as usize;
            let rr = r as usize;
            let b = p / (dd * rr);
            let i = (p / rr) % dd;
            let k = p % rr;
            let mut re = F::new(0.0);
            let mut im = F::new(0.0);
            for j in 0..dd {
                let a = ((b * dd + i) * dd + j) * 2;
                let c = ((b * dd + j) * rr + k) * 2;
                re += m[a] * x[c] - m[a + 1] * x[c + 1];
                im += m[a] * x[c + 1] + m[a + 1] * x[c];
            }
            y[2 * p] = re;
            y[2 * p + 1] = im;
        }
    }

    /// `y = x w`, x (batch, d, r), w (batch, r, k), y (batch, d, k).
    #[cube(launch)]
    pub fn comb<F: Float>(x: &Array<F>, w: &Array<F>, y: &mut Array<F>, d: u32, r: u32, k: u32) {
        let p = ABSOLUTE_POS;
        if p * 2 < y.len() {
            let rr = r as usize;
            let kk = k as usize;
            let row = p / kk;
            let j = p % kk;
            let b = row / d as usize;
            let mut re = F::new(0.0);
            let mut im = F::new(0.0);
            for l in 0..rr {
                let a = (row * rr + l) * 2;
                let c = ((b * rr + l) * kk + j) * 2;
                re += x[a] * w[c] - x[a + 1] * w[c + 1];
                im += x[a] * w[c + 1] + x[a + 1] * w[c];
            }
            y[2 * p] = re;
            y[2 * p + 1] = im;
        }
    }

    /// Partial sums of `g = x† y`, (batch, r, r), or with `diag` its diagonal, (batch, r), `parts` for each entry, part
    /// `q` over the rows `q, q + parts, ...`. x and y are (batch, d, r).
    #[cube(launch)]
    pub fn gram<F: Float>(x: &Array<F>, y: &Array<F>, g: &mut Array<F>, d: u32, r: u32, diag: u32, parts: u32) {
        let p = ABSOLUTE_POS;
        if p * 2 < g.len() {
            let dd = d as usize;
            let rr = r as usize;
            let pp = parts as usize;
            let e = p / pp;
            let mut b = e / (rr * rr);
            let mut i = (e / rr) % rr;
            let mut j = e % rr;
            if diag == 1 {
                b = e / rr;
                i = e % rr;
                j = i;
            }
            let mut re = F::new(0.0);
            let mut im = F::new(0.0);
            for s in 0..dd / pp + 1 {
                let k = p % pp + s * pp;
                if k < dd {
                    let u = ((b * dd + k) * rr + i) * 2;
                    let v = ((b * dd + k) * rr + j) * 2;
                    re += x[u] * y[v] + x[u + 1] * y[v + 1];
                    im += x[u] * y[v + 1] - x[u + 1] * y[v];
                }
            }
            g[2 * p] = re;
            g[2 * p + 1] = im;
        }
    }
}
