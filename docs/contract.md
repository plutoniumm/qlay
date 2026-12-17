# qlay contract

What every agent builds against. The design says what and why; this says exactly how the pieces meet.
Only the lead edits this file. If it is wrong or missing something, stop and report `NEEDS_CONTEXT` with the line you want.

## 1. Physics

- `hbar = 1`. `d rho/dt = -i[H, rho] + sum_L (L rho L† - {L†L, rho}/2)`. Each `L` already holds the square root of its rate.
- **A state is always `V`, shape `(D, r)`, with `rho = V V†`.** A pure state has `r = 1`. There is no second format.
- `D` is the product of the part sizes. The first part varies slowest: `np.kron(first, second)`.
- Index 0 is the ground state. For a spin, index 0 is `m = +j`. A transmon is in its energy basis.
- An operator cut to size `d` is the top-left block of the true operator. Multiply first with room to spare, then cut.
- `L†L` is made from the cut `L`, never cut on its own. So total chance stays exactly 1 at any size.
- Wigner and Husimi pictures add up to 1 over `dx dp`. The empty mode is `1/pi` in the middle. Rows are `p`, columns are `x`.
- Total chance: `sum |V|^2 = 1`. Error means trace distance: half the sum of `|eigenvalues|` of the difference.

| Part | Operators |
| --- | --- |
| `mode` | `a`, `n = a†a`, `x = (a + a†)/sqrt(2)`, `p = -i(a - a†)/sqrt(2)` |
| `qubit` | `a = \|0><1\|`, `n = \|1><1\|`, `x y z` Pauli with `z = 1 - 2n` |
| `qudit(d)` | `a` and `n` as for a mode, cut at `d` |
| `spin(j)` | `jx jy jz jp jm` |
| `fermion` | `a`, `n`; a `1 - 2n` factor on every earlier fermion |
| `transmon(EJ, EC, ng=0, dim=10)` | `H = 4 EC (charge - ng)^2 - EJ cos(phase)` less its lowest energy, `charge`, `a` and `n` by level |

| Noise | Operators it makes |
| --- | --- |
| `loss(k, thermal=0)` | `sqrt(k(1+thermal)) a`, and `sqrt(k thermal) a†` when thermal > 0 |
| `gain(k)` | `sqrt(k) a†` |
| `dephase(k)` | `sqrt(2k) n`, so neighbouring levels lose coherence as `exp(-k t)` |
| `noise(T1, T2)` | `loss(1/T1)` and `dephase(1/T2 - 1/(2 T1))` |
| `q.jump(op, k)` | `sqrt(k) op` |

## 2. Names

- Standard symbols or single plain words. Two words only when there is no other way, joined with `_`.
- Public names on `q`: `mode qubit qudit spin fermion transmon` · `op state jump` · `cx cz swap exp` · `t sin cos gauss step data sweep` · `run steady eig propagator` · `load status from_qutip` · `GHz MHz kHz ns us ms mK` · `PhysicsError`.
- Every part takes `name=`, and `mode` takes `dim=`. On a qubit, `thermal(nth)` is where `loss(k, thermal=nth)` settles.
- On a part: its operators, `ket(k) thermal(nth)` or `thermal(T=, w=)`, `coherent(alpha)` (mode), `h s t rx ry rz` (qubit), `D(alpha) S(r)` (mode), and its noise.
- On an operator: `dag matrix`. On a state: `mean var part measure wigner husimi rho plot`. On a result: those without `rho`, plus `t last states sem err dims device method save movie axes`.
- The owner leaves names to the lead: any primitive a normal user needs may be added, if it follows the first rule here and is written down here first.
- `q.run(H, t, start=None, noise=None, tol=1e-4, shots=500, seed=0, method="auto", dim=None, track=None, device="auto", check=True)`. `detect` joins in step 2.
- `method`: `"auto"`, `"exact"` (the `flow` engine) or `"jump"` (random runs).
- Separate imports: `plot info channel bath floquet optics spins control`, each a file of its own. Their names are in section 8.

## 3. Python files

One owner per file. `*` is the one symbol for "combine": operator times operator, gate times state, state times state on other parts.

```python
# units.py
class Qty: val; dim             # powers of (second, kelvin), so a rate is (-1, 0); + - * / **. val may be an array
                                # no units left gives a plain float or array. Prints in the nearest unit: "6.06 GHz"
                                # e[1] - e[0] works. NumPy and matplotlib get a PhysicsError: "divide by a unit, as in r.t / q.us"
GHz MHz kHz ns us ms mK         # GHz = Qty(2 pi 1e9, (-1, 0))
def split(x) -> (val, dim)      # a plain number gives (x, (0, 0))

# fn.py: a number that may change with time or be swept
class Fn: op; args; dim         # a tree: num t sweep data + * / ** sin cos exp conj
class Sweep: vals; name; axis   # an Fn leaf. A plain list becomes an unnamed Sweep
    like(vals) -> Sweep         # other values on the same axis, such as the levels of a swept transmon
t has no unit yet (dim None): check.units works it out again once the run's time is known
t; sin(x); cos(x); gauss(t0, s); data(times, vals); sweep(vals, name=None)
step(t0)                        # 0 before t0, 1 after. A square pulse: step(1*us) - step(3*us)
def fn(x) -> Fn                 # number, list, array, Qty or Fn
def sweeps(*fns) -> list        # distinct axes in order; two plain lists raise PhysicsError
def tape(f, sweeps, num, data) -> list[(int, int)]    # section 4; appends to num and data
def at(f, t, sweeps) -> array   # its value for each batch entry, for checks and tests

# op.py
class Part: name; dim; kind     # dim None = auto size. Named parts are equal by (kind, name, dim); others by a random id that survives pickling
class Prim(parts, name, mat, size=None): dag() -> Prim     # mat(dims) -> array obeys the cut rule. size: its own, for q.op
class Term: c: Fn; f: tuple[Prim]      # a number times a product, left to right
class Op(terms): parts; .dag; + - * / **; __array_ufunc__ = None; matrix(dim=None) -> array, parts in the order of .parts; repr shows the terms
def op(matrix, *parts) -> Op
def jump(o, k) -> list[Op]      # k may change with time. Each Op keeps it as .rate, for check.rate
def exp(x)                      # an Op gives a gate (an Op with one Prim); anything else goes to fn.exp

# low.py
def mat(o, parts, dims, t=None) -> array        # dense (D, D), or (batch, D, D) when swept. Needs t if o changes with time
def prog(H, jumps, track, parts, dims, cap, sweeps, times=()) -> dict     # section 4. times: the run's, so that only marks inside it are sent

# parts.py: mode qubit qudit spin fermion transmon, their states, gates and noise
# gates.py: cx cz swap

# state.py
class State: parts; dims; v; axis=None     # v: complex128 (D, r), or (len, D, r) with axis a Sweep when a list went in
    + - (same parts, rescaled to total chance 1); * (joins); .dims padded with zeros to match
    _to(parts, dims) -> array   # v with its parts in this order. The only place that reorders: it keeps the fermion signs
    mean(o) var(o) part(*parts) measure(ops=None, shots=1000, seed=0) wigner(part, x, p) husimi(part, x, p) plot()
    rho -> array                # the density matrix, (D, D) or (len, D, D). A mixture: q.state(0.3*a.rho + 0.7*b.rho, A)
def state(array, *parts) -> State       # a vector or a density matrix, checked, not rescaled

# check.py: PhysicsError(ValueError). Every message says what is wrong, what was given and what to do
herm(H, t=None) · total(v) · rho(array, tol) · rate(k, name, t=None) · temp(x, part) · times(T1, T2) · spin(j)
finite(x, name) · units(H, t, noise) · known(parts, H, start) · size(part, dim, need) · out(v, tol)

# run.py
run(...) -> Result
steady(H, noise, tol=1e-4, dim=None) -> State          # a list of them, by swept value, when something is swept
eig(H, k=10, states=False, dim=None) -> array          # energies, lowest first, a Qty when H has a unit; with states=True also a list of State
propagator(H, t) -> Op                                 # a gate, worked out at the size each state asks for
status() -> dict; from_qutip(obj, *parts) -> State or Op

# result.py
class Result: t; last; axes; err; dims; device; method     # t is a Qty when it went in with a unit, and so is each array in axes. repr shows the largest random error
    mean(o) var(o) -> array     # swept axes first, time last. Real when o is its own mirror
    part measure wigner husimi plot    # of the last state
    states -> list[State]; sem(o) -> array     # the state at each time of one run; one standard error of mean(o) in random runs, else 0
    r[i] -> Result              # one swept value.  gate * r: the gate on every state
    save(path); movie(part=None)
load(path) -> Result

# plot.py: each returns a matplotlib Figure. part may be left out when only one fits
wigner(state, part=None, x=None, p=None); husimi (the same); bloch(state, part=None); bars(state, part=None)
levels(H_or_energies); lines(result, *ops); plot(result, *ops)     # plot is what r.plot() calls: lines, and wigner for one mode

# _abi.py: pack(array, dtype=None) -> bytes, unpack(bytes, dtype, shape)
```

- A state holds one swept list at most. `c.coherent([0, 1, 4])` and `A.rx([0.1, 0.2]) * psi` give a state with `axis`; `mean` then has that axis first. Two different lists in one state is an error that says to sweep one of them in `H` instead.
- `exp`, `D` and `S` take no lists and nothing that changes with time: they say so. `rx ry rz` do take a list, as `cos` and `sin` of the angle.
- `wigner(part, x, p)` gives the numbers, (len p, len x), on `linspace(-6, 6, 121)` unless told otherwise. `plot` draws them.
- `measure()` with no ops reads every part's level and returns `{"01": count}`. With ops, it measures them one after another and returns `{(1, -1): count}`.
- A part in `start` or `noise` must be in `H` or `start`; one that only the noise has is fine when `H` and `start` have none of its kind. Order: `H` first, then `start`. Missing starts are `ket(0)`.
- `noise` takes one piece or a list of pieces, nested lists allowed. A piece is an `op.Noise`, a list of `Op` that can be added (`sum` too) and scaled by a rate.
- `run` lowers with a cap of 64 for auto-sized modes. On `Full` it doubles the cap and starts again, up to the memory limit.

## 4. Python to Rust

Everything numeric crosses as little-endian `bytes`: `c128` for complex, `f64` for real. Rust releases the GIL.

```python
prog = {
  "dims":  [int],      # sizes at the start, one per part
  "cap":   [int],      # the most each may grow to. A fixed part has cap == dims
  "batch": int,        # runs in the sweep, 1 without one
  "loc":   [(off, d, bytes)],   # one-part operators at size d = cap
  "h":     [term], "l": [[term]], "track": [[term]],     # H, each L, each tracked operator
  "num":   bytes,      # f64 (count, batch)
  "norm":  bool,       # False only with check=False: total chance is left to fall (an H with loss built in), else it is kept at 1
  "marks": bytes,      # f64, rising: times where something in the formula starts, peaks, ends or has a kink. No step may cross one
  "data":  [(bytes, bytes)],    # f64 times (m), c128 (m-1, 4): c0 + c1 u + c2 u^2 + c3 u^3 with u = t - times[i], flat outside
}
term = ([(part, loc)], [(code, arg)])     # at most one factor per part, and its tape
```

- For `jump`, `err` is only the error of the time steps. The random error is in `sem`.
- `loc` with `off` an int is one diagonal: `(O v)[i] = vals[i] v[i + off]`, `d` values, zero where it runs out. So `a` is `off = 1`, `vals[i] = sqrt(i + 1)`. With `off = None` it is a full `(d, d)` matrix.
- An operator over two parts is split by SVD into a sum of terms.
- `scripts/fake.py` is this section as running code, and `tests/test_core.py` checks any core against it and QuTiP.
- A tape is postfix on a complex stack: `0 num[arg]`, `1 t`, `2 +`, `3 *`, `4 /`, `5 **`, `6 sin`, `7 cos`, `8 exp`, `9 conj`, `10 data[arg]` at the popped time, `11 i`.

```python
# qlay._core ; dev is "auto", "cpu" or "gpu"
flow(prog, v0, r0, t, tol, keep, dev) -> dict      # v0 is (D, r0) at dims, or (batch, D, r0). It starts at t[0]
jump(prog, v0, r0, t, tol, shots, seed, dev) -> dict
    # dims [batch][time][part], r [batch][time], v [batch][time] bytes (D, r) (only the last time unless keep),
    # mean c128 (batch, time, track), sem f64 the same shape (zeros from flow), err f64 (batch,), steps int, dev str
steady(prog, tol, dev) -> dict                     # dims r v err steps dev, without the time axis. Nothing may change with time: Python refuses it first
eig(prog, k, tol) -> dict                          # e f64 (batch, k) from the lowest up, v c128 (batch, D, k) at cap
wigner(v, d, r, x, p, dev) -> bytes                # f64 (len p, len x)
husimi(v, d, r, x, p, dev) -> bytes
device() -> dict                                   # name, kind ("cuda" "metal" "vulkan" ""), bits, note
class Full(Exception)      # args (part index, time): a part hit its cap
class Fail(Exception)      # args (message,)
```

## 5. Rust

Crates: `core` (no Python, no GPU), `gpu`, `flow`, `jump`, `solve`, `wigner`, `py`. Engines never depend on each other. Each binding is one file, `crates/py/src/<function>.rs`.
Dependencies: `num-complex`, `rayon`, `faer` (core, flow, solve), `cubecl` (gpu only), `pyo3` (py only). No `unsafe`.

```rust
// core
pub type C = num_complex::Complex64;
pub enum Loc { Band { off: isize, vals: Vec<C> }, Full { d: usize, vals: Vec<C> } }
pub struct Term { pub f: Vec<(usize, usize)>, pub tape: Vec<(u8, u32)> }
pub struct Prog { pub dims: Vec<usize>, pub cap: Vec<usize>, pub batch: usize, pub loc: Vec<Loc>,
                  pub h: Vec<Term>, pub l: Vec<Vec<Term>>, pub track: Vec<Vec<Term>>,
                  pub marks: Vec<f64>, pub num: Vec<f64>, pub data: Vec<(Vec<f64>, Vec<[C; 4]>)> }
impl Prog { pub fn coef(&self, terms: &[Term], t: f64) -> Vec<C>;         // (terms, batch)
            pub fn clear(&self, t: f64, h: f64, tol: f64) -> f64 }        // h, halved until a step can see every number move. Asked before every step
pub enum Err { Full { part: usize, t: f64 }, Fail(String) }
pub struct Out { pub dims: Vec<Vec<Vec<usize>>>, pub r: Vec<Vec<usize>>, pub v: Vec<Vec<Vec<C>>>,
                 pub mean: Vec<C>, pub sem: Vec<f64>, pub err: Vec<f64>, pub steps: usize }

/// Where numbers live and get combined: the CPU (core) or a GPU (gpu). A block is (batch, D, r).
pub trait Dev: Sync {
    type Buf;                                                             // a handle: never assume a clone is a copy
    fn bits(&self) -> u32;                                                // 32 or 64
    fn load(&self, x: &[C]) -> Self::Buf;
    fn read(&self, x: &Self::Buf) -> Vec<C>;
    fn zero(&self, n: usize) -> Self::Buf;
    fn apply(&self, p: &Prog, dims: &[usize], terms: &[Term], c: &[C], dag: bool, r: usize, x: &Self::Buf, y: &mut Self::Buf);
                                                                          // y += sum_k c[k,b] T_k x, or its mirror
    type Op: Sync;                                                        // terms made ready once. The CPU merges them into one sparse matrix
    fn op(&self, p: &Prog, dims: &[usize], terms: &[Term]) -> Self::Op;
    fn on(&self, o: &Self::Op, c: &[C], dag: bool, r: usize, x: &Self::Buf, y: &mut Self::Buf);   // as apply. apply is op, then on
    fn cols(&self, d: usize) -> usize;                                    // how many columns of height d to step together (all, or what fits the cache)
    fn axpy(&self, a: &[C], x: &Self::Buf, y: &mut Self::Buf);            // a per batch entry
    fn mul(&self, m: &Self::Buf, d: usize, r: usize, x: &Self::Buf, y: &mut Self::Buf);     // y = m x, m (batch, D, D)
    fn comb(&self, x: &Self::Buf, r: usize, w: &[C], k: usize) -> Self::Buf;                // x w, w (batch, r, k)
    fn gram(&self, x: &Self::Buf, y: &Self::Buf, d: usize, r: usize) -> Vec<C>;             // x† y, (batch, r, r)
    fn dots(&self, x: &Self::Buf, y: &Self::Buf, d: usize, r: usize) -> Vec<C>;             // column by column, (batch, r)
}
pub struct Cpu;                                                           // 64-bit, rayon

pub struct Job<'a> { pub p: &'a Prog, pub v0: &'a [C], pub r0: usize, pub t: &'a [f64], pub tol: f64, pub keep: bool }
pub fn flow<D: Dev>(d: &D, job: &Job) -> Result<Out, Err>;
pub fn jump<D: Dev>(d: &D, job: &Job, shots: usize, seed: u64) -> Result<Out, Err>;
pub fn steady<D: Dev>(d: &D, p: &Prog, tol: f64) -> Result<Out, Err>;
pub fn eig(p: &Prog, k: usize, tol: f64) -> Result<(Vec<f64>, Vec<C>), Err>;
pub fn wigner(v: &[C], d: usize, r: usize, x: &[f64], p: &[f64]) -> Vec<f64>;
pub fn husimi(v: &[C], d: usize, r: usize, x: &[f64], p: &[f64]) -> Vec<f64>;
pub enum Gpu { Cuda(..), Wgpu(..) }                                       // gpu: implements Dev
/// Runs the job on the right device: the only place that chooses. size = batch * D * r. Gives the answer and the device's name.
/// "gpu" with no GPU is Err::Fail with the reason. A GPU that fails mid-run hands the job to the CPU, and `device()` notes it.
pub fn run<T>(dev: &str, size: usize, steps: usize, tol: f64, gpu: impl Fn(&Gpu) -> Result<T, Err>, cpu: impl Fn() -> Result<T, Err>) -> Result<(T, String), Err>;
```

## 6. Rules

- **No step crosses a mark**, and the step after a mark starts small enough to see what begins there. `low.prog` finds them: `gauss` at its middle and at 4 widths to each side, `data` at its knots, and any other formula by a scan for flat stretches.
- **Exact as long as it is cheaper**: with `method="auto"`, `run` starts with `flow` also when D^2 does not fit, and sends `prog["most"] = shots`. When the state needs more than `most` columns, `flow` raises `Full(-1, t)` and `run` does random runs instead. 0 or left out: no limit.
- **`auto` picks the GPU only where it was measured to win** for that engine and that kind of GPU (32 or 64 bit), and goes back to the CPU when the GPU cannot reach `tol`.
- **Too small is `Full`, never `Fail`**: an engine that cannot settle because an auto-sized mode is cut far too small names that part in `Full`.
- **A mode that hits its top says so**, also when the user chose `dim`: more than `tol` of chance in its top level at any time raises, in `run` and `steady`. `check=False` lets it through.
- **Without noise nothing mixes the columns** of `V`: `flow` then moves each one on its own, with no cut and no full-matrix way (`propagator` sends a unit matrix through it).
- **Units change nothing.** Every threshold in an engine is relative to the job's own size (the norm of H, the length of the run), never an absolute number: 5 GHz in rad/s is 3e10.
- **Same cell, same answer.** Seeds are explicit. Nothing depends on earlier calls, the clock or the thread count. The device choice is a fixed rule on job size.
- **32-bit** only when the estimated rounding error, from the step count, is under half of `tol`.
- **A chance p cut off moves a state by about `sqrt(p)`.** A size, a cut or a dropped tail is judged by that, or by how far the state really moves, never by `p < tol`.
- **Never build** a `(D*D, D*D)` table. Working memory is at most 10 copies of the state (30 full matrices for `steady`); a run without noise may hold 20 while they come to 100 MB or less. A picture (`wigner`, `husimi`) may also build the one mode's rho.
- A state that fills up (`r * (1 + number of L) > D`) is carried as the full `(D, D)` matrix inside `flow`, and goes back to `V` on the way out.
- On the CPU every entry of a batch is its own run with its own steps (and, in `jump`, the same seed), side by side on the cores: `r[i]` has the same bytes as that run alone. The core does this, never Python: one call carries the whole batch, and the GPU steps it together. Only a swept start, the entries of a `steady` sweep, and a sweep in which a part outgrows its first cap share their largest size.
- Every step of an engine must be able to run backwards (`apply` has `dag`), for gradients in step 3.
- A wrong input raises `PhysicsError` before the run. A wrong answer raises after it. Nothing fails silently.
- No QuTiP code is copied. QuTiP is a test tool only.

## 7. Working as an agent

1. **Ponytail is always on.** The least code that works, no extra layers, shortcuts marked `ponytail:`.
2. **Gortex is always used** to read, search and edit tracked code (`explore`, `read`, `search`, `edit`, `change`). Point it at your own worktree: absolute paths for `read` and `edit`, and `view:{kind:"worktree",checkout_id}` for `search`, with the id from `workspace(operation:"checkouts")`. If its tools are missing, stop and report it. Never track a worktree: it is an overlay already.
3. Your worktree is `.worktrees/NAME`, made by `scripts/task NAME`. Work only there, and never use `git stash`: it is shared.
4. Touch only the files your task owns (`scripts/own.txt`).
5. Write the test first. Python work runs against the stand-in core until the real one lands: `scripts/fake.py`.
6. Need another task's code? `scripts/need NAME` waits for it and merges it in. Start from this contract meanwhile.
7. Finish with `scripts/gate NAME`. Report its output as it is, pass or fail.
8. Never merge into main. The lead runs `scripts/land NAME`.
9. Report in 5 lines or fewer: status, commits, test line, worries, contract changes you need.
10. Do not start agents of your own.

## 8. Steps 2 and 3

Everything else QuTiP does. [The coverage file](superpowers/specs/2026-12-16-qlay-coverage.md) lists each QuTiP name and the module that takes it: a task is done when every name in its rows can be done here, and a test shows it against QuTiP.

- A module is one file, `qlay/NAME.py`, used as `from qlay import info`. It has `__all__`, and its page `docs/guide/NAME.md` shows every name in it with an example that runs.
- **Build on `q.run`, `q.steady`, `q.eig` and `q.propagator` first.** They are fast, keep `V` thin, size modes by themselves and check their answers. A new engine only where they cannot do it.
- Two tricks save an engine. (1) An operator beside a state: `B rho A` is a sum of four real states, `1/4 sum_k i^k (B + i^k A†) rho (B + i^k A†)†`, so a correlation is `q.run` with a list of four starts. (2) A noise map is `q.run` from the state that pairs each part with a still copy of itself: the columns of the final `V` are the map's Kraus operators.
- What nature does not allow is refused here too. A method that is only approximate, and gives a negative chance, warns and says how big.
- `numpy` is the only import that may be needed. scipy and QuTiP are for tests.
- Energies and temperatures share a unit: `hbar = kB = 1`, or `q.GHz` with `q.mK`.

```python
# info.py: numbers about states. Each gives a float, or an array for a swept state. a and b: a part, or a list of parts
fidelity(s, t)                      # 0 to 1: the chance that one passes for the other, (tr sqrt(sqrt(s) t sqrt(s)))^2. QuTiP gives its square root
distance(s, t, kind="trace")        # "trace" "bures" "angle" "hellinger" "hilbert"
purity(s); entropy(s, base=2, kind="neumann")          # or "linear"
mutual(s, a, b, base=2); conditional(s, a, given, base=2); relative(s, t, base=2)
concurrence(s); negativity(s, a, log=False)  # or a covariance and a mode's number, for Gaussian states
 transpose(s, a) -> array; schmidt(s, a) -> array
covariance(s, *ops) -> array        # with no ops: x and p of every mode
power(U)                            # how much entanglement a two-part gate makes on average
random(*parts, kind="state", rank=1, seed=0) -> State or Op      # "state" "hermitian" "unitary"

# channel.py: what noise does to any state, as one map
class Map: parts; v                 # v (D*D, r), a V of the pair state, so a Map never gives a negative chance
    kraus choi super pauli chi stinespring -> array; * a state or a Map; ** n
kraus(ops, *parts); choi(array, *parts); super(array, *parts); pauli(array, *parts) -> Map       # checked
lindblad(array, *parts) -> (H, noise)   # your own (D*D, D*D) generator, rows as liouvillian, taken apart for q.run. A rate below 0 is refused
q.propagator(H, t, noise=None, tol=1e-4) -> Map with noise, else a gate as now; a list of them for a list of times                    # run.py hands over to channel
fidelity(m, gate=None); process(m, gate=None); unitarity(m); distance(m, n)      # average, process; distance is the diamond norm
liouvillian(H, noise=None, dim=None) -> array                  # the whole (D*D, D*D) table, for those who ask, up to 1 GB
tomography(f, *parts) -> Map        # f takes a State and gives a State
random(*parts, rank=None, seed=0) -> Map; cliffords(A) -> list of 24 gates

# watch.py: continuous measurement. A detector is a noise piece whose loss is seen. r.method is "watch"
part.homodyne(k, phase=0, eff=1); part.heterodyne(k, eff=1); part.count(k, eff=1)     # spins.many: only with shared=True
q.watch(o, k, eff=1, clicks=False)  # a meter on any operator, as A.z. eff: the share that is seen, 0 to 1
q.run(..., detect=None)             # a detector or a list. Then shots is the number of runs, and the result has
    record -> array                 # (shots, detectors, times - 1): the mean signal, or the number of clicks, between two times
    runs(o) -> array                # (shots, times): mean(o) in each run. Asked for through track. mean and sem are over the runs
q.run(..., detect=d, record=rec)    # the state that a measured record tells of: rec as r.record gives it, on the same times
q.run(..., sem=0.01)                # random runs go on until r.sem of every tracked mean is below it; shots is then the most
r.clicks                            # per shot, a list of (time, detector): the time of each click, not only its time step
q.mean(o)                           # the mean of o now, as a number in H or a rate (mean-field models). Exact runs only
d.signal                            # feedback: what detector d shows, as a number in H. watch.py works it into H and the jumps (Wiseman and Milburn)

# optics.py: light that comes out. start=None is the steady state
corr(H, t, o, left=None, right=None, noise=None, start=None, wait=None) -> array     # mean of left(0) o(t) right(0), after wait (a list gives (wait, t))
g1(H, t, a, noise, start=None); g2(H, t, a, noise, start=None)                       # divided by the brightness
spectrum(H, w, a, noise, b=None) -> array                      # the Fourier transform of <b(t) a(0)>, b = a.dag, without its flat part
    # corr g1 g2 spectrum also take env=None: a bath with memory, as in bath.run
counts(H, noise, seen, w=None, skew=False) -> (rate, spread)   # clicks per time of the pieces in seen, and how fast their variance grows
scatter(H, t, start, out, noise=None, n=1)                     # the chance, or amplitude, of n photons leaving at given times

# bath.py: baths with a spectrum and a memory
ohmic(k, cut, s=1, T=0); drude(k, cut, T); under(k, w0, width, T); lorentz(k, w0, width, T, mu=0)  -> Env
    # k in drude and under is the reorganisation energy
custom(w=None, density=None, t=None, corr=None, T=None, mu=None, spectrum=None); exps(c, v, hole=None) -> Env
class Env: density(w); spectrum(w); corr(t); fit(n) -> Env; on(o) -> a coupling to operator o, with .op and .spectrum(w), the rate at which the bath takes up energy w
run(H, t, start=None, env=None, noise=None, method="heom", depth=None, tol=1e-4, track=None, check=True, keep=False) -> Result
    # keep=True, "heom" only: r.memory is {counts: array (times, D, D)}, the parts of the memory. counts: one whole number per term of the fits
    # env: a coupling or a list. method: "heom" (exact, with memory), "redfield", "lindblad" (the universal one)
    # here alone a rate in noise may go below 0: the map is checked instead
steady(H, env, noise=None, method="heom", depth=None, tol=1e-4) -> State
jumps(H, env) -> noise for q.run; shift(H, env) -> Op          # the universal Lindblad equation, to use elsewhere
table(H, env) -> array              # the Redfield equation as one (D*D, D*D) array, rows as channel.liouvillian
current(r, coupling) -> array       # energy, or particles for a fermion bath, that flows into it
memory(states, t) -> Result         # carries a short exact run on (transfer tensors)

# floquet.py: H that repeats every T
modes(H, T) -> Modes                # e: the energies, within pi/T of 0; at(t) -> list of State; rates(coupling): [a, b] from mode b to a
                                    # may build the (D*D, D*D) table of one period, up to 1 GB
run(H, t, start=None, T=None, noise=None, env=None, tol=1e-4) -> Result      # many periods from one. env: a bath.Env coupling (Floquet-Markov)
steady(H, noise=None, T=None, t=None, tol=1e-4, env=None) -> Result                               # the round it settles in

# spins.py: many identical spins-1/2 (PIQS), as one part whose size grows as N^2 / 4
many(N, name=None) -> Part          # jx jy jz jp jm a n; ket(k): k up, all alike; dicke(j, m); coherent(theta, phi); thermal; arrays j m copies
    loss(k, shared=False, thermal=0) gain dephase          # each spin by itself, or shared=True for all together
    # each is a list of q.jump on this part (three for a lone-spin one), so q.run and q.steady do the rest
clebsch(j1, j2, j, m1, m2, m)

# control.py
pulse(H, drives, goal, t, start=None, steps=100, most=None, noise=None, tol=1e-3, seed=0) -> Pulse     # goal: a gate or a State
class Pulse: H; drives; values; fidelity; plot()        # H goes straight into q.run. fidelity: over all starts, leaks count against it
                                                        # a goal gate may be 0 on levels it does not ask about
fit(model, x, y, guess, low=None, high=None) -> Fit             # model(x, *values) -> array; values, errors

# more names on q and parts
cy(A, B) cp(A, B, phi) iswap(A, B, power=1) swap(A, B, power=1) ccx(A, B, C) cswap(A, B, C) qft(*parts); A.p(phi)
modes(n, most, name=None) -> list of modes that share at most `most` photons (QuTiP's enr_). Their states and noise work as a mode's
spin: coherent(theta, phi=0); transmon(..., flux=0): EJ |cos(pi flux)|, flux may change with time; psi.measure(povm=[...]) -> {number of the outcome: count}
state.wigner and husimi of a qubit or spin: on a ball, (len phi, len theta), 121 by 121 angles, sized as QuTiP's spin_wigner
state.wave(c, x), r.wave -> array   # the wave function of a pure state over x, one mode, or wave((c, d), (x, y)) for two
q.meV q.eV q.J                      # energies, as q.GHz is one
plot: matrix(m, names=None, phase=False) sphere(state or array, part=None, kind="wigner") qubism(state) schmidt(state, part) bloch(state or list or dict, part=None, path=False); r.movie(part=None, draw=None)
```

Two new engines, both on the CPU, in 64-bit:

```python
# crates/watch. The first len(kind) jumps in prog["l"] are watched: kind[i] is 0 (a current) or 1 (clicks), eff[i] the share seen.
# A current of jump L is sqrt(eff) <L + L†> + noise / sqrt(time). Python splits heterodyne into L/sqrt(2) and -iL/sqrt(2).
# Every step is a Kraus map on V (Rouchon and Ralph), so no chance goes below 0.
watch(prog, v0, r0, t, tol, shots, seed, kind, eff, dev) -> dict      # as jump, with also
    # record f64 (batch, shots, len(kind), times - 1), runs c128 (batch, shots, time, track)

# crates/hier. m matrices X_a of (D, D), coupled in a line. H, the jumps and their tapes are those of prog, and act on every X_a:
# dX_a/dt = -i[H, X_a] + sum_L D[L] X_a + damp[a] X_a + sum over links (a, b, l, r, c): c O_l X_b O_r
# O_i is prog["track"][i], with its tapes; l or r = -1 is nothing there. HEOM, Redfield, Floquet-Markov and rates below 0 are all this
hier(prog, m, damp, links, x0, t, tol, keep) -> dict      # damp c128 (m); links = (i64 (n, 4), c128 (n)); x0 c128 (m, D, D)
    # x: one bytes per time, (m, D, D), or only the last unless keep; x1: c128 (time, D, D), X_0 at every time; err; steps
settle(prog, m, damp, links, tol) -> dict                 # x c128 (m, D, D) with dX/dt = 0 and tr X_0 = 1. May hold 256 MB of search vectors

# crates/solve
solve(prog, b, w, tol, keep=True) -> dict      # X (only when keep) with (i w - L) X = b, for each w f64. b c128 (D, D); at w = 0 its trace must be 0, and so is X's
    # mean c128 (len w, track), x c128 (len w, D, D), err f64 (len w)
```
