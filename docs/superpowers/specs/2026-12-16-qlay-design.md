# qlay design

Date: 2026-12-16. Status: API and names approved by the owner.

How the pieces meet in code is in [the contract](../../contract.md). Where the two differ, the contract wins.

Items marked **(my call)** were the builder's choice, not the owner's. Everything else the owner asked for or agreed to.

## What and why

`qlay` is a new Python package that replaces QuTiP. It simulates quantum systems that lose energy, get driven and get measured: cavities, qubits, transmons, spins and baths.

Why now:

- QuTiP is slow, and it runs out of memory early. It began over ten years ago, and newer methods do the same jobs far faster.
- Its API is hard to read and easy to get wrong.
- GPU support is spread over separate add-ons.
- Better speed, scale and tools allow more research and more maths.

**Who it is for:** a normal person in a Jupyter notebook, who copies a whole cell to change one number. They know the physics. They do not know programming theory, and should not need to.

## Goals

1. One `pip install qlay` on Linux, macOS and Windows. The GPU is found and used by itself.
2. Everything QuTiP does, except useless features. The full list is in [the coverage file](2026-12-16-qlay-coverage.md): 326 of 396 names covered, 70 left out.
3. Things QuTiP lacks: a transmon as a normal part, gates and measurement on any part, auto size, sweeps, gradients, maths on formulas, and Wigner-space runs for many modes.
4. Much faster, with much less memory, at the same or better accuracy.
5. Inputs that physics does not allow are rejected, with a plain message.

## Non-goals

- Running old QuTiP scripts unchanged. The docs get a "coming from QuTiP" page instead, and `q.from_qutip(obj)` reads a QuTiP object **(my call)**.
- Error correction codes and decoders: that is `qliff`.
- Beating `qudit` or `qliff` on big circuits. Gates here are for small jobs beside the physics.

## Anti-goals

It has failed, even if it works, when:

- the GPU needs a second install or a setting
- a wrong answer comes out with no warning
- a first script needs a class, a solver name or a matrix size
- a cell run twice gives two different answers
- it has a button for something that should appear by itself

## Approaches considered

**Inside:** Rust with CubeCL (one GPU code for CUDA, Metal and Vulkan), PyTorch, or JAX. The owner picked Rust, as in `qliff`. PyTorch is a very large install. JAX needs its own GPU setup per system.

**API:** a chain of calls (like `qliff`), classes (like PyTorch), or pipes (like Haskell). The owner turned down picking any one style. The API is plain function calls that a notebook user can copy and edit.

**How a state is stored:** matrices first, then Wigner space as a second engine **(my call)**. Matrices are exact and cover all of QuTiP. A Wigner grid suits only one or two light modes. For many modes, the Wigner engine follows random paths instead (truncated Wigner), which is approximate.

## The API

The full list of names is in [the contract](../../contract.md). The rules behind it:

- **Tools, not phenomena.** No Bell state, cat state, entanglement or contextuality button. A `cx` gate makes entanglement; measuring in two orders shows contextuality.
- **Names** are standard symbols or single plain words.
- **One symbol, `*`,** combines things: operator times operator, gate times state, state times state.

### Examples

```python
import qlay as q
from qlay import info

# a cat state in a leaky cavity
c = q.mode()
cat = c.coherent(2) + c.coherent(-2)
r = q.run(0, t=1, start=cat, noise=c.loss(0.1))
r.mean(c.n)                       # a plain numpy array
r.wigner(c)

# entanglement appears by itself
A, B = q.qubit(), q.qubit()
psi = q.cx(A, B) * A.h * (A.ket(0) * B.ket(0))
psi.measure(shots=1000)           # {'00': 521, '11': 479}
info.entropy(psi.part(A))         # 1.0 bit

# a qubit and a mode swapping energy, for three loss rates at once
H = 0.1 * (c.a.dag * A.a + c.a * A.a.dag)
r = q.run(H, t=50, start=A.ket(1), noise=[c.loss([0.01, 0.05, 0.1]), A.loss(0.005)])

# a Ramsey experiment
half = A.rx(3.14159 / 2)
r = q.run(0.5 * A.z, t=20, start=half * A.ket(0), noise=A.dephase(0.1))
(half * r).mean(A.z)

# a transmon
T = q.transmon(EJ=20, EC=0.25)
e = q.eig(T.H)
e[1] - e[0]                       # 6.06
```

### Parts

| Part | Made with | Has |
| --- | --- | --- |
| Mode of light | `q.mode()` | `a n x p`, `ket(k) coherent(alpha) thermal(nth)`, `D(alpha) S(r)`, `loss gain dephase` |
| Qubit | `q.qubit()` | `a n x y z`, `ket(k)`, `h s t rx ry rz`, `loss gain dephase noise(T1, T2)` |
| Qudit | `q.qudit(3)` | `a n`, `ket(k)`, `loss gain dephase` |
| Spin | `q.spin(3/2)` | `jx jy jz jp jm`, `ket(k)` |
| Fermion | `q.fermion()` | `a n`, with the right signs between fermions |
| Transmon | `q.transmon(EJ, EC)` | `H charge a n`, `ket(k)`, `loss gain dephase noise(T1, T2)` |

- `.dag` works on anything: `c.a.dag`.
- `n` on a qubit is 1 when excited. (In QuTiP, `basis(2, 0)` is the excited state, which trips people up.)
- A part not named in `start` begins in `ket(0)`.
- `start` and `noise` may only use parts that are in `H` or `start`. Anything else is an error: "This mode isn't in H. If you re-ran the cell that makes it, re-run the cell with H too." Without this, a re-run cell would quietly simulate two modes.
- A named part, `q.mode("storage")`, is matched by its name, so re-running its cell is safe.
- Conventions **(my calls)**: `z` is +1 on ground, as in `qliff`, `qudit` and Qiskit. `loss(k)`: energy falls as `exp(-k t)`. `dephase(k)`: coherence falls as `exp(-k t)`.
- Your own matrix: `q.op(matrix, c)`. Your own noise: `q.jump(c.a**2, 0.1)`. Your own gate: `q.exp(-1j * H * t)`. Your own state: `q.state(array, c)`. A measured pulse: `q.data(times, values)`.

### run

`q.run(H, t, start=None, noise=None, tol=1e-4, shots=500, seed=0, method="auto", dim=None, track=None, device="auto", check=True)`

- `t`: a number (0 to that, 101 saved points) or an array of times.
- `noise`: one piece or a list of pieces.
- `tol`: the most that any chance in the final state may be off by (the trace distance). 1e-4 by default **(my call)**.
- `shots`: how many random runs, when that method is used. Their averages carry error bars, which are separate from `tol`.
- `seed`: fixed at 0, so a cell run twice gives the same answer.
- `dim`: a fixed size for modes, for experts. Without it the size is found by itself.
- `track`: extra things to record at every time. Only needed for jobs too big to keep every state.
- `detect`: a detector, added in step 2.
- `start=r` carries on from an earlier result.

The result has `mean var part measure wigner plot`, plus `t last err dims device method save movie axes`. Printing it shows these in a few lines.

**What is kept:** every saved state, in low-rank form, as long as they fit in 1 GB **(my call)**. Above that, only the final state, each part's `n` and whatever is in `track`. Asking for something that was not kept is an error that says what to add to `track`.

Beside `run`: `q.steady(H, noise)`, `q.eig(H)` for energies and `q.propagator(H, t)` (with noise it becomes a map, in step 2). `q.eig` gives an error when the energy has no lowest value.

### Lists

- A list or numpy array works anywhere a number does: in `H`, `noise`, `start` and part numbers.
- One plain list just works. For two or more, use `q.sweep`: `k = q.sweep([0.01, 0.05])`. Then `c.loss(k)` with `c.gain(0.1*k)` moves both together, and two separate sweeps give every combination.
- Two different plain lists are an error that points to `q.sweep`, since pairs or combinations would be a guess **(my call)**.
- `r[3]` is the fourth run, and `r.axes` lists the sweeps.

### Units

- Plain numbers work, as in QuTiP: energies and rates in the same unit, time in one over that unit.
- Or use units: `q.GHz q.MHz q.kHz q.ns q.us q.ms q.mK`. A frequency unit holds its own 2 pi, since forgetting it is a common mistake **(my call)**.
- So `c.loss(50*q.kHz)` is a loss of 2 pi x 50 kHz, as papers write it, and `1/(80*q.us)` is a plain rate with no 2 pi.
- `float(x / q.GHz)` gives the number. Mixing the two kinds in one run is an error that says which number has no unit.

### Separate imports

`import qlay as q` gives the everyday things only, and stays quick. Bigger areas are imported by name, so nobody types `q.A.b`. No area has areas inside it.

| Import | Holds |
| --- | --- |
| `plot` | Bloch sphere, Wigner, level and matrix pictures |
| `info` | fidelity, distances, entropies, how much two parts share |
| `channel` | Kraus, Choi and other forms of a noise map, gate fidelities, tomography |
| `bath` | baths with memory: Redfield, universal Lindblad, HEOM, negative rates |
| `floquet` | systems that repeat in time |
| `optics` | correlations, spectra, scattering |
| `spins` | many identical spins (QuTiP's PIQS) |
| `control` | fit numbers to lab data, design pulses |

## Physics checks

The rule: **an input nature does not allow is rejected before the run. An answer nature does not allow is never returned without saying so.**

Tested on QuTiP 5.4.0: it accepts a state with a -50% chance (and gives it an entropy of -0.61), a fidelity of 1.41, a negative temperature for light, a growing state from a formula that is not Hermitian, and hand-built noise with T2 above 2 T1.

| Input | Rule | Message |
| --- | --- | --- |
| `H` | Hermitian (real energies) | "H must have real energies. This term has no partner: 0.1*c.a.dag*A.a. Add its mirror: 0.1*c.a*A.a.dag" |
| State, as an array | total chance 1, no negative chance | "This state has a -50% chance of one outcome" |
| Rates | 0 or more | "loss can't be negative, you gave -0.05" |
| T1, T2 | both above 0, T2 at most 2 T1 | "T2 can be at most twice T1: 160 us here, you gave 200 us" |
| Temperature, thermal photons | 0 or more for cavities and baths. Qubits and spins may be inverted, which is real | "temperature can't be below 0 K for a cavity" |
| Measurement | each outcome positive, all add to 1 | "these outcomes add up to 0.4, not 1" |
| Noise map, when used as noise | completely positive, keeps total chance. Plain maths on maps is free | "this map can give negative chances" |
| Bath | spectrum never negative, heating and cooling match its temperature | "this bath gives more heat than its temperature allows" |
| Spin | 1/2, 1, 3/2, ... | "a spin is a whole or half number, you gave 0.7" |
| Size, if you set one | big enough for the state | "coherent(5) needs about 50 levels, you set 10" |
| Runaway drive | caught during the run, when auto size hits the memory limit. Short drives with no loss are fine | "photons keep growing: stopped at t = 3.1 with 4,000 levels" |
| Transmon | `EJ` and `EC` above 0 | a warning, not an error, when `EJ/EC` is under 20 |
| Anything | no NaN or infinity, units match | "EC has no unit, but EJ is in GHz" |

On the way out, every result is checked: total chance 1, no negative chances, fidelities within 0 to 1. A failure past `tol` raises an error that says to lower `tol` or report a bug.

Two exceptions, since they are honest: values from a finite number of shots may scatter past a limit, and are shown with error bars. Approximate bath methods (Redfield, short HEOM expansions) can give small negative chances, so they warn and say how big.

Details **(my calls)**:

- A sum of states such as `c.ket(0) + c.ket(1)` is scaled to total chance 1 by itself. A raw array is not: it is rejected.
- Small slips are forgiven: a state off by less than `tol` is repaired (negative chances set to 0, total scaled to 1). This also lets a result, or a QuTiP state, be used as a start.
- `check=False` turns input checks off for one run. Some real maths needs it, such as effective formulas with built-in loss. The result then prints "unchecked".
- Negative rates are real physics in baths with memory. They are allowed in `qlay.bath` only, where the whole map is checked instead.

## Speed and memory

After version 0.0.1 (17 December 2026), on an M4 Max with other programs running, CPU against CPU, `tol=1e-4` unless a job says otherwise. QuTiP ran at the fastest of its settings that reach the same accuracy (`python bench/run.py` makes the table):

| Job | QuTiP | qlay | Times faster |
| --- | --- | --- | --- |
| Cat in a leaky cavity, 100 levels | 0.12 s | 0.013 s | 9.8 |
| The same, 200 levels | 0.42 s | 0.042 s | 9.9 |
| The same, 200 levels, `tol=1e-6` | 0.45 s | 0.071 s | 6.3 |
| Two driven cavities and a qubit | 3.6 s | 0.54 s | 6.7 |
| The same, `tol=1e-6` | 4.9 s | 1.0 s | 4.8 |
| Driven transmon with a cavity | 2.5 s | 0.092 s | 27 |
| 8 noisy spins | 0.71 s | 0.11 s | 6.7 |
| 500 random runs of those spins | 0.40 s | 0.30 s | 1.4 |
| One steady state, 200 levels | 0.91 s | 0.24 s | 3.8 |
| A list of 100 values | 0.79 s | 0.14 s | 5.6 |

Small driven chains without noise and small models with `q.mean` are still slower than QuTiP: see `todo.md` and `ideas.md`.

The methods:

1. **Never build the big table.** Each term is applied straight to the state. `a` is a shift and a scale, so it needs no matrix. QuTiP's table takes 466 MB for two 30-level cavities and a qubit.
2. **Solve the fast part exactly** (integrating factor), then step the slow part.
3. **Low rank:** keep only the columns that matter. In the job above, 12 of 200 did. Method: Appelö and Cheng, "Kraus is King", arXiv 2409.08898, which keeps chances positive. For a time-varying formula: arXiv 2511.12012.
4. **Auto size:** grow and shrink each cavity during the run, with the error bound of Etienney, Robin and Rouchon (arXiv 2501.09607).
5. **Random runs** (quantum jumps) for big systems, many at once on the GPU.
6. **Long chains:** the tensor jump method, Nature Communications 16, 11074 (2025).
7. **Sweeps:** all values in one GPU batch.

Targets **(my calls)**, checked by a benchmark list on one machine at equal accuracy, CPU against CPU:

- A release gate: never slower than QuTiP's best settings on any listed job of 100 levels or more.
- A goal, not a gate: 10 times faster or better. The real numbers are published either way.
- Working memory of at most 10 copies of the state, not counting saved states.
- The list: the cat job at 100 and 200 levels, two driven cavities with a qubit, a driven transmon with a cavity, an 8-spin chain with loss, 500 random runs, one steady state, and a sweep of 100 values.

### Accuracy and the GPU

- Apple GPUs have no 64-bit numbers. In 32-bit the error grows with run time, not with size. At 60 levels the trace distance was 2e-6 at time 2, 1.3e-5 at time 20 and 1.3e-4 at time 100.
- So `qlay` estimates the 32-bit error from the number of steps, and uses 32-bit only when it stays under half of `tol`. Otherwise it uses a 64-bit GPU (CUDA, or Vulkan where the card has it) or the CPU.
- Cutting the 32-bit error on long runs is worth an early try, since it decides how much Apple GPUs get used.
- The CPU or GPU choice follows a fixed rule from the size of the job, not from earlier runs. `qliff` learns as it goes, which could change an answer's last digits between two runs of one cell.

### Choosing a method

| Job | Method |
| --- | --- |
| No noise, pure start | state vector |
| Noise, fits in memory | matrix, low rank when few columns matter |
| Noise, too big for memory | random runs, and the result says so |
| Watched by a detector (step 2) | random runs with a measurement record |
| Bath with memory | from `qlay.bath` |

The cut-offs between them come from benchmarks and are left to the builder.

## How it is built

Copied from `qliff` unless said otherwise:

- A Rust workspace with one Python extension, `qlay._core`, built with PyO3 and setuptools-rust. The crates are in the contract.
- Python holds the API and the formula objects. Rust runs every loop. Arrays cross as bytes.
- A formula is a sum of terms. Each term is a number, a list or a function of time, times one small operator per part. It stays a formula until `run` lowers it for an engine. That is what lets one model run as matrices, random runs or Wigner space.
- GPU code in CubeCL, one source for CUDA, Metal and Vulkan. A GPU that fails hands the job to the CPU and says so once.
- `qliff` needs NVRTC for CUDA, which comes with NVIDIA's toolkit and not with the driver. So on an NVIDIA card without it, `qlay` uses Vulkan, and `q.status()` says how to add CUDA. Nothing extra is needed for the GPU to work **(my call)**.
- CubeCL at the newest version that passes the first proof.
- Every step must be able to run backwards (each term's mirror is known), so that gradients can be added in step 3 without a rebuild.
- `numpy` and `matplotlib` are the only dependencies, so `r.plot()` works after one install **(my call)**. matplotlib loads on first use.
- One `./do` script: `develop check test lint docs build deploy`.
- Wheels: cp311-abi3 for macOS (arm64, x86-64), Linux (x86-64, arm64) and Windows (x86-64, arm64), plus a browser build for the docs.
- Docs: the same VitePress site, with examples that run at build time and in the browser, API pages from docstrings, and a folder per version.
- MIT license. No QuTiP code is copied. It is written from the papers.

## Testing

- QuTiP is the answer key: each covered feature has a test that compares the two. QuTiP is needed only for tests.
- Exact answers where they exist: coherent state decay, Rabi flops, thermal steady states, the first gap of a transmon, the ground energy of a spin chain. The docs build a Bell test and a Peres-Mermin square from plain parts, and check 2.828 and 6.
- Every row of the physics checks table has a test that it rejects, and one that a legal input just inside the limit passes.
- Each engine is tested against the others, and the GPU against the CPU.
- Every docs example runs.

## Order of work

This is several projects. Each step gets its own plan and its own release.

1. **The core:** parts, formulas, gates, transmon, `run`, `steady`, `eig`, `propagator`, sweeps, auto size, checks, units, Wigner, plots, GPU, wheels, docs.
2. **Labs:** `info`, `channel`, detectors (`detect`) and feedback, flux-tunable transmons and pulse shapes.
3. **The rest of QuTiP:** `bath`, `floquet`, `optics`, `spins`, `control` with gradients. QuTiP is fully covered here.
4. **Past QuTiP:** maths on formulas, truncated Wigner for many modes (`method="wigner"`, approximate, so it promises no `tol`), long chains (`method="chain"`).

The first plan covers step 1 only, and starts with a small proof: the cat job above on CUDA, Metal, Vulkan and CPU from one source, including 64-bit on Vulkan and an NVIDIA card without NVRTC.

## Left to the builder

- Step-size control, and which exact method solves the fast part at each size.
- Cut-offs between methods, and between CPU and GPU.
- Exact wording of messages, as long as each says what is wrong, what was given and what to do.
