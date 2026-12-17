<p align="center">
  <img src="docs/public/icon.svg" alt="qlay logo" width="128" height="128">
</p>

<h1 align="center">qlay</h1>

<p align="center">
  Quantum physics in Python on a Rust core, for CPU and GPU. Built to replace QuTiP.
  <br>
  <a href="https://plutoniumm.github.io/qlay/">Docs</a> ·
  <a href="https://plutoniumm.github.io/qlay/getting-started">Get started</a> ·
  <a href="https://plutoniumm.github.io/qlay/guide/qutip">Coming from QuTiP</a> ·
  <a href="https://plutoniumm.github.io/qlay/reference">Every name</a>
</p>

qlay is a Python package on a Rust core. You name the parts of a system, write its energy and its noise with plain
symbols, and run it. qlay picks the method, finds the size each mode needs, and says how far off the answer may be.
Inputs that nature does not allow are rejected with a plain message.

## Install qlay

qlay 0.0.1 is not on PyPI yet. Until it is, build it from source. You need Python 3.11 or later and a Rust toolchain
(cargo and rustc):

```sh
git clone https://github.com/plutoniumm/qlay.git
cd qlay
pip install .
```

## Watch a cat state leak

This example puts a cat state, two coherent states at once, in a cavity that loses photons, and runs it for one unit
of time:

```python
import qlay as q
from qlay import plot

c = q.mode()
cat = c.coherent(2) + c.coherent(-2)
r = q.run(0, t=1, start=cat, noise=c.loss(0.1))
print(r.mean(c.n)[[0, -1]].round(2))         # photons before and after
plot.wigner(r.last, c).savefig("cat.png")
```

```text
[4.   3.62]
```

The cavity starts with 4 photons on average and keeps 3.62. You gave the mode no size: qlay found it. `cat.png` is
the Wigner picture of the state at the end. The blue fringes between the two blobs fall below zero, which no
classical state can do.

<p align="center">
  <img src="docs/public/cat.png" alt="Wigner picture of the cat state: two red blobs with red and blue fringes between them" width="480">
</p>

## See what qlay does

- **Parts**: modes, qubits, qudits, spins, fermions and transmons. They join by themselves, and each mode finds its
  own size.
- **Runs**: with and without noise, as random jumps, steady states, energies, gates, sweeps and units. Each run says
  how far off it may be.
- **Watching**: detectors, clicks and feedback.
- **Noise**: baths with memory, with a spectrum and a temperature, and noise as a map on any state.
- **Drives**: drives that repeat, for thousands of periods at the price of one, pulse design, and fits to data.
- **Numbers**: fidelity, entropy and entanglement, and the light that comes out: correlations, spectra and single
  photons.
- **Pictures**: Wigner and Husimi pictures, the Bloch sphere, levels, bars and lines.

Coming from QuTiP? [Coming from QuTiP](https://plutoniumm.github.io/qlay/guide/qutip) has the qlay line for each of its names, and says what is
left out.

## Compare the speed

qlay against QuTiP 5.4.0, CPU against CPU, on an Apple M4 Max with 4 threads. Each job uses `tol=1e-4` unless its row
says otherwise, and QuTiP runs at its fastest settings that reach the same accuracy. Memory is the peak of one run.

| Job | Levels | QuTiP | qlay | Times faster | Memory, QuTiP | Memory, qlay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cat in a leaky cavity | 100 | 0.12 s | 0.011 s | 11 | 15 MB | 4 MB |
| The same | 200 | 0.42 s | 0.037 s | 11 | 68 MB | 5 MB |
| The same, `tol=1e-6` | 200 | 0.45 s | 0.063 s | 7 | 61 MB | 10 MB |
| Two driven cavities and a qubit | 450 | 3.6 s | 0.53 s | 7 | 358 MB | 47 MB |
| The same, `tol=1e-6` | 450 | 4.9 s | 1.0 s | 5 | 345 MB | 63 MB |
| Driven transmon with a cavity | 150 | 2.5 s | 0.077 s | 32 | 57 MB | 6 MB |
| 8 noisy spins | 256 | 0.71 s | 0.10 s | 7 | 163 MB | 11 MB |
| 500 random runs of those spins | 256 | 0.40 s | 0.28 s | 1.4 | 13 MB | 14 MB |
| One steady state | 200 | 0.91 s | 0.21 s | 4 | 442 MB | 344 MB |
| One run for each of 100 values | 100 | 0.79 s | 0.13 s | 6 | 46 MB | 17 MB |

`python bench/run.py` makes this table on your machine. qlay has 448 Python tests, and the docs' 220 examples run on
every build of the docs.

## Run on your hardware

qlay uses a GPU when one helps, and works without one:

| System | CPU | GPU |
| --- | --- | --- |
| macOS 11 or later | Arm64, x86-64 | Metal |
| Linux | x86-64, Arm64 | CUDA, Vulkan |
| Windows | x86-64, Arm64 | CUDA, Vulkan |

Version 0.0.1 has been run on macOS with Apple silicon only.

## Cite qlay

qlay has no paper yet. To cite the software, use this entry:

```bibtex
@software{qlay,
  author  = {plutoniumm},
  title   = {qlay},
  url     = {https://github.com/plutoniumm/qlay},
  version = {0.0.1},
  year    = {2026},
}
```

## License

qlay is under the MIT license. See [LICENSE](LICENSE).
