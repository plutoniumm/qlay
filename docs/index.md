# qlay

Quantum physics on a simple Python API, with a Rust core on CPU and GPU.

A cat state in a leaky cavity:

```python run
import qlay as q
from qlay import plot

c = q.mode()
cat = c.coherent(2) + c.coherent(-2)
r = q.run(0, t=1, start=cat, noise=c.loss(0.1))
print(r.mean(c.n)[[0, -1]].round(2))         # photons before and after
plot.wigner(r.last, c).savefig("cat.png")
```

## Guide

- [Start here](guide/start)
- [Parts and states](guide/parts)
- [Noise](guide/noise)
- [Pulses, sweeps and units](guide/time)
- [What gets rejected, and big jobs](guide/rejected)
- [Numbers about states](guide/info): fidelity, entropy, entanglement
- [Noise as a map](guide/channel): what noise does to any state
- [Watching a system](guide/watch): detectors, clicks and feedback
- [Light that comes out](guide/optics): correlations, spectra, single photons
- [Baths with memory](guide/bath): noise with a spectrum and a temperature
- [Drives that repeat](guide/floquet): thousands of periods for the price of one
- [Many identical spins](guide/spins): as one small part
- [Pulse design and fits](guide/control): pulses that make a gate, and fits to data
- [Coming from QuTiP](guide/qutip)
- [A Bell test](guide/bell)
- [A Peres-Mermin square](guide/peres)
- [Every name](reference)
