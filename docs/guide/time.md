# Pulses, sweeps and units

A number may change with time: `q.t`, `q.sin`, `q.cos`, `q.gauss(t0, s)`, or measured values with `q.data(times, vals)`.

```python run
import qlay as q
A = q.qubit()
r = q.run(q.gauss(5, 1) * A.x, t=10, start=A.ket(0))
print(round(float(r.mean(A.n)[-1]), 3))
```

A square pulse is a difference of two `q.step`s: on from 1 us to 3 us, here a pi pulse.

```python run
import qlay as q
A = q.qubit()
H = (q.step(1 * q.us) - q.step(3 * q.us)) * 0.125 * q.MHz * A.x
r = q.run(H, t=4 * q.us, start=A.ket(0))
print(r.mean(A.n)[[0, -1]].round(3))       # 0 before the pulse, 1 after
```

A drive that repeats for very long has its own page: [drives that repeat](floquet).

A number may also be a list. One plain list just works. For two or more, use `q.sweep`: two sweeps give every combination.

```python run
import qlay as q
c = q.mode()
k = q.sweep([0.1, 0.5], "k")
g = q.sweep([0.0, 0.2], "g")
r = q.run(0, t=5, start=c.ket(3), noise=[c.loss(k), c.gain(g)])
print(r.mean(c.n).shape)        # swept axes first, time last
print(r[1].mean(c.n).shape)     # r[i] fixes the first sweep
```

The whole evolution as a gate: `q.propagator(H, t)`.

```python run
import qlay as q
A = q.qubit()
U = q.propagator(0.5 * A.x, 3.1416)           # a pi pulse
print(round(float((U * A.ket(0)).mean(A.n)), 3))
# prints
# 1.0
```

Draw a sweep with `plot.lines`: one line per swept value.

```python run
import qlay as q
from qlay import plot
c = q.mode()
r = q.run(0, t=5, start=c.coherent(2), noise=c.loss([0.1, 0.5, 1.0]))
plot.lines(r, c.n).savefig("sweep.png")
```

Units: `q.GHz q.MHz q.kHz q.ns q.us q.ms q.mK`, and the energies `q.meV q.eV q.J`. A frequency such as `50*q.kHz` holds its own 2 pi. A rate such as `1/(80*q.us)` has none. Divide by a unit to get a plain number.

```python run
import qlay as q
A = q.qubit()
# 2 pi x 2 MHz for 0.125 us is a pi pulse: the qubit flips, a little less with T1 and T2 loss
r = q.run(2 * q.MHz * A.x, t=0.125 * q.us, start=A.ket(0), noise=A.noise(80 * q.us, 100 * q.us))
print(round(float(r.mean(A.n)[-1]), 3))   # close to 1
print(round(float((r.t / q.ns)[-1])))     # the times in ns

e = q.eig(q.transmon(EJ=20 * q.GHz, EC=0.25 * q.GHz).H)
print(round(float((e[1] - e[0]) / q.GHz), 2))
# prints
# 0.999
# 125
# 6.06
```
