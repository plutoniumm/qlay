# Pulse design and fits

```python
from qlay import control
```

## `pulse(H, drives, goal, t, start=None, steps=100, most=None, noise=None, tol=0.001, seed=0)`

Finds how to drive a system so that it makes a gate or a state. `H` is the energy without drives.
`most` is the largest size of a drive. The answer holds `H`, with the drives in it, ready for `q.run`.

```python run
import qlay as q
from qlay import control
A = q.qubit()
p = control.pulse(0.3 * A.z, [A.x], A.x, t=3, most=2)
r = q.run(p.H, t=3, start=A.ket(0))
print(p.fidelity > 0.999, round(float(r.mean(A.n)[-1]), 2))
# prints
# True 1.0
```

The goal is a gate, or the state to end in. Parts it does not name may end anywhere. Here a cavity gets one photon
through its qubit:

```python run
import qlay as q
from qlay import control
A, c = q.qubit(), q.mode()
H = c.a.dag * A.a + c.a * A.a.dag
p = control.pulse(H, [A.x, A.y], c.ket(1), t=6)
r = q.run(p.H, t=6, start=A.ket(0))
print(round(float(r.mean(c.n)[-1]), 2))
# prints
# 1.0
```

On a part with more levels, a gate is 0 on the levels you do not ask about. A transmon flips from 0 to 1, with
nothing left in level 2:

```python run
import numpy as np
import qlay as q
from qlay import control
T = q.transmon(EJ=20 * q.GHz, EC=0.25 * q.GHz, dim=5)
e = q.eig(T.H)
H = T.H - (e[1] - e[0]) * T.n            # in the frame that turns with the drive
flip = np.zeros((5, 5))
flip[0, 1] = flip[1, 0] = 1
drives = [T.a + T.a.dag, 1j * (T.a.dag - T.a)]
p = control.pulse(H, drives, q.op(flip, T), t=10 * q.ns, most=100 * q.MHz)
r = q.run(p.H, t=10 * q.ns, start=T.ket(0))
print(np.diag(r.last.rho).real.round(2)[:3])
# prints
# [0. 1. 0.]
```

A goal out of reach gives a warning that says how close it came. The pulse is still there to use.

```python run
import warnings
import qlay as q
from qlay import control
A = q.qubit()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    p = control.pulse(0, A.x, A.x, t=1, most=1)
print(w[0].message)
# prints
# The best pulse found meets the goal with fidelity 0.8054, under the 0.999 asked for. Give it a longer t, a higher most, more steps or other drives.
```

## `Pulse`

What `pulse` gives back: `H`, `drives` (one curve each, 0 after the pulse), `values` (their heights, one per step),
`fidelity` and `plot()`. The fidelity is worked out by `q.run`, with the `noise` when you gave some.

```python run
import qlay as q
from qlay import control
A, B = q.qubit(), q.qubit()
H = 0.5 * q.MHz * A.z * B.z
p = control.pulse(H, [A.x, A.y, B.x, B.y], q.cz(A, B), t=1 * q.us, noise=A.loss(1 / (50 * q.us)))
print(round(p.fidelity, 2), len(p.drives), len(p.values[0]))
p.plot().savefig("pulse.png")
# prints
# 0.99 4 100
```

## `fit(model, x, y, guess, low=None, high=None)`

Finds the values that bring `model(x, *values)` closest to what you measured. `model` is any function of yours.
`guess` is a first guess for each value, with its unit. A model that calls `q.run` starts at the first time in `x`.

```python run
import numpy as np
import qlay as q
from qlay import control
A = q.qubit()
t = np.linspace(0, 60, 30) * q.us
y = np.exp(-np.linspace(0, 60, 30) / 20) + 0.02 * np.random.default_rng(0).normal(size=30)

def model(t, T1):
    return q.run(0, t, start=A.ket(1), noise=A.loss(1 / T1)).mean(A.n)

f = control.fit(model, t, y, guess=30 * q.us)
print(f)
# prints
# Fit: T1 = 19.7518 ± 0.21 us
```

## `Fit`

What `fit` gives back: `values` in the order of `guess`, and `errors`, one standard error of each, both with units.

```python run
import numpy as np
from qlay import control
x = np.linspace(0, 10, 50)
y = 3 * x + 1 + 0.1 * np.random.default_rng(0).normal(size=50)
f = control.fit(lambda x, a, b: a * x + b, x, y, guess=[1, 0], low=[0, None])
a, b = f.values
print(round(a, 2), round(b, 2), np.round(f.errors, 3))
# prints
# 3.01 0.95 [0.004 0.024]
```
