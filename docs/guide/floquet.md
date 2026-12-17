# Drives that repeat

```python
from qlay import floquet
```

For an `H` that repeats every `T`, as under a steady drive. A wrong `T` is refused.

## `modes(H, T)`

The states that come back after every `T`. `m.e` holds their energies, within `pi/T` of 0, and `m.at(t)` the states at time `t`.
A list in `H` gives one row of energies per value. A mode needs a size, as `q.mode(dim=20)`.
Modes that share photons, from `q.modes`, work only where `H` adds none to them: else the top energies would be wrong, and it is refused.

```python run
import numpy as np
import qlay as q
from qlay import floquet
A = q.qubit()
w = 2.0
H = 0.5 * A.z + 1.5 * q.cos(w * q.t) * A.x
m = floquet.modes(H, T=2 * np.pi / w)
print(m.e.round(4))
print(round(float(m.at(0.5)[0].mean(A.z)), 3))
# prints
# [-0.2253  0.2253]
# -0.116
```

`m.rates(env)` tells how often a bath makes the system hop, per time: `[a, b]` is from mode `b` to mode `a`.

A pulse has to be written out for each round: for two rounds here, and in `run` for all of them.
For very many rounds, `q.exp(k * q.cos(w * q.t) - k)` is a short kick every `2*pi/w`, with width `1/(w * sqrt(k))`.

```python run
import numpy as np
import qlay as q
from qlay import floquet
A = q.qubit()
kicks = sum(q.gauss(3 * k, 0.05) for k in range(3))
square = sum(q.step(3 * k + 1) - q.step(3 * k + 2) for k in range(2))
for f in (4 * kicks, 0.5 * square):
    print(floquet.modes(0.5 * A.z + f * A.x, T=3).e.round(4))
# prints
# [-0.5052  0.5052]
# [-0.5155  0.5155]
```

## `run(H, t, start=None, T=None, noise=None, env=None, tol=1e-4)`

As `q.run`, for many periods. It works one period out and takes powers of it, so 10,000 periods cost little more than one.

```python run
import numpy as np
import qlay as q
from qlay import floquet
A = q.qubit()
w = 5 * q.GHz
H = w * A.n + 2 * q.MHz * q.cos(w * q.t) * A.x
r = floquet.run(H, [0, 1, 2] * q.us, A.ket(0), T=2 * np.pi / w, noise=A.loss(1 / (5 * q.us)))
print(r.mean(A.n).round(3))
# prints
# [0.   0.07 0.13]
```

`env` is a bath with a spectrum, on an operator, or a list of them: anything with `.op` and `.spectrum(w)`, as from `qlay.bath`.
`spectrum(w)` is how strongly the bath takes up energy `w`, and `spectrum(-w)` how strongly it gives it back.
This is the Floquet-Markov equation. It holds for a bath that is weak and forgets fast.
It leaves out how far the bath shifts the energies. That grows with the bath's `cut`, and counts at a sharp resonance: add it as `H + bath.shift(H0, e)`, with `H0` what is left of `H` without the drive.
Hops of the same energy act together. QuTiP's `fmmesolve` keeps them apart, so there superpositions of modes fade at another rate.

```python run
import numpy as np
import qlay as q
from qlay import floquet
A = q.qubit()

class Cold:                      # a bath at T = 0: it only takes energy
    op = A.x
    def spectrum(self, w):
        return 0.05 * np.maximum(w, 0)

H = 0.5 * A.z + 1.5 * q.cos(2 * q.t) * A.x
r = floquet.run(H, [0, 10, 1000], A.ket(0), T=np.pi, env=Cold())
print(r.mean(A.z).round(3))
# prints
# [ 1.    -0.437  0.01 ]
```

## `steady(H, noise=None, T=None, t=None, tol=1e-4, env=None)`

The round that noise, or a bath as in `run`, settles in, over one `T` or at the times `t`. It is a result, as from `q.run`. Average it for the mean over a round.
Weak noise takes no longer than strong noise.

```python run
import numpy as np
import qlay as q
from qlay import floquet
c = q.mode()
H = 0.8 * c.n + 0.1 * c.n * c.n + 0.3 * q.cos(q.t) * (c.a + c.a.dag)
r = floquet.steady(H, c.loss(0.1), T=2 * np.pi)
n = r.mean(c.n)
print(round(float(n[0]), 3), round(float(n[25]), 3), round(float(n[:-1].mean()), 3))
# prints
# 1.441 1.21 1.325
```
