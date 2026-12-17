# Light that comes out

`optics` is about the light that comes out: how it remembers itself, its colours, its clicks and its single photons.

```python
import qlay as q
from qlay import optics
```

Without `start`, everything begins in the steady state. A swept list gives one row per value, first in the answer.

## What the light remembers

### `corr(H, t, o, left=None, right=None, noise=None, start=None, wait=None, env=None)`

The mean of `left(0) o(t) right(0)`. With `wait`, the operators act that long after `start`. A list of waits gives `(wait, t)`.

```python run
import qlay as q
from qlay import optics
c = q.mode()
C = optics.corr(2 * c.n, [0, 1, 2], c.a.dag, right=c.a, noise=c.loss(1, thermal=0.5))
print(abs(C).round(3))
C = optics.corr(2 * c.n, [0, 1, 2], c.a.dag, right=c.a, noise=c.loss(1), start=c.ket(1), wait=[0, 1])
print(abs(C).round(3))
# prints
# [0.5   0.303 0.184]
# [[1.    0.607 0.368]
#  [0.368 0.223 0.135]]
```

### `g1(H, t, a, noise=None, start=None, env=None)`

`<a.dag(t) a(0)>` over the brightness: 1 at the start, then it fades as the light loses its phase.

```python run
import qlay as q
from qlay import optics
c = q.mode()
print(abs(optics.g1(2 * c.n, [0, 1, 2], c.a, c.loss(1, thermal=0.5))).round(3))
# prints
# [1.    0.607 0.368]
```

### `g2(H, t, a, noise=None, start=None, env=None)`

How likely a second photon is a time `t` after the first: 1 for a laser, 2 for heat, 0 for one atom.
In a sweep a value with no light to divide by, less than `1e-9` photons, gives `nan`. If no value has more, that is refused.

```python run
import qlay as q
from qlay import optics
c, A = q.mode(), q.qubit()
t = [0, 1, 5]
print(optics.g2(c.n, t, c.a, c.loss(1, thermal=0.5)).round(2))
print(optics.g2(0.01 * c.x, t, c.a, c.loss(1)).round(2))
print(optics.g2([0, 0.01] * A.x, t, A.a, A.loss(1)).round(2))
# prints
# [2.   1.37 1.01]
# [1. 1. 1.]
# [[ nan  nan  nan]
#  [0.   0.15 0.84]]
```

### `spectrum(H, w, a, noise=None, b=None, env=None)`

The light by frequency. A drive that goes straight through is a spike at `w = 0` and is left out.
`b` takes another operator in place of `a.dag`: the answer is about `<b(t) a(0)>`, so for the light of a qubit `A` against
that of `a` it is `b=A.a.dag`, with its `.dag`. Here a strong drive splits the light of a qubit in three (Mollow).

```python run
import qlay as q
from qlay import optics
A = q.qubit()
print(optics.spectrum(3 * A.x, [-6, -3, 0, 3, 6], A.a, A.loss(1)).round(3))
# prints
# [0.332 0.069 1.013 0.069 0.332]
```

For a curve of your own, such as a measured `<a.dag(t) a(0)>` at times `t` from 0, NumPy does it:
`2 * np.trapezoid(np.exp(-1j * np.outer(w, t)) * C, t).real`.

### Baths that remember: `env`

`corr`, `g1`, `g2` and `spectrum` take `env`, a bath or a list of them, as [`bath.run`](bath.md) does. Then what the operators do
to the system reaches what the bath remembers of it too, and the steady state is that of `bath.steady`. The answer is right to about
1e-4 of its size. `noise` goes on top.

A slow bath blurs a line into a bell. The same bath without its memory, as `bath.jumps`, makes the line far too wide. Here is what a
qubit of energy 2 takes up, so the light of `A.a.dag`, with its peak at `w = -2`:

```python run
import qlay as q
from qlay import bath, optics
A = q.qubit()
H, slow = 2 * A.n, bath.drude(0.5, 0.2, T=1).on(A.n)
w = [-5, -4, -3, -2, -1, 0, 1]
print(optics.spectrum(H, w, A.a.dag, A.loss(0.1), env=slow).round(2))
blind = A.loss(0.1) + bath.jumps(H, slow)
print(optics.spectrum(H + bath.shift(H, slow), w, A.a.dag, blind).round(2))
# prints
# [0.06 0.33 1.36 2.5  1.55 0.34 0.04]
# [0.27 0.32 0.36 0.39 0.39 0.36 0.32]
```

The other three, for a driven qubit whose light a bath disturbs:

```python run
import qlay as q
from qlay import bath, optics
A = q.qubit()
H, t, e = 0.5 * A.x, [0, 1, 5], bath.drude(0.2, 1, T=0.5).on(A.n)
print(abs(optics.corr(H, t, A.a.dag, right=A.a, noise=A.loss(1), env=e)).round(3))
print(abs(optics.g1(H, t, A.a, A.loss(1), env=e)).round(3))
print(optics.g2(H, t, A.a, A.loss(1), env=e).round(3))
# prints
# [0.301 0.232 0.097]
# [1.    0.768 0.323]
# [0.    0.464 1.003]
```

A spectrum with `env` is a run in time until the light has lost its phase, so a thin line takes long.

## Clicks and photons

### `counts(H, noise, seen, w=None, skew=False)`

Clicks per time, and how fast the variance of their number grows. Random clicks have both the same.
`seen` is the piece of the noise that clicks, and it stays in `noise` too.

- A list, `seen=[A.loss(1), B.loss(1)]`, gives a rate for each, and a table of spreads: between two, how fast they vary together.
- A sum, `seen=A.loss(1) + B.loss(1)`, counts both as one.
- `w=` gives the noise of the clicks at that frequency in place of the spread. A list of them comes last.
- `skew=True` adds a third number: how fast the lopsidedness (the third moment) grows. Random clicks have all three the same.

```python run
import qlay as q
from qlay import optics
c, A = q.mode(), q.qubit()
rate, spread = optics.counts(0.5 * A.x, A.loss(1), A.loss(1))
print(round(float(rate), 3), round(float(spread / rate), 3))
rate, spread = optics.counts(c.x, c.loss(1), c.loss(1))
print(round(float(rate), 3), round(float(spread / rate), 3))
rate, noise = optics.counts(0.5 * A.x, A.loss(1), A.loss(1), w=[0, 1, 100])
print((noise / rate).round(3))
print(round(float(optics.counts(0.5 * A.x, A.loss(1), A.loss(1), skew=True)[2]), 3))
rates, table = optics.counts(0.5 * A.x, [A.loss(1), A.loss(2)], [A.loss(1), A.loss(2)])
print(rates.round(3), table.round(3).tolist())
# prints
# 0.333 0.333
# 2.0 1.0
# [0.333 0.4   1.   ]
# -0.037
# [0.091 0.182] [[0.077, -0.027], [-0.027, 0.128]]
```

### `scatter(H, t, start, out, noise=None, n=1)`

`n` photons, and no more, leave through `out` at given times. What `noise` is decides what you get:

- `noise=None`: the amplitude, for parts that all end in `ket(0)`. `abs(f)**2` is the chance per time. It is refused where more
  than 0.001 is still left at the last time.
- `noise=[]`, or any noise: that chance per time itself, wherever the parts end. `out` is a loss already, so leave it out of `noise`.

Here a pulse that turns a qubit once round sends two photons more often than one. Then a drive that never stops.

```python run
import numpy as np
import qlay as q
from qlay import optics
A = q.qubit()
t = np.linspace(0, 12, 121)
H = 2 * np.pi * q.gauss(1, 0.2) * A.x / np.sqrt(8 * np.pi * 0.2**2)
one = optics.scatter(H, t, A.ket(0), A.loss(1))
two = optics.scatter(H, t, A.ket(0), A.loss(1), n=2)
print(one.shape, round(float(np.trapezoid(abs(one) ** 2, t)), 2))
print(two.shape, round(float(np.trapezoid(np.trapezoid(abs(two) ** 2, t), t) / 2), 2))
t = np.linspace(0, 3, 121)
p = optics.scatter(A.x, t, A.ket(0), A.loss(1), noise=[])
print(round(float(np.trapezoid(p, t)), 3))
# prints
# (121,) 0.07
# (121, 121) 0.17
# 0.445
```
