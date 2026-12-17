# Baths with memory

```python
from qlay import bath
```

`noise=` forgets at once. A real bath has a spectrum, a temperature and a memory. First make the bath, then say what it is
felt through: `bath.drude(0.1, 1, T=1).on(A.x)` adds `A.x * B` to `H`, with `B` the bath's noise.
Numbers have no unit, or all have one: `5*q.GHz` with `T=20*q.mK`. `T=0` works.

Each bath shows what it is:

- `e.density(w)`: how strongly it is felt at energy `w`, at any temperature.
- `e.spectrum(w)`: how fast it takes up energy `w`. Below 0, how fast it gives it. Their ratio is set by the temperature.
- `e.corr(t)`: its memory, `C(t)`.
- `e.fit(n)`: the same bath as `n` exponentials in time. It says how far off `spectrum` is at worst, and refuses a bad fit. Runs
  do this by themselves. `e.fit(n).terms` gives them as lists `c, v`.

## `ohmic(k, cut, s=1, T=0)`

`J(w) = k w (w/cut)**(s-1) exp(-w/cut)`. A resistor has `s=1`.

```python run
from qlay import bath
e = bath.ohmic(0.1, 5, T=0.5)
print(e.density(1.0).round(4))
print(e.spectrum([-1, 1]).round(4))
# prints
# 0.0819
# [0.0256 0.1894]
```

## `drude(k, cut, T)`

`J(w) = 2 k cut w / (w**2 + cut**2)`. Its memory fades as `exp(-cut t)`. `k` is the reorganisation energy.

```python run
import qlay as q
from qlay import bath
e = bath.drude(0.1 * q.GHz, 2 * q.GHz, T=20 * q.mK)
print(e.fit(4))
print(round(e.spectrum(1 * q.GHz) / e.spectrum(-1 * q.GHz), 2))
# prints
# drude bath, 4 exponentials, off by 0.02 of its peak
# 11.02
```

## `under(k, w0, width, T)`

A damped mode at `w0`: `J(w) = 2 k w0**2 width w / ((w0**2 - w**2)**2 + width**2 w**2)`.

```python run
from qlay import bath
e = bath.under(0.1, w0=1, width=0.2, T=0)
print(e.density([0.5, 1, 2]).round(3))
# prints
# [0.035 1.    0.009]
```

## `lorentz(k, w0, width, T, mu=0)`

A bath of fermions, such as a metal lead filled up to `mu`. Couple it with the operator that takes a particle out, `f.a`.
`spectrum` and `corr` have two rows: for a particle that comes in, and for one that leaves.

```python run
from qlay import bath
e = bath.lorentz(0.5, w0=0, width=10, T=0.1, mu=0.2)
print(e.spectrum([0, 0.2, 0.4]).round(3))
# prints
# [[0.44 0.25 0.06]
#  [0.06 0.25 0.44]]
```

## `custom(w=None, density=None, t=None, corr=None, T=None, mu=None, spectrum=None)`

Your own points: `w, density, T`, or `w, spectrum`, or `t, corr`. With `mu` it is a bath of fermions. Points of `corr` lie
close enough to show each wave. Points go on until the curve has died out.

```python run
import numpy as np
from qlay import bath
w = np.linspace(0, 10, 100)
e = bath.custom(w, 0.1 * w * np.exp(-w), T=0.5)
print(e.fit(9))
t = np.linspace(0, 20, 200)
print(bath.custom(t=t, corr=0.1 * np.exp(-t) * np.cos(2 * t)))
# prints
# custom bath, 8 exponentials, off by 0.004 of its peak
# custom bath, 2 exponentials, off by 1e-15 of its peak
```

## `exps(c, v, hole=None)`

`C(t)` as a sum of `c exp(-v t)`. With `hole=(c, v)` it is a bath of fermions: `c, v` for one that comes in, `hole` for one that
leaves.

```python run
from qlay import bath
e = bath.exps([0.1, 0.02], [1, 0.5])
print(e.corr([0, 1, 2]).real.round(4))
# prints
# [0.12   0.0489 0.0209]
```

## `run(H, t, start=None, env=None, noise=None, method="heom", depth=None, tol=1e-4, track=None, check=True, keep=False)`

As `q.run`, with baths in `env`. One or a list.

```python run
import qlay as q
from qlay import bath
A = q.qubit()
H = 0.5 * A.z + 0.3 * A.x
cold = bath.drude(0.2, 1, T=0.5).on(A.x)
r = bath.run(H, [0, 2, 4, 8], A.ket(1), cold)
print(r.mean(A.z).round(3))
# prints
# [-1.    -0.481 -0.607 -0.595]
```

Which method?

- `"heom"` for a strong link, or a bath that remembers for long. It is right to `tol` at any strength, and slow for long runs: it
  warns first when it may take minutes. How deep the memory goes is found by itself; `depth=4` sets it.
- `"lindblad"` for a weak bath that forgets fast, above all in long runs. It is quick, and no chance falls below 0.
- `"redfield"` for the same baths. As quick. Chances a little below 0 can come out, and then it warns.

For the last two the error is that of the method, and `tol` does not bound it. Compare one short run with `"heom"`.

`r.err` is how far off the answer may be, the fit of the bath counted in. Where `tol` is out of reach, `"heom"` gives what it has
and warns; an answer that may be more than 0.01 off is refused.

`start=r` goes on from a run with all that the baths remember. `start=r.last` starts with a fresh bath.

`keep=True` keeps the parts of the memory, for `"heom"`. `r.memory` is `{counts: array (times, D, D)}`. `counts` has one whole
number for each entry of `r.terms`, which is the bath's place in `env`, the operator, and `v`. All 0 is the state itself. The
parts with a single 1 add up to the trace of `B` over the bath, so they give the energy in the link, the mean of `A.x * B`:

```python run
import numpy as np
import qlay as q
from qlay import bath
A = q.qubit()
e = bath.drude(0.2, 1, T=5).fit(3)
r = bath.run(0.5 * A.z, [0, 2, 4, 8], A.ket(1), e.on(A.x), keep=True)
for place, o, v in r.terms:
    print(place, o, round(v.real, 2))
link = sum(x for n, x in r.memory.items() if sum(n) == 1)
print(np.trace(link @ A.x.matrix(), axis1=1, axis2=2).real.round(3))
# prints
# 0 A.x 1.0
# 0 A.x 31.53
# 0 A.x 97.5
# [ 0.    -0.441 -0.407 -0.399]
```

A bath of fermions has each `v` twice, for `f.a` and `f.a.dag`. Parts too small to matter are left out, and `r.save` leaves out
all of them.

A rate may fall below 0 here, as when a bath gives back what it took. Rates that no bath could have are refused.

```python run
import numpy as np
import qlay as q
from qlay import bath
A = q.qubit()
t = np.linspace(0, 6, 4)
r = bath.run(0.5 * A.z, t, A.h * A.ket(0), noise=A.dephase(q.sin(q.t)))
print(abs(r.mean(A.a)).round(3))
# prints
# [0.5   0.121 0.096 0.48 ]
```

## `steady(H, env, noise=None, method="heom", depth=None, tol=1e-4)`

Where it settles.

```python run
import qlay as q
from qlay import bath
A = q.qubit()
H = 0.5 * A.z + 0.3 * A.x
for m in ("heom", "redfield", "lindblad"):
    s = bath.steady(H, bath.drude(0.05, 2, T=0.5).on(A.x), method=m)
    print(m, round(float(s.mean(A.z)), 3))
# prints
# heom -0.683
# redfield -0.705
# lindblad -0.706
```

## `jumps(H, coupling)` and `shift(H, coupling)`

What `method="lindblad"` runs, for a fixed `H`: the universal Lindblad equation as noise for `q.run`, and the small shift that the
bath adds to `H`.

```python run
import qlay as q
from qlay import bath
A = q.qubit()
H, e = 0.5 * A.z + 0.3 * A.x, bath.drude(0.05, 2, T=0.5).on(A.x)
r = q.run(H + bath.shift(H, e), 50, A.ket(1), noise=bath.jumps(H, e))
print(round(float(r.last.mean(A.z)), 3))
# prints
# -0.703
```

## `table(H, coupling)`

What `method="redfield"` runs, for a small fixed `H`: the Bloch-Redfield equation as one array `R`, with
`d rho/dt = R @ rho.ravel()`.

```python run
import numpy as np
import qlay as q
from qlay import bath
A = q.qubit()
R = bath.table(0.5 * A.z, bath.drude(0.05, 2, T=0.5).on(A.x))
print(R.real.round(3))
# prints
# [[-0.093  0.     0.     0.013]
#  [ 0.    -0.053  0.053  0.   ]
#  [ 0.     0.053 -0.053  0.   ]
#  [ 0.093  0.     0.    -0.013]]
```

## `current(r, coupling)`

What flows into a bath: energy, or particles for a bath of fermions. At every time of a run, or in a steady state.

```python run
import qlay as q
from qlay import bath
f = q.fermion()
left = bath.lorentz(0.3, 0, 5, T=0.1, mu=0.5).on(f.a)
right = bath.lorentz(0.3, 0, 5, T=0.1, mu=-0.5).on(f.a)
s = bath.steady(0.1 * f.n, [left, right])
print(round(float(bath.current(s, left)), 4), round(float(bath.current(s, right)), 4))
# prints
# -0.0953 0.0953
```

## `memory(states, t)`

Learns from short runs what the bath remembers, and carries them on to a late time for nearly nothing. Give runs from as many
different starts as `D**2`, four for a qubit, on the same even times, with an `H` that stays fixed. Runs too short for the bath to
forget are refused, with the time they need.

```python run
import numpy as np
import qlay as q
from qlay import bath
A = q.qubit()
H, e = 0.5 * A.z + 0.3 * A.x, bath.drude(0.1, 1, T=0.5).on(A.x)
starts = [A.ket(0), A.ket(1), A.rx(np.pi / 2) * A.ket(0), A.ry(np.pi / 2) * A.ket(0)]
short = [bath.run(H, np.linspace(0, 8, 33), s, e) for s in starts]
r = bath.memory(short, 100)
print(r[1].mean(A.z)[[0, 32, 400]].round(3))
# prints
# [-1.    -0.606 -0.654]
```
