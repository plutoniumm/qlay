# Reference

Every public name of `qlay`, grouped by what you want to do.
Each example runs alone. What it prints is shown under it.

```python
import qlay as q
```

Rules that hold everywhere:

- `hbar = 1`. Energies and rates are in the same unit as 1 / time.
- Index 0 is the ground state. For a spin, index 0 is `m = +j`.
- A bad input raises `q.PhysicsError` with a plain message.

## Parts

A part is one thing in your system. It makes its own operators and states.
Every part takes `name=`. Two parts with the same name are the same part.

```python run
import qlay as q
A = q.qubit(name="A")
B = q.qubit(name="A")
print(A == B)
# prints
# True
```

| Part | Operators |
| --- | --- |
| mode | `a`, `n = a†a`, `x = (a + a†)/sqrt(2)`, `p = -i(a - a†)/sqrt(2)` |
| qubit | `a = \|0><1\|`, `n = \|1><1\|`, `x` `y` `z` (Pauli, `z = 1 - 2n`) |
| qudit | `a` and `n` as for a mode, cut at `d` |
| spin | `jx` `jy` `jz` `jp` `jm` |
| fermion | `a`, `n`. Earlier fermions add a `1 - 2n` sign. |
| transmon | `H`, `charge`, `a`, `n` (by level) |

`.dag` works on every operator.
A qubit's `A.t` is the T gate. `q.t` is time.

### `mode(name=None, dim=None)`

A harmonic oscillator. `dim=None` means qlay picks the size.

```python run
import qlay as q
c = q.mode(dim=5)
print(c.dim)
print(c.ket(2).mean(c.n))
# prints
# 5
# 2.0
```

### `modes(n, most, name=None)`

`n` modes that share at most `most` photons. For many modes with few photons: 20 modes with one photon take 21 levels, not a million.
Each one works as a `mode`: its operators, `ket`, `coherent`, `thermal`, `D`, `S` and noise. Those you give no state are empty.

```python run
import qlay as q
a, b, c = q.modes(3, most=2)
H = a.a.dag * b.a + a.a * b.a.dag + b.a.dag * c.a + b.a * c.a.dag
r = q.run(H, t=[0, 1, 2], start=a.ket(1) * c.ket(1), noise=b.loss(0.1))
print(r.dims, r.mean(b.n).round(3))
print(r.part(a).mean(a.n).round(3), r.measure(shots=3))
# prints
# [10] [0.    0.928 0.086]
# 0.905 {'110': 1, '101': 2}
```

What needs more photons than that is refused, never cut in silence.

```python run
import qlay as q
a, b = q.modes(2, most=2)
try:
    a.ket(2) * b.ket(1)
except q.PhysicsError as e:
    print(e)
# prints
# a, b (most=2 photons in q.modes) would need to hold about 3 here. Give most=3 or more.
```

### `qubit(name=None)`

Two levels. `z` is +1 on the ground state.

```python run
import qlay as q
A = q.qubit()
print(A.dim, A.ket(1).mean(A.z))
# prints
# 2 -1.0
```

### `qudit(d, name=None)`

`d` levels, with `a` and `n` like a mode.

```python run
import qlay as q
d = q.qudit(3)
print(d.dim, d.ket(2).mean(d.n))
# prints
# 3 2.0
```

### `spin(j, name=None)`

Spin `j`: `2j + 1` levels. `j` can be 1/2, 1, 3/2, ...

```python run
import qlay as q
S = q.spin(1)
print(S.dim)
print(S.ket(0).mean(S.jz))
# prints
# 3
# 1.0
```

### `fermion(name=None)`

A fermion mode, two levels.

```python run
import qlay as q
f = q.fermion()
print(f.ket(1).mean(f.n))
# prints
# 1.0
```

### `transmon(EJ, EC, ng=0, name=None, dim=10, flux=0)`

`H = 4 EC (charge - ng)^2 - EJ cos(phase)`, lowest energy removed.
`EJ` can be a `q.sweep`.

```python run
import qlay as q
T = q.transmon(EJ=20, EC=0.25)
e = q.eig(T.H)
print(round(float(e[1] - e[0]), 2))
# prints
# 6.06
```

`flux`, in flux quanta, makes `EJ` into `EJ |cos(pi flux)|`. A list sweeps it, and it may change with time.
Then the levels stay those of flux 0. Far from 0 that takes more of them: `q.run` says when, and `dim=20` helps.

```python run
import qlay as q
T = q.transmon(20, 0.25, flux=[0, 0.1, 0.2])
e = q.eig(T.H, k=2)
print((e[:, 1] - e[:, 0]).round(2))
T = q.transmon(20 * q.GHz, 0.25 * q.GHz, flux=0.1 * q.gauss(5 * q.ns, 1 * q.ns))
r = q.run(T.H, t=10 * q.ns, start=T.ket(1))
print(r.mean(T.n)[-1].round(3))
# prints
# [6.06 5.91 5.43]
# 1.0
```

## States

A state always holds `V` with `rho = V V†`. A pure state has one column.

### `ket(k)`

Level `k` of a part.

```python run
import qlay as q
c = q.mode()
psi = c.ket(3)
print(psi.mean(c.n))
# prints
# 3.0
```

### `coherent(alpha)`

A mode state. Its mean photon number is `|alpha|^2`.
`alpha` can be a list: that makes a swept state.

```python run
import qlay as q
c = q.mode()
psi = c.coherent(2)
print(round(float(psi.mean(c.n)), 2))
# prints
# 4.0
```

### `coherent(theta, phi=0)`

On a spin: it points at angle `theta` from +z, and `phi` around z. One of them can be a list.

```python run
import qlay as q
import numpy as np
S = q.spin(2)
psi = S.coherent(np.pi / 2, [0, np.pi / 2])
print(psi.mean(S.jx).round(3) + 0, psi.mean(S.jy).round(3) + 0)
# prints
# [2. 0.] [0. 2.]
```

### `thermal(nth=None, T=None, w=None)`

A heat-bath state. Give `nth` photons, or a temperature `T` and frequency `w`.
On a qubit it is where `loss` with `thermal=nth` settles.

```python run
import qlay as q
c = q.mode()
rho = c.thermal(0.5)
print(round(float(rho.mean(c.n)), 2))
# prints
# 0.5
```

```python run
import qlay as q
c = q.mode()
rho = c.thermal(T=50 * q.mK, w=5 * q.GHz)
print(round(float(rho.mean(c.n)), 3))
# prints
# 0.008
```

```python run
import qlay as q
A = q.qubit()
print(round(float(A.thermal(0.25).mean(A.n)), 2))
# prints
# 0.17
```

### `state(array, *parts)`

A vector or a density matrix. It is checked, never rescaled.

```python run
import numpy as np
import qlay as q
A = q.qubit()
psi = q.state(np.array([1, 1]) / np.sqrt(2), A)
print(round(float(psi.mean(A.x)), 3))
rho = q.state([[0.5, 0], [0, 0.5]], A)
print(round(float(rho.mean(A.n)), 3))
# prints
# 1.0
# 0.5
```

```python run
import qlay as q
A = q.qubit()
try:
    q.state([1, 1], A)
except q.PhysicsError as e:
    print(e)
# prints
# This state's total chance is 2, not 1. Divide it by its length, v / np.linalg.norm(v).
```

### `*` and `+`

`*` joins states of other parts. `+` is a superposition, rescaled to total chance 1.

```python run
import qlay as q
A, B = q.qubit(), q.qubit()
psi = A.ket(1) * B.ket(0)
print(psi.dims, psi.mean(A.n), psi.mean(B.n))
# prints
# [2, 2] 1.0 0.0
```

```python run
import qlay as q
A = q.qubit()
psi = A.ket(0) + A.ket(1)
print(psi.mean(A.x))
# prints
# 0.9999999999999998
```

### `mean(o)` and `var(o)`

Mean and variance of an operator. A swept state gives its axis first.

```python run
import qlay as q
c = q.mode()
psi = c.coherent(2)
print(round(float(psi.var(c.n)), 2))
# prints
# 4.0
```

### `part(*parts)`

Keeps some parts and traces out the rest.

```python run
import qlay as q
A, B = q.qubit(), q.qubit()
psi = q.cx(A, B) * A.h * (A.ket(0) * B.ket(0))
rho = psi.part(A)
print(rho.mean(A.z))
# prints
# 0.0
```

### `rho`

The density matrix, `(D, D)`, or one per value of a sweep. A mixture is a sum of them, made a state with `q.state`.
A state too big to hold its density matrix in memory says so.

```python run
import qlay as q
A = q.qubit()
a, b = A.ket(0), A.h * A.ket(0)
mix = q.state(0.3 * a.rho + 0.7 * b.rho, A)
print(b.rho.round(2).real)
print(round(float(mix.mean(A.n)), 2))
# prints
# [[0.5 0.5]
#  [0.5 0.5]]
# 0.35
```

### `measure(ops=None, shots=1000, seed=0, povm=None)`

Random readouts. No `ops`: the level of every part, as `{"01": count}`.
With `ops`: one operator, as `{1.0: count}`, or a list of them one after another, as `{(1.0, -1.0): count}`.

```python run
import qlay as q
A, B = q.qubit(), q.qubit()
psi = q.cx(A, B) * A.h * (A.ket(0) * B.ket(0))
print(psi.measure(shots=1000))
print(psi.measure(A.z, shots=1000))
print(psi.measure([A.z, B.z], shots=1000))
# prints
# {'00': 521, '11': 479}
# {-1.0: 521, 1.0: 479}
# {(-1.0, -1.0): 521, (1.0, 1.0): 479}
```

`povm`: any measurement nature allows, one operator per outcome. Its mean is the outcome's chance, and together they must add up to 1.

```python run
import qlay as q
A = q.qubit()
hit = 0.8 * A.n  # a detector that misses one in five
print(A.ket(1).measure(povm=[hit, 1 - hit]))
# prints
# {0: 824, 1: 176}
```

### `wigner(part=None, x=None, p=None)`

The Wigner numbers of a mode, shape `(len p, len x)`. Rows are `p`, columns are `x`.
Default grid: -6 to 6 in 121 steps. They add up to 1 over `dx dp`.

```python run
import qlay as q
c = q.mode()
W = c.coherent(1).wigner(c)
print(W.shape)
# prints
# (121, 121)
```

```python run
import qlay as q
import numpy as np
c = q.mode()
x = np.linspace(-3, 3, 5)
print(c.ket(0).wigner(c, x, x).round(2))
# prints
# [[0.   0.   0.   0.   0.  ]
#  [0.   0.   0.03 0.   0.  ]
#  [0.   0.03 0.32 0.03 0.  ]
#  [0.   0.   0.03 0.   0.  ]
#  [0.   0.   0.   0.   0.  ]]
```

A qubit or a spin `j` has its picture on a ball. Give angles, as `s.wigner(S, theta, phi)`: the shape is `(len phi, len theta)`.
Left out, they are 121 from 0 to pi and 121 from 0 to 2 pi. The numbers are those of QuTiP's `spin_wigner`:
over the ball they add up to the square root of `4 pi / (2j + 1)`.

```python run
import qlay as q
A = q.qubit()
print(A.ket(0).wigner(A, [0, 1.57, 3.14], 0).round(2))
print(A.ket(0).husimi(A, [0, 1.57, 3.14], 0).round(2))
# prints
# [[ 0.54  0.2  -0.15]]
# [[1.  0.5 0. ]]
```

### `husimi(part=None, x=None, p=None)`

The Husimi Q numbers of a mode, `<alpha| rho |alpha> / pi` with `alpha = (x + i p) / sqrt 2`, laid out as `wigner`.
Never below 0. They add up to 1 over `dx dp`. Results and `plot.husimi` have it too.
For a qubit or a spin, `s.husimi(S, theta, phi)` is the chance, 0 to 1, to find it pointing that way, as QuTiP's
`spin_q_function`. Over the ball it adds up to `4 pi / (2j + 1)`.

```python run
import qlay as q
c = q.mode()
Q = c.coherent(1).husimi(c)
print(Q.shape, round(float(Q.max()), 3))
# prints
# (121, 121) 0.159
```

### `wave(part, x)`

The wave function of one mode of a pure state, at the `x` you give: the same `x` as `c.x` and `wigner`. `abs(w)**2` adds up to 1 over `dx`.
For two modes give two of each: the shape is then `(len y, len x)`. Results have it too.
A mixed state has no wave function, nor has a mode tied to other parts: both are refused. `wigner` draws them.

```python run
import qlay as q
import numpy as np
c, d = q.mode(), q.mode()
x = np.linspace(-8, 8, 161)
w = (c.coherent(2) + c.coherent(-2)).wave(c, x)
print(w.shape, round(float((abs(w)**2).sum() * 0.1), 6))
pair = c.ket(0) * d.ket(1) + c.ket(1) * d.ket(0)
print(pair.wave((c, d), (x, [0, 1])).shape)
# prints
# (161,) 1.0
# (2, 161)
```

### `plot()`

Draws the state. Gives a matplotlib figure.

```python run
import qlay as q
c = q.mode()
fig = c.coherent(2).plot()
fig.savefig("coherent.png")
print(type(fig).__name__)
# prints
# Figure
```

## Operators and gates

Operators add, subtract and multiply, and take numbers and `q.t`. `*` is the product.
An operator times a state applies it.

### `op(matrix, *parts)`

Your own operator, from a matrix, on the given parts.

```python run
import qlay as q
import numpy as np
A = q.qubit()
X = q.op(np.array([[0, 1], [1, 0]]), A)
print(A.ket(0).mean(X), A.x.dag is not None)
# prints
# 0.0 True
```

### `matrix(dim=None)`

The operator's matrix, parts in the order of `.parts`, the first slowest. A mode with no size of its own takes `dim` levels.
With a unit, it is in that unit: divide by one, as in `H.matrix() / q.GHz`.

```python run
import qlay as q
A, c = q.qubit(), q.mode()
print(A.x.matrix().real)
print(c.a.matrix(dim=3).round(3).real)
# prints
# [[0. 1.]
#  [1. 0.]]
# [[0.    1.    0.   ]
#  [0.    0.    1.414]
#  [0.    0.    0.   ]]
```

### Sums and products

Build `H` from the part operators.

```python run
import qlay as q
c = q.mode()
H = 2 * c.n + 0.5 * (c.a + c.a.dag)
print(type(H).__name__, len(H.parts))
# prints
# Op 1
```

### `exp(x)`

An operator gives a gate. A number or `q.t` gives a number that changes with time.
It takes no lists and nothing that changes with time, for an operator.

```python run
import qlay as q
import numpy as np
A = q.qubit()
U = q.exp(-1j * np.pi / 2 * A.x)
print(round(float((U * A.ket(0)).mean(A.n)), 3))
# prints
# 1.0
```

### `D(alpha)` and `S(r)`

Displace and squeeze a mode. Single numbers only.

```python run
import qlay as q
c = q.mode()
psi = c.D(1.5) * c.ket(0)
print(round(float(psi.mean(c.n)), 2))
# prints
# 2.25
```

```python run
import qlay as q
c = q.mode()
psi = c.S(0.5) * c.ket(0)
print(round(float(psi.var(c.x)), 3))
# prints
# 0.184
```

### `h`, `s`, `t`, `rx(th)`, `ry(th)`, `rz(th)`

Qubit gates. `h` `s` `t` are operators. `rx` `ry` `rz` take an angle, or a list of angles.

```python run
import qlay as q
A = q.qubit()
psi = A.rx(3.14159265) * A.ket(0)
print(round(float(psi.mean(A.n)), 3))
print(round(float((A.h * A.ket(0)).mean(A.x)), 3))
# prints
# 1.0
# 1.0
```

```python run
import qlay as q
A = q.qubit()
psi = A.rx([0, 1.5708, 3.1416]) * A.ket(0)
print(psi.mean(A.n).round(2))
# prints
# [0.  0.5 1. ]
```

### `p(phi)`

On a qubit: turns level 1 by the phase `phi`. A number or a list.

```python run
import qlay as q
import numpy as np
A = q.qubit()
psi = A.p([0, np.pi / 2, np.pi]) * A.h * A.ket(0)
print(psi.mean(A.x).round(3) + 0)
# prints
# [ 1.  0. -1.]
```

### `cx(c, t)`

Flip `t` when `c` is 1.

```python run
import qlay as q
A, B = q.qubit(), q.qubit()
psi = q.cx(A, B) * (A.ket(1) * B.ket(0))
print(psi.mean(B.n))
# prints
# 1.0
```

### `cy(c, t)`

The `y` of `t` when `c` is 1.

```python run
import qlay as q
A, B = q.qubit(), q.qubit()
psi = q.cy(A, B) * (A.ket(1) * B.ket(0))
print(psi.mean(B.n))
# prints
# 1.0
```

### `cz(a, b)`

Flip the sign when both are 1.

```python run
import qlay as q
A, B = q.qubit(), q.qubit()
psi = (A.h * A.ket(0)) * B.ket(1)
print(round(float((q.cz(A, B) * psi).mean(A.x)), 3))
# prints
# -1.0
```

### `cp(a, b, phi)`

Turn the state where both are 1 by the phase `phi`. A number or a list.

```python run
import qlay as q
import numpy as np
A, B = q.qubit(), q.qubit()
psi = q.cp(A, B, [0, np.pi]) * A.h * (A.ket(0) * B.ket(1))
print(psi.mean(A.x).round(3))
# prints
# [ 1. -1.]
```

### `swap(a, b, power=1)`

Swap two parts of one size. `power=0.5` is half of it.

```python run
import qlay as q
A, B = q.qubit(), q.qubit()
psi = A.ket(1) * B.ket(0)
print((q.swap(A, B) * psi).mean(B.n), (q.swap(A, B, power=0.5) * psi).mean(B.n).round(3))
# prints
# 1.0 0.5
```

### `iswap(a, b, power=1)`

Swap two qubits, and turn what moves by `i`. What two qubits that trade energy do by themselves.

```python run
import qlay as q
A, B = q.qubit(), q.qubit()
psi = q.iswap(A, B, power=[0.5, 1]) * (A.ket(1) * B.ket(0))
print(psi.mean(B.n).round(3))
# prints
# [0.5 1. ]
```

### `ccx(a, b, t)`

Flip `t` when `a` and `b` are both 1.

```python run
import qlay as q
A, B, C = q.qubit(), q.qubit(), q.qubit()
psi = q.ccx(A, B, C) * (A.ket(1) * B.ket(1) * C.ket(0))
print(psi.measure(shots=5))
# prints
# {'111': 5}
```

### `cswap(c, a, b)`

Swap `a` and `b` when `c` is 1.

```python run
import qlay as q
A, B, C = q.qubit(), q.qubit(), q.qubit()
psi = q.cswap(A, B, C) * (A.ket(1) * B.ket(1) * C.ket(0))
print(psi.measure(shots=5))
# prints
# {'101': 5}
```

### `qft(*parts)`

The quantum Fourier transform over all levels of the parts, the first slowest.

```python run
import qlay as q
A, B, C = q.qubit(), q.qubit(), q.qubit()
psi = q.qft(A, B, C) * (A.ket(0) * B.ket(0) * C.ket(1))
print(psi.mean(A.n).round(3), psi.mean(B.n).round(3), psi.mean(C.n).round(3))
# prints
# 0.5 0.5 0.5
```

## Time and sweeps

A number in `H` may change with time or be swept.

### `t`

Time. Use it like a number.

```python run
import qlay as q
A = q.qubit()
H = (1 + q.sin(q.t)) * A.z
print(type(H).__name__)
f = q.exp(-q.t)
print(type(f).__name__)
# prints
# Op
# Fn
```

### `sin(x)` and `cos(x)`

```python run
import qlay as q
A = q.qubit()
r = q.run(0.5 * q.cos(q.t) * A.x, t=[0, 1, 2], start=A.ket(0))
print(r.mean(A.n).round(3))
# prints
# [0.    0.167 0.193]
```

### `gauss(t0, s)`

A bell that peaks at 1 at time `t0`, with width `s`.

```python run
import qlay as q
A = q.qubit()
H = q.gauss(5, 1) * A.x
r = q.run(H, t=10, start=A.ket(0))
print(round(float(r.mean(A.n)[-1]), 3))
# prints
# 0.352
```

### `step(t0)`

0 before `t0`, 1 from `t0` on. A square pulse is one step minus a later one, here a pi pulse from 1 to 3.

```python run
import qlay as q
import numpy as np
A = q.qubit()
H = np.pi / 4 * (q.step(1) - q.step(3)) * A.x
r = q.run(H, t=[0, 10], start=A.ket(0))
print(round(float(r.mean(A.n)[-1]), 3))
# prints
# 1.0
```

### `data(times, vals)`

A measured curve: a smooth line through the points. Flat outside them.

```python run
import qlay as q
A = q.qubit()
H = q.data([0, 1, 2], [0, 1, 0]) * A.x
r = q.run(H, t=2, start=A.ket(0))
print(round(float(r.mean(A.n)[-1]), 3))
# prints
# 0.945
```

### `q.mean(o)`

The mean of `o` now, as a number in `H` or in a rate, for mean-field models. Only in `q.run`, with no `detect=` and no `method="jump"`.

```python run
import qlay as q
c = q.mode()
H = 0.5 * q.mean(c.n) * c.n
r = q.run(H, t=[0, 1, 2], start=c.coherent(1))
print(r.mean(c.a).round(3))
# prints
# [1.   +0.j    0.878-0.479j 0.54 -0.841j]
```

### `sweep(vals, name=None)`

Runs once for each value, all in one call. `r.axes` lists the sweeps.
`r[i]` is one value. A plain list in `H` is an unnamed sweep.

```python run
import qlay as q
A = q.qubit()
H = q.sweep([0.5, 1, 2], "g") * A.x
r = q.run(H, t=1, start=A.ket(0))
print(r.axes, r.mean(A.n).shape)
# prints
# [array([0.5, 1. , 2. ])] (3, 101)
```

```python run
import qlay as q
A = q.qubit()
r = q.run(q.sweep([0.5, 1], "g") * A.x, t=1, start=A.ket(0))
print(r[1].mean(A.n).shape)
# prints
# (101,)
```

A sweep works inside a part:

```python run
import qlay as q
T = q.transmon(q.sweep([15, 20, 25], "EJ"), 0.25)
e = q.eig(T.H, k=2)
print(e.shape)
# prints
# (3, 2)
```

A state holds one swept list at most:

```python run
import qlay as q
c = q.mode()
psi = c.coherent([0, 1, 2])
print(psi.mean(c.n).round(2), psi.axis)
# prints
# [0. 1. 4.] [0. 1. 2.]
```

## Noise

Each noise is a list of operators. Each already holds the square root of its rate.
The equation is `d rho/dt = -i[H, rho] + sum_L (L rho L† - {L†L, rho}/2)`.

| Call | Operators |
| --- | --- |
| `loss(k, thermal=0)` | `sqrt(k(1+thermal)) a`, and `sqrt(k thermal) a†` when thermal > 0 |
| `gain(k)` | `sqrt(k) a†` |
| `dephase(k)` | `sqrt(2k) n` |
| `noise(T1, T2)` | `loss` at `1/T1`, and `dephase` at `1/T2 - 1/(2 T1)` |
| `jump(o, k)` | `sqrt(k) o` |

Pass them to `run` or `steady` as `noise=`. One piece or a list.

### `loss(k, thermal=0)`

A part loses excitations at rate `k`.

```python run
import qlay as q
c = q.mode()
r = q.run(c.n, t=[0, 1, 2], start=c.ket(1), noise=c.loss(0.5))
print(r.mean(c.n).round(3))
# prints
# [1.    0.607 0.368]
```

```python run
import qlay as q
c = q.mode()
print(round(float(q.steady(c.n, c.loss(1, thermal=0.5)).mean(c.n)), 2))
# prints
# 0.5
```

### `gain(k)`

```python run
import qlay as q
c = q.mode()
print(round(float(q.steady(c.n, [c.loss(1), c.gain(0.5)]).mean(c.n)), 2))
# prints
# 1.0
```

### `dephase(k)`

Coherence between neighbouring levels falls as `e^(-k t)`.

```python run
import qlay as q
A = q.qubit()
r = q.run(0 * A.z, t=[0, 1], start=A.h * A.ket(0), noise=A.dephase(1))
print(r.mean(A.x).round(3))
# prints
# [1.    0.368]
```

### `noise(T1, T2)`

The usual qubit `T1` and `T2`.

```python run
import qlay as q
A = q.qubit()
r = q.run(0 * A.z, t=[0, 10], start=A.ket(1), noise=A.noise(T1=10, T2=15))
print(r.mean(A.n).round(3))
# prints
# [1.    0.368]
```

### `jump(o, k)`

Your own noise from any operator. `k` may change with time.

```python run
import qlay as q
A = q.qubit()
print(len(q.jump(A.a, 0.1)))
# prints
# 1
```

## Running

### `run(H, t, start=None, noise=None, tol=0.0001, shots=500, seed=0, method='auto', dim=None, track=None, device='auto', check=True, detect=None, record=None, sem=None)`

Evolves `start` under `H` and `noise`. Gives a result.

- `t`: a list of times, or one number for 101 steps from 0. A unit is fine: `1 * q.us`.
- `start`: a state. A part with no state starts in its ground state.
- `tol`: the error allowed. `r.err` is what was reached.
- `method`: `"auto"`, `"exact"` or `"jump"` (random runs, `shots` of them).
- `seed`: same seed, same answer.
- `dim`: size for auto-sized modes. Left out, qlay grows them.
- `track`: operators to follow in every step, so `r.mean` is cheap.
- `device`: `"auto"`, `"cpu"` or `"gpu"`.
- `check`: look at the answer for broken physics.
- `detect`: a detector, or a list, that watches the system. See Watching.
- `record`: a measured record, to get the states it tells of. See Watching.
- `sem`: random runs go on until the random error of all in `track` is below it. `shots` is then the most. See Watching.

```python run
import qlay as q
A = q.qubit()
r = q.run(0.5 * A.x, t=[0, 1, 2], start=A.ket(0), track=[A.n])
print(r.mean(A.n).round(3))
# prints
# [0.    0.23  0.708]
```

```python run
import qlay as q
A = q.qubit()
r = q.run(2 * q.MHz * A.x, t=1 * q.us, start=A.ket(0))
print(r.t[-1], r.method)
print(r.device)
# prints
# 1 us exact
# CPU
```

```python run
import qlay as q
c = q.mode()
r = q.run(c.n + 0.1 * (c.a + c.a.dag), t=5, start=c.ket(0), dim=12)
print(r.dims)
# prints
# [12]
```

```python run
import qlay as q
c = q.mode()
r = q.run(c.n, t=1, start=c.coherent(2))
print(r.dims, r.err < 1e-3)
# prints
# [41] True
```

```python run
import qlay as q
A = q.qubit()
r = q.run(0.5 * A.x, t=[0, 2], start=A.ket(0), noise=A.loss(0.2), method="jump", shots=200, seed=1)
print(r.method, r.mean(A.n).round(2))
print(r.sem(A.n)[-1] < 0.01)
# prints
# jump [0.   0.59]
# True
```

```python run
import qlay as q
A = q.qubit()
r = q.run(0.5 * A.x, t=[0, 1], start=A.ket(0), track=[A.z])
print(r.mean(A.z).round(3))
# prints
# [1.   0.54]
```

```python run
import qlay as q
A = q.qubit()
r = q.run(0.5 * A.x, t=1, start=A.ket(0), check=False)
print(r.err < 1e-3)
# prints
# True
```

### `steady(H, noise, tol=0.0001, dim=None)`

The state it settles in. Nothing may change with time.
A list of states when something is swept.

```python run
import qlay as q
A = q.qubit()
s = q.steady(A.x, A.loss(1))
print(round(float(s.mean(A.n)), 3))
# prints
# 0.444
```

### `eig(H, k=10, states=False, dim=None)`

The `k` lowest energies. A `Qty` when `H` has a unit.
With `states=True` you also get a list of states.

```python run
import qlay as q
c = q.mode()
print(q.eig(c.n, k=4).round(2))
e, v = q.eig(c.n, k=2, states=True)
print(e.round(2), len(v))
# prints
# [0. 1. 2. 3.]
# [0. 1.] 2
```

```python run
import qlay as q
c = q.mode()
e = q.eig(5 * q.GHz * c.n, k=3)
print(e)
# prints
# [ 0.  5. 10.] GHz
```

### `propagator(H, t, noise=None, tol=0.0001)`

A gate that does what `H` does for time `t`. With `noise`, the map they make of any state: [noise as a map](guide/channel.md).

```python run
import qlay as q
A = q.qubit()
U = q.propagator(0.5 * A.x, 3.14159265)
print(round(float((U * A.ket(0)).mean(A.n)), 3))
# prints
# 1.0
```

```python run
import qlay as q
A = q.qubit()
m = q.propagator(0.5 * A.x, 3.14159265, noise=A.loss(0.1))
print(round(float((m * A.ket(0)).mean(A.n)), 3))
print(m.kraus.shape)
# prints
# 0.891
# (4, 2, 2)
```

A list of times gives a list, from the first time to each:

```python run
import qlay as q
A = q.qubit()
for U in q.propagator(0.5 * A.x, [0, 1.5, 3]):
    print(round(float((U * A.ket(0)).mean(A.n)), 3))
# prints
# 0.0
# 0.465
# 0.995
```

### `status()`

The device qlay would use: `name`, `kind`, `bits` and `note`.

```python run
import qlay as q
print(sorted(q.status()))
# prints
# ['bits', 'kind', 'name', 'note']
```

### `from_qutip(obj, *parts)`

Turns a QuTiP object into a state or an operator. QuTiP must be installed.

```python run
import qlay as q
import qutip
A = q.qubit()
print(q.from_qutip(qutip.sigmax(), A).parts)
# prints
# [qubit]
```

## Watching

A detector is noise that somebody sees. Pass one, or a list, as `detect=`. `shots` is then the number of runs, and each draws
its own record. The mean over them is the run that nobody watches. `eff` is the share that is seen, from 0 to 1.
A detector is the loss itself: the same loss in `noise` too would count twice.

### `homodyne(k, phase=0, eff=1)`

Loss at rate `k`, seen as a current: sqrt(k eff) mean(a + a†), and noise. `phase=pi/2` shows `p`, not `x`.

```python run
import qlay as q
c = q.mode()
r = q.run(0, t=[0, 0.1], start=c.coherent(2), detect=c.homodyne(1), shots=4000)
print(r.record.shape, r.record.mean().round(1))
# prints
# (4000, 1, 1) 3.9
```

### `heterodyne(k, eff=1)`

Both currents at once, as one complex signal: sqrt(2 k eff) mean(a), and noise.

```python run
import qlay as q
c = q.mode()
r = q.run(0, t=[0, 0.1], start=c.coherent(2j), detect=c.heterodyne(1), shots=4000)
print(r.record.mean().round(1))
# prints
# 2.7j
```

### `count(k, eff=1)`

Loss at rate `k`, seen as clicks. A fermion can only be counted.

```python run
import qlay as q
A = q.qubit()
r = q.run(0, t=[0, 1, 20], start=A.ket(1), detect=A.count(1), shots=1000)
print(r.record.mean(0).round(2))
# prints
# [[0.65 0.35]]
```

### `watch(o, k, eff=1, clicks=False)`

A meter on any operator at rate `k`. It shows 2 sqrt(k eff) mean(o), and noise. `clicks=True` counts the jumps of `o`.

```python run
import qlay as q
A = q.qubit()
r = q.run(0, t=[0, 5], start=A.ket(0), detect=q.watch(A.z, 1), shots=1000)
print(r.record.mean().round(1))
# prints
# 2.0
```

### `r.record` and `runs(o)`

`r.record` is (shots, detectors, times - 1): the mean current, or the number of clicks, between two times. A current has the unit
of the root of a rate. `r.runs(o)` is (shots, times): the mean of a tracked operator in each run.

```python run
import qlay as q
A = q.qubit()
r = q.run(0, t=[0, 1, 2], start=A.h * A.ket(0), detect=q.watch(A.z, 2), track=A.z, shots=200)
print(r.record.shape, r.runs(A.z).shape)
print((r.runs(A.z)[:, -1] > 0).mean())
# prints
# (200, 1, 2) (200, 3)
# 0.485
```

### `r.clicks`

For each run a list of (time, detector): when each click came, and the place of its detector in `detect`. A run with
`method="jump"` has it too, with the place of the piece in `noise`.

```python run
import qlay as q
A = q.qubit()
r = q.run(0, t=5, start=A.ket(1), noise=[A.dephase(0.1), A.loss(1)], method="jump", shots=3)
for run in r.clicks:
    print([(round(t, 2), k) for t, k in run])
# prints
# [(0.47, 0), (0.77, 1)]
# [(0.02, 1)]
# [(1.05, 0), (2.94, 1)]
```

### `record=`

A measured record, shaped as `r.record`, for the detectors in `detect` and the times in `t`. The run then follows the states that
it tells of, with no dice. It can't know what came between two times: a run given its own record comes back off by about a third of rate
times time step on average, and by more when its detectors disturb each other.

```python run
import qlay as q
import numpy as np
A = q.qubit()
silent = np.zeros((1, 1, 2))   # one run, one detector, and no click in either half
r = q.run(0, t=[0, 1, 2], start=A.h * A.ket(0), detect=A.count(1), track=A.n, record=silent)
print(r.mean(A.n).round(3))
# prints
# [0.5   0.269 0.119]
```

### `d.signal`

What detector `d` shows now, as a number in `H`: feedback with no delay. `H` may hold it times any number, not squared.

```python run
import qlay as q
A = q.qubit()
d = A.count(1)
r = q.run(3.14159265 / 2 * d.signal * A.x, t=[0, 5], start=A.ket(1), detect=d, track=A.n)
print(r.mean(A.n).round(3))
# prints
# [1. 1.]
```

## Results

`run` gives a `Result`. It has the state methods of the last state:
`mean`, `var`, `part`, `measure`, `wigner`, `plot`.
`mean` and `var` put swept axes first and time last.

| Name | What |
| --- | --- |
| `t` | the times. A `Qty` when you gave a unit |
| `last` | the last state |
| `err` | the error reached. For `jump`, only the time steps |
| `sem(o)` | the random error of `mean(o)` from `jump`. 0 for an exact run |
| `dims` | the final sizes |
| `axes` | the sweeps |
| `device` | where it ran |
| `method` | how it ran |

```python run
import qlay as q
A = q.qubit()
r = q.run(0.5 * A.x, t=[0, 1], start=A.ket(0))
print(r)
# prints
# Result: 2 times from 0 to 1, exact on CPU
#   parts A, sizes [2], error up to 2.7e-15
```

```python run
import qlay as q
A = q.qubit()
r = q.run(0.5 * A.x, t=[0, 1, 2], start=A.ket(0))
print(r.dims, r.last.mean(A.n).round(3), r.err < 1e-3, r.axes)
print(r.var(A.n).round(3))
# prints
# [2] 0.708 True []
# [0.    0.177 0.207]
```

```python run
import qlay as q
A, B = q.qubit(), q.qubit()
H = 0.5 * (A.a.dag * B.a + A.a * B.a.dag)
r = q.run(H, t=[0, 3], start=A.ket(1) * B.ket(0))
print(r.part(B).mean(B.n).round(3))
print(r.measure(shots=100))
# prints
# 0.995
# {'01': 99, '10': 1}
```

A gate, or a map (`channel`), times a result applies it to every state:

```python run
import qlay as q
A = q.qubit()
r = q.run(0 * A.z, t=[0, 1], start=A.ket(0))
r2 = A.x * r
print(r2.mean(A.n).round(2))
# prints
# [1. 1.]
```

### `save(path)` and `load(path)`

`load` makes new, unnamed parts. Name your parts to use them after `load`.

```python run
import qlay as q
A = q.qubit("A")
r = q.run(0.5 * A.x, t=[0, 1], start=A.ket(0))
r.save("r.npz")
r2 = q.load("r.npz")
print(r2.t, r2.dims)
# prints
# [0. 1.] [2]
```

### `movie(part=None, draw=None)`

A matplotlib animation of the run: the Wigner picture of a mode, a qubit or a spin.
`draw` is another picture from `plot` that takes a state, or your own function from a state to a figure.

```python run
import qlay as q
c = q.mode("c")
r = q.run(c.n + 0.5 * (c.a + c.a.dag), t=[0, 1, 2], start=c.ket(0))
m = r.movie(c)
print(type(m).__name__)
# prints
# FuncAnimation
```

```python run
import qlay as q
from qlay import plot
A, B = q.qubit("A"), q.qubit("B")
r = q.run(A.x * B.x, t=[0, 0.4, 0.8], start=A.ket(0) * B.ket(0))
levels = r.movie(A, plot.bars)
rho = r.movie(plot.matrix)
split = r.movie(A, plot.schmidt)
split.save("split.gif")
print(type(split).__name__)
# prints
# FuncAnimation
```

### `plot(*ops)`

Lines of the operators over time. For one mode with no ops, Wigner pictures.

```python run
import qlay as q
A = q.qubit()
r = q.run(0.5 * A.x, t=5, start=A.ket(0))
fig = r.plot(A.n, A.z)
fig.savefig("lines.png")
print(type(fig).__name__)
# prints
# Figure
```

### `wigner(part=None, x=None, p=None)`

Wigner numbers of the last state. See the state version above.

```python run
import qlay as q
c = q.mode("c")
r = q.run(c.n, t=[0, 1], start=c.coherent(1))
print(r.wigner(c).shape)
# prints
# (121, 121)
```

## Plots

`from qlay import plot`. Each gives a matplotlib figure.
`part` may be left out when only one fits.

### `wigner(state, part=None, x=None, p=None, ax=None)`

```python run
import qlay as q
from qlay import plot
c = q.mode()
fig = plot.wigner(c.coherent(2), c)
fig.savefig("wigner.png")
print(type(fig).__name__)
# prints
# Figure
```

A qubit, a spin or `spins.many` goes on a ball, as `plot.sphere`.

### `sphere(state, part=None, kind='wigner')`

A qubit, a spin or [spins.many](guide/spins.md) on a ball, seen from two opposite sides. `kind` is `"wigner"` or `"husimi"`.
Or your own numbers: an array `(len phi, len theta)`, with `phi` from 0 to 2 pi and `theta` from 0 to pi, both ends in.

```python run
import qlay as q
from qlay import plot
S = q.spin(5)
fig = plot.sphere(S.ket(0) + S.ket(10))
fig.savefig("sphere.png")
print(type(fig).__name__)
# prints
# Figure
```

```python run
import numpy as np
from qlay import plot
theta, phi = np.linspace(0, np.pi, 31), np.linspace(0, 2 * np.pi, 61)
fig = plot.sphere(np.cos(2 * phi)[:, None] * np.sin(theta) ** 2)
fig.savefig("numbers.png")
print(type(fig).__name__)
# prints
# Figure
```

### `matrix(m, names=None, phase=False)`

Coloured squares, blue below 0 and red above, with the levels on the axes. Complex numbers give two pictures.
`m` is a state (its density matrix), an operator, an array, or a map. `names` replaces the level names.
`phase=True` draws bars: the height is the size of an entry and the colour its phase. Red is 1, blue -1, pink `1j`, green `-1j`.

```python run
import qlay as q
from qlay import plot
A, B = q.qubit(), q.qubit()
psi = q.cx(A, B) * A.h * (A.ket(0) * B.ket(0))
plot.matrix(psi).savefig("state.png")
plot.matrix(q.qft(A, B), phase=True).savefig("phase.png")
fig = plot.matrix(A.y, names=["down", "up"])
fig.savefig("operator.png")
print(type(fig).__name__)
# prints
# Figure
```

### `schmidt(state, part)`

A pure state as a table: a row for each level of `part`, a column for each level of the rest, and its Schmidt numbers.
One number is no entanglement. `part` may be a list of parts.

```python run
import qlay as q
from qlay import plot
A, B = q.qubit(), q.qubit()
psi = q.cx(A, B) * A.h * (A.ket(0) * B.ket(0))
fig = plot.schmidt(psi, A)
fig.savefig("schmidt.png")
print(fig.get_suptitle())
# prints
# Schmidt numbers 0.707, 0.707
```

### `qubism(state)`

A pure state of many qubits as one square. The first two qubits pick a quarter of it: `00` top left, `01` top right,
`10` bottom left, `11` bottom right. The next two pick a quarter of that, and so on. White is 0, a strong colour is a large entry,
and the colour is its phase, as in `plot.matrix`.

```python run
import qlay as q
from qlay import plot
A, B, C, D = q.qubit(), q.qubit(), q.qubit(), q.qubit()
psi = q.cx(C, D) * C.h * q.cx(A, B) * A.h * (A.ket(0) * B.ket(0) * C.ket(0) * D.ket(0))
fig = plot.qubism(psi)
fig.savefig("qubism.png")
print(type(fig).__name__)
# prints
# Figure
```

### `bloch(state, part=None, path=False)`

A qubit on the Bloch sphere. Three forms:

- one state: one arrow.
- a list of states, or a dict of names and states: one arrow each, with its place in the list or its name.
- `path=True`, with a result or a list such as `r.states`: one qubit in time, as a line with an arrow at its end.

```python run
import qlay as q
from qlay import plot
A = q.qubit("A")
plot.bloch({"start": A.ket(0), "after h": A.h * A.ket(0)}).savefig("arrows.png")
r = q.run(0.5 * A.x, t=2, start=A.ket(0))
fig = plot.bloch(r, path=True)
fig.savefig("path.png")
print(type(fig).__name__)
# prints
# Figure
```

```python run
import qlay as q
from qlay import plot
A = q.qubit()
fig = plot.bloch(A.h * A.ket(0))
fig.savefig("bloch.png")
print(type(fig).__name__)
# prints
# Figure
```

### `bars(state, part=None, ax=None)`

The chance of each level.

```python run
import qlay as q
from qlay import plot
c = q.mode(dim=12)
fig = plot.bars(c.coherent(1))
fig.savefig("bars.png")
print(type(fig).__name__)
# prints
# Figure
```

### `levels(H, ax=None)`

The energy levels of `H`.

```python run
import qlay as q
from qlay import plot
T = q.transmon(20, 0.25)
fig = plot.levels(T.H)
fig.savefig("levels.png")
print(type(fig).__name__)
# prints
# Figure
```

### `lines(r, *ops, ax=None)`

```python run
import qlay as q
from qlay import plot
A = q.qubit()
r = q.run(0.5 * A.x, t=5, start=A.ket(0))
fig = plot.lines(r, A.n)
fig.savefig("lines.png")
print(type(fig).__name__)
# prints
# Figure
```

### `plot(r, *ops)`

What `r.plot` calls: lines, and Wigner for one mode.

```python run
import qlay as q
from qlay import plot
c = q.mode()
r = q.run(c.n, t=[0, 1, 2], start=c.coherent(1))
fig = plot.plot(r)
fig.savefig("plot.png")
print(type(fig).__name__)
# prints
# Figure
```

## More pages

These have a page each. `from qlay import optics` gets one, and all but `watch` are imported that way.

| Page | What it is for |
| --- | --- |
| [info](guide/info.md) | numbers about states: fidelity, entropy, entanglement |
| [channel](guide/channel.md) | what noise does to any state, as one map |
| [watch](guide/watch.md) | watching a system: currents, clicks and feedback |
| [optics](guide/optics.md) | light that comes out: correlations, `g1`, `g2`, spectra, counted clicks, single photons |
| [bath](guide/bath.md) | baths with a spectrum and a memory |
| [floquet](guide/floquet.md) | systems that repeat in time |
| [spins](guide/spins.md) | many identical spins as one part |
| [control](guide/control.md) | pulses that make a gate or a state, and fits to data |

## Units

`GHz` `MHz` `kHz` `ns` `us` `ms` `mK` and the energies `meV` `eV` `J` are numbers with a unit. `hbar = 1`.
A rate prints in the nearest unit. A value with no unit left is a plain number.

```python run
import qlay as q
print(5 * q.GHz, 2 * q.us, 3 * q.mK)
print(1 / (2 * q.us))
print(round(float(10 * q.ns * 6 * q.GHz), 3))
# prints
# 5 GHz 2 us 3 mK
# 79.6 kHz
# 376.991
```

An energy counts as the rate E / hbar, so it goes wherever `GHz` does:

```python run
import qlay as q
print(1 * q.meV, round(1 * q.eV / q.meV, 3), round(1e-22 * q.J / q.GHz, 1))
A = q.qubit()
print(q.eig(0.5 * q.meV * A.z) / q.meV)
# prints
# 242 GHz 1000.0 150.9
# [-0.5  0.5]
```

A list with a unit has `shape` `real` `imag` `conj` `sum` `mean` `min` `max` `std` `var`, as an array has, and `abs` works on it:

```python run
import qlay as q
w = [1, 2, 6] * q.GHz
print(w.shape, w.mean(), w.var(), abs(-w))
# prints
# (3,) 3 GHz 4.67 GHz^2 [1. 2. 6.] GHz
```

NumPy and matplotlib refuse a unit. Divide it first, as in `r.t / q.us`:

```python run
import qlay as q
import numpy as np
try:
    np.sin(5 * q.GHz)
except q.PhysicsError as e:
    print(e)
# prints
# This has a unit. Divide by one first, as in r.t / q.us.
```

## Errors

### `PhysicsError`

A `ValueError`. It says what is wrong, what you gave, and what to do.

```python run
import qlay as q
try:
    q.qubit().thermal(-1)
except q.PhysicsError as e:
    print(e)
# prints
# thermal photons can't be below 0, you gave -1. Use 0 or more.
```

```python run
import qlay as q
A = q.qubit()
try:
    q.run(A.x + 1j * A.y, t=1)
except q.PhysicsError as e:
    print(e)
# prints
# H must have real energies. This term is its own mirror, so its number must be real: 1j*A.y. Use a real number.
```

