# Noise as a map

A map (a quantum channel) says what noise does to any state. `from qlay import channel`.

A `Map` holds the Kraus operators, so it never gives a negative chance. Its parts need a fixed size: `q.mode(dim=10)`.

| On a map `m` | Shape | What |
| --- | --- | --- |
| `m * state` | | the state after it. The state may have other parts |
| `m * n`, `m ** 3` | | `n` first, then `m`. Three times `m`. A gate works in place of a map |
| `m.kraus` | `(r, D, D)` | operators `K`, the map is `sum K rho K†`. The most likely first, each at right angles to the rest |
| `m.super` | `(D*D, D*D)` | the table with `m.super @ rho.ravel() = (m * rho).ravel()`. Index `(out, out')`, `(in, in')` |
| `m.choi` | `(D*D, D*D)` | `<out\| map(\|in><in'\|) \|out'>`. Index `(out, in)`, `(out', in')`. Its trace is `D` |
| `m.pauli` | `(4^n, 4^n)` | `tr(P_i map(P_j)) / D`, with `P` in the order I X Y Z, or II IX IY IZ XI ... |
| `m.chi` | `(4^n, 4^n)` | the map is `sum chi[i, j] P_i rho P_j`. Its trace is 1 |
| `m.stinespring` | `(D*r, D)` | `W`: the map is `W rho W†` with the last index, of size `r`, traced out |

In each pair the first index is the slow one, as in `np.kron`.

Nature never mixes an even and an odd number of fermions, nor two `j` of [`spins.many`](spins.md), so a map that does is refused. The numbers about maps of `spins.many` are those of its N qubits.

## Making a map

### `q.propagator(H, t, noise=None, tol=0.0001)`

With noise it gives a `Map`. Without, a gate. Noise far weaker than `tol` is in the map too, so `1 - fidelity` is right as it is.

```python run
import qlay as q
A = q.qubit()
m = q.propagator(0.5 * A.x, 1, noise=A.loss(0.2))
print(m)
print(round(float((m * A.ket(1)).mean(A.n)), 3))
print(round(float((m**10 * A.ket(1)).mean(A.n)), 3))
# prints
# Map: parts A, sizes [2], 4 Kraus operators
# 0.638
# 0.409
```

A list of times gives a list, from the first time to each:

```python run
import qlay as q
A = q.qubit()
for m in q.propagator(0.5 * A.z, [0, 1, 2], noise=A.loss(0.5)):
    print(round(float((m * A.ket(1)).mean(A.n)), 3))
# prints
# 1.0
# 0.607
# 0.368
```

A mode that `H` or the noise lifts past its top level is refused. `q.qudit(d)` has no more than `d` levels:

```python run
import qlay as q
d = q.qudit(6)
m = q.propagator(0.1 * (d.a + d.a.dag), 1, noise=d.loss(0.5))
print(round(float((m * d.ket(2)).mean(d.n)), 3))
# prints
# 1.221
```

### `kraus(ops, *parts)`

Matrices, or operators. They must keep total chance: `sum K†K = 1`.

```python run
import qlay as q
from qlay import channel
A = q.qubit()
m = channel.kraus([0.8 * A.x * A.x, 0.6 * A.x], A)   # a bit flip, 36% of the time
print(round(float((m * A.ket(0)).mean(A.n)), 2))
# prints
# 0.36
```

### `super(array, *parts)`

A mixture of two maps is a sum of their tables.

```python run
import qlay as q
from qlay import channel
A = q.qubit()
m = channel.super(0.9 * channel.kraus(A.h).super + 0.1 * channel.kraus(A.z).super, A)
print(m.kraus.shape)
# prints
# (2, 2, 2)
```

### `choi(array, *parts)`

```python run
import numpy as np
import qlay as q
from qlay import channel
A = q.qubit()
m = channel.choi(np.eye(4) / 2, A)   # every state becomes all mixed
print((m * A.ket(0)).rho.real)
# prints
# [[0.5 0. ]
#  [0.  0.5]]
```

### `pauli(array, *parts)`

What nature does not do is refused:

```python run
import numpy as np
import qlay as q
from qlay import channel
A = q.qubit()
m = channel.pauli(np.diag([1, 0.7, 0.7, 0.7]), A)   # a qubit that loses 30% in every direction
print(round(float((m * A.ket(0)).mean(A.z)), 2))
try:
    channel.pauli(np.diag([1, 1, -1, 1]), A)
except q.PhysicsError as e:
    print(e)
# prints
# 0.7
# This map gives a negative chance, -50%, when it acts on one half of a pair. It is not completely positive, so nothing in nature does it.
```

### `tomography(f, *parts)`

The map of any function from a state to a state. Other parts that `f` brings in are traced out.

```python run
import qlay as q
from qlay import channel
A, B = q.qubit(), q.qubit()
H = 0.5 * (A.a.dag * B.a + A.a * B.a.dag)
m = channel.tomography(lambda s: q.run(H, 1, start=s * B.ket(0)), A)   # B takes some of A's energy
print(m.pauli.round(2) + 0)
# prints
# [[1.   0.   0.   0.  ]
#  [0.   0.88 0.   0.  ]
#  [0.   0.   0.88 0.  ]
#  [0.23 0.   0.   0.77]]
```

### `random(*parts, rank=None, seed=0)`

Evenly among all maps with `rank` Kraus operators.

```python run
import qlay as q
from qlay import channel
A = q.qubit()
print(channel.random(A, rank=2, seed=1).kraus.shape)
# prints
# (2, 2, 2)
```

### `cliffords(A)`

The 24 gates that turn x, y and z into each other.

```python run
import qlay as q
from qlay import channel
A = q.qubit()
g = channel.cliffords(A)
psi = g[1] * A.ket(0)
print(len(g), [round(float(psi.mean(o))) for o in (A.x, A.y, A.z)])
# prints
# 24 [1, 0, 0]
```

## Numbers about maps

Each takes maps or gates.

### `fidelity(m, gate=None)` and `process(m, gate=None)`

How well `m` does what `gate` does, from 0 to 1. No gate: how well it does nothing.
`fidelity` is the average over all pure states, `(D * process + 1) / (D + 1)`. `process` may compare two noisy maps.

```python run
import numpy as np
import qlay as q
from qlay import channel
A = q.qubit()
m = q.propagator(0.5 * A.x, np.pi, noise=A.dephase(0.01))   # a noisy X gate
print(round(channel.fidelity(m, A.x), 3), round(channel.process(m, A.x), 3))
# prints
# 0.99 0.984
```

Weak noise counts too:

```python run
import qlay as q
from qlay import channel
A = q.qubit()
wait = q.propagator(0, 10 * q.us, noise=A.dephase(1 / (1000 * q.ms)))   # coherence lasts 1 s
print(f"{1 - channel.fidelity(wait):.2e}")
# prints
# 3.33e-06
```

### `unitarity(m)`

1 for a gate, 0 when nothing of the state is left.

```python run
import qlay as q
from qlay import channel
A = q.qubit()
print(round(channel.unitarity(q.propagator(0, 1, noise=A.dephase(0.1))), 3))
# prints
# 0.879
```

### `distance(m, n)`

The diamond distance, 0 to 2: the most two maps can differ on any state, also one tied to another system.

```python run
import qlay as q
from qlay import channel
A = q.qubit()
print(round(channel.distance(A.rz(0.1), A.rz(0)), 4))
print(round(channel.distance(A.x, A.z), 4))
# prints
# 0.1
# 2.0
```

## The equation as a table

### `liouvillian(H, noise=None, dim=None)`

`d rho/dt = L rho`, as a `(D*D, D*D)` table for `rho.ravel()`, up to 1 GB, in H's unit. H's parts come first. `q.run` does not need it.

```python run
import qlay as q
from qlay import channel
A = q.qubit()
print(channel.liouvillian(0, A.loss(0.2)).real)
# prints
# [[ 0.   0.   0.   0.2]
#  [ 0.  -0.1  0.   0. ]
#  [ 0.   0.  -0.1  0. ]
#  [ 0.   0.   0.  -0.2]]
```

### `lindblad(array, *parts)`

The way back: your own table `L`, taken apart into an `H` and noise for `q.run`, `q.steady` and the rest. No jump has a trace,
and they are at right angles to each other, the fastest first. A table that loses chance, or has a rate below 0, is refused.

```python run
import numpy as np
import qlay as q
from qlay import channel
A = q.qubit()
L = np.array([[-0.1, 0, 0, 0.3], [0, -0.2 - 1j, 0, 0], [0, 0, -0.2 + 1j, 0], [0.1, 0, 0, -0.3]])
H, noise = channel.lindblad(L, A)
print(H.matrix().real)
print(len(noise), round(float(q.steady(H, noise).mean(A.n)), 3))
# prints
# [[ 0.5  0. ]
#  [ 0.  -0.5]]
# 2 0.25
```

## From QuTiP

QuTiP stacks columns and qlay reads rows, so in each pair of indices the two change places. This turns an array round, and back:

```python run
import numpy as np
import qutip
import qlay as q
from qlay import channel

def turn(x):
    D = round(len(x) ** 0.5)
    return x.reshape(D, D, D, D).transpose(1, 0, 3, 2).reshape(D * D, D * D)

A = q.qubit()
S = qutip.to_super(qutip.sigmay().sqrtm())
m = channel.super(turn(S.full()), A)
print(np.allclose(turn(m.super), S.full()), np.allclose(turn(m.choi), qutip.to_choi(S).full()))
# prints
# True True
```

Give a table in the wrong order and it may still be a map, but another one: qlay can't always tell.

| QuTiP | qlay |
| --- | --- |
| `to_super`, `to_choi` | `turn(m.super)`, `turn(m.choi)` |
| `to_chi` | `4^n * m.chi`, with a minus sign on a row or column for each Y in its name |
| `to_superpauli` | `m.pauli`, with the same signs. QuTiP's has them turned: there the S gate takes X to -Y |
| `qpt` | `m.chi.T` |
| `to_kraus`, `to_stinespring` | `m.kraus`, `m.stinespring` (QuTiP gives it twice) |
| `kraus_to_super`, `kraus_to_choi`, `superpauli_to_super` | make the map, then ask for `.super` or `.choi` |
| `average_gate_fidelity`, `process_fidelity` | `channel.fidelity`, `channel.process` |
| `rand_super_bcsz`, `rand_super`, `rand_kraus_map` | `channel.random` |
| `qpt_plot`, `qpt_plot_combined` | `plot.matrix(m)`, or `plot.matrix(m, phase=True)` for size and phase |
| `dnorm(a, b)` | `channel.distance(a, b)` |
| `super_tensor` | `m * n` on different parts |
| `mesolve(L, ...)`, `steadystate(L)` with your own `L` | `H, noise = channel.lindblad(turn(L.full()), A)`, then `q.run`, `q.steady` |
| `propagator(H, times, c_ops)` | `q.propagator(H, times, noise=...)`, a list too |
| `lindblad_dissipator(c)` | `channel.liouvillian(0, q.jump(c, 1))` |
| `operator_to_vector`, `vector_to_operator` | `rho.ravel()`, `v.reshape(D, D)` |
| `spre(a)`, `spost(b)`, `sprepost(a, b)` | `np.kron(a, one)`, `np.kron(one, b.T)`, `np.kron(a, b.T)`, with `a` and `b` as arrays |
| `scommutator`, `santicommutator` | the difference, or the sum, of `spre(a)` and `spost(a)` |
| `to_tensor_rep`, `from_tensor_rep` | `m.super.reshape(m.dims * 4)`, and back |
