# Numbers about states

`from qlay import info`. Every function takes a state: `c.coherent(2)`, `q.steady(...)`, or `r.last` of a run.
Each gives a number, or an array for a swept state. So does a list of states: `info.purity(r.states)` follows a run.
Two sweeps `x` and `k` make `r.last` a flat list, `x` slowest: `info.purity(r.last).reshape(len(x.vals), len(k.vals))`.
The two states of a comparison may have their parts in another order and their modes at other sizes.
`a`, `b` and `given` are a part or a list of parts.
A group of identical spins, [`spins.many`](spins.md), counts as all its N spins. `power` and `random` do not take one.

## How alike

### `fidelity(s, t)`

The chance that one state passes for the other, 0 to 1. QuTiP's `fidelity` is the square root of this one.

```python run
import qlay as q
from qlay import info
c = q.mode()
print(round(info.fidelity(c.coherent(1), c.coherent(1.5)), 4))        # exp(-0.5^2)
print(info.fidelity(c.coherent([0, 1, 2]), c.ket(0)).round(4))
# prints
# 0.7788
# [1.     0.3679 0.0183]
```

### `distance(s, t, kind="trace")`

`"trace"`, `"bures"`, `"angle"`, `"hellinger"` or `"hilbert"`. `"hilbert"` is the length of `rho - sigma`. QuTiP's `hilbert_dist` is the square of it.

```python run
import qlay as q
from qlay import info
A = q.qubit()
s, t = A.ket(0), A.h * A.ket(0)
for kind in ["trace", "bures", "angle", "hellinger", "hilbert"]:
    print(kind, round(info.distance(s, t, kind), 4))
# prints
# trace 0.7071
# bures 0.7654
# angle 0.7854
# hellinger 1.0
# hilbert 1.0
```

### `relative(s, t, base=2)`

How badly `t` describes `s`, in bits. `inf` when `s` does something that `t` never does.

```python run
import qlay as q
from qlay import info
A = q.qubit()
print(round(info.relative(A.thermal(0.1), A.thermal(0.5)), 4))
print(info.relative(A.thermal(0.1), A.ket(0)))
# prints
# 0.1333
# inf
```

## How mixed

### `purity(s)`

1 for a pure state, `1/D` for a fully mixed one.

```python run
import qlay as q
from qlay import info
c = q.mode()
print(round(info.purity(c.thermal(0.5)), 4))                          # 1 / (2 * 0.5 + 1)
# prints
# 0.5
```

### `entropy(s, base=2, kind="neumann")`

In bits. QuTiP counts in nats: that is `base=np.e`. `kind="linear"` is `1 - purity`.

```python run
import qlay as q
from qlay import info
A, B = q.qubit(), q.qubit()
psi = q.cx(A, B) * A.h * (A.ket(0) * B.ket(0))
print(round(info.entropy(psi), 4), round(info.entropy(psi.part(A)), 4))
print(round(info.entropy(psi.part(A), kind="linear"), 4))
# prints
# 0.0 1.0
# 0.5
```

### `mutual(s, a, b, base=2)`

What two parts know about each other.

```python run
import qlay as q
from qlay import info
A, B = q.qubit(), q.qubit()
psi = q.cx(A, B) * A.h * (A.ket(0) * B.ket(0))
print(round(info.mutual(psi, A, B), 4))
# prints
# 2.0
```

### `conditional(s, a, given, base=2)`

What is left to learn about `a` once `given` is known. Below 0 only with entanglement.

```python run
import qlay as q
from qlay import info
A, B = q.qubit(), q.qubit()
psi = q.cx(A, B) * A.h * (A.ket(0) * B.ket(0))
print(round(info.conditional(psi, A, B), 4))
# prints
# -1.0
```

## How entangled

### `concurrence(s)`

Two qubits, pure or mixed: 0 for none, 1 for a Bell pair.

```python run
import qlay as q
from qlay import info
A, B = q.qubit(), q.qubit()
psi = q.cx(A, B) * A.h * (A.ket(0) * B.ket(0))
r = q.run(0 * A.z, t=1, start=psi, noise=A.dephase(0.5))
print(round(info.concurrence(psi), 4), round(info.concurrence(r.last), 4))
# prints
# 1.0 0.6065
```

### `negativity(s, a, log=False)`

`a` against the rest, at any size, pure or mixed. `log=True` gives the logarithmic one, in bits.
For a Gaussian state of big modes, give `covariance(s)` and the number of a mode: that is instant, and holds up to about 50 dB of squeezing.

```python run
import qlay as q
from qlay import info
c, d = q.mode(), q.mode()
psi = q.exp(0.5 * (c.a.dag * d.a.dag - c.a * d.a)) * (c.ket(0) * d.ket(0))    # two-mode squeezing
print(round(info.negativity(psi, c, log=True), 4))                    # 2 * 0.5 / log(2)
print(round(info.negativity(info.covariance(psi), 0, log=True), 4))
# prints
# 1.4427
# 1.4427
```

### `transpose(s, a)`

The density matrix with `a` alone transposed. A negative eigenvalue proves entanglement.

```python run
import numpy as np
import qlay as q
from qlay import info
A, B = q.qubit(), q.qubit()
psi = q.cx(A, B) * A.h * (A.ket(0) * B.ket(0))
print(np.linalg.eigvalsh(info.transpose(psi, A)).round(3))
# prints
# [-0.5  0.5  0.5  0.5]
```

### `schmidt(s, a)`

The Schmidt numbers of a pure state. Their squares add up to 1, and a single one means no entanglement.

```python run
import qlay as q
from qlay import info
A, B = q.qubit(), q.qubit()
psi = 0.6 * A.ket(0) * B.ket(0) + 0.8 * A.ket(1) * B.ket(1)
print(info.schmidt(psi, A).round(4))
# prints
# [0.8 0.6]
```

### `power(U)`

How much entanglement a gate on two parts makes on average. At most 2/9 for two qubits.

```python run
import qlay as q
from qlay import info
A, B = q.qubit(), q.qubit()
print(round(info.power(q.cx(A, B)), 4), round(info.power(q.swap(A, B)), 4))
# prints
# 0.2222 0.0
```

Fermions: `negativity`, `transpose` and `concurrence` refuse to split them in two groups, as the usual formula loses their signs. `mutual` and `schmidt` are right for them.

## Spread

### `covariance(s, *ops)`

`<ab + ba>/2 - <a><b>` for each pair. With no operators: `x` and `p` of every mode, as `x1 p1 x2 p2`. An empty mode has 1/2 on the diagonal.

```python run
import qlay as q
from qlay import info
c = q.mode()
print(info.covariance(c.S(0.5) * c.ket(0)).round(4))                  # x is sharper than 1/2, p is wider
print(info.covariance(c.coherent(2), c.n, c.x).round(4))
# prints
# [[0.1839 0.    ]
#  [0.     1.3591]]
# [[4.     1.4142]
#  [1.4142 0.5   ]]
```

## Random ones

### `random(*parts, kind="state", rank=1, seed=0)`

A random state, or an operator with `kind="hermitian"` or `"unitary"`. The same seed gives the same one.
`rank` above 1 gives a mixed state.

```python run
import qlay as q
from qlay import info
A, B = q.qubit(), q.qudit(3)
s = info.random(A, B, rank=2, seed=1)
U = info.random(A, B, kind="unitary", seed=1)
print(s)
print(abs(info.purity(U * s) - info.purity(s)) < 1e-12)               # a gate mixes nothing
# prints
# State: parts qubit, qudit, sizes [2, 3], mixed, rank 2
# True
```

## From QuTiP

| QuTiP | Here |
| --- | --- |
| `fidelity` | `fidelity(s, t) ** 0.5` |
| `hilbert_dist` | `distance(s, t, "hilbert") ** 2` |
| `entropy_vn`, `entropy_linear` | `entropy(s, base=np.e)`, `entropy(s, kind="linear")` |
| `entropy_mutual`, `entropy_conditional`, `entropy_relative` | `mutual`, `conditional`, `relative`, with `base=np.e` |
| `logarithmic_negativity(V)` | `negativity(V, 0, log=True) * np.log(2)` |
| `correlation_matrix(ops, rho)` | `[[s.mean(b * a) for b in ops] for a in ops]` |
| `correlation_matrix_field`, `correlation_matrix_quadrature` | the same, with `ops = [c.a, c.a.dag, d.a, d.a.dag]` or `[c.x, c.p, d.x, d.p]` |
| `covariance_matrix`, `wigner_covariance_matrix` | `covariance(s, *ops)`, `covariance(s)` |
| `rand_ket`, `rand_dm`, `rand_herm`, `rand_unitary` | `random(A)`, with `rank=`, `kind="hermitian"`, `kind="unitary"` |
| `rand_stochastic` | `abs(random(A, kind="unitary").matrix()) ** 2` |
