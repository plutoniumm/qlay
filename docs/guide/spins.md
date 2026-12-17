# Many identical spins

`from qlay import spins`. N qubits that are all alike need only about `(N/2 + 1)^2` levels, not `2^N`.
QuTiP calls this PIQS. The result is one part: `q.run`, `q.steady` and `q.eig` take it like any other.

## `many(N, name=None)`

It agrees with N qubits: `jx` `jy` `jz` are the sums of `x/2` `y/2` `z/2`, and `n` and `a` the sums of `n` and `a`.
So level 0 has all spins in the ground state, with `m = +N/2`, and `n = N/2 - m` counts the spins that are up (excited).
`jp = a` takes a spin down, and `jm = a.dag` takes one up. **PIQS counts m the other way: its `m` is `-m` here, and its `jy` is `-S.jy`.**

Superradiance: 6 excited spins share one lossy mode, and flash.

```python run
import qlay as q
from qlay import spins
S, c = spins.many(6), q.mode()
print(S.dim, "levels, not", 2**6)
r = q.run(c.a * S.a.dag + c.a.dag * S.a, t=[0, 0.5, 1, 4], start=S.ket(6), noise=c.loss(10))
print(r.mean(S.n).round(1))
# prints
# 16 levels, not 64
# [6.  5.1 3.4 0. ]
```

## `loss(k)` `gain(k)` `dephase(k)`

Noise on each spin by itself, at the same rates as on a qubit. With `shared=True` it hits all spins together.
`loss` takes `thermal=` too, and `noise(T1, T2)` works as on a qubit.
Noise on each spin by itself goes up to `N = 126`. Without it, a run from `ket` or `coherent` takes only the `N + 1` levels of the largest `j`.

```python run
import qlay as q
from qlay import spins
S = spins.many(10)
alone = q.run(0 * S.n, t=[0, 0.1, 0.2], start=S.ket(10), noise=S.loss(1))
shared = q.run(0 * S.n, t=[0, 0.1, 0.2], start=S.ket(10), noise=S.loss(1, shared=True))
print(alone.mean(S.n).round(2))
print(shared.mean(S.n).round(2))
s = q.steady(S.jx, S.loss(1) + S.loss(0.5, shared=True))
print(round(float(s.mean(S.n)), 2))
# prints
# [10.    9.05  8.19]
# [10.    8.58  6.47]
# 0.29
```

## `count(k, shared=True)` `homodyne(k, shared=True)` `heterodyne(k, shared=True)`

The detectors of [watch](watch.md). They see all spins together, as behind one cavity, and the loss they watch is `loss(k, shared=True)`.
Without `shared=True` they are refused: a detector on each spin would tell the spins apart. Use qubits for that.

```python run
import qlay as q
from qlay import spins
S = spins.many(4)
r = q.run(0 * S.n, t=[0, 0.3, 9], start=S.ket(4), detect=S.count(1, shared=True), shots=1000)
print(r.mean(S.n).round(1))
print(r.record.sum(-1)[:3, 0])
# prints
# [4.  2.6 0. ]
# [4. 4. 4.]
```

## `ket(k)` `dicke(j, m)` `coherent(theta, phi=0)` `thermal(nth)`

`ket(k)` has `k` spins up, the same under any swap. `dicke` is one level. `coherent` turns every spin by `theta` from the
ground state. `thermal` is N spins in heat, also as `thermal(T=, w=)`.

```python run
import math
from qlay import spins
S = spins.many(4)
for s in (S.ket(3), S.dicke(1, 0), S.coherent(math.pi / 2), S.thermal(0.5), S.ket(0) + S.ket(4)):
    print(round(float(s.mean(S.n)), 3), round(float(s.var(S.jx)), 3))
# prints
# 3.0 2.5
# 2.0 1.0
# 2.0 0.0
# 1.0 1.0
# 2.0 1.0
```

A superposition of two different `j` is refused, as spins that are all alike can't be in one. Add only levels of one `j`.

## Pictures

On a ball, as for a spin: `plot.sphere(s)`, `r.movie(S)`, and the numbers `s.wigner(S, theta, phi)` and `s.husimi(S, theta, phi)`.
A state of the largest `j` has the picture of `q.spin(N / 2)`. The pictures of other `j` are added to it,
each with the share that keeps the sum over the ball the same for every state.

```python run
import math
from qlay import plot, spins
S = spins.many(6)
s = S.coherent(math.pi / 2)
fig = plot.sphere(s)
print(s.husimi(S, [0, math.pi / 2, math.pi], 0).round(3))
# prints
# [[0.016 1.    0.016]]
```

## `j` `m` `copies`

One number for each level. `copies` says how many times that `j` is there among N spins. `q.eig` lists each energy once, not `copies` times.

```python run
from qlay import spins
S = spins.many(3)
print(S.j)
print(S.m)
print(S.copies)
# prints
# [1.5 1.5 1.5 1.5 0.5 0.5]
# [ 1.5  0.5 -0.5 -1.5  0.5 -0.5]
# [1. 1. 1. 1. 2. 2.]
```

## `entropy(s, base=2, kind="neumann")` and `purity(s)`

The ones of [info](info.md). Like all numbers there, they are of all N spins, with the copies counted: `tr(rho^2)` of the small matrix would be wrong.

```python run
from qlay import spins
S = spins.many(4)
for s in (S.ket(2), S.dicke(1, 0), S.thermal(T=1e9, w=1)):
    print(round(float(spins.entropy(s)), 3), round(float(spins.purity(s)), 4))
# prints
# 0.0 1.0
# 1.585 0.3333
# 4.0 0.0625
```

## `clebsch(j1, j2, j, m1, m2, m)`

How much of `|j1, m1>|j2, m2>` is in `|j, m>`. Exact at any size.

```python run
from qlay import spins
print(round(spins.clebsch(0.5, 0.5, 1, 0.5, -0.5, 0), 4))
# prints
# 0.7071
```

## Coming from PIQS

`S = spins.many(N)`, `s` is a state of it, `rho = s.rho`, `d = rho / S.copies`, `at = S.j == j`, and `A` is a list of N qubits.

| PIQS | Here |
| --- | --- |
| `Dicke(N, H, ...)`, `pisolve` | `q.run(H, t, start, noise)`, `q.steady(H, noise)` |
| `emission` `pumping` `dephasing` | `S.loss(k)` `S.gain(k)` `S.dephase(k / 2)`, and `shared=True` for `collective_...` |
| `jspin(N, "x")` `"y"` `"z"` | `S.jx` `-S.jy` `-S.jz`: half a turn about x |
| `am` `ap` | the entries of `S.a.dag.matrix()` and `S.a.matrix()` |
| `excited` `ground` `superradiant` | `S.ket(N)` `S.ket(0)` `S.ket((N + 1) // 2)` |
| `ghz` `css` `dicke(N, j, m)` | `S.ket(0) + S.ket(N)` · `S.coherent(np.pi - theta, phi)` · `S.dicke(j, -m)` |
| `num_dicke_states` `num_dicke_ladders` `num_tls` | `S.dim` · `len(set(S.j))` · `S.N` |
| `j_min` `j_vals` | `S.j.min()` · `sorted(set(S.j))` |
| `state_degeneracy` | `S.copies[at][0]` |
| `energy_degeneracy` `m_degeneracy` | `S.copies[S.m == m].sum()` · `(S.m == m).sum()` |
| `dicke_basis` `jmm1_dictionary` | `q.state(rho, S)`: row `i` of `rho` is the level `S.j[i]`, `S.m[i]` |
| `block_matrix` `get_blocks` | `S.j[:, None] == S.j` |
| `dicke_blocks` `dicke_blocks_full` | `rho[at][:, at]` for each `j` · `d[at][:, at]`, as often as `S.copies[at][0]` says |
| `dicke_function_trace(f, rho)` | the sum over `j` of `S.copies[at][0] * f(np.linalg.eigvalsh(d[at][:, at])).sum()` |
| `entropy_vn_dicke` `purity_dicke` | `spins.entropy(s, np.e)` · `spins.purity(s)` |
| `Pim` `tau_column` | `sum(abs(L.matrix())**2 for L in noise)`: the rate from level (column) to level (row) |
| `isdiagonal` | `np.allclose(rho, np.diag(np.diag(rho)))` |
| `spin_algebra` `jspin(N, basis="uncoupled")` | `[x.x / 2 for x in A]` · `sum(x.x for x in A) / 2` |
| `collapse_uncoupled` `identity_uncoupled` | `[x.loss(k) for x in A]` · `1` |
