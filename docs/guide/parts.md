# Parts and states

| Part | Made with | Has |
| --- | --- | --- |
| mode | `q.mode()` | `a n x p`, `coherent thermal D S` |
| modes that share few photons | `q.modes(n, most)` | as a mode |
| qubit | `q.qubit()` | `a n x y z`, `h s t p rx ry rz` |
| qudit | `q.qudit(3)` | `a n` |
| spin | `q.spin(3/2)` | `jx jy jz jp jm`, `coherent` |
| fermion | `q.fermion()` | `a n` |
| transmon | `q.transmon(EJ, EC, flux=0)` | `H charge a n` |
| [many identical spins](spins) | `spins.many(N)` | `jx jy jz a n`, `coherent dicke thermal` |

Every part has `ket(k)`. Index 0 is the ground state. `.dag` works on anything. `n` on a qubit is 1 when excited; `z` is +1 on the ground state.

```python run
import qlay as q
A, c = q.qubit(), q.mode()
H = 0.1 * (c.a.dag * A.a + c.a * A.a.dag)  # a qubit and a mode swap energy
r = q.run(H, t=50, start=A.ket(1))
print(float(r.mean(c.n).max()) > 0.9)
# prints
# True
```

Many modes with few photons, a small space:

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

A transmon, and one whose flux moves:

```python run
import qlay as q
T = q.transmon(EJ=20, EC=0.25)
e = q.eig(T.H)
print(round(float(e[1] - e[0]), 2))
# prints
# 6.06
```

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

## States and gates

`*` joins states on other parts, and applies a gate to a state. Adding states makes a superposition, scaled to total chance 1.

```python run
import qlay as q
A, B = q.qubit(), q.qubit()
psi = q.cx(A, B) * A.h * (A.ket(0) * B.ket(0))
print(psi.measure(shots=1000))
# prints
# {'00': 521, '11': 479}
```

A mixture adds density matrices: `s.rho` is `V V†`, and `q.state` takes a density matrix back.

```python run
import qlay as q
A = q.qubit()
s = q.state(0.3 * A.ket(0).rho + 0.7 * A.ket(1).rho, A)
print(round(float(s.mean(A.n)), 3))
# prints
# 0.7
```

A spin that points somewhere:

```python run
import qlay as q
import numpy as np
S = q.spin(2)
psi = S.coherent(np.pi / 2, [0, np.pi / 2])
print(psi.mean(S.jx).round(3) + 0, psi.mean(S.jy).round(3) + 0)
# prints
# [2. 0.] [0. 2.]
```

A detector that is not perfect. One operator per outcome:

```python run
import qlay as q
A = q.qubit()
hit = 0.8 * A.n  # a detector that misses one in five
print(A.ket(1).measure(povm=[hit, 1 - hit]))
# prints
# {0: 824, 1: 176}
```

- Gates: `cx cy cz cp swap iswap ccx cswap qft exp`. Your own: `q.exp(-1j * H * t)`. Your own state: `q.state(array, A)`. Your own operator: `q.op(matrix, A)`.
- On a state: `mean var part measure wigner husimi wave rho plot`. An operator prints as a formula, and `c.a.matrix(dim=5)` is its matrix.

## The rest in one line

`A B C` are qubits, `c` a mode, `d` a qudit of `N` levels, `S` a spin `j`.

| Name elsewhere | Here |
| --- | --- |
| cnot, csign, toffoli, fredkin | `q.cx(A, B)`, `q.cz(A, B)`, `q.ccx(A, B, C)`, `q.cswap(A, B, C)` |
| snot, hadamard_transform | `A.h`, `A.h * B.h * C.h` |
| sqrtnot | `A.h * A.s * A.h` |
| phasegate, globalphase | `A.p(th)`, `np.exp(1j * th) * U` |
| cs, ct | `q.cp(A, B, np.pi / 2)`, `q.cp(A, B, np.pi / 4)` |
| qrot | `A.rz(phi) * A.rx(th) * A.rz(-phi)` |
| sqrtswap, swapalpha, sqrtiswap | `q.swap(A, B, 0.5)`, `q.swap(A, B, alpha)`, `q.iswap(A, B, 0.5)` |
| berkeley | `q.exp(1j * np.pi / 8 * (2 * A.x * B.x + A.y * B.y))` |
| molmer_sorensen | `q.exp(-0.5j * th * A.x * B.x)` |
| the 24 Clifford gates | `channel.cliffords(A)` |
| phase operator | `q.qft(d) * (2 * np.pi / N * d.n) * q.qft(d).dag` |
| phase_basis | `q.qft(d) * d.ket(m)` |
| squeezing of two modes | `q.exp((np.conj(z) * a.a * b.a - z * a.a.dag * b.a.dag) / 2)` |
| commutator | `x * y - y * x` |
| identity, zero | `1` and `0` in a sum, `q.op(np.eye(N), d)` |
| tunneling, qdiags, projection | `q.op(np.eye(N, k=1) + np.eye(N, k=-1), d)`, `q.op(np.diag(v, 1), d)`, `q.op(np.outer(u, v), d)` |
| bra, ket2dm | `psi.v.conj().T`, `psi.rho` |
| ket("01"), qutrit_basis | `A.ket(0) * B.ket(1)`, `[d.ket(k) for k in range(3)]` |
| maximally_mixed_dm | `q.state(np.eye(N) / N, d)` |
| spin_state(j, m) | `S.ket(int(j - m))` |
| state_number_enumerate, _index, index_number | `np.ndindex(*dims)`, `np.ravel_multi_index(k, dims)`, `np.unravel_index(i, dims)` |
| enr_destroy, enr_fock, enr_thermal_dm | `a.a`, `a.ket(1) * b.ket(2)`, `a.thermal(0.1) * b.thermal(0.1)` with `a, b = q.modes(2, most)` |

```python run
import qlay as q
import numpy as np
A, B, d = q.qubit(), q.qubit(), q.qudit(4)
half = q.exp(-1j * np.pi / 4 * A.x * B.x) * (A.ket(0) * B.ket(0))  # molmer_sorensen(pi / 2)
phase = q.qft(d) * (2 * np.pi / 4 * d.n) * q.qft(d).dag
print(half.measure(shots=1000), (q.qft(d) * d.ket(1)).mean(phase).round(3))
# prints
# {'00': 479, '11': 521} 1.571
```
