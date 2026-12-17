# A Bell test

Two qubits and one gate. The CHSH sum passes the classical limit of 2.

```python run
import qlay as q
A, B = q.qubit(), q.qubit()
psi = q.cx(A, B) * A.h * (A.ket(0) * B.ket(0))
s = 2 ** -0.5
b0, b1 = s * (B.z + B.x), s * (B.z - B.x)
E = lambda a, b: float(psi.mean(a * b).real)
S = E(A.z, b0) + E(A.z, b1) + E(A.x, b0) - E(A.x, b1)
print(round(S, 3))
assert abs(S - 2 ** 1.5) < 1e-6
# prints
# 2.828
```
