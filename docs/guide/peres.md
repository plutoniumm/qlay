# A Peres-Mermin square

Nine two-qubit observables. Each row and column commutes and multiplies to +1, except the last column: -1. No fixed list of answers fits, so the sum below reaches 6 where any fixed list gets 4 at most.

```python run
import qlay as q
A, B = q.qubit(), q.qubit()
sq = [[A.x, B.x, A.x * B.x],
      [B.z, A.z, A.z * B.z],
      [A.x * B.z, A.z * B.x, A.y * B.y]]
psi = A.ket(0) * B.ket(0)          # any state gives the same

def check(ops, sign):
    n = psi.measure(ops, shots=200)
    return sign * sum(k[0] * k[1] * k[2] * m for k, m in n.items()) / 200

total = sum(check(row, 1) for row in sq)
total += sum(check([sq[0][j], sq[1][j], sq[2][j]], -1 if j == 2 else 1) for j in range(3))
print(total)
assert abs(total - 6) < 1e-9
# prints
# 6.0
```
