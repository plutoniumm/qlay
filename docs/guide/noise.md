# Noise

`c` is any part, `A` a qubit.

| Piece | Meaning |
| --- | --- |
| `c.loss(k)` | energy falls as `exp(-k t)`. `thermal=n` adds heating |
| `c.gain(k)` | energy rises |
| `c.dephase(k)` | coherence falls as `exp(-k t)` |
| `A.noise(T1, T2)` | on a qubit: loss and dephasing from lab times |
| `q.jump(op, k)` | your own: `sqrt(k) op` |

`noise` takes one piece or a list.

```python run
import math
import qlay as q
A = q.qubit()
half = A.rx(math.pi / 2)
r = q.run(0.5 * A.z, t=3, start=half * A.ket(0), noise=A.dephase(0.1))   # Ramsey
print(round(float((half * r).mean(A.z)[-1]), 3))   # -exp(-0.1 t) cos(t)
# prints
# 0.733
```

`steady` finds where noise settles:

```python run
import qlay as q
c = q.mode()
s = q.steady(c.n, c.loss(1, thermal=0.5))
print(round(float(s.mean(c.n)), 3))
# prints
# 0.5
```

More about noise: when somebody looks at what is lost, [watching a system](watch). When it has a temperature and remembers, [baths with memory](bath).
What it does to any state at all, [noise as a map](channel).
