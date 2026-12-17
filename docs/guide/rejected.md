# What gets rejected, and big jobs

Inputs that nature does not allow stop before the run, with a plain message.

```python run
import qlay as q
A, c = q.qubit(), q.mode()
for bad in [
    lambda: q.run(0.1 * c.a.dag * A.a, t=1),                     # H has no mirror term
    lambda: q.run(0, t=1, start=A.ket(1), noise=A.loss(-0.05)),  # negative rate
    lambda: A.noise(80 * q.us, 200 * q.us),                      # T2 above 2 T1
    lambda: q.spin(0.7),                                         # not a half number
]:
    try:
        bad()
    except q.PhysicsError as e:
        print(e)
```

- A state given as an array must have total chance 1.
- A part used in `noise` or `start` must be in `H` or `start`.
- Every result is checked on the way out. `check=False` turns input checks off for one run.

## Big jobs and the GPU

Modes grow by themselves; `dim=` fixes a size, which is checked against the state (`check=False` lets a too small one through). `device="auto"` picks the GPU only for big jobs. `method="jump"` uses random runs with `shots` and `seed`. `track=[ops]` records extra things when states are too big to keep.

```python run
import qlay as q
c = q.mode()
r = q.run(0, t=2, start=c.coherent(2), noise=c.loss(1), track=[c.n])
print(r.device, r.method)
```

Random runs have error bars: `r.sem(op)` is one standard error of `r.mean(op)`. An exact run has none, so it is 0. More `shots` shrink it.

```python run
import qlay as q
c = q.mode()
H = 0.3 * (c.a + c.a.dag)
r = q.run(H, t=4, start=c.coherent(2), noise=[c.loss(0.5), c.dephase(0.2)], method="jump", shots=200, tol=1e-2)
print(round(float(r.mean(c.n)[-1]), 2), "+-", round(float(r.sem(c.n)[-1]), 2))
```
