# Watching a system

Noise is loss that nobody looks at. A detector looks. `detect=` takes one or a list, and `shots` is the number of runs.

**A detector is the loss itself: do not put that loss in `noise` too, or it counts twice.** `noise` is for what else is lost.

| Detector | Shows |
| --- | --- |
| `c.homodyne(k, phase=0)` | the light lost at rate `k`, as a current: `x`, or `p` at `phase=pi/2` |
| `c.heterodyne(k)` | `x` and `p` at once, as one complex current |
| `c.count(k)` | a click for each quantum that leaves |
| `q.watch(op, k)` | a meter on any operator |

`eff` is the share that is seen, from 0 to 1.

A meter on `A.z` makes a qubit choose. `r.runs(op)` is the mean in each run, `r.mean(op)` the mean over all of them.

```python run
import qlay as q
import numpy as np
A = q.qubit()
r = q.run(0, t=[0, 5], start=A.h * A.ket(0), detect=q.watch(A.z, 1), track=A.z, shots=8)
print(np.round(r.runs(A.z)[:, -1]))
# prints
# [-1.  1. -1.  1. -1.  1.  1. -1.]
```

`r.record` is what each detector showed, as (runs, detectors, times - 1): the mean current between two times, or the number of clicks.

```python run
import qlay as q
c = q.mode()
r = q.run(c.n, t=[0, 1, 2], start=c.ket(3), detect=c.count(1), track=c.n, shots=4)
print(r.record[:, 0].astype(int).tolist())   # clicks in each half
print(r.runs(c.n)[:, -1].round(6))           # 3 less the clicks
# prints
# [[3, 0], [2, 0], [1, 1], [1, 2]]
# [0. 1. 1. 0.]
```

`r.clicks` is when each click came: for each run a list of (time, detector), the detector by its place in `detect`.

```python run
import qlay as q
A = q.qubit()
r = q.run(2 * A.x, t=4, start=A.ket(1), detect=[A.count(1), A.count(0.5)], shots=3)
for run in r.clicks:
    print([(round(t, 2), d) for t, d in run])
# prints
# [(0.56, 0), (1.24, 0), (3.71, 0)]
# [(0.01, 0), (0.73, 1), (1.16, 1), (2.71, 1), (2.95, 0)]
# [(1.56, 0)]
```

A run with `method="jump"` has `r.clicks` too: there the number is that of the piece in `noise`. Both ways of `c.loss(k, thermal=n)`
are one piece.

With counters alone, leave `track` out if you can: `r.mean(c.n)`, `r.record` and `r.clicks` do not need it, and the mean of each
run can take 5 to 20 times as long when part of the loss goes unseen.

With `sem=` you say how sure to be, not how many runs. They go on until `r.sem` of all that is in `track`, at every time, is below it.
`shots` is then the most there may be, and a warning says so if that comes first. `method="jump"` takes it too.

```python run
import qlay as q
A = q.qubit()
r = q.run(A.x, t=[0, 1, 2], start=A.ket(1), detect=A.count(1), track=A.n, sem=0.01, shots=10000)
print(len(r.clicks), r.sem(A.n).max() < 0.01)
# prints
# 910 True
```

`record=` takes a record that was measured, shaped as `r.record`, and gives the states it tells of. No dice are used.

```python run
import qlay as q
A = q.qubit()
kw = dict(start=A.ket(1), detect=A.homodyne(1), track=A.z)
r = q.run(A.x, t=2, shots=3, **kw)
p = q.run(A.x, t=2, record=r.record, **kw)
print(r.runs(A.z)[:, -1].round(2))
print(p.runs(A.z)[:, -1].round(2))
# prints
# [-0.53  0.06  0.25]
# [-0.5   0.06  0.25]
```

A record holds no more than the mean between two times, so a run comes back from its own record a bit off: on average by about a third
of `k` times the time step (0.006 here), at worst by some times that, and 4 times less with 4 times as many times. With detectors that
disturb each other, as `A.homodyne` and a meter on `A.z`, it is more, and only halves. A record the state has no chance to give is
refused.

Heterodyne light of a laser pulse: `sqrt(2 k eff) mean(a)`, and noise.

```python run
import qlay as q
c = q.mode()
r = q.run(0, t=[0, 0.1], start=c.coherent(2 + 1j), detect=c.heterodyne(1), shots=4000)
print(r.record.mean().round(1))
# prints
# (2.8+1.3j)
```

`d.signal` is what `d` shows now, as a number in `H`: feedback. Here each click flips the qubit back up.

```python run
import qlay as q
import numpy as np
A = q.qubit()
d = A.count(1)
r = q.run(np.pi / 2 * d.signal * A.x, t=[0, 5], start=A.ket(1), detect=d, track=A.n)
print(r.mean(A.n).round(3), r.record.mean().round(1))
# prints
# [1. 1.] 5.0
```

A current can push as well. This one holds light still that would fall as `exp(-t / 2)`.

```python run
import qlay as q
c = q.mode()
d = c.homodyne(1)
r = q.run(0.5 / 2**0.5 * d.signal * c.p, t=[0, 4], start=c.coherent(2), detect=d, track=c.x)
print(r.mean(c.x).round(1))
# prints
# [2.8 2.8]
```

A heterodyne signal is complex, so `H` takes the term and its mirror, `X + X.dag`. One part of it is `d.signal.real` or `d.signal.imag`.

```python run
import qlay as q
c = q.mode()
d = c.heterodyne(1)
X = 0.5j / 2**0.5 * d.signal * c.a.dag
r = q.run(X + X.dag, t=[0, 4], start=c.coherent(1 + 2j), detect=d, track=c.a)
print(r.mean(c.a).round(1))
# prints
# [1.+2.j 1.+2.j]
```

With units, what stands beside a current has one too: `0.3 * q.MHz**0.5 * d.signal * A.y`. Beside clicks it has none.

In a sweep, all values share the same dice: run 7 of one value has the luck of run 7 of the next. What stands beside a current may be
swept, as `q.sweep([0.1, 0.2]) * d.signal * A.y`, but not what stands beside clicks: do those one by one.

`r.sem(op)` is the random error of `r.mean(op)`. It is 0 where all runs are equal, as at the start.

## `H` that follows the state

Many equal things that all pull on each other can be replaced by one, which feels the mean of the others. `q.mean(op)` is that mean at each moment, as a number in `H` or in a rate. Nobody looks here, so there is no detector and no chance.

This is one spin of a big magnet. A field turns it over, unless the pull of the others holds it.

```python run
import qlay as q
A = q.qubit()
for J in (0, 2):
    H = -J * q.mean(A.z) * A.z - 0.5 * A.x
    r = q.run(H, t=[0, 1, 2, 3], start=A.ket(0))
    print(J, r.mean(A.z).round(2))
# prints
# 0 [ 1.    0.54 -0.42 -0.99]
# 2 [1.   0.88 0.96 0.94]
```

`H` must stay hermitian. Where `op` is not, add the mirror: `g * (q.mean(c.a) * c.a.dag + q.mean(c.a.dag) * c.a)`.

Such a model can make a small error grow. `r.err` counts that in, and the run works more finely where it has to.

`q.mean` works in `q.run` only, and not with `detect=` or `method="jump"`.
