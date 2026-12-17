# Start here

qlay simulates quantum systems. Build parts, put them in an `H`, and `run`.

```python run
import qlay as q
A = q.qubit()
r = q.run(0.5 * A.x, t=3.1416, start=A.ket(0))   # a pi pulse
print(round(float(r.mean(A.n)[-1]), 3))          # the qubit flipped
# prints
# 1.0
```

- `hbar = 1`. Energies and rates share one unit. Time is one over that unit.
- `r.mean(op)` is a numpy array over time.
- The same cell gives the same answer every time.

A cavity that leaks:

```python run
import qlay as q
c = q.mode()
r = q.run(0, t=5, start=c.coherent(2), noise=c.loss(0.5))
print(r.mean(c.n)[[0, -1]].round(2))   # photons fall as exp(-0.5 t)
```

`r.states` is the state at each time of `r.t`. `r.last` is the final one.

```python run
import qlay as q
A = q.qubit()
r = q.run(0.5 * A.x, t=3.1416, start=A.ket(0))
print(len(r.states), round(float(r.states[50].mean(A.n)), 3))   # halfway
# prints
# 101 0.5
```

Keep a run and read it later. Name a part (`q.mode("c")`) so that it is the same part after loading.

```python run
import qlay as q
c = q.mode("c")
r = q.run(0, t=5, start=c.coherent(2), noise=c.loss(0.5))
r.save("run.qlay")
print(q.load("run.qlay").mean(c.n)[-1] == r.mean(c.n)[-1])
# prints
# True
```

Next: [parts and states](parts), [noise](noise), and [pulses, sweeps and units](time). After that, what you need:
[numbers about states](info), [noise as a map](channel), [watching a system](watch), [light that comes out](optics),
[baths with memory](bath), [drives that repeat](floquet), [many identical spins](spins), [pulse design and fits](control).
Every name is on the [reference](../reference) page.
