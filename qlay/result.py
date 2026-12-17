"""What run gives back. docs/contract.md section 3."""

import copy
import json
import os
from numbers import Integral

import numpy as np

from . import check as chk
from .check import PhysicsError
from .fn import Sweep, sweeps
from .op import Op, Part, mark
from .parts import _Shared
from .state import BALL, State, _only
from .units import Qty, split, unit


def key(o):
    """An operator by value, as text: equal terms give equal keys, so a fresh c.x finds the tracked one."""
    return ";".join(f"{x.c!r}*" + "*".join(f"{[p._key() for p in g.parts]}{mark(g)}" for g in x.f) for x in o.terms)


def _qty(m, o, n=1):
    """m in the unit of o's numbers to the power n, when they have one. 0 has every unit."""
    ds = {tuple(x.c.dim) if x.c.dim and any(x.c.dim) else (0, 0) for x in o.terms if not chk._nil(x.c)}
    if len(ds) > 1:
        raise PhysicsError(f"The numbers in {o} have different units. Give them all the same unit, or none.")
    d = ds.pop() if ds else (0, 0)
    return Qty(m, tuple(n * a for a in d)) if any(d) else m


class Result:
    """States over time, one row per swept value. Swept axes come first in every array, time last."""

    _seen = None

    def __init__(
        self, t, parts, v, mean, sem, keys, axes, err, device, method, kept, checked=True, seen=None, clicks=None
    ):
        self.t, self.parts, self._v, self._mean, self._sem, self._keys = t, list(parts), v, mean, sem, list(keys)
        self._axes, self._err, self.device, self.method, self._kept, self._checked = (
            axes,
            err,
            device,
            method,
            kept,
            checked,
        )
        self.dims = [max(row[-1].dims[k] for row in v) for k in range(len(self.parts))]
        self._clicks = clicks  # (how many in each run, then of all in turn the time and what clicked), or None
        if seen:
            self._see(seen)

    def _see(self, seen):
        """Of a watched run: what each detector showed, the tracked means of each run, and the unit of a current.
        record is (shots, detectors, times - 1): the mean current, or the number of clicks, between two times."""
        self._seen, (y, _, d) = seen, seen
        y = self._shape(y) if self._axes else y[0]
        self.record = Qty(y, d) if any(d) else y

    def __getattr__(self, name):
        if name == "record":
            raise PhysicsError("Nothing was watched in this run. Give a detector, as in detect=c.homodyne(1).")
        if name == "clicks":
            return self._list()
        raise AttributeError(f"A result has no {name!r}.")

    def __dir__(self):
        return [*super().__dir__(), *["clicks"] * (self._clicks is not None and len(self._v) == 1)]

    def _list(self):
        """r.clicks: for each run a list of (time, which detector, or which piece of noise)."""
        if self._clicks is None:
            raise PhysicsError(
                "This run has no list of clicks. A counter gives one, as detect=c.count(1), and so do random jumps,"
                ' method="jump". A record you give says how many clicks came, not when.'
            )
        if len(self._v) > 1:
            raise PhysicsError("r.clicks is for one run: pick one swept value with r[i].")
        (n, at, who), d = self._clicks, split(self.t)[1]
        all = list(zip([Qty(x, d) for x in at.tolist()] if any(d) else at.tolist(), who.tolist()))
        return [all[e - k : e] for e, k in zip(np.cumsum(n[0]), n[0])]

    def _shape(self, x):
        return np.reshape(x, [len(a.vals) for a in self._axes] + list(np.shape(x)[1:]))

    @property
    def last(self):
        """The last state. Swept over one list, it is one state with that axis; over more, a list of states."""
        s = [row[-1] for row in self._v]
        if len(s) == 1 or len(self._axes) > 1:
            return s[0] if len(s) == 1 else s
        dims = [max(x.dims[k] for x in s) for k in range(len(self.parts))]
        vs = [x._to(self.parts, dims)[0] for x in s]
        r = max(v.shape[1] for v in vs)
        return State(self.parts, dims, [np.pad(v, [(0, 0), (0, r - v.shape[1])]) for v in vs], self._axes[0])

    @property
    def states(self):
        """The state at each time of r.t, for one run that kept them all."""
        if len(self._v) > 1:
            raise PhysicsError("r.states is for one run: pick one swept value with r[i].")
        if not self._kept:
            raise PhysicsError("This run kept only its last state: use r.last, or track= the operators you follow.")
        return list(self._v[0])

    @property
    def axes(self):
        """The swept values, one list per sweep, in their unit when they have one, as r.t."""
        return [Qty(a.vals, a.dim) if any(a.dim) else a.vals for a in self._axes]

    @property
    def err(self):
        return self._shape(self._err) if self._axes else float(self._err[0])

    def mean(self, o):
        """The mean of operator o at each time, as r.mean(c.n). A swept run gives one row per swept value."""
        return _qty(self._avg(o), o)

    def _avg(self, o):
        if not isinstance(o, Op):
            raise PhysicsError(f"mean takes an operator, such as c.n. You gave {o!r}.")
        for p in o.parts:
            if p not in self.parts:
                raise PhysicsError(
                    f"This run has no {chk._name(p)}: its parts are {', '.join(chk._name(x, self.parts) for x in self.parts)}."
                    " A part made again by a re-run cell, or an"
                    ' unnamed part after q.load, is a new part. Re-run the cells in order, or name parts: q.mode("c").'
                )
        k = key(o)
        if self._kept:
            m = self._all(o)
        elif k in self._keys:
            m = self._mean[..., self._keys.index(k)]
            m = m.real if np.isrealobj(self._v[0][-1]._mean(o)) else m
        else:
            raise PhysicsError(
                f"This run kept only its last state and the means in track, and {o} is not one of them."
                f" Run again with track={o}, or use r.last."
            )
        return self._shape(m) if self._axes else m[0]

    def _all(self, o, pick=None):
        """The mean of o in every state, (row, time), with all states of one size in one go. A list of this run in o
        gives each row its own value, pick; any other list adds an axis."""
        own = sweeps(*(x.c for x in o.terms))
        if own and pick is None:
            n = [len(a.vals) for a in own]
            if any(a not in self._axes for a in own):
                return np.stack([self._all(o, np.full(len(self._v), j)) for j in range(np.prod(n))], -1)
            row = np.unravel_index(np.arange(len(self._v)), [len(a.vals) for a in self._axes])
            pick = np.ravel_multi_index([row[self._axes.index(a)] for a in own], n)
        same, m, real = {}, np.zeros((len(self._v), len(self._v[0])), complex), True
        for b, row in enumerate(self._v):
            for i, s in enumerate(row):
                same.setdefault((*s.dims, s.v.shape[1]), []).append((b, i, s))
        for g in same.values():
            n = max(1, 2**20 // g[0][2].v.size)  # 16 MB of them at a time
            for k in range(0, len(g), n):
                b, i, s = zip(*g[k : k + n])
                x = s[0]._mean(o, np.array([y.v for y in s]), slice(None) if pick is None else pick[list(b)])
                m[b, i], real = x, real and np.isrealobj(x)
        return m.real if real else m

    def sem(self, o):
        """The random error of r.mean(o), one standard error, from random or watched runs. An exact run has none: 0."""
        m, k = self._avg(o), key(o)
        if self.method == "exact" or k not in self._keys:
            return _qty(np.zeros(np.shape(m)), o)
        s = self._sem[..., self._keys.index(k)]
        return _qty(self._shape(s) if self._axes else s[0], o)

    def runs(self, o):
        """The mean of o in each watched run, (shots, times), for an operator in track."""
        self.record, self._avg(o)  # for their messages
        if key(o) not in self._keys or self._seen[1] is None:
            raise PhysicsError("The runs of this operator were not kept. Add it to track=[...] and run again.")
        m = self._seen[1][..., self._keys.index(key(o))]
        m = m.real if np.isrealobj(self._v[0][-1]._mean(o)) else m
        return _qty(self._shape(m) if self._axes else m[0], o)

    def var(self, o):
        """The spread of o at each time: mean(o.dag * o) - |mean(o)|^2, in o's unit squared."""
        return _qty(self._avg(o.dag * o) - abs(self._avg(o)) ** 2, o, 2)

    def _each(self, how, *a, **k):
        out = [getattr(row[-1], how)(*a, **k) for row in self._v]
        return out[0] if len(out) == 1 else out

    def part(self, *parts):
        return self._each("part", *parts)

    def measure(self, ops=None, shots=1000, seed=0, povm=None):
        return self._each("measure", ops, shots, seed, povm)

    def wigner(self, part=None, x=None, p=None):
        return self._each("wigner", part, x, p)

    def husimi(self, part=None, x=None, p=None):
        return self._each("husimi", part, x, p)

    def wave(self, part, x):
        return self._each("wave", part, x)

    def plot(self, *ops):
        from . import plot  # here, so that import qlay does not import matplotlib

        return plot.plot(self, *ops)

    def movie(self, part=None, draw=None):
        """One picture per saved state, as a matplotlib animation: the Wigner picture, or draw. That is any picture in
        plot that takes a state, as r.movie(A, plot.bars) or r.movie(plot.matrix), or your own, from a state to a figure.
        """
        from matplotlib import pyplot as plt
        from matplotlib.animation import FuncAnimation
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        from . import plot

        if len(self._v) > 1 or not self._kept:
            raise PhysicsError("A movie needs every state of one run. Pick one swept value with r[i].")
        if callable(part):
            part, draw = None, part
        draw = draw or plot.wigner

        def picture(s):  # the figure, and what in it has a colour scale
            f = (draw(s) if part is None else draw(s, part)) if callable(draw) else draw
            if not isinstance(f, Figure):
                raise PhysicsError(
                    "draw is a picture, such as plot.bars, or your own function from a state to a matplotlib figure."
                    + (f" Yours made {f}." if callable(draw) else f" You gave {draw!r}.")
                )
            plt.close(f)
            return f, [c for a in f.axes for c in (*a.collections, *a.images) if c.get_array() is not None]

        if draw in (plot.wigner, plot.husimi):  # one figure, and only its colours change
            part = _only(self.parts, "movie") if part is None else part
            fig, maps = picture(self._v[0][0])
            grid = plot.TILES if part.kind in BALL else ()
            ws = [getattr(s, draw.__name__)(part, *grid).ravel() for s in self._v[0]]
            top = max(abs(w).max() for w in ws)
            for c in maps:
                c.set_clim(-top if draw is plot.wigner else 0, top)
            fig.draw_without_rendering()
            fig.set_layout_engine(None)  # laid out once, not for every frame. "none" would still draw each one twice

            def step(i):
                for c in maps[:-1]:  # the last one is the colour bar's own
                    c.set_array(ws[i])

        else:  # ponytail: a new figure for each frame, 0.1 s; change its data in place if long movies get too slow
            ends = [[c.get_clim() for c in picture(s)[1]] for s in self._v[0]]
            ends = np.reshape(ends, (len(ends), -1, 2))
            ends = np.stack([ends[..., 0].min(0), ends[..., 1].max(0)], 1)  # one scale for the whole movie

            def frame(i):  # drawn when it is shown, so a long movie takes no memory
                f, maps = picture(self._v[0][i])
                for c, e in zip(maps, ends):
                    c.set_clim(*e)
                page = FigureCanvasAgg(f)
                page.draw()
                return np.asarray(page.buffer_rgba())

            first = frame(0)
            fig = plt.figure(figsize=np.divide(first.shape[1::-1], plt.rcParams["figure.dpi"]))
            ax = fig.add_axes((0, 0, 1, 1))
            ax.axis("off")
            im = ax.imshow(first)
            step = lambda i: im.set_data(frame(i))  # noqa: E731

        a = FuncAnimation(fig, step, len(self._v[0]))
        plt.close(fig)  # a notebook shows the movie, not also its first frame left open
        a._repr_html_ = a.to_jshtml
        return a

    def __getitem__(self, i):
        n = len(self._axes[0].vals) if self._axes else 0
        if not n:
            raise PhysicsError("Nothing was swept in this run, so it has no r[i]. Use r itself.")
        if isinstance(i, bool) or not isinstance(i, Integral) or not -n <= i < n:
            raise PhysicsError(f"r[i] picks one swept value: a whole number from 0 to {n - 1}. You gave {i!r}.")
        idx = np.arange(len(self._v)).reshape([len(a.vals) for a in self._axes])[i].ravel()
        r = copy.copy(self)
        r._v, r._mean, r._sem, r._err, r._axes = (
            [self._v[b] for b in idx],
            self._mean[idx],
            self._sem[idx],
            self._err[idx],
            self._axes[1:],
        )
        if self._seen:
            y, m, d = self._seen
            r._see((y[idx], m if m is None else m[idx], d))
        if self._clicks:
            n, *rest = self._clicks
            keep = np.isin(np.repeat(np.arange(len(n)), n.sum(1)), idx)
            r._clicks = (n[idx], *(x[keep] for x in rest))
        return r

    def __rmul__(self, g):  # a gate, or a map, on every state
        from .channel import Map  # here, as channel is made from run and run from this

        if not isinstance(g, (Op, Map)):
            return NotImplemented
        r = copy.copy(self)
        r._v, r._keys = [[g * s for s in row] for row in self._v], []
        return r

    __rmatmul__ = __rmul__

    def __mul__(self, o):
        raise PhysicsError("A gate goes first, as in A.x * r: it then acts on every state of the run.")

    def __repr__(self):
        t, d = split(self.t)
        name, size = unit(self.t) if any(d) else ("", 1)
        names = ", ".join(chk._name(p, self.parts) for p in self.parts)
        err = np.max(self._err)
        lines = [
            f"Result: {len(t)} times from {t[0] / size:g} to {t[-1] / size:g}{' ' * bool(name)}{name},"
            f" {self.method} on {self.device}",
            f"  parts {names}, sizes {self.dims}"
            + (f", error up to {err:.1e}" if err else "")
            + ("" if self._checked else ", unchecked"),
        ]
        if self.method != "exact":
            sem = self._sem[..., : self._sem.shape[-1] // 2]  # the other half is of o.dag * o, for var
            lines += [f"  random error up to {np.max(sem, initial=0):.2g}, more shots make it smaller"]
        lines += [
            f"  swept {a.name or 'values'}: {x if isinstance(x, Qty) else x.tolist()}"
            for a, x in zip(self._axes, self.axes)
        ]
        lines += [] if self._kept else ["  kept: the last state and tracked means only"]
        return "\n".join(lines)

    def save(self, path):
        """A plain .npz: a small JSON header and arrays, no pickle."""
        t, d = split(self.t)
        head = {
            "parts": [[p.kind, p.name, p.dim, *([len(p.modes), p.most] if p.modes else [])] for p in self.parts],
            "axes": [[a.name, list(a.dim)] for a in self._axes],
            "dims": [[s.dims for s in row] for row in self._v],
            "keys": self._keys,
            "t": list(d),
            "device": self.device,
            "method": self.method,
            "kept": self._kept,
            "checked": self._checked,
            "seen": self._seen and list(self._seen[2]),
        }
        v = {f"v{b}_{i}": s.v for b, row in enumerate(self._v) for i, s in enumerate(row)}
        v.update({f"a{j}": a.vals for j, a in enumerate(self._axes)})
        v.update({k: x for k, x in zip(("record", "runs"), self._seen or ()) if x is not None})
        v.update(zip(("count", "when", "who"), self._clicks or ()))
        np.savez(path, head=np.array(json.dumps(head)), t=t, err=self._err, mean=self._mean, sem=self._sem, **v)


def load(path):
    """A result saved with r.save(path). Named parts match by name, so r.mean(c.n) works again."""
    path = next((p for p in (path, f"{path}.npz") if os.path.exists(p)), None) or path  # numpy adds .npz on save
    if not os.path.exists(path):
        raise PhysicsError(f"There is no saved result at {path!r}. Check the name and folder, or save one with r.save.")
    with open(path, "rb") as f:
        try:
            z = np.load(f, allow_pickle=False)
            h = json.loads(str(z["head"]))
        except (KeyError, IndexError, ValueError, OSError):
            raise PhysicsError(f"{path!r} is not a result saved with r.save.") from None
        parts = [
            _Shared(*x, name and name[: name.rindex(",")]) if x else Part(name, dim, kind)
            for kind, name, dim, *x in h["parts"]
        ]
        v = [[State(parts, d, z[f"v{b}_{i}"]) for i, d in enumerate(row)] for b, row in enumerate(h["dims"])]
        axes = [Sweep(Qty(z[f"a{j}"], tuple(d)) if any(d) else z[f"a{j}"], n) for j, (n, d) in enumerate(h["axes"])]
        t = Qty(z["t"], h["t"]) if any(h["t"]) else z["t"]
        mean, sem, err = z["mean"], z["sem"], z["err"]
        seen = (z["record"], z["runs"] if "runs" in z else None, tuple(h["seen"])) if h.get("seen") else None
        clicks = (z["count"], z["when"], z["who"]) if "who" in z else None
        how = (h["device"], h["method"], h["kept"], h["checked"])
        return Result(t, parts, v, mean, sem, h["keys"], axes, err, *how, seen, clicks)
