"""Pulse design and fits to lab data: pulse, fit. docs/contract.md section 8."""

import inspect
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from numbers import Integral, Real

import numpy as np

from . import check as chk
from .check import PhysicsError
from .fn import Sweep, data, sweeps
from .low import mat
from .op import Op, Part, rise, shells, touched
from .result import Result
from .run import NOISE, _args, _flat, _fns, _levels, _op, run
from .state import State, _unit
from .units import Qty, split, unit

__all__ = ["Fit", "Pulse", "fit", "pulse"]
DRIVES = "drives is an operator such as A.x, or a list of them"
TRIES = 5  # first guesses a search starts from, each from its own seed
MEM = 1 << 30  # 1 GB: the most a search may hold


def _wear(v, d):
    """v with the unit d, or v as it is when d is none."""
    return Qty(v, d) if any(d) else v


# pulse


class Pulse:
    """H holds the drives found and goes straight into q.run. drives: one curve each, 0 once the pulse is over. values:
    their heights, one per step. fidelity: 0 to 1, how well the goal is met, with the noise when some was given."""

    def __init__(self, H, drives, values, fidelity, clean, t, ops):
        self.H, self.drives, self.values, self.fidelity, self._clean = H, drives, values, fidelity, clean
        self._t, self._ops = t, ops

    def __repr__(self):
        n, k = len(self.drives), len(split(self.values[0])[0])
        clean = "" if self.fidelity == self._clean else f" with noise, {self._clean:.6f} without"
        t = self._t if isinstance(self._t, Qty) else f"{self._t:g}"
        return f"Pulse: {n} drive{'s' * (n > 1)}, {k} steps over {t}, fidelity {self.fidelity:.6f}{clean}"

    def plot(self):
        """Each drive against time. Gives a matplotlib figure."""
        from . import plot

        t, label = plot._plain(self._t, "t")
        dims, ys = {split(v)[1] for v in self.values}, [split(v)[0] for v in self.values]
        name = "drive"
        if len(dims) == 1:  # one unit for all
            ys, name = plot._plain(_wear(np.array(ys), dims.pop()), name)
        fig, ax = plot._fig()
        for k, (y, o) in enumerate(zip(ys, self._ops)):
            ax.stairs(y, np.linspace(0, t, len(y) + 1), baseline=None, color=plot.COLORS[k % 6], label=plot._say(o))
        ax.set(xlabel=label, ylabel=name)
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
        return fig


def _spots(parts, dims, named):
    """For each level of these parts, its place among the levels of what the goal names, and its place among those of
    all else. named: the goal's parts, each with the modes it names where modes share their photons (q.modes)."""
    ours, rest = [np.zeros(np.prod(dims), int)], [np.zeros(np.prod(dims), int)]
    for p, i in zip(parts, np.indices(dims).reshape(len(dims), -1)):
        if p.modes and p in named:
            for to, on in ((ours, True), (rest, False)):  # place 0: no photons
                held = shells(len(p.modes), p.dim)[0] * [(k in named[p]) == on for k in range(len(p.modes))]
                to.append(np.unique(held, axis=0, return_inverse=True)[1].ravel()[i])
        else:
            (ours if p in named else rest).append(i)
    return tuple(np.ravel_multi_index(x, [a.max() + 1 for a in x]) for x in (ours, rest))


def _gate(g, named):
    """The starts a gate acts on, as the columns of one State, and where it takes each. Levels on which its matrix is 0,
    as those past a small matrix on a mode, are not asked about. Modes that share photons with its own are empty."""
    ps, n, was = g.parts, 4, None
    if not ps or _unit(g) or sweeps(*_fns(g)):
        raise PhysicsError(f"goal is one gate, such as A.x or q.cz(A, B), or a state. You gave {g!r}.")
    while True:
        dims = [p.dim or n for p in ps]
        m = mat(g, ps, dims) * (_spots(ps, dims, named)[1] == 0)
        e, u = np.linalg.eigh(m.conj().T @ m)
        on = e > 0.5
        good, free = abs(e - on).max() < 1e-6 and on.sum() > 1, None in [p.dim for p in ps]
        if good and (was == on.sum() or not free):
            ps = [p.only(named[p]) if p.modes else p for p in ps]  # so that a start may speak about its other modes
            return State(ps, dims, u[:, on]), State(ps, dims, m @ u[:, on])
        was, n = on.sum() if good else None, 2 * n
        if not free or np.prod([p.dim or n for p in ps]) > 256:  # on a mode: not settled at any size up to this
            break
    raise PhysicsError(
        "goal is not a gate: a gate keeps the length of every state it acts on, and acts on two levels or more."
        " On a mode, say which levels it acts on: a small matrix, as q.op([[0, 1], [1, 0]], c), or, where the size is"
        " set, one that is 0 on the other levels."
    )


def _score(out, x, to):
    """The mean chance, over all starts, that the goal is met (Pedersen, Moller and Molmer 2007), and its slope in x*.
    out (G, d): where each of d starts should go. x (D, d, m): where they went, with m ways it can happen. to: as from
    _spots, for all else may end anywhere. d = 1 is a state."""
    d = out.shape[1]
    t = np.zeros((len(out), to[1].max() + 1, *x.shape[1:]), complex)
    t[to] = x
    m = np.einsum("gi,gkjm->kmij", out.conj(), t, optimize=True)
    tr = np.trace(m, axis1=2, axis2=3)
    f = (np.sum(abs(m) ** 2) + np.sum(abs(tr) ** 2)) / (d * d + d)
    y = np.einsum("gi,kmij->gkjm", out, m + tr[:, :, None, None] * np.eye(d), optimize=True) / (d * d + d)
    return f, y[to]


def _eigh(m):
    """eigh of many matrices, big ones side by side: numpy does them one by one, and lets other threads run."""
    n = int(os.environ.get("RAYON_NUM_THREADS") or 0) or os.cpu_count() or 1  # as many as the core uses
    if m.shape[-1] < 40 or n == 1:
        return np.linalg.eigh(m)
    with ThreadPoolExecutor(n) as pool:
        e, v = zip(*pool.map(np.linalg.eigh, np.array_split(m, min(n, len(m)))))
    return np.concatenate(e), np.concatenate(v)


def _bend(x, most):
    """most sin(x / most), which stays within most, and its slope. With no limit (inf) it is x."""
    bent = np.isfinite(most)[:, None]
    lim = np.where(bent, most[:, None], 1.0)
    return np.where(bent, lim * np.sin(x / lim), x), np.where(bent, np.cos(x / lim), 1.0)


def _loss(h, hs, x0, out, most, top, to):
    """1 - fidelity, plus the chance in the levels top (a weight each) after every step, so that no mode is driven into
    its cut, and the exact slope, as a function of x (drives, steps). Each step is exp(-i (h + sum_k w_k hs_k)) with
    w = _bend(x, most); its derivative goes through its eigenvectors (GRAPE: Khaneja et al. 2005; de Fouquieres et al.
    2011)."""
    D, shape = len(h), x0.shape
    top = top[:, None] / shape[1]

    def f(x):
        w, dw = _bend(x, most)
        e, v = _eigh(h + np.einsum("ks,kab->sab", w, hs))
        vh = v.conj().swapaxes(1, 2)
        u = (v * np.exp(-1j * e)[:, None, :]) @ vh
        xs, ys = [x0.reshape(D, -1)], []
        for a in u:
            xs.append(a @ xs[-1])
        val, y = _score(out, xs[-1].reshape(shape), to)
        y = y.reshape(D, -1)
        for a, c in zip(u[::-1], xs[:0:-1]):
            y = y - top * c
            ys.append(y)
            y = a.conj().T @ y
        val = val - np.sum(top * abs(np.array(xs[1:])) ** 2)
        a, b, g = vh @ np.array(ys[::-1]), vh @ np.array(xs[:-1]), np.empty_like(x)
        n = max(1, 2**20 // D**2)  # steps at a time, to hold few matrices
        for i in (slice(k, k + n) for k in range(0, len(e), n)):
            p, q = e[i, :, None] / 2, e[i, None, :] / 2
            z = np.exp(-1j * (p + q)) * np.sinc((p - q) / np.pi) * (a[i].conj() @ b[i].swapaxes(1, 2))
            z = v[i].conj() @ z @ v[i].swapaxes(1, 2)
            g[:, i] = 2 * np.einsum("kab,sab->ks", hs, z, optimize=True).imag
        return 1 - val, -g * dw

    return f


def _climb(f, x, goal, rounds=500):
    """L-BFGS (Nocedal and Wright, algorithm 7.4): follow f down from x until it is under goal, or gets nowhere."""
    (y, g), mem, past = f(x), [], []
    for _ in range(rounds):
        past.append(y)
        if y <= goal or len(past) > 20 and past[-21] - y < 0.01 * y:  # at 1% in 20 rounds it would take for ever
            break
        d, a = -g, []
        for s, z in reversed(mem):
            a.append(np.vdot(s, d) / np.vdot(s, z))
            d = d - a[-1] * z
        d = d * (np.vdot(*mem[-1]) / np.vdot(mem[-1][1], mem[-1][1]) if mem else 1 / max(np.linalg.norm(g), 1e-300))
        for (s, z), b in zip(mem, reversed(a)):
            d = d + (b - np.vdot(z, d) / np.vdot(s, z)) * s
        step, down = 1.0, np.vdot(g, d)
        while True:
            y1, g1 = f(x + step * d)
            if y1 <= y + 1e-4 * step * down:
                break
            step *= np.clip(-down * step / (2 * (y1 - y - step * down)), 0.1, 0.5)  # the dip of the parabola
            if step < 1e-9:
                return x, y
        s, z = step * d, g1 - g
        if np.vdot(s, z) > 1e-12 * np.linalg.norm(s) * np.linalg.norm(z):
            mem = [*mem[-19:], (s, z)]
        x, y, g = x + s, y1, g1
    return x, y


def _curve(t, dim, u, unit):
    """One drive as a curve: flat pieces of equal length, and 0 from t on. Each jump is a straight line over a hair just
    before it, as in q.step."""
    b = np.linspace(0, t, len(u) + 1)
    x = np.r_[0, np.stack([b[1:] * (1 - 1e-12), b[1:]], 1).ravel()]
    return data(_wear(x, dim), _wear(np.r_[np.repeat(u, 2), 0], unit))


def pulse(H, drives, goal, t, start=None, steps=100, most=None, noise=None, tol=1e-3, seed=0):
    """Find how to drive a system so that it makes a gate or a state, and give back a Pulse p: p.H goes into q.run.

    H: the energy without drives, or 0.
    drives: the operators you can turn up and down, as [A.x, A.y].
    goal: a gate, as q.cz(A, B), or a pure state, as c.ket(1). Parts it does not name may end anywhere.
    t: how long the pulse is.
    start: the state at time 0, for a goal that is a state. For a gate, the state of the parts it does not name. Parts
    left out start in ket(0).
    steps: how many flat pieces of equal length a drive has.
    most: the largest size of a drive, up or down: one number, or one for each drive.
    noise: the pulse is found without it, and p.fidelity is then worked out with it.
    tol: how far the fidelity may be under 1, without noise.
    seed: where the random first guesses come from.
    """
    _args(tol=tol, seed=seed)
    H, ops, jumps = _op(H), _flat(drives, DRIVES), _flat(noise, NOISE)
    T, tu = split(t)
    if not ops:
        raise PhysicsError(f"{DRIVES}. You gave none.")
    if isinstance(T, bool) or not isinstance(T, Real) or not 0 < T < np.inf:
        raise PhysicsError(f"t is how long the pulse is: one time above 0, as 50*q.ns. You gave {t!r}.")
    if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 1:
        raise PhysicsError(f"steps is a whole number above 0, as 100. You gave {steps!r}.")
    if sweeps(*_fns(H, *ops, *jumps)):
        raise PhysicsError("pulse finds one pulse for one system: no lists. Make one for each value with a loop.")
    if any(chk._live(c) for c in _fns(H, *ops)):
        raise PhysicsError(
            "pulse finds the change in time itself, so H and drives take numbers that stay fixed. Write H in the frame"
            " that turns with the drive, as T.H - w*T.n."
        )
    [chk.herm(o) for o in (H, *ops)]
    us = [tuple(a - b for a, b in zip((-1, 0) if any(tu) else (0, 0), _unit(o) or (0, 0))) for o in ops]
    whole = sum((_wear(1.0, d) * o for o, d in zip(ops, us)), H)
    chk.units(whole, t, jumps)
    [chk.rate(o.rate, "a noise rate", t) for o in jumps if hasattr(o, "rate")]
    each = _list(most)
    each = each * len(ops) if len(each) == 1 else each
    if len(each) != len(ops):
        raise PhysicsError(f"most is one number, or one for each of the {len(ops)} drives. You gave {len(each)}.")
    limit = []
    for m, d in zip(each, us):
        v, dim = (np.inf, d) if m is None else split(m)
        if isinstance(v, bool) or not isinstance(v, Real) or not v > 0 or tuple(dim) != d:
            hint = {(-1, 0): ", as 50*q.MHz", (0, 0): " with no unit, as 2"}.get(d, "")
            raise PhysicsError(f"most is the largest size of a drive, a number above 0{hint}. You gave {m!r}.")
        limit.append(float(v))

    def room(D):
        if 16 * 8 * steps * D * D > MEM:  # 8 matrices for each step
            raise PhysicsError(
                f"{D:,} levels and {steps} steps are too many to search in {MEM >> 30} GB. Use fewer or smaller parts,"
                " or fewer steps."
            )

    if not isinstance(goal, (State, Op)):
        raise PhysicsError(f"goal is a gate, as q.cz(A, B), or a state, as c.ket(1). You gave {goal!r}.")
    start = start.last if isinstance(start, Result) else start
    if start is not None and not isinstance(start, State) or getattr(start, "axis", None) is not None:
        raise PhysicsError(f"start is one state, as c.ket(1), or an earlier result. You gave {start!r}.")
    goal = goal._pack() if isinstance(goal, State) else goal
    seen = [p for o in jumps for p in o.parts]
    chk.known([*goal.parts, *seen], whole, start, seen)
    room(int(np.prod([p.dim or 1 for p in whole.parts], dtype=float)))
    if isinstance(goal, State):
        if goal.axis is not None or goal.v.shape[-1] > 1:
            raise PhysicsError("goal is one pure state or a gate. You gave a list of states, or a mixed one.")
        into, out, named = None, goal, {p: goal._used(p) if p.modes else () for p in goal.parts}
    else:
        named = {p: touched(goal, p) if p.modes else () for p in goal.parts}
        into, out = _gate(goal, named)
        both = [p for p in start.parts if p in named] if start is not None else []
        if any(not p.modes or start._used(p) & named[p] for p in both):
            raise PhysicsError(
                "goal is a gate, which has to work from every start, so start is only for parts the goal does not name."
                " For one start, give the state it should become as the goal."
            )

    def edge(p, n):
        """Which of the n levels of a mode are at its top: those that H or a drive could take past it."""
        if p.modes:
            return shells(len(p.modes), n)[0].sum(1) > p.most - rise(whole, p)
        return np.arange(n) == n - 1

    for k, p in enumerate(out.parts):
        if p.dim and p.kind == "mode" and _levels(out, k)[edge(p, p.dim)].sum() > tol:
            what, do = f"{p.dim} levels", "Leave dim out, or set more."
            if p.modes:
                what, do = f"{p.most} photons", "Give q.modes a larger most."
            raise PhysicsError(
                f"goal reaches the top of the {what} of {chk._name(p)}, and q.run needs some room above. {do}"
            )
    parts = list(out.parts)  # the goal's first: fermion signs and the parts left over follow from that order
    parts = list(dict.fromkeys(parts + [p for o in (start, whole, *jumps) if o is not None for p in o.parts]))
    for p in parts if into is None else parts[len(out.parts) :]:
        start = p.ket(0) if start is None else start if p in start.parts else start * p.ket(0)
    d = out.v.shape[1]
    still = Part(None, d, "qudit")  # for a gate, all its starts at once: each with its own level of a part that rests
    if into is not None:
        pair = State([*out.parts, still], [*into.dims, d], into.v / d**0.5)
        start = pair if start is None else pair * start
    order = parts + [still] * (d > 1)

    def square(s, dims):
        """State s as (levels, starts, ways), each start with total chance 1."""
        return s._to(order, dims + [d] * (d > 1))[0].reshape(int(np.prod(dims)), d, -1) * d**0.5

    def aim(dims):
        """Where each start should go, as (levels of what the goal names, starts), and _spots."""
        to, v = _spots(parts, dims, named), out._to(out.parts, dims[: len(out.parts)])[0]
        i, u = np.flatnonzero(to[1] == 0), np.zeros((to[0].max() + 1, d), complex)
        u[to[0][i]] = v[i // (len(to[0]) // len(v))]
        return u, to

    def grown(s):
        """The sizes that hold both s and the goal."""
        have = [s.dims[s.parts.index(p)] for p in parts]
        return [max(a, b) for a, b in zip(have, out.dims + [1] * len(parts))]

    def true(H, noise):
        try:
            s = run(H, t * np.array([0, 1]), start=start, noise=noise, tol=tol / 10).last
        except PhysicsError as e:  # a mode of a set size that the pulse overfills. There is no check= here
            raise PhysicsError(str(e).replace("; check=False runs it anyway", "")) from None
        dims = grown(s)
        u, to = aim(dims)
        return min(1.0, float(_score(u, square(s, dims), to)[0]))

    dims = [p.dim or 5 * n // 4 + 6 for p, n in zip(parts, grown(start))]
    x, grew = None, False
    while True:
        D = int(np.prod(dims))
        room(D)
        h, hs = mat(H, parts, dims), np.array([mat(o, parts, dims) for o in ops])
        wide = np.ptp(np.linalg.eigvalsh(hs), axis=1)
        if not (wide > 1e-12 * abs(hs).max(axis=(1, 2))).all():
            raise PhysicsError(f"The drive {ops[np.argmin(wide)]!r} does nothing to this system. Leave it out.")
        unit1 = np.pi / (T * wide)  # x = 1 all along turns the drive's lowest level against its highest by half a turn
        lim = np.array(limit) / unit1
        level = np.indices(dims).reshape(len(dims), -1)
        top = np.zeros(D)
        for k, n in enumerate(dims):  # a chance p cut off moves the state by sqrt(p), and a set size can't grow
            if parts[k].kind == "mode":
                top += edge(parts[k], n)[level[k]] * (1 / tol if parts[k].dim else 1.0)
        u, to = aim(dims)
        x0, near = square(start, dims), abs(h) + abs(hs).sum(0) > 0
        on = abs(x0).sum((1, 2)) > 0  # the levels that H and the drives can reach: the others stay empty
        while (wider := on | near[:, on].any(1)).sum() > on.sum():
            on = wider
        f = _loss(
            h[np.ix_(on, on)] * T / steps,
            hs[:, on][:, :, on] * (unit1 * T / steps)[:, None, None],
            x0[on],
            u,
            lim,
            top[on],
            (to[0][on], to[1][on]),
        )
        tries = [] if x is None else [x / unit1[:, None]]  # where the smaller size got to: the same drives
        s = (np.arange(steps) + 0.5) / steps
        for i in range(TRIES):
            c = np.random.default_rng([abs(int(seed)), i]).normal(size=(len(ops), 5))
            tries.append(np.minimum(1 + i, lim)[:, None] * (c @ np.cos(np.pi * np.arange(5)[:, None] * s)))
        best = np.inf
        for g in tries:
            g, y = _climb(f, g, tol / 10)
            if y < best:
                x, best = g, y
            if best <= tol / 10:
                break
        w = _bend(x, lim)[0] * unit1[:, None]
        curves = [_curve(T, tu, a, d) for a, d in zip(w, us)]
        found = sum((c * o for c, o in zip(curves, ops)), H)
        clean = true(found, None)
        more = [n if p.dim else 2 * n for p, n in zip(parts, dims)]
        # the size is right: nothing can reach a top, or a bigger one was tried
        held = abs(clean + best - 1) < tol / 10 and (grew or not top[on].any())
        if clean >= 1 - tol or held or more == dims or 128 * steps * np.prod(more) ** 2 > MEM:
            break
        dims, x, grew = more, x * unit1[:, None], True  # search on from here with more room for the modes
    if clean < 1 - tol:
        full = [p for p in parts if p.dim and p.kind == "mode" and edge(p, p.dim).any()]
        size = ", a bigger dim on the mode" if any(not p.modes for p in full) else ""
        size += ", a larger most in q.modes" if any(p.modes for p in full) else ""
        warnings.warn(
            f"The best pulse found meets the goal with fidelity {clean:.4g}, under the {1 - tol:g} asked for. Give it a"
            f" longer t, a higher most, more steps{size} or other drives.",
            stacklevel=2,
        )
    values = [_wear(a, d) for a, d in zip(w, us)]
    return Pulse(found, curves, values, true(found, jumps) if jumps else clean, clean, t, ops)


# fit


class Fit:
    """values: what fits best, in the order of guess, with their units. errors: one standard error of each."""

    def __init__(self, values, errors, names):
        self.values, self.errors, self._names = values, errors, names

    def __repr__(self):
        out = []
        for n, v, e in zip(self._names, self.values, self.errors):
            u, size = unit(v) if isinstance(v, Qty) else ("", 1)
            v, e = split(v)[0] / size, split(e)[0] / size
            out.append(f"{n} = {v:.6g} " + (f"{u} at its limit".lstrip() if np.isnan(e) else f"± {e:.2g} {u}".rstrip()))
        return "Fit: " + ", ".join(out)


def _list(x):
    """x as a list, with a unit on each entry that has one."""
    return list(x) if isinstance(x, (list, tuple)) or np.ndim(getattr(x, "val", x)) else [x]


def fit(model, x, y, guess, low=None, high=None):
    """The values that bring model(x, *values) closest to the measured y, and how sure they are: a Fit f.

    model: your function, as lambda t, T1: q.run(0, t, start=A.ket(1), noise=A.loss(1/T1)).mean(A.n).
    x: where y was measured. A list goes to model as an array, anything else as it is.
    guess: a first guess for each value, with its unit. Near enough that model goes up and down about where y does.
    low, high: limits, one for each value, or None for none.
    """
    Y, yd = split(y)
    Y = np.asarray(Y)
    if Y.dtype.kind not in "iufc" or not Y.ndim or not np.isfinite(Y).all():
        raise PhysicsError("y is a list of finite numbers, one for each point. Take out what is not a number.")
    if not callable(model):
        raise PhysicsError(f"model is a function, as lambda x, a, b: a * x + b. You gave {model!r}.")
    guess = _list(guess)
    ps, ds = zip(*map(split, guess)) if guess else ((), ())
    n, many = len(ps), Y.size * (1 + np.iscomplexobj(Y))
    if not n or any(isinstance(p, bool) or not isinstance(p, Real) or not np.isfinite(p) for p in ps):
        raise PhysicsError(f"guess is a number for each value to find, as [1.0, 20*q.us]. You gave {guess!r}.")
    try:
        sig = inspect.signature(model)
    except (TypeError, ValueError):  # a few built-in functions do not tell
        sig = None
    try:
        sig and sig.bind(x, *guess)
    except TypeError as e:
        raise PhysicsError(f"guess has one value for each that model{sig} takes after x. You gave {n}: {e}.") from None
    if isinstance(x, (list, tuple, range)):
        try:
            v, d = split(x)
            x = _wear(np.asarray(v), d) if np.asarray(v).dtype.kind in "iufc" else x
        except (TypeError, ValueError):  # things of several kinds or lengths, for model to take apart
            pass
    if many <= n:
        raise PhysicsError(f"{n} values need more than {n} points of data to tell how sure they are. You gave {many}.")

    def ends(lim, name, none):
        lim = _list(lim)
        lim = lim * n if len(lim) == 1 else lim
        if len(lim) != n:
            raise PhysicsError(f"{name} is one limit for each of the {n} values, or None. You gave {len(lim)}.")
        out = []
        for v, d in zip(lim, ds):
            v, dim = (none, d) if v is None else split(v)
            if not isinstance(v, Real) or np.isnan(v) or tuple(dim) != tuple(d) and v != 0 and np.isfinite(v):
                raise PhysicsError(f"{name} needs the same unit as guess, {guess!r}. You gave {lim!r}.")
            out.append(float(v))
        return np.array(out)

    p, lo, hi = np.array(ps, float), ends(low, "low", -np.inf), ends(high, "high", np.inf)
    if not np.all((lo <= p) & (p <= hi) & (lo < hi)):
        raise PhysicsError(f"guess lies between low and high. You gave {guess!r}, from {low!r} to {high!r}.")
    (X, xd), size = split(x) if isinstance(x, (Qty, np.ndarray)) else (1.0, (0, 0)), abs(p)
    for k in np.flatnonzero(p == 0):  # a guess of 0 does not say how big the value may be: the limits or x do
        r = np.dot(ds[k], xd) / np.dot(xd, xd) if any(xd) else 0
        if np.isfinite(hi[k] - lo[k]):
            size[k] = hi[k] - lo[k]
        elif np.allclose(np.multiply(r, xd), ds[k]) and np.any(X):
            size[k] = np.max(np.abs(X)) ** float(r)
        else:
            raise PhysicsError(f"guess number {k + 1} is 0, which does not say how big it may be. Give low and high.")
        p[k] = np.clip(0.1 * size[k], lo[k], hi[k])  # a model may be even in it, as in a detuning, and flat at 0

    def flat(o):
        return np.concatenate([o.real.ravel(), o.imag.ravel()]) if np.iscomplexobj(Y) else o.real.ravel()

    def ask(p):
        """The model at p, in y's unit, checked."""
        o, d = split(model(x, *[_wear(float(v), d) for v, d in zip(p, ds)]))
        o = np.asarray(o)
        if o.dtype.kind not in "iufc" or o.shape != Y.shape:
            raise PhysicsError(f"model gives one number for each y: {Y.shape}. This one gave {o.shape}.")
        if tuple(d) != tuple(yd):
            raise PhysicsError(f"model and y need the same unit. They gave {_wear(o, d)!r:.60} and {y!r:.60}.")
        if np.iscomplexobj(o) and not np.iscomplexobj(Y) and abs(o.imag).max() > 1e-9 * abs(o).max():
            raise PhysicsError("model gives complex numbers but y is real. Give back the real part, as m.real.")
        return flat(o)

    def lists(P):
        """The model at every row of P in one go, with a list for each value, or None when it does not take lists."""
        s = Sweep(_wear(P[:, 0], ds[0]))
        try:
            o, d = split(model(x, s, *[s.like(_wear(P[:, k], ds[k])) for k in range(1, n)]))
            o = np.asarray(o)
            return np.array([flat(r) for r in o]) if o.shape == (len(P), *Y.shape) and o.dtype.kind in "iufc" else None
        except Exception:  # any function may come in here, so any failure means one at a time
            return None

    def slopes(p, h, swept):
        """d model / d value, (points, values), from a step of h each way that stays within the limits."""
        a, b = np.minimum(p + h, hi), np.maximum(p - h, lo)
        P = np.array([np.where(np.arange(n) == k, e, p) for e in (a, b) for k in range(n)])
        o = lists(P) if swept else None
        if o is None or swept is None:
            try:
                one = np.array([ask(q) for q in P])
            except PhysicsError as e:
                raise PhysicsError(f"model does not work close to the values {show(p)}: {e} Set low and high.") from e
        if swept is None:  # once: do lists give the same answer? Then they are used from here on
            o = lists(P)
            swept = o is not None and np.allclose(o, one, 0, 1e-3 * abs(one[:n] - one[n:]).max() + 1e-12)
        return ((o if swept else one)[:n] - (o if swept else one)[n:]).T / (a - b), swept

    show = lambda p: [_wear(float(v), d) for v, d in zip(p, ds)]  # noqa: E731
    r = ask(p) - flat(Y)
    if not np.isfinite(r).all():
        raise PhysicsError(f"model gives numbers that are not finite at the guess {guess!r}. Try another guess.")
    cost, lam, spread = r @ r, 1e-3, np.ptp(flat(Y)) or abs(Y).max() or 1.0
    h, done = 1e-4 * size, False
    J, swept = slopes(p, h, None)
    for _ in range(100):  # Levenberg-Marquardt: between Gauss-Newton and straight down, with lam in between
        size = np.maximum(abs(p), 0.1 * size)
        h = np.clip(0.01 * spread / np.maximum(abs(J).max(0), 1e-300), 1e-7 * size, 1e-2 * size)  # moves y by 1%
        g = J.T @ r
        free = ~((p <= lo) & (g > 0) | (p >= hi) & (g < 0))  # a value held at its limit stays
        A = (J * size)[:, free]
        B = A.T @ A
        while not done:
            s = np.zeros(n)
            s[free] = -np.linalg.solve(B + lam * np.diag(np.diag(B) + 1e-12 * np.trace(B) + 1e-300), (g * size)[free])
            new = np.clip(p + s * size, lo, hi)
            if np.all(abs(new - p) <= 1e-7 * size):
                done = True
                break
            try:
                r1 = ask(new) - flat(Y)
            except PhysicsError:  # past what nature allows: a smaller step
                r1 = np.full_like(r, np.nan)
            if r1 @ r1 < cost:
                done = cost - r1 @ r1 <= 1e-9 * cost
                p, r, cost, lam = new, r1, r1 @ r1, lam / 10
                break
            lam *= 5
        J, swept = slopes(p, h, swept)
        if done:
            break
    else:
        warnings.warn(f"The fit had not settled after 100 rounds, at {show(p)}. Try a closer guess.", stacklevel=2)

    g = J.T @ r
    free = ~((p <= lo) & (g > 0) | (p >= hi) & (g < 0))
    err = np.full(n, np.nan)
    if free.any():
        _, s, v = np.linalg.svd((J * size)[:, free], full_matrices=False)
        fixed = s > 1e-6 * s[0]  # the ways to move the values that the data see
        err[free] = np.sqrt(cost / (many - free.sum()) * ((v[fixed].T / s[fixed]) ** 2).sum(1)) * size[free]
        loose = (abs(v[~fixed]) > 1e-3).any(0)
        err[np.flatnonzero(free)[loose]] = np.inf
    names = _names(model, n)
    say = lambda on: " and ".join(m for m, q in zip(names, on) if q)  # noqa: E731
    if not free.all():
        warnings.warn(f"{say(~free)} ended at a limit, so it has no error bar. Set a wider low or high.", stacklevel=2)
    if np.isinf(err).any():
        warnings.warn(f"These data do not fix {say(np.isinf(err))}: other values fit as well.", stacklevel=2)
    if cost > 1e-6 * many * spread**2 and r[1:] @ r[:-1] > 4 * cost / np.sqrt(many):  # chance: 1 in 30,000
        warnings.warn(
            "What is left over is not random: the model misses something, or the guess is too far off. The error bars"
            " are too small then. Draw model(x, *f.values) over y to see.",
            stacklevel=2,
        )
    return Fit(show(p), show(err), names)


def _names(model, n):
    """What the model calls its values, or 'value 1', 'value 2', ..."""
    try:
        names = [k for k, q in inspect.signature(model).parameters.items() if q.kind in (0, 1)][1 : n + 1]
    except (TypeError, ValueError):
        names = []
    return names if len(names) == n else [f"value {k + 1}" for k in range(n)]
