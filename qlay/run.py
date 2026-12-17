"""The front door: run, steady, eig, propagator, status, from_qutip. docs/contract.md sections 2 and 3."""

import warnings
from copy import copy
from functools import lru_cache, partial, reduce
from math import prod
from numbers import Integral, Real
from operator import mul

import numpy as np

from . import _core
from . import check as chk
from ._abi import C, F, pack, unpack
from .check import PhysicsError
from .fn import MEAN, Fn, Mean, Sweep, at, conj, fn, sweeps
from .low import _blocks, _products, mat, prog
from .op import Band, Made, Noise, Op, Prim, Term, _moves, band, exp, op, reach, roomier, shells
from .op import _op as op_
from .result import Result, _qty, key
from .state import TOL, State, singles, state
from .units import Qty, split
from .watch import absorb, detectors, hits, shown, told

MEM = 1 << 30  # 1 GB: the most a run may hold
CAP = 64  # the first size of a mode that sizes itself
LEAP = 10  # the least size of a mode at which _lift reads how far a term takes it up
NOISE = "noise is a piece such as c.loss(0.1), or a list of them"
TRACK = "track is an operator such as c.n, or a list of them"
ARGS = {  # one plain check per argument
    "tol": (lambda x: isinstance(x, Real) and 0 < x < 1, "a number between 0 and 1, as 1e-4"),
    "shots": (lambda x: isinstance(x, Integral) and 0 < x < 10**9, "a whole number from 1 to 999999999, as 500"),
    "seed": (lambda x: isinstance(x, Integral), "a whole number, as 0"),
    "k": (lambda x: isinstance(x, Integral) and x > 0, "a whole number above 0, as 10"),
    "dim": (lambda x: x is None or isinstance(x, Integral) and x > 0, "a whole number of levels, as 20, or left out"),
    "method": (lambda x: x in ("auto", "exact", "jump"), '"auto", "exact" or "jump"'),
    "device": (lambda x: x in ("auto", "cpu", "gpu"), '"auto", "cpu" or "gpu"'),
}


def _args(**kw):
    for name, x in kw.items():
        ok, want = ARGS[name]
        if isinstance(x, (bool, np.ndarray)) or not ok(x):
            raise PhysicsError(f"{name} is {want}. You gave {x!r}.")


def fits(n):
    """n complex numbers fit in MEM."""
    return 16 * n <= MEM


def _hold(parts, n, copies, what, most=MEM):
    """Refuses copies of n complex numbers that need more than most bytes, before any is built."""
    if 16 * n * copies > most:
        raise PhysicsError(
            f"{f'These {len(parts)} parts need' if len(parts) > 1 else 'This part needs'} {16 * n / 2**30:.2g} GB for"
            f" one state, and {what} {copies} states in {most / 2**30:g} GB at most. Use fewer parts, or smaller ones."
        )


def _refuse(*ops):
    if any(chk._live(c, ("mean",)) for c in _fns(*ops)):
        raise PhysicsError(MEAN)


def _op(H, means=False):
    o = None if isinstance(H, State) or np.ndim(H) > 1 else op_(H)
    if o is None:
        raise PhysicsError(
            f"H is an operator, such as c.n, or a number. You gave {repr(H)[:60]}. Make a matrix one with"
            " q.op(matrix, A). from_qutip reads a density matrix or a projector as a state: use q.op(obj.full(), A)."
        )
    means or _refuse(o)
    return o


def _flat(x, what, means=False):
    """noise or track: an Op, or lists of them, nested as deep as you like."""
    if x is None:
        return []
    if isinstance(x, Op):
        means or _refuse(x)
        return [x]
    if isinstance(x, (list, tuple)):
        return [o for y in x for o in _flat(y, what, means)]
    raise PhysicsError(f"{what}. You gave {x!r}.")


def _pieces(x):
    """The pieces of noise in the order the user gave them: c.loss(1, thermal=2) is one."""
    return [x] if isinstance(x, (Op, Noise)) else [p for y in x or () for p in _pieces(y)]


def _fns(*ops):
    return [x.c for o in ops for x in o.terms]


def _units(H, jumps):
    """For steady and eig, which take no time: every number in H and noise has a unit, or none does. True if H has."""
    chk.units(H, None, jumps)
    return any(any(x.c.dim or ()) for x in H.terms)


def _still(what, *ops):
    if any(chk._live(c) for c in _fns(*ops)):
        raise PhysicsError(
            f"{what} needs numbers that stay fixed, but this one changes with time, and the core would read it at"
            " t = 0 only. Use q.run to follow it in time."
        )


def _times(t):
    v = np.asarray(split(t)[0])
    if v.dtype.kind not in "iuf" or v.ndim > 1 or not np.isfinite(v).all():
        raise PhysicsError(f"t is a time, as 10, or a list of times that rise. You gave {t!r}.")
    if v.ndim == 0 and v >= 0:
        v = np.linspace(0, v, 101) if v > 0 else np.zeros(1)
    if v.ndim != 1 or len(v) == 0 or np.any(np.diff(v) <= 0):
        raise PhysicsError(
            f"Times must rise, each later than the one before. You gave {v}. Sort them, or give an end time."
        )
    return v.astype(float)


def _v0(s, parts, dims):
    """The V of state s, its swept axis first, with parts in this order, cut or padded with zeros to these sizes."""
    big = [max(d, s.dims[s.parts.index(p)]) for p, d in zip(parts, dims)]
    v = (
        s._to(parts, big)
        .reshape(-1, *big, s.v.shape[-1])[(slice(None), *map(slice, dims))]
        .reshape(len(s._b), -1, s.v.shape[-1])
    )
    return v / np.sqrt((abs(v) ** 2).sum((1, 2), keepdims=True))  # a size you set may cut a tail under tol


def _levels(s, k):
    """The chance of each level of part k in state s, the most over its swept axis. Of modes that share photons, the last
    level speaks for all that hold the most."""
    pop = (abs(s.v.reshape(-1, *s.dims, s.v.shape[-1])) ** 2).sum(-1)
    pop, p = pop.sum(tuple(i + 1 for i in range(len(s.dims)) if i != k)), s.parts[k]
    if p.modes and s.dims[k] == p.dim:
        top = shells(len(p.modes), p.dim)[0].sum(1) == p.most
        pop[:, -1] = pop[:, top].sum(1)
        pop[:, :-1][:, top[:-1]] = 0
    return pop.max(0)


def _lift(p, k):
    """How many levels H or a jump of program p takes part k up by at most, counted as the core does (raises in
    crates/flow/src/size.rs): it keeps a part that far below cap, to see what would leave."""

    def one(i):
        d, n, x = p["loc"][i]
        if d is not None:
            return -d, -d
        m = abs(unpack(x, C, (n, n)))
        i, j = np.nonzero(m > 1e-12 * m.max())
        return np.min(i - j, initial=0), np.max(i - j, initial=0)

    most = 0
    for o in [p["h"], *p["l"]]:
        by = [one(dict(f)[k]) if k in dict(f) else (0, 0) for f, _ in o] or [(0, 0)]
        lo, hi = min(x for x, _ in by), max(x for _, x in by)
        most = max(most, hi, 0 if o is p["h"] else hi - lo)  # o.dag * o of a jump goes up too
    return int(most)


def _apart(v, w):
    """The trace distance of v v† and w w†, by a QR: they may have many columns, or many rows."""
    r = np.linalg.qr(np.hstack([v, w]), mode="r")
    sign = np.where(np.arange(r.shape[1]) < v.shape[1], 1, -1)
    return abs(np.linalg.eigvalsh(r * sign @ r.conj().T)).sum() / 2


def _sees(p, ops, n=LEAP):
    """The first size of mode p, at least n: one that shows all that ops do to it, or _lift would miss a long leap."""
    return max(n, *(1 + max(reach(o, p)) for o in ops))


def _fit(s, size, tol, over):
    """State s on the levels you set: padded, or cut where that moves it by no more than tol in trace distance."""
    dims = [f or d for f, d in zip(size, s.dims)]
    if all(d >= n for d, n in zip(dims, s.dims)):
        return s if dims == list(s.dims) else State(s.parts, dims, s._to(s.parts, dims)[0])
    past = [_levels(s, k)[d:].sum() for k, d in enumerate(dims)]
    if max(past) < 0.5:
        new = State(s.parts, dims, _v0(s, s.parts, dims)[0])
        if _apart(*(x._to(s.parts, np.maximum(dims, s.dims))[0] for x in (new, s))) <= tol:
            return new
    raise over(int(np.argmax(past)))


def _cut(p, d, tol, parts, more=""):
    if p.modes:
        return PhysicsError(
            f"{chk._name(p, parts)} hold too few photons: what goes past them may move the state by more than"
            f" tol = {tol:g}. Give q.modes a larger most{more}."
        )
    return PhysicsError(
        f"{chk._name(p, parts)} had {d} levels, and what goes past them may move the state by more than tol = {tol:g}."
        f" Leave dim out, or set more{more}."
    )


def _zeroed(f):
    """Number f of a jump with the rate under its root, as q.jump put it there, at 0 where rounding takes it below.
    Only what changes is copied: a q.mean stays itself, as _rounds looks for the rows that prog gives it."""
    args = tuple(_zeroed(a) if isinstance(a, Fn) else a for a in f.args)
    if getattr(f, "root", False):  # a curve is flat past its ends: this one is x from 0 to 1e30
        args = Fn("data", (args[0], np.array([0, 1e30]), np.array([[0, 1, 0, 0]], complex)), None), args[1]
    if all(a is b for a, b in zip(args, f.args)):
        return f
    g = copy(f)
    g.args = args
    return g


def _go(call, H, jumps, track, parts, dims, cap, axes, rank, times=(), tu=(0, 0), size=None, over=lambda k: None):
    """Lower and call the core. On Full, the part that filled doubles its size and it starts again.
    need: the sizes the state needs now, the start's at first, then each filled part's old size. tu: t's unit.
    A part whose cap is above its dims may grow, to cap less what H or a jump takes it up by: so a free part starts with
    more than both, and one of the size you set with just both. over(k): what to say when that size is too small. It
    gets twice the room, once."""
    cap, need, full, size = list(cap), list(dims), {}, size or [None] * len(parts)
    jumps = [Op(Term(_zeroed(x.c), x.f) for x in L.terms) for L in jumps]
    lower = lambda: prog(H, jumps, track, parts, dims, cap, axes, times)  # times: where to look for marks  # noqa: E731
    p, old = lower(), list(cap)
    for k in [k for k in range(len(cap)) if cap[k] > dims[k]]:
        n = (size[k] or dims[k]) + _lift(p, k)
        cap[k] = n if size[k] else max(cap[k], 1 << n.bit_length())
    while True:
        if cap != old:
            p, old = lower(), list(cap)
        try:
            return p, call(p, need)
        except _core.Full as e:
            k, when = e.args
            if size[k] and k in full:
                raise over(k) from None
            need[k], cap[k] = cap[k], 2 * cap[k]
            full[k] = w = (full.get(k, []) + [when])[-3:]
            more, hard = 1.0, _steep(H, jumps, parts[k])
            # with noise, from 1,024 levels on, or 512 when steep: a doubling that gains no more time than the one before
            # is growth without end. Each gains r times the last: see how many levels t will need
            if jumps and cap[k] >= (512 if hard else 1024) and len(w) == 3 and 0 < w[2] - w[1] <= 1.1 * (w[1] - w[0]):
                r = min(max((w[2] - w[1]) / (w[1] - w[0]), 0.6 if hard else 0.999), 0.999)
                left = 1 - (times[-1] - w[2]) / (w[2] - w[1]) * (1 - r) / r
                more = 2.0 ** min(np.log(max(left, 1e-99)) / np.log(r), 60)
            # the state, and a gate in H, which is a dense cap x cap block, about 3 at once (measured).
            # ponytail: every mode stops there, with or without a gate: one that needs more mostly grows for ever
            # NaN: too small at any size
            if (
                when != when
                or hard
                and need[k] * more >= 512
                or not (
                    fits(10 * p["batch"] * int(np.prod(cap)) * rank(int(np.prod(need) * more)) * more)
                    and fits(3 * cap[k] ** 2)
                )
            ):
                name = f"{need[k]:,} levels of {chk._name(parts[k], parts)}"
                raise over(k) or PhysicsError(
                    f"photons keep growing: stopped at t = {chk._show(when, tu)} with {name}. "
                    + (
                        "Run for a shorter time, or allow a larger error, as tol=1e-3."
                        if hard
                        else "Add loss, run for a shorter time, or check that H has a lowest energy."
                    )
                    if when < np.inf
                    else f"the photons keep growing, or settle above {name}. Add loss, or set a size, as"
                    " q.mode(dim=1024), to look further."
                ) from None
        except _core.Fail as e:  # the one place where the core's failure becomes a message
            m, free = e.args[0], [chk._name(p, parts) for p in parts if not any(p in o.parts for o in jumps)]
            if "more than one steady state" in m:
                m = (
                    "This system keeps something for ever, so where it settles depends on the start. Use q.run with"
                    f" a start, or add noise on {', '.join(free) or 'what it keeps'}"
                )
            elif m.startswith("This record"):
                pass
            elif m.startswith("eig"):
                sized = any(p.kind == "mode" for p in parts)  # a wide mode could be the cause
                m = f"The lowest energies did not settle at {int(np.prod(cap)):,} levels. " + (
                    "Give each mode a small size, as q.mode(dim=20), or ask for fewer with k="
                    if sized
                    else "Ask for fewer with k="
                )
            else:
                m = f"The run could not finish: {m}"
                m += "" if "device=" in m else ". If the input is right, please report a bug"  # it says what to do
            raise PhysicsError(m + ".") from None


def _steep(H, jumps, p):
    """True when a jump is a gate times other factors on mode p, as D * c.a: it comes sooner and goes farther the more
    photons there are, so they can run off in a finite time, and each doubling of the levels gains 0.5 to 0.7 of the
    time of the last. rho is full and a run costs its levels to the fourth: 40 s at 512."""
    far = lambda f: f.gen is not None and reach(f.gen, p)[0] > 0  # noqa: E731
    on = [[f for f in x.f if p in f.parts] for L in jumps for x in L.terms]
    return any(len(fs) > 1 and any(map(far, fs)) for fs in on) and not any(
        _moves(x.c) for o in (H, *jumps) for x in o.terms
    )


def _level(x):
    """True for a term that only shifts levels, as c.n does, and moves nothing."""
    parts = Op([x]).parts
    ms = [band(m) for _, m in _blocks(x, parts, [p.dim or 6 for p in parts])]
    return all(isinstance(m, Band) and m.k == 0 for m in ms)


def _follow(H, jumps):
    """H and jumps with a run's own copy of each q.mean in them; the copies; what a wrong mean does, as pairs (number,
    operator): the number off by e moves the state by at most e |operator V| per time, in trace distance; and pairs
    (number in H, what stands still of it), for the terms that only shift levels: the core does those exactly.
    Until the run knows better, each copy holds the means in three random states, for herm."""
    seen, feel, still, live = {}, {}, [], lambda c: chk._live(c, ("mean",))

    def own(f):
        if f.op == "mean":  # mean(o.dag) is conj(mean(o)), to the last bit
            k, turned = key(f.o), seen.get(key(f.o.dag))
            return conj(turned) if turned and k not in seen else seen.setdefault(k, copy(f))
        g = copy(f)
        g.args = tuple(own(a) if isinstance(a, Fn) else a for a in f.args)
        return g if live(f) else f

    def one(o):
        new = Op(Term(own(x.c), x.f) for x in o.terms)
        if hasattr(o, "rate"):
            new.rate = own(o.rate)
        return new

    H, *jumps = map(one, (H, *jumps))
    for i, o in enumerate([H, *(L.dag * L for L in jumps)]):
        for x in o.terms:
            if x.f and live(x.c):
                f = Op([Term(fn(1), x.f)])
                k = i, key(f)
                feel[k] = (feel[k][0] + x.c if k in feel else x.c), f
    for x in [x for x in H.terms if live(x.c) and _level(x)]:
        s = Mean(None, 1, x.c.dim)
        s.now = lambda t: 0 * t
        still.append((x.c, s))
        H = H + Op([Term(s, x.f), Term(-1 * s, x.f)])
    rng, axis, psi = np.random.default_rng(0), Sweep(np.arange(3)), {}
    for p in dict.fromkeys(p for m in seen.values() for p in m.o.parts):
        v = rng.normal(size=(3, p.dim or 6, 2)).view(complex)
        psi[p] = State([p], [v.shape[1]], v / np.linalg.norm(v, axis=1, keepdims=True), axis)
    for m in seen.values():
        y = reduce(mul, [s for p, s in psi.items() if p in m.o.parts]).mean(m.o)
        m.now = lambda t, y=y: np.resize(y, np.shape(t))
    return H, jumps, list(seen.values()), list(feel.values()), still


NODES = -np.cos(np.pi * np.arange(11) / 10)
FIT = np.linalg.pinv(np.vander(NODES, 8, increasing=True))


def _poly(c, a, b, t, top=1):
    s = np.clip((2 * np.real(t) - a - b) / (b - a), -1, top)
    return reduce(lambda y, x: y * s + x, c[::-1])


@np.errstate(all="ignore")  # 1 / q.mean(o) may pass 0 in a guess
def _rounds(means, feel, still, rates, first, axes, tu, p, v0, r0, tb, tol, keep, dev, goal=None):
    """_core.flow for an H that holds means. Window by window, it runs with a guess of them, a polynomial in time, and
    again with what came out, until the difference no longer matters. What is left of that goes into err. first: where
    in track the means are, with the operators of feel behind them. rates: (number, its size) of each that holds a mean.
    Such an equation can make a small error grow, so each run has a twin beside it, with its means off by tol, over the
    size of their operators: err grows by how far the two part, over what that alone would do. If that takes err past
    goal, the tol asked for, all runs again with a smaller one.
    ponytail: the entries of a sweep share their windows, so r[i] may differ from that run alone, within tol."""
    goal, start, swept = goal or tol, (p, v0, r0, tb), axes
    times, marks, M, one = unpack(tb, F, (-1,)), unpack(p["marks"], F, (-1,)), len(means), p["batch"]
    num, T, steps, B = np.tile(unpack(p["num"], F, (-1, one)), 2), times[-1] - times[0], 0, 2 * one
    kept, mean, err, grown = {k: [[] for _ in range(one)] for k in ("dims", "r", "v")}, [], np.zeros(B), np.ones(one)
    v0 = v0 * 2 if len(v0) > 16 * prod(p["dims"]) * r0 else v0  # one start for each, or one for all
    p, axes = {**p, "batch": B}, [Sweep(np.arange(2)), *axes]
    before = [(m, m.now) for m in (*means, *(s for _, s in still))]

    def flow(ts, tol, **more):
        here = marks[(marks >= ts[0]) & (marks <= ts[-1])]
        q = {**p, "num": pack(num), "marks": pack(here), **more}
        out = _core.flow(q, v0, r0, pack(ts), tol, keep, dev)
        return out, unpack(out["mean"], C, (B, len(ts), -1)).swapaxes(0, 1)

    num[np.isnan(num)] = 0
    out, got = flow(times[:1], tol, h=[], l=[])  # the means at the start
    if not T:
        return {k: x[:one] if k in kept else x[: len(x) // 2] if type(x) is bytes else x for k, x in out.items()}
    squares, a, h, sure = got.shape[-1] // 2 + first + M, times[0], T, 0
    guess = lambda t, y=got[0, :, first : first + M]: y + 0 * t  # noqa: E731
    size = np.sqrt(abs(got[0, :, squares - M : squares]))
    while a < times[-1]:
        b = min([times[-1], *marks[marks > a]])
        b = b if b - a < 1.1 * h else a + h  # no sliver left over
        share, x, was, n = max(tol / 2 * (b - a) / T, 1e-12), a + (b - a) * (NODES + 1) / 2, np.inf, 0
        x[-1] = b
        ts, grid = np.union1d(x, times[(times >= a) & (times <= b)]), np.linspace(a, b, 200 * bool(rates))
        c = np.tensordot(FIT, guess(x[:, None, None]), 1)
        look = lambda ts: [at(f, ts, axes) for f, _ in feel + rates]  # noqa: E731
        while True:
            n += 1
            c[0, one:] += tol * size[one:]
            for i, m in enumerate(means):
                y = c[..., i]
                num[m.rows] = [[-(a + b) / 2] * B, [2 / (b - a)] * B, *np.stack([y.real, y.imag], 1).reshape(-1, B)]
                m.now = partial(_poly, y, a, b)
            for f, s in still:
                y = at(f, (a + b) / 2, axes)
                s.now, num[s.rows] = lambda t, y=y: y, [[0] * B, [0] * B, y.real, y.imag]
            used, fine, e = look(ts), [at(f, grid, axes) for f, _ in rates], np.nan
            if not all(np.isfinite(y).all() for y in used):
                break
            try:
                out, got = flow(ts, share)
            except _core.Full:
                if was < 0.1 or b - a <= sure:  # else the guess may be what fills it
                    for m, now in before:  # for the marks, when all starts again with more room
                        m.now = now
                    raise
                break
            for i, m in enumerate(means):
                m.now = lambda t, y=got[..., first + i]: y
            gap = [abs(x - y) for x, y in zip(used, look(ts))]
            off = sum((g * np.sqrt(abs(got[..., squares + j])) for j, g in enumerate(gap[: len(feel)])), np.zeros(B))
            off = (b - a) * np.max(off.reshape(-1, B), 0)
            c, e = np.tensordot(FIT, got[np.searchsorted(ts, x), :, first : first + M], 1), off[:one].max()
            steps += out["steps"]
            if e <= share or not (e < 0.5 if n == 1 else e * (e / was) ** 2 < share):
                break
            was = e
        if not e <= share:
            h = (b - a) * (np.clip(0.03 * was / e, 1 / 8, 1 / 2) if n > 1 and e > 0 else 1 / 4)
            if h < 1e-9 * T:
                raise PhysicsError(
                    f"q.mean changes too fast to follow at t = {chk._show(a, tu)}. H grows without end there, or it holds"
                    " 1 / q.mean(o) where that mean is 0."
                )
            continue
        for (f, most), v, g in zip(rates, fine, gap[len(feel) :]):
            v = v[:, :one]
            bad = np.maximum(-v.real, abs(v.imag)) > 1e-9 * most + 2 * g[:, :one].max()
            if bad.any():
                i, j = np.argwhere(bad)[0]
                raise PhysicsError(
                    f"A noise rate is a real number, 0 or more, but {f!r} is {chk._show(v[i, j], chk._dim(f, tu))} at"
                    f" t = {chk._show(grid[i], tu)}. Change it so that no state on the way makes it negative."
                )
        pick = np.searchsorted(ts, times[(times > a) & (times <= b) | (times == times[0]) & (a == times[0])])
        for k, rows in kept.items():
            for row, new in zip(rows, out[k]):
                row[:] = row + [new[j] for j in pick] if keep else new[-1:]
        mean.append(got[pick, :one])
        err += off + unpack(out["err"], F, (B,))
        ds = [d[-1] for d in out["dims"]]
        p, r0 = {**p, "dims": np.max(ds, 0).tolist()}, max(r[-1] for r in out["r"])
        v0 = np.zeros((B, *p["dims"], r0), complex)
        for new, d, r, v in zip(v0, ds, out["r"], out["v"]):
            new[(*map(slice, d), slice(r[-1]))] = unpack(v[-1], C, (*d, r[-1]))
        far = [_apart(*x.reshape(2, -1, r0)) for x in np.stack([v0[:one], v0[one:]], 1)]
        grown = np.maximum(grown, far / np.maximum(err[one:], 1e-300))
        v0, guess, sure = pack(v0), partial(_poly, c, a, b, top=5), b - a
        size = np.sqrt(abs(got[-1, :, squares - M : squares]))
        h = h if b - a < 0.99 * h else h * (2, 1.5, 1, 0.6)[min(n, 4) - 1]  # two or three rounds a window cost least
        a = b
    worst = (err[:one] * grown).max()
    if err[:one].max() <= goal < worst and tol > 1e-9:
        for m, now in before:
            m.now = now
        fine = tol * goal / worst / 3
        return _rounds(means, feel, still, rates, first, swept, tu, *start, fine, keep, dev, goal)
    mean = np.concatenate(mean).swapaxes(0, 1)
    return {
        **out,
        **kept,
        "mean": pack(mean),
        "sem": pack(np.zeros(mean.shape)),
        "err": pack(err[:one] * grown),
        "steps": steps,
    }


def _until(go, track, sem, shots, seed):
    """Batches of go(shots=, seed=), each with dice of its own, until r.sem of all in track is below sem."""
    goal, dim = split(sem)
    if isinstance(goal, bool) or not isinstance(goal, Real) or not 0 < goal < np.inf:
        raise PhysicsError(f"sem is the random error you can live with, a number above 0, as 0.01. You gave {sem!r}.")
    if not track:
        raise PhysicsError("sem needs to know which means it is for: give them in track, as track=c.n.")
    if any(tuple(split(_qty(1.0, o))[1]) != tuple(dim) for o in track):
        raise PhysicsError(f"sem has the unit of the means in track, or none when they have none. You gave {sem!r}.")
    if shots < 2:
        raise PhysicsError(
            "One run alone shows no random error. With sem, shots is the most runs there may be, as 10000."
        )
    r, done, j, n = None, 0, 0, min(shots, 100)
    while True:
        try:
            new = go(shots=n, seed=(seed + j * 0x9E3779B97F4A7C15) % 2**64)
        except PhysicsError as e:
            n = min(n - 1, getattr(e, "most", 0))
            if n < 2:
                raise
            continue
        r, done, j = _join(r, done, new, n) if r else new, done + n, j + 1
        worst = np.max([np.max(split(r.sem(o))[0]) for o in track])
        full = sum(x.nbytes for x in (*(row[-1].v for row in r._v), *(r._seen or ())[:2])) > MEM
        # Before any click all runs are equal and sem is 0. What n runs never show has a chance under 3 / n (at 95%)
        few = 0
        if r.method == "watch" and r._clicks and not r._clicks[0].any(1).all():
            few = 3 * max(np.max(abs(split(r.mean(o.dag * o))[0])) ** 0.5 for o in track) / goal
        if worst < goal and (done >= few or done == shots or full):
            return r
        need = max(done * (worst / goal) ** 2, few)
        if full or done == shots:
            warnings.warn(
                f"{done:,} runs have a random error of {chk._show(float(f'{worst:.2g}'), dim)}, which is not below"
                f" sem = {sem}. "
                + ("More do not fit in memory here." if full else f"About {need:,.0f} would do: give a larger shots."),
                stacklevel=3,
            )
            return r
        n = min(shots - done, max(100, done // 10, min(3 * done, int(1.05 * need) - done)))


def _join(a, n, b, m):
    """Result a of n runs and b of m more as one of n + m, as if all had run together."""
    r, N, gap = copy(a), n + m, b._mean - a._mean
    r._mean, r._err = a._mean + m / N * gap, np.maximum(a._err, b._err)
    # the squares around each mean, and those of the two means around the new one. One run alone has no sem
    own = [k * (k - 1) * x._sem**2 if k > 1 else 0 for x, k in ((a, n), (b, m))]
    r._sem = np.sqrt((sum(own) + n * m / N * abs(gap) ** 2) / (N * (N - 1)))
    r.dims = [max(d) for d in zip(a.dims, b.dims)]

    def both(x, y):
        d = [max(k) for k in zip(x.dims, y.dims)]
        v = np.hstack([(k / N) ** 0.5 * s._to(x.parts, d)[0] for s, k in ((x, n), (y, m))])
        return State(x.parts, d, np.linalg.qr(v.conj().T, mode="r").conj().T if v.shape[1] > len(v) else v)

    r._v = [[both(x[-1], y[-1])] for x, y in zip(a._v, b._v)]
    if a._seen:
        r._see((*(np.concatenate(x, 1) for x in zip(a._seen[:2], b._seen[:2])), a._seen[2]))
    if a._clicks:
        row = np.concatenate([np.repeat(np.arange(len(k)), k.sum(1)) for k in (a._clicks[0], b._clicks[0])])
        rest = [np.concatenate(x)[np.argsort(row, kind="stable")] for x in zip(a._clicks[1:], b._clicks[1:])]
        r._clicks = (np.concatenate([a._clicks[0], b._clicks[0]], 1), *rest)
    return r


def run(
    H,
    t,
    start=None,
    noise=None,
    tol=1e-4,
    shots=500,
    seed=0,
    method="auto",
    dim=None,
    track=None,
    device="auto",
    check=True,
    detect=None,
    record=None,
    sem=None,
):
    """Follow a system in time from start, with noise, and give back a Result r. Then r.mean(c.n), r.plot(), r.last.

    H: the energy, an operator such as c.n + 0.1 * (c.a + c.a.dag). Numbers may change with time, as q.cos(q.t).
    t: the end time, as 10, or a list of times that rise. r.mean gives a value at each.
    start: the state at time 0, as c.coherent(2), or an earlier result to carry on from. Parts left out start in ket(0).
    noise: what the outside world does, as c.loss(0.1), or a list of them.
    tol: how far the answer may be off, between 0 and 1.
    shots, seed: how many random runs, and their seed, when the run is done by random jumps.
    method: "auto", "exact" (the whole state) or "jump" (random runs, for big systems with noise).
    dim: a fixed number of levels for each mode that sets none itself. Without it, modes size themselves.
    track: operators whose means are wanted when not every state is kept, as c.a or [c.a, c.x].
    device: "auto", "cpu" or "gpu".
    check: False skips the checks on the input and the answer, for speed.
    detect: a detector that watches the system, as c.homodyne(1), or a list. Then shots is the number of runs, and
        r.record is what each one showed.
    record: a record that was measured, as r.record has it, for these detectors and times. The run then follows the
        state it tells of, with no dice, and tol is for that state.
    sem: for random runs, with method="jump" or detect: they go on until r.sem of all that is in track is below it, at
        every time. Then shots is the most there may be.
    """
    _args(tol=tol, shots=shots, seed=seed, method=method, dim=dim, device=device)
    if sem is not None:
        if record is not None or not detect and (method != "jump" or not _flat(noise, NOISE, True)):
            raise PhysicsError(
                'sem is for random runs. Ask for them with noise and method="jump", or with a detector, as'
                " detect=c.count(1), and with no record. Or leave sem out."
            )
        kw = dict(dim=dim, track=track, device=device, check=check, detect=detect)
        go = partial(run, H, t, start, noise, tol, method=method, **kw)
        return _until(go, _flat(track, TRACK), sem, shots, seed)
    H, jumps, track, flow = _op(H, True), _flat(noise, NOISE, True), _flat(track, TRACK), _core.flow
    was, start = start, start.last if isinstance(start, Result) else start  # carry on from an earlier run
    if isinstance(start, list):
        raise PhysicsError("start=r carries on from one run, and r has two swept lists. Pick one value with r[i].")
    if start is not None and not isinstance(start, State):
        raise PhysicsError(
            f"start is a state, as c.ket(1) or q.state(array, c), or an earlier result. You gave {start!r}."
        )
    times, kind = _times(t), None
    follows = lambda *os: any(chk._live(c, ("mean",)) for c in _fns(*os))  # noqa: E731
    if follows(H, *jumps):
        if detect is not None or method == "jump":
            raise PhysicsError(MEAN)
        H, jumps, means, feel, still = _follow(H, jumps)
        first, method, track = len(track), "exact", [*track, *(m.o for m in means), *(o for _, o in feel)]
    who = [i for i, x in enumerate(_pieces(noise)) for _ in _flat(x, NOISE, True)]  # the piece that each jump is of
    if record is not None and not detect:
        raise PhysicsError("A record needs the detectors that showed it: give them too, as detect=c.homodyne(1).")
    if detect is not None:
        if method != "auto" or device == "gpu":
            raise PhysicsError(
                "A watched run has its own method, on the CPU. With detect, leave method and device out."
            )
        seen = detectors(detect)
        # counters alone, and nobody asked for the means of each run: what nobody sees may go by dice too, which is faster
        fast = not track and record is None and all(d.clicks for d in seen)
        H, jumps, kind, eff = absorb(H, detect, jumps, t, times, check, fast)
        who = [i for i, d in enumerate(seen) for _ in d]
        who += [-1] * (len(jumps) - len(who))
    if isinstance(was, Result) and np.ndim(split(t)[0]) == 0 and split(was.t)[0][-1] > 0:
        moves = [w for w, o in (("H", [H]), ("the noise", jumps)) if any(chk._live(c, "t") for c in _fns(*o))]
        (a, d), b = split(was.t[-1]), split(was.t)[0][-1] + split(t)[0]
        if moves:
            raise PhysicsError(
                f"This run goes on from t = {chk._show(a, d)}, and {moves[0]} changes with time. Give both times to"
                f" go on, t=[{chk._show(a, d)}, {chk._show(b, d)}], or start=r.last to begin at 0 again."
            )
    parts = list(H.parts)
    for o in [start] + jumps + track:
        parts += [p for p in (o.parts if o is not None else ()) if p not in parts]
    have = start.parts if start is not None else ()
    D = prod(start.dims[have.index(p)] if p in have else p.dim or 1 for p in parts)
    _hold(parts, D * (start.v.shape[-1] if start is not None else 1), 10, "a run works with")
    if check:  # a formula that changes with time is judged at the run's own times
        chk.herm(H, times)
        chk.units(H, t, jumps)
        chk.known([p for o in jumps + track for p in o.parts], H, start, [p for o in jumps for p in o.parts])
    rates = [o.rate for o in jumps if hasattr(o, "rate")]  # no method runs a rate below 0
    [chk.rate(f, "a noise rate", t) for f in rates if not chk._live(f, ("mean",))]  # _rounds looks at the others
    if not parts:
        raise PhysicsError("Nothing to run: H has no parts and there is no start. Give H or start a part, as in c.n.")
    for p in parts:  # a part not in start begins in ket(0)
        start = p.ket(0) if start is None else start if p in start.parts else start * p.ket(0)
    if check:
        start._ok()
    swept = start.axis
    axes = sweeps(*_fns(H, *jumps, *track), *([swept] if swept else []))
    if follows(H, *jumps):
        rates = [(f, chk._bulk(f, times, axes).max()) for f in rates if chk._live(f, ("mean",))]
        flow = partial(_rounds, means, feel, still, rates, first, axes, tuple(split(t)[1]))
    rec = None
    if record is not None:
        rec, given = told(record, detect, axes, times, t)
        shots = rec.shape[1]
    track = track + [p.n for p in singles(parts) if hasattr(p, "n")]
    track += [o.dag * o for o in track]  # so var works from tracked means too
    keys = [key(o) for o in track]

    # identical spins may need only some of their levels here. The states that come back have them all
    fixed = [p._need(start, [H, *jumps, *track]) if hasattr(p, "_need") else p.dim or dim for p in parts]
    more = prod(p.dim / f for p, f in zip(parts, fixed) if p.dim)
    need = [start.dims[start.parts.index(p)] for p in parts]
    if check and dim:
        [chk.size(p, dim, _levels(start, start.parts.index(p))) for p in parts if p.dim is None]
    dims = [f or n for f, n in zip(fixed, need)]
    size = [f if check and p.kind == "mode" else None for p, f in zip(parts, fixed)]  # those that must hold the state
    back = [p.dim if hasattr(p, "_need") else s for p, s in zip(parts, size)]
    ops = [H, *jumps, *track]
    cap = [
        _sees(p, ops, max(LEAP, s + 1)) if s else f or _sees(p, ops, max(CAP, n + 1))
        for p, f, s, n in zip(parts, fixed, size, need)
    ]
    over = lambda k: size[k] and _cut(parts[k], size[k], tol, parts, "; check=False runs it anyway")  # noqa: E731
    v0, r0 = _v0(start, parts, dims), start.v.shape[-1]
    if swept:  # one start per batch entry: the start's axis moves with the same axis in H and noise
        shape = [len(a.vals) for a in axes]
        v0 = v0[np.unravel_index(np.arange(int(np.prod(shape))), shape)[[a is swept.axis for a in axes].index(True)]]
    v0, tb, how = pack(v0 if swept else v0[0]), pack(times, F), {"m": "watch"} if kind else {}

    def call(p, need):  # the method follows the sizes the state needs now
        D, p["norm"] = int(np.prod(need)), bool(check)  # unchecked, an H with loss built in may lose chance
        how.setdefault("m", "exact" if method == "auto" else method)
        # exact as long as it is cheaper:
        if method == "auto" and jumps and not fits(max(20, more) * p["batch"] * D * D):
            p["most"] = how["most"] = shots  # past shots columns flow says Full(-1, t), and random runs take over
        if how["m"] == "exact":
            how["keep"] = fits(len(times) * p["batch"] * int(np.prod(p["cap"])) * rank(D) * more)
            try:
                return flow(p, v0, r0, tb, tol, how["keep"], device)
            except _core.Full as e:
                if e.args[0] != -1:
                    raise
                how["m"] = "jump"
        n = int(max(10, more) * p["batch"] * np.prod(p["cap"]))  # 10 copies of what jump holds (measured: 4)
        if not fits(n * (shots + r0)):  # what jump holds: one state a shot and the start, then running sums
            e = PhysicsError(f"{shots:,} shots do not fit in memory here: about {MEM // (16 * n) - r0:,} do.")
            e.most = MEM // (16 * n) - r0  # for _until
            raise e
        if kind and not fast:
            return _core.watch(p, v0, r0, tb, tol, shots, seed, kind, eff, "cpu", None if rec is None else given)
        return _core.jump(p, v0, r0, tb, tol, shots, seed, device)

    rank = lambda D: (min(D, how.get("most", D)) if jumps else r0) if how["m"] == "exact" else shots + r0  # noqa
    p, out = _go(call, H, jumps, track, parts, dims, cap, axes, rank, times, tuple(split(t)[1]), size, over)
    most = tol if how["m"] == "exact" else max(tol, shots**-0.5)  # the random error is there anyway
    B, T = p["batch"], len(times)
    v = [
        [_fit(State(parts, d, unpack(x, C, (-1, r))), back, most, over) for d, r, x in zip(*row)]
        for row in zip(out["dims"], out["r"], out["v"])
    ]
    err = unpack(out["err"], F, (B,))
    if check:
        chk.out([s.v for row in v for s in row], tol)
        [row[-1]._ok(max(tol, TOL)) for row in v]  # H may have taken it there
        if err.max() > tol:
            raise PhysicsError(f"The answer may be off by {err.max():.1e}, more than tol = {tol:g}. Try a smaller tol.")
    mean, sem = unpack(out["mean"], C, (B, T, len(track))), unpack(out["sem"], F, (B, T, len(track)))
    kept = T == 1 or how["m"] == "exact" and how["keep"]
    d = split(t)[1]
    t = Qty(times, d) if any(d) else times
    clicks = hits(out, who, (B, shots)) if "count" in out and rec is None and (not kind or 1 in kind) else None
    seen = shown(out, detect, (B, shots, T), t, clicks, rec) if kind else None
    return Result(t, parts, v, mean, sem, keys, axes, err, out["dev"], how["m"], kept, check, seen, clicks)


def steady(H, noise, tol=1e-4, dim=None):
    """Where the noise leaves the system in the end: a State, or a list of them by swept value."""
    _args(tol=tol, dim=dim)
    H, jumps = _op(H), _flat(noise, NOISE)
    if not jumps:
        raise PhysicsError("q.steady needs noise: without it nothing settles. Give some, as in c.loss(0.1).")
    _still("q.steady", H, *jumps)
    # a part that only noise touches settles too. Modes that share photons get room above their limit, to see what leaves
    parts, (H0, *jumps0) = list(dict.fromkeys(p for o in (H, *jumps) for p in o.parts)), roomier([H, *jumps])
    room = list(dict.fromkeys(p for o in (H0, *jumps0) for p in o.parts))
    axes = sweeps(*_fns(H, *jumps))
    D = prod(p.dim or dim or 1 for p in room)  # with noise a state takes D^2 numbers (measured: 56 of them in all)
    _hold(room, D * D, 60 * prod(len(a.vals) for a in axes), "to settle takes", 4 * MEM)
    chk.herm(H)
    _units(H, jumps)
    [chk.rate(o.rate, "a noise rate") for o in jumps if hasattr(o, "rate")]
    size = [(p.dim or dim) if p.kind == "mode" else None for p in parts]
    dims = [1 if p.kind == "mode" else p.dim for p in room]  # below cap: the core says Full where cap is too small
    cap = [
        p.dim if p.modes else _sees(p, [H0, *jumps0], max(LEAP, s + 1)) if s else p.dim or _sees(p, [H0, *jumps0], 8)
        for p, s in zip(room, size)
    ]
    over = lambda k: size[k] and _cut(parts[k], size[k], tol, parts)  # noqa: E731
    call = lambda p, need: _core.steady(p, tol, "auto")  # noqa: E731
    p, out = _go(call, H0, jumps0, [], room, dims, cap, axes, lambda D: 3 * D, size=size, over=over)  # 30 full matrices
    vs = [State(parts, d, unpack(x, C, (-1, r))) for d, r, x in zip(out["dims"], out["r"], out["v"])]
    chk.out([s.v for s in vs], tol)
    vs = [_fit(s, size, tol, over) for s in vs]
    return vs if axes else vs[0]


def _floor(H, parts, dims, axes, i):
    """For each level of part i, a number that no energy of the states there lies under (Gershgorin), in any swept
    entry."""
    low = 0
    for x in H.terms:
        c, own, row = at(x.c, 0.0, axes).reshape(-1, *[1] * len(dims)), 1, 1
        for ks, m in _blocks(x, parts, dims):
            m, shape = np.asarray(m), [d if k in ks else 1 for k, d in enumerate(dims)]
            own, row = own * np.diag(m).reshape(shape), row * abs(m).sum(1).reshape(shape)
        low = low + (c * own).real - abs(c) * (row - abs(own))
    return np.moveaxis(low, i + 1, 0).reshape(dims[i], -1).min(1)


def eig(H, k=10, states=False, dim=None):
    """Energies, lowest first, with H's unit. A mode that sizes itself starts small. While the states asked for reach
    the top levels of one, the one they reach most grows, until growing it leaves the energies as they were."""
    _args(k=k, dim=dim)
    H = _op(H)
    parts = list(H.parts)
    if not parts:
        raise PhysicsError("H has no parts, so it has no energies to find. Give it a part, as in c.n.")
    _still("q.eig", H)
    fixed, axes, top, done, old, i = [p.dim or dim for p in parts], sweeps(*_fns(H)), [0] * len(parts), set(), None, -1
    cap = [f or _sees(p, [H], 8) for p, f in zip(parts, fixed)]  # as in steady: three free modes at 64 are too many
    most = min(k, prod(cap))  # the core keeps 3 k + 20 states while it searches, and k of each swept value after
    _hold(parts, prod(cap), 3 * most + 20 + most * prod(len(a.vals) for a in axes), "the search takes", 4 * MEM)
    chk.herm(H)
    unit = _units(H, [])

    def falls(i, low):
        """Whether H on free mode i at 256 levels, the rest in level 0, has an energy under low. The states found speak
        for the lower half of their levels, and where the floor does not rule out the others, H is solved whole."""
        d = [256 if j == i else f or 1 for j, f in enumerate(fixed)]
        if _floor(H, parts, d, axes, i)[cap[i] // 2 :].min() >= low:
            return False
        return np.linalg.eigvalsh(mat(H, parts, d)).min() < low

    while True:
        D = int(np.prod(cap))
        call = lambda p, need: _core.eig(p, min(k, D), 1e-10)  # noqa: E731
        p, out = _go(call, H, [], [], parts, cap, cap, axes, lambda D: k)
        e = unpack(out["e"], F, (p["batch"], min(k, D)))
        if i >= 0 and np.allclose(e[:, : old.shape[1]], old, atol=1e-6 * max(1, abs(old).max())):
            done.add(i)  # growing mode i changed nothing: it is big enough
        w = abs(unpack(out["v"], C, (p["batch"], *cap, -1))) ** 2  # each level's chance, in each state asked for
        lv = [w.sum(tuple(j + 1 for j in range(len(cap)) if j != i)) for i in range(len(cap))]  # (batch, level, state)
        # the chance at each mode's top, in as many levels as H can leap over
        tops = [x[:, -max(1, c // 8, _lift(p, i)) :].sum(1).max() for i, (c, x) in enumerate(zip(cap, lv))]
        left = [j for j, f in enumerate(fixed) if not f and j not in done and tops[j] > 1e-10]
        if not left:  # a fall far above the cut, which no state here reaches
            low = e[:, 0].min() - 1e-9 * max(1, abs(e).max())
            left = [j for j, (f, c) in enumerate(zip(fixed, cap)) if not f and c < 256 and falls(j, low)]
            done -= set(left)
        if not left:
            break
        i = max(left, key=lambda j: tops[j])
        # the lowest state in the top eighth of a mode of 64 levels or more at three sizes in a row: H falls for ever.
        # ponytail: a real minimum there at the third such size is taken for a fall; given a size, it is found
        top[i] = top[i] + 1 if cap[i] >= CAP and lv[i][:, -cap[i] // 8 :, 0].sum(1).max() > 0.5 else 0
        old, cap[i] = e, 2 * cap[i] if tops[i] > 1e-4 else cap[i] * 3 // 2  # where a trace is left, less will do
        if top[i] == 3 or not (
            fits(10 * p["batch"] * int(np.prod(cap)) * k)
            and fits(10 * max(c for f, c in zip(fixed, cap) if not f) ** 2)
        ):
            low = chk._show(e.min(), (-1, 0) if unit else (0, 0))
            raise PhysicsError(
                f"H has no lowest energy: it kept falling, to {low} at {D:,} levels. Check the signs in H."
            )
    more = roomier([H])[0]
    for g, more_g in zip(parts, more.parts):
        if g.dim != more_g.dim:  # modes that share photons, and H adds some: do these energies stay with more of them?
            e2 = np.reshape(split(eig(more, k, dim=dim))[0], (len(e), -1))
            if abs(e2[:, : e.shape[1]] - e).max() > 1e-5 * abs(e2).max():
                raise PhysicsError(
                    f"{chk._name(g, parts)} hold too few photons: what goes past them moves these energies. Give q.modes a"
                    " larger most, or ask for fewer with k=."
                )
            break
    es = np.reshape(e, [len(a.vals) for a in axes] + [e.shape[1]]) if axes else e[0]
    es = Qty(es, (-1, 0)) if unit else es  # a rate, as H gave it
    if not states:
        return es
    v = unpack(out["v"], C, (p["batch"], D, e.shape[1]))
    vs = [[State(parts, cap, b[:, j]) for j in range(e.shape[1])] for b in v]
    try:
        [s._ok() for row in vs for s in row]
    except PhysicsError:
        raise PhysicsError(
            "These states mix levels with different j: either those have the same energy, or H joins them. Leave states"
            " out, ask for fewer with k=, or split them by a small term in H: 1e-3 * (S.jx**2 + S.jy**2 + S.jz**2)."
        ) from None
    return es, vs if axes else vs[0]


def propagator(H, t, noise=None, tol=1e-4):
    """The gate that H makes in time t, or back in time for t below 0. It is worked out at whatever size a state
    asks for. With noise, the map that H and noise make of any state, a channel.Map, within tol. For a list of times, a
    list: what happens from the first time to each."""
    _args(tol=tol)
    v, jumps = split(t)[0], _flat(noise, NOISE)
    back = np.ndim(v) == 0 and isinstance(v, Real) and v < 0
    if back and jumps:
        raise PhysicsError(f"Noise can't be undone, so t is 0 or more, you gave {t!r}. Without noise t may be below 0.")
    H, times = _op(H), _times(-t if back else t) * (-1 if back else 1)
    if sweeps(*_fns(H, *jumps)):
        raise PhysicsError("q.propagator takes one H and one noise: no lists in them. Sweep with q.run instead.")
    if jumps:
        from .channel import _follow

        return _follow(H, t, jumps, tol)
    chk.herm(H, times)
    chk.units(H, t, None)
    many, u = np.ndim(v) > 0, split(t)[1]
    if not any(chk._live(c) for c in _fns(H)):
        if not many:
            return exp(-1j * H * t)
        return [exp(-1j * H * (Qty(x, u) if any(u) else x)) for x in times - times[0]]
    parts, tb = list(H.parts), times if many else np.unique([0, times[-1]])  # back in time: from t to 0, then turned

    @lru_cache(maxsize=16)  # a mode doubles until the state fits, and each gate of a list asks for all those sizes
    def gates(dims):
        """The top-left block of the gate at each time, at the sizes asked for: solved with room above each mode, then
        cut."""
        n = int(np.prod(dims))
        if not fits(len(tb) * n * n):
            raise PhysicsError(f"{len(tb)} gates on {n} levels do not fit in 1 GB. Ask for fewer times.")
        # each column of the gate as one column of a state: without noise flow leaves the columns in place. tol 1e-7:
        # a smaller one is below what rounding allows over long drives, and 1e-7 already gives the gate to 1e-10
        x = pack(np.eye(n) / np.sqrt(n), C)
        call = lambda p, need: _core.flow(p, x, n, pack(tb, F), 1e-7, many, "auto")  # noqa: E731
        cap = [_sees(p, [H], 2 * d) if p.kind == "mode" else d for p, d in zip(parts, dims)]
        p, out = _go(call, H, [], [], parts, list(dims), cap, [], lambda D: n, times, tuple(u))
        us = []
        for d, x in zip(out["dims"][0], out["v"][0]):
            m = unpack(x, C, (*d, n)) * np.sqrt(n)
            m = np.pad(m, [(0, max(0, a - b)) for a, b in zip(dims, d)] + [(0, 0)])[tuple(map(slice, dims))]
            us.append(m.reshape(n, n).conj().T if back else m.reshape(n, n))
        return us

    def gate(i):
        made = Made(lambda d: gates(tuple(map(int, d)))[i], "propagator", _gate, H, t, i)
        return Op([Term(fn(1), (Prim(tuple(parts), "propagator", made),))])

    return [gate(i) for i in range(len(tb))] if many else gate(-1)


def _gate(H, t, i):  # how a pickled gate is made again
    out = propagator(H, t)
    return out[i] if isinstance(out, list) else out


def status():
    """What the core runs on."""
    return dict(_core.device())


def from_qutip(obj, *parts):
    """A QuTiP ket or density matrix becomes a State, any other operator an Op. Give the parts in QuTiP's order."""
    if not hasattr(obj, "full"):
        raise PhysicsError("from_qutip reads a QuTiP object. For an array, use q.op(array, A) or q.state(array, A).")
    if not parts:
        raise PhysicsError("Say which parts it is on, in QuTiP's order: q.from_qutip(obj, c, A).")
    m = obj.full()
    if obj.isket or obj.isbra:
        return state(m.ravel() if obj.isket else m.conj().ravel(), *parts)
    if obj.isherm and abs(np.trace(m) - 1) < 1e-9 and np.linalg.eigvalsh(m)[0] > -1e-9:
        return state(m, *parts)  # ponytail: a projector reads as a state; q.op(obj.full(), ...) for the operator
    return op(m, *parts)
