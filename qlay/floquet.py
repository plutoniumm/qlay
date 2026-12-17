"""H that repeats every T: its modes, many periods from one, and the round noise settles in. docs/contract.md section 8."""

from math import prod
from numbers import Real

import numpy as np

from . import _core
from . import check as chk
from ._abi import C, F, pack, unpack
from .check import PhysicsError
from .fn import Sweep, at, sweeps
from .low import mat, prog
from .op import Part, op, roomier
from .result import Result
from .run import LEAP, MEM, NOISE, _args, _cut, _fit, _flat, _fns, _go, _levels, _lift, _op, _times, _v0, fits
from .run import run as _run
from .run import steady as _steady
from .state import State, _unit
from .units import Qty, split

__all__ = ["modes", "run", "steady"]
LISTS = "With env, H and noise take no lists. Use a loop over the values."
KEEPS = (
    "This system keeps something for ever, or settles very slowly, so the start still counts. Use floquet.run with a start,"
    " or add noise on every part."
)


def _moves(*ops):
    return any(chk._live(c) for c in _fns(*ops))


def _clock(t, tu):
    return Qty(t, tu) if any(tu) else t


def _period(T, end=None):
    """T as a plain number, checked to have the same unit as the time end."""
    v, d = split(T)
    if isinstance(v, (bool, np.ndarray)) or not isinstance(v, Real) or not 0 < v < np.inf:
        raise PhysicsError(f"T is the time after which H repeats, a number above 0, as T=2*np.pi/w. You gave {T!r}.")
    if end is not None and tuple(d) != tuple(split(end)[1]):
        raise PhysicsError(f"T and t need the same unit, or both none. You gave T = {T}, and t up to {end}.")
    return float(v)


def _repeats(what, ops, T, t0, end, axes, most, tu):
    """Refuses ops whose numbers are not the same again one T later: looked at 400 times in up to 100 periods."""
    u = t0 + T * (np.arange(400) + 0.37) / 400
    n = np.unique(np.geomspace(1, max(1, (end - t0) // T), 100).astype(int))
    later = u + T * n[:, None]
    for c in [c for c in _fns(*ops) if chk._live(c)]:
        a = at(c, u.astype(complex), axes)
        b = at(c, later.ravel().astype(complex), axes).reshape(len(n), *a.shape)
        gap = np.where((later <= end)[..., None], abs(a - b), 0)
        bad = gap > (most + 1e-14 * n[:, None, None]) * max(abs(a).max(), abs(b).max())  # 1e-14: rounding of n T
        if bad.any():
            k = np.argmax(bad.any((1, 2)))
            i, j = np.unravel_index(np.argmax(gap[k]), a.shape)
            a, b = (chk._show(np.round(z, 6), c.dim) for z in (a[i, j], b[k, i, j]))
            raise PhysicsError(
                f"{what} does not repeat every T = {_clock(T, tu)}: {c!r} is {a} at t = {chk._show(u[i], tu)}, and {b}"
                f" {'one T' if n[k] == 1 else f'{n[k]} T'} later. Give the time after which all of it is the same again,"
                " as T=2*np.pi/w, and write a pulse out for every round."
            )


def _maps(H, jumps, parts, dims, axes, times, tol, norm=True):
    """What happens to any state from times[0] to each of times, a row of them per swept value: the gate, (D, D), or with
    noise the map, (D^2, D^2), on rho laid out row by row. They are read off a state that pairs the system with a still
    copy of itself. Also how far that state may be off. norm: False for an H with loss built in."""
    D = prod(dims)  # ponytail: a map has D^4 numbers, so it is for 50 levels at most; run takes q.run from there on
    size, v0, tb = [*dims, D], pack(np.eye(D).ravel() / D**0.5, C), pack(times, F)
    call = lambda p, need: _core.flow({**p, "norm": norm}, v0, 1, tb, tol, True, "auto")  # noqa: E731
    _, out = _go(call, H, jumps, [], [*parts, Part(None, D, "qudit")], size, size, axes, lambda D: 1, times)

    def one(r, x):
        k = unpack(x, C, (D * D, r)) * D**0.5  # its columns are the Kraus operators
        return (k @ k.conj().T).reshape([D] * 4).swapaxes(1, 2).reshape(D * D, -1) if jumps else k.reshape(D, D)

    return [[one(r, x) for r, x in zip(*row)] for row in zip(out["r"], out["v"])], unpack(out["err"], F, (-1,)).max()


def _room(ops, parts, axes):
    """ops, and parts, with room above the limit of modes that share photons, so that what would go past it is seen. Also
    the most levels that ops take each part up by: with so many at its top empty, nothing goes past them."""
    more = roomier(ops)
    was, now = (dict.fromkeys(p for o in x for p in o.parts) for x in (ops, more))
    new = dict(zip(was, now))
    room = [new.get(p, p) for p in parts]
    cap = [max(p.dim or 0, LEAP + 1) if p.kind == "mode" else p.dim for p in room]
    p = prog(more[0], more[1:], [], room, cap, cap, axes)
    return more, room, [max(2, _lift(p, k)) for k in range(len(room))]


def _turns(U):
    """The angles of a gate's eigenvalues, and its eigenvectors. They are those of i (1 - W) / (1 + W), where W is U
    turned so that its widest gap sits at -1: that matrix is its own mirror and rises with the angle, so equal and nearly
    equal angles still get vectors at right angles."""
    a = np.sort(np.angle(np.linalg.eigvals(U)))
    gap = np.diff(a, append=a[0] + 2 * np.pi)
    mid, one = a[np.argmax(gap)] + gap.max() / 2, np.eye(len(U))
    W = -U * np.exp(-1j * mid)
    m = 1j * np.linalg.solve(one + W, one - W)
    x, v = np.linalg.eigh((m + m.conj().T) / 2)
    return 2 * np.arctan(x) + mid - np.pi, v


class Modes:
    """The states that come back after every T. e: their energies, within pi/T of 0, lowest first."""

    def __init__(self, H, T, parts, dims, axes, tu):
        self.parts, self.dims, self._H, self._T, self._axes, self._tu = parts, list(dims), H, T, axes, tu
        turns = [_turns(K[-1]) for K in self._gates([0, 1])]
        e = np.array([(np.pi - a) % (2 * np.pi) - np.pi for a, _ in turns])
        order = np.argsort(e, 1)
        self._e = np.take_along_axis(e, order, 1) / T
        self._v = np.array([v[:, i] for (_, v), i in zip(turns, order)])
        e = self._e.reshape(*[len(a.vals) for a in axes], -1)
        self.e = Qty(e, (-1, 0)) if any(tu) else e

    def __repr__(self):
        return f"Modes: {prod(self.dims)} states that come back after every T = {_clock(self._T, self._tu)}"

    def _gates(self, u):
        """The gates from 0 to each of u, in periods, as exact as rounding lets a long period be."""
        for tol in (1e-10, 1e-8, 1e-6):
            try:
                return _maps(self._H, [], self.parts, self.dims, self._axes, self._T * np.asarray(u), tol)[0]
            except PhysicsError as e:
                why = e
        raise why

    def _at(self, u):
        """The modes, as columns, at each of u, in periods: (batch, len u, D, D)."""
        u = np.round(np.asarray(u) % 1, 12) % 1
        all_ = np.unique(np.r_[0, u, 1])
        i, turn = np.searchsorted(all_, u), 1j * self._T * u[:, None, None]
        return np.array([np.array(K)[i] @ v * np.exp(turn * e) for K, v, e in zip(self._gates(all_), self._v, self._e)])

    def at(self, t):
        """The modes at time t, a list of states in the order of e. For a swept H, one such list per value."""
        v, d = split(t)
        if np.ndim(v) or not isinstance(v, Real) or v and tuple(d) != tuple(self._tu):
            raise PhysicsError(f"at takes one time in the unit of T = {_clock(self._T, self._tu)}. You gave {t!r}.")
        out = [[State(self.parts, self.dims, v) for v in P[0].T] for P in self._at([v / self._T])]
        return out if self._axes else out[0]

    def _frame(self, ops, tol):
        """The equation seen from the modes: their energies, moved by whole steps of 2 pi/T to where each one's mean energy
        is, those steps, and each of ops there as a sum of waves X[k] e^(2 pi i k t/T), with k."""
        lay = lambda o: np.array(  # noqa: E731
            [mat(o, self.parts, self.dims, s * self._T) for s in (u if _moves(o) else u[:1])]
        )
        n = 32
        u, step, e = np.arange(n) / n, 2 * np.pi / self._T, self._e[0]
        P = self._at(u)[0]
        turn = np.round(((P.conj() * (lay(self._H) @ P)).sum(1).real.mean(0) - e) / step)
        while True:
            P = self._at(u)[0] * np.exp(2j * np.pi * u[:, None, None] * turn)
            X = [np.fft.fft(P.conj().swapaxes(1, 2) @ lay(o) @ P, axis=0) / n for o in ops]
            k = np.fft.fftfreq(n, 1 / n)
            if all((abs(x[abs(k) > n / 4]) ** 2).sum(0).max() <= (tol * abs(x).max()) ** 2 for x in X):
                return e + step * turn, turn, k, X
            if n == 4096:
                raise PhysicsError("H changes too fast within one T to find its modes' waves. Use smoother pulses.")
            n *= 2
            u = np.arange(n) / n

    def _hops(self, c, e, k, x):
        """The hops between modes that coupling c makes: k, to, from, the energy each gives the bath, and its amplitude,
        whose square is the rate: the bath's spectrum at that energy times |X|^2."""
        k_, a, b = np.nonzero(abs(x) > 1e-9 * abs(x).max())
        w, unit = e[b] - e[a] - 2 * np.pi / self._T * k[k_], any(self._tu)
        w = np.where(abs(w) > 1e-9 * max(2 * np.pi / self._T, abs(e).max()), w, 0)
        with np.errstate(all="ignore"):
            s, d = split(c.spectrum(Qty(w, (-1, 0)) if unit else w))
        y = x.sum(0)  # the operator at one time
        if np.shape(s) != w.shape or abs(y - y.conj().T).max() > 1e-9 * abs(y).max():
            raise PhysicsError(
                "env is a bath that trades energy, on something one can measure, as A.x or c.a + c.a.dag. One that trades"
                f" particles needs bath.run. You gave one on {c.op}."
            )
        d = tuple(p + 2 * r for p, r in zip(d, _unit(c.op) or (0, 0)))
        if d != ((-1, 0) if unit else (0, 0)):
            raise PhysicsError("The bath and H need the same units: all numbers in GHz, MHz or kHz, or all plain.")
        s = np.real(s)
        if (w == 0).any():
            near = 2 * np.pi / self._T * np.array([1e-6, 1e-3])
            with np.errstate(all="ignore"):
                low, high = split(c.spectrum(Qty(near, (-1, 0)) if unit else near))[0]
            if not low <= 1.2 * abs(high):  # it keeps rising towards 0
                raise PhysicsError(
                    "This bath has endless slow noise (s below 1 at T above 0), which env can't follow. Use bath.run"
                    ' with method="heom": it keeps the bath\'s memory.'
                )
        if not (np.isfinite(s) & (s >= 0)).all():
            i = np.argmin(np.isfinite(s) & (s >= 0))
            raise PhysicsError(
                f"A bath's spectrum is a number, 0 or more, but this one is {s[i]:g} at w = {chk._show(w[i], (-1, 0) if unit else None)}."
            )
        amp = np.sqrt(s) * x[k_, a, b]
        on = abs(amp) ** 2 > 1e-10 * np.max(abs(amp) ** 2, initial=0)
        return k[k_][on], a[on], b[on], w[on], amp[on]

    def rates(self, env):
        """How often a bath makes the system hop, per time: [a, b] is from mode b to mode a."""
        if self._axes:
            raise PhysicsError("rates is for one H, with no lists. Use a loop over the values.")
        e, _, k, X = self._frame([c.op for c in _baths(env)], 1e-6)
        out = np.zeros((len(e),) * 2)
        for c, x in zip(_baths(env), X):
            _, a, b, _, amp = self._hops(c, e, k, x)
            np.add.at(out, (a, b), abs(amp) ** 2)
        return Qty(out, (-1, 0)) if any(self._tu) else out


def _baths(env):
    env = env if isinstance(env, (list, tuple)) else [] if env is None else [env]
    for c in env:
        if not (hasattr(c, "op") and hasattr(c, "spectrum")):
            raise PhysicsError(
                f"env is a bath on an operator, as bath.ohmic(0.1, 5).on(A.x), or a list. You gave {c!r}."
            )
    return env


def modes(H, T):
    """The states that come back after every T, for an H that repeats every T, and their energies m.e.
    m.at(t) gives them at time t. m.rates(env): how often a bath makes the system hop between them."""
    H, tu = _op(H), tuple(split(T)[1])
    T, parts, axes = _period(T), H.parts, sweeps(*_fns(H))
    if not parts:
        raise PhysicsError("H has no parts, so it has no modes to find. Give it a part, as in A.z.")
    for p in parts:
        if p.dim is None:
            raise PhysicsError(
                f"{chk._name(p, parts)} needs a size here, as q.mode(dim=20): these energies have no lowest one to"
                " start from. Try two sizes: the modes that stay are right."
            )
    (more,), room, _ = _room([H], parts, axes)
    dims, wide = ([p.dim for p in x] for x in (parts, room))
    if not fits(64 * prod(wide) ** 2):
        raise PhysicsError(f"{prod(dims):,} levels are too many for all modes. Use fewer or smaller parts.")
    _repeats("H", [H], T, 0.0, 2 * T, axes, 1e-6, tu)
    chk.herm(H, _clock(np.array([0, T]), tu))
    chk.units(H, _clock(T, tu), None)
    m = Modes(H, T, parts, dims, axes, tu)
    if wide != dims:  # as in q.eig: are these energies there with more photons too? They repeat every 2 pi/T
        gap = (m._e[:, :, None] - Modes(more, T, room, wide, axes, tu)._e[:, None]) * T / (2 * np.pi)
        if abs(gap - np.round(gap)).min(2).max() > 1e-5 * abs(m._e).max() * T / (2 * np.pi) + 1e-8:
            g = next(p for p, q in zip(parts, room) if p.dim != q.dim)
            raise PhysicsError(
                f"{chk._name(g, parts)} hold too few photons: H adds some, and what goes past them moves these energies."
                " Give each mode its own size instead, as q.mode(dim=20)."
            )
    return m


def _sizes(r, room, tol):
    """The levels to start with: all of a part with a size, else those that run r fills, at least 8."""
    out = [p.dim for p in room]
    for i in [i for i, d in enumerate(out) if d is None]:
        tails = [np.cumsum(_levels(s, i)[::-1])[::-1] for row in r._v for s in row]
        out[i] = max(8, *(2 + int((x > (tol / 4) ** 2).sum()) for x in tails))
    return out


def _apart(s, o):
    """The trace distance of two states of the same parts."""
    big = np.maximum(s.dims, o.dims)
    a, b = s._to(s.parts, big)[0], o._to(s.parts, big)[0]
    r = np.linalg.qr(np.hstack([a, b]), mode="r")
    return abs(np.linalg.eigvalsh(r * np.repeat([1, -1], [a.shape[1], b.shape[1]]) @ r.conj().T)).sum() / 2


def _grow(solve, parts, dims, up, tol, stop):
    """solve(dims), rows of states, with every mode wide enough: until no state is in its top up levels (a chance p
    there moves it by sqrt(p)), or until more room moves none. And how far they may be off. None when stop(D) says so.
    A mode you gave a size gets a little room at a time, to see what leaves. up, and the dims of modes that share
    photons, are from _room."""
    size, old = [p.dim if p.kind == "mode" else None for p in parts], None
    while not stop(prod(dims)):
        rows, err = solve(dims)
        rows = [[State(parts, dims, v) for v in row] for row in rows]
        own = [[_fit(s, size, tol, lambda i: _cut(parts[i], size[i], tol, parts)) for s in row] for row in rows]
        top = lambda i: max(_levels(s, i)[-up[i] :].sum() for row in rows for s in row)  # noqa: E731
        full = [i for i, p in enumerate(parts) if p.kind == "mode" and not p.modes and top(i) > (tol / 4) ** 2]
        if not full or old and max(_apart(*x) for pair in zip(old, rows) for x in zip(*pair)) <= tol / 4:
            return own, err
        old, dims = rows, list(dims)
        for i in full:
            dims[i] += up[i] if size[i] else max(dims[i] // 4 + 1, up[i])
    return None, None


def _sure(make, tol, why):
    """make(tol of one period), done again finer when one period's error, as it adds up, could be seen."""
    for fine in (1e-7, 1e-10, 1e-12):
        out, err = make(fine)
        if err <= tol / 2:
            return out, err
    raise PhysicsError(why)


def _leaps(maps, noisy, v0, x, tol):
    """V at each of x, in periods, from each of v0: powers of one period's step, then the rest of a period. maps(u, fine)
    is _maps from 0 to each of u."""
    D, n = len(v0[0]), np.floor(x).astype(int)
    s = np.round(x - n, 10)
    off = np.unique(s[s > 0])
    room = max(1, int(MEM // (64 * len(v0) * D ** (4 if noisy else 2))))  # how many maps to hold at once

    def make(fine):
        rows, worst, reach = [[None] * len(x) for _ in v0], 0, n.max() + 1
        for i in range(0, max(len(off), 1), room):
            own = off[i : i + room]
            got, err = maps(np.r_[0, own, [1] * (i == 0)], fine)
            worst = max(worst, err)
            if i == 0:
                whole = [g[-1] for g in got]
                far = [(_powers if noisy else _spins)(g, v, n) for g, v in zip(whole, v0)]
            for row, g, f in zip(rows, got, far):
                for j in np.flatnonzero(np.isin(s, [0, *own] if i == 0 else own)):
                    y = g[np.searchsorted(own, s[j]) + 1] @ f[j] if s[j] else f[j]
                    row[j] = chk.rho(y.reshape(D, D), tol) if noisy else y
        if noisy and D * worst * reach > tol / 2:  # noise forgets: errors add up only as long as it remembers
            lam = max(np.sort(np.append(abs(np.linalg.eigvals(g)), 0))[-2] for g in whole)
            reach = min(reach, 1 / max(1 - lam, 1e-300))
        return rows, D * worst * reach

    return _sure(make, tol, f"The small errors of so many periods add up to more than tol = {tol:g}. Ask for fewer.")


def _spins(U, v, n):
    """The gate U used n[j] times on v, for each j."""
    a, w = _turns(U)
    c = w.conj().T @ v
    return [w @ (np.exp(1j * a * k)[:, None] * c) for k in n]


def _powers(S, v, n):
    """The map S used n[j] times on v v†, for each j: from one n to the next by squares of S."""
    pw, rho, last, out = [S], (v @ v.conj().T).ravel(), 0, {}
    for k in np.unique(n):
        for i, bit in enumerate(reversed(f"{k - last:b}")):
            if i == len(pw):
                pw.append(pw[-1] @ pw[-1])
            rho = pw[i] @ rho if bit == "1" else rho
        out[k], last = rho, k
    return [out[k] for k in n]


def _kept(maps, err):
    """The state that the last of one start's maps leaves as it is, as V, and how far it may be off."""
    S = maps[0][-1]
    D = round(len(S) ** 0.5)
    even = np.eye(D).ravel() / D
    try:  # (S - 1 + even tr) rho = even has one answer, of trace 1, when S has one
        m = np.linalg.inv(S - np.eye(D * D) + np.outer(even, D * even))
    except np.linalg.LinAlgError:
        return None, np.inf
    off = D * err * np.linalg.norm(m)
    return chk.rho((m @ even).reshape(D, D), 0.1) if off < 0.1 else None, off


def _drift(e, still, waves, step, times, tol):
    """As _maps with noise, for energies e, jumps that stand still and jumps that are sums of waves, {k: matrix} each
    beside e^(i step k t): Runge-Kutta steps, halved until they agree, in a frame that turns with the energies.
    q.run takes minutes here, with so many dense jumps that change."""
    D, k = len(e), np.array(sorted({j for ms in waves for j in ms}))
    ms, one = np.array([[ms.get(j, np.zeros((D, D))) for j in k] for ms in waves]), np.eye(D)
    turn = lambda t: np.exp(1j * np.subtract.outer(e, e).ravel() * t)  # noqa: E731

    def noise(L):
        n = np.tensordot(L.conj(), L, ((0, 1), (0, 1)))
        keep = np.einsum("gik,gjl->ijkl", L, L.conj(), optimize=True).reshape(D * D, -1)
        return keep - (np.kron(n, one) + np.kron(one, n.T)) / 2

    fixed = noise(np.reshape(still, (-1, D, D)))

    def rate(t):
        z = turn(t)
        return z[:, None] * (fixed + noise(np.tensordot(ms, np.exp(1j * step * k * t), (1, 0)))) * z.conj()

    def walk(n):
        S, out, g1 = np.eye(D * D, dtype=complex), [], rate(times[0])
        for a, b in zip([times[0], *times], times):
            m = int(np.ceil((b - a) * step * n))
            for i in range(m):
                h = (b - a) / m
                g0, g, g1 = g1, rate(a + (i + 0.5) * h), rate(a + (i + 1) * h)
                k1 = g0 @ S
                k2 = g @ (S + h / 2 * k1)
                k3 = g @ (S + h / 2 * k2)
                S = S + h / 6 * (k1 + 2 * k2 + 2 * k3 + g1 @ (S + h * k3))
            out.append(S)
        return np.array(out)

    n, old = 8, walk(4)
    while True:
        new = walk(n)
        err = abs(new - old).max() * D / 15
        if err <= tol:
            new = new + (new - old) / 15
            return [[turn(t).conj()[:, None] * S * turn(times[0]) for t, S in zip(times, new)]], err
        if n == 2**12:
            raise PhysicsError("The noise changes too fast within one T to follow with env. Use smoother pulses.")
        n, old = 2 * n, new


def _markov(H, ops, env, parts, s0, axis, t0, T, x, tol, tu, dims):
    """V at x periods after t0 with baths: the Floquet-Markov equation. ops: what the baths are on, then the jumps. Seen
    from the modes it is ordinary noise, and H is their energies. Hops whose energies lie within 10 times their rates act
    together, as one jump: to the bath they are the same, and apart they would dephase what they share. The others average
    out. s0: the starts, or None for the state that stays."""
    m, D, f = Modes(H, T, parts, dims, [], tu), prod(dims), Part(None, prod(dims), "qudit")
    e, turn, k, X = m._frame(ops, tol)
    hops, u = [m._hops(c, e, k, y) for c, y in zip(env, X)], t0 / T + x
    back = m._at(u)[0] * np.exp(2j * np.pi * u[:, None, None] * turn)
    v = s0 and [back[0].conj().T @ s for s in s0]

    def join(p):  # p: the chance of each mode, as a hop from an empty one is nothing to the others
        out = []
        for _, _, b, w, amp in hops:
            r = 10 * abs(amp) ** 2 * p[b]
            i = np.argsort(w - r)
            out.append(np.split(i, np.flatnonzero((w - r)[i][1:] > np.maximum.accumulate((w + r)[i])[:-1]) + 1))
        return out

    def follow(groups, fixed):  # fixed: without the part of a jump that turns against the rest, at 2 pi/T or more
        still, waves = [], [{j: a for j, a in zip(k, y) if abs(a).max() > 1e-9 * abs(y).max()} for y in X[len(env) :]]
        for (j, a, b, _, amp), gs in zip(hops, groups):
            for g in gs:
                ms = {}
                for h in g:
                    ms.setdefault(j[h], np.zeros((D, D), complex))[a[h], b[h]] += amp[h]
                if fixed or len(ms) < 2:
                    still += ms.values()
                else:
                    waves.append(ms)
        if any(len(ms) > 1 for ms in waves):

            def drift(u, fine):  # the same for every start
                (one,), err = _drift(e, still, waves, 2 * np.pi / T, t0 + T * u, fine)
                return [one] * len(v or [0]), err

            return _leaps(
                drift, True, v or [_sure(lambda fine: _kept(*drift(np.array([0, 1]), fine)), tol, KEEPS)[0]], x, tol
            )
        q = np.reshape(still + [a for ms in waves for a in ms.values()], (-1, D * D))
        q = np.linalg.qr(q, mode="r") if len(q) > D * D else q  # D^2 jumps do for any number of them
        still, hold = [op(a.reshape(D, D), f) for a in q], op(np.diag(e), f)
        if v is None:
            try:
                start = _steady(hold, still, tol=tol / 2)
            except PhysicsError:
                raise PhysicsError(KEEPS) from None
        else:
            wide = max(a.shape[1] for a in v)
            start = [np.pad(a, [(0, 0), (0, wide - a.shape[1])]) for a in v]
            start = State([f], [D], start if axis else start[0], axis)
        r = _run(hold, t0 + T * x, start, still, tol=tol / 2)
        return [[s.v for s in row] for row in r._v], r._err.max()

    rows, _ = follow(join(np.ones(D)), True)
    rows, err = follow(join(np.max([(abs(a) ** 2).sum(1) for row in rows for a in row], 0)), False)
    return [[p @ a for p, a in zip(back, row)] for row in rows], err


def run(H, t, start=None, T=None, noise=None, env=None, tol=1e-4):
    """Follow an H that repeats every T over many periods, for little more than the price of one. The answer is q.run's.

    T: the time after which H, and noise that changes, is the same again, as 2*np.pi/w.
    env: a bath on an operator, as bath.ohmic(0.1, 5).on(A.x), or a list of them: the Floquet-Markov equation, for baths
    that are weak and forget fast. The rest is as in q.run.
    """
    _args(tol=tol)
    H, jumps, env, times, tu = _op(H), _flat(noise, NOISE), _baths(env), _times(t), tuple(split(t)[1])
    if T is None:
        raise PhysicsError("Give T, the time after which H repeats, as T=2*np.pi/w.")
    T, t0, end, axes = _period(T, _clock(times[-1], tu)), times[0], times[-1], sweeps(*_fns(H, *jumps))
    if isinstance(start, Result) and np.ndim(split(t)[0]) == 0:
        past = split(start.t)[0][-1] / T
        if abs(past - round(past)) > 1e-9 * max(1, past):
            raise PhysicsError(
                f"This run goes on from {past:.6g} periods, where H is not as it was at the start. Give both times to go"
                " on, or stop the first run after whole periods."
            )
    if env and axes:
        raise PhysicsError(LISTS)
    a, b = (min(t0, 0.0), max(end, 2 * T)) if env else (t0, end)  # the modes are found from 0 to T
    _repeats("H", [H], T, a, b, axes, tol / 10, tu)
    _repeats("The noise", jumps, T, a, b, axes, tol / 10, tu)
    x = np.round((times - t0) / T, 10)

    def stop(D):  # few periods, where q.run is as fast, or too big
        return not env and x[-1] <= (D * D if jumps else D) or not fits(10 * B * D ** (4 if jumps or env else 2))

    def direct():
        return _run(H, _clock(times, tu), start, noise, tol=tol)

    B, parts = 1, {p for o in (H, start, *jumps) for p in getattr(o, "parts", ())}
    if end == t0 or not env and (not _moves(H, *jumps) or stop(prod(p.dim or 8 for p in parts))):
        return direct()
    soon = np.array([t0, t0 + T * min(x[-1], 1 if env else 20)])  # checks it all, and finds the sizes to begin with
    first = _run(H, _clock(soon, tu), start, noise, tol=tol, track=[c.op for c in env])
    parts, axes, B = first.parts, first._axes, len(first._v)
    seen = x  # with modes, also looked at in between, so that none is cut while nobody looks
    if any(p.kind == "mode" for p in parts):
        seen = np.array([2**i + i % 4 / 4 for i in range(int(np.log2(max(x[-1], 1))) + 1)])
        seen = np.unique(np.r_[x, seen[seen < x[-1]]])
    rows = None
    (more, *ops), room, up = _room([H, *(c.op for c in env), *jumps], parts, axes)
    if first._kept and first.method == "exact":
        v0 = lambda dims: [_v0(row[0], parts, dims)[0] for row in first._v]  # noqa: E731
        if env:
            axis = axes[0] if axes else None
            solve = lambda dims: _markov(more, ops, env, room, v0(dims), axis, t0, T, seen, tol, tu, dims)  # noqa: E731
        else:
            maps = lambda dims: lambda u, fine: _maps(more, ops, room, dims, axes, t0 + T * u, fine)  # noqa: E731
            solve = lambda dims: _leaps(maps(dims), bool(jumps), v0(dims), seen, tol)  # noqa: E731
        rows, err = _grow(solve, parts, _sizes(first, room, tol), up, tol, stop)
    if rows is None:
        if env:
            raise PhysicsError("This is too big for a run with env: its modes must fit in memory. Use smaller parts.")
        return direct()
    rows = [[row[i] for i in np.searchsorted(seen, x)] for row in rows]
    none = np.zeros((B, len(x), 0))
    return Result(_clock(times, tu), parts, rows, none, none, [], axes, np.full(B, err), first.device, "exact", True)


def steady(H, noise=None, T=None, t=None, tol=1e-4, env=None):
    """The round that noise settles in, over one T or at the times t, as a Result. Its average is r.mean(o)[:-1].mean().
    H and noise repeat every T. env: a bath, or a list of them, as in floquet.run."""
    _args(tol=tol)
    H, jumps, env = _op(H), _flat(noise, NOISE), _baths(env)
    if T is None:
        raise PhysicsError("Give T, the time after which H repeats, as T=2*np.pi/w.")
    tu = tuple(split(T if t is None else t)[1])
    T, axes = _period(T, None if t is None else _clock(np.max(split(t)[0]), tu)), sweeps(*_fns(H, *jumps))
    if not jumps and not env:
        raise PhysicsError("Without noise nothing settles. Give some, as in c.loss(0.1), or see floquet.modes.")
    if env and axes:
        raise PhysicsError(LISTS)
    if len(axes) > 1:
        raise PhysicsError("floquet.steady sweeps one list at most. Use a loop for the other.")
    times = np.linspace(0, T, 101) if t is None else _times(t)
    t0 = times[0]
    a, b = (min(t0, 0.0), max(t0, 0.0) + 2 * T) if env else (t0, t0 + 2 * T)  # the modes are found from 0 to T
    _repeats("H", [H], T, a, b, axes, tol / 10, tu)
    _repeats("The noise", jumps, T, a, b, axes, tol / 10, tu)
    one = _clock(np.array([t0, t0 + T]), tu)
    first = _run(H, one, None, noise, tol=tol, track=[c.op for c in env])  # checks it all
    parts, B = first.parts, len(first._v)
    stop = lambda D: not fits(10 * D**4 if env else 200 * B * D**2)  # noqa: E731
    full = PhysicsError(
        "This needs more levels than fit in memory. Use smaller parts or more loss, or q.run until it settles."
    )
    for _ in range(20 if jumps and any(p.dim is None for p in parts) else 0):  # to begin with about the right size
        was = prod(first._v[0][-1].dims)
        first = _run(H, one, first.last, noise, tol=tol)
        D = prod(first._v[0][-1].dims)
        if stop(D * max(D, was) // was):  # where the next round would take it
            raise full
    (more, *ops), room, up = _room([H, *(c.op for c in env), *jumps], parts, axes)
    last, seen = [row[-1] for row in first._v], None

    def solve(dims):
        nonlocal last, seen
        if env:
            return _markov(more, ops, env, room, None, None, t0, T, np.zeros(1), tol, tu, dims)
        starts = [_v0(s, parts, dims)[0] for s in last]
        rows, err, seen = _rounds(more, ops, room, dims, axes, np.array([t0, t0 + T]), starts, seen, tol)
        last = [State(parts, dims, v) for (v,) in rows]
        return rows, err

    rows, _ = _grow(solve, parts, _sizes(first, room, tol), up, tol, stop)
    if rows is None:
        raise full
    start = Result(np.array([t0]), parts, rows, None, None, [], axes, [0], "", "exact", True).last
    if env:
        return run(H, _clock(times, tu), start, T, noise, env, tol)
    return _run(H, _clock(times, tu), start, noise, tol=tol)


def _rounds(H, jumps, parts, dims, axes, times, starts, seen, tol):
    """The state that one period P leaves as it is, for each swept value, as V, and how far it may be off. P has D^4
    numbers, so it is never built: GMRES (Saad and Schultz 1986) finds rho = P rho from some runs over one period. Each
    time the part of P without jumps is undone, so that weak noise needs no more runs than strong noise.
    starts: states to begin at. The first time, beside each goes one at random: what is kept for ever, or nearly, leaves two
    answers. seen, also given back: how errors grow, known from an earlier call with fewer levels."""
    D, n = prod(dims), 1 if seen else 2
    N, signs = n * len(starts), Sweep(np.arange(2 * n))  # of each, its part above 0 and its part below run apart
    flip, size = lambda M: M.conj().swapaxes(-1, -2), lambda M: np.linalg.norm(M, axis=(1, 2))[:, None, None]
    real = lambda X: X.real + X.imag  # X = X† as one real matrix, as long as X, so that rounding can't leave those
    back = lambda M: (M + flip(M) + 1j * (M - flip(M))) / 2  # noqa: E731
    tr = lambda M: np.trace(M, axis1=1, axis2=2)[:, None, None]  # noqa: E731
    far = lambda M: np.linalg.norm(back(M), "nuc", (1, 2))  # noqa: E731
    low, gain, fine, least = seen or (None, 1, 1e-7, 1e-12)

    def period(M):
        nonlocal fine, least
        w, u = np.linalg.eigh(back(M))
        w = np.stack([w, -w], 1).clip(0)[:, :, None]
        big = w.sum(3, keepdims=True)
        v = pack(u[:, None] * np.sqrt(np.where(big > 0, w / np.where(big > 0, big, 1), 1 / D)), C)  # none is empty
        call = lambda p, need: _core.flow(p, v, D, pack(times, F), fine, False, "auto")  # noqa: E731
        while True:
            try:
                _, out = _go(call, H, jumps, [], parts, dims, dims, [*axes, signs], lambda D: D, times)
                break
            except PhysicsError:
                if fine > 1e-8:
                    raise
                fine = least = 100 * fine  # a long period: rounding allows no finer
        v = [unpack(x[-1], C, (D, r[-1])) for r, x in zip(out["r"], out["v"])]
        y = np.array([real(a @ flip(a)) for a in v]).reshape(N, 2, D, D) * big
        return y[:, 0] - y[:, 1], unpack(out["err"], F, (-1,)).max()

    K = _maps(H - 0.5j * sum(o.dag * o for o in jumps), [], parts, dims, axes, times, 1e-7, False)[0]
    K = np.repeat([k[-1] for k in K], n, 0)
    pw = [K / np.maximum(1, np.linalg.norm(K, 2, (1, 2)))[:, None, None]]
    while len(pw) < 30 and abs(pw[-1]).max() > 1e-9:
        pw.append(pw[-1] @ pw[-1])

    def undo(M):  # X + K X K† + K^2 X K^2† + ..., by doubling
        X = back(M)
        for k in pw:
            X = X + k @ X @ flip(k)
        return real(X)

    even = undo(np.eye(D)[None] / D)
    even = even / tr(even)

    def step(M):
        M = undo(M)
        return M - tr(M) * even

    v = np.arange(1.0, D * D + 1).reshape(1, D, D) % 1.618
    for _ in range(3):  # the most that step makes of an error
        u = step(v - tr(v) * np.eye(D) / D)
        gain, v = max(gain, (size(u) / size(v)).max()), u / size(u)

    rand = np.random.default_rng(0).normal(size=(D, 2 * D)).view(complex)
    X = real(np.array([s @ flip(s) for v in starts for s in (v, rand)[:n]]))
    goal, most = tol / 100, min(100, D * D - 1)
    for _ in range(8):
        X = X / tr(X)
        Y, err = period(X)
        r = step(Y - X)
        b = size(r)
        if low is not None:
            off = ((far(r) + gain * err) / low).max()
            apart = far(X[::n] - X[n - 1 :: n]).max()
            if max(off, apart) <= tol / 2:
                return [[chk.rho(back(x), 0.1)] for x in X[::n]], off, (np.min(low), gain, fine, least)
        Q, h, on = [r / np.where(b > 0, b, 1)], np.zeros((N, most + 1, most)), b > 0
        for j in range(most):
            z = Q[j] - period(Q[j])[0]
            a = step(z)
            full = size(a)
            for i, q in 2 * list(enumerate(Q)):
                c = (q * a).sum((1, 2))
                h[:, i, j] += c
                a = a - c[:, None, None] * q
            on = on & (size(a) > 1e-12 * full)
            h[:, j + 1, j] = (on * size(a)).ravel()
            m, e = h[:, : j + 2, : j + 1], b[:, 0] * np.eye(j + 2)[0]
            s = np.linalg.svd(m, compute_uv=False)
            low = np.where(s > 1e-12 * s[:, :1], s, np.inf).min(1).clip(0, 1)
            y = (np.linalg.pinv(m, 1e-12) @ e[..., None])[..., 0]
            left = D**0.5 * np.linalg.norm((m @ y[..., None])[..., 0] - e, axis=1) / low
            on = on & (left > goal)[:, None, None]  # an answer that is there waits for the others
            if not on.any():
                break
            Q.append(on * a / np.where(on, size(a), 1))
        X = X + sum(c[:, None, None] * q for c, q in zip(y.T, Q))
        goal = max(goal / 100, 1e-12)
        if (gain * err / low).max() > tol / 10:  # so much could the errors of the runs themselves come to
            fine = max(fine / 100, least)
    raise PhysicsError(KEEPS)
