"""Light that comes out: correlations, spectra, counted clicks, single photons. docs/contract.md section 8."""

from copy import copy
from functools import partial
from itertools import permutations
from math import comb, prod
from numbers import Integral

import numpy as np

from types import SimpleNamespace

from . import _core, bath
from . import check as chk
from ._abi import C, F, pack, unpack
from .check import PhysicsError
from .fn import Fn, Sweep, _row, at, fn, gauss, sweeps
from .low import Z, mat, prog
from .op import Noise, Op, Part, Term, _fit
from .op import _op as op_
from .op import _expm, op
from .parts import fermion, qubit
from .result import Result, key
from .run import NOISE, _flat, _fns, _op, _times, fits, run, steady
from .state import State, _unit
from .units import Qty, split

__all__ = ["corr", "g1", "g2", "spectrum", "counts", "scatter"]
TOL = 1e-6  # what the core is asked for where the light is bright
LEAST = 1e-13  # and the least it is ever asked for: below this is rounding
SLOW = 1e-4  # what runs with a bath that remembers are asked for, as bath.run is
MOVES = (
    "H or noise changes with time, so there is no steady state to begin from. Give a start, the state at time 0. In corr,"
    " wait is how long to run before the operators act."
)


def __dir__():  # tab completion lists the names, not the tools behind them
    return __all__


def corr(H, t, o, left=None, right=None, noise=None, start=None, wait=None, env=None):
    """The mean of left(0) o(t) right(0): what o shows a time t after right and left acted. An array over t.

    H, noise: as in q.run. t: the delay, 0 or more: an end time (101 points from 0) or a list.
    o, left, right: operators. One left out is 1. corr(H, t, c.a.dag, right=c.a) is <a.dag(t) a(0)>.
    start: the state at time 0. Without it, the steady state.
    wait: how long to run from start before right and left act. A list gives one row per wait: (wait, t).
    env: a bath that remembers, or a list, as in bath.run. The steady state is then that of bath.steady, with its memory.
    Swept axes come first.
    """
    x = _corr(H, t, o, left, right, noise, start, wait, None, env)
    return _with(x if np.ndim(split(0 if wait is None else wait)[0]) else x[..., 0, :], _units(o, left, right))


def g1(H, t, a, noise=None, start=None, env=None):
    """<a.dag(t) a(0)> over the brightness, sqrt(n(0) n(t)) with n = a.dag a. It is 1 at t = 0 and fades as the light
    loses its phase. H, t, noise, start and env as in corr."""
    a, n, ts, k, dim, start = _bright(H, t, a, noise, start, env)
    G = _corr(H, ts, a.dag, None, a, noise, start, None, dim, env)[..., 0, :]
    with np.errstate(invalid="ignore"):
        return (G / np.sqrt(n[..., :1] * n))[..., -k:]


def g2(H, t, a, noise=None, start=None, env=None):
    """<a.dag(0) a.dag(t) a(t) a(0)> over n(0) n(t), with n = a.dag a: how likely a second photon is a time t after the
    first. 1 for a laser, 2 at t = 0 for heat, 0 at t = 0 for one atom. H, t, noise, start and env as in corr. In a
    sweep, a value with less than 1e-9 photons to divide by (1e-6 at rest with env) gives nan, also in g1."""
    a, n, ts, k, dim, start = _bright(H, t, a, noise, start, env)
    G = _corr(H, ts, a.dag * a, a.dag, a, noise, start, None, dim, env)[..., 0, :]
    return (G / (n[..., :1] * n))[..., -k:]


def spectrum(H, w, a, noise=None, b=None, env=None):
    """The light of a by frequency, in the steady state: the Fourier transform of <b(t) a(0)>. b is a.dag if left out.

    H, noise: as in q.steady. w: a frequency or a list, in the frame of H: the light of H = w0 * c.n peaks at w0.
    The flat part of <b(t) a(0)>, <b> <a>, is not in it: it is a spike at w = 0 of area 2 pi <b> <a>. The rest has the
    area 2 pi (<b a> - <b> <a>). It is real for b = a.dag, else complex. Swept axes come first, w last.
    env: a bath that remembers, as in corr. The light is then followed in time until it has lost its phase.
    """
    cs = _baths(H, env, noise)
    H, jumps = _still(H, noise, "spectrum", cs)
    a, b = _lens(a, "a"), a.dag if b is None else _lens(b, "b")
    mirror = key(b) == key(a.dag)
    axes, hot, out = sweeps(*_fns(H, *jumps, *(c.op for c in cs), a, b)), _hot(H, jumps), []
    ws, ss = _freqs(w, hot), None if cs else _settled(H, jumps, axes, [[a] * 4])
    for i in range(_len(axes)):
        if cs:
            h, own, ls, (x, y) = _entry(H, cs, jumps, (a, b), axes, i)
            half = lambda x, y: _sure(partial(_fade, h, ls, x, y, ws, hot), own)  # noqa: E731
        else:
            J = Sweep([0])
            h, x, y, *ls = (_each(o, axes, [i], J) for o in (H, a, b, *jumps))

            def half(x, y):  # the integral of exp(-i w t) (<y(t) x(0)> - <y> <x>) over t > 0
                def source(s):
                    s, v = _on(x, s)
                    return s, v[0] @ s._b[0].conj().T

                return _solve(h, ls, ss[i], source, [y], ws)[1][:, 0]

        z = half(x, y)
        out.append(2 * z.real if mirror else z + half(y.dag, x.dag).conj())
    out = np.reshape(out, [len(x.vals) for x in axes] + [len(ws)])
    return _with(out if np.ndim(split(w)[0]) else out[..., 0], np.add(_units(a, b), (hot, 0)))


def counts(H, noise, seen, w=None, skew=False):
    """(rate, spread): clicks per time in the steady state, and how fast the variance of their number grows.

    noise: all of it, as in q.steady. seen: the piece that clicks, as A.loss(1). It must be in noise too.
    spread / rate is 1 for clicks at random times, below 1 for even ones, above 1 for bunches.
    A list of pieces gives a list of rates and a table of spreads: each one's own on the diagonal, and between two, how
    fast their covariance grows. A sum of pieces, A.loss(1) + B.loss(1), counts as one.
    w: a frequency, or a list, which comes last. spread is then the noise of the clicks at w.
    skew: True adds a third number for each piece: how fast the third moment about the mean grows.
    """
    H, jumps = _still(H, noise, "counts")
    one = isinstance(seen, (Op, Noise))
    sets = [_find(x, jumps) for x in ([seen] if one else seen if isinstance(seen, (list, tuple)) else [None])]
    axes, hot, rows = sweeps(*_fns(H, *jumps)), _hot(H, jumps), []
    ws = np.zeros(1) if w is None else _freqs(w, hot)
    for i, s in enumerate(_settled(H, jumps, axes, [[jumps[k]] * 4 for g in sets for k in g])):
        J = Sweep([0])
        h, *ls = (_each(o, axes, [i], J) for o in (H, *jumps))
        ns = [L.dag * L for L in ls]
        each, track = [_sum(s._mean(n)) for n in ns], [sum((ns[k] for k in g), op_(0)) for g in sets]
        rate = np.array([sum(each[k] for k in g) for g in sets])
        table = np.array([[[sum(each[k] for k in g if k in f)] * len(ws) for f in sets] for g in sets], complex)
        third = []
        for j, g in enumerate(sets):

            def click(s, x):  # the sum of L x L† over the set: L on the columns, then on those of the mirror
                go = lambda L, x: s._apply(L, x[None])[1][0].conj().T  # noqa: E731
                return sum((go(ls[k], go(ls[k], x)) for k in g), 0 * x)

            first = lambda s: (s, click(s, _rho(s)))  # noqa: E731
            s1, m, x = _solve(h, ls, s, first, track, ws)
            table[:, j] += m.T
            table[j] += m.T.conj()
            if skew:  # the growth rate of <exp(k N)>, order by order in k: rate k + spread k^2 / 2 + skew k^3 / 6
                s1, m, x = _solve(h, ls, s1, first, track, np.zeros(1)) if w is not None else (s1, m, x)
                c, y = m[0, j].real, click(s1, x + _rho(s1) / 2) - rate[j] * x
                m = _solve(h, ls, s1, lambda s: (s, _fit(y, s1.dims, s.dims)), track, np.zeros(1))[1]
                third.append(6 * m[0, j].real + 3 * c + rate[j])
        table = table if np.ndim(split(0 if w is None else w)[0]) else table[..., 0]
        row = [rate, table if np.any(ws) and not one else table.real] + [np.array(third)] * bool(skew)
        rows.append([x[(0,) * (2 if k == 1 else 1)] for k, x in enumerate(row)] if one else row)
    shape = [len(x.vals) for x in axes]
    return tuple(_with(np.reshape(x, shape + list(np.shape(x[0])))[()], (-hot, 0)) for x in zip(*rows))


def scatter(H, t, start, out, noise=None, n=1):
    """What n photons leave behind: the amplitude that they go at given times, and no others go.

    H, t, start, noise: as in q.run. out: the way out, as c.loss(1), or a list of ways.
    n: how many photons go. The answer has one axis of times for each, so (t, t) for two, whichever goes first. With a
    list of ways it has two axes for each: (way, t, way, t).
    With noise=None it is an amplitude, and needs every part to end in ket(0) at the last time: it is refused where
    more than 0.001 is left. abs(f)**2 is a chance per time, or per time^2 for two. Its sum over the times is the chance
    that n photons go: halve it for two, and divide by 6 for three, as it counts every order.
    With noise=[], any noise, or a mixed start you get that chance per time itself, wherever the parts end.
    noise is all the other noise: out is a loss already.
    """
    H, others = _op(H), _flat(noise, NOISE)
    one = isinstance(out, (Op, Noise))
    ways = [_flat(x, "out is a piece of noise such as c.loss(1), or a list of them") for x in ([out] if one else out)]
    if not ways or any(len(x) != 1 for x in ways):
        raise PhysicsError("Each way out is one piece that takes a photon away, as c.loss(1), with no thermal part.")
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 0:
        raise PhysicsError(f"n is how many photons go, a whole number, as 1. You gave {n!r}.")
    ways, ts, u = [x[0] for x in ways], _times(t), split(t)[1]
    for L in ways:
        if key(L) in map(key, others):
            raise PhysicsError(
                f"{L} is in out and in noise, so it would take every photon away twice. Leave it out of noise. If there is"
                " a second loss just like it, split that one in noise, as [c.loss(0.5), c.loss(0.5)]."
            )
    if sweeps(*_fns(H, *ways, *others)) or getattr(start, "axis", None) or getattr(start, "_axes", None):
        raise PhysicsError("scatter follows one run, so it takes no lists. Loop over the values instead.")
    s = _first(start, H, ways + others)
    r = run(H, t, start=s, noise=ways + others, tol=TOL, method="exact")  # every check of the input, and the sizes
    parts = s.parts
    dims = [max(d, *(x.dims[r.parts.index(p)] for x in r._v[0])) for p, d in zip(parts, s.dims)]
    D, pure, many = prod(dims), s.v.shape[-1] == 1 and noise is None, len(ways) * len(ts)
    if not fits(2 * many**n + D * comb(many + n, n - 1 if n else 0)):
        raise PhysicsError(f"{n} photons at {len(ts):,} times are too many to hold. Give fewer times.")
    left = 1 - (abs(r.last.v[0]) ** 2).sum()
    if pure and left > 1e-3:
        raise PhysicsError(
            f"With noise=None scatter gives an amplitude, which is for parts that all end in ket(0), and here the chance is"
            f" {left:.2g} that something is left at the last time. Give later times, or noise=[] for the chance that the"
            " photons go, wherever the parts end."
        )

    # all on one part of D levels, so that a product of operators is the product of their matrices, also at the top
    X = Part(None, D, "qudit")
    flat = lambda o: sum((op(mat(Op([Term(fn(1), x.f)]), parts, dims), X) * x.c for x in o.terms), op_(0))  # noqa: E731
    h, *ls = map(flat, [H, *ways, *others])
    ls, ns = ls[: len(ways)], ls[len(ways) :]
    drain = sum((L.dag * L for L in ls), op_(0))  # while no photon goes, the chance of that falls

    def free(h, t, v, noise):
        """Each of v, (N, D, r), over the times t with H = h: without noise as the columns of one state."""
        size = np.sqrt((abs(v) ** 2).sum((1, 2), keepdims=True))
        size = np.full_like(size, np.linalg.norm(size)) if pure else size
        v = v / np.where(size > 0, size, 1)
        v[size[:, 0, 0] == 0, 0, 0] = 1  # it goes out times 0
        x = State([X], [D], v[..., 0].T) if pure else State([X], [D], v, Sweep(np.arange(len(v))))
        r = run(h, _with(t, u), start=x, noise=noise, tol=1e-9, method="exact", check=False)
        if not (np.max(r.err) <= 1e-7 and r._kept):
            raise PhysicsError("These times are too far apart, or too many, to follow the photons well. Change them.")
        return r, size

    # what the last time asks of a state, taken back to each time before: tr(E rho), with E run backwards as a state
    v = (np.eye(1, D) if pure else np.eye(D)).reshape(1, -1, D).swapaxes(1, 2) + 0j
    back = -h - 0.5j * (drain + sum((N.dag * N - N * N.dag for N in ns), op_(0)))
    r, size = free(_mirror(back), -ts[::-1], v, [_mirror(N.dag) for N in ns])
    ends = [x.v.conj().T * size[0] for x in r._v[0][::-1]]

    # a history is its state, and when each photon went: way * len(ts) + time
    old, ids = [s._to(parts, dims)], [np.zeros((1, 0), int)]
    for m in range(1, n):
        old, ids = [*old, old[0][:0]], [*ids, np.zeros((0, m), int)]
    f = np.zeros([many] * n, complex if pure else float)
    for j, now in enumerate(ts):
        if j and n:  # ponytail: one short run per time step
            r, size = free(h - 0.5j * drain, ts[j - 1 : j + 1], np.concatenate(old), ns)
            v = (r.last.v.T[..., None] if pure else r.last.v) * size
            old = np.split(v, np.cumsum([len(x) for x in ids])[:-1])
        for m in range(n):
            for k, L in enumerate(ls):
                new, at_ = mat(L, [X], [D], now) @ old[m], np.c_[ids[m], np.full(len(ids[m]), k * len(ts) + j)]
                if m < n - 1:
                    old[m + 1], ids[m + 1] = np.concatenate([old[m + 1], new]), np.concatenate([ids[m + 1], at_])
                    continue
                y = ends[j] @ new
                for p in permutations(range(n)):
                    f[tuple(at_[:, p].T)] = y[:, 0, 0] if pure else (abs(y) ** 2).sum((1, 2))
    if n:
        f = f.reshape(([len(ts)] if one else [len(ways), len(ts)]) * n)
    else:
        y = ends[0] @ old[0][0]
        f = y[0, 0] if pure else (abs(y) ** 2).sum()
    return _with(f, (-n / 2 if pure else -n, 0) if any(u) else (0, 0))


def _with(x, dim):
    return Qty(x, tuple(dim)) if any(dim) else x


def _units(*ops):
    """The unit of a product of these."""
    return np.sum([_unit(o) or (0, 0) for o in ops if isinstance(o, Op)], 0)


def _hot(H, jumps):
    return any(any(c.dim or ()) for c in _fns(H, *jumps))


def _len(axes):
    return prod(len(x.vals) for x in axes)


def _sum(x):
    return float(np.sum(np.real(x)))


def _big(o):
    """The largest number in o: what 'dim' is judged against."""
    return max([abs(at(x.c, 0.0, sweeps(x.c))).max() for x in o.terms] + [1e-300])


def _lens(o, name):
    if o is None and name in ("left", "right"):
        return op_(1)
    if not isinstance(o, Op):
        raise PhysicsError(f"{name} is an operator, such as c.a. You gave {o!r}.")
    return o


def _freqs(w, hot):
    v, d = split(w)
    v = np.asarray(v)
    if v.dtype.kind not in "iuf" or v.ndim > 1 or not v.size or not np.isfinite(v).all():
        raise PhysicsError(f"w is a frequency, as 1.5, or a list of them. You gave {w!r}.")
    if tuple(d) != (-hot, 0) and (any(d) or v.any()):
        raise PhysicsError(
            f"w has {'a' if any(d) else 'no'} unit, but the numbers in H and noise have {'one' if hot else 'none'}."
            " Give w as a rate, such as 5 * q.GHz, exactly when they have one."
        )
    return np.atleast_1d(v).astype(float)


def _list(x):
    """A number, or None for 0, as a list of one."""
    v, d = split(0.0 if x is None else x)
    return _with(np.atleast_1d(v), d)


def _delays(t, name="t"):
    ts = _times(t)
    if ts[0] < 0:
        raise PhysicsError(f"{name} is a delay, 0 or more. You gave {ts[0]:g}. For o before the others, swap them.")
    return ts, split(t)[1]


def _baths(H, env, noise):
    """env as a list of couplings, checked."""
    return bath._ready(H, env, noise, "heom", None, SLOW)[1]


def _entry(H, cs, jumps, ops, axes, i):
    """H, the baths, the noise and ops at entry i of the sweeps."""
    pin, own = lambda o: bath._pin(o, axes, i), [copy(c) for c in cs]
    for c in own:
        c.op = pin(c.op)
    return pin(H), own, [pin(L) for L in jumps], [pin(o) for o in ops]


def _kept(s):
    """What the baths of a run remember at its last state s, if it had any."""
    return bath.KEPT.get(s, (None, None))[1]


def _result(s):
    """The state s as a result that bath.run goes on from, with what its baths remember."""
    none = np.zeros((1, 1, 0))
    return Result(np.zeros(1), s.parts, [[s]], none, none, [], [], np.zeros(1), "cpu", "heom", True)


def _beside(s, left, right, o):
    """right X left as one state, for X the state s and each thing its baths remember of it. A still part g is joined, up
    beside right and down beside left.dag, so that the mean of o g.a, times the number that comes last, is
    tr(o right X left). Gives what bath.run starts from, the operator to follow and that number, or None for 0.
    """
    mem, s = _kept(s), _on(left.dag, _on(right, s, SLOW / 10)[0], SLOW / 10)[0]
    a, b = (np.sqrt(max(_sum(s._mean(x.dag * x)), 0)) for x in (right, left.dag))
    if not a * b:
        return None
    parts, dims = list(s.parts), list(s.dims)
    R, L = (mat(x, parts, dims) / y for x, y in ((right, a), (left.dag, b)))
    if key(left.dag) == key(right):
        m, size = R, a * a
    else:  # ponytail: twice the levels. A core run of the matrix right X left itself would be about 4 times as quick
        g = fermion() if _odd(left) != _odd(right) else qubit()
        lift = mat(g.a.dag, [*parts, g], [*dims, 2])[:, ::2]
        parts, dims, o, size = [*parts, g], [*dims, 2], o * g.a, 2 * a * b
        m = (lift @ R + np.kron(L, [[1], [0]])) / np.sqrt(2)
    new = State(parts, dims, m @ s._b[0])
    if not mem:
        return new, o, size
    if _odd(left):  # it passes the fermions in the baths too: a sign for each matrix that is odd in those
        level = np.indices(s.dims).reshape(len(s.dims), -1)[[p.kind == "fermion" for p in s.parts]].sum(0)
        m = m * (-1.0) ** level
    x = {k: m @ bath._pad(y, mem.dims, s.dims) @ m.conj().T for k, y in mem.x.items()}
    bath.KEPT[new] = [[], SimpleNamespace(**{**vars(mem), "parts": parts, "dims": dims, "x": x})]
    return _result(new), o, size


def _sure(f, cs):
    """f(cs)[0] with more and more exponentials in the baths, until they move it by no more than f(cs)[1]. bath.run sees to
    that by itself, but goes on from a run with those that one took, and a system at rest may have asked for few."""
    fits_, old = [[c.env._as(m) for m in c.env._fits if m.miss <= bath.MOST] or [c.env] for c in cs], None
    for k in range(max(map(len, fits_))):
        own = [copy(c) for c in cs]
        for c, e in zip(own, fits_):
            c.env = e[min(k, len(e) - 1)]
        new, most = f(own)
        off = 0 if old is None else abs(new - old).max()
        if k and off <= most:
            break
        old = new
    if off > 3 * most:  # each step is off by about a third of the one before
        raise PhysicsError(
            f"The answer still moves by {off:.1e} with the most exponentials there are for these baths. Use a fit of your"
            " own, as env.fit(6).on(o)."
        )
    return new


def _after(H, jumps, ops, start, ts, late, u, dim, cs):
    """corr's numbers with baths that remember, (wait, t), at one entry of the sweeps, and how far they may be off."""
    (o, left, right), most = ops, 0

    def make(tol, _):
        """The state that right and left act on, for each wait."""
        if start is None:
            return [bath.steady(H, cs, jumps, tol=tol)] * len(late)
        s, now, out = start, 0.0, []
        for w in late:
            if w > now:
                s = bath.run(H, _with(np.array([now, w]), u), _result(s) if _kept(s) else s, cs, jumps, tol=tol).last
            out, now = [*out, s], w
        return out

    share = lambda ss, x: max(_sum(s._mean(x.dag * x)) for s in ss) / _big(x) ** 2  # noqa: E731
    bright = lambda ss: dim or max(share(ss, o) * np.sqrt(share(ss, right) * share(ss, left.dag)), 1e-2)  # noqa: E731
    states = _clear(make, bright, dim is None, SLOW)
    grid, out, tol = np.union1d(0, ts), np.zeros((len(late), len(ts)), complex), SLOW * (dim or 1)
    moves = any(chk._live(c) for c in _fns(H, *jumps, *(c.op for c in cs)))
    for k, (s, w) in enumerate(zip(states, late)):
        if k and not moves and s is states[0]:
            out[k] = out[0]
            continue
        go, when = _beside(s, left, right, o), _with(grid + moves * w, u)
        if go:
            x, y, size = go
            r = _tight(lambda tol, _: bath.run(H, when, x, cs, jumps, tol=tol), tol, max(tol, 1e-2 * (dim or 0)), 0)
            out[k], most = size * split(r.mean(y))[0][-len(ts) :], max(most, size * _big(o) * tol)
    return out, most


def _fade(H, jumps, x, y, ws, hot, cs):
    """The integral of exp(-i w t) (<y(t) x(0)> - <y> <x>) over t > 0, with baths that remember, and how far it may be off:
    a run in stretches of 6 radians of the fastest there is, until nothing is left of it, and Gauss's 16 points in each.
    """
    bright = lambda s: _sum(s._mean(x.dag * x)) / _big(x.dag * x)  # noqa: E731
    s = _clear(lambda tol, _: bath.steady(H, cs, jumps, tol=tol), bright, top=SLOW)
    go, mem, dim = _beside(s, op_(1), x, y), _kept(s), max(bright(s), 1e-4)
    if not go:
        return 0 * ws, 0
    r, o, size = go
    norm = lambda o: np.linalg.norm(mat(o, s.parts, s.dims), 2)  # noqa: E731
    e = np.linalg.eigvalsh(mat(H, s.parts, s.dims))
    fast = e[-1] - e[0] + abs(ws).max() + sum(norm(L) ** 2 for L in jumps)
    for c, m in zip(cs, mem.fits):
        fast += 2 * norm(c.op) * np.sqrt(abs(np.r_[m.c, m.d]).sum()) + 2 * m.flat * norm(c.op) ** 2
    flat, (p, weight) = s._mean(y) * s._mean(x), bath.GL
    step, out, top, tol = 6 / fast, 0, 0, SLOW * dim
    edge = step * np.r_[0, 2.0 ** np.arange(-8, 0), 1:17]
    while True:
        half = np.diff(edge)[:, None] / 2
        t, d = (edge[:-1, None] + half * (1 + p)).ravel(), (half * weight).ravel()
        when = _with(np.r_[edge[0], t, edge[-1]], (hot, 0))
        r = _tight(lambda tol, _: bath.run(H, when, r, cs, jumps, tol=tol), tol, max(tol, 1e-2 * dim), 0)
        f = size * split(r.mean(o))[0][1:-1] - flat
        out, top = out + np.exp(-1j * np.outer(ws, t)) @ (d * f), max(top, abs(f).max())
        if abs(f[-len(f) // 4 :]).max() <= 10 * SLOW * top:
            return out, 10 * SLOW * max(abs(out).max(), size * _big(y) * dim / fast)
        if len(t) > 2**15:
            raise PhysicsError(
                "This light still has its phase after a very long time, so its line is too thin for a run with a bath. Add"
                " noise to it, or look at optics.corr."
            )
        edge = edge[-1] + step * np.arange(round(edge[-1] / step) + 1)  # as long again


def _still(H, noise, who, cs=()):
    H, jumps = _op(H), _flat(noise, NOISE)
    if any(chk._live(c) for c in _fns(H, *jumps, *(c.op for c in cs))):
        raise PhysicsError(
            f"{who} looks at the steady state, and there is none while H or noise changes with time. Use numbers that"
            " stay fixed, or optics.corr with a start."
        )
    return H, jumps


def _find(piece, jumps):
    """Where in noise the operators of a piece are."""
    out = []
    for L in _flat(piece, "seen is a piece of noise such as A.loss(1), or a list of them"):
        hit = [k for k, x in enumerate(jumps) if k not in out and key(x) == key(L)]
        if not hit:
            raise PhysicsError(f"{L} is in seen but not in noise. Give counts all the noise, and seen a part of it.")
        out.append(hit[0])
    if not out:
        raise PhysicsError("seen is empty. Give the piece of noise that clicks, such as A.loss(1).")
    return out


def _swap(o, leaf):
    """o with leaf(f) in place of each f in its numbers, where that is not None."""

    def go(f):
        g = leaf(f)
        if g is None:
            g = copy(f)
            g.args = tuple(go(x) if isinstance(x, Fn) else x for x in f.args)
            if hasattr(f, "bell"):
                g.bell = tuple(map(go, f.bell))
        return g

    new = Op(Term(go(x.c), x.f) for x in o.terms)
    if hasattr(o, "rate"):
        new.rate = go(o.rate)
    return new


def _each(o, axes, pick, J):
    """o with every swept list in it read at the entries pick of the sweep, as one list on axis J."""
    row = lambda f: _with(_row(f, axes)[pick], f.dim)  # noqa: E731
    return _swap(o, lambda f: Sweep(row(f), f.name or "a list", J) if f.op == "sweep" else None)


def _mirror(o):
    """o as a function of -t. The points of a curve and the middle of a gauss move along, as no step of the core may
    cross them."""

    def leaf(f):
        if hasattr(f, "bell"):
            return gauss(-f.bell[0], f.bell[1])
        if f.op == "t":
            return -f
        if f.op == "data":
            g, (t, x, c) = copy(f), f.args
            h, (c0, c1, c2, c3) = np.diff(x), c.T  # each piece from its other end: c(h - u)
            c = [c0 + h * (c1 + h * (c2 + h * c3)), -c1 - h * (2 * c2 + 3 * h * c3), c2 + 3 * h * c3, -c3]
            g.args = t, -x[::-1], np.transpose(c)[::-1]
            return g

    return _swap(o, leaf)


def _turned(jumps, parts):
    """The jumps as they act on rho with an operator beside it. A jump that takes a fermion away passes that operator,
    and the sign this costs is the parity of all fermions, which a plain state does not feel."""
    z, out = tuple(Z._replace(parts=(p,)) for p in parts if p.kind == "fermion"), []
    for L in jumps:
        if z and _odd(L):
            new = Op(Term(x.c, x.f + z) for x in L.terms)
            new.rate = getattr(L, "rate", fn(0))
            L = new
        out.append(L)
    return out


def _odd(o):
    """Does o change the number of fermions by an odd amount?"""
    out = set()
    for x in o.terms:
        n = 0
        for g in x.f:
            d = [p.dim or 2 for p in g.parts]
            level = np.indices(d).reshape(len(d), -1)[[p.kind == "fermion" for p in g.parts]].sum(0)
            m = abs(np.asarray(g.mat(d)))
            i, j = np.nonzero(m > 1e-12 * m.max())
            n += ((level[i] - level[j]) % 2).max(initial=0)
        out.add(n % 2)
    if len(out) > 1:
        raise PhysicsError(f"{o} takes an odd and an even number of fermions at once. Split it in two.")
    return out == {1}


def _first(start, H, jumps):
    """The state at time 0, with every part in it: one left out begins in ket(0), as in q.run."""
    s = start.last if isinstance(start, Result) else start
    if not isinstance(s, State):
        raise PhysicsError(
            f"start is a state, as c.ket(1), or an earlier result with one sweep at most. You gave {s!r}."
        )
    ps = [p for o in jumps for p in o.parts]
    chk.known(ps, H, s, ps)
    for p in [*H.parts, *ps]:
        s = s if p in s.parts else s * p.ket(0)
    return s


def _tight(f, tol, most, cut):
    """f(tol, True), or with a looser tol, up to most, where rounding allows no better. A mode with a size you set must
    hold the state to cut, and is then solved to tol at that size, with f(tol, False)."""
    check = True
    while True:
        try:
            return f(tol, check)
        except PhysicsError as e:
            if check and "goes past them" in str(e) and tol < cut:
                f(cut, True)
                check = False
            elif 10 * tol <= 1.01 * most and ("more than tol" in str(e) or "did not settle" in str(e)):
                tol *= 10
            else:
                raise


def _clear(make, dim, loose=False, top=TOL):
    """make(tol, check), with tol far enough under how dim the light is: dim(answer), 1 for bright, and top there. loose:
    an error of 1e-4 will do where no better can be had."""
    tol, most, cut = top, 1e-4, 1e-4
    while True:
        s = _tight(make, tol, most, cut)
        q = min(1, dim(s))
        if tol <= max(LEAST, top * q) * 1.01:
            return s
        tol = max(LEAST, top * q)
        if not loose:  # a chance p that is cut off moves the state by sqrt(p)
            most, cut = max(tol, 1e-2 * q), min(1e-4, 1e-2 * q**0.5)


def _steady(H, jumps, tol, more=""):
    """The steady states, as a list."""
    try:
        s = steady(H, jumps, tol)
    except PhysicsError as e:
        no = any(x in str(e) for x in ("nothing settles", "for ever", "keep growing"))
        raise PhysicsError(str(e) + more * no) from None
    return s if isinstance(s, list) else [s]


class _Rest(list):
    """The steady state for each swept value."""


def _settled(H, jumps, axes, groups, more="", loose=False):
    """The steady state for each swept value, as a _Rest. groups: lists of operators, the roots of what will be asked of
    it: their sizes say how dim that is. loose: a size you set may then cut off 1e-4 all the same."""
    if any(chk._live(c) for c in _fns(H, *jumps)):
        raise PhysicsError(MOVES)
    B, out = _len(axes), []
    every, J = np.arange(B), Sweep(np.arange(B))
    h, *ls = (_each(x, axes, every, J) for x in (H, *jumps))
    ss = _steady(h, ls, 1e-4, more)  # _polish does the rest
    for b, s in enumerate(ss):
        pick, J = ([b], Sweep([0])) if len(ss) == B else (every, J)
        h, *ls = (_each(x, axes, [b], Sweep([0])) for x in (H, *jumps))
        size = lambda x: np.min(np.real(s._mean(x.dag * x))).clip(0) ** 0.5 / _big(x)  # noqa: E731
        q = min(prod(size(_each(x, axes, pick, J)) for x in g) for g in groups)
        cut = 1e-4 if loose else 1e-2 * max(q, LEAST) ** 0.5  # a chance p that is cut off moves the state by sqrt(p)
        if cut < 1e-4 and any(p.dim and p.kind == "mode" for p in s.parts):
            steady(h, ls, cut)  # refuses a size you set that is too small for light this dim
        out.append(_polish(h, ls, s, max(q, LEAST)))
    return _Rest(out * (B // len(out)))


def _polish(H, jumps, s, q):
    """The steady state s with every digit right, also those of levels that are hardly ever reached: dim light hangs on
    them. q: how dim what will be asked is. A mode that sizes itself grows until its top level doesn't count."""
    parts, dims, rho = s.parts, s.dims, _rho(s)
    while True:
        if prod(dims) > 2048:  # ponytail: too big to work on as a full matrix, so the core's own tol must do
            return _steady(H, jumps, max(LEAST, TOL * min(1, q)))[0]
        h, *ls = (_mat(x, parts, dims) for x in (H, *jumps))
        m = (-1j * h - sum(L.conj().T @ L for L in ls) / 2) @ rho
        m = m + m.conj().T + sum(L @ rho @ L.conj().T for L in ls)  # what still moves: the rest must make up for it
        m = m - np.trace(m) * rho
        d = np.maximum(np.diag(rho).real, 1e-28) ** 0.5  # each level on its own scale: rounding is small beside it
        small, size, rough = _sector(h, ls, rho), np.linalg.norm(m), 0
        if small:
            i, j, L = small
            s, k = d[i] * d[j], np.argmax((i == j) * d[i])
            L, b = L * s / s[:, None], -m[i, j] / s
            L[k], b[k] = (i == j) * s, 0  # one row says that the trace stays
            rho[i, j] += s * np.linalg.solve(L, b)
        elif size > 0:
            p = prog(H, jumps, [], parts, dims, dims, sweeps(*_fns(H, *jumps)))
            try:
                _, x, err = _ask(p, m / size, np.zeros(1), 0, True)
            except PhysicsError:  # too stiff for it
                return _steady(H, jumps, max(LEAST, TOL * min(1, q)))[0]
            x = size * unpack(x, C, rho.shape)
            rho, rough = rho + x, err * np.linalg.norm(x)
        rho = (rho + rho.conj().T) / (2 * np.trace(rho).real)
        pop = np.diag(rho).real.reshape(dims)
        wide = [
            2 * n if not p.dim and pop.take(-1, i).sum() * n * n > 1e-6 * q else n
            for i, (p, n) in enumerate(zip(parts, dims))
        ]
        if wide == dims and rough <= 1e-12:
            break
        rho, dims = _fit(rho, dims, wide), wide
    d = np.maximum(pop.ravel(), 1e-14) ** 0.5
    w, u = np.linalg.eigh(rho / np.outer(d, d))
    return State(parts, dims, d[:, None] * u[:, w > 1e-14] * w[w > 1e-14] ** 0.5)


def _mat(o, parts, dims):
    m = mat(o, parts, dims)
    return m[0] if m.ndim == 3 else m


def _sector(h, ls, X):
    """The master equation as one small matrix L, over the entries (i, j) that it reaches from those of X. None when they
    are too many for that to be quicker than the core: 300, or 4 for each level."""
    on, n, most = abs(X) > 1e-14 * abs(X).max(), 0, min(1100, max(300, 4 * len(X)))
    if on.sum() > most:
        return None
    G = -1j * h - sum(L.conj().T @ L for L in ls) / 2
    A, Js = np.float32((G != 0) | np.eye(len(G), dtype=bool)), [np.float32(L != 0) for L in ls]
    while n < on.sum() <= most:
        n, f = on.sum(), np.float32(on)
        on = A @ f + f @ A.T + sum(J @ f @ J.T for J in Js) > 0
    if on.sum() > most:
        return None
    i, j = np.nonzero(on)
    L = G[np.ix_(i, i)] * (j[:, None] == j) + (i[:, None] == i) * G.conj()[np.ix_(j, j)]
    return i, j, L + sum(x[np.ix_(i, i)] * x.conj()[np.ix_(j, j)] for x in ls)


def _inside(H, jumps, o, Xs, parts, dims, ts):
    """tr(o exp(L t) X) for each X and time, by one small matrix, or None where that would not be small."""
    dims, steps = list(dims), [f"{x:.9g}" for x in np.diff(ts, prepend=0)]
    while True:
        h, o_, *ls = (_mat(x, parts, dims) for x in (H, o, *jumps))
        small, todo = _sector(h, ls, abs(Xs).max(0)), set(steps) - {"0"}
        if not small or len(todo) * len(small[0]) ** 3 > 3e9:
            return None
        i, j, L = small
        made, x, seen = {k: _expm(L * float(k)).T for k in todo}, Xs[:, i, j], []
        for k in steps:
            x = x @ made[k] if k in made else x
            seen.append(x)
        seen = np.array(seen)
        tops = [(a == d - 1) | (b == d - 1) for a, b, d in zip(*(np.unravel_index(k, dims) for k in (i, j)), dims)]
        wide = [
            2 * d if not p.dim and (abs(seen[..., t]).sum(2) * d * d > 1e-7 * abs(seen).sum(2)).any() else d
            for p, d, t in zip(parts, dims, tops)
        ]
        if wide == dims:
            return (seen @ o_[j, i]).T
        Xs, dims = _fit(Xs, dims, wide), wide


def _stack(ss, axis):
    """States of the same parts as one state with a list."""
    parts, dims = ss[0].parts, [max(d) for d in zip(*(s.dims for s in ss))]
    r = max(s.v.shape[-1] for s in ss)
    vs = [np.pad(s._to(parts, dims)[0], [(0, 0), (0, r - s.v.shape[-1])]) for s in ss]
    return State(parts, dims, vs, axis)


def _wider(s):
    """s with twice the levels on each mode that sizes itself, or None when there is none, or no room for more."""
    dims = [d if p.dim else 2 * d for p, d in zip(s.parts, s.dims)]
    if dims == s.dims or max(dims) > 4096:
        return None
    return State(s.parts, dims, s._to(s.parts, dims), s.axis)


def _on(o, s, least=1e-10):
    """s on levels enough for o to lose no more than least, and o on it: (len, D, r), not rescaled."""
    n = s._mean(o.dag * o)  # exact at any size
    while True:
        v = s._apply(o)[1]
        lost = np.max(n - (abs(v) ** 2).sum((1, 2)))
        if lost <= least * np.max(n):
            return s, v
        s = _wider(s)
        if s is None:
            more = (
                "Give q.modes a larger most" if any(p.modes for p in o.parts) else "Set more with dim, or leave dim out"
            )
            raise PhysicsError(f"{o} takes this state past the levels you set. {more}.")


def _exact(H, t, start, noise, tol, check, track=None):
    """q.run by the exact method. check=False: at the sizes you set, whatever is cut off."""
    r = run(H, t, start=start, noise=noise, tol=tol, track=track, method="exact", check=check)
    if not np.max(r.err) <= tol:
        raise PhysicsError(f"The answer may be off by {np.max(r.err):.1e}, more than tol = {tol:g}.")
    return r


def _corr(H, t, o, left, right, noise, start, wait, dim=None, env=None):
    """corr's numbers, with no unit, as (swept..., wait, t). dim: for a ratio, how dim the light gets. start may be the
    steady states that _settled gave."""
    cs = _baths(H, env, noise)
    H, jumps, felt = _op(H), _flat(noise, NOISE), [c.op for c in cs]
    o, left, right = _lens(o, "o"), _lens(left, "left"), _lens(right, "right")
    (ts, u), (late, v) = _delays(t), _delays(_list(wait), "wait")
    if u != v and late.any() and ts.any():
        raise PhysicsError("t and wait need the same unit, as t = 50 * q.ns with wait = 10 * q.ns.")
    moves = any(chk._live(c) for c in _fns(H, *jumps, *felt))
    rest = start is None or isinstance(start, _Rest)
    s0 = None if rest else _first(start, H, jumps + felt)
    axes = sweeps(*_fns(H, *jumps, *felt, o, left, right), *([s0.axis] if s0 is not None and s0.axis else []))
    B, W, moved = _len(axes), len(late), late.any() and not rest
    if cs:
        if rest and moves:
            raise PhysicsError(MOVES)
        out = np.zeros((B, W, len(ts)), complex)
        for b in range(B):  # ponytail: one by one, also where only an operator is swept
            h, own, ls, ops = _entry(H, cs, jumps, (o, left, right), axes, b)
            s = s0
            if not rest:
                k = np.unravel_index(b, [len(a.vals) for a in axes])[axes.index(s0.axis)] if s0.axis else 0
                s = start._v[k][-1] if isinstance(start, Result) else None
                s = s if s is not None and _kept(s) else State(s0.parts, s0.dims, s0._b[k])
            go = partial(_after, h, ls, ops, s, ts, late, u, dim)
            out[b] = go(own)[0] if s is not None and _kept(s) else _sure(go, own)
        real = key(left.dag) == key(right) and np.all(abs(out.imag) <= 1e-12 * abs(out).max())
        return (out.real if real else out).reshape([len(a.vals) for a in axes] + [W, len(ts)])
    P, pick = Sweep(np.arange(B * W)), np.repeat(np.arange(B), W)

    def make(tol, check):
        """The states that right and left act on, one for each swept value and wait."""
        J, every = Sweep(np.arange(B)), np.arange(B)
        h, *ls = (_each(x, axes, every, J) for x in (H, *jumps))
        i = np.unravel_index(every, [len(a.vals) for a in axes])[axes.index(s0.axis)] if s0.axis else 0 * every
        s = State(s0.parts, s0.dims, s0._b[i], J)
        if not moved:
            rows = [[State(s.parts, s.dims, x)] * W for x in s.v]
        else:
            r = _exact(h, _with(np.union1d(0, late), u), s, ls, tol, check)
            if not r._kept:
                raise PhysicsError("The states at all these waits are too many to hold. Give fewer waits.")
            rows = [row[-W:] for row in r._v]
        return _stack([s for row in rows for s in row], P)

    R, L, O = (_each(x, axes, pick, P) for x in (right, left.dag, o))  # noqa: E741
    size = lambda s, x: np.broadcast_to(s._mean(x.dag * x), B * W).real.clip(0)  # noqa: E731
    share = lambda s, x: np.min((size(s, x) / _big(x) ** 2).reshape(B, W).max(1))  # noqa: E731
    if rest:
        more = " Or give a start, the state at time 0."
        ss = start or _settled(H, jumps, axes, [[o, o, right, left.dag]], more, loose=True)
        s = _stack([s for s in ss for _ in range(W)], P)
    else:
        s = _clear(make, lambda s: (dim or share(s, O)) * np.sqrt(share(s, R) * share(s, L)), dim is None)
    s = _on(L, _on(R, s)[0])[0]
    rv, lv, a, b = s._apply(R)[1], s._apply(L)[1], np.sqrt(size(s, R)), np.sqrt(size(s, L))

    # right rho left as real states: one where left is right.dag, else the sum over z of z/4 (R + z L) rho (R + z L)†
    # with both scaled to the same size, so that a dim one is not lost beside a bright one
    one = key(left.dag) == key(right)
    tol = max(LEAST, TOL * (dim or np.clip(share(s, O), 1e-4, 1)))
    vs, weight, who = [], [], []
    for z in [0] if one else [1, 1j, -1, -1j]:
        v = rv / np.where(a > 0, a, 1)[:, None, None] + z * lv / np.where(b > 0, b, 1)[:, None, None]
        c = (abs(v) ** 2).sum((1, 2))
        i = np.flatnonzero((a * b > 0) & (c > 1e-2 * tol))
        vs.append(v[i] / np.sqrt(c[i])[:, None, None])
        weight.append((1 if one else z / 4) * (c * a * b)[i])
        who.append(i)
    vs, weight, who = map(np.concatenate, (vs, weight, who))
    sized = any(p.dim and p.kind == "mode" for p in s.parts)
    out, grid = np.zeros((B * W, len(ts)), complex), np.union1d(0, ts)
    now = (lv.conj() * s._apply(O, rv)[1]).sum((1, 2))  # t = 0 needs no run
    small = not (moves or sized) and W * prod(s.dims) ** 2 <= 2**24 and ts.any()
    if small:  # what q.run would look at first
        chk.herm(H)
        chk.units(H, _with(ts, u), jumps)
        [chk.rate(L.rate, "a noise rate") for L in jumps if hasattr(L, "rate")]
        s._ok()
    for k in range(B if small else 0):
        h, x, *ls = (_each(x, axes, [k], Sweep([0])) for x in (H, o, *_turned(jumps, s.parts)))
        i = slice(k * W, k * W + W)
        X = rv[i] @ lv[i].conj().swapaxes(1, 2)
        size = np.maximum(abs(X).max((1, 2), keepdims=True), 1e-300)
        row = _inside(h, ls, x, X / size, s.parts, s.dims, ts)
        small = row is not None
        if not small:
            out[:] = 0
            break
        out[i] = row * size[:, 0]
    todo = [] if small or not ts.any() else range(W) if moves else [None]
    for k in todo:  # ponytail: one run per wait when H moves, as each begins at its own time
        i = np.arange(len(who)) if k is None else np.flatnonzero(who % W == k)
        if not len(i):
            continue
        when = _with(grid + (0 if k is None else late[k]), u)
        most, cut = (max(tol, 1e-2 * dim), min(1e-4, 1e-2 * dim**0.5)) if dim else (1e-4, 1e-4)

        def go(v, who, tol, check):
            E = Sweep(np.arange(len(who)))
            h, x, *ls = (_each(x, axes, pick[who], E) for x in (H, o, *_turned(jumps, s.parts)))
            return split(_exact(h, when, State(s.parts, s.dims, v, E), ls, tol, check, [x]).mean(x))[0]

        if sized:  # the sizes you set must hold what right and left make. The sums over z may lean on the top level
            for y, d in ((rv, a), (lv, b))[: 2 - one]:
                j = np.unique(who[i])
                go(y[j] / d[j, None, None], j, cut, True)
        m = _tight(lambda tol, _: go(vs[i], who[i], tol, not sized), tol, most, cut)
        np.add.at(out, who[i], weight[i, None] * m[:, -len(ts) :])
    out[:, ts == 0] = now[:, None]
    real = one and np.all(abs(out.imag) <= 1e-12 * abs(out).max())
    return (out.real if real else out).reshape([len(a.vals) for a in axes] + [W, len(ts)])


def _bright(H, t, a, noise, start, env=None):
    """For a ratio: a, its brightness at 0 and every time of t, those times, how many of them are t's, how dim it gets,
    which says how exact the rest must be, and the start. The brightness of a swept value that is too dim is nan."""
    a = _lens(a, "a")
    a = a * (1 / _big(a))
    ts, u = _delays(t)
    rest = start is None and env is None
    least = 1e-9 if rest or start is not None else 1e-6
    grid, dim = np.union1d(0, ts), least if rest else 1.0
    if rest:
        H, jumps = _op(H), _flat(noise, NOISE)
        more = " Or give a start, the state at time 0."
        start = _settled(H, jumps, sweeps(*_fns(H, *jumps, a)), [[a] * 4], more)
        n = _corr(H, [0.0], a.dag * a, None, None, noise, start, None)[..., 0, :].real * np.ones(len(grid))
    while True:
        if not isinstance(start, _Rest):
            n = _corr(H, _with(grid, u), a.dag * a, None, None, noise, start, None, dim, env)[..., 0, :].real
        low = n.min(-1)
        if dim <= max(least, 2 * low.min()):
            break
        dim = max(least, low.min() if low.min() > 1e-3 * dim else 1e-3 * dim)
    lit = low > least
    if not lit.any():
        raise PhysicsError(
            f"This light is too dim to divide by: the mean of a.dag * a falls to {max(low.max(), 0):.1g}, and below"
            f" {least:g} the ratio would be rounding noise. Drive harder or stop earlier. optics.corr gives the number"
            " undivided."
        )
    n = np.where(lit[..., None], n, np.nan)
    return a, n, _with(grid, u), len(ts), min(1, low[lit].min()), start


def _rho(s):
    return s._b[0] @ s._b[0].conj().T


def _ask(p, m, w, most, keep):
    """The core's solve of (i w - L) X = m: the mean of each of most operators, X, as bytes, if keep, and the error."""
    try:
        out = _core.solve(p, pack(m, C), pack(w, F), 1e-8, keep)
    except _core.Fail as e:
        raise PhysicsError(
            f"There is no answer at one of these frequencies: {e.args[0]}. Something here may never fade, so that its"
            " line has no width: add noise to it. Or the light is too hot for this."
        ) from None
    err = unpack(out["err"], F, (len(w),)).max()
    if not err <= 1e-4:
        raise PhysicsError(f"The answer may be off by {err:.1e} of its size. Please report a bug.")
    return unpack(out["mean"], C, (len(w), most)), out.get("x"), err


def _solve(H, jumps, s, source, track, ws):
    """X with (i w - L) X = M - tr(M) rho for each w, where s, M = source(s): s, the mean of each of track,
    (len w, len track), and X at the first w. s gets more levels where X reaches the top of a mode that sizes itself."""
    jumps = _turned(jumps, s.parts)
    while True:
        s, m = source(s)
        D, rho, whole = len(m), _rho(s), np.linalg.norm(m)
        flat = lambda m: m - np.trace(m) / np.trace(rho) * rho  # noqa: E731
        m = flat(m)
        size = np.linalg.norm(m)
        if size <= 1e-10 * whole:  # rounding: coherent light has nothing but its flat part, and its clicks are random
            return s, np.zeros((len(ws), len(track)), complex), 0 * m
        m = flat(m / size)  # again: what rounding left of the trace is not small beside a small m
        p = prog(H, jumps, track, s.parts, s.dims, s.dims, sweeps(*_fns(H, *jumps, *track)))
        few = ws if len(ws) < 4 else ws[[0, len(ws) // 2, -1]]  # X itself at no more than 3, to see its top
        mean, x, _ = _ask(p, m, few, len(track), True)
        x = unpack(x, C, (len(few), D, D))
        pop = (abs(x) ** 2).sum((0, 2)).reshape(s.dims) + (abs(x) ** 2).sum((0, 1)).reshape(s.dims)
        top = [pop.take(-1, i).sum() for i, q in enumerate(s.parts) if not q.dim]
        wide = _wider(s) if max(top, default=0) > 1e-8 * pop.sum() else None
        if wide is None:
            mean = mean if len(few) == len(ws) else _ask(p, m, ws, len(track), False)[0]
            return s, mean * size, x[0] * size
        s = wide
