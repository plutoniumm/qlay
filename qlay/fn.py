"""Numbers that change with time or are swept: a tree, its value, and its tape for the core (contract section 4)."""

import operator
from functools import partial
from numbers import Number

import numpy as np

from qlay._abi import pack
from qlay.check import PhysicsError
from qlay.units import Qty, _add, mix, si, split

CODE = {"+": 2, "*": 3, "/": 4, "**": 5, "sin": 6, "cos": 7, "exp": 8, "conj": 9}
DO = {"+": operator.add, "*": operator.mul, "/": operator.truediv, "**": operator.pow}
DO.update(sin=np.sin, cos=np.cos, exp=np.exp, conj=np.conj)
PLAIN = (None, (0, 0))
TIME = (
    "A number that changes in time is written with q.t, as q.cos(w*q.t), q.exp(-q.t/tau) or q.gauss(t0, s)."
    " Any other shape: q.data(times, f(times))."
)
_seen = {}  # id of a list or array -> (it, its sweep axis)


class Fn:
    """A tree: num t sweep data + * / ** sin cos exp conj. dim: powers of (second, kelvin), None when it holds t."""

    def __array_ufunc__(self, uf, method, *args, **kw):  # np.cos(w * t) and array * f come here
        f = NP.get(uf) if method == "__call__" and not kw else None
        if f is None and method == "__call__":
            raise PhysicsError(f"np.{uf.__name__} is not built in for a number that changes or is swept. {TIME}")
        return NotImplemented if f is None else f(*args)

    def __abs__(self):
        raise PhysicsError(f"abs is not built in for a number that changes or is swept. {TIME}")

    def __init__(self, op, args=(), dim=(0, 0)):
        self.op, self.args, self.dim = op, tuple(args), dim

    def __add__(self, o):
        return _two("+", self, o)

    def __radd__(self, o):
        return _two("+", o, self)

    def __sub__(self, o):
        return _two("+", self, _two("*", -1, o))

    def __rsub__(self, o):
        return _two("+", o, -self)

    def __neg__(self):
        return _two("*", -1, self)

    def __mul__(self, o):
        return _two("*", self, o)

    def __rmul__(self, o):
        return _two("*", o, self)

    def __truediv__(self, o):
        return _two("/", self, o)

    def __rtruediv__(self, o):
        return _two("/", o, self)

    def __pow__(self, o):
        return _two("**", self, o)

    def __rpow__(self, o):
        return _two("**", o, self)

    @property
    def real(self):
        return (self + conj(self)) / 2

    @property
    def imag(self):
        return (self - conj(self)) / 2j

    def __repr__(self):
        if self.op == "num":
            v = self.args[0]
            return repr(Qty(v if v.imag else v.real, self.dim))
        if self.op == "sweep":
            return self.name or repr(Qty(self.vals, self.dim))
        if self.op in ("t", "data"):
            return self.op
        if len(self.args) == 1:
            return f"{self.op}({self.args[0]})"
        return f"({self.args[0]} {self.op} {self.args[1]})"


class Sweep(Fn):
    """Values along one sweep axis. Sweeps on the same axis move together; different axes give every combination."""

    def __init__(self, vals, name=None, axis=None):
        v, dim = split(vals)
        super().__init__("sweep", (), dim)
        self.vals, self.name, self.axis, self.plain = np.asarray(v), name, axis or self, False
        if self.vals.ndim != 1 or not len(self.vals):
            raise PhysicsError(f"A sweep takes a flat list of values, you gave {vals!r}. Give a list like [0.1, 0.2].")

    def like(self, vals):
        """Other values on the same axis, such as the levels of a swept transmon."""
        s = Sweep(vals, self.name, self.axis)
        if len(s.vals) != len(self.vals):
            raise PhysicsError(
                f"{s} has {len(s.vals)} values, but its sweep {self} has {len(self.vals)}. Give one each."
            )
        return s


class Signal(Fn):
    """What a watched jump shows now, as a number in H. A watched run works it into H and the noise (watch.absorb)."""

    def __init__(self, jump, clicks):
        super().__init__("signal", (), None)
        self.jump, self.clicks = jump, clicks

    def __repr__(self):
        return "signal"


class Mean(Fn):
    """The mean of o, a product of operators, at this moment. A run works on its own copy, where now(t) is its value
    and rows are the rows of num that hold it for the core: -middle and 2 / length of a stretch of time, and then the
    real and imaginary parts of a polynomial in the time scaled to it, -1 to 1. With one term, it stands still."""

    now = num = None

    def __init__(self, o, terms=8, dim=(0, 0)):
        super().__init__("mean", (), dim)
        self.o, self.terms = o, terms

    def __repr__(self):
        return f"mean({self.o})"


NOW = "d.signal has a value only in H, in a run that watches d: q.run(H, t, detect=d)."
MEAN = (
    "q.mean(o) follows the state, so it has a value only inside q.run, in H or in a rate, with no detect= and no random"
    ' runs (method="jump"). Anywhere else, use a fixed number in its place.'
)
t = Fn("t", (), None)


def sweep(vals, name=None):
    """A list of values to try in one run, as q.sweep([1, 2, 3]). Use the same sweep twice to move two things together."""
    return Sweep(vals, name)


def fn(x):
    """A number, list, array, Qty or Fn as an Fn. A list or array becomes an unnamed sweep."""
    if isinstance(x, Fn):
        return x
    if callable(x) and not hasattr(x, "terms"):  # an Op is callable only to explain itself
        raise PhysicsError(f"A Python function is not called here. {TIME}")
    v, dim = split(x)
    kind = "f" if isinstance(v, Number) else np.asarray(v).dtype.kind
    if isinstance(x, (str, bool)) or x is None or kind not in "iufcO":
        raise PhysicsError(f"This takes a number, a list of numbers, a unit or a formula, you gave {x!r}.")
    if kind == "O":  # an operator or a state: _two hands the work to it
        raise TypeError(f"not a number: {x!r}")
    if np.ndim(v):  # one list object is one sweep, however often it is used
        old = _seen.get(id(x))
        s = Sweep(x, axis=old[1] if old and old[0] is x and len(old[1].vals) == np.size(v) else None)
        s.plain = True
        _seen[id(x)] = (x, s.axis)  # ponytail: keeps every list alive, so an id is never reused; lists are small
        return s
    return Fn("num", (complex(v),), dim)


def _two(op, a, b):
    try:
        a, b = fn(a), fn(b)
    except TypeError:
        return NotImplemented
    one = lambda x, v: x.op == "num" and x.args[0] == v and not any(x.dim)  # noqa: E731
    if op == "+":
        if one(a, 0) or one(b, 0):  # zero needs no unit
            return b if one(a, 0) else a
        if None not in (a.dim, b.dim) and a.dim != b.dim:
            raise mix(a, b)
        dim = None if None in (a.dim, b.dim) else a.dim
    elif op == "**":
        if b.dim not in PLAIN or (b.op != "num" and a.dim not in PLAIN):
            raise PhysicsError(
                f"Can't raise {a} to {b}. A power has no unit, and a number with a unit needs a fixed one."
            )
        p = b.args[0].real if b.op == "num" else 0
        dim = None if a.dim is None else tuple(d * p for d in a.dim)
    else:
        if one(b, 1) or op == "*" and one(a, 1):
            return b if one(a, 1) and op == "*" else a
        s = 1 if op == "*" else -1
        dim = None if None in (a.dim, b.dim) else _add(a.dim, b.dim, s)
    if a.op == b.op == "num":
        return Fn("num", (complex(DO[op](a.args[0], b.args[0])),), dim)
    return Fn(op, (a, b), dim)


def _one(op, x):
    x = fn(x)
    if op == "conj":
        if x.op == "t" or x.op == "sweep" and np.isrealobj(x.vals):
            return x
    elif x.dim not in PLAIN:
        raise PhysicsError(
            f"{op} takes a number with no unit, but {x} has one. Multiply it by a time first, as in {op}(w * t)."
        )
    dim = x.dim if op == "conj" else (0, 0)
    if x.op == "num":
        return Fn("num", (complex(DO[op](x.args[0])),), dim)
    return Fn(op, (x,), dim)


def sin(x):
    """The sine, for a drive that changes with time: q.sin(w * q.t)."""
    return _one("sin", x)


def cos(x):
    """The cosine, for a drive that changes with time: q.cos(w * q.t)."""
    return _one("cos", x)


def exp(x):
    return _one("exp", x)


def conj(x):
    return _one("conj", x)


NP = {np.add: partial(_two, "+"), np.multiply: partial(_two, "*"), np.divide: partial(_two, "/")}
NP.update({np.power: partial(_two, "**"), np.sin: sin, np.cos: cos, np.exp: exp, np.conj: conj})
NP[np.subtract] = lambda a, b: _two("+", a, _two("*", -1, b))


def gauss(t0, s):
    """A bell that peaks at 1 at time t0, with width s."""
    if not isinstance(s, Fn) and not np.all(split(s)[0]):
        raise PhysicsError(f"gauss needs a width above 0, you gave {s}. Give a width like 0.3.")
    t0, s = fn(t0), fn(s)  # once each, so a plain list is one sweep
    if t0.dim != s.dim and not (t0.op == "num" and t0.args[0] == 0):
        raise PhysicsError(f"gauss needs t0 and s in the same unit, you gave {t0} and {s}.")
    f = exp(-((t - t0) ** 2) / (2 * s**2))
    f.bell = (t0, s)  # for low.prog's marks
    return f


def data(times, vals):
    """A measured curve through the points, flat before the first and after the last. Each piece is the cubic with
    Fritsch and Carlson's slopes (as PCHIP): between two points it stays within their values, so data that are never
    negative give a curve that never is, and a straight line stays exact."""
    (x, tdim), (y, dim) = split(times), split(vals)
    x, y = np.asarray(x, float), np.asarray(y)
    if tdim not in ((0, 0), (1, 0)):
        raise PhysicsError(f"data's times must be times, like [0, 10, 20] * q.ns, or plain. These are in {si(tdim)}.")
    if x.ndim != 1 or x.shape != y.shape or len(x) < 2:
        raise PhysicsError(
            f"data takes two lists of the same length, 2 or more points. You gave {x.shape} and {y.shape}."
        )
    for z in (x, y):
        if not np.isfinite(z).all():
            raise PhysicsError(
                f"data must hold finite numbers, but it has {z[~np.isfinite(z)][0]}. Remove or fill it in."
            )
    if (np.diff(x) <= 0).any():
        i = np.argmax(np.diff(x) <= 0)
        raise PhysicsError(
            f"Times in data must rise, but {x[i + 1]:g} comes after {x[i]:g}. Sort them and drop repeats."
        )
    h, s = np.diff(x), np.diff(y) / np.diff(x)
    d = _slopes(x, y.real) + 1j * _slopes(x, y.imag) if np.iscomplexobj(y) else _slopes(x, y)
    c = np.stack([y[:-1], d[:-1], (3 * s - 2 * d[:-1] - d[1:]) / h, (d[:-1] + d[1:] - 2 * s) / h**2], 1)
    f = Fn("data", (t, x, c.astype(complex)), dim)
    f.tdim = tdim  # the unit of the times, which are in seconds when they had one. check.units compares it with t's
    return f


def _slopes(x, y):
    """The slope at each point: 0 where the data turn, else a weighted harmonic mean of the slopes on each side,
    which a short gap next to a long one cannot blow up (Fritsch and Carlson; the ends as PCHIP's)."""
    h, s = np.diff(x), np.diff(y) / np.diff(x)
    if len(x) == 2:
        return np.r_[s, s]
    w, v = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(s[:-1] * s[1:] > 0, (w + v) / (w / s[:-1] + v / s[1:]), 0.0)

    def end(h0, h1, s0, s1):
        e = ((2 * h0 + h1) * s0 - h0 * s1) / (h0 + h1)
        if np.sign(e) != np.sign(s0):
            return 0.0
        return 3 * s0 if np.sign(s0) != np.sign(s1) and abs(e) > 3 * abs(s0) else e

    return np.r_[end(h[0], h[1], s[0], s[1]), d, end(h[-1], h[-2], s[-1], s[-2])]


def step(t0):
    """0 before t0, 1 from t0 on: data that rises in a straight line over a hair, 1e-12 of t0, just before it.
    A square pulse: step(1*q.us) - step(3*q.us). A plain 0, like any plain 0 beside units, is 1 for the whole run."""
    v, dim = split(t0)
    if isinstance(t0, Fn) or np.ndim(v) or np.iscomplexobj(v) or dim not in ((0, 0), (1, 0)):
        raise PhysicsError(f"step takes one time, as step(2*q.ns), you gave {t0!r}.")
    v = float(v)
    if v == 0 and not any(dim):
        return fn(1)
    x = np.array([v - (1e-12 * abs(v) or 1e-12), v])
    return data(Qty(x, dim) if any(dim) else x, [0, 1])


def sweeps(*fns):
    """The distinct sweep axes in fns, in order of first use. Two plain lists raise: pairs or combinations?"""
    out = []

    def walk(f):
        if f.op == "sweep" and f.axis not in out:
            out.append(f.axis)
        for a in f.args:
            if isinstance(a, Fn):
                walk(a)

    for f in fns:
        walk(fn(f))
    plain = [s for s in out if s.plain]
    if len(plain) > 1:
        raise PhysicsError(
            f"Two plain lists are swept here, {plain[0]} and {plain[1]}: should they move together, or give every "
            "combination? Use k = q.sweep([...]) in both places to move together, or one q.sweep each for every combination."
        )
    return out


def _size(sweeps):
    return int(np.prod([len(s.vals) for s in sweeps]))


def _row(s, sweeps):
    """A sweep leaf's values over the whole batch. The first axis varies slowest."""
    i, shape = [x.axis for x in sweeps].index(s.axis), [len(x.vals) for x in sweeps]
    return np.broadcast_to(s.vals.reshape([-1 if j == i else 1 for j in range(len(shape))]), shape).ravel()


def _spline(x, c, s):
    s = np.clip(np.real(s), x[0], x[-1])
    i = np.minimum(np.searchsorted(x, s, "right") - 1, len(c) - 1)
    u = s - x[i]
    return c[i, 0] + u * (c[i, 1] + u * (c[i, 2] + u * c[i, 3]))


def at(f, t, sweeps):
    """f at time t, one value per batch entry: for checks and tests. An array of times gives (times, batch)."""
    t = np.asarray(t)
    tt = t[:, None] if t.ndim else t

    def ev(f):
        if f.op == "num":
            return f.args[0]
        if f.op == "t":
            return tt
        if f.op == "sweep":
            return _row(f, sweeps)
        if f.op == "data":
            return _spline(f.args[1], f.args[2], ev(f.args[0]))
        if f.op == "signal":
            raise PhysicsError(NOW)
        if f.op == "mean":
            if f.now is None:
                raise PhysicsError(MEAN)
            return f.now(tt)
        return DO[f.op](*map(ev, f.args))

    return np.broadcast_to(ev(fn(f)), t.shape + (_size(sweeps),)).astype(complex)


def tape(f, sweeps, num, data):
    """f as postfix code for the core. Appends its numbers to num (rows over the batch) and its curves to data."""
    n = _size(sweeps)

    def row(x):
        i = next((i for i, r in enumerate(num) if np.array_equal(r, x)), len(num))
        if i == len(num):
            num.append(x.copy())
        return [(0, i)]

    def const(x):
        x = np.broadcast_to(np.asarray(x, complex), (n,))
        if not x.imag.any():
            return row(x.real)
        if not x.real.any():
            return row(x.imag) + [(11, 0), (3, 0)]
        return row(x.real) + row(x.imag) + [(11, 0), (3, 0), (2, 0)]

    def go(f):
        if f.op == "num":
            return const(f.args[0])
        if f.op == "sweep":
            return const(_row(f, sweeps))
        if f.op == "t":
            return [(1, 0)]
        if f.op == "data":
            d = (pack(f.args[1]), pack(f.args[2]))
            if d not in data:
                data.append(d)
            return go(f.args[0]) + [(10, data.index(d))]
        if f.op == "signal":
            raise PhysicsError(NOW)
        if f.op == "mean":
            if f.now is None:
                raise PhysicsError(MEAN)
            if f.num is not num:  # new in this program: rows of its own, which the run fills in
                f.num, f.rows = num, slice(len(num), len(num) + 2 + 2 * f.terms)
                num.extend([np.full(n, np.nan)] * (2 + 2 * f.terms))
            i = f.rows.start
            c = [[(0, k), (0, k + 1), (11, 0), (3, 0), (2, 0)] for k in range(i + 2, f.rows.stop, 2)]
            s = [(1, 0), (0, i), (2, 0), (0, i + 1), (3, 0), (3, 0)]
            return c[-1] + [x for a in c[-2::-1] for x in s + a + [(2, 0)]]
        return [c for a in f.args for c in go(a)] + [(CODE[f.op], 0)]

    return go(fn(f))
