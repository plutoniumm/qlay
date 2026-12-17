"""Formulas: parts, operators on them, and sums of products of those. docs/contract.md sections 1 and 3."""

import numbers
from copy import copy
from functools import cached_property, lru_cache, partial, reduce
from hashlib import sha1
from itertools import chain, combinations_with_replacement, count, islice
from math import comb, prod
from operator import mul
from typing import NamedTuple
from uuid import uuid4

import numpy as np

from qlay import fn as _fn
from qlay.check import PhysicsError, _name, _nil, _term, below
from qlay.fn import Fn, Mean, at, fn, sweeps
from qlay.units import Qty

NUM = (numbers.Number, list, tuple, np.ndarray, Fn, Qty)  # what may stand in front of an operator


class Part:
    """One piece of the system. dim None means its size is found by itself, as for a mode."""

    # for parts.modes: the part a mode shares with others, and in that part, its modes and those a state speaks about
    all, modes, on = None, (), frozenset()

    def __init__(self, name, dim, kind):
        self.name, self.dim, self.kind = name, dim, kind
        self._id = uuid4()  # an unnamed part is equal only to itself, and to its copy from another process

    def _key(self):
        return self._id if self.name is None else (self.kind, self.name, self.dim)

    def __eq__(self, other):
        return isinstance(other, Part) and self._key() == other._key()

    def __hash__(self):
        return hash(self._key())

    def __repr__(self):
        return self.kind if self.name is None else f"{self.kind} {self.name!r}"

    def __getstate__(self):  # operators made on first use hold lambdas: pickle leaves them, and they are made again
        return {k: v for k, v in self.__dict__.items() if not isinstance(getattr(type(self), k, None), cached_property)}

    def __deepcopy__(self, memo):  # a copy of a state or a result is still about the same part
        return self


class Prim(NamedTuple):
    """An operator on one or more parts. mat(dims) is the top-left block of the true operator at those sizes."""

    parts: tuple
    name: str
    mat: object
    size: tuple = ()  # for a given matrix, its size on each part: it reaches no further, however big the cut
    gen: object = None  # for a gate e^gen: a state takes it by steps of gen, with no matrix

    def dag(self):
        if isinstance(self.mat, Word):
            return self._replace(mat=self.mat.dag)
        name = self.name[:-1] if self.name.endswith("†") else self.name + "†"
        gen = None if self.gen is None else self.gen.dag
        return self._replace(name=name, mat=_once(self.mat, "dag", lambda: partial(_dag, self.mat)), gen=gen)


def _dag(m, d):
    m = m(d)
    return Band(-m.k, _rows(m.v.conj(), -m.k)) if isinstance(m, Band) else np.swapaxes(m, -1, -2).conj()


class Band:
    """A square matrix with one filled diagonal, as a, a.dag, n and their products have: entry (i, i + k) is v[i].
    It costs d numbers, not d^2. numpy reads it as the full matrix."""

    def __init__(self, k, v):
        self.k, self.v = int(k), np.array(v).reshape(-1, 1)
        self.v[slice(max(0, len(self.v) - k), None) if k > 0 else slice(0, -k)] = 0  # where the diagonal runs out
        self.shape = (len(self.v),) * 2

    def __array__(self, dtype=None, copy=None):
        m, (i, j) = np.zeros(self.shape, dtype or self.v.dtype), spots(self)
        m[i, j] = self.v[i, 0]
        return m

    def __matmul__(self, o):
        x = _rows(o.v if isinstance(o, Band) else np.asarray(o), self.k)
        return Band(self.k + o.k, self.v * x) if isinstance(o, Band) else self.v * x

    def any(self):
        return self.v.any()


def _rows(x, k):
    """x with its row i + k as row i, and zeros where it has none."""
    out, n = np.zeros_like(x), x.shape[-2]
    if abs(k) < n:
        out[..., max(0, -k) : n - max(0, k), :] = x[..., max(0, k) : n - max(0, -k), :]
    return out


def spots(m):
    """The rows and the columns of the entries of m that are not 0."""
    if not isinstance(m, Band):
        return np.nonzero(m)
    i = np.flatnonzero(m.v)
    return i, i + m.k


def band(m):
    """m as a Band when one diagonal holds all of it, else m as it is."""
    i, j = spots(m)
    if isinstance(m, Band) or len(set((j - i).tolist())) > 1:
        return m
    k, v = int(j[0] - i[0]) if len(i) else 0, np.zeros(len(m), m.dtype)
    v[i] = m[i, j]
    return Band(k, v)


def mark(p):
    """What tells prim p from others on the same parts: its matrix, to 10 decimals, however it was made."""
    n = [q.dim or max(6, s) for q, s in zip(p.parts, p.size or [0] * len(p.parts))]  # ponytail: 6 levels of a gate

    def make():
        tidy = lambda x: np.round(np.asarray(x, complex), 10) + 0  # noqa: E731
        m = p.mat(n)
        m = Band(m.k, tidy(m.v)) if isinstance(m, Band) else band(tidy(m))
        k, v = (m.k, m.v) if isinstance(m, Band) else (None, m)
        return f"{k}:{sha1(v.tobytes()).hexdigest()[:16]}"

    return _once(p.mat, f"mark {n}", make)


def _once(f, name, make):
    """make(), worked out once and kept on the function f: a run asks for the same few again and again."""
    if name not in vars(f):
        vars(f)[name] = make()
    return vars(f)[name]


class Made:
    """A prim's mat that pickles as the call that made it: the factor called name in how(*args)."""

    def __init__(self, mat, name, how, *args):
        self.mat, self.call = mat, (name, how, *args)

    def __call__(self, d):
        return self.mat(d)

    def __reduce__(self):
        return _again, self.call


def _again(name, how, *args):
    return next(f.mat for x in how(*args).terms for f in x.f if f.name == name)


@lru_cache(maxsize=64)
def shells(n, d):
    """The first d levels of n modes that share their photons, as photon numbers (d, n): none, every way to hold 1, to
    hold 2, and so on. With them, the place of each."""
    ways = chain.from_iterable(combinations_with_replacement(range(n), k) for k in count())
    occ = np.array([[w.count(k) for k in range(n)] for w in islice(ways, d)])
    return occ, {x.tobytes(): i for i, x in enumerate(occ)}


class Word:
    """The matrix of a product on n modes that share at most `most` photons (parts.modes). w holds its factors, left to
    right: (mode, -1) is a, (mode, 1) is a.dag, (mode, 0) is n, and (modes, matrix) is a given one. They are multiplied
    level by level and only then cut, so it is exact at every size, which a product of cut matrices is not."""

    def __init__(self, n, most, w):
        self.n, self.most, self.w = n, most, tuple(w)

    def __mul__(self, o):
        return Word(self.n, self.most, self.w + o.w)

    @property
    def dag(self):
        return Word(self.n, self.most, [(k, x.conj().T if isinstance(k, tuple) else -x) for k, x in reversed(self.w)])

    @property
    def up(self):
        """The most photons it adds."""

        def one(k, x):
            if not isinstance(k, tuple):
                return x
            n, (j, i) = np.indices(_grid(k, x)).sum(0).ravel(), np.nonzero(x)
            return int((n[j] - n[i]).max(initial=-n[-1]))

        return sum(one(*f) for f in self.w)

    def say(self, names):
        one = lambda k, x: names[k] + (".n", ".a.dag", ".a")[x]  # noqa: E731
        return "*".join(
            f"op({', '.join(names[i] for i in k)})" if isinstance(k, tuple) else one(k, x) for k, x in self.w
        )

    def __call__(self, d):
        """The block of d levels. A run looks a little past the D levels there are, to see whether anything leaves them.
        There one level, D, takes all that leaves, each with a phase of its own so that nothing cancels, and the rest
        hang on it in a line: the true levels, of which each shell holds many more, would look like a leak."""
        d, D = d[0], comb(self.n + self.most, self.n)
        if not D < d < 2 * D + (D == 5):  # the true levels, also when a run starts again with twice the room (run._go,
            return self._cut(d)[0]  # which first looks at 10 levels or more: twice 5)
        m, i = np.zeros((d, d), complex), np.arange(D, d - 1)
        m[:D, :D], m[D, :D] = self._cut(D)
        m[:D, D] = self.dag._cut(D)[1].conj()
        m[i + 1, i], m[i, i + 1] = m[D, :D].any(), m[:D, D].any()
        return m

    def _walk(self, d):
        """Where it takes the first d levels: from which, the photon numbers there, and the entry of the matrix."""
        o = shells(self.n, d)[0]
        col, amp, sq = np.arange(d), np.ones(d, complex), np.ones(d)  # sq: under a root, so that n comes out whole
        for k, x in reversed(self.w):
            if isinstance(k, tuple):
                k, size = list(k), _grid(k, x)
                i = np.ravel_multi_index(o[:, k].T, size, mode="clip")
                e, j = np.nonzero(x.T[i] * ((o[:, k] >= 0) & (o[:, k] < size[0])).all(1)[:, None])
                col, sq, amp, o = col[e], sq[e], amp[e] * x[j, i[e]], o[e]
                o[:, k] = np.transpose(np.unravel_index(j, size))
            else:
                n = o[:, k] + (x > 0)
                sq, o = sq * n * (n if x == 0 else 1), o + x * np.eye(self.n, dtype=int)[k]
        return col[sq > 0], o[sq > 0], (amp * np.sqrt(abs(sq)))[sq > 0]

    def _cut(self, d):
        """The block of the first d levels, and what each of them loses out of it."""
        (col, o, amp), at_ = self._walk(d), shells(self.n, d)[1]
        row = np.array([at_.get(x.tobytes(), -1) for x in o], int)
        m, out, on = np.zeros((d, d), complex), np.zeros(d, complex), row >= 0
        np.add.at(m, (row[on], col[on]), amp[on])
        turn = np.sin(o @ np.sqrt(np.arange(1, self.n + 1)) * 12.9898) * 43758.5453
        np.add.at(out, col[~on], (amp * np.exp(2j * np.pi * turn))[~on])
        return m, out


def _grid(k, x):
    """The sizes of the modes k that matrix x of a Word is on: one more than the most photons, for each."""
    return [round(len(x) ** (1 / len(k)))] * len(k)


def roomier(ops):
    """ops with more room for modes that share photons (parts.modes): as many more photons as ops can add to the limit.
    Each set becomes a part of that fixed size, so what would go past the limit is there to see."""

    def past(o, p):
        each = [f.mat for x in o.terms for f in x.f if p in f.parts]
        far = [m._walk(p.dim)[1].sum(1).max(initial=0) - p.most for m in each if isinstance(m, Word)]
        return max([rise(o, p) * any(not isinstance(m, Word) for m in each), *far])

    new = {}
    for p in {p: 0 for o in ops for p in o.parts if p.modes and p.kind == "mode"}:
        most = p.most + int(max(past(o, p) for o in ops))
        new[p] = copy(p), most
        new[p][0].dim, new[p][0].kind = comb(len(p.modes) + most, most), "shared"

    def one(f):
        if f.gen is not None:
            return exp(more(f.gen)).terms[0].f[0]
        mat = next((Word(f.mat.n, new[p][1], f.mat.w) for p in f.parts if p in new and isinstance(f.mat, Word)), f.mat)
        return f._replace(parts=tuple(new[p][0] if p in new else p for p in f.parts), mat=mat)

    def more(o):
        return Op(x._replace(f=tuple(map(one, x.f))) for x in o.terms)

    return list(map(more, ops)) if new else ops


def _join(f, g):
    """The factors f, then g. Words on the same modes become one, multiplied before it is cut."""
    f = list(f)
    for p in g:
        i = max((i for i, x in enumerate(f) if {*x.parts} & {*p.parts}), default=None)
        if i is not None and isinstance(f[i].mat, Word) and isinstance(p.mat, Word):
            f[i] = f[i]._replace(mat=f[i].mat * p.mat)
        else:
            f.append(p)
    return tuple(f)


def reach(x, p):
    """The most photons operator x adds to mode p, or to the shared modes of part p, in one go: e^x does so many times.
    And the size of p that holds every matrix given for x, with what the rest of its term adds."""

    def one(f):
        if p not in f.parts:
            return 0, 0
        made = getattr(f.mat, "args", [f.mat])[0]  # a .dag is made from the operator itself
        if f.gen is not None or f.name.startswith("propagator"):  # that one has no gen, but the H it was made from
            return reach(made.call[2] if f.gen is None else f.gen, p)
        if isinstance(f.mat, Word):
            return max(0, f.mat.up), 0
        if f.size:
            return 0, f.size[f.parts.index(p)]
        i, j = spots(f.mat([3]))  # a, a.dag or n
        return int((i - j).max(initial=0)), 0

    by = [list(zip(*map(one, t.f))) or [(0,), (0,)] for t in x.terms if not _nil(t.c)]
    return max((sum(up) for up, _ in by), default=0), max((max(n) and max(n) + sum(up) for up, n in by), default=0)


def rise(x, p):
    """The most photons operator x adds to mode p, or to the shared modes of part p: their limit cuts nothing at 0."""
    return reach(x, p)[0]


def touched(x, p):
    """Which of the shared modes of part p operator x acts on."""
    out = set()
    for f in (f for t in x.terms for f in t.f if p in f.parts):
        if isinstance(f.mat, Word):
            out.update(i for k, _ in f.mat.w for i in (k if isinstance(k, tuple) else [k]))
        else:
            out |= set(range(len(p.modes))) if f.gen is None else touched(f.gen, p)
    return out


class Term(NamedTuple):
    """A number times a product of prims, left to right."""

    c: Fn
    f: tuple


class Op:
    """A sum of terms. Combine with + - * / ** and .dag."""

    __array_ufunc__ = None  # so numpy hands a whole array to Op instead of splitting it up

    def __init__(self, terms):
        self.terms = list(terms)

    def __repr__(self):
        return " + ".join(_term(repr(x.c), x.f) for x in self.terms) or "0"

    def __call__(self, *args):
        raise PhysicsError(f"{self} is an operator, not a function: use it with *, as in A.h * psi, with no brackets.")

    @property
    def parts(self):
        return list(dict.fromkeys(p for x in self.terms for f in x.f for p in f.parts))

    @property
    def dag(self):
        return Op(Term(_fn.conj(x.c), tuple(f.dag() for f in reversed(x.f))) for x in self.terms)

    def __add__(self, o):
        o = _op(o)
        return NotImplemented if o is None else Op(self.terms + o.terms)

    __radd__ = __add__  # the order of terms in a sum does not matter

    def __sub__(self, o):
        o = _op(o)
        return NotImplemented if o is None else self + o * -1

    def __rsub__(self, o):
        o = _op(o)
        return NotImplemented if o is None else o + self * -1

    def __neg__(self):
        return self * -1

    def __mul__(self, o):
        if isinstance(o, Op):
            return Op(Term(x.c * y.c, _join(x.f, y.f)) for x in self.terms for y in o.terms)
        if _is_0(o):  # nothing, which keeps its parts, and needs no unit beside terms that have one
            return Op(Term(fn(0), x.f) for x in self.terms)
        if isinstance(o, NUM):
            f = fn(o)  # once, so a list is one sweep for every term
            return Op(Term(f * x.c, x.f) for x in self.terms)
        if callable(o):
            fn(o)  # a Python function of time: refused with a plain message
        return NotImplemented  # a state or a result does the work itself

    __rmul__ = __mul__  # only reached for numbers, which commute

    def __matmul__(self, o):  # as *, but not with numbers: an array there would be a list of them
        return self * o if isinstance(o, Op) else NotImplemented

    def __truediv__(self, o):
        return self * (fn(1) / fn(o)) if isinstance(o, NUM) else NotImplemented

    def matrix(self, dim=None):
        """The dense matrix, parts in the order of .parts, the first slowest; (batch, D, D) when swept, and a Qty
        when the numbers have a unit. A mode with no size of its own takes dim levels."""
        from qlay.low import mat

        free = [p for p in self.parts if p.dim is None]
        if free and (not isinstance(dim, numbers.Integral) or isinstance(dim, bool) or dim < 1):
            raise PhysicsError(
                f"{_name(free[0])} has no size of its own, so the matrix needs one: give it, as in o.matrix(dim=10)."
                + ("" if dim is None else f" You gave dim={dim!r}.")
            )
        m = mat(self, self.parts, [p.dim or dim for p in self.parts])
        u = next((x.c.dim for x in self.terms if x.c.dim and any(x.c.dim)), None)
        return Qty(m, u) if u else m

    def __pow__(self, k):
        if not isinstance(k, numbers.Integral) or k < 0:
            raise PhysicsError(
                f"An operator can only be raised to a whole power 0, 1, 2...: got {k!r}. Use q.op for others."
            )
        return reduce(mul, [self] * k, _op(1))


def _op(x):
    """x as an Op: a number is that many times the identity. None when x is neither."""
    if isinstance(x, Op):
        return x
    if isinstance(x, NUM):
        return Op([] if _is_0(x) else [Term(fn(x), ())])
    return None


def _is_0(x):
    return isinstance(x, numbers.Number) and x == 0


def _fit(m, have, want):
    """m over parts of sizes have, cut or padded with zeros to sizes want."""
    want = list(want)
    if isinstance(m, Band):
        return Band(m.k, m.v[: want[0]])
    m = m.reshape(*m.shape[:-2], *have, *have)[(..., *[slice(w) for w in want * 2])]
    pad = [(0, max(0, w - h)) for h, w in zip(have * 2, want * 2)]
    return np.pad(m, [(0, 0)] * (m.ndim - len(pad)) + pad).reshape(*m.shape[: m.ndim - len(pad)], prod(want), -1)


def op(matrix, *parts):
    """Your own operator: a matrix on one or more parts, the first part slowest. On a mode it is padded with zeros."""
    m, sizes = np.asarray(matrix, complex), [p.dim for p in parts]
    if not parts or len(set(parts)) < len(parts) or sizes.count(None) > 1:
        raise PhysicsError(
            f"q.op needs each part once and at most one mode: got {list(parts)}. Use one matrix per mode."
        )
    if None in sizes and m.ndim == 2:
        sizes[sizes.index(None)] = len(m) // prod(s for s in sizes if s)
    if m.ndim != 2 or m.shape != (prod(sizes),) * 2 or not np.isfinite(m).all():
        raise PhysicsError(
            f"q.op needs a square matrix of finite numbers, sized to its parts: got shape {m.shape} for {list(parts)}."
            " Give one row and column per level, the first part slowest."
        )
    if any(p.all for p in parts):
        g = parts[0].all
        if any(p.all != g for p in parts):
            raise PhysicsError(
                f"A matrix on shared modes takes modes of one q.modes set and no other part: got {list(parts)}."
                " Write it as a sum of products, as q.op(m, A) * a.n."
            )
        m = np.where(abs(m) > 1e-14 * abs(m).max(), m, 0)  # rounding adds no photons
        return Op([Term(fn(1), (Prim((g,), "op", Word(len(g.modes), g.most, [(tuple(p.k for p in parts), m)])),))])
    return Op([Term(fn(1), (Prim(parts, "op", partial(_fit, m, sizes), tuple(sizes)),))])


def mean(o):
    """The mean of o at this moment, as a number in H or in a rate of q.run: q.mean(c.n) * c.n is a mean-field model."""
    if not isinstance(o, Op):
        raise PhysicsError(f"q.mean takes an operator, as q.mean(c.n), you gave {o!r}. In a state psi: psi.mean(c.n).")
    return sum((x.c * (Mean(Op([Term(fn(1), x.f)])) if x.f else 1) for x in o.terms), fn(0))


def jump(o, k):
    """Your own noise: the jump operator sqrt(k) o, as a list. k stays on it as .rate, so run can check every time."""
    if not isinstance(o, Op):
        raise PhysicsError(f"q.jump takes an operator such as A.a, you gave {o!r}. For a matrix use q.op(m, A).")
    f = fn(k)  # once: each fn of a list is a new sweep
    if not _moves(f):  # a rate that changes is checked over the run's times by check.rate
        v = at(f, 0.0, sweeps(f))
        if below(f, np.real(v)).any() or np.any(np.imag(v) != 0):
            raise PhysicsError(f"A rate can't be negative or complex: got {k!r}. Give a rate of 0 or more.")
    root = f**0.5
    root.root = _moves(f)  # for run._zeroed
    L = o * root
    L.rate, L.made = f, (o, f)
    return Noise([L])


class Noise(list):
    """Pieces of noise. A sum holds them all; a number times them scales each rate."""

    __array_ufunc__ = None  # as Op

    def __add__(self, o):
        return Noise([*self, *o]) if isinstance(o, list) else self if _is_0(o) else NotImplemented

    def __radd__(self, o):  # sum starts at 0
        return Noise([*o, *self]) if isinstance(o, list) else self + o

    def __mul__(self, k):
        if not isinstance(k, NUM):
            return NotImplemented
        f, out = fn(k), Noise()  # once, so a list is one sweep for every piece
        for L in self:  # one root of it all, as two numbers below 0 make a rate above it
            o, r = getattr(L, "made", (L, 1))
            out += jump(o, r * f)
            out[-1].rate = L.rate * f
        return out

    __rmul__ = __mul__

    def __truediv__(self, k):
        return self * (fn(1) / fn(k)) if isinstance(k, NUM) else NotImplemented


def exp(x):
    """e to the x. An operator gives a gate; anything else a number that may change in time."""
    if not isinstance(x, Op):
        return _fn.exp(x)
    if not x.terms:  # e^0, as from a loop that reaches 0
        return _op(1)
    from qlay.low import _settle, mat

    ps = tuple(x.parts)
    if any(_moves(y.c) for y in x.terms):
        raise PhysicsError(
            "q.exp of an operator takes numbers fixed in time, but this one changes. For a pulse, use q.run."
        )
    if any(y.c.dim != (0, 0) and not _nil(y.c) for y in x.terms):
        raise PhysicsError(
            "q.exp of an operator takes numbers with no unit, but this one has a unit. The time is probably missing:"
            " multiply by it first, as in q.exp(-1j * H * t)."
        )
    if sweeps(*(y.c for y in x.terms)):  # ponytail: one gate per value, when someone needs it
        raise PhysicsError("q.exp of an operator takes one value, not a list. Make one gate per value with a loop.")

    @lru_cache(maxsize=2)  # a product such as D.dag * a * D asks for the same sizes again
    def big(n):
        return _expm(mat(x, ps, n))

    def gate(d):  # room on each mode, doubled until the cut block settles
        up = [rise(x, p) if p.modes or p.dim is None else 0 for p in ps]
        free = [p.dim is None or u > 0 for p, u in zip(ps, up)]

        def block(r):  # with r - 1 times as much room as levels, but steps of 32 do: level k reaches about sqrt(k) far
            n = tuple(k + (s - 1) * max(min(k, 32), u) for k, s, u in zip(d, r, up))
            if prod(n) > 4096:
                raise PhysicsError(
                    f"A gate on {list(ps)} needs more than 4096 levels to settle. Use a smaller gate or cut."
                )
            return _fit(big(n), n, list(d))

        return _settle(block, [1 + f for f in free], free, list(ps))

    return Op([Term(fn(1), (Prim(ps, "exp", Made(gate, "exp", exp, x), (), x),))])


def _moves(f):
    """Does f change with time?"""
    return f.op in ("t", "mean") or any(_moves(a) for a in f.args if isinstance(a, Fn))


def _expm(m):
    """Matrix exponential. Hermitian or i times Hermitian, as gates are, through eigh, whose rounding does not grow
    with the size; else scale down, sum the series, square back up."""
    for s in (1, 1j):
        h = m / s
        if abs(h - h.conj().T).max(initial=0) <= 1e-12 * abs(h).max(initial=0):
            try:
                e, u = np.linalg.eigh((h + h.conj().T) / 2)
            except np.linalg.LinAlgError:  # on a Mac, some sizes from about 3,000 levels on
                raise PhysicsError(f"This gate needs {len(m):,} levels or more. Use a smaller value.") from None
            return (u * np.exp(s * e)) @ u.conj().T
    s = max(0, int(np.ceil(np.log2(max(np.abs(m).sum(-1).max(), 1e-300)))) + 1)
    m, e = m / 2**s, np.eye(m.shape[-1])
    k = e
    for i in range(1, 20):
        k = k @ m / i
        e = e + k
    for _ in range(s):
        e = e @ e
    return e
