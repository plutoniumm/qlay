"""States: rho = V V-dagger, V of shape (D, r), or (len, D, r) with a swept list. docs/contract.md section 3."""

from functools import reduce
from itertools import combinations
from math import prod
from numbers import Integral, Number

import numpy as np

from . import _core
from ._abi import F, pack, unpack
from .check import PhysicsError, _name, finite, rho, size, total
from .fn import at, sweeps
from .low import _blocks, _most, _still, mat
from .op import Band, Op, Part, _moves, band, reach, rise, shells, touched
from .units import Qty

TOL = 1e-4  # a slip smaller than this is repaired, as in run's default tol
MEM = 2**32  # ponytail: bytes a density matrix may take, a fixed 4 GB; ask the machine if that ever matters
GATE = 512  # a gate on more levels than this, on its own parts, steps on the state instead of making its matrix
TAIL = 1e-26  # the chance an auto-sized pure state leaves out: 1e-13 in trace distance, under any tol one asks for.
# A mixed one leaves out TAIL**0.5, as its trace distance is the weight itself.
CAP = 4096  # ponytail: a product with a gate in it is a dense matrix on its own parts, so parts stop growing here


def _one(*axes):
    """The one swept list among these, or None."""
    out = [a for a in axes if a is not None]
    if any(a is not out[0] for a in out):
        raise PhysicsError(
            f"This would put two separate lists, {out[0]} and {next(a for a in out if a is not out[0])}, in one state;"
            " equal values are still two lists. Make the list once, ks = [...], and use ks in both places, or sweep"
            " the other one in H."
        )
    return out[0] if out else None


BALL = ("qubit", "spin", "ensemble")  # parts whose wigner and husimi are on a ball. The last one is spins.many


def a_part(p):
    if not isinstance(p, Part):
        raise PhysicsError(f"This takes a part, such as A = q.qubit(), you gave {p!r}.")
    return p


def singles(parts):
    """parts, with each of the modes that share photons (q.modes) in place of the one part they make."""
    return [m for p in parts for m in p.modes or [p]]


def whole(parts):
    """The one part that all these modes make, when they are one q.modes set, in order. Else parts."""
    g = parts[0].all if parts else None
    return [g] if g and list(parts) == g.modes else list(parts)


def labels(parts, dims):
    """What level i of these parts is called: the level of each, as 01, and for modes that share photons how many each
    has. With commas where one may be above 9."""

    def table(q, d):
        return q.ways if q.kind == "rest" else shells(len(q.modes), d)[0] if q.modes else np.arange(d)[:, None]

    tables = [table(q, d) for q, d in zip(parts, dims)]
    sep = "" if max((t.max(initial=0) for t in tables), default=0) < 10 else ","
    return lambda i: sep.join(str(k) for t, j in zip(tables, np.unravel_index(i, dims)) for k in t[j])


def _only(parts, how):
    """The part a picture shows when none is named: the only mode, or with no modes the only qubit or spin."""
    parts = singles(parts)
    modes, balls = [p for p in parts if p.kind == "mode"], [p for p in parts if p.kind in BALL]
    if len(modes or balls) != 1:
        raise PhysicsError(
            f"This has {len(modes)} modes and {len(balls)} qubits or spins: pass the mode, as in r.{how}(c), or the"
            " qubit or spin."
        )
    return (modes or balls)[0]


def _ball(v, how, th, ph):
    """W or Q of a spin, (len ph, len th): sum_m w_m <m|R† rho R|m>, where R turns +z to (th, ph). Q has w = 1 at
    m = j alone. W has sum_k sqrt((2k + 1) / 4 pi) T_k0 (Dowling, Agarwal, Schleich, Phys. Rev. A 49, 4101)."""
    d = len(v)
    k = np.arange(d)
    m, c = (d - 1) / 2 - k, k[1:] * (d - k[1:])  # c = <m + 1|jp|m>^2
    if how == "husimi":
        w = 1.0 * (k == 0)
    else:  # the T_k0 are the diagonal matrices with sum_a [J_a, [J_a, T]] = k(k + 1) T, and m T_k has T_k+1 in it, above 0
        t = np.linalg.eigh(np.diag(np.append(c, 0) + np.append(0, c)) - np.diag(c, 1) - np.diag(c, -1))[1]
        sign = np.cumprod(np.sign([t[0, 0], *(t[:, 1:] * m[:, None] * t[:, :-1]).sum(0)]))
        w = t * sign @ np.sqrt((2 * k + 1) / (4 * np.pi))
    e, u = np.linalg.eigh(np.diag(-0.5j * c**0.5, 1) + np.diag(0.5j * c**0.5, -1))  # jy
    dm, out = v @ v.conj().T, []
    for a in th:
        r = (u * np.exp(-1j * a * e) @ u.conj().T).real
        x = dm * (r * w @ r.T)
        out.append([np.trace(x, q) * (2 if q else 1) for q in k])  # the part that goes as exp(i q ph)
    w = (np.exp(1j * np.outer(ph, k)) @ np.transpose(out)).real
    return w.clip(0) if how == "husimi" else w


def _line(a, how):
    """One axis of a picture, as the user gave it."""
    a = np.atleast_1d(np.asarray(finite(a, "the grid"), float))
    if a.ndim > 1:
        raise PhysicsError(f"{how} takes one list of numbers per axis, and works out every pair. You gave a table.")
    return a


def _waves(n, x):
    """(n, len x): the wave functions of the n lowest levels of a mode. Each step goes from two levels to the next, and
    the size is kept apart as a logarithm, as exp(-x^2 / 2) alone is 0 for x above 38."""
    out, log, a, b = np.empty((n, len(x))), -(x**2) / 2, 0, np.full(len(x), np.pi**-0.25)
    for k in range(n):
        out[k] = b * np.exp(log)
        a, b = b, (2 / (k + 1)) ** 0.5 * x * b - (k / (k + 1)) ** 0.5 * a
        big = np.maximum(abs(a), abs(b))
        a, b, log = a / big, b / big, log + np.log(big)
    return out


def _balls(v, how, th, ph):
    """As _ball, for spins.many: the pictures of every j, added up. Each has the share that makes the sum over the ball
    that of the largest j, N/2, for any state."""
    top = round(2 * len(v) ** 0.5) - 1  # the levels of the largest j. Each next j has two fewer
    blocks = [b for b in np.split(v, np.cumsum(range(top, 0, -2))[:-1]) if np.vdot(b, b).real > 1e-14]
    return sum((len(b) / top) ** (1 if how == "husimi" else 0.5) * _ball(b, how, th, ph) for b in blocks)


def _twice(parts):
    for p in parts:
        a_part(p)
    if len(set(parts)) < len(parts):
        raise PhysicsError(f"A part is given twice in {list(parts)}. Give each part once.")


def _names(parts):
    return ", ".join(_name(p, parts) for p in parts)


def _act(m, ax, v, dims):
    """m, (d, d) or (len, d, d), on the axes ax of v, (len, D, r), leaving the other parts alone."""
    t = np.moveaxis(v.reshape(len(v), *dims, -1), [i + 1 for i in ax], range(1, len(ax) + 1))
    w = m @ t.reshape(len(v), m.shape[-1], -1)
    w = np.moveaxis(w.reshape(w.shape[:1] + t.shape[1:]), range(1, len(ax) + 1), [i + 1 for i in ax])
    return w.reshape(len(w), -1, v.shape[-1])


def _pop(v, dims, i):
    """The chance of each level of part i, (len, d), in each entry of v, (len, D, r), of any length."""
    p = np.moveaxis((abs(v) ** 2).sum(-1).reshape(len(v), *dims), i + 1, 1).reshape(len(v), dims[i], -1).sum(-1)
    return p / np.maximum(p.sum(1, keepdims=True), 1e-300)


def _top(v, dims, i, k):
    """Has v weight in the k highest levels of part i?"""
    pop = (abs(v) ** 2).sum((0, 2)).reshape(dims)
    return pop.take(range(max(dims[i] - k, 0), dims[i]), i).sum() > TAIL * pop.sum()


def _chain(bs, v, dims):
    """The blocks of one term, each on its own parts, one after another on v."""
    for ks, b in bs:
        v = _act(b, ks, v, dims)
    return v


def _join(bs, dims):
    """The blocks of one term as one Band on a state with parts of these sizes, or None when one of them is none."""
    if not all(isinstance(b, Band) for _, b in bs):
        return None
    on, k, v = {ks[0]: b for ks, b in bs}, 0, np.ones(1)
    for i, d in enumerate(dims):
        b = on.get(i) or Band(0, np.ones(d))
        k, v = k * d + b.k, np.kron(v, b.v[:, 0])
    return Band(k, v)


def _unit(o):
    """The unit of o's numbers, or None when they have none."""
    return next((x.c.dim for x in o.terms if x.c.dim and any(x.c.dim)), None)


def _herm(m):
    return np.allclose(m, np.swapaxes(m, -1, -2).conj())


def _counts(v, parts, dims, subs, shots, seed):
    """Shots of one state v, (1, D, r): every level with no ops, else the ops one after another. An outcome is an
    eigenvalue, one per group of eigenvalues closer than 1e-9 of the largest, a plain one to 12 digits."""
    rng = np.random.default_rng(seed)
    if not subs:
        p = (abs(v[0]) ** 2).sum(1)
        n, name = rng.multinomial(shots, p / p.sum()), labels(parts, dims)
        return {name(i): int(k) for i, k in enumerate(n) if k}
    branches = [((), v, shots)]  # one per run of outcomes so far, with how many shots took it
    for ax, m, dim in subs:
        e, u = np.linalg.eigh(m)
        top, nxt = abs(e).max(), []
        groups = np.split(np.arange(len(e)), np.flatnonzero(np.diff(e) > 1e-9 * top) + 1)
        vals = [a if abs(a) > 1e-12 * top else 0.0 for a in (e[g].mean() for g in groups)]  # 1e-16 beside 1 is 0
        vals = [Qty(a, dim) if dim else float(f"{a:.12g}") for a in vals]  # a Qty compares to 10 digits by itself
        for key, v, n in branches:
            ws = [_act(u[:, g] @ u[:, g].conj().T, ax, v, dims) for g in groups]
            ps = np.array([np.vdot(w, w).real for w in ws])
            for a, w, p, k in zip(vals, ws, ps, rng.multinomial(n, ps / ps.sum())):
                if k:
                    nxt.append((key + (a,), w / np.sqrt(p), int(k)))
        branches = nxt
    return {key: n for key, _, n in branches}


class State:
    __array_ufunc__ = None
    _dm = False  # made from a density matrix, which + must not treat as a ket

    def __init__(self, parts, dims, v, axis=None, w=1):
        """v has total chance 1. w is the number in front, used only by + - and *."""
        self.parts, self.dims, self.axis, self.w = tuple(parts), [int(d) for d in dims], axis, w
        D = prod(self.dims)
        self.v = np.asarray(v, complex).reshape((len(axis.vals), D, -1) if axis else (D, -1))

    def __repr__(self):
        r = self.v.shape[-1]
        names = ", ".join(p.name or repr(p) for p in self.parts)
        lines = [f"State: parts {names}, sizes {self.dims}, " + ("pure" if r == 1 else f"mixed, rank {r}")]
        if self.axis:
            a = self.axis
            vals = Qty(a.vals, a.dim) if a.dim and any(a.dim) else np.asarray(a.vals).tolist()
            lines += [f"  swept {a.name or 'values'}: {vals}"]
        return "\n".join(lines)

    @property
    def _b(self):
        """v as (len, D, r), len 1 without a list."""
        return self.v if self.axis else self.v[None]

    def _ax(self, p):
        if p.all in self.parts:
            raise PhysicsError(
                f"{_name(p)} shares its photons with other modes and has no place of its own in this state. Take it out"
                f" first, as in s.part({_name(p)}), with every other mode you need."
            )
        for twin in [x for x in self.parts if p.name and (p.kind, p.name) == (x.kind, x.name) and p not in self.parts]:
            raise PhysicsError(
                f"This state has a {p} with dim={twin.dim}, and the one asked about has dim={p.dim}: with another size it"
                " is another part. Make it once and use that one in both places, or give both the same size."
            )
        if p not in self.parts:
            raise PhysicsError(
                f"This state has no {_name(p)}. Its parts are {_names(self.parts)}: join a state of it with *, or, if you"
                " re-ran the cell that made it, run the cells after it again."
            )
        return self.parts.index(p)

    def _used(self, g):
        """Which of the shared modes of part g this state speaks about."""
        out = {p.k for p in self.parts if p.all == g}
        for i in [i for i, p in enumerate(self.parts) if p == g]:
            full = _pop(self._b, self.dims, i).max(0) > TAIL
            out |= self.parts[i].on | set(np.flatnonzero(shells(len(g.modes), self.dims[i])[0][full].any(0)).tolist())
        return out

    def _pack(self):
        """This state with all its pieces of modes that share photons, single ones or sets, as one part each."""
        for g in dict.fromkeys(p.all or p for p in self.parts if p.all or p.modes):
            at_ = [i for i, p in enumerate(self.parts) if g in (p, p.all)]
            if len(at_) == 1 and self.parts[at_[0]] == g:
                continue
            n, rest = len(g.modes), [d for i, d in enumerate(self.dims) if i not in at_]
            # the photons in each mode, for every combination of the pieces' levels
            each = [
                np.outer(np.arange(d), np.eye(n, dtype=int)[p.k]) if p.all else shells(n, d)[0]
                for p, d in ((self.parts[i], self.dims[i]) for i in at_)
            ]
            occ = reduce(lambda a, b: (a[:, None] + b).reshape(-1, n), each)
            v = np.moveaxis(self._b.reshape(len(self._b), *self.dims, -1), [i + 1 for i in at_], range(1, len(at_) + 1))
            v = v.reshape(len(v), len(occ), -1)
            held = [np.bincount(occ.sum(1), x) for x in _pop(v, [len(occ)], 0)]
            size(g, g.most + 1, np.max(held, 0), 1e-6 if self.v.shape[-1] == 1 else 1e-4)
            new, ok = np.zeros((len(v), g.dim, v.shape[-1]), complex), occ.sum(1) <= g.most
            np.add.at(new, (slice(None), [shells(n, g.dim)[1][x.tobytes()] for x in occ[ok]]), v[:, ok])
            new = np.moveaxis(new.reshape(len(new), g.dim, *rest, self.v.shape[-1]), 1, at_[0] + 1)
            parts = [p for p in self.parts if g not in (p, p.all)]
            parts.insert(at_[0], g.only(self._used(g)))
            rest.insert(at_[0], g.dim)
            self = State(parts, rest, new, self.axis, self.w)._norm()
        return self

    def _out(self, parts):
        """This state with each of these modes that share photons as a part of its own."""
        s = self
        for g in dict.fromkeys(p.all for p in parts if p.all in self.parts):
            s = s._split(g, [p.k for p in parts if p.all == g])
        return s

    def _split(self, g, ks):
        """This state with the shared modes ks of part g as parts of their own, and after them one part with a level for
        each way the other modes hold photons."""
        i = self._ax(g)
        occ, r = shells(len(g.modes), self.dims[i])[0], self.v.shape[-1]
        full = np.flatnonzero(_pop(self._b, self.dims, i).max(0) > 0)
        ways, way = np.unique(np.delete(occ[full], ks, 1), axis=0, return_inverse=True)
        d, way = [g.most + 1] * len(ks), way.ravel()
        to = np.ravel_multi_index(occ[full][:, ks].T, d)
        v = np.moveaxis(self._b.reshape(len(self._b), *self.dims, r), i + 1, 1)
        new = np.zeros((len(v), prod(d), len(ways), *v.shape[2:]), complex)
        new[:, to, way] = v[:, full]
        new = np.moveaxis(new, [1, 2], [i + 1, i + 2])
        rest = Part(None, len(ways), "rest")
        rest.ways, rest.holds = ways, [m for m in g.modes if m.k not in ks]  # what its levels are, for pictures
        parts = [*self.parts[:i], *(g.modes[k] for k in ks), rest, *self.parts[i + 1 :]]
        return State(parts, [*self.dims[:i], *d, len(ways), *self.dims[i + 1 :]], new, self.axis, self.w)

    def _for(self, o):
        """This state with single modes that share photons back among the others, when o acts on them."""
        for g in [p for p in o.parts if p.modes and p not in self.parts]:
            [self._ax(g.modes[k]) for k in touched(o, g)]
            return self._pack()
        return self

    def _spare(self, o, v):
        """Refuses o where it could take v, (len, D, r), past the photons that shared modes may hold: it is cut there."""
        for g in o.parts:
            if g.modes and rise(o, g):
                i = self._ax(g)
                n = shells(len(g.modes), self.dims[i])[0].sum(1)
                held = np.max([np.bincount(n, x) for x in _pop(v, self.dims, i)], 0)
                size(g, g.most + 1, np.append(np.zeros(rise(o, g)), held))

    def _sub(self, o):
        """The axes o acts on, its matrix there, and the list it and the state hold. Fermions bring every fermion
        along, for their signs."""
        [self._ax(p) for p in o.parts]
        fer = any(p.kind == "fermion" for p in o.parts)
        ax = [i for i, p in enumerate(self.parts) if p in o.parts or (fer and p.kind == "fermion")]
        m = mat(o, [self.parts[i] for i in ax], [self.dims[i] for i in ax])
        return ax, m, _one(self.axis, *sweeps(*(x.c for x in o.terms)))

    def _apply(self, o, v=None, pick=slice(None)):
        """The list this state and o hold, and o on v (this state's by default), term by term, each block on its
        own parts: never a matrix over all parts. pick: which value of o's list each entry of v takes."""
        [self._ax(p) for p in o.parts]
        _still(o)
        s, v = sweeps(*(x.c for x in o.terms)), self._b if v is None else v
        axis = _one(self.axis, *s)
        terms = (
            at(x.c, 0.0, s)[pick][:, None, None] * _chain(_blocks(x, self.parts, self.dims), v, self.dims)
            for x in o.terms
        )
        return axis, sum(terms, np.zeros_like(v))

    def _isherm(self, o):
        """Is o its own mirror (Hermitian) at these sizes? Tested on two random vectors, as no matrix is built."""
        u, w = np.random.default_rng(0).normal(size=(2, 1, len(self._b[0]), 2)).view(complex)
        a, b = (self._apply(o, x)[1] for x in (u, w))
        err = abs((u.conj() * b).sum((1, 2)) - (a.conj() * w).sum((1, 2)))
        return bool(
            np.all(err <= 1e-9 * np.linalg.norm(u) * (np.linalg.norm(a, axis=(1, 2)) + np.linalg.norm(b, axis=(1, 2))))
        )

    def _grow(self, o):
        """This state with room for o on its modes, the list it and o hold, and o times v.
        A mode, also one of fixed size, doubles until neither v nor o v has weight in its top levels (_wider)."""
        s, far, gates = self, self._far(o), any(f.gen is not None for x in o.terms for f in x.f)
        s._spare(o, s._b)
        while True:
            axis, w = s._apply(o)
            wider = s._wider(far, w)
            if wider is None:
                if gates and any(p.modes for p in o.parts):
                    [s._spare(Op([x]), s._apply(Op([x]))[1]) for x in o.terms]  # one by one: in a sum much may cancel
                # ponytail: a q.propagator in a sum or a product is not looked at
                if len(o.terms) == 1 and [f.name.rstrip("†") for f in o.terms[0].f] == ["propagator"]:
                    c, left = at(o.terms[0].c, 0.0, sweeps(o.terms[0].c)), (abs(w) ** 2).sum((1, 2))
                    g = next((p for p in o.parts if p.modes), None)
                    if g and np.min(left / (abs(c) ** 2 * (abs(s._b) ** 2).sum((1, 2)))) < 1 - 1e-6:
                        raise PhysicsError(f"This gate takes {_name(g)} past that number. Give a larger most.")
                return s, axis, w
            s = wider

    def _far(self, o):
        """By axis, how far o takes each mode that can grow up in one go, at least 2, and the size it needs (op.reach)."""
        ax = {self._ax(p): p for p in o.parts}
        far = {i: reach(o, p) for i, p in ax.items() if p.kind == "mode" and not p.modes}
        return {i: (max(2, up), least) for i, (up, least) in far.items()}

    def _wider(self, far, v):
        """This state with each mode of far, from _far, doubled where this state or v fills one of as many top levels as
        o can leap over, or None when none is. A mode of fixed size grows too: __rmul__ checks it and cuts it back."""
        dims = list(self.dims)
        for i, (up, least) in far.items():
            if dims[i] < least or _top(self._b, self.dims, i, up) or _top(v, self.dims, i, up):
                dims[i] = max(2 * dims[i], least)
        if dims == self.dims:
            return None
        if max(dims) > CAP:
            p = self.parts[int(np.argmax(dims))]
            raise PhysicsError(
                f"This needs more than {CAP} levels of {_name(p)}. Use a smaller value, or put it in H and use q.run."
            )
        return State(self.parts, dims, self._to(self.parts, dims), self.axis, self.w)

    def _expv(self, x):
        """e^x on this state by Taylor steps on x's terms, never as a matrix, or None when x is so large that this would
        take too long. A mode doubles while its top levels fill, as in _grow."""
        far, s, left = self._far(x), self, 1.0
        while left > 0:
            flat, rest = {}, []  # terms made of bands, added up as diagonals of the whole state, and the others
            for t in x.terms:
                c, bs = at(t.c, 0.0, [])[0], [(ks, band(b)) for ks, b in _blocks(t, s.parts, s.dims)]
                b = _join(bs, s.dims)
                if b is None:
                    rest.append((c, bs))
                else:
                    flat[b.k] = flat.get(b.k, 0) + c * b.v
            nu = sum(abs(c) * _most(bs) for c, bs in rest) + np.max(sum(map(abs, flat.values())), initial=0)
            if nu * left > 3e4:  # a big phase: the eigh matrix does it at once
                return None
            D = len(s._b[0])
            flat = {k: b for k, b in flat.items() if abs(k) < D}  # a longer leap leaves this size: _wider sees to it
            flat = [(slice(max(0, -k), D - max(0, k)), slice(max(0, k), D - max(0, -k)), b) for k, b in flat.items()]
            flat = [(to, at_, b[to]) for to, at_, b in flat]
            while left > 0:
                h, w = min(left, 8 / max(nu, 1e-300)), s._b.astype(complex)  # 8: e^8 rounding errors are still 1e-13
                v, k, most = w.copy(), 0, 1.0
                while most > 1e-17:  # most: what the k-th term can be, (h nu)^k / k!
                    k, y = k + 1, np.zeros(w.shape, complex)
                    for to, at_, b in flat:
                        y[:, to] += b * w[:, at_]
                    for c, bs in rest:
                        y += c * _chain(bs, w, s.dims)
                    w, most = y, most * h * nu / k
                    w *= h / k
                    v += w
                s._spare(x, v)
                wider = s._wider(far, v)
                if wider is not None:
                    s = wider
                    break
                s, left = State(s.parts, s.dims, v, s.axis, s.w), left - h
        return s

    def _to(self, parts, dims):
        """v, (len, D, r), with its parts in this order and padded with zeros to these sizes. The only place that
        reorders parts: two fermions that change places give a sign (-1)^(n_i n_j)."""
        ax = [self._ax(p) for p in parts]
        t = self._b.reshape(len(self._b), *self.dims, -1).transpose(0, *[i + 1 for i in ax], len(ax) + 1)
        for a, b in combinations([k for k, i in enumerate(ax) if self.parts[i].kind == "fermion"], 2):
            if ax[a] > ax[b]:
                shape = [1] * t.ndim
                shape[a + 1] = shape[b + 1] = 2
                t = t * np.array([[1, 1], [1, -1]]).reshape(shape)
        t = np.pad(t, [(0, 0)] + [(0, d - n) for d, n in zip(dims, t.shape[1:])] + [(0, 0)])
        return t.reshape(len(t), -1, t.shape[-1])

    def _norm(self):
        self.v = np.array([total(x) for x in self._b]).reshape(self.v.shape)  # entry by entry along a list
        return self

    def _ok(self, *tol):
        """This state, refused when one of its parts can't be in it, as identical spins in two j at once."""
        for p in self.parts:
            if hasattr(p, "_allow"):
                p._allow(self, *tol)
        return self

    def _sum(self, o, sign):
        if isinstance(o, Number) and o == 0:  # sum() starts at 0
            return self
        if not isinstance(o, State):
            return NotImplemented
        if len(o.parts) != len(self.parts) or not all(p in o.parts for p in self.parts):
            raise PhysicsError(
                f"Only states on the same parts add up, not {_names(self.parts)} and {_names(o.parts)}. Join others with *."
            )
        if self._dm or o._dm:
            raise PhysicsError(f"+ adds kets. For a mixture give q.state(0.3*a.rho + 0.7*b.rho, {_names(self.parts)}).")
        if self.v.shape[-1] > 1 or o.v.shape[-1] > 1:
            raise PhysicsError("Only pure states add up. One of these is mixed: add them before the noise.")
        axis = _one(self.axis, o.axis)
        dims = [max(d, o.dims[o._ax(p)]) for p, d in zip(self.parts, self.dims)]
        v = np.reshape(self.w, (-1, 1, 1)) * self._to(self.parts, dims)
        v = v + sign * np.reshape(o.w, (-1, 1, 1)) * o._to(self.parts, dims)
        n = np.sqrt((abs(v) ** 2).sum((1, 2)))  # the true length goes to w, so the next + weighs this sum right
        if not n.min() > 1e-10:
            raise PhysicsError("There is nothing left: these states cancel out. Add states that do not cancel.")
        return State(self.parts, dims, v / n[:, None, None], axis, n if axis else n[0])._ok()

    def __add__(self, o):
        return self._sum(o, 1)

    __radd__ = __add__

    def __sub__(self, o):
        return self._sum(o, -1)

    def __neg__(self):
        return -1 * self

    def __truediv__(self, o):
        return self * (1 / o)

    def __mul__(self, o):
        if isinstance(o, Number):  # a weight for a sum: c.ket(0) + 1j * c.ket(1)
            return State(self.parts, self.dims, self.v, self.axis, self.w * o)
        if isinstance(o, Op):
            raise PhysicsError("A gate or an operator goes first, as in A.h * psi.")
        if not isinstance(o, State):
            return NotImplemented
        for p in o.parts:
            if p in self.parts and not p.modes:
                raise PhysicsError(f"{p} is in both states. * joins different parts; use + to add states.")
            for k in self._used(p.all or p) & o._used(p.all or p) if p.all or p.modes else ():
                raise PhysicsError(
                    f"{_name((p.all or p).modes[k])} is in both states. * joins different parts; use + to add states."
                )
        axis = _one(self.axis, o.axis)
        v = np.einsum("...ik,...jl->...ijkl", self._b, o._b)
        v = v.reshape(len(v), -1, v.shape[-2] * v.shape[-1])
        s = State(self.parts + o.parts, self.dims + o.dims, v, axis, self.w * o.w)
        return s._pack() if any(p.modes for p in s.parts) else s

    __matmul__ = __mul__

    def __rmul__(self, o):
        if isinstance(o, Number):
            return self * o
        if not isinstance(o, Op):
            return NotImplemented
        self = self._for(o)
        x, s = o.terms[0] if len(o.terms) == 1 else None, None
        if x is not None and all(f.gen is not None for f in x.f) and not (_moves(x.c) or sweeps(x.c)):
            ax = [self._ax(p) for p in o.parts]
            big = np.prod([self.dims[i] for i in ax]) > GATE
            if big or any(self.parts[i].kind == "mode" for i in ax):
                s = self  # by steps on the state: a mode, which needs room, or a matrix too big to make
                for f in reversed(x.f):
                    s = s and s._expv(f.gen)
                if s is None and big:
                    raise PhysicsError(
                        "This gate turns too far to take in small steps, and its matrix is too big to make."
                        " Use a smaller value, or put it in H and use q.run."
                    )
        if s is not None:
            axis, v = s.axis, at(x.c, 0.0, [])[0] * s._b
        else:
            s, axis, v = self._grow(o)
        dims = [p.dim or d for p, d in zip(s.parts, s.dims)]
        for i in [i for i, d in enumerate(dims) if d < s.dims[i]]:  # a mode of fixed size must hold the answer
            for x in v:
                pop = np.moveaxis((abs(x) ** 2).sum(1).reshape(s.dims), i, 0).reshape(s.dims[i], -1).sum(1)
                size(s.parts[i], dims[i], pop / max(pop.sum(), 1e-300))
        v = v.reshape(len(v), *s.dims, -1)[(slice(None), *map(slice, dims))]
        n = np.sqrt((abs(v) ** 2).sum(tuple(range(1, v.ndim))))  # the length of o v goes to w, for a later +
        if not n.min() > 1e-10:
            raise PhysicsError(f"{o} leaves nothing of this state: that outcome has chance 0.")
        return State(s.parts, dims, v, axis, self.w * (n if axis else n[0]))._norm()._ok()

    __rmatmul__ = __rmul__

    def mean(self, o):
        """A number, or one per value of the list the state or o holds; a Qty when o has a unit. o acts term by term
        on v, with no matrix."""
        u = _unit(o) if isinstance(o, Op) else None
        return Qty(self._mean(o), u) if u else self._mean(o)

    def _mean(self, o, v=None, pick=slice(None)):
        """As mean, with no unit. v, (len, D, r): many states of these parts and sizes at once, pick as in _apply."""
        if not isinstance(o, Op):
            raise PhysicsError(f"mean takes an operator, such as A.z, you gave {o!r}.")
        self = self._for(o)
        axis, w = self._apply(o, v, pick)
        val = ((self._b if v is None else v).conj() * w).sum((1, 2))
        val = val.real if self._isherm(o) and np.all(abs(val.imag) <= 1e-9 * np.linalg.norm(w, axis=(1, 2))) else val
        return val[0] if axis is None and v is None else val

    def var(self, o):
        """As mean, in the unit squared."""
        v, u = self._mean(o.dag * o) - abs(self._mean(o)) ** 2, _unit(o)
        return Qty(v, tuple(2 * d for d in u)) if u else v

    def _front(self, parts):
        """Sizes of these parts, and v as a table per entry: a row for each of their levels, a column for all else."""
        s = self._out(parts)
        order = list(parts) + [p for p in s.parts if p not in parts]
        dims = [s.dims[s._ax(p)] for p in order]
        v, dims = s._to(order, dims), dims[: len(parts)]
        return dims, v.reshape(len(v), prod(dims), -1)

    def part(self, *parts):
        """The state of these parts alone: they move to the front, signs and all, and the rest is traced out.
        Few columns: an SVD drops the empty ones."""
        _twice(parts)
        if not parts:
            raise PhysicsError("part takes the parts to keep, as in psi.part(A).")
        dims, v = self._front(parts)
        u, s, _ = np.linalg.svd(v, full_matrices=False)
        k = (s**2 > 1e-14).any(0)
        return State(parts, dims, u[:, :, k] * s[:, None, k], self.axis)

    def measure(self, ops=None, shots=1000, seed=0, povm=None):
        """Counts, or a list of them, one per value of the list the state or the ops hold. One operator counts by its
        outcome, as 1.0, a list of them by all outcomes, as (1.0, -1.0). povm: a general measurement, one operator for
        each outcome, whose mean is its chance. The counts then go by place in that list."""
        one, s = isinstance(ops, Op), self
        ops = [] if ops is None else [ops] if one else list(ops)
        if not isinstance(shots, Integral) or isinstance(shots, bool) or shots < 0:
            raise PhysicsError(f"shots is a whole number, 0 or more, you gave {shots!r}.")
        for o in ops:
            if not isinstance(o, Op):
                raise PhysicsError(f"measure takes operators, such as A.z, you gave {o!r}.")
        if povm is not None:
            if ops:
                raise PhysicsError("measure takes ops or povm, not both. For one after the other, measure twice.")
            return self._povm(list(povm), shots, seed)
        for o in ops:
            s = s._for(o)._grow(o)[0]
        subs = [s._sub(o) for o in ops]
        if not all(_herm(m) for _, m, _ in subs):
            raise PhysicsError("Only an operator that is its own mirror (Hermitian) can be measured. Try o + o.dag.")
        axis, v = _one(s.axis, *(a for *_, a in subs)), s._b
        units = [_unit(o) for o in ops]
        out = [
            _counts(
                v[min(b, len(v) - 1)][None],
                s.parts,
                s.dims,
                [(ax, m if m.ndim == 2 else m[b], u) for (ax, m, _), u in zip(subs, units)],
                shots,
                seed,
            )
            for b in range(len(axis.vals) if axis else 1)
        ]
        out = [{k: n for (k,), n in x.items()} for x in out] if one else out
        return out if axis else out[0]

    def _povm(self, es, shots, seed):
        s = self
        for k, e in enumerate(es):
            if not isinstance(e, Op) or _unit(e):
                raise PhysicsError(
                    f"povm takes one operator with no unit for each outcome, as [0.8 * A.n, 1 - 0.8 * A.n]. Outcome {k} is"
                    f" {e!r}."
                )
            s = s._for(e)
            m = s._sub(e)[1]
            if not _herm(m) or np.linalg.eigvalsh(m).min() < -TOL:
                raise PhysicsError(
                    f"Outcome {k} of povm, {e}, has a chance below 0 in some state. Make it from any operator K as"
                    " K.dag * K."
                )
        x = np.random.default_rng(0).normal(size=(1, len(s._b[0]), 8)).astype(complex)
        if not es or abs(s._apply(sum(es) - 1, x)[1]).max() > TOL:  # no matrix over all parts, as in _isherm
            raise PhysicsError(
                "The outcomes in povm do not add up to 1, so some shots would show nothing. Add what is missing, as"
                " [E, 1 - E]."
            )
        axis = _one(s.axis, *sweeps(*(x.c for e in es for x in e.terms)))
        p = np.array([np.broadcast_to(s._mean(e), len(axis.vals) if axis else 1) for e in es]).real.clip(0)
        n = [np.random.default_rng(seed).multinomial(shots, q / q.sum()) for q in p.T]
        out = [{k: int(c) for k, c in enumerate(x) if c} for x in n]
        return out if axis else out[0]

    @property
    def rho(self):
        """The density matrix V V-dagger: (D, D), or (len, D, D) with a list. A mixture: q.state(0.3*a.rho + 0.7*b.rho, A)."""
        n, D = len(self._b), self.v.shape[-2]
        if n * D * D * 16 > MEM:
            raise PhysicsError(
                f"The density matrix of this state has {n * D * D:,} numbers, {n * D * D * 16 / 1e9:.0f} GB: more than"
                " fits in memory. mean, var, measure and part work on the state as it is, and part(A).rho is smaller."
            )
        m = self._b @ self._b.conj().swapaxes(1, 2)
        return m if self.axis else m[0]

    def wigner(self, part=None, x=None, p=None):
        """W(x, p) of one mode, (len p, len x), on linspace(-6, 6, 121) unless told otherwise. It adds up to 1.
        Of a qubit or spin j: W(theta, phi) on the ball, as s.wigner(S, theta, phi), (len phi, len theta), on 121
        angles 0 to pi and 121 angles 0 to 2 pi. Over the ball it adds up to sqrt(4 pi / (2j + 1)), as in QuTiP.
        Of spins.many(N): the same with j = N/2, the balls of every j added up."""
        return self._picture("wigner", part, x, p)

    def husimi(self, part=None, x=None, p=None):
        """Q(x, p) = <alpha|rho|alpha> / pi of one mode, as wigner. Of a qubit or spin j: the chance to find it
        pointing to (theta, phi), 0 to 1. Over the ball it adds up to 4 pi / (2j + 1), as QuTiP's spin_q_function."""
        return self._picture("husimi", part, x, p)

    def wave(self, part, x):
        """The wave function of one mode, (len x), at these x, the x of c.x. Of two, as s.wave((c, d), (x, y)):
        (len y, len x). Its abs()**2 adds up to 1. A mixed state has none, nor has a mode that is tied to others."""
        parts, xs = (list(part), x) if isinstance(part, (list, tuple)) else ([part], [x])
        _twice(parts)
        if not parts or any(p.kind != "mode" or p.modes for p in parts):
            raise PhysicsError(f"wave is for modes, as in s.wave(c, x) with c = q.mode(). You gave {_names(parts)}.")
        if not hasattr(xs, "__len__") or len(xs) != len(parts):
            raise PhysicsError("wave takes one list of x for each mode, as in s.wave((c, d), (x, y)).")
        xs = [_line(a, "wave") for a in xs]
        dims, v = self._front(parts)
        w = v[
            range(len(v)), :, (abs(v) ** 2).sum(1).argmax(1)
        ]  # pure and not tied: all columns are one, times a number
        w = w / np.linalg.norm(w, axis=1, keepdims=True)
        seen = (abs(np.einsum("nd,ndr->nr", w.conj(), v)) ** 2).sum(1)
        if (seen < (1 - 1e-7) * (abs(v) ** 2).sum((1, 2))).any():
            raise PhysicsError(
                f"{_names(parts)} has no wave function here: the state is mixed, or ties it to its other parts. Use"
                " wigner, or wave with all the modes that are tied."
            )
        w = w.reshape(-1, *dims)
        for d, a in zip(dims, xs):
            w = np.tensordot(w, _waves(d, a), (1, 0))
        w = w.transpose(0, *range(len(dims), 0, -1))
        return w if self.axis else w[0]

    def _picture(self, how, part, x, p):
        if part is None or a_part(part).modes:
            part = _only(self.parts if part is None else [part], how)
        ball, vs = part.kind in BALL, self.part(part)._b
        grid = (np.linspace(0, np.pi, 121), np.linspace(0, 2 * np.pi, 121)) if ball else (np.linspace(-6, 6, 121),) * 2
        x, p = (g if a is None else _line(a, how) for a, g in zip((x, p), grid))
        if ball:
            w = np.array([(_balls if part.kind == "ensemble" else _ball)(v, how, x, p) for v in vs])
        else:
            w = [getattr(_core, how)(pack(v), *v.shape, pack(x, F), pack(p, F), "auto") for v in vs]
            w = np.array([unpack(a, F, (len(p), len(x))) for a in w])
        return w if self.axis else w[0]

    def plot(self):
        from . import plot  # here, so that import qlay does not import matplotlib

        kinds = [q.kind for q in self.parts]
        if "mode" in kinds:
            return plot.wigner(self)
        return plot.bloch(self) if kinds == ["qubit"] else plot.bars(self)


def state(array, *parts):
    """A state from a vector or a density matrix. Checked, not rescaled: a slip under 1e-4 is repaired."""
    a = np.asarray(array, complex)
    if a.ndim == 2 and 1 in a.shape:
        a = a.ravel()
    _twice(parts)
    if a.ndim and parts and len(a) == whole(parts)[0].dim:
        parts = whole(parts)  # modes that share photons, as s.rho gives them
    dims, D = [q.dim for q in parts], len(a) if a.ndim else 0
    if dims.count(None) == 1:
        dims[dims.index(None)] = D // int(np.prod([d for d in dims if d]))
    if None in dims or int(np.prod(dims)) != D:
        raise PhysicsError(f"An array of shape {a.shape} does not fit parts of sizes {dims}. Give one size per part.")
    s = State(parts, dims, rho(a, TOL))._pack()
    s._dm = a.ndim == 2
    return s._ok()
