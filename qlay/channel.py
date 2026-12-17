"""What noise does to any state, as one map. docs/guide/channel.md has the order of every index."""

from functools import reduce
from math import factorial, prod
from numbers import Integral

import numpy as np

from . import check as chk
from .check import PhysicsError
from .fn import fn, sweeps
from .info import _copies, _levels
from .low import mat
from .op import NUM, Noise, Op, Part, Term, jump, op
from .parts import qudit
from .run import MEM, NOISE, _args, _flat, _fns, _hold, _op, _still, fits, run
from .state import State, _names, _twice, whole
from .units import Qty, si, split

__all__ = [
    *("Map", "kraus", "choi", "super", "pauli", "fidelity", "process", "unitarity", "distance"),
    *("liouvillian", "lindblad", "tomography", "random", "cliffords"),
]
TOL = 1e-4  # a slip smaller than this is repaired, as in q.state
BIG = 1100  # a table in one piece of this size takes q.propagator a few seconds. From there on a run does better


class Map:
    """What happens to a state, whatever the state is. m * state applies it, m * n is n first and then m, and m ** 3 is
    three times m. Make one with q.propagator(H, t, noise=...), or from an array with kraus, choi, super or pauli."""

    __array_ufunc__ = None

    def __init__(self, parts, v):
        """v, (D*D, r), index (out, in): the V of the state that starts as sum |ii>/sqrt(D) when the map acts on the
        first of each pair. Its size is set here, so that total chance stays 1 to rounding."""
        self.parts, self.dims = tuple(parts), _sizes(parts)
        D = self._D = prod(self.dims)
        k = np.asarray(v, complex).T.reshape(-1, D, D)
        e, u = np.linalg.eigh(_sum(k))
        v = (k @ (u / e**0.5) @ u.conj().T).reshape(-1, D * D).T / D**0.5
        g = v.conj().T @ v
        s = np.diag(g).real
        if abs(g - np.diag(s)).max() < 1e-14:  # at right angles already, as from a table: no need for a slow SVD
            at = np.argsort(-s, kind="stable")[: (s > 1e-14).sum()]
            s = s[at] ** 0.5
            u = v[:, at] / s
        else:
            u, s, _ = np.linalg.svd(v, full_matrices=False)
            u, s = u[:, s**2 > 1e-14], s[s**2 > 1e-14]
        top = np.take_along_axis(u, np.argmax(abs(u).round(8), 0)[None], 0)
        self.v = u * (abs(top) / top) * s  # the largest number of each operator is real and above 0
        self._lawful()

    def _lawful(self):
        """Refuses a map that mixes what nature keeps apart, as q.state and info.random do for a state."""
        level = np.indices(self.dims).reshape(len(self.dims), -1)
        n = sum((x for x, p in zip(level, self.parts) if p.kind == "fermion"), np.zeros(self._D, int)) % 2
        odd = (n[:, None] != n).ravel()  # where K changes the number of fermions by an odd amount
        both = self.v[odd] @ self.v[~odd].conj().T  # the same, however the operators K are chosen
        if (abs(both) ** 2).sum() > 1e-12:
            raise PhysicsError(
                "This map mixes an even and an odd number of fermions, and nature never does. Each of its operators must"
                " change their number by an even amount, or each by an odd one. For any map at all, use qubits."
            )
        for x, p, d in zip(level, self.parts, self.dims):
            j = _levels(round(2 * d**0.5) - 2)[0][x] if p.kind == "ensemble" else x * 0
            if (abs(self.v[(j[:, None] != j).ravel()]) ** 2).sum() > 1e-12:
                raise PhysicsError(
                    "This map takes spins.many from one j to another, as noise on each spin by itself does, and a map"
                    " on their levels can't hold that. Follow one state with q.run, use noise with shared=True, or use"
                    " qubits."
                )

    def _gram(self, o):
        """tr(K†L) / D for each K of this map and L of another on the same parts. Identical spins count with all the
        copies of each level that they have (spins.many)."""
        c = _copies(self.parts, self.dims)
        return self.v.conj().T * np.tile(c * (self._D / c.sum()), self._D) @ o.v

    def __repr__(self):
        r = self.v.shape[1]
        return f"Map: parts {_names(self.parts)}, sizes {self.dims}, {r} Kraus operator{'s' * (r > 1)}"

    @property
    def kraus(self):
        """(r, D, D): operators K with rho -> sum K rho K†, the most likely first, each at right angles to the rest."""
        return self.v.T.reshape(-1, self._D, self._D) * self._D**0.5

    @property
    def choi(self):
        """(D*D, D*D): J[(out, in), (out', in')] = <out| map(|in><in'|) |out'>. Its trace is D."""
        _table(self._D)
        return self._D * self.v @ self.v.conj().T

    @property
    def super(self):
        """(D*D, D*D): the table with m.super @ rho.ravel() == (m * rho).ravel()."""
        return _swap(self.choi)

    @property
    def pauli(self):
        """(4^n, 4^n): R[i, j] = tr(P_i map(P_j)) / D, real, for parts with two levels. P runs over I X Y Z, the first
        part slowest: II IX IY IZ XI ..."""
        b = _paulis(self.parts)
        return (b.conj() @ self.super @ b.T).real / self._D

    @property
    def chi(self):
        """(4^n, 4^n): the map is sum chi[i, j] P_i rho P_j, with P as in pauli. Its trace is 1."""
        a = _paulis(self.parts).conj() @ self.v / self._D**0.5
        return a @ a.conj().T

    @property
    def stinespring(self):
        """(D*r, D): one W with W†W = 1 that takes the state to itself beside r levels of the outside world. The map is
        W rho W†, with the outside traced out."""
        return self.kraus.transpose(1, 0, 2).reshape(-1, self._D)

    def _on(self, parts):
        """This map on these parts, in this order. It leaves those it does not have alone."""
        order = [*self.parts, *(p for p in parts if p not in self.parts)]
        if order == list(parts) == list(self.parts):
            return self
        dims = _sizes(order)
        turn = State(order, dims, np.eye(prod(dims)))._to(parts, _sizes(parts))[0]  # signs of fermions and all
        k = turn @ np.kron(self.kraus, np.eye(prod(dims) // self._D)[None]) @ turn.T
        return Map(parts, k.reshape(len(k), -1).T)

    def _mix(self, _):
        p = _names(self.parts)
        raise PhysicsError(
            "Maps are not added up or multiplied by a number. A mixture is a sum of their tables, as in"
            f" channel.super(0.5 * m.super + 0.5 * n.super, {p})."
        )

    __add__ = __radd__ = __sub__ = __rsub__ = __truediv__ = _mix

    def __mul__(self, o):
        if isinstance(o, State):
            return self._act(o)
        if isinstance(o, NUM):
            self._mix(o)
        if not isinstance(o, (Map, Op)):
            return NotImplemented
        o = _map(o)
        parts = list(dict.fromkeys(self.parts + o.parts))
        a, b = self._on(parts), o._on(parts)
        if a.v.shape[1] * b.v.shape[1] > a._D**2:  # more products than one map can need
            return super(a.super @ b.super, *parts)
        return Map(parts, (a.kraus[:, None] @ b.kraus).reshape(-1, a._D**2).T)

    __matmul__ = __mul__

    def __rmul__(self, o):
        if isinstance(o, State):
            raise PhysicsError("A map goes first, as in m * psi.")
        if isinstance(o, NUM):
            self._mix(o)
        return _map(o) * self if isinstance(o, Op) else NotImplemented

    __rmatmul__ = __rmul__

    def __pow__(self, n):
        if not isinstance(n, Integral) or isinstance(n, bool) or n < 0:
            raise PhysicsError(f"A map is done a whole number of times, 0 or more: got {n!r}. Noise can't be undone.")
        return super(np.linalg.matrix_power(self.super, n), *self.parts)

    def _act(self, s):
        """The map on its parts of state s, which may have others, a swept list, and any order."""
        if any(p.all in s.parts for p in self.parts):  # on some of the modes that share photons: as operators there
            return kraus([op(k, *self.parts) for k in self.kraus]) * s
        for g in self.parts:
            s = s._for(g.n) if g.modes else s  # and a state of all those modes, each by itself
        order = [*self.parts, *(p for p in s.parts if p not in self.parts)]
        dims = [*self.dims, *(s.dims[s._ax(p)] for p in order[len(self.parts) :])]
        v = s._to(order, dims)
        w = np.einsum("kab,lbrc->larck", self.kraus, v.reshape(len(v), self._D, -1, v.shape[-1]), optimize=True)
        w = w.reshape(len(v), prod(dims), -1)
        if self.v.shape[1] > 1:  # no more columns than it needs
            u, x, _ = np.linalg.svd(w, full_matrices=False)
            w = (u * x[:, None])[:, :, (x**2 > 1e-14).any(0)]
        back = [dims[order.index(p)] for p in s.parts]
        w = State(order, dims, w if s.axis else w[0], s.axis)._to(s.parts, back)
        return State(s.parts, back, w, s.axis)._norm()


def _sizes(parts):
    """The size of each part, all of them fixed."""
    if not parts or not all(isinstance(p, Part) for p in parts):
        raise PhysicsError(f"Say which parts the map is on, last, as in kraus(ops, A, B). You gave {parts!r}.")
    _twice(parts)
    for p in parts:
        if p.dim is None:
            raise PhysicsError(
                f"A map needs to know its size, and {chk._name(p, parts)} has none. Give it one, as in q.mode(dim=10)."
            )
    return [p.dim for p in parts]


def _table(D):
    if not fits(D**4):
        raise PhysicsError(
            f"This table has {D * D:,} rows and takes {16 * D**4 / 2**30:.2g} GB, and 1 GB is the most. Use fewer levels."
            " q.run, m.kraus and m * state need no table."
        )


def _swap(x):
    """choi to super, and back: J[(out, in), (out', in')] = S[(out, out'), (in, in')]."""
    D = round(len(x) ** 0.5)
    return x.reshape(D, D, D, D).transpose(0, 2, 1, 3).reshape(D * D, D * D)


def _sum(k):
    """sum K†K."""
    k = k.reshape(-1, k.shape[-1])
    return k.conj().T @ k


def _paulis(parts):
    """(4^n, D*D): every product of I X Y Z on n parts, each as one row."""
    bad = [p for p, d in zip(parts, _sizes(parts)) if d != 2]
    if bad:
        raise PhysicsError(
            f"I X Y Z are for parts with two levels, and {chk._name(bad[0], parts)} has {bad[0].dim}."
            " Use kraus, choi or super."
        )
    _table(2 ** len(parts))
    one = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    return reduce(np.kron, [one] * len(parts)).reshape(4 ** len(parts), -1)


def _num(x, what):
    """x as an array of finite numbers."""
    if hasattr(x, "full"):
        raise PhysicsError(
            f"{what} takes an array, and this is a QuTiP object: give x.full(). A table of a map also needs its order"
            " turned round: docs/guide/channel.md, From QuTiP."
        )
    if isinstance(x, State):
        raise PhysicsError(f"{what} takes an array, and this is a state. To apply a map to a state, use m * state.")
    try:
        x = np.asarray(x, complex)
    except (TypeError, ValueError):
        raise PhysicsError(
            f"{what} takes an array of numbers, with rows of the same length. You gave {repr(x)[:60]}."
        ) from None
    return chk.finite(x, what)


def _array(x, parts, what):
    """x as a (D*D, D*D) array."""
    n, x = prod(_sizes(parts)) ** 2, _num(x, what)
    if x.shape != (n, n):
        raise PhysicsError(f"{what} on {_names(parts)} takes an array of shape {(n, n)}, you gave {x.shape}.")
    return x


def _keeps(k, hint=""):
    """Refuses operators K, (r, D, D), that do not keep total chance."""
    e = np.linalg.eigvalsh(_sum(k))
    e = e[np.argmax(abs(e - 1))]
    if abs(e - 1) > TOL:
        raise PhysicsError(
            f"This map does not keep total chance: it takes 1 to {e:.6g} for some state. The sum of K†K over its Kraus"
            f" operators must be the identity.{hint}"
        )


def _checked(J, parts, tol=TOL):
    """The Map of a choi array, if nature allows it."""
    D = round(len(J) ** 0.5)
    if abs(J - J.conj().T).max() > tol:
        raise PhysicsError(
            "This map gives states that are not their own mirror (Hermitian), so some chances would be complex. Check the"
            " array, and the order of its rows: docs/guide/channel.md shows it."
        )
    w, u = np.linalg.eigh((J + J.conj().T) / (2 * D))
    if w[0] < -tol:
        raise PhysicsError(
            f"This map gives a negative chance, {100 * w[0]:.3g}%, when it acts on one half of a pair. It is not"
            " completely positive, so nothing in nature does it."
        )
    k = (u * np.maximum(w, 0) ** 0.5).T.reshape(-1, D, D) * D**0.5
    turned = abs(_sum(k.transpose(0, 2, 1)) - np.eye(D)).max() < TOL
    _keeps(k, " It does with in and out swapped, the order QuTiP uses." if turned else "")
    return Map(parts, k.reshape(-1, D * D).T)


def kraus(ops, *parts):
    """The map rho -> sum K rho K†. ops: a list of matrices on these parts, or of operators such as 0.6 * A.x."""
    ops = list(ops) if isinstance(ops, (list, tuple, np.ndarray)) else [ops]
    parts = parts or tuple(dict.fromkeys(p for o in ops if isinstance(o, Op) for p in o.parts))
    dims = _sizes(parts)
    D = prod(dims)
    if any(sweeps(*_fns(o)) for o in ops if isinstance(o, Op)):
        raise PhysicsError(
            "This gate holds a list of values, and a map is one thing. Take them one at a time, as in"
            " [channel.fidelity(A.rx(x), A.x) for x in angles]."
        )
    k = [mat(o, parts, dims) if isinstance(o, Op) else _num(o, "kraus") for o in ops]
    bad = [x.shape for x in k if x.shape != (D, D)]
    if bad or not k:
        raise PhysicsError(
            f"kraus on {_names(parts)} takes a list of matrices of shape {(D, D)}, you gave"
            f" {f'one of shape {bad[0]}' if bad else 'none'}."
        )
    k = np.array(k)
    _keeps(k)
    return Map(parts, k.reshape(len(k), -1).T)


def choi(array, *parts):
    """The map with this Choi array, in the order of Map.choi."""
    return _checked(_array(array, parts, "choi"), parts)


def super(array, *parts):
    """The map with this table, in the order of Map.super."""
    return _checked(_swap(_array(array, parts, "super")), parts)


def pauli(array, *parts):
    """The map with this Pauli table, in the order of Map.pauli."""
    b, r = _paulis(parts), _array(array, parts, "pauli")
    return _checked(_swap(b.T @ r @ b.conj()) / 2 ** len(parts), parts)


def _map(x):
    """x as a Map: one already, or a gate."""
    if isinstance(x, Map):
        return x
    if isinstance(x, Op):
        return kraus(x)
    raise PhysicsError(f"This takes a map or a gate, you gave {x!r}. For a matrix, use kraus([matrix], A).")


def _pair(m, n):
    """Two maps on the same parts. A gate on fewer parts leaves the others alone."""
    a, b = _map(m), _map(n)
    big, small = (a, b) if len(a.parts) >= len(b.parts) else (b, a)
    if not set(small.parts) <= set(big.parts):
        raise PhysicsError(
            f"These act on different parts, {_names(a.parts)} and {_names(b.parts)}, so they can't be compared. If you"
            " re-ran the cell that makes a part, run the cells after it too."
        )
    return a._on(big.parts), b._on(big.parts)


def process(m, gate=None):
    """The process fidelity, 0 to 1: how well m does what gate does, or nothing at all without one, on one half of a
    pair. gate may be a map too."""
    m = _map(m)
    a, b = _pair(m, Map(m.parts, np.eye(m._D).reshape(-1, 1)) if gate is None else gate)
    return float(min(1, np.linalg.norm(a._gram(b), "nuc") ** 2))


def fidelity(m, gate=None):
    """The average gate fidelity, 0 to 1: how well m does what gate does, over all pure states."""
    if gate is not None and _map(gate).v.shape[1] > 1:
        raise PhysicsError("fidelity compares a map with a gate, and this one has noise. For two maps use process.")
    m = _pair(m, m if gate is None else gate)[0]
    D = _copies(m.parts, m.dims).sum()
    return float((D * process(m, gate) + 1) / (D + 1))


def unitarity(m):
    """1 for a gate, 0 when nothing of the state is left: how much of it stays pure, whatever gate is done."""
    m = _map(m)
    c, one = _copies(m.parts, m.dims), m.v.reshape(m._D, -1) * m._D**0.5
    D, mixed = c.sum(), one @ one.conj().T  # D times what it makes of the state that is all mixed
    return float(((abs(m._gram(m)) ** 2).sum() - c @ (abs(mixed) ** 2).sum(1) / D**3) / (1 - D**-2.0))


def distance(m, n):
    """The diamond distance, 0 to 2: the most that m and n can differ, on any state and beside any other system. The
    best guess of which of the two was done is right with chance 1/2 + distance/4."""
    a, b = _pair(m, n)
    D = a._D
    J = a.choi - b.choi
    size = abs(np.linalg.eigvalsh(J)).sum() / D
    if size < 1e-14:
        return 0.0
    # The answer is the largest |M|_1 over states rho, with M = (1 x sqrt(rho)) J (1 x sqrt(rho)). It is concave and, with
    # no part of rho at 0, smooth: so Newton steps, with mu log det(rho) to stay inside and mu going to 0. rho goes to
    # sqrt(rho) (1 + s) sqrt(rho). Every step also gives a bound from above, and the two must meet.
    rho, one, mu = np.eye(D, dtype=complex) / D, np.eye(D), 1.0
    for _ in range(300):
        e, u = np.linalg.eigh(rho)
        half, back = (u * e**0.5) @ u.conj().T, (u / e**0.5) @ u.conj().T
        k = np.kron(one, half)
        w, x = np.linalg.eigh(k @ (J / size) @ k)
        x = x.reshape(D, D, -1)
        g = np.einsum("oia,a,oja->ij", x, abs(w), x.conj())
        low, high = np.trace(g).real, np.linalg.eigvalsh(back @ g @ back)[-1]
        if high - low <= 1e-7 * high:
            return float(min(2, low * size))
        p, q = w > 1e-15, w < -1e-15
        if not fits(p.sum() * q.sum() * D * D):
            raise PhysicsError(
                f"The distance of maps on {D} levels with this many Kraus operators takes more than 1 GB. Use fewer parts,"
                " or process(m, n), which needs little."
            )
        t = np.einsum("oia,ojb->abij", x[:, :, p].conj(), x[:, :, q]).reshape(-1, D * D)
        c = (2 / (1 / w[p][:, None] - 1 / w[q])).ravel()
        h = (t.conj().T @ (c[:, None] * t)).reshape(D, D, D, D)
        h = (h + h.transpose(1, 0, 3, 2).conj()).reshape(D * D, D * D) + mu * np.eye(D * D)
        s, r = np.linalg.solve(h, np.stack([(g + mu * one).ravel(), rho.ravel()], 1)).T.reshape(2, D, D)
        s = s - r * (np.trace(rho @ s) / np.trace(rho @ r))
        s = (s + s.conj().T) / 2
        v = np.linalg.eigvalsh(s)
        rho = half @ (one + s * min(1, 0.9 / max(-v[0], 1e-9), 2 / max(v[-1], 1e-9))) @ half
        rho = (rho + rho.conj().T) / (2 * np.trace(rho).real)
        mu = mu / 10 if abs(v).max() < 1 else mu
    raise PhysicsError(f"The distance did not settle: it is between {low * size:.6g} and {high * size:.6g}.")


def _rates(H, jumps, parts, dims):
    """The table L of d rho/dt = L rho, with no unit: numbers per second when there is one."""
    D = prod(dims)
    ls = [mat(o, parts, dims) for o in jumps]
    h = -1j * mat(H, parts, dims) - sum(x.conj().T @ x for x in ls) / 2
    out, i = np.zeros((D, D, D, D), complex), np.arange(D)
    out[:, i, :, i] += h
    out[i, :, i, :] += h.conj()
    for x in ls:
        for a, b in zip(*np.nonzero(x)):
            out[a, :, b, :] += x[a, b] * x.conj()
    return out.reshape(D * D, D * D)


def liouvillian(H, noise=None, dim=None):
    """The whole table L of d rho/dt = L rho, (D*D, D*D), for rho.ravel(), with H's parts first. q.run never needs it."""
    _args(dim=dim)
    H, jumps = _op(H), _flat(noise, NOISE)
    _still("liouvillian", H, *jumps)
    if sweeps(*_fns(H, *jumps)):
        raise PhysicsError("liouvillian gives one table, so it takes no lists. Make one per value with a loop.")
    new = [p for o in jumps for p in o.parts]
    chk.herm(H), chk.units(H, None, jumps), chk.known(new, H, None, new)
    parts = list(dict.fromkeys([*H.parts, *new]))
    dims = [p.dim or dim for p in parts]
    if None in dims:
        p = parts[dims.index(None)]
        raise PhysicsError(f"{chk._name(p, parts)} has no size of its own, so give one: liouvillian(H, noise, dim=10).")
    D = prod(dims)
    _table(D)
    out = _rates(H, jumps, parts, dims)
    return Qty(out, (-1, 0)) if any(any(c.dim or ()) for c in _fns(H, *jumps)) else out


def lindblad(array, *parts):
    """(H, noise) of your own table L of d rho/dt = L rho, with rows as liouvillian has them, for q.run and q.steady. H has
    no trace, and no jump has one. The jumps are at right angles to each other, the fastest first."""
    parts = whole(parts)
    x, u = split(array)
    if any(u) and tuple(u) != (-1, 0):
        raise PhysicsError(f"lindblad takes a table of rates, as channel.liouvillian gives. This one is in {si(u)}.")
    x = _array(x, parts, "lindblad")
    D, most = round(len(x) ** 0.5), 1e-10 * abs(x).max()
    lost = np.eye(D).ravel() @ x
    if abs(lost).max() > most:
        raise PhysicsError(
            f"This table does not keep total chance: for some state it changes at rate {abs(lost).max():.3g}. In every column,"
            " the rows that are the diagonal of rho must add up to 0."
        )
    m = _swap(x)
    if abs(m - m.conj().T).max() > most:
        raise PhysicsError(
            "This table gives states that are not their own mirror (Hermitian), so some chances would be complex. Check the"
            " array, and the order of its rows: docs/guide/channel.md shows it."
        )
    # m is sum_k k k† over the jumps, as vectors, and g 1† + 1 g†, with g the matrix -i H - sum_k K†K / 2. With no part
    # of any jump along 1, the two come apart
    m = (m + m.conj().T) / 2
    one = np.eye(D).ravel() / D**0.5
    g = m @ one
    g = g - one * (one @ g) / 2
    m = m - np.outer(g, one) - np.outer(one, g.conj())
    g = g.reshape(D, D) / D**0.5
    unit, found = Qty(1, u) if any(u) else 1, []
    for at in _pieces(m):  # by itself, so that two jumps of one rate are not mixed
        for i, k, v in zip(at, *np.linalg.eigh(m[at[:, :, None], at[:, None, :]])):
            found += [(k[n], i, v[:, n]) for n in range(len(k)) if abs(k[n]) > 1e-3 * most]
    found.sort(key=lambda x: -x[0])
    if found and found[-1][0] < -most:
        raise PhysicsError(
            f"This table has a rate below 0, {found[-1][0]:.3g}, so it gives some state a negative chance. No fixed noise in"
            " nature does. A rate may fall below 0 for a while, as with a bath that remembers: then use bath.run, with the"
            " rate as a formula in q.t."
        )
    noise = Noise()
    for k, i, v in found:
        if k > 0:
            full = np.zeros(D * D, complex)
            full[i] = v * np.exp(-1j * np.angle(v[np.argmax(abs(v).round(8))]))
            noise += jump(op(full.reshape(D, D), *parts), k * unit)
    return op(0.5j * (g - g.conj().T), *parts) * unit, noise


def tomography(f, *parts):
    """The map that f does: f takes a State of these parts and gives a State, or a result. It is tried on D*D states, so
    f can be anything, such as a run with other parts in it, which are traced out."""
    parts = whole(parts)
    dims = _sizes(parts)
    D = prod(dims)
    _table(D)
    if any(p.kind == "ensemble" for p in parts):
        raise PhysicsError("tomography tries superpositions of all levels, and spins.many allows few. Use qubits.")

    def out(v):
        s = f(State(parts, dims, v))
        s = getattr(s, "last", s)
        if not isinstance(s, State) or s.axis:
            raise PhysicsError(f"tomography needs a function that gives one State for a State. This one gave {s!r}.")
        v = s.part(*parts)._to(parts, dims)[0]
        return v @ v.conj().T

    one, J = np.eye(D, dtype=complex), np.zeros((D, D, D, D), complex)  # J[out, in, out', in']
    for i in range(D):
        J[:, i, :, i] = out(one[i])
    for i in range(D):
        for j in range(i):  # |i><j| from two more states: |i> + |j> and |i> + i|j>
            both = out((one[i] + one[j]) / 2**0.5) + 1j * out((one[i] + 1j * one[j]) / 2**0.5)
            J[:, i, :, j] = both - (1 + 1j) / 2 * (J[:, i, :, i] + J[:, j, :, j])
            J[:, j, :, i] = J[:, i, :, j].conj().T
    v = np.random.default_rng(0).normal(size=(D, 2)).view(complex)[:, 0]
    v = v / np.linalg.norm(v)
    off = abs(np.linalg.eigvalsh(out(v) - np.einsum("aibj,i,j->ab", J, v, v.conj()))).sum() / 2
    if off > 10 * TOL:
        raise PhysicsError(
            f"This function is no map: on one more state it was off by {off:.2g}. For a mixture it must give the mixture"
            " of its answers, with no randomness. A step that picks one outcome and rescales does not."
        )
    return _checked(J.reshape(D * D, D * D), parts, 10 * TOL)


def random(*parts, rank=None, seed=0):
    """A random map with rank Kraus operators, D*D of them unless told otherwise, evenly among all maps (BCSZ)."""
    parts = whole(parts)
    n = prod(_sizes(parts)) ** 2
    rank = n if rank is None else rank
    if not isinstance(rank, Integral) or isinstance(rank, bool) or not 1 <= rank <= n:
        raise PhysicsError(f"rank is a whole number from 1 to {n}, the most a map here needs. You gave {rank!r}.")
    _args(seed=seed)
    return Map(parts, np.random.default_rng(seed).normal(size=(n, 2 * rank)).view(complex))


def cliffords(A):
    """The 24 gates on a qubit that turn x, y and z into each other, as a list of operators. The first does nothing."""
    if getattr(A, "kind", None) != "qubit":
        raise PhysicsError(f"cliffords takes one qubit, you gave {A!r}.")
    out = [np.eye(2)]
    for m in out:  # it grows until h and s give nothing new
        for g in (A.h, A.s):
            x = g.matrix() @ m
            x = x * np.exp(-1j * np.angle(x[0][abs(x[0]) > 0.5][0]))  # up to a phase, which nothing can see
            if not any(np.allclose(x, y) for y in out):
                out.append(x)
    return [op(m, A) for m in out]


def _pieces(m):
    """The groups of levels that table m ties together, as arrays (count, size), the smallest first: one for each size."""
    to, (i, j) = np.arange(len(m)), np.nonzero(m)
    while True:  # each level takes the lowest number among those it is tied to
        old, to = to, to.copy()
        np.minimum.at(to, i, old[j])
        np.minimum.at(to, j, old[i])
        to = to[to]
        if (to == old).all():
            break
    _, size = np.unique(to, return_counts=True)
    size = np.repeat(size, size)  # for each level, in the order of its group
    order = np.argsort(to, kind="stable")
    return [order[size == n].reshape(-1, n) for n in np.unique(size)]


def _each(f, m, pieces):
    """f on every piece of table m."""
    out = np.zeros_like(m)
    for k in pieces:
        at = k[:, :, None], k[:, None, :]
        out[at] = f(m[at])
    return out


def _exp(m):
    """e^m for a stack of tables. Weak noise beside a fast H stays, which op._expm would take for rounding. Halved until
    it is at most 1 in size, summed to m^19 / 19! in blocks of five powers, then squared back up."""
    one = np.eye(m.shape[-1])
    mean = np.trace(m, axis1=1, axis2=2)[:, None, None] / len(one)  # what a whole table turns and fades by is exact
    m = m - mean * one
    n = max(0, int(np.ceil(np.log2(max(abs(m).sum(-1).max(), 1e-300)))))
    if n > 30:  # rounding grows as 1e-16 * 2^n
        raise PhysicsError("H turns too often in this time to count every turn. Take a shorter t, and then m ** n.")
    p = [np.broadcast_to(one, m.shape), m / 2**n]
    for _ in range(4):
        p.append(p[-1] @ p[1])
    e = sum(p[j] / factorial(15 + j) for j in range(5))
    for k in (10, 5, 0):
        e = e @ p[5] + sum(p[j] / factorial(k + j) for j in range(5))
    for _ in range(n):
        e = e @ e
    return e * np.exp(mean)


def _root(m):
    """V with m = V V†, for a stack."""
    e, u = np.linalg.eigh(m)
    return u * np.sqrt(np.maximum(e, 0))[:, None]


def _follow(H, t, jumps, tol):
    """q.propagator with noise. People read 1 - F from a map, so noise far weaker than tol must be in it too."""
    new = [p for o in jumps for p in o.parts]
    chk.known(new, H, None, new)
    parts = list(dict.fromkeys([*H.parts, *new]))
    dims = _sizes(parts)
    D = prod(dims)
    _hold(parts, D**4, 10, "a map takes", 4 * MEM)  # ponytail: as if every column fills up. Weak noise needs fewer
    v, u = split(t)
    many, live = np.ndim(v) > 0, any(chk._live(c) for c in _fns(H, *jumps))
    ts = np.asarray(v, float) if many else np.unique([0.0, v])

    def few(most):
        if 16 * len(ts) * D**4 > most * MEM:
            raise PhysicsError(
                f"{len(ts)} maps on {D} levels may take {16 * len(ts) * D**4 / MEM:.2g} GB, and {most} GB is the most here."
                " Ask for fewer times."
            )

    few(4)
    chk.herm(H, ts), chk.units(H, t, jumps)
    [chk.rate(o.rate, "a noise rate", t) for o in jumps if hasattr(o, "rate")]
    for k in (k for k, p in enumerate(parts) if p.kind == "mode"):
        room = [d + (i == k) for i, d in enumerate(dims)]  # one level more, to see what H or the noise puts there
        top = np.indices(room)[k].ravel() == dims[k]
        for x in (x for o in (H, *jumps) for x in o.terms):
            m = abs(mat(Op([Term(fn(1), x.f)]), parts, room))
            if m[top][:, ~top].max() > 1e-12 * m.max():
                raise PhysicsError(
                    "H or the noise lifts a mode past its top level, so no map on its levels alone is true for every"
                    " state. Follow one state with q.run, or use q.qudit(d), which has no more than d levels."
                )
    if not live:
        rates = _rates(H, jumps, parts, dims)
        pieces = _pieces(rates)
        if pieces[-1].shape[1] <= BIG:

            def after(t):
                m = _swap(_each(_exp, rates * t, pieces)) / D
                k = _each(_root, (m + m.conj().T) / 2, _pieces(m))
                return Map(parts, k[:, (abs(k) ** 2).sum(0) > 1e-15])  # what is below is rounding

            return [after(t) for t in ts - ts[0]] if many else after(v)
    few(1)  # what a run keeps
    # It runs beside a copy of itself that stands still, from sum |ii>/sqrt(D). The columns of V at the end are the Kraus
    # operators. check=False: H and the noise are checked above, and only here may spins.many be in two j at once.
    two = State([*parts, qudit(D)], [*dims, D], np.eye(D) / D**0.5)
    ts = Qty(ts, u) if any(u) else ts
    r = run(H, ts, start=two, noise=jumps, tol=min(tol, 1e-9), method="exact", check=False)
    out = r._v[0] if many else [r.last]
    chk.out([s.v for s in out], tol)
    if not r._err.max() <= tol:
        raise PhysicsError(f"This map may be off by {r._err.max():.1e}, more than tol = {tol:g}. Take a shorter t.")
    out = [Map(parts, s._to(two.parts, two.dims)[0]) for s in out]
    return out if many else out[0]
