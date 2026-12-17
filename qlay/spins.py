"""Many identical spins-1/2 as one part (QuTiP calls it PIQS). docs/contract.md sections 1 and 8.

A state that stays the same when two spins change places needs only the levels |j, m>, about (N/2 + 1)^2 of them. Among
N spins each j is there many times over, and such a state is the same in every copy of it: it has no coherence between
two j. Noise on each spin by itself then acts on the levels as three jumps for each kind, to j, j - 1 and j + 1
(Chase and Geremia, PRA 78, 052101, 2008; Shammah et al., PRA 98, 063815, 2018).
"""

import numbers
from fractions import Fraction
from functools import cached_property
from math import comb, factorial, prod

import numpy as np

from . import check
from .check import PhysicsError
from .info import _dag, _levels, entropy, purity
from .op import Band, Noise, jump
from .parts import _bare, _Ladder, _one, _state, _swept, qubit
from .run import fits
from .state import TAIL, TOL, _pop

__all__ = ["many", "clebsch", "entropy", "purity"]


class many(_Ladder):
    """N qubits that are all alike, as one part. Level 0 has all of them in the ground state, with m = +N/2, as z is +1
    there on a qubit. So jz is the sum of z/2, n the sum of n and a the sum of a. j, m and copies hold one number for
    each level."""

    def __init__(self, N, name=None):
        # from about 1030 on copies passes the largest float
        if not isinstance(N, numbers.Integral) or isinstance(N, bool) or not 1 <= N <= 1000:
            raise PhysicsError(f"many takes a whole number of spins, 1 to 1000, you gave {N!r}.")
        self.N = int(N)
        self.j, self.m, self.copies = _levels(self.N)
        super().__init__(name, len(self.j), "ensemble")

    @cached_property
    def a(self):
        return _one(self, "a", lambda d: Band(1, np.sqrt((self.j + self.m) * (self.j - self.m + 1))[:d]))

    @cached_property
    def n(self):
        return _one(self, "n", lambda d: Band(0, self.N / 2 - self.m[:d]))

    @cached_property
    def jz(self):
        return _one(self, "jz", lambda d: Band(0, self.m[:d]))

    jp = property(lambda self: self.a)
    jm = property(lambda self: self.a.dag)
    jx = cached_property(lambda self: (self.jp + self.jm) / 2)
    jy = cached_property(lambda self: (self.jp - self.jm) * -0.5j)

    def _allow(self, s, tol=TOL):
        """Refuses a state s of this part and others that has two different j in superposition."""
        j = np.broadcast_to(self.j.reshape(-1, *[1] * (len(s.dims) - 1 - s.parts.index(self))), s.dims).ravel()
        size = lambda v: (abs(_dag(v) @ v) ** 2).sum((1, 2))  # noqa: E731  |v v†|^2
        across = size(s._b) - sum(size(s._b[:, j == x]) for x in np.unique(self.j))  # what rho holds between two j
        if across.max() > tol**2:
            raise PhysicsError(
                "This state is a superposition of two different j. Spins that are all alike can't be in one: add only"
                " levels of one j, or mix them, as q.state(0.5*a.rho + 0.5*b.rho, S). An operator of your own must not"
                " join two j either."
            )

    def _need(self, s, ops):
        """How many levels a run from state s takes: only the N + 1 of the largest j, where s is all there and nothing in
        ops can join two j."""
        keeps = all(
            f.name.rstrip("†") in ("a", "n", "jz") for o in ops for x in o.terms for f in x.f if self in f.parts
        )
        rest = _pop(s._b, s.dims, s.parts.index(self))[:, self.N + 1 :].sum(1).max()
        return self.N + 1 if keeps and rest <= TAIL else self.dim

    def _room(self, n, what):
        """Refuses a table of all levels by n that is too big to work with, before it is made."""
        if not fits(4 * self.dim * n):  # a mean or a run makes copies of it
            raise PhysicsError(
                f"With {self.N} spins, {what} takes {self.dim * n / 2**26:.2g} GB, past the limit of 0.25 GB. Use fewer"
                " spins."
            )

    def ket(self, k):
        """k spins up (excited) and the rest down, the same under any swap."""
        if not isinstance(k, numbers.Integral) or isinstance(k, bool) or not 0 <= k <= self.N:
            raise PhysicsError(f"From 0 to {self.N} of these spins can be up, you gave ket({k!r}). Pick one of those.")
        return super().ket(k)

    def dicke(self, j, m):
        """The level with this j and m. N/2 - m spins are up."""
        real = all(isinstance(x, numbers.Real) for x in (j, m))
        i = np.flatnonzero((self.j == j) & (self.m == m)) if real else ()
        if len(i) != 1:
            raise PhysicsError(
                f"{self.N} spins have j from {self.N / 2:g} down to {self.j[-1]:g} and m from -j to j, both in steps"
                f" of 1. You gave j = {j!r}, m = {m!r}."
            )
        return super().ket(int(i[0]))

    def coherent(self, theta, phi=0):
        """Every spin in cos(theta/2) |0> + exp(i phi) sin(theta/2) |1>. A list gives a swept state."""
        (th, ph), ax = _swept("A state", theta, phi)
        check._real([theta, phi], ["theta", "phi"])
        _bare(theta, "theta"), _bare(phi, "phi")
        k, half = np.arange(self.N + 1), th.real[:, None] / 2
        amp = np.sqrt([float(comb(self.N, i)) for i in k]) * np.cos(half) ** (self.N - k) * np.sin(half) ** k
        amp = amp * np.exp(1j * ph[:, None] * k)
        return _state(self, np.pad(amp, [(0, 0), (0, self.dim - self.N - 1)])[..., None], ax)

    def thermal(self, nth=None, T=None, w=None):
        """Every spin by itself in balance with a bath, as a qubit's thermal: where loss(k, thermal=nth) settles."""
        one = qubit(check._name(self)).thermal(nth, T, w)
        p, k = (abs(one._b) ** 2).sum(2), self.N / 2 - self.m
        p = self.copies * p[:, :1] ** (self.N - k) * p[:, 1:] ** k
        # where all levels are too many, the faintest go: together they are less than rounding
        keep = np.flatnonzero(p.max(0) > (0 if fits(4 * len(p) * self.dim**2) else 1e-16 / self.dim))
        self._room(len(p) * len(keep), "this thermal state")
        v = np.zeros((*p.shape, len(keep)), complex)
        v[:, keep, range(len(keep))] = np.sqrt(p[:, keep])
        return _state(self, v, one.axis)

    def loss(self, k, shared=False, thermal=0):
        """Each spin falls by itself at rate k. shared: all together, as into one cavity (superradiance)."""
        return self._each(shared, super().loss(k, thermal), 1, -1)

    def gain(self, k, shared=False):
        return self._each(shared, super().gain(k), -1)

    def dephase(self, k, shared=False):
        """Each spin loses its coherence as exp(-k t)."""
        return self._each(shared, super().dephase(k), 0)

    def count(self, k, eff=1, shared=False):
        """The loss of all spins together at rate k, seen as clicks. Needs shared=True: each spin alone can't be seen."""
        return self._seen(shared, "count", k, eff)

    def homodyne(self, k, phase=0, eff=1, shared=False):
        """The loss of all spins together at rate k, seen as a current. Needs shared=True, as count."""
        return self._seen(shared, "homodyne", k, phase, eff)

    def heterodyne(self, k, eff=1, shared=False):
        """The loss of all spins together at rate k, seen as two currents at once. Needs shared=True, as count."""
        return self._seen(shared, "heterodyne", k, eff)

    def _seen(self, shared, how, *args):
        if not _is(shared) and self.N > 1:
            raise PhysicsError(
                "A detector on each spin by itself would tell the spins apart, and here they are all alike. For one that"
                f" sees all of them together, as behind one cavity, add shared=True: {check._name(self)}.{how}(k,"
                " shared=True). It watches loss(k, shared=True). For one on each spin, use qubits."
            )
        return getattr(super(), how)(*args)

    def _each(self, shared, pieces, *qs):
        """The pieces as they are, which act on all spins together, or the same noise on each spin by itself: piece i
        adds qs[i] to m."""
        if _is(shared):
            return pieces
        to = (0, -1, 1) if self.N > 1 else (0,)
        return sum((jump(self._lone(q, d), L.rate) for L, q in zip(pieces, qs) for d in to), Noise())

    def _lone(self, q, d):
        """Noise s on each spin by itself, as it takes level (j, m) to (j + d, m + q): s is s+ for q = 1, sz for 0 and
        s- for -1. The square of each entry is a number of j times one of m."""
        self._room(self.dim, "noise on each by itself")
        J, j, m = self.N / 2, self.j, self.m
        h, y = np.maximum(j, 0.5), q * m  # j = 0 goes to j = 1 only: its other two entries are 0, with any h
        of_j = {
            0: (J + 1) / (2 * h * (h + 1)),
            -1: (J + j + 1) / (2 * h * (2 * h + 1)),
            1: (J - j) / (2 * (j + 1) * (2 * j + 1)),
        }[d]
        of_m = {
            0: (j - y) * (j + y + 1) if q else m**2,
            -1: (j - y) * (j - y - 1) if q else (j - m) * (j + m),
            1: (j + y + 1) * (j + y + 2) if q else (j + 1 - m) * (j + 1 + m),
        }[d]
        v = np.sqrt(of_j * of_m) * (np.sign(m) if q == d == 0 else 1)  # sz keeps the sign of m
        col = np.flatnonzero(v)
        j, m = j[col] + d, m[col] + q
        mat = np.zeros((self.dim, self.dim))
        mat[((J + 1) ** 2 - (j + 1) ** 2 + j - m).astype(int), col] = v[col]
        return _one(self, "_lone", lambda n: mat, None, q, d)


def _is(shared):
    if not isinstance(shared, (bool, np.bool_)):
        raise PhysicsError(
            f"shared is True or False, you gave {shared!r}. Give what else there is by name, as thermal=0.1."
        )
    return shared


def clebsch(j1, j2, j, m1, m2, m):
    """How much of |j1, m1>|j2, m2> is in |j, m>: 0 where the two can't add up to it."""
    for a, b in ((j1, m1), (j2, m2), (j, m)):
        if not all(isinstance(x, numbers.Real) and 2 * x % 1 == 0 for x in (a, b)) or (a - b) % 1 or abs(b) > a:
            raise PhysicsError(
                f"j is 0, 1/2, 1, ... and m goes from -j to j in steps of 1: you gave j = {a!r}, m = {b!r}."
            )
    if m1 + m2 != m or not abs(j1 - j2) <= j <= j1 + j2 or (j1 + j2 - j) % 1:
        return 0.0
    f = lambda *xs: prod(factorial(int(x)) for x in xs)  # noqa: E731
    s = Fraction(0)  # Racah's sum, in whole numbers: no rounding at any j
    for k in range(int(j1 + j2 - j) + 1):
        low = (k, j1 + j2 - j - k, j1 - m1 - k, j2 + m2 - k, j - j2 + m1 + k, j - j1 - m2 + k)
        if min(low) >= 0:
            s += Fraction((-1) ** k, f(*low))
    top = f(j1 + j2 - j, j1 - j2 + j, j2 - j1 + j, j1 + m1, j1 - m1, j2 + m2, j2 - m2, j + m, j - m)
    return float(np.sign(s)) * float(Fraction(top * int(2 * j + 1), f(j1 + j2 + j + 1)) * s * s) ** 0.5
