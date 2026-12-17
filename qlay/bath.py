"""Baths with a spectrum and a memory, and runs that keep what the bath remembers. docs/contract.md section 8.

The system feels a bath through an operator: H + o * B, or H + o.dag * B + B.dag * o for fermions. All that counts is
C(t) = <B(t) B(0)>, with S(w), how fast the bath takes up energy w, as its Fourier transform. For fermions there are two,
S1 for a particle that leaves the system with energy w and S2 for one that comes in with it. For the others S2(w) = S(-w).
A fit writes C1 as a sum of c exp(-v t), and the conjugate of C2 as a sum of d exp(-v t), with the same few v.
"""

import copy
import warnings
from functools import cached_property, partial
from math import prod
from numbers import Integral, Real
from time import perf_counter
from types import SimpleNamespace
from typing import NamedTuple
from weakref import WeakKeyDictionary

import numpy as np

from . import _core
from . import check as chk
from ._abi import C, F, pack, unpack
from .check import PhysicsError
from .fn import Fn, Sweep, _spline, at, data, fn, sweeps, t as time
from .low import _marks, mat, prog
from .op import Op, Prim, Term, _fit as _resize, jump
from .parts import HBAR_KB
from .result import Result, key
from .run import NOISE, TRACK, _flat, _fns, _levels, _op, _times, _v0, fits, run as _run, steady as _steady
from .state import State
from .units import Qty, split

__all__ = [
    "current",
    "custom",
    "drude",
    "exps",
    "jumps",
    "lorentz",
    "memory",
    "ohmic",
    "run",
    "shift",
    "steady",
    "table",
    "under",
]

GL = np.polynomial.legendre.leggauss(16)
MOST = 0.05  # a fit that misses the spectrum by more than this share of its peak is refused
MUCH = 0.01  # an answer that may be further off than this is refused. Between tol and this it comes with a warning
MAPS = 24  # ponytail: D^2 runs check a map with rates below 0, so D stops here; a batch in the core would go further
SLOW = 90  # seconds: a run by heom that takes longer says so first
HOW = ("heom", "redfield", "lindblad")
KEPT = WeakKeyDictionary()  # for each state of a run: what flows into its baths, and at the end also what they remember


class Modes(NamedTuple):
    """C1 = sum c exp(-v t), conj(C2) = sum d exp(-v t), plus flat: what is left at t = 0 only, as white noise."""

    v: np.ndarray
    c: np.ndarray
    d: np.ndarray
    flat: float = 0.0
    worst: float = 0.0  # the largest error of S, as a share of its peak
    miss: float = 0.0  # what fits are chosen by: that error near the bath's own energies, and the mean one further out


def _nodes(edges):
    """Points and weights of an integral over panels, 16 to a panel."""
    a, b = edges[:-1, None], edges[1:, None]
    return ((a + b) / 2 + (b - a) / 2 * GL[0]).ravel(), ((b - a) / 2 * GL[1]).ravel()


def _spec(m, w):
    """S1 and S2 of a sum of exponentials."""
    return 2 * np.real(np.array(m[1:3]) @ (1 / (m.v[:, None] - 1j * np.ravel(w)))).reshape(2, *np.shape(w)) + 2 * m.flat


def _sum(a, v, t):
    return np.exp(-np.multiply.outer(t, v)) @ a


class Env:
    """A bath. density(w), spectrum(w) and corr(t) show it, fit(n) makes it a sum of n exponentials, on(o) couples it."""

    def __init__(self, name, j, s, reach, mid=0.0, T=0, unit=False, fermi=False, poles=(), knots=None, modes=None):
        self.name, self._j, self._s, self._reach, self._mid, self._T = name, j, s, reach, mid, T
        self._unit, self._fermi, self._poles, self._knots, self._modes = unit, fermi, list(poles), knots, modes
        # poles: those of J below the real axis, each with its residue. knots: w of measured points, known only there
        self._of, self._doubt, self._stop, self._soft = None, 0.0, 0.0, None
        # of: the bath that this one is a fit of. doubt: the share of S that is not known. stop: how much of the peak is
        # left where measured points end. soft: S that dies out there, and no step, which is what fits follow

    def __repr__(self):
        m = self._modes
        return self.name + (f", {len(m.v)} exponentials, off by {m.worst:.1g} of its peak" if m and m.worst else "")

    def _in(self, x, dim, what):
        v, d = split(x)
        if any(d) and d != dim or any(d) != self._unit and np.any(v):
            raise PhysicsError(
                f"This bath has {'units' if self._unit else 'no units'}, so {what} needs"
                f" {'one too, as in ' + what + ' = 5*q.GHz or 1*q.ns' if self._unit else 'none'}. You gave {x!r}."
            )
        return np.asarray(v, float)

    def _out(self, y, p):
        y = y[()]
        return Qty(y, (p, 0)) if self._unit else y

    def density(self, w):
        """J(w), how strongly the bath is felt at energy w, whatever its temperature."""
        return self._out(np.real(self._j(self._in(w, (-1, 0), "w"))), -1)

    def spectrum(self, w):
        """S(w), the rate at which the bath takes up energy w; for w below 0 it gives it. For fermions two rows: how fast
        a particle of energy w comes in, and how fast it leaves."""
        a, b = np.real(self._s(self._in(w, (-1, 0), "w")))
        return self._out(np.array([b, a]) if self._fermi else a, -1)

    def corr(self, t):
        """C(t) = <B(t) B(0)>. For fermions two rows: <B.dag(t) B(0)> and <B(t) B.dag(0)>."""
        t = self._in(t, (1, 0), "t")
        a, b = self._corr(abs(t).ravel()).reshape(2, *t.shape)
        a, b = np.where(t < 0, a.conj(), a), np.where(t < 0, b, b.conj())
        return self._out(np.array([b, a]) if self._fermi else a, -2)

    def _corr(self, t):
        """C1 and conj(C2) at plain times from 0 on: S(w) exp(-i w t) / 2 pi added up over w."""
        if self._modes:
            return np.array([_sum(a, self._modes.v, t) for a in self._modes[1:3]])
        if self._knots is None:  # on two rays bent down from the real axis, where the wave dies out
            r, w = _nodes(self._reach * 2.0 ** np.arange(-60, 28))
            e = np.exp(-0.25j * np.pi)
            z, dz = self._mid + np.r_[r * e, -r / e], np.r_[w * e, w / e]
        else:
            many = int(np.diff(self._knots).max() * t.max(initial=0) / 10) + 1  # under 10 rad of wave to a panel
            k = self._knots
            z, dz = _nodes(
                np.unique(np.r_[(k[:-1, None] + np.diff(k)[:, None] * np.arange(many) / many).ravel(), k[-1]])
            )
        f, n = self._s(z) * dz, max(1, 2**22 // len(z))
        out = [np.exp(-1j * np.multiply.outer(t[i : i + n], z)) @ f.T for i in range(0, len(t), n)]
        out = np.concatenate(out or [np.zeros((0, 2))]).T
        for p, res in self._poles:  # those the rays passed on their way down
            if abs(p.imag) < abs(p.real - self._mid):
                out = out - 2j * np.pi * res * np.array(self._g(p))[:, None] * np.exp(-1j * p * t)
        far = abs(z - self._mid) > self._reach * 2.0**20
        if not self._knots is None or not len(t) or t.min() > 0 or abs(f[:, far].sum()) < 1e-6 * abs(f.sum()):
            return out / (2 * np.pi)
        return np.where(t == 0, np.inf, out / (2 * np.pi))  # a density that falls as 1/w has no finite C(0)

    def _g(self, w):
        """S1 / J and S2 / J at temperature T, for complex w."""
        x = np.asarray(w) - self._mid
        up = np.real(x) >= 0
        x = np.where(up, x, -x)
        y = np.exp(-x / self._T) if self._T else np.zeros_like(x)
        if self._fermi:
            return np.where(up, 1, y) / (1 + y), np.where(up, y, 1) / (1 + y)
        d = -np.expm1(-x / self._T) if self._T else 1.0
        return np.where(up, 2, -2 * y) / d, np.where(up, 2 * y, -2) / d

    def _gain(self, w):
        """S1 and S2 from J. At w = 0 the limit: J falls to 0 there and the number of quanta grows."""
        w = np.where(w == 0, 1e-12 * self._reach, w) if not self._fermi else np.asarray(w)
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            return np.array([self._j(w) * g for g in self._g(w)])

    def fit(self, n):
        """The bath as a sum of at most n exponentials in time, as method "heom" needs. Runs do this by themselves."""
        if not isinstance(n, Integral) or isinstance(n, bool) or n < 1:
            raise PhysicsError(f"fit takes a whole number of exponentials, as fit(4). You gave {n!r}.")
        have = [m for m in self._fits if len(m.v) <= n]
        if not have or have[-1].worst > MOST:
            good = next((len(m.v) for m in self._fits if m.worst <= MOST), None)
            off = f" miss this bath's spectrum by {100 * have[-1].worst:.2g}% of its peak" if have else " are too few"
            raise PhysicsError(f"{n} exponentials{off}. " + (f"Use fit({good}) or more." if good else self._poor()))
        e = self._as(have[-1])
        e._of = self._of or self
        return e

    def _poor(self):
        """Why no fit of this bath is good."""
        if self._doubt:
            return f"They follow corr to {100 * self._doubt:.1g}% of C(0). Closer points help, or smoother ones."
        if self._stop > 0.01:
            return f"Your points stop where the bath is still {100 * self._stop:.0f}% of its peak. Go on until it is near 0."
        return "No sum of up to 16 does better than 5%" + (": smooth the data." if self._knots is not None else ".")

    def _as(self, m):
        """This bath as the sum of exponentials m."""
        a = partial(_spec, m)
        j = (lambda w: a(w).sum(0)) if self._fermi else (lambda w: (a(w)[0] - a(w)[1]) / 2)
        return Env(self.name, j, a, self._reach, self._mid, self._T, self._unit, self._fermi, modes=m)

    @property
    def terms(self):
        """What exps makes this bath from: c and v of C(t) = sum of c exp(-v t), and hole for a fermion bath. What is left
        of C at t = 0 only is not in it."""
        if not self._modes:
            raise PhysicsError("This bath is no sum of exponentials yet. Use fit first, as env.fit(4).terms.")
        v, c, d, *_ = self._modes
        one = lambda c, v: (self._out(c[c != 0], -2), self._out(v[c != 0], -1))  # noqa: E731
        return (*one(d.conj(), v.conj()), one(c, v)) if self._fermi else one(c, v)

    @cached_property
    def _fits(self):
        """Sums of exponentials for this bath, longer and longer, each at most half as wrong as the one before."""
        if self._modes:
            return [self._modes]
        x, f, peak = self._grid
        if not f.any():
            return [Modes(*np.zeros((3, 0)))]
        f = f if self._soft is None else np.real(self._soft(self._mid + x))
        out, far = [], max(self._reach, self._T)
        for m in sorted([*self._pade(), *self._aaa(x / self._reach, f / peak, peak)], key=lambda m: len(m.v)):
            z, y, d = self._off(m)
            miss = (abs(d) / np.maximum(y, peak)).max()
            y, d = (y, d) if self._soft is None else self._off(m, 0, self._soft)[1:]
            d = (abs(d) / np.maximum(y, peak)).max(0)
            mean = ((d[1:] + d[:-1]) * np.diff(np.arctan(z / far))).sum() / (2 * np.pi)
            m = m._replace(worst=float(miss), miss=float(max(mean, d[abs(z) <= 3 * self._reach].max())))
            if m.miss < (out[-1].miss / 2 if out else 1):
                out = [o for o in out if len(o.v) < len(m.v)] + [m]
        return out

    def _off(self, m, band=0, s=None):
        """Where fit m is wrong: w - mid from far below to far above, close together at its poles, S there, and the error."""
        far, near = 100 * max(self._reach, self._T, band, abs(m.v).max(initial=0)), np.geomspace(0.02, 50, 30)
        z = np.geomspace(100 * self._reach, far, 60)
        z = np.r_[
            self._grid[0], z, -z, ((m.v.imag - self._mid)[:, None] + np.outer(m.v.real, np.r_[-near, 0, near])).ravel()
        ]
        z = np.unique(z[(abs(z) <= far) & (abs(z) >= 1e-5 * self._reach)])
        y = np.real((s or self._s)(self._mid + z))
        return z, y, _spec(m, self._mid + z) - y

    @cached_property
    def _grid(self):
        """Where fits are judged: w - mid on both sides, close together there and at each resonance, S there, and its
        peak. Slow noise that grows without end towards w = 0 does not count as the peak: there a share of S counts."""
        x = self._reach * np.geomspace(1e-5, 100, 300)
        near = np.geomspace(0.02, 50, 30)
        for p, _ in self._poles:
            a, b = abs(p.real - self._mid), abs(p.imag)
            x = np.r_[x, a + b * near, a - b * near, a]
        x = np.r_[x, abs(self._knots - self._mid)] if self._knots is not None else x
        x = np.unique(x[x > 1e-5 * self._reach])
        x = x[np.r_[True, np.diff(x) > 1e-6 * x[1:]]]
        x = np.r_[-x[::-1], x]
        f = np.real(self._s(self._mid + x))
        return x, f, f[:, abs(x) > 0.01 * self._reach].max()

    def _pade(self):
        """The poles of J, and n more for the temperature: its first ones (Matsubara's), or those that stand in for all of
        them (Pade's: Hu, Xu and Yan, J. Chem. Phys. 133, 101106 and 134, 244106). The rest is as good as white noise.
        """
        if not self._poles or not self._T:
            return
        ps, res, T = np.array([p for p, _ in self._poles]), np.array([r for _, r in self._poles]), self._T
        for n, pade in ((n, pade) for n in range(13) for pade in (True, False)):
            xi, eta = _xi(n, self._fermi) if pade else (np.pi * (2 * np.arange(n) + 2 - self._fermi), np.ones(n))
            g = lambda x: 0.5 + (0 if self._fermi else 1 / x) + (2 * eta * x / (x * x + xi * xi)).sum()  # noqa: E731
            g1 = np.array([g((p - self._mid) / T) for p in ps])  # 1 / (1 - e^-x), or 1 - f
            g1, g2 = (g1, 1 - g1) if self._fermi else (2 * g1, 2 * g1 - 2)
            g1, g2 = (g1, g2) if pade else self._g(ps)
            z = self._mid - 1j * xi * T
            with np.errstate(all="ignore"):
                r = self._j(z) * eta * T * (1 if self._fermi else 2)
            c, d = -1j * np.r_[res * g1, r], -1j * np.r_[res * g2, -r if self._fermi else r]
            v = 1j * np.r_[ps, z]
            if np.isfinite(c).all():
                flat = 0 if self._fermi else np.real(self._s(np.zeros(1))[0, 0]) / 2 - np.real(c / v).sum()
                yield Modes(v, c, d, float(flat) if flat > 1e-9 * abs(c / v).sum() else 0.0)

    def _aaa(self, x, f, peak):
        """Any other bath: a rational S, by the AAA method (Nakatsukasa, Sete and Trefethen, SIAM J. Sci. Comput. 40,
        A1494) on S1 and S2 at once, so that both share their poles. Its poles below the real axis are the v."""
        share = 1 / np.maximum(f, 1).max(0)
        fit, left, at_, n = np.repeat(f.mean(1, keepdims=True), len(x), 1), np.ones(len(x), bool), [], 0
        while n < 16 and left.sum() > len(at_) + 2:
            off = abs(f - fit).max(0) * share * left
            if off.max() < 1e-12:
                break
            i = int(np.argmax(off))
            at_ += [i] if self._fermi else [i, len(x) - 1 - i]  # in pairs, so that S2(w) = S1(-w) stays true
            left[at_] = False
            cau = 1 / (x[left, None] - x[at_])
            low = np.vstack([(y[left, None] - y[at_]) * cau * share[left, None] for y in f])
            u = np.linalg.svd(low, full_matrices=False)[2][-1]
            fit = f.copy()
            fit[:, left] = ((cau * u) @ f[:, at_].T / (cau @ u)[:, None]).T
            m = len(at_)
            e = np.block([[np.zeros((1, 1)), u[None]], [np.ones((m, 1)), np.diag(x[at_])]]).astype(complex)
            b, s = np.diag([0.0] + [1.0] * m), 0.0371 + 0.0117j  # any number that is no pole
            e = np.linalg.eigvals(np.linalg.solve(e - s * b, b))
            v = 1j * (s + 1 / e[np.argsort(-abs(e))][: m - 1])  # the zeros of the denominator: a pole p decays with i p
            v = v[v.real > 1e-6]
            v = v if self._fermi else _pairs(v)
            n = len(v)
            while len(v):
                g = 1 / (v - 1j * x[:, None])
                g = np.hstack([2 * g.real, -2 * g.imag]) * share[:, None]
                size = np.linalg.norm(g, axis=0)
                a = (np.linalg.lstsq(g / size, (f * share).T, rcond=1e-13)[0] / size[:, None]).T
                a = a[:, : len(v)] + 1j * a[:, len(v) :]
                high = abs(a / v).max(0)
                if high.max() < 100 * f.max():
                    yield Modes(self._reach * v + 1j * self._mid, *(self._reach * peak * a))
                    break
                i = v[np.argmax(high)]  # a pole that only cancels another: out, and the rest again
                v = v[(v != i) & (self._fermi | (v != i.conj()))]

    def on(self, o):
        """This bath felt through operator o: H + o * B, or H + o.dag * B + B.dag * o for a fermion bath."""
        return Coupling(self, o)


def _pairs(v):
    """Decays that come with their conjugates, as a real spectrum has them."""
    flat = abs(v.imag) <= 1e-6 * abs(v)
    up = v[~flat & (v.imag > 0)]
    return np.r_[v[flat].real, up, up.conj()]


def _xi(n, fermi):
    """The poles and weights of Pade's [n-1/n] sum for the number of quanta."""
    b = 2.0 * np.arange(1, 2 * n + 2) + (-1 if fermi else 1)

    def roots(b, k):  # the k positive ones, as 2 / eigenvalue
        e = 1 / np.sqrt(b[:-1] * b[1:])
        return 2 / np.linalg.eigvalsh(np.diag(e, 1) + np.diag(e, -1))[::-1][:k]

    x, z = roots(b[: 2 * n], n), roots(b[1 : 2 * n], n - 1) if n > 1 else np.zeros(0)
    w = [prod((z**2 - y * y) / (np.delete(x, i) ** 2 - y * y)) for i, y in enumerate(x)]
    return x, n * b[n] / 2 * np.array(w) if n else np.zeros(0)


def _num(name, x):
    v, d = split(x)
    if np.ndim(v) or isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v):
        raise PhysicsError(
            f"{name} is one number, you gave {x!r}. For several values, make one bath for each in a loop."
        )
    return float(v), d


def _args(T, free=(), **kw):
    """A bath's energies as plain numbers, its temperature as one too, and whether they had units. Those in free may be 0
    or below."""
    out = {n: _num(n, x) for n, x in kw.items()}
    for n, (v, d) in out.items():
        if d not in ((0, 0), (-1, 0)):
            raise PhysicsError(f"{n} is an energy or a rate, as 5*q.GHz. You gave {kw[n]!r}.")
        if n not in free and not (v > 0 or n == "k" and v == 0):
            raise PhysicsError(f"{n} must be {'0 or more' if n == 'k' else 'above 0'}, you gave {kw[n]!r}.")
    units = {any(d) for v, d in out.values() if v}
    T, d = _num("T", T)
    if T < 0:
        raise PhysicsError(f"A bath can't be below 0 K, you gave T = {chk._show(T, d)}. Use 0 or more.")
    if len(units) > 1 or T and any(d) != (True in units) or d not in ((0, 0), (-1, 0), (0, 1)):
        raise PhysicsError("Give every number of a bath a unit, as 5*q.GHz and T=20*q.mK, or give none of them one.")
    return [v for v, _ in out.values()], T / HBAR_KB if d == (0, 1) else T, True in units


def _boson(name, J, reach, T, unit, poles=(), knots=None):
    """A bath with density J, which is asked only where w has a real part of 0 or more."""

    def j(w):
        s = np.where(np.real(w) < 0, -1, 1)
        return s * J(s * np.asarray(w))

    e = Env(name, j, None, reach, 0.0, T, unit, poles=poles, knots=knots)
    e._s = e._gain
    return e


def ohmic(k, cut, s=1, T=0):
    """J(w) = k w (w / cut)^(s-1) exp(-w / cut): s = 1 is a plain resistor, below 1 more slow noise, above 1 less."""
    (cut,), T, unit = _args(T, cut=cut)
    for n, x, ok in (("k", k, lambda v: v >= 0), ("s", s, lambda v: v > 0)):
        v, d = _num(n, x)
        if any(d) or not ok(v):
            raise PhysicsError(
                f"{n} of an ohmic bath is a plain number {'0 or more' if n == 'k' else 'above 0'}: {x!r}."
            )
    J = lambda w: k * w * (w / cut) ** (s - 1) * np.exp(-w / cut)  # noqa: E731
    return _boson("ohmic bath", J, cut * max(1, s), T, unit)


def drude(k, cut, T):
    """J(w) = 2 k cut w / (w^2 + cut^2): noise that forgets as exp(-cut t). k is the reorganisation energy: how
    much the bath's energy drops as it settles around the system."""
    (k, cut), T, unit = _args(T, k=k, cut=cut)
    return _boson("drude bath", lambda w: 2 * k * cut * w / (w * w + cut * cut), cut, T, unit, [(-1j * cut, k * cut)])


def under(k, w0, width, T):
    """J(w) = 2 k w0^2 width w / ((w0^2 - w^2)^2 + width^2 w^2): a damped mode at w0. k is as for drude."""
    (k, w0, width), T, unit = _args(T, k=k, w0=w0, width=width)
    width *= 1 + 1e-4 * (
        abs(width / w0 - 2) < 1e-4
    )  # ponytail: at 2 w0 its two poles meet; a hair beside, J is the same
    a, ps = 2 * k * w0**2 * width, [-0.5j * width + s * np.sqrt(w0**2 - width**2 / 4 + 0j) for s in (1, -1)]
    res = [a / (2 * width**2 - 4 * (w0**2 - p * p)) for p in ps]
    J = lambda w: a * w / ((w0**2 - w * w) ** 2 + (width * w) ** 2)  # noqa: E731
    return _boson("under bath", J, w0 + width, T, unit, zip(ps, res))


def lorentz(k, w0, width, T, mu=0):
    """A fermion bath, as a metal lead: J(w) = k width^2 / ((w - w0)^2 + width^2), filled up to energy mu. k is the rate at
    which a particle of energy w0 leaves for the empty bath."""
    (k, w0, width, mu), T, unit = _args(T, ("w0", "mu"), k=k, w0=w0, width=width, mu=mu)
    J = lambda w: k * width**2 / ((w - w0) ** 2 + width**2)  # noqa: E731
    e = Env("lorentz bath", J, None, abs(w0 - mu) + width, mu, T, unit, True, [(w0 - 1j * width, 0.5j * k * width)])
    e._s = e._gain
    return e


def _curve(x, y, soft=False):
    """A smooth curve through measured points, 0 outside them; soft: there it fades as it did at the end."""
    c, long = data(x, y).args[2], (x[-1] - x[0]) / 3

    def f(w):
        out = np.where((w >= x[0]) & (w <= x[-1]), _spline(x, c, w), 0)
        for i, j, s in ((-1, -2, 1), (0, 1, -1)) if soft else ():
            fall, far = (y[j] - y[i]) / abs(x[i] - x[j]), np.maximum(s * (w - x[i]), 0)
            out = np.where(
                far > 0, y[i] * np.exp(-far / (min(y[i] / fall, long) if fall > 0 and y[i] > 0 else long)), out
            )
        return out

    return f


def _points(x, y, names, dims):
    """Two lists of measured points as plain numbers, and their units."""
    (x, dx), (y, dy) = split(x), split(y)
    x, y = np.asarray(x, float), np.asarray(y)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 4 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise PhysicsError(
            f"{names[0]} and {names[1]} are two lists of the same length, 4 or more finite numbers each. You gave shapes"
            f" {x.shape} and {y.shape}."
        )
    if np.any(np.diff(x) <= 0):
        raise PhysicsError(f"The values of {names[0]} must rise. Sort both lists by {names[0]}.")
    if (dx, dy) not in (((0, 0), (0, 0)), dims):
        raise PhysicsError(f"{names[0]} and {names[1]} need units that match, as {names[2]}, or none.")
    return x, y, any(dx)


def custom(w=None, density=None, t=None, corr=None, T=None, mu=None, spectrum=None):
    """Your own bath, from measured points: density J(w) at temperature T (with mu, a fermion bath), the whole spectrum S(w)
    on both sides of 0, or the correlation C(t) from t = 0 on."""
    given = [n for n, x in (("density", density), ("corr", corr), ("spectrum", spectrum)) if x is not None]
    if len(given) != 1 or (t if given == ["corr"] else w) is None or (T is None) == (given == ["density"]):
        raise PhysicsError("custom takes w with density and T, or w with spectrum, or t with corr.")
    if given == ["corr"]:
        x, y, unit = _points(t, corr, ("t", "corr", "t in q.ns and corr in q.GHz**2"), ((1, 0), (-2, 0)))
        if x[0] != 0:
            raise PhysicsError(f"corr starts at t = 0, where it is largest. You gave t from {x[0]:g}.")
        have = _esprit(x, np.asarray(y, complex))
        e = _exps("custom bath", have[-1], unit)
        e._fits, e._doubt = have, have[-1].worst
        return e
    x, y, unit = _points(
        w, density if given == ["density"] else spectrum, ("w", given[0], "both in q.GHz"), ((-1, 0),) * 2
    )
    if np.iscomplexobj(y) or y.min() < 0:
        raise PhysicsError(f"{given[0]} holds real numbers, 0 or more: a bath has no negative noise.")
    reach = abs(x[y > 1e-3 * y.max()]).max(initial=0) or abs(x).max()
    stop = max(y[-1], 0 if x[0] >= 0 else y[0]) / (y.max() or 1)
    if given == ["spectrum"]:
        s, soft = (lambda w, f=_curve(x, y, k): np.array([f(np.real(w)), f(-np.real(w))]) for k in (False, True))
        k = np.unique(np.r_[-x, 0, x])
        e = Env("custom bath", lambda w: (s(w)[0] - s(w)[1]) / 2, s, reach, unit=unit, knots=k)
        e._stop, e._soft = stop, soft
        return e
    (m,), T, u = _args(T, ("mu",), mu=mu or 0)
    if (T or m) and u != unit:
        raise PhysicsError("Give w, density, T and mu all a unit, or none of them one.")
    if mu is not None:
        k = np.unique(np.r_[x, m])
        e, soft = (
            Env("custom bath", _curve(x, y, s), None, abs(x - m).max(), m, T, unit, True, knots=k)
            for s in (False, True)
        )
        e._s, e._stop, e._soft = e._gain, stop, soft._gain
        return e
    if x[0] < 0:
        raise PhysicsError("density is given for w of 0 or more: below 0 the temperature decides.")
    if x[0] > 0:
        x, y = np.r_[0, x], np.r_[0, y]
    if y[0] > 0:
        raise PhysicsError("density must be 0 at w = 0. Slow noise belongs in the temperature, or in spectrum=.")
    e = _boson("custom bath", _curve(x, y), reach, T, unit, knots=np.r_[-x[:0:-1], x])
    e._stop, e._soft = stop, _boson("", _curve(x, y, True), reach, T, unit)._s
    return e


def exps(c, v, hole=None):
    """A bath whose C(t) is the sum of c exp(-v t). With hole=(c, v) it is a fermion bath: c, v for a particle that comes
    in, <B.dag(t) B(0)>, and hole for one that leaves, <B(t) B.dag(0)>."""
    ps = []
    for a, b in [(c, v)] + ([hole] if hole is not None else []):
        (a, da), (b, db) = (
            split(np.atleast_1d(x) if not isinstance(x, Qty) else Qty(np.atleast_1d(x.val), x.dim)) for x in (a, b)
        )
        a, b = np.asarray(a, complex), np.asarray(b, complex)
        if a.ndim != 1 or a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise PhysicsError("exps takes two lists of the same length, c and v, of finite numbers.")
        if (da, db) not in (((0, 0), (0, 0)), ((-2, 0), (-1, 0))):
            raise PhysicsError(
                "c is an energy squared and v a rate: give both units, as 0.1*q.GHz**2 and 1*q.GHz, or none."
            )
        if b.real.min() <= 0:
            raise PhysicsError(
                f"Each v needs a real part above 0, or the bath never forgets. You gave {b[b.real <= 0][0]:g}."
            )
        ps.append((a, b, any(da)))
    (a, b, unit), (a2, b2, u2) = ps[0], ps[-1]
    if unit != u2:
        raise PhysicsError("Give c, v and hole all a unit, or none of them one.")
    # C1 is <B(t) B.dag(0)>, and conj(C2) has the conjugates of what comes in
    u, i = np.unique(np.round(np.r_[b2, b.conj()] / abs(b).max(), 12), return_inverse=True)
    c1, d = np.zeros((2, len(u)), complex)
    np.add.at(c1, i[: len(b2)], a2), np.add.at(d, i[len(b2) :], a.conj())
    return _exps("exps bath", Modes(u * abs(b).max(), c1, d), unit, hole is not None)


def _exps(name, m, unit, fermi=False):
    return Env(name, None, None, abs(m.v).max(initial=0) or 1.0, unit=unit, fermi=fermi)._as(m)


def _esprit(t, y):
    """C(t) at points in time as few exponentials, by the ESPRIT method (Roy and Kailath, IEEE Trans. ASSP 37, 984): sums
    longer and longer, each at most half as wrong as the one before."""
    n = len(t)
    x = np.linspace(0, t[-1], n)
    if np.allclose(
        t, x, rtol=0, atol=1e-6 * x[1]
    ):  # even points stay as they are: a curve through them is a little off
        x, y = x[:: -(-n // 1000)], y[:: -(-n // 1000)]
    else:
        x = np.linspace(0, t[-1], min(max(n, 200), 1000))
        y = _spline(t, data(t, y).args[2], x)
    n, top, out, best, bad = len(x), abs(y).max(), [], 1.0, np.inf
    if not top:
        return [Modes(*np.zeros((3, 0)))]
    h = np.hstack([np.lib.stride_tricks.sliding_window_view(z, n - n // 2 + 1) for z in (y, y.conj())])
    u = np.linalg.svd(h, full_matrices=False)[0]
    for k in range(1, min(17, n // 2)):
        z = np.linalg.eigvals(np.linalg.lstsq(u[:-1, :k], u[1:, :k], rcond=None)[0])
        v = _pairs(-np.log(z[(abs(z) < 1) & (abs(z) > 1e-8)]) / x[1])
        for v in (v, _pairs(_spread(v))):
            high = np.zeros(1)
            while len(v):
                e = np.exp(-np.multiply.outer(x, v))
                c, d = np.linalg.lstsq(e, np.array([y, y.conj()]).T, rcond=1e-13)[0].T
                high = np.maximum(abs(c), abs(d))
                if high.max() < 100 * top:
                    break
                i = v[np.argmax(high)]  # a term that only cancels another: out, and the rest again
                v = v[(v != i) & (v != i.conj())]
            if not len(v):
                continue
            m = Modes(v, c, d)
            off, low = float(abs(e @ c - y).max() / top), _below(m)
            m, best, bad = (
                m._replace(worst=max(off, low), miss=max(off, low)),
                min(best, off),
                min(bad, low if off <= MOST else bad),
            )
            if m.worst < (out[-1].worst / 2 if out else 1):
                out = [o for o in out if len(o.v) < len(v)] + [m]
        if out and out[-1].worst < 1e-6:
            break
    if not out or out[-1].worst > MOST:
        raise PhysicsError(
            f"As given, corr has a spectrum that falls {100 * bad:.0f}% of its peak below 0, and no bath has that. C(t) is"
            " largest at t = 0, where it is real and above 0. Give closer points, up to where it has died out."
            if bad < np.inf
            else f"No sum of up to 16 exponentials follows corr to better than {100 * best:.0f}%. Give a smoother curve,"
            " closer points, or a curve that runs until it has died out."
        )
    return out


def _spread(v):
    """Decays that all but meet, set 2% apart: where two are one, C(t) holds t exp(-v t), and only a pair beside it can
    follow that."""
    v = v.copy()
    for i in range(len(v)):
        for j in range(i):
            if abs(v[i] - v[j]) < 0.01 * abs(v[i]):
                v[i], v[j] = (v[i] + v[j]) / 2 * np.array([1.01, 0.99])
    return v


def _below(m):
    """How far the spectrum of a sum of exponentials goes below 0, as a share of its peak."""
    x = np.geomspace(1e-3, 1e3, 61)
    w = (m.v.imag + np.outer(np.r_[-x, 0, x], m.v.real)).ravel()
    s = _spec(m, w)
    return float(max(0, -s.min()) / abs(s).max())


class Coupling:
    """A bath felt through an operator. It goes into bath.run and bath.steady as env."""

    def __init__(self, env, o):
        if not isinstance(o, Op) or not o.parts:
            raise PhysicsError(f"on takes an operator, as A.x or c.x. You gave {o!r}.")
        if any(x.c.dim and any(x.c.dim) for x in o.terms):
            raise PhysicsError(f"The bath holds the strength of the coupling, so {o} takes plain numbers with no unit.")
        self.env, self.op = env, o
        if env._fermi:
            ps = o.parts
            d = [p.dim or 4 for p in ps]
            if not all(hasattr(p, "n") for p in ps):
                raise PhysicsError(f"A fermion bath takes particles out of a fermion, as f.a. You gave {o}.")
            one = Op([Term(fn(1), x.f) for x in o.terms])
            m, n = mat(one, ps, d), mat(sum((p.n for p in ps[1:]), ps[0].n), ps, d)
            if abs(n @ m - m @ n + m).max() > 1e-9 * abs(m).max():
                raise PhysicsError(
                    f"A fermion bath needs the operator that takes one particle out of the system, as f.a. You gave {o}."
                )
        else:
            self._mirror()

    def _mirror(self, times=None):
        try:
            chk.herm(self.op, times)
        except PhysicsError:
            raise PhysicsError(
                f"A bath is felt through an operator that is its own mirror, as A.x or c.x. This one is not: {self.op}. Add"
                " its .dag to it, or use a fermion bath."
            ) from None

    def spectrum(self, w):
        """The rate at which the bath takes up energy w, as env.spectrum(w)."""
        return self.env.spectrum(w)

    def __repr__(self):
        return f"{self.env} on {self.op}"


# ---- what the engines need


def _pin(o, axes, b):
    """Operator o at entry b of the sweeps."""
    row = dict(zip(map(id, axes), np.unravel_index(b, [len(a.vals) for a in axes]))) if axes else {}

    def go(f):
        if f.op == "sweep":
            return Fn("num", (complex(f.vals[row[id(f.axis)]]),), f.dim)
        g = copy.copy(f)
        g.args = tuple(go(a) if isinstance(a, Fn) else a for a in f.args)
        if hasattr(f, "bell"):
            g.bell = tuple(map(go, f.bell))
        return g

    if not row:
        return o
    out = Op(Term(go(x.c), x.f) for x in o.terms)
    if hasattr(o, "rate"):
        out.rate = go(o.rate)
    return out


def _dense(m, P, c=1):
    """Matrix m on all parts, as an operator."""
    return Op([Term(fn(c), (Prim(tuple(P.parts), "op", partial(_resize, m, P.dims), tuple(P.dims)),))])


def _cut(o, P):
    """Operator o, each of its terms as the matrix it is at these sizes: so a product of two is that of what runs."""
    return Op(Term(x.c, _dense(mat(Op([Term(fn(1), x.f)]), P.parts, P.dims), P).terms[0].f) for x in o.terms)


def _moves(*os):
    return any(chk._live(c) for c in _fns(*os))


def _tab(o, P, ts):
    """Operator o at each time, (len(ts), D, D), or (1, D, D) when it stays fixed."""
    ts, out = np.asarray(ts if _moves(o) else [0.0], float), 0
    for x in o.terms:
        out = out + at(x.c, ts, [])[:, :1, None] * mat(Op([Term(fn(1), x.f)]), P.parts, P.dims)
    return out if len(o.terms) else np.zeros((1, P.D, P.D), complex)


def _core_run(P, H, jumps, ops, m, damp, links, x0, t=None, marks=None, keep=False):
    """Call the core on m coupled matrices: hier, or settle when t is None. links: rows (to, from, left, right, number), or
    two arrays, of the first four and of the number."""
    p = prog(H, jumps, ops, P.parts, P.dims, P.dims, [], () if t is None else t)
    p["norm"] = True
    if marks is not None:
        p["marks"] = pack(marks, F)
    if isinstance(links, list):
        links = np.array([x[:4] for x in links], "<i8").reshape(-1, 4), np.array([x[4] for x in links], complex)
    links = (links[0].tobytes(), pack(links[1], C))
    try:
        if t is None:
            return unpack(_core.settle(p, m, pack(damp, C), links, P.tol / 10)["x"], C, (m, P.D, P.D))
        r = _core.hier(p, m, pack(damp, C), links, pack(x0, C), pack(t, F), P.tol / 10, keep)
        P.err = r["err"]
    except _core.Fail as e:
        if "more than one steady state" in e.args[0]:
            raise PhysicsError(
                f"There is {e.args[0]}. Add noise to what keeps its state, or use bath.run with a start."
            ) from None
        deeper = any(x in e.args[0] for x in ("grow without end", " steps: try"))  # the rest is so at any depth
        what = "bath.steady" if t is None else "The run"
        raise (_Stuck if deeper else PhysicsError)(f"{what} could not finish: {e.args[0]}.") from None
    x1 = unpack(r["x1"], C, (len(t), P.D, P.D))
    x = r["x"]
    x = [unpack(y, C, (m, P.D, P.D)) for y in x] if isinstance(x, (list, tuple)) else unpack(x, C, (-1, m, P.D, P.D))
    return x1, np.asarray(x)


class _Stuck(PhysicsError):
    """The core gave up: too shallow a hierarchy may blow up where a deeper one does not."""


class _Big(_Stuck):
    """The hierarchy is too large to hold, and a deeper one is larger still."""


def _channels(c, m):
    """What bath c does to the system with fit m: (number of S, operator, its c, its v), one for each way in or out."""
    out = [(0, c.op, m.c, m.v), (1, c.op.dag, m.d.conj(), m.v.conj())][: 1 + c.env._fermi]
    return [(i, o, a[a != 0], v[a != 0]) for i, o, a, v in out]


def _best(P, c, env, tol, root=False):
    """The first fit of bath c that is right to tol, or else the longest, and how far it can move the answer. env is the
    bath, or with root the one that has the root of its spectrum. With a fixed H only the shift of the levels needs it.
    """
    m, still = next((m for m in env._fits if m.miss <= tol), env._fits[-1]), not _moves(P.H, c.op)
    off = _effect(P, c, m, env if root else None, still=still)
    if m.miss > MOST and off > MUCH:
        raise PhysicsError(
            f"{len(m.v)} exponentials miss this bath's spectrum by {100 * m.worst:.2g}% of its peak. {c.env._poor()}"
        )
    return m, off


def _turned(w, d, o):
    """The integral over w of d / (o - w), through the pole, for d known at points and straight in between."""
    x = w - np.asarray(o)[..., None]
    b = np.diff(d) / np.diff(w)
    a = np.log(np.maximum(abs(x), 1e-300))
    return -((d[:-1] - b * x[..., :-1]) * np.diff(a) + np.diff(d)).sum(-1)


def _effect(P, c, m, root=None, felt=np.inf, still=False):
    """How far the miss of fit m can move the state, to second order in the coupling. What S is off by at energy w counts
    as much as the system feels it, in the time of the run, while it moves at an energy o of its own: the worst o counts.
    felt: the largest mean of the operator squared."""
    if P.band is None:  # the energies at which the system moves: the spread of H, and how fast a drive changes it
        live = P.times is not None and _moves(P.H)
        ts = np.linspace(P.times[0], P.times[-1], min(1000, 2**24 // P.D**2 + 2)) if live else np.zeros(1)
        h = _tab(P.H, P, ts)
        e, d = np.linalg.eigvalsh(h), abs(h - h.mean(0)).max()
        P.band = (e[:, -1] - e[:, 0]).max() + (abs(np.diff(h, axis=0)).max() / (ts[1] - ts[0]) / d if live and d else 0)
        P.span = 1e6 / (P.band or 1) if P.times is None else P.times[-1] - P.times[0]
        if P.memory:  # an earlier run counts too: its errors are in the memory this one starts with
            P.band, P.span = max(P.band, P.memory.band), P.span + P.memory.span
    e, q = root or c.env._of or c.env, _tab(c.op, P, P.times if P.times is not None else [0.0])
    w, y, d = e._off(m, P.band + abs(c.env._mid))
    if c.env._fermi:
        y, d, size = y.sum(0), abs(d).sum(0), 1.0
    else:
        y, d, s = abs(y[0]), d[0] if still and root else abs(d[0]), np.linalg.eigvalsh(q)
        size = min(((s[:, -1] - s[:, 0]).max() / 2) ** 2, felt)
    if still and not root and not c.env._of:
        d = 0 * d  # _bloch takes S itself
    y, d = (y * y, d * (2 * y + d)) if root else (y, d + e._doubt * y)
    o = np.linspace(-1, 1, 41) * P.band + (-c.env._mid if c.env._fermi else 0)
    # after ten times the time it takes to settle at o, what went wrong before is forgotten
    t = 10 / np.maximum(size * (np.interp(o, w, y) + (0 if c.env._fermi else np.interp(-o, w, y))), 1e-300)
    t = np.minimum(t, P.span)
    if still and root:
        return float(4 * size * (abs(_turned(w, d, o)) * t).max() / (2 * np.pi))
    a, o = 2 / np.maximum(t, 1e-300)[:, None], o[:, None]
    f = 4 / a * np.diff(np.arctan((w - o) / a)) * np.maximum(d[1:], d[:-1])  # 4 sin(x t / 2)^2 / x^2, smoothed
    f = f.sum(1) + 4 * d[-1] / (w[-1] - o[:, 0]) + 4 * d[0] / (o[:, 0] - w[0])
    return float(4 * size * f.max() / (2 * np.pi))


def _apart(a, b):
    """The largest trace distance between two lists of states."""
    d = a - b
    return abs(np.linalg.eigvalsh((d + d.conj().swapaxes(-1, -2)) / 2)).sum(-1).max() / 2


# ---- heom: the hierarchy


def _tree(fermi, x, depth, least, most):
    """Every set of depth or fewer exponentials in use, a fermion's at most once, as a dict from counts to place. x, from
    large to small, is how much each matters next to the step before it: sets that matter less than least are left out.
    It stops soon after most.
    """
    out, layer = {(0,) * len(fermi): 0}, [((0,) * len(fermi), 0, 1.0)]
    for i in range(depth):
        new = []
        for n, low, w in layer:
            for k in range(low, len(n)):
                y = w * x[k] if i else 1.0
                if y >= least and not (fermi[k] and n[k]):
                    new.append((n[:k] + (n[k] + 1,) + n[k + 1 :], k, y))
        layer = new
        for n, *_ in new:
            out[n] = len(out)
        if len(out) > most:
            break
    return out


def _signed(P, rates):
    """Operators and links for noise whose rates may fall below 0: each L as rate, operator and its mirror."""
    ops, links = [], []
    for k, o in rates:
        o = _cut(o, P)
        n = len(ops)
        ops += [k * o, o.dag, (k * -0.5) * (o.dag * o)]
        links += [(n, n + 1, 1), (n + 2, -1, 1), (-1, n + 2, 1)]
    return ops, links


def _hier(P, ms, depth, x0):
    """One run of the hierarchy (Tanimura, J. Chem. Phys. 153, 020901; for fermions Jin, Zheng and Yan, J. Chem. Phys.
    128, 234703): matrix 0 is the state, and the others what the baths remember of it, one for each set of exponentials.
    """
    ops, use, jumps = [], [], list(P.jumps)  # use: (v, c, d, operator, its mirror, fermion, coupling)
    for i, (c, m) in enumerate(zip(P.cs, ms)):
        n = len(ops)
        ops += [c.op, c.op.dag] if c.env._fermi else [c.op]
        for v, a, b in zip(m.v, m.c, m.d):
            use.append((v, a, b, n, n + c.env._fermi, c.env._fermi, i))
            if c.env._fermi:
                use.append((v.conjugate(), b.conjugate(), a.conjugate(), n + 1, n, True, i))
        if m.flat:
            jumps += jump(c.op, 2 * m.flat)
    size = lambda u: max(abs(u[1]), abs(u[2])) or 1.0  # noqa: E731
    big = [np.linalg.norm(_tab(o, P, P.times), 2, (1, 2)).max() for o in ops]
    x = [size(u) * (big[u[3]] / u[0].real) ** 2 for u in use]
    order = sorted(range(len(use)), key=lambda k: -x[k])
    every, use, x = use, [use[k] for k in order], [x[k] for k in order]
    fermi, s = [u[5] for u in use], [size(u) for u in use]
    # a deeper run leaves out less, so its step shows that error too
    tree = _tree(fermi, x, depth, P.tol * 0.3**depth, P.most)
    # ponytail: 256 MB for each copy the core makes
    if len(tree) > P.most or len(tree) * P.D**2 > 2**24 or len(tree) * len(use) > 2**22:
        raise _Big(
            f"The memory of these baths takes more than {2**24 // P.D**2:,} matrices of {P.D} levels at depth {depth}, too"
            ' many to hold. Use a weaker coupling, a warmer bath, fewer exponentials with env.fit(n), or method="redfield".'
        )
    held = len(tree) * P.D**2 * (0 if P.times is None else len(P.times))
    keep = 0 < held <= 2**25
    if P.keep and not keep:
        raise PhysicsError(
            f"r.memory would take {held / 2**26:.2g} GB: {len(tree):,} matrices of {P.D} levels at each of {len(P.times):,}"
            " times. 0.5 GB is the most. Save fewer times, or use a larger tol or a smaller depth."
        )
    # the core holds matrix n over the root of n! s^n. Outside, each is whole, and the counts go as the baths and fits do
    N = np.array(list(tree), int).reshape(len(tree), len(use))
    logs = np.append(0, np.cumsum(np.log(np.arange(1, depth + 2))))
    names = dict(zip(map(tuple, N[:, np.argsort(order)].tolist()), tree.values()))
    whole = np.exp((N @ np.log(np.array(s, float)) + logs[N].sum(1)) / 2)[:, None, None]
    sign, each = 1.0 - 2 * (N @ np.array(fermi, int) % 2), np.arange(len(tree))  # -1 with an odd number of fermions
    links = [[], []]  # (to, from, left, right) and the number, as arrays

    def link(*row, number):
        row = np.broadcast_arrays(*row, number)
        links[0].append(np.stack(row[:4], 1).astype("<i8")), links[1].append(row[4].astype(complex))

    # each set of counts as one number, to find it by
    r = np.random.default_rng(0).integers(1, 2**63, len(use), np.uint64)
    code = (N.astype(np.uint64) * r).sum(1, dtype=np.uint64)
    place = np.argsort(code)
    for k, (_, c, d, o, od, f, _) in enumerate(use):
        i = np.minimum(np.searchsorted(code[place], code + r[k]), len(code) - 1)
        a = np.flatnonzero(code[place[i]] == code + r[k])
        b = place[i[a]]
        turn = (-1.0) ** (N[a, k + 1 :] @ np.array(fermi[k + 1 :], int)) if f else 1.0
        side = sign[a] if f else 1.0  # a fermion operator passes the fermions in the bath on its way round
        up, down = -1j * turn * ((N[a, k] + 1) * s[k]) ** 0.5, -1j * turn * ((N[a, k] + 1) / s[k]) ** 0.5
        link(a, b, od, -1, number=up), link(a, b, -1, od, number=-up * side)
        link(b, a, o, -1, number=down * c), link(b, a, -1, o, number=-down * d * side)
    more, own = _signed(P, P.rates)
    flips = [_odd(o, P) for _, o in P.rates]
    for i, (l, r, c) in enumerate(own):
        l, r = (x + len(ops) if x >= 0 else x for x in (l, r))
        link(each, each, l, r, number=c * (sign if i % 3 == 0 and flips[i // 3] else 1.0))
    ops += more
    for L in jumps if sign.min() < 0 else []:  # noise that takes one fermion feels those in the bath too
        if _odd(L, P):
            a = np.flatnonzero(sign < 0)
            link(a, a, len(ops), len(ops) + 1, number=-2)
            ops += [L, L.dag]
    damp = -(N @ np.array([u[0] for u in use], complex))
    links = np.concatenate([np.zeros((0, 4), "<i8"), *links[0]]), np.concatenate([np.zeros(0, complex), *links[1]])
    go, work = partial(_core_run, P, P.H, jumps, ops, len(tree), damp, links), (len(links[1]) + 1) * P.D**2
    if P.times is None:
        x = _timed(P, work, partial(go, None))
        x1, x = x[None, 0], x[None]
    else:
        start = np.zeros((len(tree), P.D, P.D), complex)
        for n, y in x0.items():
            if n in names:
                start[names[n]] = y / whole[names[n]]
        a, b = P.times[[0, -1]]
        short = partial(go, start, np.array([a, a + (b - a) / 100]))
        x1, x = _timed(P, work, partial(go, start, P.times, keep=keep), short)
    return SimpleNamespace(rho=x1, x=x * whole, tree=names, use=every, kept=keep or P.times is None)


def _timed(P, work, go, short=None):
    """Does one run of the hierarchy, go. What the one before it took, or short, a hundredth of the first, tells how long
    it will take: when that is minutes, it says so first."""
    job = P.job

    def clock(f):
        now = perf_counter()
        return f(), perf_counter() - now

    # ponytail: this run alone, so the whole may take longer: how many more there will be, nobody knows yet
    most = job.pace * work if job.pace else 100 * clock(short)[1] if short else 0.0
    most = job.spent + most * job.left * (P.D**2 if P.rates else 1)
    if P.check and not job.told and most > SLOW:
        job.told = True
        warnings.warn(
            f"This will take about {most / 60:.0f} minutes or more. "
            + ('For a weak bath that forgets fast, method="lindblad" is quick. ' if P.cs else "")
            + "A larger tol or a shorter run helps.",
            stacklevel=8,
        )
    out, took = clock(go)
    job.pace, job.spent = took / work, job.spent + took
    return out


def _odd(o, P):
    """Does o change the number of fermions by one?"""
    ps = [p for p in P.parts if p.kind == "fermion"]
    if not any(p.kind == "fermion" for p in o.parts):
        return False
    z = np.diag(mat(prod([1 - 2 * p.n for p in ps[1:]], start=1 - 2 * ps[0].n), P.parts, P.dims)).real
    m = abs(_tab(o, P, P.times if P.times is not None else [0.0])).max(0)
    return bool(m[z[:, None] != z].max(initial=0) > 1e-12 * m.max())


def _end(r):
    """What the baths remember at the end of r."""
    return {k: r.x[-1][i].copy() for k, i in r.tree.items()}


def _again(P, ms, depth):
    """What the baths remember where P starts, from the runs before it, done again with the fits ms and to this depth."""
    x, dims = None, None
    for Q in map(copy.copy, P.memory.past):
        Q.tol, Q.check, Q.job, Q.keep, Q.most, Q.job.pace = P.tol, P.check, P.job, False, P.most, 0.0
        k = sum(len(m.v) * (1 + c.env._fermi) for c, m in zip(P.cs, ms))
        x = {(0,) * k: Q.x0} if x is None else {a: _pad(y, dims, Q.dims) for a, y in x.items()}
        x, dims = _end(_hier(Q, ms, depth, x)), Q.dims
    P.job.pace = 0.0
    return x


def _heom(P):
    """The hierarchy, deeper and with more exponentials until neither moves the answer by more than half of tol."""
    fits_ = [c.env._fits for c in P.cs]
    first = [next((i for i, m in enumerate(f) if m.miss <= MOST), len(f) - 1) for f in fits_]
    back = P.memory if P.memory and P.memory.x is P.memory.ends.get(P.memory.at) else None  # None: x was made by hand
    if P.memory and not back:
        first, fits_ = [0] * len(P.cs), [[m] for m in P.memory.fits]
    ready, ends = back.ends if back and back.tol <= P.tol else {}, {}
    more = lambda n: [f[min(i + n, len(f) - 1)] for i, f in zip(first, fits_)]  # noqa: E731
    last = max((len(f) - 1 - i for i, f in zip(first, fits_)), default=0)

    def solve(n, depth):
        ms = more(n)
        k = sum(len(m.v) * (1 + c.env._fermi) for c, m in zip(P.cs, ms))
        try:
            if back and (n, depth) not in ready:
                ready[n, depth] = _again(P, ms, depth)
            x = {(): P.x0} if not P.memory else ready[n, depth] if back else P.memory.x
            x = {a or (0,) * k: _pad(y, P.memory.dims, P.dims) if P.memory else y for a, y in x.items()}
            r = _hier(P, ms, depth, x)
        except _Stuck as e:
            return e
        ends[n, depth] = _end(r)
        return r

    def step(old, new):
        if isinstance(new, _Stuck):
            return np.inf
        return np.inf if isinstance(old, _Stuck) else _apart(old.rho, new.rho)

    def missed(n, r):  # what the misses of the fits can do to the answer
        if isinstance(r, _Stuck):
            return np.inf
        for i, c in enumerate(P.cs):
            q = _tab(c.op, P, P.times if P.times is not None else [0.0])
            P.felt[i] = max(P.felt[i], np.real(_tr(q @ q, r.rho)).max())
        return sum(_effect(P, c, m, None, f) for c, m, f in zip(P.cs, more(n), P.felt))

    P.felt = list(P.memory.felt) if P.memory else [0.0] * len(P.cs)
    n, depth, bad, big = 0, P.depth if P.depth is not None else 2 if P.cs else 0, 0, None
    pairs = [((0, depth - 1 if depth else 1), (0, depth)) if P.cs and P.depth is not None else None, None]
    if back and P.depth in (None, back.at[1]):
        (n, depth), pairs = back.at, list(back.pairs)
    # two runs that differ in depth, and two in exponentials: how far they are apart is the error
    done = {at: solve(*at) for at in {(n, depth), *(at for p in pairs if p for at in p)}}
    r, off = done[n, depth], [step(*(done[at] for at in p)) if p else None for p in pairs]
    off[0] = off[0] if pairs[0] else np.inf if P.cs else 0.0
    del done
    while P.cs and not isinstance(r, _Big):
        while P.depth is None and not off[0] <= P.tol / 2:
            new = solve(n, depth + 1)
            bad = bad + 1 if isinstance(new, _Stuck) else 0
            if isinstance(new, _Big) or bad > 30:
                big = new
                break
            off[0], r, depth = step(r, new), new, depth + 1
            pairs[0] = (n, depth - 1), (n, depth)
        if big or n == last or off[1] is not None and off[1] <= P.tol / 2 or missed(n, r) <= P.tol / 2:
            break
        new = solve(n + 1, depth)
        if isinstance(new, _Big):  # then see less deep how far one more exponential moves the answer
            big, P.most = new, 2 * len(r.tree)
            for d in range(depth - 1, 0, -1):
                new = solve(n + 1, d)
                if not isinstance(new, _Stuck):
                    x = max(b.miss / a.miss for a, b in zip(more(n), more(n + 1)) if a is not b)
                    off[1] = step(solve(n, d), new) / (1 - x)
                    break
            break
        off[1], r, n = step(r, new), new, n + 1
        pairs[1] = (n - 1, depth), (n, depth)
        if off[1] <= P.tol / 2:
            break
        off[0] = np.inf if P.depth is None else off[0]
    if isinstance(r, _Stuck) or big and not off[0] <= MUCH:
        raise PhysicsError(str(r if isinstance(r, _Stuck) else big))
    if P.cs:
        # how much less this fit misses than the one before it tells what remains
        if off[1] is not None and off[1] > P.tol / 2 and not big:
            x = max(b.miss / a.miss for a, b in zip(more(n - 1), more(n)) if a is not b)
            off[1] *= x / (1 - x)
        off[1] = min(missed(n, r), np.inf if off[1] is None else off[1])
    err = sum(x or 0.0 for x in off)
    if P.check and P.depth is not None and off[0] > P.tol:
        warnings.warn(
            f"At depth {depth} the answer is still off by about {off[0]:.1e}. Use a larger depth.", stacklevel=5
        )
    elif P.check and err > P.tol:
        poor = {c.env._poor() for c in P.cs if c.env._stop > 0.01 or c.env._doubt}
        why = " ".join([f"{sum(len(m.v) for m in more(n))} exponentials follow the bath no better.", *poor])
        if big:
            why = "the memory of these baths is too large to hold more of it."
        elif any(c.env._of for c in P.cs):
            why = "that is how well the exponentials you gave follow the bath. Use more, as fit(8)."
        why = f"The answer may be off by {err:.1e}, more than tol = {P.tol:g}: {why}"
        if err > MUCH and not any(c.env._of or c.env._doubt for c in P.cs):
            raise PhysicsError(why + " Use a larger tol, or a fit of your own, as env.fit(6).on(o).")
        warnings.warn(why, stacklevel=5)
    flows = {}
    if r.kept:
        one = {sum(i * (a > 0) for i, a in enumerate(n)): b for n, b in r.tree.items() if sum(n) == 1}
        for i, (c, m) in enumerate(zip(P.cs, more(n))):
            q, I = [_tab(o, P, P.times) for o in (c.op, c.op.dag)], 0.0
            for k, (v, _, _, o, od, f, j) in enumerate(r.use):
                if j == i and k in one:
                    y = r.x[:, one[k]]
                    mine = [u[3] for u in r.use if u[6] == i][0] == o
                    I = I + (_tr(q[1] if mine else q[0], y) * (1j if mine else -1j) if f else v * _tr(q[0], y))
            if not c.env._fermi:  # C(t) starts at a real number, and a sum whose imaginary part does not jumps there
                I = I + 1j * (m.c - m.d).sum() * _tr(q[0] @ q[0], r.rho)
            if m.flat:
                h, a = _tab(P.H, P, P.times), q[0] @ r.rho - r.rho @ q[0]
                I = I + m.flat * _tr(h, q[0] @ a - a @ q[0])
            flows[c] = np.real(I) + np.zeros(len(r.rho))
    mem = SimpleNamespace(fits=more(n), cs=P.cs, parts=P.parts, dims=P.dims, use=r.use, tol=P.tol, felt=P.felt)
    mem.at, mem.pairs, mem.x = (n, depth), pairs, ends[n, depth]
    mem.ends = {at: ends[at] for at in {mem.at, *(at for p in pairs if p for at in p)} if at in ends}
    mem.band, mem.span = P.band or 0.0, P.span
    if P.memory and not back:
        mem.ends = {}
    else:  # how to do all of it again
        mem.past = (*(back.past if back else ()), copy.copy(P))
        mem.past[-1].memory = None
    mem.all = {k: r.x[:, i] for k, i in r.tree.items()} if P.keep else None
    return r.rho, flows, err, mem


def _tr(a, b):
    return np.einsum("...ij,...ji->...", a, b)


# ---- redfield and lindblad: one matrix, and operators that know the bath's past


def _dress(P, o, c, v, back=False, twice=False):
    """What the bath's past makes of operator o: the sum over modes of c exp(-v s) o(t - s), over all s from 0 on, with o
    moved along by H; back: over the future, o(t + s). twice: also o.dag times that, inside the same integral with c* and
    v*. Before the run H was as at its start, after it as at its end. Gives the times and one or two tables of matrices.
    """
    live = _moves(P.H, o)
    h, x = (_tab(y, P, [P.times[-1 if back else 0] if live else 0.0])[0] for y in (P.H, o))
    e, u = np.linalg.eigh(h)
    gap = (e[:, None] - e) * (-1j if back else 1j)
    a = u.conj().T @ x @ u
    turn = lambda y: u @ y @ u.conj().T  # noqa: E731
    one = c[:, None, None] * a / (v[:, None, None] + gap)
    two = lambda j: c[j].conjugate() * (a.conj().T @ one) / ((v[j].conjugate() + v)[:, None, None] + gap)  # noqa: E731
    if not live:
        both = sum((two(j).sum(0) for j in range(len(v))), 0 * a) if twice else 0 * a
        return np.zeros(1), turn(one.sum(0))[None], turn(both)[None]
    pairs, D, fine = len(v) ** 2 if twice else 0, P.D, copy.copy(P)
    if not fits(12 * pairs * D * D):
        raise PhysicsError(
            f'{D} levels are too many for method="lindblad" with an H that changes. Use fewer, or method="redfield".'
        )
    two = np.array([two(j) for j in range(len(v))]).reshape(-1, D, D)[:pairs]
    s, marks = np.array([0, 1 / 3, 0.5, 2 / 3, 1]), _marks(_fns(P.H, o), [], P.times)
    fine.tol = 1e-8
    g = np.unique(np.r_[np.linspace(P.times[0], P.times[-1], 65), marks, P.times])
    g = g[np.r_[True, np.diff(g) > 1e-11 * abs(g).max()]]
    while True:
        ts = np.append((g[:-1, None] + np.diff(g)[:, None] * s[:-1]).ravel(), g[-1])
        if not fits(10 * len(ts) * D * D):
            raise PhysicsError(
                f"{D} levels are too many for so long a run with a weak bath and an H that changes. Make it shorter, or use"
                ' method="heom".'
            )
        U = _core_run(fine, Op([]), [], [P.H], 1, np.zeros(1), [(0, 0, 0, -1, -1j)], np.eye(D)[None], ts, marks)[0]
        dag = U.conj().swapaxes(1, 2)
        still, hs = dag @ _tab(o, P, ts) @ U, np.diff(g)  # o as seen by what H does: it moves slowly from node to node
        if back:
            still, hs = still[::-1], hs[::-1]
        a, b = (dag[-1 if back else 0] @ turn(x) @ U[-1 if back else 0] for x in (one, two))
        y, last = np.zeros((2, len(ts), D, D), complex), None
        for i, h in enumerate(hs):
            if last is None or abs(h - last) > 1e-9 * h:
                last, (e1, w1), (e2, w2) = h, _past(v * h, s), _past((v.conj()[:, None] + v).ravel()[: len(b)] * h, s)
                w1 = w1 * (h * c)[:, None, None]
                w2 = w2 * (h * np.repeat(c.conj(), len(c)))[: len(b), None, None]
            x, to = still[4 * i : 4 * i + 5], slice(4 * i, 4 * i + 5)
            p = e1[..., None, None] * a[:, None] + np.tensordot(w1, x, 1)
            a, y[0, to] = p[:, -1], p.sum(0)
            if twice:
                q = np.tile((x.conj().swapaxes(1, 2) @ p).reshape(len(c), 5, -1), (len(c), 1, 1))
                q = e2[..., None, None] * b[:, None] + (w2 @ q).reshape(-1, 5, D, D)
                b, y[1, to] = q[:, -1], q.sum(0)
        y = U @ (y[:, ::-1] if back else y) @ dag
        mid = np.arange(len(ts)) % 4 == 2  # the cubic through the rest is tried on these
        ts, half, y = ts[~mid], y[:, mid], y[:, ~mid]
        off = abs((9 * (y[:, 1::3] + y[:, 2::3]) - y[:, :-1:3] - y[:, 3::3]) / 16 - half).max((2, 3))
        off = (off / np.maximum(abs(y).max((1, 2, 3)), 1e-300)[:, None]).max(0) * 8 / P.tol
        if off.max() < 1:
            return ts, *y
        if len(g) > 2**14:
            raise PhysicsError(
                'H changes too fast for so long a run with a weak bath. Make it shorter, or use method="heom".'
            )
        cuts = np.where(off < 1, 1, np.clip(np.ceil(1.2 * off**0.25), 2, 16)).astype(int)  # only where it is needed
        g = np.append(np.concatenate([a + hs * np.arange(k) / k for a, hs, k in zip(g, np.diff(g), cuts)]), g[-1])


def _past(z, s):
    """exp(-z s) at each node s, and the weights that make the integral of exp(-z (s - u)) f(u) over u from 0 to s out of
    f at the nodes: right for a polynomial f, however large z is."""
    x, w = s[:, None] * (GL[0] + 1) / 2, s[:, None] * GL[1] / 2
    z, n = z[:, None], len(s)
    few = np.array([(np.exp(-z[..., None] * (s[:, None] - x)) * x**p * w).sum(-1) for p in range(n)])
    many = [-np.expm1(-z * s) / z]
    for p in range(1, n):
        many.append((s**p - p * many[-1]) / z)
    m = np.where(abs(z) < 8, few, np.array(many))  # power, z, node
    return np.exp(-z * s), np.moveaxis(m, 0, -1) @ np.linalg.inv(np.vander(s, increasing=True))


def _pieces(ts, y):
    """The cubics through y, known at the ends and thirds of each piece: where each starts, and its four numbers."""
    h = ts[3::3] - ts[:-1:3]
    rows = np.stack([y[0:-1:3], y[1::3], y[2::3], y[3::3]])
    c = np.tensordot(np.linalg.inv(np.vander([0, 1 / 3, 2 / 3, 1], 4, increasing=True)), rows, 1)
    return ts[::3], [a / h.reshape(-1, *[1] * (y.ndim - 1)) ** k for k, a in enumerate(c)]


def _cubic(ts, y):
    x, c = _pieces(ts, y)

    def f(s):
        i = np.clip(np.searchsorted(x, s, "right") - 1, 0, len(x) - 2)
        u = (s - x[i]).reshape(-1, *[1] * (y.ndim - 1))
        return c[0][i] + u * (c[1][i] + u * (c[2][i] + u * c[3][i]))

    return f


def _table(P, ts, y):
    """A table of matrices over time as an operator: a few fixed matrices, each times a curve."""
    if len(ts) == 1:
        return _dense(y[0], P)
    z = y.reshape(len(ts), -1)
    u, s, w = np.linalg.svd(np.hstack([z.real, z.imag]), full_matrices=False)  # real curves: a mirror stays one
    out = []
    for k in np.flatnonzero(s > 1e-9 * s[0]) if s[0] else []:
        x, c = _pieces(ts, u[:, k] * s[k])
        f = Fn("data", (time, x, np.stack(c, 1).astype(complex)))
        f.tdim = (0, 0)
        out += (f * _dense((w[k, : P.D**2] + 1j * w[k, P.D**2 :]).reshape(P.D, P.D), P)).terms
    return Op(out)


def _sees(c, i, w):
    """The rate, S1 for what leaves (i = 0) or S2 for what comes in (1), at which coupling c takes up energy w."""
    s = np.real(c.env._s(np.where(i, -w, w)))[i]
    if not np.isfinite(s).all() or s.max() > 1e4 * c.env._grid[2]:
        raise PhysicsError(
            'This bath has endless slow noise (s below 1 at T above 0), which only method="heom" can follow: it keeps the'
            " bath's memory."
        )
    return s


def _bloch(P):
    """Bloch and Redfield: each way in or out of each bath, as its coupling, the operator o it acts through, and what the
    bath's past makes of it, lam. The state then changes by [lam rho, o.dag] and its mirror. Also what the misses of the fits
    can do to the answer.
    """
    gen, miss = [], 0.0
    for c in P.cs:
        m, off = _best(P, c, c.env, P.tol / 20 if _moves(P.H, c.op) else 0)
        miss += off
        for i, o, a, v in _channels(c, m):
            o = _cut(o, P)
            if _moves(P.H, o):
                ts, y, _ = _dress(P, o, a, v)
                lam = _table(P, ts, y) + m.flat * o
            else:
                e, u = np.linalg.eigh(_tab(P.H, P, [0.0])[0])
                w = e - e[:, None]
                z, _, d = c.env._off(m, np.ptp(e) + abs(c.env._mid))  # what the fit misses, the shift gets back
                z, d = (-z[::-1] - c.env._mid, d[1, ::-1]) if i else (z + c.env._mid, d[0])
                back = np.array([_turned(z, d, row) for row in w]) / (2 * np.pi)
                past = _sees(c, i, w) / 2 + 1j * (np.imag((a / (v - 1j * w[..., None])).sum(-1)) - back)
                lam = _dense(u @ (u.conj().T @ _tab(o, P, [0.0])[0] @ u * past) @ u.conj().T, P)
            gen.append((c, o, lam))
    return gen, miss


def _redfield(P):
    """Bloch and Redfield's equation, with every term kept (no secular cut) and the shift of the levels."""
    (gen, miss), ops, links, K = _bloch(P), [], [], Op([])
    for _, o, lam in gen:
        n = 2 + len(ops)
        ops += [lam, o.dag, o, lam.dag]
        links += [(0, 0, n, n + 1, 1), (0, 0, n + 2, n + 3, 1)]
        K = K + o.dag * lam
    r = _one(P, P.H, P.jumps, [K, K.dag, *ops], [(0, 0, 0, -1, -1), (0, 0, -1, 1, -1), *links])

    def leaves(o, lam):
        s, y = _tab(o, P, P.times).conj().swapaxes(1, 2), _tab(lam, P, P.times) @ r
        d = y @ s - s @ y
        return d + d.conj().swapaxes(1, 2)

    return r, _flows(P, [(c, leaves(o, lam)) for c, o, lam in gen]), P.err + miss, None


def _universal(P):
    """The universal Lindblad equation (Nathan and Rudner, Phys. Rev. B 102, 115109): for each way in or out of each bath
    its coupling, a jump, and a shift of H. Also what the misses of the fits can do to the answer."""
    gen, miss = [], 0.0
    for c in P.cs:
        e = c.env
        root = Env(
            "", None, lambda w, e=e: np.sqrt(np.maximum(np.real(e._s(np.real(w))), 0)), e._reach, e._mid, fermi=e._fermi
        )
        root._poles, root._knots = e._poles, e._knots  # where to look closely
        if e._soft:
            root._soft = lambda w, e=e: np.sqrt(np.maximum(np.real(e._soft(np.real(w))), 0))
        m, off = _best(P, c, root, P.tol / 20 if _moves(P.H, c.op) else 0, True)
        miss += off
        for i, o, a, v in _channels(c, m):
            o = _cut(o, P)
            ts, p, r = _dress(P, o, a, v, twice=True)
            back, f, g = _dress(P, o, a.conj(), v.conj(), back=True, twice=True)
            f, g = (f, g) if len(ts) == 1 else (_cubic(back, y)(ts) for y in (f, g))
            q = f.conj().swapaxes(1, 2) @ p
            s = (q + r + g.conj().swapaxes(1, 2)) / 2j
            s = s + s.conj().swapaxes(1, 2)
            if len(ts) == 1:
                x, u = np.linalg.eigh(_tab(P.H, P, [0.0])[0])
                p = u @ (u.conj().T @ _tab(o, P, [0.0])[0] @ u * np.sqrt(_sees(c, i, x - x[:, None]))) @ u.conj().T
                gen.append((c, _dense(p, P), _dense(s[0], P)))
            else:
                gen.append((c, _table(P, ts, p + f), _table(P, ts, s)))
    return gen, miss


def _lindblad(P):
    """The universal Lindblad equation: jumps that never give a negative chance, and a shift of the levels."""
    gen, miss = _universal(P)
    r = _one(P, sum((s for *_, s in gen), P.H), [*P.jumps, *(L for _, L, _ in gen)], [], [])

    def leaves(L, shift):
        L, h = _tab(L, P, P.times), _tab(shift, P, P.times)
        n, dag = L.conj().swapaxes(1, 2) @ L, L.conj().swapaxes(1, 2)
        return L @ r @ dag - (n @ r + r @ n) / 2 - 1j * (h @ r - r @ h)

    return r, _flows(P, [(c, leaves(L, s)) for c, L, s in gen]), P.err + miss, None


def _one(P, H, jumps, ops, links):
    """The state alone, moved by H, the jumps, the links and any rates below 0."""
    more, own = _signed(P, P.rates)
    links = links + [(0, 0, *(x + len(ops) if x >= 0 else x for x in y[:2]), y[2]) for y in own]
    x0 = None if P.times is None else P.x0[None]
    r = _core_run(P, H, jumps, ops + more, 1, np.zeros(1), links, x0, P.times, P.marks)
    return r if P.times is None else r[0]


def _flows(P, parts):
    """What each bath takes from the state: energy, or particles for a fermion bath, from the change it makes."""
    out = {}
    for c, d in parts:
        ps = c.op.parts
        k = sum((p.n for p in ps[1:]), ps[0].n) if c.env._fermi else P.H
        out[c] = out.get(c, 0) - np.real(_tr(_tab(k, P, P.times), d))
    return out


# ---- the runs


def _split_rate(L, times):
    """The rate of a jump sqrt(rate) o, and o."""
    rate, out = None, []
    for x in L.terms:
        k, c, todo = fn(1), fn(1), [x.c]
        while todo:
            f = todo.pop()
            if f.op == "*":
                todo += f.args
            elif f.op == "**" and f.args[1].op == "num" and f.args[1].args[0] == 0.5:
                k = k * f.args[0]
            else:
                c = c * f
        rate = k
        out.append(Term(c, x.f))
    a, b = (at(f, times.astype(complex), [])[:, 0].real for f in (rate, L.rate))
    if (np.sign(a) != np.sign(b))[abs(b) > 1e-9 * abs(b).max()].any():
        raise PhysicsError(f"Write noise whose rate falls below 0 as q.jump(o, rate). You gave {L}.")
    return rate, Op(out)


def _states(rho, parts, dims):
    """Matrices as states, and the lowest chance among them. A chance below 0 is cut off, and the rest adds up to 1."""
    w, v = np.linalg.eigh((rho + rho.conj().swapaxes(-1, -2)) / 2)
    low, w = w.min(), np.maximum(w, 0)
    w = w / w.sum(1, keepdims=True)
    return [State(parts, dims, y[:, x > 1e-15] * np.sqrt(x[x > 1e-15])) for x, y in zip(w, v)], low


def _solve(H, cs, jumps, rates, parts, start, times, method, depth, tol, check, keep, memory, job):
    """One entry of a sweep: states, flows, err. Modes without a size of their own grow until their top level is empty."""
    need = memory.dims if memory else [start.dims[start.parts.index(p)] if start else 1 for p in parts]
    dims = [p.dim or max(n + 2, 6) for p, n in zip(parts, need)]
    while True:
        D = prod(dims)
        if D * D * max(len(times) if times is not None else 1, 10) > 2**26:
            raise PhysicsError(
                f"{D:,} levels are too many for a run with a bath: it holds whole density matrices. Save fewer times, set"
                " sizes, as q.mode(dim=20), or use fewer parts."
            )
        P = SimpleNamespace(H=H, cs=cs, jumps=jumps, rates=rates, parts=parts, dims=dims, D=D, times=times, tol=tol)
        P.depth, P.check, P.keep, P.memory, P.x0, P.job = depth, check, keep, None, None, job
        live = _fns(H, *jumps, *[L for _, L in rates], *[c.op for c in cs]) + [k for k, _ in rates]
        P.marks, P.err, P.band, P.most = None if times is None else _marks(live, [], times), 0.0, None, 10**6
        P.span, P.memory = 0.0, memory
        if not memory and start:
            v = _v0(start, parts, dims)[0]
            P.x0 = v @ v.conj().T
        rho, flows, err, mem = {"heom": _heom, "redfield": _redfield, "lindblad": _lindblad}[method](P)
        states, low = _states(rho, parts, dims)
        grow = [k for k, p in enumerate(parts) if p.kind == "mode" and _full(states, k) > (tol if p.dim else tol**2)]
        if check and any(parts[k].dim for k in grow):
            k = next(k for k in grow if parts[k].dim)
            raise PhysicsError(
                f"{chk._name(parts[k], parts)} fills its top level with a chance of {_full(states, k):.1e}, more than tol ="
                f" {tol:g}. Give it more than {dims[k]} levels, or leave dim out."
            )
        grow = [k for k in grow if not parts[k].dim]
        if not grow:
            break
        dims = [3 * d // 2 + 1 if k in grow else d for k, d in enumerate(dims)]
    if rates and check:
        _whole(P, method, mem)
    if low < -(max(tol, err) if method == "heom" else tol):
        what = f"The answer has a chance of {100 * low:.2g}% somewhere, below 0"
        if method == "heom" and check and not rates:
            raise PhysicsError(
                f"{what}, which nature does not allow: its sum of exponentials is no real bath. Use more, as fit(8)."
            )
        why = (
            "a rate below 0 undid more than was done"
            if rates
            else f"{method} is an approximation, and this coupling is"
        )
        warnings.warn(f"{what}: {why}{'' if rates else ' strong for it'}. It was cut off.", stacklevel=4)
    for i, s in enumerate(states):
        KEPT[s] = [[(c, f[i]) for c, f in flows.items()], None]
    KEPT[states[-1]][1] = mem
    return states, err


def _full(states, k):
    return max(_levels(s, k)[-1] for s in states)


def _pad(x, old, new):
    """A matrix on parts of sizes old, with zeros up to sizes new."""
    y = x.reshape(*old, *old)
    return np.pad(y, [(0, b - a) for a, b in zip([*old, *old], [*new, *new])]).reshape(prod(new), -1)


def _whole(P, method, mem):
    """Rates below 0: does the run up to each time still turn every state, also one tied to another system, into a state?"""
    if P.D > MAPS:
        raise PhysicsError(
            f"With a rate below 0 the whole map is checked, for up to {MAPS} levels; this has {P.D}. check=False skips it."
        )
    Q = copy.copy(P)
    Q.times, Q.check, Q.keep = np.union1d(P.times, np.linspace(P.times[0], P.times[-1], 33)), False, False
    Q.tol = P.tol / P.D  # the errors of all D^2 runs add up in the lowest chance
    out = np.zeros((len(Q.times), P.D, P.D, P.D, P.D), complex)
    for i in range(P.D):
        for j in range(P.D):
            Q.x0 = np.zeros((P.D, P.D), complex)
            Q.x0[i, j] = 1
            if method == "heom":
                Q.depth, Q.memory = mem.at[1], copy.copy(mem)
                Q.memory.x, Q.memory.span = {(): Q.x0}, 0.0
            out[:, i, :, j, :] = {"heom": _heom, "redfield": _redfield, "lindblad": _lindblad}[method](Q)[0]
    low = np.linalg.eigvalsh(out.reshape(len(Q.times), P.D**2, -1) / P.D).min(1)
    if low.min() < -P.tol:
        i = int(np.argmax(low < -P.tol))
        raise PhysicsError(
            f"These rates are not possible. Up to t = {chk._show(Q.times[i])} the noise would give some state a chance of"
            f" {100 * low[i]:.2g}%. A rate may fall below 0 only to undo what the noise did before."
        )


def _ready(H, env, noise, method, depth, tol):
    if method not in HOW:
        raise PhysicsError(f'method is "heom", "redfield" or "lindblad". You gave {method!r}.')
    if depth is not None and (not isinstance(depth, Integral) or isinstance(depth, bool) or depth < 0):
        raise PhysicsError(f"depth is a whole number, as 4, or left out. You gave {depth!r}.")
    if isinstance(tol, bool) or not isinstance(tol, Real) or not 0 < tol < 1:
        raise PhysicsError(f"tol is a number between 0 and 1, as 1e-4. You gave {tol!r}.")
    cs = [] if env is None else [env] if isinstance(env, Coupling) else env
    if not isinstance(cs, (list, tuple)) or not all(isinstance(c, Coupling) for c in cs):
        raise PhysicsError(
            f"env is a bath on an operator, as bath.drude(0.1, 1, T=1).on(A.x), or a list. You gave {env!r}."
        )
    return _op(H), list(cs), _flat(noise, NOISE)


def _units(H, cs, jumps, t):
    chk.units(H, t, jumps)
    has = any(split(t)[1]) if t is not None else any(any(c.dim or ()) for c in _fns(H, *jumps))
    for c in cs:
        if c.env._unit != has and (t is not None or H.terms):
            raise PhysicsError(
                f"The {c.env.name} has {'units' if c.env._unit else 'no units'}, but the rest of the run"
                f" {'has' if has else 'has none'}. Give every number a unit, or none."
            )


def _all(H, cs, jumps, rates, parts, start, times, axes, memory, *how):
    """_solve for every entry of the sweeps."""
    swept, out = start.axis if start else None, []
    job = SimpleNamespace(left=prod(len(a.vals) for a in axes), pace=0.0, spent=0.0, told=False)
    for b in range(prod(len(a.vals) for a in axes)):
        pin = lambda o: _pin(o, axes, b)  # noqa: E731
        s = start
        if swept:
            row = np.unravel_index(b, [len(a.vals) for a in axes])[[a is swept for a in axes].index(True)]
            s = State(start.parts, start.dims, start.v[row])
        own = [copy.copy(c) for c in cs]
        for c in own:
            c.op = pin(c.op)
        theirs = dict(zip(map(id, own), cs))
        try:
            less = [_split_rate(pin(L), times) for L in rates]
            states, err = _solve(pin(H), own, [pin(L) for L in jumps], less, parts, s, times, *how, memory, job)
            job.left -= 1
        except _core.Fail as e:
            raise PhysicsError(f"The run could not finish: {e.args[0]}.") from None
        for x in states:
            KEPT[x][0] = [(theirs[id(c)], f) for c, f in KEPT[x][0]]
        out.append((states, err))
    return out


def run(
    H, t, start=None, env=None, noise=None, method="heom", depth=None, tol=1e-4, track=None, check=True, keep=False
):
    """Follow a system that feels baths, and give back a Result, as q.run does.

    env: a bath on an operator, as bath.drude(0.1, 1, T=1).on(A.x), or a list of them.
    method: "heom" keeps the bath's memory and is exact to tol. "redfield" and "lindblad" are for a weak, quick bath: fast,
    without memory. Redfield may give small negative chances, and then warns; lindblad (the universal one) never does.
    depth: how deep the memory goes. Left out, it is found.
    noise: as in q.run. Here a rate may fall below 0 for a while, and then the whole map is checked.
    start: a state, or an earlier result, which goes on with what its baths remember.
    keep: with "heom", r.memory then holds the parts of the baths' memory, as {counts: array (times, D, D)}. counts has a
    whole number for each entry of r.terms: the bath's place in env, the operator, and v. Parts too small to matter are not
    in it. Those with one 1 add up to what the link holds: the trace of B over the bath.
    """
    H, cs, jumps = _ready(H, env, noise, method, depth, tol)
    if keep and (method != "heom" or not cs):
        raise PhysicsError('keep=True is for the parts of a bath\'s memory. It needs a bath in env= and method="heom".')
    times, track = _times(t), _flat(track, TRACK)
    low = lambda L: hasattr(L, "rate") and chk._real([L.rate], ["a noise rate"], t)[0][0].min() < 0  # noqa: E731
    rates = [L for L in jumps if low(L)]
    if not cs and not rates:
        return _run(H, t, start, jumps, tol=tol, track=track, check=check)
    jumps = [L for L in jumps if not any(L is x for x in rates)]
    was, start = start, start.last if isinstance(start, Result) else start
    if start is not None and not isinstance(start, State):
        raise PhysicsError(f"start is a state, as A.ket(1), or an earlier result of one run. You gave {start!r}.")
    ops, memory = [c.op for c in cs], None
    if isinstance(was, Result):
        if np.ndim(split(t)[0]) == 0 and split(was.t)[0][-1] > 0 and _moves(H, *jumps, *rates, *ops):
            raise PhysicsError(
                "This run goes on from an earlier one, and H changes with time: give t as a list, from where that one ended."
            )
        memory = KEPT.get(start, (None, None))[1]
        if len(was._v) > 1:
            raise PhysicsError(
                "start=r goes on from one run, and r holds one for each swept value. Use r[i], in a loop."
            )
        if method == "heom" and was.method == "heom" and not (memory and _same(memory.cs, cs)):
            raise PhysicsError(
                "start=r goes on with what the baths remember, but these are other baths, or r was changed or saved since."
                " Use start=r.last to begin with the state alone."
            )
        memory = memory if method == "heom" else None
    parts = list(memory.parts) if memory else []
    for o in [H, start, *ops, *jumps, *rates, *track]:
        parts += [p for p in (o.parts if o is not None else ()) if p not in parts]
    if check:
        chk.herm(H, times)
        new = [p for o in [*ops, *jumps, *rates] for p in o.parts]
        chk.known(new + [p for o in track for p in o.parts], H, start, new)
    for c in cs:
        None if c.env._fermi else c._mirror(times)
    _units(H, cs, jumps + rates, t)
    for p in parts:
        start = p.ket(0) if start is None else start if p in start.parts else start * p.ket(0)
    if memory and len(parts) > len(memory.parts):
        raise PhysicsError("start=r goes on with the same parts. To add one, use start=r.last, joined with its state.")
    axes = sweeps(*_fns(H, *jumps, *rates, *ops, *track), *([start.axis] if start.axis else []))
    if keep and axes:
        raise PhysicsError("keep=True is for one run, and this one holds a list of values. Use a loop.")
    rows = _all(H, cs, jumps, rates, parts, start, times, axes, memory, method, depth, tol, check, keep)
    d, none = split(t)[1], np.zeros((len(rows), len(times), 0))
    times = Qty(times, d) if any(d) else times
    err = np.array([e for _, e in rows])
    r = Result(times, parts, [s for s, _ in rows], none, none, [], axes, err, "cpu", method, True, check)
    if keep:
        mem = KEPT[rows[0][0][-1]][1]
        unit = lambda x, n: Qty(x, (-n, 0)) if n and cs[0].env._unit else x  # noqa: E731
        r.memory = {n: unit(x, sum(n)) for n, x in mem.all.items()}
        r.terms = [(i, cs[i].op.dag if o > to else cs[i].op, unit(complex(v), 1)) for v, _, _, o, to, _, i in mem.use]
    return r


def _same(a, b):
    """Are two lists of couplings the same in all their numbers?"""

    def like(a, b):
        what = lambda e: (e.name, e._unit, e._fermi, e._reach, e._mid)  # noqa: E731
        x = np.geomspace(1e-5, 1e5, 999)
        w = a._mid + a._reach * np.r_[-x[::-1], 0, x]
        return a is b or what(a) == what(b) and np.array_equal(a._s(w), b._s(w))

    return len(a) == len(b) and all(key(x.op) == key(y.op) and like(x.env, y.env) for x, y in zip(a, b))


def steady(H, env, noise=None, method="heom", depth=None, tol=1e-4):
    """Where a system that feels baths settles: a State, or a list of them by swept value."""
    H, cs, jumps = _ready(H, env, noise, method, depth, tol)
    if not cs and not jumps:
        raise PhysicsError("bath.steady needs a bath, as bath.steady(H, bath.drude(0.1, 1, T=1).on(A.x)), or noise=.")
    if not cs:
        return _steady(H, jumps, tol)
    ops = [c.op for c in cs]
    if _moves(H, *jumps, *ops):
        raise PhysicsError("bath.steady needs numbers that stay fixed, but one changes with time. Use bath.run.")
    chk.herm(H), _units(H, cs, jumps, None)
    parts = list(dict.fromkeys(p for o in [H, *ops, *jumps] for p in o.parts))
    axes = sweeps(*_fns(H, *jumps, *ops))
    rows = _all(H, cs, jumps, [], parts, None, None, axes, None, method, depth, tol, True, False)
    return [s[0] for s, _ in rows] if axes else rows[0][0][0]


def _fixed(name, H, coupling):
    """H and its baths for jumps, shift and table, which need numbers and sizes that stay."""
    H, cs, _ = _ready(H, coupling, None, "lindblad", None, 1e-4)
    ops = [c.op for c in cs]
    if not cs:
        raise PhysicsError(f"{name} needs a bath on an operator, as {name}(H, bath.drude(0.1, 1, T=1).on(A.x)).")
    if _moves(H, *ops):
        raise PhysicsError(f"{name} needs an H that stays fixed, but this one changes with time. bath.run takes it.")
    if sweeps(*_fns(H, *ops)):
        raise PhysicsError(f"{name} takes no lists. Make one per value with a loop.")
    chk.herm(H), _units(H, cs, [], None)
    parts = list(dict.fromkeys(p for o in [H, *ops] for p in o.parts))
    for p in parts:
        if p.dim is None:
            raise PhysicsError(f"{chk._name(p, parts)} needs a size here, as q.mode(dim=20).")
    dims = [p.dim for p in parts]
    D = prod(dims)
    if not fits(64 * D * D):
        raise PhysicsError(f"{D:,} levels are too many for {name}. Use fewer or smaller parts.")
    one = Qty(1.0, (-1, 0)) if cs[0].env._unit else 1.0
    P = SimpleNamespace(H=H, cs=cs, parts=parts, dims=dims, D=D, times=None, tol=0.0, one=one)
    P.band = P.memory = None
    return P


def jumps(H, coupling):
    """The jumps of the universal Lindblad equation, as noise= takes them. method="lindblad" runs them, with H + shift."""
    P = _fixed("jumps", H, coupling)
    return sum((jump(L, P.one) for _, L, _ in _universal(P)[0]), [])


def shift(H, coupling):
    """What the bath adds to H in the universal Lindblad equation: a small shift of the levels. It goes with jumps, as
    q.run(H + bath.shift(H, e), t, start, bath.jumps(H, e))."""
    P = _fixed("shift", H, coupling)
    return P.one * sum((s for *_, s in _universal(P)[0]), Op([]))


def table(H, coupling):
    """Bloch and Redfield's equation as one table R, (D*D, D*D): d rho/dt = R rho, for rho.ravel(), with H's parts first."""
    P = _fixed("table", H, coupling)
    D = P.D
    if not fits(D**4):
        raise PhysicsError(
            f"This table has {D * D:,} rows and takes {16 * D**4 / 2**30:.2g} GB, and 1 GB is the most. Use fewer levels."
        )
    m = lambda o: _tab(o, P, [0.0])[0]  # noqa: E731
    gen = [(m(o), m(lam)) for _, o, lam in _bloch(P)[0]]
    h = -1j * m(P.H) - sum(o.conj().T @ lam for o, lam in gen)
    out, i = np.zeros((D, D, D, D), complex), np.arange(D)
    out[:, i, :, i] += h
    out[i, :, i, :] += h.conj()
    for o, lam in gen:
        for a, b in ((lam, o), (o, lam)):
            out += np.multiply.outer(a, b.conj()).swapaxes(1, 2)
    out = out.reshape(D * D, D * D)
    return Qty(out, (-1, 0)) if P.cs[0].env._unit else out


def current(r, coupling):
    """What flows into a bath, at each time of a run, or in a state from bath.steady: energy, or particles for a fermion
    bath."""
    if not isinstance(r, (Result, State)) or not isinstance(coupling, Coupling):
        raise PhysicsError(
            "current takes a result or a steady state, and the coupling it ran with, as current(r, hot)."
        )
    rows = r._v if isinstance(r, Result) else [[r]]
    flows = [[[f for c, f in KEPT.get(s, ((),))[0] if _same([c], [coupling])] for s in row] for row in rows]
    if not all(f for row in flows for f in row):
        raise PhysicsError(
            "This result did not run with that coupling, or was changed, saved or too big to keep it. Use the same one"
            " as in env=, right after the run."
        )
    out = np.array([[sum(f) for f in row] for row in flows])
    out = out[0, 0] if isinstance(r, State) else r._shape(out) if r._axes else out[0]
    return Qty(out, (-1 if coupling.env._fermi else -2, 0)) if coupling.env._unit else out


def memory(states, t):
    """Carry short exact runs on to time t by their transfer tensors (Cerrillo and Cao, Phys. Rev. Lett. 112, 110401).

    states: results of the same run from different starts, D^2 of them for D levels (four for a qubit), on the same even
    times, long enough for the bath to forget. Gives one result with a row for each start.
    """
    rs = [states] if isinstance(states, Result) else states
    if not isinstance(rs, (list, tuple)) or not rs or not all(isinstance(r, Result) and r._kept for r in rs):
        raise PhysicsError(
            "memory takes a list of results that kept their states, one for each start, as from bath.run."
        )
    (x, d), (end, de) = split(rs[0].t), split(t)
    if len(x) < 5 or any(len(split(r.t)[0]) != len(x) or not np.allclose(split(r.t)[0], x, rtol=1e-9) for r in rs):
        raise PhysicsError("memory needs every run on the same times, 5 or more of them.")
    h = (x[-1] - x[0]) / (len(x) - 1)
    if not np.allclose(np.diff(x), h, rtol=1e-6) or np.ndim(end) or de != d or not end > x[-1]:
        raise PhysicsError(
            "memory goes on in the even steps of the short runs, to one end time after them, in the same unit. You gave"
            f" t = {t!r}."
        )
    parts, rows = rs[0].parts, [row for r in rs for row in r._v]
    if any(set(r.parts) != set(parts) for r in rs):
        raise PhysicsError("memory needs every run to have the same parts.")
    dims = np.max(
        [s.dims if list(s.parts) == parts else [s.dims[s.parts.index(p)] for p in parts] for row in rows for s in row],
        0,
    )
    v = [[s._to(parts, list(dims))[0] for s in row] for row in rows]
    m = np.array([[(y @ y.conj().T).ravel() for y in row] for row in v]).transpose(1, 2, 0)  # (time, D^2, start)
    size, got = m.shape[1], np.linalg.matrix_rank(m[0], 1e-6)
    if got < size:
        raise PhysicsError(
            f"memory needs {size} starts that are really different, to know what every state does. You gave {got}. For a"
            " qubit: ket(0), ket(1), and the two turned halfway by rx and by ry."
        )
    e = m @ np.linalg.pinv(m[0])

    def learn(k):  # ponytail: k^2 products of D^2 x D^2 matrices
        ts = []
        for n in range(1, k + 1):
            ts.append(e[n] - sum((ts[j - 1] @ e[n - j] for j in range(1, n)), np.zeros_like(e[0])))
        return np.hstack(ts)

    def go(ts, out, n):
        k = ts.shape[1] // size
        out = list(out)
        while len(out) < n:
            past = out[: -k - 1 : -1]
            out.append(ts[:, : len(past) * size] @ np.concatenate(past))
        return np.array(out)

    K, n = len(x) - 1, int((end - x[0]) / h + 1e-6) + 1
    mats = lambda y: y.transpose(0, 2, 1).reshape(-1, *[int(prod(map(int, dims)))] * 2)  # noqa: E731
    ts, k = learn(K), 3 * K // 4
    y, each = go(ts, m, n), [np.linalg.norm(x, 2) for x in np.split(ts, K, 1)]
    # what the memory would still do, if it went on to fade as it did in the second half. Measured: right to a factor of 2
    fade = min((each[-1] / max(each[K // 2 - 1], 1e-300)) ** (1 / (K - K // 2)), 0.999)
    longer = go(np.hstack([ts, *(ts[:, -size:] * fade**j for j in range(1, 3 * K))]), m, n)
    left = 2 * _apart(mats(longer), mats(y)) if np.isfinite([y, longer]).all() else np.inf
    off = max(left, _apart(mats(go(learn(k), m[: k + 1], K + 1)), mats(m)))  # what H does to it when it changes, too
    if off > MUCH:
        end = x[0] + (x[-1] - x[0]) * (1 + np.log(left / 1e-3) / -np.log(fade) / K) if MUCH < left < np.inf else 0
        raise PhysicsError(
            f"The bath still remembers at t = {chk._show(x[-1], d)}, where the short runs end, or H changes with time: what"
            f" follows may be {min(off, 1):.1g} wrong. With a fixed H, let them go on "
            + (f"to about t = {chk._show(float(f'{end:.2g}'), d)}." if end else "for much longer.")
        )
    out = [_states(mats(y[..., i : i + 1]), parts, [int(a) for a in dims]) for i in range(y.shape[2])]
    if min(low for _, low in out) < -1e-3:
        warnings.warn(
            f"The bath's memory outlasts the short runs: a chance of {100 * min(l for _, l in out):.2g}% was cut off.",
            stacklevel=2,
        )
    times, none = x[0] + h * np.arange(n), np.zeros((len(out), n, 0))
    axes = rs[0]._axes if len(rs) == 1 else [Sweep(np.arange(len(out)), "start")]
    times = Qty(times, d) if any(d) else times
    return Result(
        times, parts, [s for s, _ in out], none, none, [], axes, np.full(len(out), off), "cpu", "memory", True
    )
