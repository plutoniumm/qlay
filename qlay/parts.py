"""The parts: mode modes qubit qudit spin fermion transmon, their states, gates and noise. docs/contract.md section 1."""

import numbers
import warnings
from copy import copy
from functools import cached_property
from math import comb

import numpy as np

from . import check
from .check import PhysicsError
from .fn import Fn, at, cos, fn, sin, sweeps
from .op import Band, Made, Op, Part, Prim, Term, Word, _moves, exp, jump
from .state import CAP, TAIL, State
from .units import Qty
from .watch import Detector, turned

HBAR_KB = 1.054571817e-34 / 1.380649e-23  # hbar / k_B in kelvin seconds: w / T in GHz over mK becomes a plain number


def _one(part, name, m, gen=None, *args):
    """An operator on one part: m(d) is its top-left block at size d. A gate e^gen keeps gen. It is pickled as
    part.name, such as c.a, or with args as part.name(*args), such as c.D(2)."""
    how = (getattr(part, name), *args) if args else (getattr, part, name.split("[")[0])
    return Op([Term(fn(1), (Prim((part,), name, Made(lambda d: m(d[0]), name, *how), (), gen),))])


def _low(d):
    return np.diag(np.sqrt(np.arange(1.0, d)), 1)


def _prop(name, m):
    """An operator with a fixed matrix, made on first use."""
    return cached_property(lambda self: _one(self, name, lambda d: m))


def _swept(what, *xs):
    """Each x for every entry of the one list among them, and that list's sweep (None without one)."""
    fs = [fn(x) for x in xs]
    if any(f.dim is None for f in fs):
        raise PhysicsError(f"{what} takes fixed numbers, not ones that change with time. Put the change in H.")
    ax = sweeps(*fs)
    if len(ax) > 1:
        raise PhysicsError(
            f"{what} takes one list at most, you gave {ax[0]} and {ax[1]}. Use one q.sweep for both, or sweep one in H."
        )
    return [at(f, 0.0, ax) for f in fs], (ax[0] if ax else None)


def _fixed(x, name):
    if not isinstance(x, numbers.Number) or isinstance(x, bool):
        raise PhysicsError(
            f"{name} takes one plain number with no unit, you gave {x!r}. For a list or a change in time, drive it in H."
        )
    check.finite(x, name)
    return x


def _bare(x, name, hint=""):
    if fn(x).dim not in (None, (0, 0)):
        raise PhysicsError(f"{name} is a plain number with no unit, you gave {x!r}.{hint}")


def _angle(x, name="An angle"):
    """A real number with no unit, or a list of them, as an Fn."""
    if fn(x).dim not in (None, (0, 0)):
        raise PhysicsError(f"{name} has no unit, you gave {x!r}. For a turn at a rate, multiply by its time.")
    if not isinstance(x, Fn) and np.asarray(x).dtype.kind not in "iuf":
        raise PhysicsError(f"{name} is a real number, you gave {x!r}.")
    return fn(check.finite(x, name))


def _rate(k, name):
    if fn(k).dim == (1, 0):
        raise PhysicsError(f"{name} takes a rate, as 1/(20*q.us). You gave {k!r}, a time.")


def _size(d, kind):
    if d is not None and (not isinstance(d, numbers.Integral) or d < 2):
        raise PhysicsError(f"A {kind} has a whole number of levels, 2 or more, you gave {d!r}.")
    return d


class _Part(Part):
    """A part with levels 0, 1, 2 ... from the ground up."""

    def ket(self, k):
        """Level k, 0 being the ground state."""
        if not isinstance(k, numbers.Integral) or isinstance(k, bool) or k < 0 or (self.dim and k >= self.dim):
            top = f"0 to {self.dim - 1}" if self.dim else "0, 1, 2 and up"
            raise PhysicsError(f"This {self.kind} has levels {top}, you gave ket({k!r}). Pick one of those.")
        d = self.dim or k + 1
        return State([self], [d], np.eye(d, 1, -k))

    def _steps(self):
        """Each level's energy in level steps, and the step when the part knows it."""
        return list(range(self.dim)), None

    def thermal(self, nth=None, T=None, w=None):
        """In balance with a bath: where loss(k, thermal=nth) settles, nth quanta per level step; or at temperature T
        with level step w, on the part's own levels. A list gives a swept state."""
        s, w0 = self._steps()
        mine, w = w is None, w0 if w is None else w
        if (nth is None) == (T is None) or (T is not None and w is None):
            raise PhysicsError(
                f"thermal takes nth, or T= with w= (the level step), you gave nth={nth!r}, T={T!r}, w={w!r}."
            )
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if T is None:
                check.temp(nth, "bath")  # never below 0, even on a qubit: gain turns one over
                hint = f" nth counts quanta. For a temperature use {check._name(self)}.thermal(T=20*q.mK, w=5*q.GHz)."
                _bare(nth, "nth", hint)
                (x,), ax = _swept("A state", nth)
                q, s = x.real / (1 + x.real), range(self.dim or 0) if self.kind != "mode" else ()  # equal steps
            else:
                check.temp(T, self, hot=True), check.rate(w, "w")
                (x, y, *s), ax = _swept("A state", T, w, *(s or []))
                k = {((0, 1), (-1, 0)): HBAR_KB, ((0, 0), (0, 0)): 1}.get((fn(T).dim, fn(w).dim))
                if k is None and mine and fn(w).dim == (0, 0):
                    raise PhysicsError(
                        f"This {self.kind} has no unit, so T={T!r} has nothing to compare with. Give EJ and EC in"
                        " GHz, or use thermal(nth)."
                    )
                if k is None:
                    raise PhysicsError(
                        f"T and w need matching units, as in T=20*q.mK, w=5*q.GHz, you gave T={T!r}, w={w!r}."
                    )
                lq = -k * y.real / x.real
                q = np.exp(lq)
        if np.isnan(q).any() or not len(s) and q.max() >= 1:
            raise PhysicsError(f"thermal needs a level step w above 0, you gave w={w!r}.")
        if len(s) and T is None:
            p = q[:, None] ** np.real(s).T
        elif len(s):  # from the exponent, so that a small T below 0 does not overflow
            e = lq[:, None] * np.real(s).T
            p = np.exp(e - e.max(1, keepdims=True))
        else:  # a mode: enough levels that the rest is under TAIL**0.5, as its trace distance is the weight left out
            K = 1 if q.max() == 0 else self._many(int(np.log(TAIL**0.5 / 10) / np.log(q.max())) + 2, 4 * CAP)
            p = q[:, None] ** np.arange(max(K, self.dim or 0))
            p = p[:, : self._cut(p / p.sum(1, keepdims=True), TAIL**0.5)]
        p = p / p.sum(1, keepdims=True)
        keep = np.flatnonzero(p.max(0) > 0)
        v = np.zeros((*p.shape, len(keep)))
        v[:, keep, range(len(keep))] = np.sqrt(p[:, keep])
        return _state(self, v, ax)


def _state(part, v, ax):
    """v (batch, d, r) as a state of one part, swept when ax is a sweep."""
    return State([part], [v.shape[1]], v[0]) if ax is None else State([part], [v.shape[1]], v, axis=ax)


class _Ladder(_Part):
    """A part where a lowers by one level and n counts them."""

    @cached_property
    def a(self):
        return _one(self, "a", lambda d: Band(1, np.sqrt(np.arange(1.0, d + 1))))

    @cached_property
    def n(self):
        return _one(self, "n", lambda d: Band(0, np.arange(d, dtype=float)))

    def loss(self, k, thermal=0):
        """Energy falls as exp(-k t). A bath with thermal quanta also gives some back."""
        _rate(k, "loss")
        _bare(thermal, "thermal", f" It counts quanta; for a temperature use {check._name(self)}.thermal(T=, w=).")
        check.rate(k, "loss"), check.temp(thermal, "bath")
        out, k, th = [], fn(k), fn(thermal)  # once each, so one plain list is one sweep
        if not (isinstance(thermal, numbers.Number) and thermal == 0):
            out = jump(self.a.dag, k * th)
        return jump(self.a, k * (1 + th)) + out

    def gain(self, k):
        _rate(k, "gain")
        check.rate(k, "gain")
        return jump(self.a.dag, k)

    def dephase(self, k):
        """Neighbouring levels lose coherence as exp(-k t)."""
        _rate(k, "dephase")
        check.rate(k, "dephase")
        return jump(self.n, 2 * fn(k))

    def noise(self, T1, T2):
        """Energy falls as exp(-t/T1), coherence as exp(-t/T2)."""
        check.times(T1, T2)
        T1, T2 = fn(T1), fn(T2)  # once each, so one plain list is one sweep
        return self.loss(1 / T1) + self.dephase(1 / T2 - 1 / (2 * T1))

    def homodyne(self, k, phase=0, eff=1):
        """Loss at rate k, seen as a current: sqrt(k eff) mean(a + a.dag) plus noise. phase=pi/2 shows p, not x."""
        _rate(k, "homodyne"), check.rate(k, "homodyne"), _bare(phase, "phase"), check._real([phase], ["phase"])
        return Detector([turned(L, exp(-1j * fn(phase))) for L in jump(self.a, k)], eff)

    def heterodyne(self, k, eff=1):
        """Loss at rate k, seen as two currents at once, x and p, in one complex signal: sqrt(2 k eff) mean(a) plus noise."""
        _rate(k, "heterodyne"), check.rate(k, "heterodyne")
        return Detector([turned(L, c / 2**0.5) for L in jump(self.a, k) for c in (1, -1j)], eff)

    def count(self, k, eff=1):
        """Loss at rate k, seen as clicks, one for each quantum that leaves."""
        _rate(k, "count"), check.rate(k, "count")
        return Detector(jump(self.a, k), eff, clicks=True)


class mode(_Ladder):
    """A mode of light, or any oscillator. Its size is found by itself unless dim is set."""

    def __init__(self, name=None, dim=None):
        super().__init__(name, _size(dim, "mode"), "mode")

    @cached_property
    def x(self):
        return (self.a + self.a.dag) / 2**0.5

    @cached_property
    def p(self):
        return (self.a - self.a.dag) * (-1j / 2**0.5)

    def _steps(self):
        return None, None

    def _cut(self, p, tail=TAIL):
        """Levels that hold chances p (batch, K): a size you set, checked, or what leaves out under tail."""
        if self.dim:
            check.size(self, self.dim, p.max(0), 1e-6 if tail == TAIL else 1e-4)  # only a mixture has another tail
            return self.dim
        rest = np.cumsum(p.max(0)[::-1])[::-1]
        return self._many(max(1, int(np.argmax(np.append(rest, 0) <= tail))))

    def _many(self, d, cap=CAP):
        """d levels, refused past cap on a mode of free size, before the memory is taken."""
        if self.dim is None and d > cap:
            raise PhysicsError(
                f"This state needs about {d} levels of {check._name(self)}, past the limit of {CAP}."
                " Use fewer quanta, or set dim= on the mode to go past it."
            )
        return d

    def coherent(self, alpha):
        """The state a classical drive leaves: mean a = alpha. A list gives a swept state."""
        check.finite(alpha, "alpha"), _bare(alpha, "alpha")
        (al,), ax = _swept("A state", alpha)
        mu = np.abs(al).max() ** 2
        k = np.arange(max(self._many(int(mu + 12 * mu**0.5 + 30), 4 * CAP), self.dim or 0))
        logf = np.append(0, np.cumsum(np.log(k[1:])))  # log k!
        amp = np.exp(
            np.outer(np.log(np.abs(al) + 1e-300) + 1j * np.angle(al), k) - logf / 2 - np.abs(al)[:, None] ** 2 / 2
        )
        amp = amp[:, : self._cut(abs(amp) ** 2)]
        return _state(self, (amp / np.linalg.norm(amp, axis=1, keepdims=True))[..., None], ax)

    def _gate(self, name, gen, x, arg):
        """exp(gen(N)), gen anti-Hermitian, cut to its top-left block: N doubles until that block holds still."""

        def m(d):
            old, N = None, 2 * d + 32
            while N < 4000:  # from there numpy's eigh fails on a Mac (Accelerate's zheevd)
                e, u = np.linalg.eigh(1j * gen(N))
                g = (u[:d] * np.exp(-1j * e)) @ u[:d].conj().T
                if old is not None and abs(g - old).max() < 1e-10:
                    return g
                old, N = g, 2 * N
            raise PhysicsError(f"{name} reaches past {N // 2} levels. Use a smaller value.")

        return _one(self, name, m, x, arg)

    def D(self, alpha):
        """Displacement: moves a state by alpha, so D(alpha) * ket(0) is coherent(alpha)."""
        al = _fixed(alpha, "D")
        return self._gate(
            "D", lambda N: al * _low(N).T - np.conj(al) * _low(N), al * self.a.dag - np.conj(al) * self.a, al
        )

    def S(self, r):
        """Squeezing: x shrinks by exp(-r) for a real r."""
        r = _fixed(r, "S")
        gen = (np.conj(r) * self.a * self.a - r * self.a.dag * self.a.dag) / 2
        return self._gate("S", lambda N: (np.conj(r) * _low(N) @ _low(N) - r * _low(N).T @ _low(N).T) / 2, gen, r)


class _Shared(Part):
    """What q.modes makes: modes that share at most `most` photons, as one part. Its levels are op.shells."""

    def __init__(self, n, most, name):
        # another n or most is another part, also under the same name
        super().__init__(name and f"{name}, {n} sharing {most}", comb(n + most, n), "mode")
        self.most, self.on = most, set(range(n))  # on: the modes a state speaks about, the others being empty
        self.modes = [_Share(self, k, name and f"{name}{k}") for k in range(n)]

    def __repr__(self):
        return f"{len(self.modes)} modes sharing {self.most} photons"

    @cached_property
    def n(self):
        return sum(m.n for m in self.modes)

    def ket(self, k):  # a run starts a part it has no state for in ket(0)
        return self.modes[0].ket(k)

    def only(self, on):
        g = copy(self)
        g.on = set(on)
        return g


class _Share(mode):
    """One of the modes of a _Shared."""

    def __init__(self, all, k, name):
        super().__init__(name, all.most + 1)
        self.all, self.k = all, k

    def _step(self, x):
        g = self.all
        return Op([Term(fn(1), (Prim((g,), "word", Word(len(g.modes), g.most, [(self.k, x)])),))])

    a, n = cached_property(lambda self: self._step(-1)), cached_property(lambda self: self._step(0))

    def _gate(self, name, gen, x, arg):
        return exp(x)

    def ket(self, k):
        return super().ket(k)._pack()

    def coherent(self, alpha):
        return super().coherent(alpha)._pack()

    def thermal(self, nth=None, T=None, w=None):
        return super().thermal(nth, T, w)._pack()


def modes(n, most, name=None):
    """n modes that hold at most `most` photons together, for many modes with few photons: far fewer levels than modes
    of their own. Each works as a q.mode, and starts empty. A state or a run that needs more photons is refused."""
    for x, what in ((n, "n, the number of modes,"), (most, "most, the photons they share,")):
        if not isinstance(x, numbers.Integral) or isinstance(x, bool) or x < 1:
            raise PhysicsError(f"{what} is a whole number, 1 or more, you gave {x!r}.")
    if comb(n + most, n) > 1024:  # ponytail: an operator here is a full matrix, 64 MB at twice this size
        raise PhysicsError(
            f"{n} modes sharing {most} photons have {comb(n + most, n):,} levels, past the limit of 1,024."
            " Use fewer modes, or a smaller most."
        )
    return _Shared(int(n), int(most), name).modes


class qudit(_Ladder):
    """d levels, with a and n as for a mode."""

    def __init__(self, d, name=None):
        super().__init__(name, _size(d, "qudit"), "qudit")


class fermion(_Ladder):
    """Empty or full. Signs between fermions follow their order in the run."""

    def __init__(self, name=None):
        super().__init__(name, 2, "fermion")

    def homodyne(self, *args, **kw):
        raise PhysicsError(f"A fermion shows no current, only clicks: use {check._name(self)}.count(k).")

    heterodyne = homodyne


X, Y, Z = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])


class qubit(_Ladder):
    """Two levels: n is 1 when excited, z = 1 - 2n is +1 on the ground state."""

    def __init__(self, name=None):
        super().__init__(name, 2, "qubit")

    x, y, z = _prop("x", X), _prop("y", Y), _prop("z", Z)
    h, s, t = (
        _prop("h", (X + Z) / 2**0.5),
        _prop("s", np.diag([1, 1j])),
        _prop("t", np.diag([1, np.exp(1j * np.pi / 4)])),
    )

    def _r(self, o, th):
        th = _angle(th) / 2
        return o * (-1j * sin(th)) + cos(th)

    def rx(self, th):
        """Turns by th about x: exp(-i th x / 2). A list gives one turn per value."""
        return self._r(self.x, th)

    def ry(self, th):
        return self._r(self.y, th)

    def rz(self, th):
        return self._r(self.z, th)

    def p(self, phi):
        """Phase gate: turns level 1 by phi. A list gives one gate per value."""
        return 1 + (exp(1j * _angle(phi)) - 1) * self.n


class spin(_Part):
    """Spin j: 1/2, 1, 3/2, ... Level 0 is m = +j."""

    def __init__(self, j, name=None):
        if isinstance(j, (str, bool)) or j is None:
            raise PhysicsError(f"A spin is 1/2, 1, 3/2, ... as a number, as q.spin(0.5). You gave {j!r}.")
        j = check.spin(j)
        if j.size != 1:
            raise PhysicsError(f"A spin has one j, you gave {j.tolist()}. Make one spin for each.")
        self.j = j[0]
        super().__init__(name, int(round(2 * self.j)) + 1, "spin")

    @cached_property
    def jz(self):
        return _one(self, "jz", lambda d: np.diag(self.j - np.arange(d)))

    @cached_property
    def jp(self):
        m = self.j - np.arange(1, self.dim)
        return _one(self, "jp", lambda d: np.diag(np.sqrt(self.j * (self.j + 1) - m * (m + 1)), 1))

    def coherent(self, theta, phi=0):
        """Every half spin points at angle theta from +z, and phi around z from x. A list gives a swept state."""
        for x, name in ((theta, "theta"), (phi, "phi")):
            _angle(x, name)
        (th, ph), ax = _swept("A state", theta, phi)
        k, N = np.arange(self.dim), self.dim - 1
        logc = np.append(0, np.cumsum(np.log((N - k[:-1]) / k[1:])))  # log of N over k, as in mode.coherent
        up, down = (np.log(x + 1e-300)[:, None] for x in (np.cos(th / 2), np.sin(th / 2)))
        v = np.exp(logc / 2 + up * (N - k) + (down + 1j * ph[:, None]) * k)
        return _state(self, (v / np.linalg.norm(v, axis=1, keepdims=True))[..., None], ax)

    def loss(self, *args, **kw):
        raise PhysicsError(
            f"A spin has no built-in noise. Use q.jump({check._name(self)}.jm, k) to lower m, or"
            f" q.jump({check._name(self)}.jz, k) to dephase."
        )

    gain = dephase = noise = loss

    def homodyne(self, *args, **kw):
        raise PhysicsError(f"A spin has no built-in detector. Use q.watch({check._name(self)}.jz, k).")

    heterodyne = count = homodyne

    jm = cached_property(lambda self: self.jp.dag)
    jx = cached_property(lambda self: (self.jp + self.jm) / 2)
    jy = cached_property(lambda self: (self.jp - self.jm) * -0.5j)


class transmon(_Ladder):
    """H = 4 EC (charge - ng)^2 - EJ cos(phase), less its lowest energy, on its lowest dim levels.

    Solved in the charge basis. a and n go by level. A list in EJ, EC, ng or flux gives one term per matrix entry.
    flux, in flux quanta through a loop of two junctions, makes EJ into EJ cos(pi flux). When it changes with time, the
    levels stay those of flux 0, and H moves between them."""

    def __init__(self, EJ, EC, ng=0, name=None, dim=10, flux=0):
        super().__init__(name, _size(dim, "transmon"), "transmon")
        for x, k in ((EJ, "EJ"), (EC, "EC"), (ng, "ng")):
            check.finite(x, k)
        flux = _angle(flux, "flux")
        self._flux = flux if _moves(flux) else None
        (ej, ec, g, f), self._ax = _swept("A transmon", EJ, EC, ng, 0 if self._flux else flux)
        u, uc, ug = (fn(x).dim for x in (EJ, EC, ng))
        if u != uc:
            raise PhysicsError(f"EJ and EC need the same kind of unit, you gave {EJ!r} and {EC!r}.")
        if any(ug):
            raise PhysicsError(f"ng is a number of charges, with no unit, you gave {ng!r}.")
        ej, ec, g = ej.real, ec.real, g.real
        if ej.min() <= 0 or ec.min() <= 0:
            raise PhysicsError(f"EJ and EC must be above 0, you gave EJ = {EJ!r}, EC = {EC!r}.")
        ej = ej * abs(np.cos(np.pi * f.real))  # below 0 it gives the same levels
        if (ej / ec).min() < 20:
            warnings.warn(
                f"EJ/EC is {(ej / ec).min():.3g}, under 20: these levels shift with stray charge ng.", stacklevel=2
            )
        E, Q, W, least = [], [], [], -1.0
        for a, b, c in zip(ej, ec, g):
            N = dim + 30 + int(10 * (a / b) ** 0.25)  # charge states around ng, more as the well deepens
            n = round(c) + np.arange(-N, N + 1)
            well = -a / 2 * (np.eye(len(n), k=1) + np.eye(len(n), k=-1))
            e, v = np.linalg.eigh(np.diag(4 * b * (n - c) ** 2) + well)
            v = v[:, :dim]
            for k in range(dim - 1):  # signs: <k|charge|k+1> 0 or more, so charge is like a + a.dag on every value
                v[:, k + 1] *= np.sign(v[:, k] @ (n * v[:, k + 1])) or 1
            E.append(e[:dim] - e[0])
            Q.append(v.T @ (n[:, None] * v))
            W.append(v.T @ well @ v)
            # how far cos(pi flux) may fall before dim levels get one of the lowest 3 wrong
            for x in np.linspace(1, -1, 41) if self._flux else ():
                cut = np.linalg.eigvalsh(np.diag(e[:dim]) + (x - 1) * W[-1])[:3]
                true = np.linalg.eigvalsh(np.diag(4 * b * (n - c) ** 2) + x * well)[: len(cut)]
                if abs(cut - true).max() > 1e-4 * (e[1] - e[0]):
                    least = max(least, x + 0.05)
                    break
        self._E, self._Q, self._W, self._unit = np.array(E), np.array(Q), np.array(W), Qty(1.0, u)
        self._least = least

    @cached_property
    def H(self):
        H = self._entries("H", self._E[:, :, None] * np.eye(self.dim)) * self._unit
        return H + (cos(np.pi * self._flux) - 1) * self._well * self._unit if self._flux else H

    @cached_property
    def _well(self):
        """-EJ cos(phase)."""
        return self._entries("_well", self._W)

    @cached_property
    def charge(self):
        return self._entries("charge", self._Q)

    def _entries(self, name, M):
        """M (batch, d, d) as an operator: one matrix, or when swept one term per entry on the sweep's axis."""
        if self._ax is None:
            return _one(self, name, lambda d: M[0][:d, :d])
        one = np.eye(M.shape[1])
        jk = zip(*np.nonzero(abs(M).max(0) > 1e-12 * abs(M).max()))
        return sum(
            self._ax.like(M[:, j, k])
            * _one(self, f"{name}[{j},{k}]", lambda d, j=j, k=k: np.outer(one[j], one[k])[:d, :d])
            for j, k in jk
        )

    def _steps(self):
        s, w = self._E / self._E[:, 1:2], self._E[:, 1]
        if self._ax is None:
            return list(s[0]), w[0] * self._unit
        return [self._ax.like(x) for x in s.T], self._ax.like(w) * self._unit
