"""Units: numbers that carry powers of (second, kelvin). A frequency unit holds its own 2 pi."""

from numbers import Number
from operator import ge, gt, le, lt

import numpy as np

from qlay.check import PhysicsError

KIND = {(-1, 0): "a rate", (1, 0): "a time", (0, 1): "a temperature", (0, 0): "no unit"}
NUMPY = "This has a unit. Divide by one first, as in r.t / q.us."


class Qty:
    """val in seconds and kelvin (a rate in 1/s, so 1 GHz is 2 pi 1e9); dim the powers of (second, kelvin)."""

    def __array_ufunc__(self, uf, method, *args, **kw):  # numpy's + - * / come to ours; the rest needs a plain number
        do = {np.add: "add", np.subtract: "sub", np.multiply: "mul", np.true_divide: "truediv"}
        if uf not in do or method != "__call__" or kw or len(args) != 2:
            raise PhysicsError(NUMPY)
        a, b = args
        return getattr(a, f"__{do[uf]}__")(b) if isinstance(a, Qty) else getattr(b, f"__r{do[uf]}__")(a)

    def __array__(self, dtype=None, copy=None):  # np.asarray, and matplotlib through it
        raise PhysicsError(NUMPY)

    def __getitem__(self, i):  # e[1] - e[0], slices
        return Qty(np.asarray(self.val)[i], self.dim)

    def __iter__(self):
        return (Qty(v, self.dim) for v in np.asarray(self.val))

    def __len__(self):
        return len(self.val)

    def __bool__(self):
        return bool(self.val)

    def __eq__(self, o):  # to 10 digits, as the hash, one answer per value; 0 needs no unit, as in a sum
        o = _qty(o)
        if o is None:
            return False
        a, b = _ten(self.val), _ten(o.val)
        return (a == b) & ((self.dim == o.dim) | (a == 0))

    def __ne__(self, o):
        return (self == o) ^ True

    def __hash__(self):  # an array has none, as in numpy
        return hash(_ten(self.val))

    def _than(self, o, f):
        self + o  # two kinds of unit: the message of a sum
        return f(_ten(self.val), _ten(_qty(o).val))

    __lt__, __le__, __gt__, __ge__ = (lambda self, o, f=f: self._than(o, f) for f in (lt, le, gt, ge))

    def __array_function__(self, func, types, args, kwargs):
        if func is np.linspace:
            raise PhysicsError("np.linspace takes plain numbers. Multiply after: np.linspace(0, 100, 101) * q.ns.")
        return func._implementation(*args, **kwargs)

    def __init__(self, val, dim):
        self.val, self.dim = val, tuple(dim)

    def __add__(self, o):
        o = _qty(o)
        if o is None:
            return NotImplemented
        if o.dim != self.dim:
            if any(o.dim) or np.any(o.val):
                raise mix(self, o)
            o = Qty(o.val, self.dim)  # zero needs no unit, so sum() works
        return _make(self.val + o.val, self.dim)

    __radd__ = __add__

    def __sub__(self, o):
        o = _qty(o)
        return NotImplemented if o is None else self + -o

    def __rsub__(self, o):
        return -(self - o)

    def __neg__(self):
        return Qty(-self.val, self.dim)

    def __mul__(self, o):
        o = _qty(o)
        return NotImplemented if o is None else _make(self.val * o.val, _add(self.dim, o.dim, 1))

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = _qty(o)
        return NotImplemented if o is None else _make(self.val / o.val, _add(self.dim, o.dim, -1))

    def __rtruediv__(self, o):
        o = _qty(o)
        return NotImplemented if o is None else _make(o.val / self.val, _add(o.dim, self.dim, -1))

    def __pow__(self, p):
        if not isinstance(p, Number):
            return NotImplemented
        return _make(self.val**p, tuple(d * p for d in self.dim))

    def __abs__(self):
        return Qty(abs(self.val), self.dim)

    # as an array has them, in the same unit
    real, imag = (property(lambda self, f=f: Qty(f(self.val), self.dim)) for f in (np.real, np.imag))
    conj, sum, mean, std, min, max = (
        lambda self, *a, f=f, **k: Qty(f(self.val, *a, **k), self.dim)
        for f in (np.conj, np.sum, np.mean, np.std, np.min, np.max)
    )

    def var(self, *a, **k):
        return Qty(np.var(self.val, *a, **k), _add(self.dim, self.dim, 1))

    @property
    def shape(self):
        return np.shape(self.val)

    def __format__(self, spec):  # f"{t[-1]:g}" gives "50 ns"; with no spec, as repr
        if not spec:
            return repr(self)
        name, u = unit(self)
        return f"{self.val / u:{spec}} {name}".rstrip()

    def __float__(self):
        raise PhysicsError(f"{self} has a unit. Divide by the unit you want first, as in float(x / q.GHz).")

    def __repr__(self):
        name, u = unit(self)
        x = self.val / u
        return (f"{x:.3g}" if np.ndim(x) == 0 else np.array2string(np.asarray(x), precision=3)) + f" {name}".rstrip()


GHz, MHz, kHz = (Qty(2 * np.pi * x, (-1, 0)) for x in (1e9, 1e6, 1e3))
ms, us, ns = (Qty(x, (1, 0)) for x in (1e-3, 1e-6, 1e-9))
mK = Qty(1e-3, (0, 1))
# an energy counts as the rate E / hbar, and prints as one
meV, eV, J = (Qty(2 * np.pi * x / 6.62607015e-34, (-1, 0)) for x in (1.602176634e-22, 1.602176634e-19, 1))
UNITS = {"GHz": GHz, "MHz": MHz, "kHz": kHz, "ms": ms, "us": us, "ns": ns, "mK": mK}  # biggest first


def unit(x):
    """The nearest unit for x, a Qty: its name and its size, as in ("ns", 1e-9). A power of one is named so: GHz^2."""
    m, units = np.max(np.abs(x.val), initial=0), []
    for n, u in UNITS.items() if any(x.dim) else ():
        p = np.dot(x.dim, u.dim) / np.dot(u.dim, u.dim)  # x's unit is u's to the power p
        if p > 0 and np.allclose(np.multiply(p, u.dim), x.dim):
            units.append((n if p == 1 else f"{n}^{p:g}", u.val**p))
    units = units or [(si(x.dim), 1)]
    return next((u for u in units if m >= u[1]), units[-1])


def split(x):
    """(val, dim); a plain number gives (x, (0, 0)). A list of Qty in one kind of unit gives one array."""
    if isinstance(x, (list, tuple)) and any(isinstance(e, Qty) for e in x):
        q = [_qty(e) for e in x]
        a = next(e for e in q if any(e.dim))
        for e in q:
            if e.dim != a.dim and (any(e.dim) or np.any(e.val)):
                raise mix(a, e)
        return np.array([e.val for e in q]), a.dim
    return (x.val, x.dim) if isinstance(x, Qty) else (x, (0, 0))


def si(dim):
    return " ".join(f"{u}^{p:g}" for u, p in zip("sK", dim) if p)


def mix(a, b):
    """The error for adding a and b, which differ in unit. Both have a dim."""
    k = [KIND.get(tuple(d), "unit " + si(d)) for d in (a.dim, b.dim)]
    return PhysicsError(
        f"Can't add {a} ({k[0]}) and {b} ({k[1]}). Give both the same kind of unit, or use no units at all."
    )


def _qty(o):
    if isinstance(o, Qty):
        return o
    if isinstance(o, (Number, np.ndarray, list, tuple, range)) and getattr(o, "__array_ufunc__", 0) is not None:
        return Qty(np.asarray(o), (0, 0))  # not op.Noise, a list that does the work itself


def _ten(x):
    """Each number to 10 digits, as a plain Python number: only a complex one stays complex, which has no order."""
    ten = lambda v: complex(f"{v:.9e}") if np.imag(v) else float(f"{np.real(v):.9e}")  # noqa: E731
    return np.vectorize(ten, otypes=[object])(x)[()]


def _add(a, b, s):
    return tuple(x + s * y for x, y in zip(a, b))


def _make(val, dim):
    """A Qty, or a plain number once no unit is left."""
    return Qty(val, dim) if any(dim) else val
