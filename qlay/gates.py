"""Gates on two or more parts: cx cy cz cp swap iswap ccx cswap qft. The first one or two control."""

from numbers import Number

import numpy as np

from .check import PhysicsError
from .fn import cos, sin
from .op import Part, exp, op
from .parts import _angle


def _check(name, parts, d=None):
    """parts are different, and all of one fixed size, d when it is given."""
    for p in parts:
        if not isinstance(p, Part):
            raise PhysicsError(f"{name} goes on parts, as q.{name}(A, B), you gave {p!r}.")
    if len(set(parts)) < len(parts):
        raise PhysicsError(
            f"{name} needs {'two' if len(parts) == 2 else 'three'} different parts, you gave {list(parts)}."
        )
    if any(p.dim is None or p.dim != (d or parts[0].dim) for p in parts):
        raise PhysicsError(f"{name} needs parts of {d or 'the same fixed number of'} levels, you gave {list(parts)}.")


def cx(c, t):
    """Flips t when c is 1."""
    _check("cx", (c, t), 2)
    return op(np.eye(4)[[0, 1, 3, 2]], c, t)


def cy(c, t):
    """The y of t when c is 1."""
    _check("cy", (c, t), 2)
    return op([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, -1j], [0, 0, 1j, 0]], c, t)


def cz(a, b):
    """A minus sign when both are 1."""
    _check("cz", (a, b), 2)
    return op(np.diag([1, 1, 1, -1]), a, b)


def cp(a, b, phi):
    """Turns the state where both are 1 by the phase phi. A list gives one gate per value."""
    _check("cp", (a, b), 2)
    return 1 + (exp(1j * _angle(phi)) - 1) * op(np.diag([0, 0, 0, 1]), a, b)


def swap(a, b, power=1):
    """Swaps two parts of the same size. power=0.5 is half of it: two of those make one swap."""
    _check("swap", (a, b))
    d, turn = a.dim, exp(1j * np.pi * _angle(power, "power"))
    s = op(np.eye(d * d).reshape(d, d, d, d).transpose(1, 0, 2, 3).reshape(d * d, d * d), a, b)
    return s if isinstance(power, Number) and power == 1 else (1 + turn) / 2 + (1 - turn) / 2 * s


def iswap(a, b, power=1):
    """Swaps two parts of 2 levels, and turns what moves by i. power=0.5 is half of it."""
    _check("iswap", (a, b), 2)
    th = np.pi / 2 * _angle(power, "power")
    stay, move = op(np.diag([0, 1, 1, 0]), a, b), op(np.diag([0, 1, 1, 0])[[0, 2, 1, 3]], a, b)
    return 1 + (cos(th) - 1) * stay + 1j * sin(th) * move


def ccx(a, b, t):
    """Flips t when a and b are both 1."""
    _check("ccx", (a, b, t), 2)
    return op(np.eye(8)[[0, 1, 2, 3, 4, 5, 7, 6]], a, b, t)


def cswap(c, a, b):
    """Swaps a and b, two parts of any one size, when c is 1."""
    _check("cswap", (c,), 2)
    _check("cswap", (a, b))
    if c in (a, b):
        raise PhysicsError(f"cswap needs three different parts, you gave {[c, a, b]}.")
    on = op(np.diag([0, 1]), c)
    return 1 - on + on * swap(a, b)


def qft(*parts):
    """The quantum Fourier transform over all levels of these parts, the first part slowest."""
    _check("qft", parts[:1])
    if any(p.dim is None for p in parts) or len(set(parts)) < len(parts):
        raise PhysicsError(f"qft needs different parts of a fixed size each, you gave {list(parts)}.")
    N = int(np.prod([p.dim for p in parts]))
    if N > 4096:
        raise PhysicsError(f"These {len(parts)} parts have {N:,} levels together. One qft takes 4,096 at most.")
    k = np.arange(N)
    return op(np.exp(2j * np.pi * (np.outer(k, k) % N) / N) / N**0.5, *parts)
