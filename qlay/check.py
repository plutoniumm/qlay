"""What nature does not allow. Every message says what is wrong, what was given and what to do.

fn and units import PhysicsError from here, so this file imports them inside its functions only.
"""

import inspect
from functools import reduce
from math import prod
from operator import matmul

import numpy as np


class PhysicsError(ValueError):
    """An input or an answer that physics does not allow."""


def _times(t):
    """The run's times: 1000 even ones from the first to the last, and the saved ones. No run yet gives t = 0 only."""
    from . import units as U

    if t is None:
        return np.zeros(1)
    x = np.ravel(np.real(U.split(t)[0])).astype(float)
    x = np.append(0.0, x) if x.size == 1 else x  # a number t runs from 0
    return np.union1d(np.linspace(x.min(), x.max(), 1000), x)


def _live(f, why=("t", "mean")):
    """f changes with time: by itself, or as the state does."""
    return f.op in why or any(_live(x, why) for x in f.args if hasattr(x, "op"))


def _vals(xs, t=None, how=None):
    """Each of xs for every swept entry at the run's times, as (time, batch) arrays on shared axes. One time if fixed.
    how: _bulk for how large its terms are, in place of its value."""
    from . import fn as F

    fs = [F.fn(x) for x in xs]
    s = F.sweeps(*fs)
    with np.errstate(all="ignore"):  # a complex time divides as numpy does: 1/t at t = 0 is inf, not an exception
        ts = _times(t)
        return [(how or F.at)(f, (ts if _live(f) else ts[:1]).astype(complex), s) for f in fs]  # all times at once


def _bulk(f, t, s):
    """As fn.at, but with every term counted by its size, so that nothing cancels: f is known to about 1e-16 of this."""
    from .fn import at

    if f.op in ("+", "*", "conj"):
        return reduce(np.add if f.op == "+" else np.multiply, [_bulk(x, t, s) for x in f.args])
    if f.op in ("/", "**"):
        a, b = _bulk(f.args[0], t, s), at(f.args[1], t, s)
        return a / abs(b) if f.op == "/" else a**b.real
    return abs(at(f, t, s))


def below(k, v, t=None):
    """Where v, the real values of k over the run t, is under 0 by more than rounding can do."""
    return v < -1e-12 * _vals([k], t, _bulk)[0]


def _tu(t):
    from . import units as U

    return (0, 0) if t is None else tuple(U.split(t)[1])


def _when(v, i, b, t):
    """' at t = 1.57' when the value changes with time, else nothing."""
    return "" if np.unique(v[:, b]).size == 1 else f" at t = {_show(_times(t)[i], _tu(t))}"


def _real(xs, names, t=None):
    """xs over the run as real (time, batch) arrays on shared axes, with their units.

    None when one changes with time and there is no run yet: the run checks it again at its own times.
    """
    from . import fn as F

    fs = [F.fn(x) for x in xs]
    if t is None and any(map(_live, fs)):
        return None
    out = []
    for f, v, name in zip(fs, _vals(fs, t), names):
        dim = _dim(f, _tu(t))
        bad = np.argwhere(~np.isfinite(v) | (v.imag != 0))
        if bad.size:
            i, b = bad[0]
            raise PhysicsError(
                f"{name} must be a real number, you gave {_show(v[i, b], dim)}{_when(v, i, b, t)}. Give a real number."
            )
        out.append((v.real, dim))
    return out


def _show(v, dim=(0, 0)):
    """A value as a person writes it: 200 us, -0.05, 0.1j."""
    from . import units as U

    v = complex(v)
    if v.imag == 0:
        return repr(U.Qty(v.real, dim)) if dim and any(dim) else f"{v.real:g}"
    return f"{v.imag:g}j" if v.real == 0 else f"{v:g}".strip("()")


def _name(part, order=()):
    """What the user calls a part: their variable for it, or its place in their list, S[3], else its own name, else its
    kind, numbered by its place among the unnamed parts of that kind in order (H's parts) when there are more: qubit 3.
    """
    if getattr(part, "modes", ()):  # shared modes: no one variable holds them all
        ns = [_name(m, order) for m in part.modes]
        return f"{', '.join(ns if len(ns) < 5 else [*ns[:2], '...', ns[-1]])} (most={part.most} photons in q.modes)"
    f, seen = inspect.currentframe(), []
    while f:
        if f.f_globals.get("__name__", "").split(".")[0] != "qlay":
            seen += [
                (k, v) for k, v in {**f.f_globals, **f.f_locals}.items() if not k.startswith("_")
            ]  # not IPython's _
        f = f.f_back
    hit = [k for k, v in seen if v is part]  # a variable anywhere first, then a place in a list
    hit += [
        f"{k}[{[x is part for x in v].index(True)}]" for k, v in seen if type(v) is list and any(x is part for x in v)
    ]
    if hit:
        return hit[0]
    same = [q for q in order if q.kind == part.kind and not q.name]
    return part.name or (f"{part.kind} {same.index(part)}" if len(same) > 1 and part in same else part.kind)


def _this(p, order=()):
    n = _name(p, order)
    return f"This {p.kind}" if n == p.kind else f"This {p.kind}, {n},"


def _canon(f, order):
    """The product with factors on different parts sorted by part, the sign that costs between fermions, and a key.

    A factor is known by its own small matrix, so a.dag of a.dag is a, n is its own mirror, and no run size is needed.
    """
    from .op import mark

    f = list(f)
    first = lambda x: min(order.index(q) for q in x.parts)  # noqa: E731
    odd = lambda x: x.parts[0].kind == "fermion" and len(x.parts) == 1 and not np.diag(x.mat([2])).any()  # noqa
    sign = 1
    for i in range(len(f)):
        for j in range(len(f) - 1 - i):
            x, y = f[j], f[j + 1]
            if first(y) < first(x) and not set(x.parts) & set(y.parts):
                f[j], f[j + 1] = y, x
                sign *= -1 if odd(x) and odd(y) else 1
    return sign, f, tuple((tuple(order.index(q) for q in p.parts), mark(p)) for p in f)


def _zero(f):
    """A product that is 0 on a part with a fixed size, such as A.a*A.a on a qubit."""
    for q in {q for p in f for q in p.parts if q.dim}:
        ps = [p for p in f if q in p.parts]
        if all(len(p.parts) == 1 for p in ps) and not reduce(matmul, [p.mat([q.dim]) for p in ps]).any():
            return True
    return False


def _term(c, f, order=()):
    def one(p):
        if hasattr(p.mat, "say"):  # shared modes
            return p.mat.say([_name(m, order) for m in p.parts[0].modes])
        names, name = [_name(q, order) for q in p.parts], p.name.replace("†", ".dag")
        if len(names) == 1 and " " not in names[0] and p.name.rstrip("†") not in ("op", "exp"):
            return f"{names[0]}.{name}"
        return f"{name}({', '.join(names)})"

    s = "*".join(map(one, f))
    return {"1": s, "-1": "-" + s}.get(c, f"{c}*{s}" if s else c)


def _coef(v, c, sign=0):
    """A term's number: its value in its unit when fixed, else its formula (conj of it for a mirror)."""
    if np.unique(v).size == 1:
        return _show(v[0], c.dim)
    return f"{'-' * (sign < 0)}conj({c!r})" if sign else repr(c)


def herm(H, t=None):
    """H equals its mirror term by term at the run's times t, so its energies are real. Needs no size, and names the
    term with no partner. Without t, terms that change with time are left for the run to check."""
    if not hasattr(H, "terms"):
        v = _vals([H])[0]
        if np.any(v.imag):
            raise PhysicsError(f"H must have real energies, you gave {_show(v[0, 0])}. Use a real number.")
        return H
    order, sums, first, seen, live, kept, fails = list(H.parts), {}, {}, {}, set(), [], {}
    [_flux(p, t) for p in order if t is not None and getattr(p, "_flux", None)]
    for x, v in zip(H.terms, _vals([x.c for x in H.terms], t)):
        if _zero(x.f):
            continue
        s, f, k = _canon(x.f, order)
        if t is None and _live(x.c):
            live.add(k)
        elif not np.isfinite(v).all():
            i, b = np.argwhere(~np.isfinite(v))[0]
            raise PhysicsError(
                f"H can't be NaN or infinity, but this term is {_show(v[i, b])}{_when(v, i, b, t)}: {_term(repr(x.c), f, order)}."
                " Change its formula so it is a number at every time."
            )
        sums[k] = sums.get(k, 0) + s * v
        kept.append((x, v, k))
        first.setdefault(k, (f, x.c))
        seen.update(zip(k, f))
    big = max([np.abs(v).max() for k, v in sums.items() if k not in live] + [0])
    for k, v in sums.items():
        f, c = first[k]
        s, m, mk = _canon([p.dag() for p in reversed(f)], order)
        if k in live or mk in live:
            continue  # changes with time: the run checks it at its own times
        m = [seen.get(i, p) for i, p in zip(mk, m)]  # show the mirror as H writes it
        have, want = sums.get(mk, 0 * v), s * np.conj(v)
        if np.abs(have - want).max() <= 1e-9 * big:
            continue
        v, have, want = (x.ravel() for x in np.broadcast_arrays(v, have, want))  # one may change in time
        this = _term(_coef(v, c), f, order)
        mirror = _term(_coef(want, c, s), m, order)
        if mk == k:
            fails[k] = f"This term is its own mirror, so its number must be real: {this}. Use a real number."
        elif mk in sums:
            other = _term(_coef(have, first[mk][1]), m, order)
            fails[k] = f"This term and its partner do not match: {this} and {other}. Make the partner {mirror}"
        else:  # the mirror as a student writes it: the factors turned round, each with .dag, and no fermion sign
            mirror = _term(_coef(np.conj(v), c, 1), [p.dag() for p in reversed(f)], order)
            fails[k] = f"This term has no partner: {this}. Add its mirror: {mirror}"
    if fails and not _rest([(x, v) for x, v, k in kept if k in fails]):
        raise PhysicsError("H must have real energies. " + next(iter(fails.values())))
    return H


def _flux(p, t):
    """Refuses a transmon whose flux goes, at the run's times t, where its levels, those of flux 0, are too few."""
    f = _vals([p._flux], t)[0].real
    bad = np.argwhere(np.cos(np.pi * f) < p._least - 1e-9)
    if bad.size:
        i, b = bad[0]
        raise PhysicsError(
            f"The flux of {_name(p)} reaches {_show(f[i, b])}{_when(f, i, b, t)}, where its {p.dim} levels no longer hold"
            f" the lowest ones. Give it more, as q.transmon(..., dim={2 * p.dim})."
        )


def _rest(xs):
    """Terms with no partner, as (term, values over time and batch), may still be Hermitian together, as a*n + n*a.dag.

    They are, when their matrix on their own parts is its own mirror at every time: the cut rule makes that block exact.
    A mode takes 6 levels, or as many as show the longest term. Too big together: one matrix per group of terms that
    share parts.
    """
    from . import fn as F
    from .low import mat
    from .op import Op, Term

    on = lambda g: list(dict.fromkeys(q for x, _ in g for p in x.f for q in p.parts))  # noqa: E731
    long = lambda x, q: 1 + sum(dict(zip(p.parts, p.size)).get(q, 1) for p in x.f if q in p.parts)  # noqa: E731
    size = lambda g: [q.dim or max(6, *(long(x, q) for x, _ in g)) for q in on(g)]  # noqa: E731
    for g in [xs] if prod(size(xs)) <= 4096 else _groups(xs):
        ps, dims = on(g), size(g)
        if prod(dims) > 4096:
            return False  # ponytail: too big for one matrix, the term-by-term verdict stands
        m = np.array([mat(Op([Term(F.fn(1), x.f)]), ps, dims) for x, _ in g])
        c = np.array([np.broadcast_to(v, (max(len(v) for _, v in g), v.shape[1])) for _, v in g])  # (term, time, batch)
        tol = 1e-9 * np.abs(c).max() * np.abs(m).max()
        for i in range(c.shape[1]):
            r = np.tensordot(c[:, i], m, (0, 0))
            if np.abs(r - r.conj().swapaxes(-1, -2)).max() > tol:
                return False
    return True


def _groups(xs):
    """xs, (term, values) pairs, in groups that share no part."""
    gs = []
    for x in xs:
        ps, members = {q for p in x[0].f for q in p.parts}, [x]
        for g in [g for g in gs if g[0] & ps]:
            gs.remove(g)
            ps, members = ps | g[0], g[1] + members
        gs.append((ps, members))
    return [m for _, m in gs]


def total(v):
    """v rescaled to total chance 1."""
    v = np.asarray(v, complex)
    n = np.sum(np.abs(v) ** 2)
    if not n > 1e-20:
        raise PhysicsError(
            "This state has nothing left. Its parts cancel out, or an operator leaves nothing of it: that outcome has"
            " chance 0."
        )
    return v / n**0.5


def rho(array, tol):
    """A vector or a density matrix, checked, as V with rho = V V†. A slip under tol is repaired."""
    finite(array, "the state")
    a = np.asarray(array, complex)
    if a.ndim == 2 and a.shape[1] == 1 != a.shape[0]:
        a = a[:, 0]  # a column, as QuTiP's .full() gives
    if a.ndim == 1:
        w, v = np.array([np.sum(np.abs(a) ** 2)]), a[:, None] / max(np.linalg.norm(a), 1e-300)
        fix = "Divide it by its length, v / np.linalg.norm(v)"
    elif a.ndim == 2 and a.shape[0] == a.shape[1]:
        if np.abs(a - a.conj().T).max() > tol:
            raise PhysicsError(
                "A density matrix must equal its own mirror (conjugate transpose), and this one does not."
                " Check the array: rho[i, j] must be the conjugate of rho[j, i]."
            )
        w, v = np.linalg.eigh((a + a.conj().T) / 2)
        fix = "Divide it by its trace, rho / np.trace(rho)"
    else:
        raise PhysicsError(f"A state is a vector or a square matrix, you gave shape {a.shape}. Give one of those.")
    if w.min() < -tol:
        raise PhysicsError(f"This state has a {100 * w.min():.3g}% chance of one outcome. Chances can't be negative.")
    if abs(w.sum() - 1) > tol:
        raise PhysicsError(f"This state's total chance is {w.sum():.6g}, not 1. {fix}.")
    keep = w > 1e-14
    return v[:, keep] * np.sqrt(w[keep] / w[keep].sum())


def rate(k, name, t=None):
    """A rate is a real number, 0 or more, over the whole run t: 1000 even times and the saved ones. One that only
    rounding takes below 0, as step(1) - step(2) may be after 2, is fine: run._zeroed takes it as 0."""
    r = _real([k], [name], t)
    if r is not None:
        ((v, dim),) = r
        bad = np.argwhere(below(k, v, t))
        if bad.size:
            i, b = bad[0]
            raise PhysicsError(
                f"{name} can't be negative, you gave {_show(v[i, b], dim)}{_when(v, i, b, t)}. Use 0 or more: q.run"
                " takes none below 0, not even with check=False. bath.run follows a rate that falls below 0 for a while."
            )
    return k


def temp(x, part, hot=None):
    """Thermal photons are 0 or more. So is a temperature, except on a qubit or spin, which may be turned over.
    hot: x is a temperature. Left out, x is one when it has a unit."""
    from . import fn as F

    hot = any(F.fn(x).dim or ()) if hot is None else hot
    r = _real([x], ["a temperature" if hot else "thermal photons"])
    if r is None:
        return x
    v, dim = r[0]
    kind = getattr(part, "kind", part)
    if v.min() >= 0 or hot and kind in ("qubit", "spin"):
        return x
    if hot:
        where = "a cavity" if kind == "mode" else f"a {kind}"
        raise PhysicsError(
            f"temperature can't be below 0 K for {where}, you gave {_show(v.min(), dim)}. Use 0 K or more."
        )
    over = (
        " To turn a qubit or spin over, use gain, or thermal(T=, w=) with T below 0."
        if kind in ("qubit", "spin")
        else ""
    )
    raise PhysicsError(f"thermal photons can't be below 0, you gave {_show(v.min())}. Use 0 or more.{over}")


def times(T1, T2):
    """T1 and T2 are above 0, and T2 is at most 2 T1."""
    r = _real([T1, T2], ["T1", "T2"])
    if r is None:
        return T1, T2
    (a, da), (b, db) = r
    if da != db:
        raise PhysicsError(
            f"T1 and T2 need the same unit, you gave {_show(a.flat[0], da)} and {_show(b.flat[0], db)}."
            " Give both in us, or both plain."
        )
    if a.min() <= 0 or b.min() <= 0:
        raise PhysicsError(
            f"T1 and T2 must be above 0, you gave T1 = {_show(a.min(), da)}, T2 = {_show(b.min(), db)}. Give times above 0."
        )
    i = np.argmax(b - 2 * a)
    two, b = _show((2 * a).flat[i], da), b.flat[i]
    if b > 2 * a.flat[i] * (1 + 1e-9):
        raise PhysicsError(f"T2 can be at most twice T1: {two} here, you gave {_show(b, db)}. Use T2 = {two} or less.")
    return T1, T2


def spin(j):
    """A spin is 1/2, 1, 3/2, ... Gives the values as a flat array."""
    r = _real([j], ["spin"])
    j = np.ravel(np.real(j)) if r is None else r[0][0].ravel()
    bad = j[(j <= 0) | (np.abs(2 * j - np.round(2 * j)) > 1e-9)]
    if bad.size:
        raise PhysicsError(f"a spin is 1/2, 1, 3/2, ..., you gave {bad[0]:g}. Use one of those.")
    return j


def finite(x, name):
    """No NaN or infinity anywhere. A formula that changes with time is left for the run."""
    from . import fn as F
    from . import units as U

    if isinstance(x, F.Fn):
        v = np.ravel(_vals([x])[0]) if not _live(x) else np.zeros(1)
    else:
        v = np.ravel(np.asarray(U.split(x)[0], complex))
    if not np.isfinite(v).all():
        raise PhysicsError(f"{name} can't be NaN or infinity, you gave {_show(v[~np.isfinite(v)][0])}. Give a number.")
    return x


def _ops(noise):
    if isinstance(noise, (list, tuple)):
        for x in noise:
            yield from _ops(x)
    elif noise is not None:
        yield noise


def _dim(f, tu):
    """The unit of f, with t in the run's time unit tu. What goes into sin, cos and exp must have none."""
    from . import units as U

    kind = lambda d: U.KIND.get(tuple(d), "in " + U.si(d))  # noqa: E731
    if f.op == "t":
        return tu
    if f.op == "signal":  # clicks per time, or a current: the root of a rate
        return tuple(-x if f.clicks else -x / 2 for x in tu)
    if f.op == "data" and tuple(f.tdim) != tu:
        have = "have no unit" if not any(f.tdim) else f"are {kind(f.tdim)}"
        run = "t has no unit in this run" if not any(tu) else "t is a time in this run"
        raise PhysicsError(
            f"This data curve's times {have}, but {run}. Give both the same unit, as in"
            " q.data(times * q.ns, values) with t in ns, or use no units."
        )
    if f.op in ("num", "sweep", "data", "mean"):
        return tuple(f.dim)
    a = [_dim(x, tu) for x in f.args]
    if f.op in ("sin", "cos", "exp"):
        if any(a[0]):
            x = f.args[0]
            if not any(tu):
                raise PhysicsError(
                    f"{f.op} needs a number with no unit, but {x!r} has one, and t has none in this run."
                    " Give t a unit too, as in t = 100 * q.ns, or use no units."
                )
            raise PhysicsError(
                f"{f.op} needs a number with no unit, but {x!r} has one, since t is a time in this run."
                f" Give the number beside t a frequency unit, as in {f.op}(5 * q.GHz * t)."
            )
        return (0, 0)
    if f.op == "conj":
        return a[0]
    if f.op == "+":
        if a[0] != a[1]:
            x, y = f.args
            raise PhysicsError(
                f"Can't add {x!r} ({kind(a[0])}) and {y!r} ({kind(a[1])})."
                " Give both the same kind of unit, or use no units at all."
            )
        return a[0]
    if f.op == "**":
        p = f.args[1].args[0].real if f.args[1].op == "num" else 0
        return tuple(d * p for d in a[0])
    s = 1 if f.op == "*" else -1
    return tuple(x + s * y for x, y in zip(*a))


def units(H, t, noise):
    """Every number in a run has a unit, or none does: H a rate, t a time, each noise operator a rate's square root."""
    from . import units as U

    tu = _tu(t)
    seen = [("t", (), tu, (1, 0))] * (t is not None)  # steady and eig take no time
    order = list(getattr(H, "parts", ()))
    hs = [x for x in getattr(H, "terms", ()) if not _nil(x.c)]  # 0 has every unit
    seen += [("H", x.f, _dim(x.c, tu), (-1, 0)) for x in hs]
    seen += [  # a noise operator holds the square root of its rate: judged by the rate the user wrote
        ("the noise rate", x.f, tuple(2 * a for a in _dim(x.c, tu)), (-1, 0))
        for L in _ops(noise)
        for x in L.terms
        if not _nil(x.c)
    ]
    has = next((s for s in seen if any(s[2])), None)
    if has is None:
        return
    kind = lambda d: U.KIND.get(tuple(d), "in " + U.si(d))  # noqa: E731
    for what, f, d, w in seen:
        if d == w:
            continue
        name = f"{what}, in {_term('1', f, order)}," if f else what  # named only when it is wrong
        if not any(d):
            raise PhysicsError(
                f"{name} has no unit, but {has[0]} has one ({kind(has[2])}). Give every number a unit, or none."
            )
        raise PhysicsError(
            f"{name} is {kind(d)}, but should be {kind(w)}."
            " Use GHz, MHz or kHz for energies and rates, ns, us or ms for times."
        )


def _nil(c):
    """A plain 0, which goes with any unit."""
    return c.op == "num" and not np.any(c.args[0])


def known(parts, H, start, noise=()):
    """A part in noise or track must be in H or start. Else it is a stale part from a cell that was run again. But a part
    in noise is new, and starts in ket(0), when H and start have none of its kind."""
    have = list(getattr(H, "parts", ())) + list(getattr(start, "parts", ()))
    have += [p for p in noise if p.kind not in {q.kind for q in have}]
    for p in parts:
        if p not in have:
            raise PhysicsError(
                f"{_this(p, have)} isn't in H or start. If you re-ran a cell that makes it, re-run the cells that use it"
                " (H, noise, start), or add it to start."
            )
    for p in getattr(start, "parts", ()):
        if getattr(p, "all", None):
            raise PhysicsError(
                f"start holds {_name(p)} alone, taken out of modes that share photons. Put it back among them first, as"
                f" start=q.state(s.rho, {_name(p)}). The others are then empty."
            )
    h = list(getattr(H, "parts", ()))
    gone = {p.kind for p in h if start is not None and p not in start.parts}
    new = [p.kind for p in getattr(start, "parts", ()) if p not in h and p.kind in gone]
    if new:
        raise PhysicsError(
            f"H acts on one {new[0]} and start holds another. Was the cell that makes the {new[0]} run again? Then run"
            f" the cells below it too. If you mean two {new[0]}s, join both: start=c.ket(0)*d.ket(1)."
        )


def size(part, dim, need, most=1e-6):
    """A size you set holds the state: need is its chance per level, worked out at a bigger size. A chance p cut off moves
    a state by sqrt(p), here at most 1e-3; a mixture of levels, as a thermal state, only by p."""
    tail = np.cumsum(np.asarray(need, float)[::-1])[::-1]  # chance at or above each level
    n = int(np.argmax(np.append(tail, 0) <= most))
    if dim < n:
        g = getattr(part, "all", None) or part
        if getattr(g, "modes", ()):
            raise PhysicsError(f"{_name(g)} would need to hold about {n - 1} here. Give most={n - 1} or more.")
        n = -(-n // 10) * 10
        raise PhysicsError(
            f"{_this(part)} needs about {n} levels, you set {dim}. Set dim to {n} or more, or leave it out."
        )
    return dim


def out(v, tol):
    """An answer has total chance 1 within tol: v a V, or a list of them. V V† has no negative chances by its form."""
    if isinstance(v, list):
        n = np.array([np.vdot(x, x).real for x in v])  # many states: one sum each, no copies
    else:
        n = np.ravel(np.sum(np.abs(np.asarray(v)) ** 2, axis=(-2, -1)))
    worst = n[np.argmax(np.abs(n - 1))] if np.isfinite(n).all() else np.nan
    if not abs(worst - 1) <= tol:
        raise PhysicsError(
            f"The answer's total chance is {worst:.6g}, not 1, which is off by more than tol = {tol:g}."
            " Run again with a smaller tol, or report a bug."
        )
    return v
