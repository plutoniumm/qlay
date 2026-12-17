"""Continuous measurement: detectors, and what they do to a run. docs/contract.md section 8."""

from math import prod
from numbers import Real

import numpy as np

from . import check as chk
from ._abi import C, F, pack, unpack
from .check import PhysicsError
from .fn import Fn, Signal, fn, sweeps
from .op import Noise, Op, Term, _moves, exp, jump
from .units import split

__all__ = ["watch"]


class Detector(Noise):
    """Noise whose jumps are seen: clicks, or else a current for each. In noise= it is plain noise, seen by nobody."""

    def __init__(self, jumps, eff=1, clicks=False):
        super().__init__(jumps)
        if isinstance(eff, bool) or not isinstance(eff, Real) or not 0 <= eff <= 1:
            raise PhysicsError(f"eff is the share that is seen, one number from 0 to 1. You gave {eff!r}.")
        self.eff, self.clicks = float(eff), clicks

    @property
    def signal(self):
        """What this detector shows now, as a number for H, with detect= this detector: feedback."""
        s = [Signal(L, self.clicks) for L in self]
        return s[0] if len(s) == 1 else s[0] + 1j * s[1]


def watch(o, k, eff=1, clicks=False):
    """A meter on any operator, as A.z, at rate k. It shows 2 sqrt(k eff) mean(o), plus noise; with clicks=True it
    counts the jumps of o, as q.jump(o, k) makes them."""
    L = jump(o, k)
    flips = lambda g: g.parts[0].kind == "fermion" and len(g.parts) == 1 and not np.diag(g.mat([2])).any()  # noqa: E731
    if not clicks and any(sum(map(flips, x.f)) % 2 for x in o.terms):
        raise PhysicsError(
            f"No meter shows {o}: it changes the number of fermions by one. Watch a product of two, as f.a.dag * g.a,"
            " or count with clicks=True."
        )
    return Detector(L, eff, clicks)


def turned(L, c):
    """Jump L times a number c of size 1 or less. It keeps the rate, for the checks."""
    out, (o, k) = L * c, L.made
    out.rate, out.made = L.rate, (o * c, k)  # made: a number times the detector takes one root of it all
    return out


def detectors(x):
    """detect= as a flat list."""
    if isinstance(x, Detector):
        return [x]
    if type(x) not in (list, tuple):
        raise PhysicsError(
            f"detect is a detector, such as c.homodyne(1), c.count(1) or q.watch(A.z, 1), or a list. You gave {x!r}."
        )
    return [d for y in x for d in detectors(y)]


def absorb(H, detect, noise, t, times, check, apart):
    """H and the noise of a watched run as the core takes them: (H, jumps, kinds, shares), the watched jumps first.
    apart: what a detector misses is a jump of its own.

    Feedback goes in exactly, with no delay (Wiseman and Milburn 1993). A current of L that drives F is the jump L - iF,
    with (F L + L.dag F) / 2 more in H. A click of L that turns by F is the jump exp(-iF) L."""
    seen = detectors(detect)
    for i, d in enumerate(seen):
        if any(d is x for x in seen[:i]) or any(L is o for L in d for o in noise):
            raise PhysicsError("This detector is given twice, so its loss would count twice. Give it once, in detect.")
    if any(split(t)[1]) and len({d.clicks for d in seen}) > 1:
        raise PhysicsError(
            "A current has a unit and clicks have none, so one r.record can't hold both. Watch both with plain numbers:"
            " rates and times without units."
        )
    [chk.rate(L.rate, "a detector's rate", t) for d in seen for L in d]
    free, fed = [], {}
    for x in H.terms:
        for L, c in _beside(x.c).items():
            if L is None or not chk._nil(c):
                (free if L is None else fed.setdefault(L, [])).append(Term(c, x.f))
    H, jumps, lost, kinds, shares = Op(free), [], [], [], []
    if check:
        chk.units(H, t, [noise, *seen])
    for d in seen:
        for L in d:
            eff, F = d.eff, fed.pop(L, None)
            if F or apart:
                lost += [(1 - eff) ** 0.5 * L] if eff < 1 else []
                L, eff = eff**0.5 * L, 1.0
            if F:
                F = _push(Op(F), d, t, times, check)
                if d.clicks:
                    L = _kick(F) * L
                else:
                    H, L = H + (F * L + L.dag * F) / 2, L - 1j * F
            jumps.append(L), kinds.append(int(d.clicks)), shares.append(eff)
    if fed:
        raise PhysicsError("H holds the signal of a detector that this run does not watch. Give that one in detect=.")
    return chk.herm(H, times), jumps + lost + noise, kinds, shares


def _push(F, d, t, times, check):
    """What stands beside the signal of d in H, checked."""
    if not F.parts:
        raise PhysicsError("d.signal pushes nothing here. Put it beside an operator, as 0.3 * d.signal * A.y.")
    tu = split(t)[1]
    want = (0, 0) if d.clicks else tuple(-x / 2 for x in tu)
    bad = next((x.c for x in F.terms if check and chk._dim(x.c, tu) != want), None)
    if bad is not None:
        raise PhysicsError(
            "Each click turns the system by what stands beside d.signal: a plain number, as 0.3 * d.signal * A.x."
            if d.clicks
            else (
                "With units, a current is in the root of a rate, and so is what stands beside d.signal:"
                " 0.3 * q.MHz**0.5 * d.signal * A.y."
                if any(tu)
                else "t has no unit in this run, so what stands beside d.signal has none: 0.3 * d.signal * A.y."
            )
        )
    try:
        return chk.herm(F, times)
    except PhysicsError:
        if len(d) == 1:
            raise
        raise PhysicsError(
            "A heterodyne signal is complex, so H needs the mirror of its term too: X = 0.2 * d.signal * c.a.dag, then"
            " X + X.dag. Or take one part of it, as d.signal.real."
        ) from None


def _beside(f):
    """f as {jump: the number beside its signal}, with None for what has no signal in it."""
    if f.op == "signal":
        return {f.jump: fn(1)}
    a = [_beside(x) for x in f.args if isinstance(x, Fn)]
    if not any(L is not None for d in a for L in d):
        return {None: f}
    if f.op == "+":
        return {L: sum((d[L] for d in a if L in d), fn(0)) for L in {**a[0], **a[1]}}
    if f.op == "conj":
        return {L: np.conj(c) for L, c in a[0].items()}
    if f.op in "*/" and list(a[1]) == [None]:
        return {L: c * a[1][None] if f.op == "*" else c / a[1][None] for L, c in a[0].items()}
    if f.op == "*" and list(a[0]) == [None]:
        return {L: a[0][None] * c for L, c in a[1].items()}
    raise PhysicsError(
        "d.signal jumps about at every instant, so H may only hold it times a number, as 0.3 * d.signal * A.y: no"
        " power, no sin, cos or exp of it, and no product of two."
    )


def _kick(F):
    if any(_moves(x.c) for x in F.terms) or sweeps(*(x.c for x in F.terms)):
        raise PhysicsError(
            "Each click turns the system at once, by what stands beside d.signal, so that has to be fixed: no q.t and"
            f" no list. You gave {F}."
        )
    return exp(-1j * F)


def _unit(detect, t):
    """The unit of a record: a current's is the root of a rate, and clicks have none."""
    return (-0.5, 0) if any(split(t)[1]) and not any(d.clicks for d in detect) else (0, 0)


def told(rec, detect, axes, times, t):
    """The record a run is given, (batch, shots, detectors, times - 1), and as the core takes it, a line for each jump."""
    seen, (y, dim), many = detectors(detect), split(rec), [len(a.vals) for a in axes]
    y, unit = np.asarray(y), _unit(seen, t)
    n, want = y.ndim, (len(seen), len(times) - 1)
    fits = n > 2 and y.shape[-2:] == want and y.shape[-3] and list(y.shape[:-3]) in ([], many)
    if y.dtype.kind not in "iufc" or not fits:
        raise PhysicsError(
            f"record is what r.record gives, for the same detectors and times: (runs, {want[0]}, {want[1]}) here. You"
            f" gave {f'the shape {y.shape}' if n else repr(rec)}."
            + " For one run alone give rec[None]." * (n == 2 and y.shape == want)
        )
    if tuple(dim) != unit:
        raise PhysicsError(
            "The record of a run with units has r.record's own unit, the root of a rate, as [...] / q.us**0.5."
            if any(unit)
            else "This record has a unit, and it should have none: clicks are plain numbers, and so is all of a run without"
            " units."
        )
    if not np.isfinite(y).all():
        raise PhysicsError("The record has a number in it that is NaN or infinite. Each must be finite.")
    rows = []
    for i, d in enumerate(seen):
        x = y[..., i, :]
        if len(d) == 1 and np.iscomplexobj(x) and x.imag.any():
            raise PhysicsError(f"Detector {i} shows real numbers, but its record is complex.")
        if d.clicks and ((x.real < 0) | (x.real % 1 != 0)).any():
            raise PhysicsError(f"Detector {i} counts clicks, so its record holds whole numbers, 0 or more.")
        rows += [x.real] if len(d) == 1 else [x.real, x.imag]
    to = lambda x: np.broadcast_to(x, (prod(many), *x.shape[-3:]))  # noqa: E731
    return to(y), pack(to(np.stack(rows, -2)), F)


def hits(out, who, shape):
    """The clicks of a run for Result: how many each shot has, (batch, shots), then for all in turn the time and which.
    who: for each jump the number to show, or -1 for none."""
    n, x = unpack(out["count"], F, shape).astype(int), unpack(out["clicks"], F, (-1, 2))
    who = np.array(who, int)[x[:, 1].astype(int)]
    run = np.repeat(np.arange(n.size), n.ravel())[who >= 0]
    return np.bincount(run, minlength=n.size).reshape(shape), x[who >= 0, 0], who[who >= 0]


def shown(out, detect, shape, t, clicks, rec):
    """The record, (batch, shots, detectors, times - 1), each run's tracked means, and the record's unit, for Result."""
    (B, S, T), seen = shape, detectors(detect)
    dim = _unit(seen, t)
    if "record" not in out:  # counters in a run by random jumps: the clicks make the record
        y, (n, at, who) = np.zeros((B * S, len(seen), T - 1)), clicks
        i = np.clip(np.searchsorted(split(t)[0], at) - 1, 0, T - 2)
        np.add.at(y, (np.repeat(np.arange(B * S), n.ravel()), who, i), 1)
        return y.reshape(B, S, len(seen), T - 1), None, dim
    runs = unpack(out["runs"], C, (B, S, T, -1))
    if rec is not None:
        return rec, runs, dim
    y, rows, i = unpack(out["record"], F, (B, S, sum(map(len, seen)), T - 1)), [], 0
    for d in seen:
        rows.append(y[:, :, i] if len(d) == 1 else y[:, :, i] + 1j * y[:, :, i + 1])
        i += len(d)
    return np.stack(rows, 2), runs, dim
