"""Formulas turned into a dense matrix, or into a program for the core. docs/contract.md sections 3 and 4."""

from functools import reduce
from itertools import combinations, product
from math import prod

import numpy as np

from qlay._abi import pack
from qlay.check import PhysicsError
from qlay.fn import Fn, at, sweeps as _sweeps, tape
from qlay.op import Band, Prim, _fit, _moves, _op, band, spots

Z = Prim((), "z", lambda d: np.diag([1.0, -1.0]))  # 1 - 2n on a fermion


def mat(o, parts, dims, t=None):
    """o as a dense (D, D) matrix on these parts, the first slowest, at time t. With a sweep, (batch, D, D)."""
    o, parts, D = _op(o), list(parts), prod(dims)
    if t is None:
        _still(o)
    s = _sweeps(*(x.c for x in o.terms))
    out = np.zeros((1, D, D), complex)
    for x in o.terms:
        c = at(x.c, t or 0.0, s)[:, None, None]
        bs = _blocks(x, parts, dims)  # dense blocks as they are: no split into products, which only prog needs
        m = reduce(np.kron, [b for _, b in bs], np.eye(1))
        out = out + c * _embed(m, [k for ks, _ in bs for k in ks], dims)
    return out if s else out[0]


def _still(o):
    """Refuses an operator that changes with time where numbers fixed in time are needed."""
    if any(_moves(x.c) for x in o.terms):
        raise PhysicsError(
            "This operator changes with time. A gate, a mean or a measurement takes numbers fixed in time:"
            " put the change in H and use q.run or q.propagator."
        )


def prog(H, jumps, track, parts, dims, cap, sweeps, times=()):
    """The program the core runs: docs/contract.md section 4. Operators are lowered at size cap. times, the run's
    output times, are where formulas that change are scanned for marks."""
    loc, num, data, parts = {}, [], [], list(parts)

    def terms(o):
        merged = {}
        for x in _op(o).terms:
            for f in _products(x, parts, cap):
                key = tuple((k, _loc(m, loc)) for k, m in sorted(f.items()) if not _is_one(m))
                key = key, getattr(x.c, "terms", 0) == 1  # what a run holds still of a mean stays on its own
                merged[key] = merged[key] + x.c if key in merged else x.c
        return [(list(k), tape(c, sweeps, num, data)) for (k, _), c in merged.items()]

    h, l, tr = terms(H), [terms(x) for x in jumps], [terms(x) for x in track]
    batch = prod(len(s.vals) for s in sweeps)
    return {
        "dims": list(dims),
        "cap": list(cap),
        "batch": batch,
        "loc": list(loc),
        "h": h,
        "l": l,
        "track": tr,
        "num": pack(np.reshape(np.array(num, float), (-1, batch))),
        "marks": pack(_marks([x.c for o in [H, *jumps, *track] for x in _op(o).terms], sweeps, times)),
        "data": data,
    }


def _marks(fs, sweeps, times):
    """Times no step may cross: a gauss at its middle and 4 widths to each side, data at its knots, and any formula
    that changes at the edges between its flat and moving stretches, on 2000 points of the times and the times."""
    out = []

    def walk(f):
        if hasattr(f, "bell"):
            t0, s = (np.real(at(x, 0.0, sweeps)) for x in f.bell)
            out.extend([*(t0 - 4 * abs(s)), *t0, *(t0 + 4 * abs(s))])
        if f.op == "data":
            out.extend(f.args[1])
        for a in f.args:
            if isinstance(a, Fn):
                walk(a)

    ts = np.union1d(np.linspace(min(times), max(times), 2000), times) if len(times) else []
    for f in fs:
        walk(f)
        if len(ts) and _moves(f):
            y = at(f, ts, sweeps)
            move = (abs(np.diff(y, axis=0)) > 1e-9 * abs(y).max(0)).any(1)
            out.extend(ts[1:-1][move[1:] != move[:-1]])
    out = np.unique(np.real(out).astype(float))
    return out[(out >= min(times)) & (out <= max(times))] if len(times) else out  # only those inside the run


def _is_one(m):
    return isinstance(m, Band) and m.k == 0 and bool((m.v == 1).all())


def _loc(m, loc):
    """The index of m in loc, added if new. A single diagonal is written as its offset and values."""
    k, v = (m.k, m.v) if isinstance(m, Band) else (None, m)
    return loc.setdefault((k, len(v), pack(v.astype(complex))), len(loc))


def _products(x, parts, dims):
    """Term x as a sum of products of one-part matrices at sizes dims: a list of {part index: matrix, a Band if it can}."""
    sums = [[dict(zip(ks, ms)) for ms in _split(m, [dims[k] for k in ks])] for ks, m in _blocks(x, parts, dims)]
    return [{k: band(m) for d in ds for k, m in d.items()} for ds in product(*sums)]


def _blocks(x, parts, dims):
    """Term x as blocks at sizes dims, one per group of parts its factors join: a list of (indices, matrix). On one part
    a product of Bands stays a Band."""
    idx, f = {p: k for k, p in enumerate(parts)}, []
    for g in x.f:
        if any(p not in idx for p in g.parts):
            raise PhysicsError(
                f"This operator acts on {list(g.parts)}, which is not among {parts}. Add it to the parts."
            )
        f += _fermi(g, parts, dims, idx)
    groups = []  # parts joined by an operator over several of them
    for g in f:
        s = {idx[p] for p in g.parts}
        for old in [o for o in groups if o & s]:
            groups.remove(old)
            s |= old
        groups.append(s)
    out = []
    for ks in map(sorted, groups):
        gs = [g for g in f if idx[g.parts[0]] in ks]
        cut = [dims[k] for k in ks]
        n, wide = zip(*[_room(parts[k], dims[k], [g for g in gs if parts[k] in g.parts]) for k in ks])

        def block(n):
            m = None
            for g in gs:
                pos = [ks.index(idx[p]) for p in g.parts]
                e = g.mat([n[i] for i in pos])
                e = _embed(e, pos, n) if len(ks) > 1 else e
                m = e if m is None else m @ e
            return m if list(n) == cut else _fit(m, n, cut)

        out.append((ks, _settle(block, list(n), wide, [parts[k] for k in ks])))
    return out


def _most(bs):
    """How much a term, as its blocks, can stretch a state: the largest column sum of each, multiplied."""
    return prod(float(abs(b.v.T if isinstance(b, Band) else b).sum(0).max()) for _, b in bs)


def _fermi(g, parts, dims, idx):
    """g with the signs fermions need in the order of parts (Jordan-Wigner), as a list of factors.

    g's matrix is read with its own fermions created first, in its own order. Moving them to their places in parts
    gives a sign for each pair passed, an extra part for each other fermion between them, and 1 - 2n on every earlier
    fermion when g changes the number of fermions by an odd amount.
    """
    fs = [p for p in g.parts if p.kind == "fermion"]
    if not fs:
        return [g]
    ks = [idx[p] for p in fs]
    d = [dims[idx[p]] for p in g.parts]
    n, m = np.indices(d).reshape(len(d), -1), g.mat(d)
    flip = sum(n[g.parts.index(p)][:, None] != n[g.parts.index(p)] for p in fs) % 2
    odd = flip[np.abs(m) > 1e-12 * np.abs(m).max(initial=0)]  # rounding is not a fermion
    if odd.any() and not odd.all():
        raise PhysicsError(
            f"An operator on {list(g.parts)} mixes parts that change the number of fermions by an odd and by an even"
            " amount. Write it as two operators, an odd one and an even one, and add them."
        )
    z = [Z._replace(parts=(p,)) for p in parts[: min(ks)] if p.kind == "fermion"] if odd.any() else []
    new = (*g.parts, *[p for p in parts[min(ks) : max(ks)] if p.kind == "fermion" and p not in g.parts])
    pairs = [(u, v) for u, v in combinations(new, 2) if u.kind == v.kind == "fermion" and idx[u] > idx[v]]
    if not pairs:
        return z + [g]

    def signed(d):
        n = dict(zip(new, np.indices(d).reshape(len(d), -1)))
        s = (-1) ** sum(n[u] * n[v] for u, v in pairs)
        return s[:, None] * np.kron(g.mat(d[: len(g.parts)]), np.eye(2 ** (len(new) - len(g.parts)))) * s

    return z + [g._replace(parts=new, mat=signed)]


def _room(p, d, gs):
    """The size a product of gs needs on part p so that its top-left block of size d is exact, and whether some
    factor is dense (a gate, say), so that no size is exact and the room must grow until the block settles."""
    if (p.dim is not None and p.kind != "mode") or len(gs) < 2:  # a mode of set size too: multiply, then cut
        return d, False
    room, wide = d, False
    for g in gs:
        size = dict(zip(g.parts, g.size)).get(p, 0)  # a given matrix reaches as far as its own size
        w = max(d, size)
        if len(g.parts) == 1:
            i, j = spots(g.mat([w + 1]))
            w, wide = int(abs(i - j).max(initial=0)), wide or abs(i - j).max(initial=0) == w
        else:
            wide = wide or not size
        room += w
    return room, wide


def _settle(block, n, wide, parts, most=4096):
    """block(n), with n doubled where wide until the block changes by under 1e-10 of its largest entry, as a gate
    settles (parts._gate)."""
    m = block(n)
    while any(wide):
        n = [2 * k if w else k for k, w in zip(n, wide)]
        if prod(n) > most:
            raise PhysicsError(
                f"A dense operator on {parts} needs more than {most} levels to settle. Use a smaller operator or cut."
            )
        m, old = block(n), m
        if np.abs(np.subtract(m, old)).max(initial=0) <= 1e-10 * np.abs(m).max(initial=0):
            break
    return m


def _embed(m, pos, n):
    """m on the parts at positions pos, as a matrix on all parts of sizes n."""
    rest = [i for i in range(len(n)) if i not in pos]
    if not rest and pos == sorted(pos):
        return np.asarray(m)  # already on all of them, in order
    order = pos + rest
    m = np.kron(m, np.eye(prod(n[i] for i in rest))).reshape([n[i] for i in order] * 2)
    back = [order.index(i) for i in range(len(n))]
    return m.transpose(back + [len(n) + i for i in back]).reshape(prod(n), -1)


def _split(m, d):
    """m over parts of sizes d as a sum of products, by SVD: a list of [matrix per part]."""
    if not m.any():
        return []
    if len(d) == 1:
        return [[m]]
    r = prod(d[1:])
    u, s, vh = np.linalg.svd(
        m.reshape(d[0], r, d[0], r).transpose(0, 2, 1, 3).reshape(d[0] ** 2, r * r), full_matrices=False
    )
    keep = np.flatnonzero(s > 1e-13 * s[0])
    return [[(u[:, i] * s[i]).reshape(d[0], -1)] + x for i in keep for x in _split(vh[i].reshape(r, r), d[1:])]
