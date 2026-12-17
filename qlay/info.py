"""Numbers about states: how alike, how mixed, how entangled. docs/contract.md section 8.

All of it works on V, with rho = V V†, so the full rho is made only where nothing smaller will do.
"""

from functools import wraps
from math import comb, prod
from numbers import Integral, Real

import numpy as np

from .check import PhysicsError, _name
from .op import Op, Part, op
from .state import MEM, TOL, State, _one, _twice, _unit, singles, whole
from .units import Qty, split

__all__ = (
    "fidelity distance purity entropy mutual conditional relative concurrence negativity transpose schmidt covariance"
    " power random"
).split()
ZERO = 1e-12  # a chance under this is rounding


def _dag(m):
    return m.conj().swapaxes(-1, -2)


def _out(x, axis):
    """One number for a plain state, an array for a swept one."""
    return x if axis else float(np.ravel(x)[0])


def _kind(kind, *known):
    if kind not in known:
        raise PhysicsError(f"kind is one of {', '.join(map(repr, known))}, you gave {kind!r}.")


def _ln(base):
    if not isinstance(base, Real) or not 1 < base < np.inf:
        raise PhysicsError(f"base is a number above 1, you gave {base!r}. Use 2 for bits or np.e for nats.")
    return np.log(base)


def _state(s):
    if not isinstance(s, State):
        raise PhysicsError(
            f"This needs a state, you gave {type(s).__name__}. A result has its last one in r.last and all in r.states."
            " For an array, use q.state(array, A)."
        )
    return s


def _many(x):
    """x as an array when it is a list of states, else None."""
    m = np.array(x, dtype=object) if isinstance(x, (list, tuple, np.ndarray)) else np.array([])
    return m if m.size and all(isinstance(s, State) for s in m.flat) else None


def _level(m):
    """These states at the sizes of the largest, so that each gives an array of the same shape."""
    ps = m[0].parts
    if len({(s.parts, *s.dims) for s in m}) == 1 or any(set(s.parts) != set(ps) for s in m):
        return m
    dims, own = [max(s.dims[s._ax(p)] for s in m) for p in ps], lambda s: [s.parts[s._ax(p)] for p in ps]
    return [State(own(s), dims, s._to(ps, dims), s.axis) for s in m]


def _each(f):
    """f for a list of states too, as r.states or the r.last of two sweeps: an array with one row for each."""

    @wraps(f)
    def g(*a, **k):
        many = [_many(x) for x in a[:2]]
        shapes = {m.shape for m in many if m is not None}
        if not shapes:
            return f(*a, **k)
        if len(shapes) > 1:
            raise PhysicsError(
                "These two lists do not have the same length. Give two that do, or a list and one state."
            )
        (shape,) = shapes
        rows = zip(*([x] * prod(shape) if m is None else _level(m.ravel()) for x, m in zip(a, many)))
        out, dims = zip(*(split(f(*row, *a[2:], **k)) for row in rows))
        if len({np.shape(x) for x in out}) > 1:
            raise PhysicsError("These states give arrays of different shapes. Take them one by one, in a loop.")
        out = np.reshape(out, (*shape, *np.shape(out[0])))
        return Qty(out, dims[0]) if any(dims[0]) else out

    return g


def _list(s, a):
    """a, one part or a list of them, as a list of parts that s has, also inside modes that share photons."""
    ps = list(a) if isinstance(a, (list, tuple)) else [a]
    if not ps or not all(isinstance(p, Part) for p in ps):
        raise PhysicsError(f"Give a part, or a list of parts as in [A, B]. You gave {a!r}.")
    _twice(ps)
    s = _state(s)._out(ps)
    for p in ps:
        s._ax(p)
    return ps


def _pair(s, t):
    """V of both states, (len, D, r), with t's parts in the order of s and both at the larger sizes, their list, and the
    sizes."""
    _state(s), _state(t)
    # the size of a mode is only where it is cut: the same name at two sizes is the same mode
    own = {p.name: p for p in s.parts if p.kind == "mode" and p.name and not (p.all or p.modes)}
    same = [p if p in s.parts or p.kind != "mode" or p.modes else own.get(p.name, p) for p in t.parts]
    t = State(same if len(set(same)) == len(same) else t.parts, t.dims, t.v, t.axis)
    for x, y in (s, t), (t, s):
        for p in x.parts:
            y._ax(p)
    axis = _one(s.axis, t.axis)
    dims = [max(d, t.dims[t._ax(p)]) for p, d in zip(s.parts, s.dims)]
    v, w = s._to(s.parts, dims), t._to(s.parts, dims)
    n = max(len(v), len(w))
    v, w = (np.broadcast_to(x, (n, *x.shape[1:])) for x in (v, w))
    return v, w, axis, dims


def _sides(s, a):
    """V as (len, a, the rest, r)."""
    s = s._out(a)
    order = a + [p for p in s.parts if p not in a]
    dims = [s.dims[s._ax(p)] for p in order]
    v = s._to(order, dims)
    return v.reshape(len(v), prod(dims[: len(a)]), -1, v.shape[-1])


def _uncut(s, a):
    """A partial transpose swaps levels on one side only, and that loses the signs of fermions on both sides."""
    if len({p in a for p in s.parts if p.kind == "fermion"}) > 1:
        raise PhysicsError(
            "This would split the fermions of this state in two groups, and the usual formula is wrong there: it loses"
            " their signs. Use mutual(s, f, g), or schmidt(s, f) for a pure state: both are right for fermions."
        )


def _levels(N):
    """j, m and the number of copies of j among N spins, for every level: j from N/2 down, and in each m from +j down."""
    js = [(i, N - 2 * i) for i in range(N // 2 + 1)]  # j = N/2 - i = l/2, and (l + 1) / (N - i + 1) C(N, i) copies
    rows = [(l / 2, l / 2 - k, (l + 1) * comb(N, i) // (N - i + 1)) for i, l in js for k in range(l + 1)]
    return np.array(rows, float).T


def _copies(parts, dims):
    """For each level, how many copies of it N identical spins hold (see spins.many): rho gives their sum, and each has
    an equal share. 1 for every other part."""
    c = np.ones(1)
    for p, d in zip(parts, dims):  # by kind and size, as the parts of a loaded result have nothing else
        c = np.kron(c, _levels(round(2 * d**0.5) - 2)[2] if p.kind == "ensemble" else np.ones(d))
    return c


def _gram(v):
    """The smaller of v v† and v† v, (len, n, n). Both have the eigenvalues of rho = v v†, but for zeros."""
    v = v if v.imag.any() else v.real  # a quarter of the work
    return v @ _dag(v) if v.shape[-2] < v.shape[-1] else _dag(v) @ v


def _chances(v):
    """The eigenvalues of rho = v v† that are not 0 by its form, for each value of the list."""
    g = _gram(v)
    p = np.diagonal(g, axis1=1, axis2=2).real
    return p if np.count_nonzero(g) == np.count_nonzero(p) else np.linalg.eigvalsh(g).clip(0)


def _nats(v, parts, dims):
    """The entropy of rho = v v† on these parts."""
    p = _chances(v)
    more = (abs(v) ** 2).sum(-1) @ np.log(_copies(parts, dims))  # which of its copies a level is in
    return abs((p * np.log(np.where(p > 0, p, 1))).sum(-1)) + more  # abs: rounding alone goes below 0


def _known(s, a):
    """The entropy of parts a of s, in nats. No state is made for them, which takes far longer."""
    v, t = _sides(s, a), s._out(a)
    return _nats(v.reshape(*v.shape[:2], -1), a, [t.dims[t._ax(p)] for p in a])


@_each
def fidelity(s, t):
    """How alike two states are, 0 to 1: the chance that one passes for the other. QuTiP gives the square root of it."""
    v, w, axis, _ = _pair(s, t)
    return _out(np.minimum(np.linalg.svd(_dag(v) @ w, compute_uv=False).sum(-1) ** 2, 1), axis)


@_each
def distance(s, t, kind="trace"):
    """How far apart two states are, 0 for equal ones.
    "trace" (0 to 1), "bures" and "hellinger" (0 to sqrt 2), "angle" (0 to pi/2) or "hilbert" (0 to sqrt 2)."""
    _kind(kind, "trace", "bures", "angle", "hellinger", "hilbert")
    v, w, axis, dims = _pair(s, t)
    if kind == "hilbert":  # the only one here that copies change: n copies of rho / n have |rho|^2 / n
        v, w = (x * _copies(s.parts, dims)[:, None] ** -0.25 for x in (v, w))
    if kind in ("bures", "angle"):  # |v x - w y|, both turned to lie as close as they can: no rounding for equal states
        r = max(v.shape[-1], w.shape[-1])
        v, w = (np.pad(x, [(0, 0), (0, 0), (0, r - x.shape[-1])]) for x in (v, w))
        x, _, y = np.linalg.svd(_dag(v) @ w)
        d = np.linalg.norm(v @ x - w @ _dag(y), axis=(1, 2))
        return _out(d if kind == "bures" else 2 * np.arcsin(np.minimum(d / 2, 1)), axis)
    if kind == "hellinger":  # V = u p x† gives sqrt(rho) = u p u†, which is V V† for V = u sqrt(p)
        v, w = (u * np.sqrt(p)[:, None] for u, p, _ in (np.linalg.svd(x, full_matrices=False) for x in (v, w)))
    sign = np.repeat([1, -1], [v.shape[-1], w.shape[-1]])
    r = np.linalg.qr(np.concatenate([v, w], -1), mode="r")  # rho - sigma, in the space the two use
    e = np.linalg.eigvalsh(r * sign @ _dag(r))
    return _out(abs(e).sum(-1) / 2 if kind == "trace" else np.sqrt((e**2).sum(-1)), axis)


@_each
def purity(s):
    """1 for a pure state, down to 1/D for a fully mixed one: the trace of rho^2."""
    v = _state(s)._b * _copies(s.parts, s.dims)[:, None] ** -0.25  # so that |v v†|^2 is |rho|^2 / copies
    return _out((abs(_gram(v)) ** 2).sum((1, 2)), s.axis)


@_each
def entropy(s, base=2, kind="neumann"):
    """How mixed a state is: 0 for a pure one. In bits, or base=np.e for nats. kind="linear" is 1 - purity."""
    _kind(kind, "neumann", "linear")
    ln = _ln(base)
    if kind == "linear":
        return abs(1 - purity(s))
    return _out(_nats(_state(s)._b, s.parts, s.dims) / ln, s.axis)


@_each
def mutual(s, a, b, base=2):
    """What a and b know about each other, S(a) + S(b) - S(a, b). a and b: a part or a list of parts."""
    ln, a, b = _ln(base), _list(s, a), _list(s, b)
    _twice(a + b)
    return _out(abs(_known(s, a) + _known(s, b) - _known(s, a + b)) / ln, s.axis)


@_each
def conditional(s, a, given, base=2):
    """What is left to learn about a once given is known, S(a, given) - S(given). Below 0 only with entanglement."""
    ln, a, given = _ln(base), _list(s, a), _list(s, given)
    _twice(a + given)
    return _out((_known(s, a + given) - _known(s, given)) / ln, s.axis)


@_each
def relative(s, t, base=2):
    """How badly t describes s, tr s (log s - log t). inf when s does something that t never does."""
    ln, (v, w, axis, _) = _ln(base), _pair(s, t)
    q = np.linalg.norm(w, axis=1)
    u, some = w / np.where(q > 0, q, 1)[:, None], q > 0
    if abs(_dag(u) @ u - some[:, None] * np.eye(q.shape[1])).max() > 1e-13:
        u, q, _ = np.linalg.svd(w, full_matrices=False)
        # under this a chance is rounding: columns at right angles, as a thermal state has, have no such floor
        some = q > 1e-16 * w.shape[1] * q[:, :1]
    p = (abs(_dag(u) @ v) ** 2).sum(-1) * some  # the chance s gives to each level of t
    gone = (abs(v) ** 2).sum((1, 2)) - p.sum(-1)
    least = np.where(some, q, 1).min(-1) ** 2
    # a warm mode is cut where it gets faint, and a run drops what is under its tol: the true answer may not be inf
    if ((gone > ZERO) & (least < TOL)).any():
        raise PhysicsError(
            f"The second state fades out, down to chances of {least.min():.0e}, and the first one reaches beyond that, so"
            " this number can't be told from inf. If it is a thermal state, set a size that holds both, as in"
            f" q.mode(dim={2 * max(s.dims + t.dims)}), and make both states again."
        )
    r = _chances(v)
    x = (r * np.log(np.where(r > 0, r, 1))).sum(-1) - 2 * (p * np.log(np.where(some, q, 1))).sum(-1)
    return _out(np.where(gone > ZERO, np.inf, np.maximum(x, 0) + 0.0) / ln, axis)


@_each
def concurrence(s):
    """How entangled two qubits are: 0 for not at all, 1 for a Bell pair. Also for mixed states."""
    if _state(s).dims != [2, 2]:
        raise PhysicsError(
            f"concurrence is for two qubits, this state has parts of sizes {s.dims}. Take two with s.part(A, B), or use"
            " negativity(s, A), which takes any sizes."
        )
    _uncut(s, s.parts[:1])
    yy = np.fliplr(np.diag([-1, 1, 1, -1]))
    x = np.linalg.svd(s._b.swapaxes(1, 2) @ yy @ s._b, compute_uv=False)
    return _out(np.maximum(2 * x[:, 0] - x.sum(-1), 0), s.axis)


@_each
def negativity(s, a, log=False):
    """How entangled a is with the rest, also for mixed states: minus the sum of the negative eigenvalues of
    transpose(s, a). log=True gives the logarithmic one, in bits. For a Gaussian state of big modes, s may be its
    covariance(s) and a the number of a mode in it, from 0: that takes no time at all."""
    x, axis = (_gauss(s, a), s.ndim == 3) if isinstance(s, np.ndarray) else (_norm(s, a), _state(s).axis)
    x = np.maximum(x, 1)
    return _out(np.log2(x) if log else (x - 1) / 2, axis)


def _norm(s, a):
    """The sum of |eigenvalues| of transpose(s, a)."""
    a = _list(s, a)
    _uncut(s, a)
    v = _sides(s, a)
    if v.shape[-1] == 1:
        return np.linalg.svd(v[..., 0], compute_uv=False).sum(-1) ** 2
    for _ in range(2):  # a turn on one side changes nothing, so each side shrinks to the levels it really uses
        n, d, e, r = v.shape
        _, c, w = np.linalg.svd(v.reshape(n, d, -1), full_matrices=False)
        on = (c > 1e-9).any(0)  # a chance of 1e-18 left out moves the answer by about its root
        v = (c[:, on, None] * w[:, on]).reshape(n, -1, e, r).swapaxes(1, 2)
    n, d, e, r = v.shape
    if n * (d * e) ** 2 * 16 > MEM:
        raise PhysicsError(
            f"This needs a matrix of {d * e:,} by {d * e:,} numbers, more than fits in memory. Take fewer parts with"
            " s.part(A, B), or give negativity(covariance(s), 0) if the state is Gaussian."
        )
    v = v.reshape(n, d * e, r)
    m = (v @ _dag(v)).reshape(n, d, e, d, e).swapaxes(1, 3).reshape(n, d * e, d * e)
    return abs(np.linalg.eigvalsh(m)).sum(-1)


def _gauss(V, a):
    """As _norm, from the covariance matrix x1 p1 x2 p2 ... of a Gaussian state: transposing a mode turns its p round."""
    n, a = V.shape[-1] // 2, np.atleast_1d(a)
    if V.ndim not in (2, 3) or V.shape[-2:] != (2 * n, 2 * n) or n < 1 or np.iscomplexobj(V):
        raise PhysicsError(f"Give a state, or its covariance(s) with x and p of each mode: real numbers, not {V!r}.")
    if a.dtype.kind != "i" or a.ndim > 1 or len(set(a)) < len(a) or a.min() < 0 or a.max() >= n:
        raise PhysicsError(f"With a covariance matrix of {n} modes, a is a mode's number, 0 to {n - 1}. You gave {a}.")
    w, big = np.kron(np.eye(n), [[0, 1], [-1, 0]]), max(1, abs(V).max())
    if abs(V - _dag(V)).max() > TOL * big or np.linalg.eigvalsh(V + 0.5j * w).min() < -TOL * big:
        raise PhysicsError(
            "No state has this covariance matrix: it must equal its own transpose, and x and p of a mode can't both be"
            " sharp. An empty mode has 1/2 and 1/2 on the diagonal: multiply by 1/2 if yours has 1."
        )
    turn = np.ones(2 * n)
    turn[2 * a + 1] = -1
    e = np.random.default_rng(0).uniform(-1, 1, (8, 1, 2 * n, 2 * n))  # and 8 times with its last digit changed
    V = np.concatenate([V.reshape(1, -1, 2 * n, 2 * n), V * (1 + 2.0**-53 * (e + _dag(e)))])
    with np.errstate(divide="ignore", invalid="ignore"):
        nu = np.sort(abs(np.linalg.eigvals(w @ (turn[:, None] * V * turn))))  # each comes twice
        if not (abs(np.log2(nu[1:] / nu[0])) <= TOL).all():
            raise PhysicsError(
                "This covariance matrix has numbers so large and so small together that double precision has lost the"
                " small ones, and the entanglement is in those. Up to about 50 dB of squeezing is fine."
            )
    return np.maximum(1, 1 / (2 * nu[0])).prod(-1) ** 0.5


@_each
def transpose(s, a):
    """The density matrix with a alone transposed. It has negative eigenvalues only when a is entangled with the rest."""
    a = _list(s, a)
    _uncut(s, a)
    s = s._out(a)
    m, k = s.rho, len(s.parts)
    t = m.reshape(-1, *s.dims, *s.dims)
    for i in map(s._ax, a):
        t = t.swapaxes(i + 1, i + 1 + k)
    return t.reshape(m.shape)


@_each
def schmidt(s, a):
    """The Schmidt numbers of a pure state, largest first: psi is the sum of c_k |k of a> |k of the rest>, and their
    squares add up to 1. One number means no entanglement."""
    a = _list(s, a)
    s = s if s.v.shape[-1] == 1 else s.part(*s.parts)  # leaves out empty columns
    if s.v.shape[-1] > 1 or np.min(purity(s)) < 1 - 1e-9:  # one level of many spins may be a mixture of its copies
        raise PhysicsError("Only a pure state has Schmidt numbers, and this one is mixed. Use negativity(s, a).")
    c = np.linalg.svd(_sides(s, a)[..., 0], compute_uv=False)
    return c if s.axis else c[0]


@_each
def covariance(s, *ops):
    """The covariance matrix, <a b + b a>/2 - <a><b> for each pair of operators. With none named: x and p of every
    mode, as x1 p1 x2 p2. Empty modes have 1/2 on the diagonal."""
    ops = ops or [o for p in singles(_state(s).parts) if p.kind == "mode" for o in (p.x, p.p)]
    if not ops or not all(isinstance(o, Op) for o in ops):
        raise PhysicsError(
            "covariance takes operators, as in covariance(s, A.x, B.x), or none for a state with modes."
            f" This state has {', '.join(p.kind for p in _state(s).parts)}, you gave {list(ops)}."
        )
    units = list({_unit(o) for o in ops})
    if len(units) > 1:
        raise PhysicsError(f"These operators have different units: {list(ops)}. Divide each by its unit first.")
    m = [s._mean(o) for o in ops]
    c = [s._mean((a * b + b * a) / 2) - x * y for a, x in zip(ops, m) for b, y in zip(ops, m)]
    c = np.array(np.broadcast_arrays(*c))  # with a list, each is one number per value
    c = c.reshape(len(ops), len(ops)) if c.ndim == 1 else c.T.reshape(-1, len(ops), len(ops))
    return Qty(c, tuple(2 * d for d in units[0])) if units[0] else c


def power(U):
    """How much entanglement a gate on two parts makes on average: the mean linear entropy of one part, over all product
    states. 0 for none, and at most 2/9 for two qubits, as for cx."""
    if (
        not isinstance(U, Op)
        or len(U.parts) != 2
        or any(p.dim is None or p.kind in ("fermion", "ensemble") for p in U.parts)
    ):
        raise PhysicsError(
            f"power takes a gate on two parts of fixed size, not fermions or spins.many, such as q.cx(A, B). You gave {U!r}."
        )
    m, (a, b) = U.matrix(), (p.dim for p in U.parts)
    if isinstance(m, Qty) or abs(_dag(m) @ m - np.eye(a * b)).max() > TOL:
        raise PhysicsError(
            f"{U} is not a gate: it does not keep total chance 1. For an energy H use q.exp(-1j * H * t)."
        )
    x = m.reshape(-1, a, b, a, b)
    # the mean of tr rho_a^2 over a random a times a random b, where the pair (psi psi†)^2 averages to 1 + swap
    f = lambda i, n: (np.linalg.svd(x.transpose(0, *i).reshape(len(x), n, -1), compute_uv=False) ** 4).sum(-1)  # noqa
    e = 1 - (a * b * (a + b) + f((1, 3, 2, 4), a * a) + f((1, 4, 2, 3), a * b)) / (a * b * (a + 1) * (b + 1))
    return _out(np.maximum(e, 0) + 0.0, m.ndim == 3)


def random(*parts, kind="state", rank=1, seed=0):
    """A random state, or an operator with kind="hermitian" or "unitary". The same seed gives the same one.
    "state": every pure state is equally likely. With rank above 1 it is mixed, and rank=D favours no direction.
    "hermitian": an H with entries of size about 1. "unitary": every gate is equally likely."""
    _kind(kind, "state", "hermitian", "unitary")
    if not parts or not all(isinstance(p, Part) for p in parts):
        raise PhysicsError(f"random takes the parts it is for, as in random(A, B). You gave {list(parts)}.")
    _twice(parts)
    parts = whole(parts)
    for p in parts:
        if p.dim is None:
            raise PhysicsError(f"{_name(p, parts)} has no size of its own. Give it one, as in q.mode(dim=10).")
        if p.kind == "fermion":
            raise PhysicsError(
                "Nature never mixes an even and an odd number of fermions, and a random state would. Use qubits."
            )
        if p.kind == "ensemble":
            raise PhysicsError(
                "Spins that are all alike are never in a superposition of two j, and a random state would be. Use"
                " q.spin(N / 2), which is their largest j, or qubits."
            )
    dims = [p.dim for p in parts]
    D, count = prod(dims), lambda n: isinstance(n, Integral) and not isinstance(n, bool)
    if not count(rank) or not 1 <= rank <= (D if kind == "state" else 1):
        raise PhysicsError(f"rank is a whole number from 1 to {D}, and only for kind='state'. You gave {rank!r}.")
    if not count(seed) or seed < 0:
        raise PhysicsError(f"seed is a whole number, 0 or more, you gave {seed!r}.")
    k = rank if kind == "state" else D
    if D * k * 16 > MEM:
        raise PhysicsError(f"This would hold {D:,} by {k:,} numbers, more than fits in memory. Use fewer parts.")
    g = np.random.default_rng(seed).normal(scale=0.5**0.5, size=(D, k, 2)).view(complex)[..., 0]
    if kind == "state":
        return State(parts, dims, g / np.linalg.norm(g))._pack()
    if kind == "hermitian":
        return op((g + _dag(g)) / 2**0.5, *parts)
    u, r = np.linalg.qr(g)
    d = np.diag(r)
    return op(u * (d / abs(d)), *parts)  # without this the phases of qr would make some gates likelier
