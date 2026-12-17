"""Pictures. Each function returns a matplotlib Figure with labelled axes."""

from itertools import product
from math import prod

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize

from .check import PhysicsError, _name, finite
from .result import Result
from .state import BALL, State, a_part, labels, singles
from .units import Qty, unit

# Okabe-Ito without black and yellow: readable on light and dark backgrounds and for colour-blind eyes.
COLORS = ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7"]
DIVERGING = "RdBu_r"  # blue to red, 0 white in the middle
PHASE = LinearSegmentedColormap.from_list(
    "phase", [COLORS[i] for i in (3, 2, 4, 5, 3)]
)  # -1 blue, -i green, 1 red, i pink


TILES = (np.arange(60) + 0.5) * np.pi / 60, (np.arange(120) + 0.5) * np.pi / 60  # the middles of those on a ball


def _plain(x, name):
    """Numbers to draw, and the axis label: in the nearest unit when x has one."""
    if not isinstance(x, Qty):
        return np.asarray(np.real(x), float), name
    u, size = unit(x)
    return np.asarray(np.real(x.val), float) / size, f"{name} ({u})"


def _fig(*a, ax=None, layout="constrained", **k):
    """The figure and axes to draw on: the user's own ax, or new ones."""
    if ax is not None:
        return _once(ax.figure), ax
    fig, ax = plt.subplots(*a, layout=layout, **k)  # makes room for labels and a legend outside
    return _once(fig), ax


def _once(fig):
    """Shown once in a notebook: by the cell's last line, which closes it, or else when the cell ends."""

    def show():
        from IPython.display import display

        del fig._ipython_display_
        plt.close(fig)
        display(fig)

    fig._ipython_display_ = show
    return fig


def _pick(state, part, *kinds):
    """The state to draw, of a result its last one, and the part: the one named (or more, in a list), the only one, or
    the only one of the first of these kinds it has."""
    given, state = state, state.last if isinstance(state, Result) else state
    if isinstance(given, Result) and isinstance(state, list):  # swept over two lists
        raise PhysicsError(f"This result holds {len(state)} runs: pick one, such as r[0][0].")
    if not isinstance(state, State):
        raise PhysicsError(
            f"This draws one state, or the last one of a result. You gave: {type(state).__name__}. Pass one state, such"
            " as A.ket(0), or states[0] out of a list."
        )
    if state.axis is not None:
        raise PhysicsError(f"This state holds {len(state.axis.vals)} runs: pick one, such as r[0].")
    if part is not None:
        [a_part(p) for p in (part if isinstance(part, (list, tuple)) else [part])]
        return state, part
    ps = singles(state.parts)
    ps = next((some for k in kinds if (some := [p for p in ps if p.kind in k])), ps)
    if len(ps) != 1:
        raise PhysicsError(f"state has {len(singles(state.parts))} parts and none can be told apart: pass part=")
    return state, ps[0]


def _rho(state, part):
    v = state.part(part).v
    return v @ v.conj().T


def wigner(state, part=None, x=None, p=None, ax=None):
    return _picture("wigner", state, part, x, p, ax)


def husimi(state, part=None, x=None, p=None, ax=None):
    return _picture("husimi", state, part, x, p, ax)


def _scale(how, w):
    """Colours for w: W is blue below 0 and red above, Q is never below 0."""
    m = np.abs(w).max() or 1.0
    return (DIVERGING, -m, m) if how == "wigner" else ("Reds", 0, m)


def _picture(how, state, part, x, p, ax):
    """Wigner W or Husimi Q over x and p. A qubit or spin goes on a ball."""
    state, part = _pick(state, part, ("mode",), BALL)
    if part.kind in BALL:
        if not (x is p is ax is None):
            raise PhysicsError("A qubit or spin is drawn on a ball, which takes no x, p or ax. Leave them out.")
        return sphere(state, part, how)
    x = np.linspace(-6, 6, 121) if x is None else np.asarray(x)
    p = np.linspace(-6, 6, 121) if p is None else np.asarray(p)
    w = np.asarray(getattr(state, how)(part, x, p))
    cmap, lo, hi = _scale(how, w)
    fig, ax = _fig(ax=ax)
    im = ax.pcolormesh(x, p, w, cmap=cmap, vmin=lo, vmax=hi, shading="auto")
    fig.colorbar(im, ax=ax, label="W" if how == "wigner" else "Q")
    ax.set(xlabel="x", ylabel="p", aspect="equal")
    return fig


def _on_ball(a):
    """An array of the user's, at the angles wigner has when it is given none, read at TILES."""
    if a.dtype.kind not in "iuf" or a.ndim != 2 or min(a.shape) < 2:
        raise PhysicsError(
            "sphere takes real numbers as (len phi, len theta), for phi from 0 to 2 pi and theta from 0 to pi, both ends"
            f" in. You gave shape {a.shape} of {a.dtype}."
        )
    finite(a, "a number on the ball")
    for g, end in zip(TILES, (np.pi, 2 * np.pi)):
        a = np.array([np.interp(g, np.linspace(0, end, len(row)), row) for row in a]).T
    return a


def sphere(state, part=None, kind="wigner"):
    """The Wigner or Husimi picture of a qubit, a spin or spins.many on a ball, seen from two opposite sides: nothing is
    hidden. Or your own numbers, an array (len phi, len theta), phi from 0 to 2 pi and theta from 0 to pi."""
    if kind not in ("wigner", "husimi"):
        raise PhysicsError(f'kind is "wigner" or "husimi", you gave {kind!r}.')
    if isinstance(state, np.ndarray):
        w, label = _on_ball(state), "value"
        kind = "wigner" if w.min() < 0 else "husimi"
    else:
        state, part = _pick(state, part, BALL)
        if part.kind not in BALL:
            raise PhysicsError(f"sphere draws a qubit or a spin, you gave a {part.kind}: use plot.wigner or plot.bars.")
        w, label = getattr(state, kind)(part, *TILES), "W" if kind == "wigner" else "Q"
    cmap, lo, hi = _scale(kind, w)
    fig, axs = _fig(1, 2, figsize=(8, 4), subplot_kw=dict(projection="3d", proj_type="ortho", computed_zorder=False))
    t, f = np.meshgrid(np.linspace(0, np.pi, 61), np.linspace(0, 2 * np.pi, 121))
    for ax, up, turn in zip(axs, (20, -20), (30, 210)):
        ball = (np.sin(t) * np.cos(f), np.sin(t) * np.sin(f), np.cos(t))
        im = ax.plot_surface(*ball, rstride=1, cstride=1, shade=False, antialiased=False, lw=0, zorder=1)
        im.set(array=w.ravel(), cmap=cmap, clim=(lo, hi))
        ax.view_init(up, turn)
        a, b = np.radians((up, turn))
        for e, name in zip(np.vstack([np.eye(3), -np.eye(3)]), ("x", "y", "z", "-x", "-y", "-z")):
            front = 2 * (e @ (np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)) > 0)  # else behind the ball
            ax.plot(*np.outer(e, (1, 1.2)), color="0.4", lw=1, zorder=front)
            ax.text(*1.35 * e, name, ha="center", va="center", zorder=front)
        ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1))
        ax.set_box_aspect((1, 1, 1), zoom=1.2)
        ax.set_axis_off()
    fig.colorbar(im, ax=axs, shrink=0.8, label=label)
    return fig


def _levels(parts, dims):
    """The names of all levels of these parts, as measure writes them: 00, 01, 10, 11."""
    return list(map(labels(parts, dims), range(prod(dims))))


def _named(ax, rows, cols):
    """The names of the rows, the first on top, and of the columns: at most 16 of each."""
    for axis, names in ((ax.xaxis, cols), (ax.yaxis, rows)):
        some = range(0, len(names), -(-len(names) // 16))
        axis.set_ticks([i + 0.5 for i in some], [names[i] for i in some])
    ax.set(xlim=(0, len(cols)), ylim=(len(rows), 0))
    ax.tick_params(length=0)
    ax.tick_params(axis="x", rotation=90 if len(cols) > 1 and max(map(len, cols)) > 2 else 0)


def _phases(a, fig, ax, pad=0.05):
    """The colour of each entry's phase, (..., 3), and the colour bar that tells it."""
    bar = fig.colorbar(ScalarMappable(Normalize(-np.pi, np.pi), PHASE), ax=ax, shrink=0.8, pad=pad, label="phase")
    bar.set_ticks(np.arange(-2, 3) * np.pi / 2, labels=["-π", "-π/2", "0", "π/2", "π"])
    return PHASE(np.angle(a) / (2 * np.pi) + 0.5)[..., :3]


def _towers(a, rows, cols, label):
    """a as bars: the height is the size of an entry, the colour its phase."""
    if a.size > 4096:  # ponytail: a bar is six drawn faces, 4096 take seconds. The squares have no limit
        raise PhysicsError(f"phase=True draws up to 4096 bars, this has {a.size}. Leave phase out, or draw one part.")
    size = np.abs(a)
    top = size.max() or 1.0
    fig, ax = _fig(figsize=(7, 5), subplot_kw=dict(projection="3d"))
    i, j = np.nonzero(size > 1e-6 * top)
    colors = _phases(a[i, j], fig, ax, 0.15)  # room for the name of the height, which the layout does not see
    if len(i):
        edge = dict(shade=False, edgecolor="w", lw=4 / max(a.shape))  # a shade would change the colours
        ax.bar3d(j + 0.1, i + 0.1, 0, 0.8, 0.8, size[i, j], color=colors, **edge)
    _named(ax, rows, cols)
    ax.set_zlim(0, 1 if label == "density matrix" else top)
    ax.set_zlabel(label.replace("value", "size"), labelpad=10)
    return fig


def _tiles(a, rows, cols, label, both=False):
    """a as coloured squares, the first row on top: its real part, and its imaginary part if it has one or with both."""
    top = np.abs(a).max() or 1.0
    xs = [a.real, a.imag] if both or np.abs(a.imag).max() > 1e-12 * top else [a.real]
    # compressed: constrained cuts off the names beside squares that can't fill their space
    fig, axs = _fig(1, len(xs), figsize=(1 + 4 * len(xs), 4), squeeze=False, layout="compressed")
    for ax, x, title in zip(axs[0], xs, ("real part", "imaginary part")):
        gap = dict(edgecolors="w", lw=1.5) if max(a.shape) <= 32 else {}  # between squares, while they are big
        im = ax.pcolormesh(x, cmap=DIVERGING, vmin=-top, vmax=top, **gap)
        ax.set(aspect="equal", title=title if len(xs) > 1 else "")
        ax.xaxis.tick_top()
        _named(ax, rows, cols)
        ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=axs, shrink=0.8, label=label)
    return fig


def matrix(m, names=None, phase=False):
    """A matrix as coloured squares, blue below 0 and red above: a state (its density matrix), an operator, an array, or
    a map (chi for qubits, else choi). names: one for each row and column, in place of the levels. With phase=True as
    bars: the height is the size of each entry, and the colour its phase."""
    parts, label, both = getattr(m, "parts", ()), "value", False
    if isinstance(m, (State, Result)):
        m, parts = _pick(m, m.parts)
        a, own, label, both = m.rho, _levels(parts, m.dims), "density matrix", True
    elif hasattr(m, "choi"):
        qubits = all(p.dim == 2 for p in parts)
        a = m.chi if qubits else m.choi
        own = (
            ["".join(x) for x in product("IXYZ", repeat=len(parts))]
            if qubits
            else _levels([*parts] * 2, [p.dim for p in parts] * 2)
        )
    elif hasattr(m, "matrix"):
        a, own = m.matrix(), _levels(parts, [p.dim for p in parts])
    else:
        a, own = m, None
    if isinstance(a, Qty):
        u, size = unit(a)
        a, label = a.val / size, f"{label} ({u})"
    try:
        a = np.asarray(finite(a, "the matrix"), complex)
    except TypeError:
        raise PhysicsError(f"matrix draws one state, operator, map or table of numbers, you gave {m!r}.") from None
    if a.ndim != 2 or not a.size:
        raise PhysicsError(
            f"matrix draws one table, (rows, columns), you gave shape {a.shape}. Pick one, such as m[0]."
        )
    if names is not None and a.shape != (len(names),) * 2:
        raise PhysicsError(f"names needs one for each row and column of shape {a.shape}, you gave {len(names)}.")
    own = own if names is None else [str(x) for x in names]
    rows, cols = (own or [str(i) for i in range(n)] for n in a.shape)
    return _towers(a, rows, cols, label) if phase else _tiles(a, rows, cols, label, both)


def _pure(state, how):
    if state.v.shape[-1] > 1:
        raise PhysicsError(f"{how} needs a pure state, and this one is mixed. Use plot.matrix(state) for it.")


def _turn(a):
    """a without the phase in front of it, which means nothing: its largest entry is above 0."""
    big = a.flat[np.argmax(np.abs(a) > 0.999 * np.abs(a).max())]
    return a * abs(big) / big


def schmidt(state, part):
    """A pure state as a table: a row for each level of part (or a list of parts), a column for each level of the rest.
    One Schmidt number is no entanglement, more are. The phase in front of the state, which means nothing, is dropped.
    """
    state, _ = _pick(state, part)
    part, every = list(part) if isinstance(part, (list, tuple)) else [part], singles(state.parts)
    state = state._out(part)
    dim = [state.dims[state._ax(p)] for p in part]
    rest = [p for p in state.parts if p not in part]
    if not part or len(every) == len(part):
        raise PhysicsError(
            "schmidt splits a state in two: pass some of its parts, not all, as in plot.schmidt(psi, A)."
        )
    _pure(state, "schmidt")
    more = [state.dims[state._ax(p)] for p in rest]
    a = state._to(part + rest, dim + more).reshape(prod(dim), -1)
    s = np.linalg.svd(a, compute_uv=False)
    s = [f"{x:.3g}" for x in s[s > 1e-6]]
    fig = _tiles(_turn(a), _levels(part, dim), _levels(rest, more), "amplitude", True)
    fig.suptitle("Schmidt numbers " + ", ".join(s[:6] + ["..."] * (len(s) > 6)))
    for ax in fig.axes[:2]:
        ax.set_xlabel(
            "level of " + ", ".join(_name(m, every) for p in rest for m in (p.holds if p.kind == "rest" else [p]))
        )
    fig.axes[0].set_ylabel("level of " + ", ".join(_name(p, every) for p in part))
    return fig


def qubism(state):
    """A pure state of qubits as one square. The first two qubits pick a quarter of it: 00 top left, 01 top right, 10
    bottom left, 11 bottom right. The next two pick a quarter of that, and so on. A strong colour is a large entry, and
    the colour is its phase. When the quarters differ only in colour or strength, the first two are not tied to the rest.
    """
    state, _ = _pick(state, ())
    down, right = state.parts[::2], state.parts[1::2]
    if not right or any(p.kind != "qubit" for p in state.parts):
        raise PhysicsError(
            f"qubism draws two qubits or more and nothing else, you gave {len(state.parts)} parts: "
            f"{', '.join(p.kind for p in state.parts)}. Pick the qubits, as in state.part(A, B)."
        )
    _pure(state, "qubism")
    n, rows, cols = len(state.parts), 2 ** len(down), 2 ** len(right)
    a = _turn(state.v).reshape([2] * n).transpose(*range(0, n, 2), *range(1, n, 2)).reshape(rows, cols)
    fig, ax = _fig(figsize=(5.5, 4.5), layout="compressed")
    size = np.abs(a)[..., None] / np.abs(a).max()
    picture = 1 - size * (1 - _phases(a, fig, ax))  # white is 0
    ax.imshow(picture, extent=(0, cols, rows, 0), aspect=cols / rows, interpolation="nearest")
    ax.axhline(rows / 2, color="0.6", lw=1)
    ax.axvline(cols / 2, color="0.6", lw=1)
    _named(ax, _levels(down, [2] * len(down)), _levels(right, [2] * len(right)))
    ax.set(
        xlabel="level of " + ", ".join(_name(p, state.parts) for p in right),
        ylabel="level of " + ", ".join(_name(p, state.parts) for p in down),
    )
    return fig


def bloch(state, part=None, path=False):
    """The Bloch arrow of a qubit. A list of states gives one arrow each, with its place in the list, and a dict one
    arrow each with its name. With path=True they are one qubit in time, as a result r or r.states: a line, and the last
    arrow."""
    if path and isinstance(state, Result):
        state = state.states
    named = state if isinstance(state, dict) else dict(enumerate(state)) if isinstance(state, (list, tuple)) else None
    tips = []
    for s in [state] if named is None else named.values():
        rho = _rho(*_pick(s, part, ("qubit",)))
        if rho.shape != (2, 2):
            raise PhysicsError(f"bloch needs two levels, got {rho.shape[0]}: use bars for more")
        tips.append(np.array([2 * rho[0, 1].real, -2 * rho[0, 1].imag, (rho[0, 0] - rho[1, 1]).real]))
    if not tips:
        raise PhysicsError("bloch needs at least one state, you gave none.")
    if path and len(tips) < 2:
        raise PhysicsError("A path needs two states or more: pass a result, as in plot.bloch(r, path=True).")
    fig = _once(plt.figure())
    ax = fig.add_subplot(projection="3d")
    u, v = np.mgrid[0 : 2 * np.pi : 25j, 0 : np.pi : 13j]
    ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="0.6", lw=0.4, alpha=0.5)
    if path:
        ax.plot(*np.transpose(tips), color=COLORS[3], lw=1.5)
        tips, named = tips[-1:], None
    for k, (r, name) in enumerate(zip(tips, named or [""])):
        ax.quiver(0, 0, 0, *r, color=COLORS[(k + 4) % len(COLORS)], lw=2, arrow_length_ratio=0.15)
        ax.text(*r * (1 + 0.25 / max(np.linalg.norm(r), 1e-9)), str(name), ha="center", va="center")
    ax.set(xlabel="x", ylabel="y", zlabel="z", xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1), box_aspect=(1, 1, 1))
    ax.set(xticks=(-1, 0, 1), yticks=(-1, 0, 1), zticks=(-1, 0, 1))
    return fig


def bars(state, part=None, ax=None):
    state, part = _pick(state, part)
    pop = np.diag(_rho(state, part)).real
    fig, ax = _fig(ax=ax)
    ax.bar(np.arange(len(pop)), pop, color=COLORS[3])
    ax.set(xlabel="level", ylabel="chance", ylim=(0, 1))
    ax.xaxis.set_major_locator(plt.MaxNLocator("auto", integer=True))  # there is no level 0.25
    return fig


def levels(H, ax=None):
    """Energy levels: a list, or (sweep, level) numbers, or anything q.eig takes."""
    if hasattr(H, "terms"):
        from .run import eig

        H = eig(H)
    e, label = _plain(H, "energy")
    if e.ndim == 2 and len(e) == 1:  # one run: a plain list
        e = e[0]
    fig, ax = _fig(ax=ax)
    if e.ndim == 1:
        ax.hlines(e, 0, 1, color=COLORS[3])
        ax.set(xticks=[], ylabel=label)
    else:
        for k in range(e.shape[1]):
            ax.plot(e[:, k], color=COLORS[k % len(COLORS)])
        ax.set(xlabel="sweep", ylabel=label)
    return fig


def _label(axes, idx):
    """One line's swept values, each in the unit of its list's largest."""
    from .check import _show

    out = []
    for a, i in zip(axes, idx):
        u, size = unit(Qty(a.vals, a.dim)) if any(a.dim) else ("", 1)
        out.append(f"{a.name or 'sweep'}={_show(a.vals[i] / size)} {u}".rstrip())
    return ", ".join(out)


def _say(o):
    """o as the user wrote it, such as c.n, for labels."""
    from .check import _term

    return " + ".join(_term(repr(x.c), x.f) for x in o.terms) if hasattr(o, "terms") else str(o)


def lines(r, *ops, ax=None):
    """Each op's mean against time, one line per swept value."""
    if not ops:
        raise PhysicsError("lines needs at least one operator to follow: lines(r, q.n)")
    fig, ax = _fig(ax=ax)
    t, label = _plain(r.t, "t")
    axes = list(r._axes)
    k = 0
    for o in ops:
        m = r.mean(o)
        if not np.allclose(np.imag(getattr(m, "val", m)), 0):
            raise PhysicsError(
                f"The mean of {_say(o)} is not real, so it has no line. Follow its parts instead, such as .x or .n."
            )
        m, name = _plain(m, _say(o))  # in its unit, as "H (GHz)"
        for row, y in enumerate(m.reshape(-1, len(t))):
            idx = np.unravel_index(row, [len(a.vals) for a in axes]) if axes else ()
            lab = " ".join(s for s in (name if len(ops) > 1 else "", _label(axes, idx) if axes else "") if s)
            ax.plot(t, y, color=COLORS[k % len(COLORS)], label=lab or None)
            k += 1
    ax.set(xlabel=label, ylabel="mean " + name if len(ops) == 1 else "mean")
    if k > 1 and ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)  # beside the lines, never on them
    return fig


def plot(r, *ops):
    """What a result shows: lines, and the Wigner picture of the last state when it has one mode."""
    last = r.last  # one state, a swept one, or a list of them over two lists: those draw lines only
    one = last[0] if isinstance(last, list) else last
    parts = singles(one.parts)
    modes = [p for p in parts if getattr(p, "kind", None) == "mode"]
    if not ops:
        ops = [p.n for p in parts if hasattr(p, "n")]
    if not ops:  # parts read back by q.load carry no operators
        raise PhysicsError("This result has nothing to draw by itself: pass the operators, as r.plot(c.n).")
    if len(modes) != 1 or one is not last or getattr(last, "axis", None) is not None:
        return lines(r, *ops)
    fig, (a, b) = _fig(1, 2, figsize=(11, 4))
    lines(r, *ops, ax=a)
    wigner(last, modes[0], ax=b)
    return fig
