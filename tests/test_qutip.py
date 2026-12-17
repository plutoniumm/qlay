"""Every QuTiP name that the coverage file calls covered: the line that does it here, and its number beside QuTiP's."""

import contextlib
import io
import os
import re
import tempfile
import unittest
import warnings

import numpy as np
import qutip as qt
import qlay as q
from qlay import bath, channel, control, floquet, info, optics, plot, spins

DOCS = os.path.join(os.path.dirname(__file__), "..", "docs")
COVER = os.path.join(DOCS, "superpowers/specs/2026-12-16-qlay-coverage.md")
PAGE = os.path.join(DOCS, "guide/qutip.md")
THEMES = {}


def theme(title):
    """A row of the coverage file. The function gives (names, ours, QuTiP's) or (names, ours, QuTiP's, tol)."""
    return lambda f: THEMES.setdefault(title, f)


def num(x):
    """A number or an array. A state, theirs or ours, gives its density matrix: the phase of a ket means nothing."""
    if isinstance(x, qt.Qobj):
        return (qt.ket2dm(x) if x.isket or x.isbra else x).full()
    if hasattr(x, "rho"):
        return x.rho
    if hasattr(x, "terms") and hasattr(x, "matrix"):
        return x.matrix()
    if isinstance(x, (list, tuple)):
        return np.array([num(k) for k in x])
    return np.asarray(x)


def unit(d, *k):
    """|i><j| as an array, or |i> with one number."""
    return np.eye(d)[k[0]] if len(k) == 1 else np.outer(np.eye(d)[k[0]], np.eye(d)[k[1]])


def data(fig):
    """The numbers in a matplotlib figure: its picture, else its bars, else its lines."""
    ax = fig.axes[0]
    for c in [*ax.images, *ax.collections]:
        if c.get_array() is not None:
            return np.asarray(c.get_array()).ravel()
    if ax.patches:
        return np.array([b.get_height() for b in ax.patches])
    return np.array([line.get_ydata() for line in ax.lines])


def turn(x):
    """A superoperator of QuTiP, which stacks columns, as ours, which reads rows. And back."""
    D = round(len(x) ** 0.5)
    return np.asarray(x).reshape(D, D, D, D).transpose(1, 0, 3, 2).reshape(D * D, D * D)


def heights(ax):
    """The heights of the flat lines in a picture of energy levels."""
    ys = [line.get_ydata() for line in ax.lines]
    ys += [seg[:, 1] for c in ax.collections for seg in c.get_segments()]
    return sorted({round(float(y[0]), 6) for y in ys})


@theme("operators on a part")
def operators():
    c, d, A, S = q.mode(dim=6), q.qudit(6), q.qubit(), q.spin(1.5)
    yield "destroy", c.a, qt.destroy(6)
    yield "create", c.a.dag, qt.create(6)
    yield "num", c.n, qt.num(6)
    yield "position", c.x, qt.position(6)
    yield "momentum", c.p, qt.momentum(6)
    F = np.exp(2j * np.pi / 6 * np.outer(range(6), range(6))) / 6**0.5
    yield "phase", q.op(F * (2 * np.pi / 6 * np.arange(6)) @ F.conj().T, d), qt.phase(6)
    yield "qeye identity qeye_like", c.n + 1, qt.num(6) + qt.qeye(6)
    yield "qzero qzero_like", c.n - c.n, qt.qzero(6)
    yield "qdiags", q.op(np.diag([1, 2, 3, 4, 5], 1), d), qt.qdiags([1, 2, 3, 4, 5], 1)
    yield "sigmax", A.x, qt.sigmax()
    yield "sigmay", A.y, qt.sigmay()
    yield "sigmaz", A.z, qt.sigmaz()
    yield "sigmap", A.a, qt.sigmap()
    yield "sigmam", A.a.dag, qt.sigmam()
    yield "jmat spin_J_set", [S.jx, S.jy, S.jz], list(qt.jmat(1.5))
    yield "spin_Jx spin_Jy spin_Jz", [S.jx, S.jy, S.jz], [qt.spin_Jx(1.5), qt.spin_Jy(1.5), qt.spin_Jz(1.5)]
    yield "spin_Jp spin_Jm", [S.jp, S.jm], [qt.spin_Jp(1.5), qt.spin_Jm(1.5)]
    yield "displace", c.D(0.5 + 0.2j), qt.displace(60, 0.5 + 0.2j).full()[:6, :6]
    yield "squeeze", c.S(0.4), qt.squeeze(60, 0.4).full()[:6, :6]
    m, n = q.mode(), q.mode()
    two = q.exp(0.5 * 0.6 * (m.a * n.a - m.a.dag * n.a.dag)) * (m.ket(1) * n.ket(0))
    a, b = qt.tensor(qt.destroy(25), qt.qeye(25)), qt.tensor(qt.qeye(25), qt.destroy(25))
    psi = qt.squeezing(a, b, 0.6) * qt.basis([25, 25], [1, 0])
    yield "squeezing", [two.mean(m.n), two.mean(m.x * n.x)], [
        qt.expect(a.dag() * a, psi),
        qt.expect((a + a.dag()) * (b + b.dag()) / 2, psi),
    ]
    yield "commutator", A.x * A.y - A.y * A.x, qt.commutator(qt.sigmax(), qt.sigmay())
    T = q.qudit(3)
    yield "qutrit_ops", [q.op(unit(3, *k), T) for k in [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)]], list(
        qt.qutrit_ops()
    )
    f, g = q.fermion(), q.fermion()
    yield "fcreate fdestroy", f.a.dag * g.a + f.a * g.a, qt.fcreate(2, 0) * qt.fdestroy(2, 1) + qt.fdestroy(
        2, 0
    ) * qt.fdestroy(2, 1)
    yield "tunneling", q.op(np.eye(6, k=1) + np.eye(6, k=-1), d), qt.tunneling(6)
    yield "Qobj", q.op([[0, 2], [1, 0]], A), qt.Qobj([[0, 2], [1, 0]])


@theme("time in a formula")
def time():
    A = q.qubit()
    t = np.linspace(0, 4, 21)
    H0, X = 0.5 * qt.sigmaz(), qt.sigmax()
    r = q.run(0.5 * A.z + q.cos(3 * q.t) * A.x, t, tol=1e-8)
    s = qt.sesolve(qt.QobjEvo([H0, [X, lambda t: np.cos(3 * t)]]), qt.basis(2, 0), t, e_ops=[qt.sigmaz()])
    yield "QobjEvo", r.mean(A.z), s.expect[0], 1e-4
    r = q.run(0.5 * A.z + q.data(t, np.exp(-t)) * A.x, t, tol=1e-8)
    s = qt.sesolve([H0, [X, qt.coefficient(np.exp(-t), tlist=t)]], qt.basis(2, 0), t, e_ops=[qt.sigmaz()])
    yield "coefficient Coefficient", r.mean(A.z), s.expect[0], 1e-4


@theme("parts join by themselves")
def join():
    A, B, C = q.qubit(), q.qudit(3), q.qubit()
    a, b, g = qt.rand_ket(2, seed=1), qt.rand_ket(3, seed=2), qt.rand_ket(2, seed=3)
    s = q.state(a.full(), A) * q.state(b.full(), B) * q.state(g.full(), C)
    S = qt.tensor(a, b, g)
    yield "tensor", s, S
    yield "composite", A.z * B.n, qt.composite(qt.sigmaz(), qt.num(3))
    U = qt.core.gates.cnot()
    yield "expand_operator", q.cx(A, C) * s, qt.expand_operator(U, [2, 3, 2], [0, 2]) * S
    m = info.random(A, B, C, rank=3, seed=1)
    M = qt.Qobj(m.rho, dims=[[2, 3, 2]] * 2)
    yield "ptrace", m.part(A, C), M.ptrace([0, 2])
    yield "tensor_contract", m.part(A), qt.tensor_contract(M, (1, 4), (2, 5))
    yield "tensor_swap", m.part(C, B, A), qt.tensor_swap(M, (0, 2), (3, 5))
    yield "einsum", np.einsum("abcdbc->ad", m.rho.reshape([2, 3, 2] * 2)), qt.einsum("abcdbc->ad", M)
    yield "local_matmul", C.y * s, qt.local_matmul(qt.sigmay(), S, 2)
    n = q.propagator(0, 1, noise=C.loss(0.3))
    N = qt.propagator(qt.qzero(2), 1, [0.3**0.5 * qt.sigmap()])
    yield "subsystem_apply", n * m, qt.subsystem_apply(M, N, [False, False, True])


@theme("states")
def states():
    c, d, S = q.mode(dim=30), q.qudit(6), q.spin(1.5)
    A, B, T = q.qubit(), q.qubit(), q.qudit(3)
    yield "basis fock", d.ket(2), qt.basis(6, 2)
    yield "bra", d.ket(2).v.conj().T, qt.bra("2", 6).full()
    yield "ket", A.ket(0) * B.ket(1), qt.ket("01")
    yield "ket2dm", (A.ket(0) + A.ket(1)).rho, qt.ket2dm((qt.basis(2, 0) + qt.basis(2, 1)).unit())
    yield "fock_dm", d.ket(2), qt.fock_dm(6, 2)
    yield "coherent", c.coherent(1 + 0.5j), qt.coherent(30, 1 + 0.5j)
    yield "coherent_dm", c.coherent(1 + 0.5j), qt.coherent_dm(30, 1 + 0.5j)
    yield "thermal_dm", c.thermal(0.4), qt.thermal_dm(30, 0.4)
    yield "maximally_mixed_dm", q.state(np.eye(6) / 6, d), qt.maximally_mixed_dm(6)
    yield "projection", q.op(unit(6, 2, 4), d), qt.projection(6, 2, 4)
    yield "qstate", A.ket(1) * B.ket(0), qt.qstate("ud")
    yield "qutrit_basis", [T.ket(k) for k in range(3)], list(qt.qutrit_basis())
    yield "phase_basis", q.state(np.exp(2j * np.pi * 2 / 6 * np.arange(6)) / 6**0.5, d), qt.phase_basis(6, 2)
    yield "spin_state", S.ket(2), qt.spin_state(1.5, -0.5)
    turn = q.exp(-0.4j * S.jz) * q.exp(-0.7j * S.jy)
    yield "spin_coherent", turn * S.ket(0), qt.spin_coherent(1.5, 0.7, 0.4)
    yield "state_index_number", np.unravel_index(4, [2, 3]), qt.state_index_number([2, 3], 4)
    yield "state_number_enumerate", list(np.ndindex(2, 3)), list(qt.state_number_enumerate([2, 3]))
    yield "state_number_index", np.ravel_multi_index([1, 1], [2, 3]), qt.state_number_index([2, 3], [1, 1])
    yield "state_number_qobj", A.ket(1) * T.ket(1), qt.state_number_qobj([2, 3], [1, 1])


@theme("q.run")
def run():
    A = q.qubit()
    t = np.linspace(0, 5, 11)
    H, Hq = 0.5 * A.z + 0.4 * A.x, 0.5 * qt.sigmaz() + 0.4 * qt.sigmax()
    up, jump = qt.basis(2, 1), 0.3**0.5 * qt.sigmap()
    yield "sesolve", q.run(H, t, A.ket(1)).mean(A.z), qt.sesolve(Hq, up, t, e_ops=[qt.sigmaz()]).expect[0], 1e-3
    yield "krylovsolve", q.run(H, t, A.ket(1)).mean(A.z), qt.krylovsolve(Hq, up, t, 2, e_ops=[qt.sigmaz()]).expect[
        0
    ], 1e-3
    exact = qt.mesolve(Hq, up, t, [jump], e_ops=[qt.sigmaz()]).expect[0]
    yield "mesolve", q.run(H, t, A.ket(1), A.loss(0.3)).mean(A.z), exact, 1e-3
    own, noise = channel.lindblad(turn(qt.liouvillian(Hq, [jump]).full()), A)
    yield "mesolve", q.run(own, t, A.ket(1), noise).mean(A.z), exact, 1e-3
    r = q.run(H, t, A.ket(1), A.loss(0.3), method="jump", shots=400, track=A.z)
    m = qt.mcsolve(Hq, up, t, [jump], e_ops=[qt.sigmaz()], ntraj=400, seeds=1, options={"progress_bar": False})
    yield "mcsolve McResult", r.mean(A.z), m.average_expect[0], 0.15
    yield "MultiTrajResult", r.mean(A.z), exact, 5 * r.sem(A.z).max()
    r = q.run(H, t, A.ket(1), A.loss(0.3), method="jump", shots=20000, track=A.z, sem=0.02)
    m = qt.mcsolve(
        Hq,
        up,
        t,
        [jump],
        e_ops=[qt.sigmaz()],
        ntraj=20000,
        target_tol=0.04,
        seeds=1,
        options={"progress_bar": False},
    )
    yield "mcsolve", r.mean(A.z), m.average_expect[0], 0.15
    yield "mcsolve", float(r.sem(A.z).max() < 0.02), 1.0
    clicks = q.run(H, t, A.ket(1), detect=A.count(0.3), shots=400).record.mean(0)[0] / np.diff(t)
    yield "McResult", clicks, m.photocurrent[0], 0.12


@theme("`r.mean(x)`")
def means():
    A, c = q.qubit(), q.mode()
    rho, o = qt.rand_dm(2, seed=4), qt.sigmax() + 0.3 * qt.sigmaz()
    s = q.state(rho.full(), A)
    yield "expect", s.mean(A.x + 0.3 * A.z), qt.expect(o, rho)
    yield "variance", s.var(A.x + 0.3 * A.z), qt.variance(o, rho)


@theme("q.steady")
def steady():
    A = q.qubit()
    H, Hq, L = 0.5 * A.z + 0.4 * A.x, 0.5 * qt.sigmaz() + 0.4 * qt.sigmax(), [0.3**0.5 * qt.sigmap()]
    s, S = q.steady(H, A.loss(0.3), tol=1e-9), qt.steadystate(Hq, L)
    yield "steadystate", s, S, 1e-7
    r = floquet.steady(H + 0.6 * q.cos(1.5 * q.t) * A.x, A.loss(0.3), T=2 * np.pi / 1.5, tol=1e-8)
    S = qt.steadystate_fourier(Hq, L, 0.6 * qt.sigmax(), 1.5, n_it=12)
    yield "steadystate_fourier", r.mean(A.z)[:-1].mean(), qt.expect(qt.sigmaz(), S), 1e-5
    table = channel.liouvillian(H, A.loss(0.3))
    off = np.eye(4) - np.outer(s.rho, np.eye(2))
    R = qt.pseudo_inverse(qt.liouvillian(Hq, L), method="pinv").full()
    yield "pseudo_inverse", off @ np.linalg.pinv(table) @ off, turn(R), 1e-6


@theme("`q.eig`")
def eig():
    A, B = q.qubit(), q.qubit()
    Z, X = qt.tensor(qt.sigmaz(), qt.sigmaz()), qt.tensor(qt.sigmax(), qt.sigmax())
    e, v = q.eig(A.z * B.z + 0.1 * A.x * B.x, states=True)
    theirs = qt.simdiag([Z, X])[0]
    yield "simdiag", sorted((round(s.mean(A.z * B.z)), round(s.mean(A.x * B.x))) for s in v), sorted(
        zip(*np.round(theirs))
    )
    ours, (_, ax) = plot.levels(A.z * B.z + 0.5 * A.x), qt.plot_energy_levels(
        [Z + 0.5 * qt.tensor(qt.sigmax(), qt.qeye(2))]
    )
    yield "plot_energy_levels", heights(ours.axes[0]), heights(ax)


@theme("q.propagator")
def propagator():
    A = q.qubit()
    H, Hq, L = 0.5 * A.z + 0.4 * A.x, 0.5 * qt.sigmaz() + 0.4 * qt.sigmax(), [0.3**0.5 * qt.sigmap()]
    yield "propagator", q.propagator(H, 1.3), qt.propagator(Hq, 1.3), 1e-5
    m = q.propagator(H, 1.3, noise=A.loss(0.3), tol=1e-8)
    yield "Propagator", m.super, turn(qt.Propagator(Hq, c_ops=L)(1.3).full()), 1e-6
    ts = [0, 0.5, 1.3]
    yield "propagator", q.propagator(H, ts), qt.propagator(Hq, ts), 1e-5
    maps = q.propagator(H, ts, noise=A.loss(0.3), tol=1e-8)
    yield "Propagator", [k.super for k in maps], [turn(k.full()) for k in qt.propagator(Hq, ts, L)], 1e-6
    S = qt.propagator_steadystate(qt.propagator(Hq, 1.3, L))
    yield "propagator_steadystate", m**200 * A.ket(0), S, 1e-5


@theme("`r.save()`")
def save():
    A = q.qubit("A")
    r = q.run(A.x, [0, 0.3, 1])
    with tempfile.TemporaryDirectory() as d:
        r.save(d + "/r.npz")
        back = q.load(d + "/r.npz")
        qt.qsave(qt.qeye(2), d + "/r")
        yield "qsave qload", back.mean(A.z), r.mean(A.z)


@theme("units")
def units():
    c = q.mode()
    w, T = 5.0, 60.0  # GHz, mK
    kT = qt.convert_unit(T, "mK", "GHz")
    nth = c.thermal(T=T * q.mK, w=w * q.GHz).mean(c.n)
    yield "n_thermal", nth, qt.n_thermal(w, kT), 1e-4
    yield "convert_unit", w / np.log(1 + 1 / nth), kT, 1e-3
    yield "convert_unit", [k / q.GHz for k in (q.meV, 1e-3 * q.eV, 1e-22 * q.J)], [
        qt.convert_unit(*k, "GHz") for k in ((1, "meV"), (1e-3, "eV"), (1e-22, "J"))
    ], 1e-3


@theme("`r.wigner(c)`")
def wigner():
    c, d, S = q.mode(), q.mode(), q.spin(1.5)
    x = np.linspace(-4, 4, 41)
    s, S0 = (c.coherent(1 + 0.5j) + c.ket(1)), (qt.coherent(40, 1 + 0.5j) + qt.basis(40, 1)).unit()
    yield "wigner", s.wigner(c, x, x), qt.wigner(S0, x, x)
    yield "qfunc QFunc", [s.husimi(c, x, x)] * 2, [qt.qfunc(S0, x, x), qt.QFunc(x, x)(S0)]
    up, th, ph = info.random(S, rank=2, seed=1), np.linspace(0, np.pi, 7), np.linspace(0, 2 * np.pi, 9)
    up_q = qt.Qobj(up.rho)
    yield "spin_wigner", up.wigner(S, th, ph), qt.spin_wigner(up_q, th, ph)[0]
    yield "spin_q_function", up.husimi(S, th, ph), qt.spin_q_function(up_q, th, ph)[0]
    p = np.linspace(-8, 8, 321)
    P = qt.HarmonicOscillatorProbabilityFunction(qt.ket2dm(S0), extent=[-4, 4], steps=41)
    yield "HarmonicOscillatorProbabilityFunction Distribution", s.wigner(c, x, p).sum(0) * 0.05, P.data
    F = qt.HarmonicOscillatorWaveFunction(S0, extent=[-4, 4], steps=41)
    yield "HarmonicOscillatorWaveFunction", s.wave(c, x), F.data
    from qutip import _distributions

    waves = [c.ket(n).wave(c, x) for n in range(5)]
    yield "psi_fock_multiple_position_complex", waves, _distributions.psi_fock_multiple_position_complex(4, x + 0j)
    turn = q.exp(-0.3j * c.n - 0.8j * d.n)
    s2 = turn * (c.coherent(0.7) * d.ket(0) + c.ket(1) * d.ket(2))
    S2 = (qt.tensor(qt.coherent(30, 0.7), qt.basis(30, 0)) + qt.tensor(qt.basis(30, 1), qt.basis(30, 2))).unit()
    P = qt.distributions.TwoModeQuadratureCorrelation(S2, 0.3, 0.8, [[-4, 4]] * 2, 41)
    yield "TwoModeQuadratureCorrelation", abs(s2.wave((c, d), (x, x))) ** 2, P.data
    A, B = q.qubit(), q.qubit()
    two = info.random(A, B, seed=5)
    point = lambda P, t, f: 0.5 + 3**0.5 / 2 * (np.sin(t) * (np.cos(f) * P.x + np.sin(f) * P.y) + np.cos(t) * P.z)
    grid = [
        [two.mean(point(A, t, f) * point(B, t, f)) for f in np.linspace(2 * np.pi, 0, 5)]
        for t in np.linspace(np.pi, 0, 5)
    ]
    theirs = qt.wigner_transform(qt.Qobj(two.v, dims=[[2, 2], [1]]), 0.5, False, 5, ["l", "l"])
    yield "wigner_transform", grid, np.array(theirs)


@theme("qlay.plot")
def plots():
    A, B, c, S = q.qubit(), q.qubit(), q.mode(dim=20), q.spin(2)
    psi, Psi = q.cx(A, B) * A.ry(0.7) * (A.ket(0) * B.ket(0)), np.cos(0.35) * qt.ket("00") + np.sin(0.35) * qt.ket("11")
    rho = qt.ket2dm(Psi).full().real
    yield "hinton", data(plot.matrix(psi)), rho.ravel()
    qt.hinton(qt.ket2dm(Psi))
    tops = lambda ax: sorted({round(float(z), 6) for k in ax.collections for z in np.ravel(k._faces[..., 2])})
    tilt = A.s * psi
    yield "matrix_histogram", tops(plot.matrix(tilt, phase=True).axes[0]), tops(
        qt.matrix_histogram(tilt.rho, bar_style="abs", color_style="phase")[1]
    )
    ends = lambda colors: np.subtract(colors(0.0), colors(1.0))  # a phase of -pi and one of pi look the same
    yield "complex_phase_cmap", ends(plot.PHASE), ends(qt.complex_phase_cmap())
    many, v = [q.qubit() for _ in range(4)], np.random.default_rng(0).random(16)
    v /= np.linalg.norm(v)
    ours = 1 - plot.qubism(q.state(v, *many)).axes[0].images[0].get_array()  # how far from white: the size of an entry
    theirs = 1 - qt.plot_qubism(qt.Qobj(v, dims=[[2] * 4, [1] * 4]))[1].images[0].get_array()
    yield "plot_qubism", ours[..., 1] / ours[..., 1].max(), theirs[..., 1]
    yield "plot_schmidt", data(plot.schmidt(psi, A)), Psi.full().real.ravel()
    qt.plot_schmidt(Psi)
    s, x = c.coherent(1), np.linspace(-4, 4, 41)
    yield "plot_fock_distribution", data(plot.bars(s)), data(qt.plot_fock_distribution(qt.coherent(20, 1))[0]), 1e-6
    yield "plot_wigner", data(plot.wigner(s, c, x, x)), qt.wigner(qt.coherent(40, 1), x, x).ravel(), 1e-6
    yield "plot_qfunc", data(plot.husimi(s, c, x, x)), qt.qfunc(qt.coherent(40, 1), x, x).ravel(), 1e-6
    one = plot.wigner(c.ket(1), c, x, x).axes[0].collections[0]
    W = qt.wigner(qt.basis(20, 1), x, x)
    at = -W.min() / (W.max() - W.min())
    yield "wigner_cmap", one.cmap(one.norm(0.0)), qt.wigner_cmap(W)(at), 0.05
    T, th, ph = S.ket(1), np.linspace(0, np.pi, 61), np.linspace(0, 2 * np.pi, 61)
    W = qt.spin_wigner(qt.spin_state(2, 1), th, ph)[0]
    ball = data(plot.sphere(T))
    yield "plot_wigner_sphere", [ball.min(), ball.max()], [W.min(), W.max()], 0.02
    yield "sphereplot", ball, data(plot.sphere(W)), 0.01
    qt.sphereplot(W, th, ph)
    Q = qt.spin_q_function(qt.spin_state(2, 1), th, ph)[0]
    ball = data(plot.sphere(T, kind="husimi"))
    yield "plot_spin_distribution", [ball.min(), ball.max()], [Q.min(), Q.max()], 0.02
    b, up = qt.Bloch(), A.ry(0.7) * A.ket(0)
    b.add_states(qt.Qobj(up.v))
    line = plot.bloch(up)
    yield "Bloch", [up.mean(o) for o in (A.x, A.y, A.z)], b.vectors[0]
    r = q.run(A.x, [0, 0.1, 0.2, 0.3], tol=1e-8)
    m = qt.sesolve(qt.sigmax(), qt.basis(2, 0), [0, 0.1, 0.2, 0.3], e_ops=[qt.sigmaz()])
    yield "plot_expectation_values", data(r.plot(A.z)), data(qt.plot_expectation_values(m)[0]), 1e-5


@theme("`r.movie()`")
def movies():
    A, B, c, t = q.qubit(), q.qubit(), q.mode(), [0, 0.4, 0.8]
    r = q.run(c.n, t, c.coherent(1))
    two = q.run(A.x * B.x, t)
    kets = [qt.coherent(10, np.exp(-1j * k)) for k in t]
    x = np.linspace(-4, 4, 11)
    bells = [qt.ket("00")] * 3
    ball = [qt.spin_wigner(qt.basis(2, 0), x[5:], x[5:])] * 3
    frames = lambda a: len(list((a if hasattr(a, "new_frame_seq") else a[1]).new_frame_seq()))
    pairs = [
        ("anim_wigner", r.movie(c), qt.anim_wigner(kets, x, x)),
        ("anim_qfunc", r.movie(c, plot.husimi), qt.anim_qfunc(kets, x, x)),
        ("anim_fock_distribution", r.movie(c, plot.bars), qt.anim_fock_distribution(kets)),
        ("anim_hinton", two.movie(plot.matrix), qt.anim_hinton([k.proj() for k in bells])),
        ("anim_matrix_histogram", two.movie(plot.matrix), qt.anim_matrix_histogram([k.proj() for k in bells])),
        ("anim_schmidt", two.movie(A, plot.schmidt), qt.anim_schmidt(bells)),
        ("anim_qubism", two.movie(plot.qubism), qt.anim_qubism(bells)),
        ("anim_sphereplot", two.movie(A), qt.anim_sphereplot([b[0] for b in ball], x[5:], x[5:])),
        (
            "anim_spin_distribution",
            two.movie(A, plot.sphere),
            qt.anim_spin_distribution([b[0] for b in ball], *ball[0][1:]),
        ),
        ("anim_wigner_sphere", two.movie(A), qt.anim_wigner_sphere([b[0] for b in ball])),
    ]
    for name, ours, theirs in pairs:
        yield name, frames(ours), frames(theirs)


@theme("joined states")
def joined():
    A, B, C = q.qubit(), q.qubit(), q.qubit()
    pair, off = A.ket(0) * B.ket(0), A.ket(1) * B.ket(0)
    yield "bell_state", q.cx(A, B) * A.h * pair, qt.bell_state("00")
    yield "ghz_state", q.cx(A, C) * q.cx(A, B) * A.h * (pair * C.ket(0)), qt.ghz_state(3)
    w = A.ket(1) * B.ket(0) * C.ket(0) + A.ket(0) * B.ket(1) * C.ket(0) + A.ket(0) * B.ket(0) * C.ket(1)
    yield "w_state", w, qt.w_state(3)
    yield "singlet_state", A.ket(0) * B.ket(1) - off, qt.singlet_state()
    yield "triplet_states", [A.ket(1) * B.ket(1), A.ket(0) * B.ket(1) + off, pair], qt.triplet_states()
    D = q.qudit(4)
    many = lambda f: np.mean([f(k) for k in range(400)])  # random: the law is the same, not the draw
    first = lambda m: abs(num(m)[0, 0]) ** 2
    yield "rand_ket", many(lambda k: first(info.random(D, seed=k))), many(
        lambda k: first(qt.rand_ket(4, seed=k).proj())
    ), 0.02
    yield "rand_dm", many(lambda k: info.purity(info.random(D, rank=4, seed=k))), many(
        lambda k: qt.rand_dm(4, distribution="ginibre", seed=k).purity()
    ), 0.02
    yield "rand_unitary", many(lambda k: first(info.random(D, kind="unitary", seed=k))), many(
        lambda k: first(qt.rand_unitary(4, seed=k))
    ), 0.02
    H, Hq = num(info.random(D, kind="hermitian", seed=1)), qt.rand_herm(4, seed=1).full()
    yield "rand_herm", H - H.conj().T, Hq - Hq.conj().T
    yield "rand_stochastic", (abs(num(info.random(D, kind="unitary", seed=1))) ** 2).sum(0), qt.rand_stochastic(
        4, seed=1
    ).full().sum(0)


@theme("qlay.info")
def numbers():
    A, B, c, d = q.qubit(), q.qudit(3), q.mode(), q.mode()
    s, t = info.random(A, B, rank=2, seed=1), info.random(A, B, rank=6, seed=2)
    S, T = [qt.Qobj(x.rho, dims=[[2, 3]] * 2) for x in (s, t)]
    yield "fidelity", info.fidelity(s, t) ** 0.5, qt.fidelity(S, T)
    yield "tracedist", info.distance(s, t), qt.tracedist(S, T)
    yield "bures_angle", info.distance(s, t, "angle"), qt.bures_angle(S, T)
    yield "bures_dist", info.distance(s, t, "bures"), qt.bures_dist(S, T)
    yield "hellinger_dist", info.distance(s, t, "hellinger"), qt.hellinger_dist(S, T)
    yield "hilbert_dist", info.distance(s, t, "hilbert") ** 2, qt.hilbert_dist(S, T)
    P = q.qubit()
    u = info.random(A, P, rank=2, seed=3)
    U = qt.Qobj(u.rho, dims=[[2, 2]] * 2)
    yield "concurrence", info.concurrence(u), qt.concurrence(U)
    yield "negativity", info.negativity(u, A), qt.negativity(U, 0)
    yield "entangling_power", info.power(q.cx(A, P)), qt.entangling_power(qt.core.gates.cnot())
    yield "entropy_conditional", info.conditional(s, A, B, np.e), qt.entropy_conditional(S, 1)
    yield "entropy_linear", info.entropy(s, kind="linear"), qt.entropy_linear(S)
    yield "entropy_mutual", info.mutual(s, A, B, np.e), qt.entropy_mutual(S, 0, 1)
    yield "entropy_relative", info.relative(s, t, np.e), qt.entropy_relative(S, T)
    yield "entropy_vn", info.entropy(s, np.e), qt.entropy_vn(S)
    yield "partial_transpose", info.transpose(s, A), qt.partial_transpose(S, [1, 0])
    g = q.exp(0.3 * (c.a.dag * d.a.dag - c.a * d.a)) * (c.coherent(0.4) * d.ket(0))
    n = 24
    a, b = qt.tensor(qt.destroy(n), qt.qeye(n)), qt.tensor(qt.qeye(n), qt.destroy(n))
    G = (0.3 * (a.dag() * b.dag() - a * b)).expm() * qt.tensor(qt.coherent(n, 0.4), qt.basis(n, 0))
    G = qt.ket2dm(G)
    quad, ops = [c.x, c.p, d.x, d.p], [c.a, c.a.dag, d.a, d.a.dag]
    x, p = lambda o: (o + o.dag()) / 2**0.5, lambda o: -1j * (o - o.dag()) / 2**0.5
    Quad = [x(a), p(a), x(b), p(b)]
    V = qt.wigner_covariance_matrix(a, b, rho=G)
    yield "wigner_covariance_matrix", info.covariance(g), V, 1e-5
    yield "covariance_matrix", info.covariance(g, *quad), qt.covariance_matrix(Quad, G), 1e-5
    yield "logarithmic_negativity", info.negativity(V, 0, log=True) * np.log(2), qt.logarithmic_negativity(V), 1e-5
    table = lambda ops: [[g.mean(k * j) for k in ops] for j in ops]
    yield "correlation_matrix", table(quad[:2]), qt.correlation_matrix(Quad[:2], G), 1e-5
    yield "correlation_matrix_field", table(ops), qt.correlation_matrix_field(a, b, G), 1e-5
    yield "correlation_matrix_quadrature", table(quad), qt.correlation_matrix_quadrature(a, b, G), 1e-5


@theme("qlay.channel")
def maps():
    A, B = q.qubit(), q.qubit()
    H, Hq, L = (
        0.5 * A.z + 0.4 * A.x + 0.2 * A.y,
        0.5 * qt.sigmaz() + 0.4 * qt.sigmax() + 0.2 * qt.sigmay(),
        [0.6 * qt.sigmap()],
    )
    m, M = q.propagator(H, 1.3, noise=A.loss(0.36), tol=1e-9), qt.propagator(Hq, 1.3, L)
    ks = [qt.Qobj(k) for k in m.kraus]
    yield "to_super", m.super, turn(M.full())
    yield "to_choi", m.choi, turn(qt.to_choi(M).full())
    sign = np.array([1, 1, -1, 1])  # QuTiP's Y is ours turned over
    yield "to_chi qpt", 4 * m.chi * np.outer(sign, sign), qt.to_chi(M)
    ops = [[qt.qeye(2), qt.sigmax(), qt.sigmay(), qt.sigmaz()]]
    yield "qpt", m.chi.T, qt.qpt(M, ops)
    yield "to_superpauli", m.pauli * np.outer(sign, sign), qt.to_superpauli(M)
    yield "to_kraus", sum(k @ np.diag([0.2, 0.8]) @ k.conj().T for k in m.kraus), sum(
        k * qt.Qobj(np.diag([0.2, 0.8])) * k.dag() for k in qt.to_kraus(M)
    )
    left, right = qt.to_stinespring(M)
    rho = np.diag([0.2, 0.8])
    out = lambda a, b: np.einsum("iaja->ij", (a @ rho @ b.conj().T).reshape(2, len(a) // 2, 2, len(a) // 2))
    yield "to_stinespring", out(m.stinespring, m.stinespring), out(left.full(), right.full())
    yield "kraus_to_super", channel.kraus(m.kraus, A).super, turn(qt.kraus_to_super(ks).full())
    yield "kraus_to_choi", channel.kraus(m.kraus, A).choi, turn(qt.kraus_to_choi(ks).full())
    yield "superpauli_to_super", channel.pauli(m.pauli, A).super, turn(
        qt.superpauli_to_super(qt.to_superpauli(M)).full()
    )
    yield "lindblad_dissipator", channel.liouvillian(0, q.jump(A.a, 0.36)), turn(qt.lindblad_dissipator(L[0]).full())
    yield "liouvillian", channel.liouvillian(H, A.loss(0.36)), turn(qt.liouvillian(Hq, L).full())
    s = info.random(A, rank=2, seed=3)
    S = qt.Qobj(s.rho)
    yield "operator_to_vector", s.rho.ravel(), qt.operator_to_vector(S.trans()).full().ravel()
    yield "vector_to_operator", s.rho.ravel().reshape(2, 2), qt.vector_to_operator(qt.operator_to_vector(S))
    one, h, j = np.eye(2), H.matrix(), A.a.matrix()
    J = qt.sigmap()
    yield "spre", np.kron(h, one), turn(qt.spre(Hq).full())
    yield "spost", np.kron(one, h.T), turn(qt.spost(Hq).full())
    yield "sprepost", np.kron(h, j.T), turn(qt.sprepost(Hq, J).full())
    yield "scommutator", np.kron(h, one) - np.kron(one, h.T), turn(qt.scommutator(Hq).full())
    yield "santicommutator", np.kron(h, one) + np.kron(one, h.T), turn(qt.santicommutator(Hq).full())
    two = m * channel.kraus(B.h)
    rho = info.random(A, B, rank=3, seed=1)
    Rho = qt.Qobj(rho.rho, dims=[[2, 2]] * 2)
    yield "super_tensor", two * rho, qt.super_tensor(M, qt.to_super(qt.core.gates.snot()))(Rho)
    yield "average_gate_fidelity", channel.fidelity(m, A.x), qt.average_gate_fidelity(M, qt.sigmax())
    yield "process_fidelity", channel.process(m, A.x), qt.process_fidelity(M, qt.sigmax())
    yield "unitarity", channel.unitarity(m), qt.unitarity(M)
    flip = channel.kraus([0.9**0.5 * q.op(np.eye(2), A), 0.1**0.5 * A.z])
    yield "dnorm", channel.distance(flip, q.op(np.eye(2), A)), 0.2, 1e-5  # known: 2 p. QuTiP's needs a package more
    size = lambda f: np.mean([f(k) for k in range(300)])
    yield "rand_super_bcsz", size(lambda k: channel.unitarity(channel.random(A, seed=k))), size(
        lambda k: qt.unitarity(qt.rand_super_bcsz(2, seed=k))
    ), 0.02
    yield "rand_kraus_map rand_super", channel.random(A, rank=2, seed=1).super.reshape(2, 2, 2, 2).trace(), sum(
        k.dag() * k for k in qt.rand_kraus_map(2, seed=1)
    )
    lbl = [["i", "x", "y", "z"]]
    yield "qpt_plot qpt_plot_combined", data(plot.matrix(m.chi)), qt.qpt(M, ops).T.real.ravel()
    qt.qpt_plot(qt.qpt(M, ops), lbl), qt.qpt_plot_combined(qt.qpt(M, ops), lbl)
    U = q.propagator(A.x * B.z, 1, noise=A.loss(0.1))
    Uq = qt.propagator(qt.tensor(qt.sigmax(), qt.sigmaz()), 1, [0.1**0.5 * qt.tensor(qt.sigmap(), qt.qeye(2))])
    rep, theirs = U.super.reshape([2] * 8), qt.core.dimensions.to_tensor_rep(Uq)
    yield "to_tensor_rep", np.sort(abs(rep.ravel())), np.sort(abs(theirs.ravel())), 1e-4  # only the order differs
    yield "from_tensor_rep", rep.reshape(16, 16), turn(qt.core.dimensions.from_tensor_rep(theirs, Uq.dims).full()), 1e-4


@theme("`measure()`")
def measure():
    A = q.qubit()
    s, S = A.ry(0.7) * A.ket(0), np.cos(0.35) * qt.basis(2, 0) + np.sin(0.35) * qt.basis(2, 1)
    e, v = q.eig(A.x, states=True)
    e0, projectors, chance = qt.measurement.measurement_statistics_observable(S, qt.sigmax())
    yield "measurement_statistics measurement_statistics_observable", [info.fidelity(s, k) for k in v], chance
    ups = s.measure(A.x, shots=20000)
    yield "measure measure_observable", [ups[-1.0] / 20000, ups[1.0] / 20000], chance, 0.015
    got = [qt.measurement.measure(S, qt.sigmax()) for _ in range(40)]
    yield "measure measure_observable", (1 + A.x) * s, next(x for k, x in got if k > 0)
    hit = 0.8 * A.n
    chance = qt.measurement.measurement_statistics_povm(S, [0.8**0.5 * qt.num(2), (1 - 0.8 * qt.num(2)).sqrtm()])[1]
    yield "measurement_statistics_povm", [s.mean(hit), s.mean(1 - hit)], chance
    yield "measure_povm", s.measure(povm=[hit, 1 - hit], shots=20000)[0] / 20000, chance[0], 0.01
    t = np.linspace(0, 1, 11)
    H, Hq, L = 0.5 * A.x, 0.5 * qt.sigmax(), qt.sigmap()
    r = q.run(H, t, A.ket(1), detect=A.homodyne(1), track=A.z, shots=2000)
    quiet = {"progress_bar": False, "store_measurement": "start", "dt": 0.005}
    m = qt.ssesolve(Hq, qt.basis(2, 1), t, [L], e_ops=[qt.sigmaz()], ntraj=200, seeds=1, options=quiet)
    yield "ssesolve StochasticResult", r.mean(A.z), m.average_expect[0], 0.12
    yield "StochasticTrajResult", r.runs(A.z).std(0), m.std_expect[0], 0.12
    r = q.run(H, t, A.ket(1), detect=A.homodyne(1, eff=0.5), track=A.z, shots=2000)
    m = qt.smesolve(
        Hq,
        qt.basis(2, 1).proj(),
        t,
        [0.5**0.5 * L],
        [0.5**0.5 * L],
        e_ops=[qt.sigmaz()],
        ntraj=200,
        seeds=1,
        options=quiet,
    )
    yield "smesolve", r.runs(A.z).std(0), m.std_expect[0], 0.12
    rate, spread = optics.counts(H, A.loss(1), A.loss(1))
    yield "countstat_current", rate, qt.countstat_current(Hq, [L])[0]
    i, noise, skew = qt.countstat_current_noise(qt.liouvillian(Hq), [L])
    yield "countstat_current_noise", spread, noise[0, 0, 0]


@theme("`q.transmon`")
def transmon():
    T = q.transmon(EJ=20, EC=0.25, ng=0.3)
    H = 4 * 0.25 * (qt.charge(20) - 0.3) ** 2 - 10 * qt.tunneling(41)
    e, v = H.eigenstates(eigvals=3)
    yield "charge", [q.eig(T.H, 3)[2], abs(T.charge.matrix()[0, 1])], [
        e[2] - e[0],
        abs(qt.charge(20).matrix_element(v[0], v[1])),
    ]


@theme("direct sums")
def sums():
    a, b, d = np.array([[1, 2], [2, 0]]), np.diag([3.0, 4, 5]), q.qudit(5)
    o = q.op(np.block([[a, np.zeros((2, 3))], [np.zeros((3, 2)), b]]), d)
    O = qt.direct_sum([[qt.Qobj(a), None], [None, qt.Qobj(b)]])
    yield "direct_sum", o, O
    yield "direct_sum_sparse", o, qt.direct_sum_sparse({(0, 0): qt.Qobj(a), (1, 1): qt.Qobj(b)}, O.dims)
    yield "direct_component", o.matrix()[2:, 2:], qt.direct_component(O, 1, 1)
    m = o.matrix()
    m[:2, :2] = 2 * a
    yield "set_direct_component", q.op(m, d), qt.set_direct_component(O, qt.Qobj(2 * a), 0, 0)


@theme("qlay.optics")
def light():
    from qutip.solver import heom

    c = q.mode()
    n, t, ts = 12, np.linspace(0, 3, 13), np.linspace(0, 2, 5)
    a = qt.destroy(n)
    H, Hq, L = c.n + 0.3 * c.x, a.dag() * a + 0.3 * (a + a.dag()) / 2**0.5, [a]
    N, s0 = c.loss(1), qt.basis(n, 1)
    s = qt.steadystate(Hq, L)
    go = {"noise": N}
    yield "correlation_2op_1t", optics.corr(H, t, c.a.dag, right=c.a, **go), qt.correlation_2op_1t(
        Hq, s, t, L, a.dag(), a
    ), 1e-4
    two = optics.corr(H, t, c.a.dag, right=c.a, start=c.ket(1), wait=ts, noise=N)
    yield "correlation_2op_2t", two, qt.correlation_2op_2t(Hq, s0, ts, t, L, a.dag(), a, reverse=False), 1e-3
    three = optics.corr(H, t, c.n, left=c.a.dag, right=c.a, noise=N)
    yield "correlation_3op_1t", three, qt.correlation_3op_1t(Hq, s, t, L, a.dag(), a.dag() * a, a), 1e-4
    three = optics.corr(H, t, c.n, left=c.a.dag, right=c.a, start=c.ket(1), wait=ts, noise=N)
    solver = qt.MESolver(Hq, L)
    yield "correlation_3op_2t", three, qt.correlation_3op_2t(Hq, s0, ts, t, L, a.dag(), a.dag() * a, a), 1e-3
    yield "correlation_3op", three, qt.correlation_3op(solver, s0, ts, t, a.dag(), a.dag() * a, a), 1e-3
    g = qt.coherence_function_g1(Hq, s0, t, L, a)[0]
    yield "coherence_function_g1", optics.g1(H, t, c.a, N, start=c.ket(1)), g, 1e-3
    yield "coherence_function_g2", optics.g2(H, t, c.a, N, start=c.ket(1)), qt.coherence_function_g2(Hq, s0, t, L, a)[
        0
    ], 1e-3
    w = np.linspace(-1, 3, 9)
    heat = [1.2**0.5 * a, 0.2**0.5 * a.dag()]
    n = 30
    yield "spectrum", optics.spectrum(c.n, w, c.a, c.loss(1, thermal=0.2)), qt.spectrum(
        a.dag() * a, w, heat, a.dag(), a
    ), 1e-3
    ts = np.linspace(0, 40, 801)
    C = optics.corr(c.n, ts, c.a.dag, right=c.a, noise=c.loss(1, thermal=0.2))
    W, S = qt.spectrum_correlation_fft(ts, C)
    k = np.abs(W) < 3
    yield "spectrum_correlation_fft", 2 * np.trapezoid(np.exp(-1j * np.outer(W[k], ts)) * C, ts).real, S[k], 0.02
    A, ts = q.qubit(), np.linspace(0, 8, 81)
    pulse = lambda t, args=None: np.pi / 2 * np.exp(-((t - 1) ** 2) / 0.08) / (0.08 * np.pi) ** 0.5
    H = np.pi / 2 * q.gauss(1, 0.2) / (0.08 * np.pi) ** 0.5 * A.x
    Hq, L = [[qt.sigmax(), pulse]], [qt.sigmap()]
    f = optics.scatter(H, ts, A.ket(0), A.loss(1))
    p = qt.scattering_probability(qt.QobjEvo(Hq), qt.basis(2, 0), 1, L, ts, qt.basis(2, 0))
    yield "scattering_probability", np.trapezoid(abs(f) ** 2, ts), p, 0.02
    F = qt.temporal_scattered_state(qt.QobjEvo(Hq), qt.basis(2, 0), 1, L, ts, qt.basis(2, 0))
    yield "temporal_scattered_state", abs(f), abs(F.full().ravel()), 0.02
    ts = np.linspace(0, 3, 121)  # a drive that never stops: one photon out, wherever the qubit ends
    f = optics.scatter(A.x, ts, A.ket(0), A.loss(1), noise=[])
    yield "scattering_probability", np.trapezoid(f, ts), sum(
        qt.scattering_probability(qt.sigmax(), qt.basis(2, 0), 1, L, ts, qt.basis(2, k)) for k in (0, 1)
    ), 1e-3
    e, t = bath.drude(0.2, 1, T=0.5).fit(3), np.linspace(0, 4, 9)  # a bath that remembers
    C = optics.corr(0.5 * A.x, t, A.a.dag, right=A.a, noise=A.loss(1), env=e.on(A.n))
    k, v = e.terms
    D = heom.BosonicBath(qt.num(2), k.real, v.real, k.imag, v.real)
    solver = heom.HEOMSolver(qt.liouvillian(0.5 * qt.sigmax(), L), D, 5, options={"progress_bar": False})
    memory = solver.steady_state()[1]
    after = [(qt.sigmap() * memory.extract(k)).full().T for k in range(len(memory.labels))]
    yield "correlation_2op_1t", C, solver.run(np.array(after), t, e_ops=[qt.sigmam()]).expect[0], 1e-4
    yield "temporal_basis_vector", np.eye(5)[3], qt.temporal_basis_vector([[3]], 5).full().ravel()


@theme("gates on parts")
def gates():
    from qutip.core import gates as g

    A, B, C, d, th = q.qubit(), q.qubit(), q.qubit(), q.qudit(3), 0.7
    yield "rx ry rz", [A.rx(th), A.ry(th), A.rz(th)], [g.rx(th), g.ry(th), g.rz(th)]
    yield "snot", A.h, g.snot()
    yield "hadamard_transform", A.h * B.h, g.hadamard_transform(2)
    yield "s_gate t_gate", [A.s, A.t], [g.s_gate(), g.t_gate()]
    yield "sqrtnot", A.h * A.s * A.h, g.sqrtnot()
    yield "phasegate", A.p(th), g.phasegate(th)
    yield "globalphase", np.exp(1j * th) * A.h, g.globalphase(th) * g.snot()
    yield "qrot", A.rz(0.4) * A.rx(th) * A.rz(-0.4), g.qrot(th, 0.4)
    yield "cnot", q.cx(A, B), g.cnot()
    yield "cy_gate", q.cy(A, B), g.cy_gate()
    yield "cz_gate csign", q.cz(A, B), g.cz_gate()
    yield "csign", q.cz(A, B), g.csign()
    yield "cphase", q.cp(A, B, th), g.cphase(th)
    yield "cs_gate", q.cp(A, B, np.pi / 2), g.cs_gate()
    yield "ct_gate", q.cp(A, B, np.pi / 4), g.ct_gate()
    yield "swap", q.swap(A, B), qt.swap(2, 2)
    yield "swapalpha", q.swap(A, B, th), g.swapalpha(th)
    yield "sqrtswap", q.swap(A, B, 0.5), g.sqrtswap()
    yield "iswap", q.iswap(A, B), g.iswap()
    yield "sqrtiswap", q.iswap(A, B, 0.5), g.sqrtiswap()
    yield "berkeley", q.exp(1j * np.pi / 8 * (2 * A.x * B.x + A.y * B.y)), g.berkeley()
    yield "molmer_sorensen", q.exp(-0.5j * th * A.x * B.x), g.molmer_sorensen(th)
    yield "toffoli", q.ccx(A, B, C), g.toffoli()
    yield "fredkin", q.cswap(A, B, C), g.fredkin()
    yield "qft", q.qft(d), qt.qft(3)
    key = lambda rows: sorted(rows, key=lambda v: [(z.real, z.imag) for z in v])
    flat = lambda us: key(
        [tuple(np.round(u.ravel() / (k := u.ravel()[np.argmax(abs(u.ravel()) > 1e-6)]) * abs(k), 4) + 0) for u in us]
    )
    yield "qubit_clifford_group", flat(num(channel.cliffords(A))), flat(num(list(g.qubit_clifford_group()))), 2e-4


@theme("`q.run(dim=...)`")
def shared():
    a, b = q.modes(2, 3)
    dims = [4, 4]
    count, index, level = qt.enr_state_dictionaries(dims, 3)
    s = a.ket(1) * b.ket(2)
    yield "enr_nstates enr_state_dictionaries", [s.v.shape[0]], [count]
    yield "enr_fock", [s.mean(a.n), s.mean(b.n)], level[int(np.argmax(qt.enr_fock(dims, 3, [1, 2]).full()))]
    A, B = qt.enr_destroy(dims, 3)
    S = (qt.enr_fock(dims, 3, [1, 2]) + qt.enr_fock(dims, 3, [0, 3])).unit()
    s = s + a.ket(0) * b.ket(3)
    yield "enr_destroy", s.mean(a.a.dag * b.a), qt.expect(A.dag() * B, S)
    yield "enr_identity", s.mean(a.n + 1), qt.expect(A.dag() * A + qt.enr_identity(dims, 3), S)
    yield "enr_ptrace", s.part(a), qt.enr_ptrace(S.proj().to("CSR"), [0])
    one, two = qt.enr_fock([4], 3, [1]).proj(), qt.enr_fock([4], 3, [2]).proj()
    at = level[int(np.argmax(qt.enr_tensor(one, two, newexcitations=3).diag()))]
    yield "enr_tensor", [(a.ket(1) * b.ket(2)).mean(k.n) for k in (a, b)], at
    a, b = q.modes(2, 8)
    A, B = qt.enr_destroy([9, 9], 8)
    heat, Heat = a.thermal(0.05) * b.thermal(0.05), qt.enr_thermal_dm([9, 9], 8, 0.05)
    yield "enr_thermal_dm", [heat.mean(a.n), heat.var(a.n + b.n)], [
        qt.expect(A.dag() * A, Heat),
        qt.variance(A.dag() * A + B.dag() * B, Heat),
    ]


@theme("qlay.floquet")
def repeats():
    A = q.qubit()
    w = 2.0
    T, t = 2 * np.pi / w, np.linspace(0, 12, 25)
    H = 0.5 * A.z + 1.5 * q.cos(w * q.t) * A.x
    wave = lambda t: np.cos(w * t)
    Hq = qt.QobjEvo([0.5 * qt.sigmaz(), [1.5 * qt.sigmax(), wave]])
    m, F = floquet.modes(H, T), qt.FloquetBasis(Hq, T)
    yield "FloquetBasis", m.e, np.sort(F.e_quasi), 1e-5
    yield "FloquetBasis", [k.mean(A.z) for k in m.at(0.5)], [qt.expect(qt.sigmaz(), k) for k in F.mode(0.5)], 1e-4
    up, z = qt.basis(2, 0), [qt.sigmaz()]
    yield "fsesolve", floquet.run(H, t, T=T).mean(A.z), qt.fsesolve(Hq, up, t, T=T, e_ops=z).expect[0], 1e-3
    rate = lambda w: 0.05 * np.maximum(w, 0)

    class Cold:
        op, spectrum = A.x, staticmethod(lambda w: 2 * np.pi * rate(w))  # QuTiP leaves the 2 pi to the solver

    r = floquet.run(H, [0, 100, 101, 102], T=T, env=Cold())
    f = qt.fmmesolve(Hq, up, [0, 100, 101, 102], [qt.sigmax()], spectra_cb=[rate], T=T, e_ops=z)
    yield "fmmesolve", r.mean(A.z)[1:], f.expect[0][1:], 1e-3
    at = np.linspace(0, T, 9)
    f = qt.fmmesolve(Hq, up, [0, *(100 * T + at)], [qt.sigmax()], spectra_cb=[rate], T=T, e_ops=z)
    yield "fmmesolve", floquet.steady(H, T=T, t=at, env=Cold()).mean(A.z), f.expect[0][1:], 1e-4
    R, hop = qt.floquet_tensor(Hq, [qt.sigmax()], [rate], T=T).full(), m.rates(Cold())
    yield "floquet_tensor", [hop[0, 1], hop[1, 0]], [R[0, 3], R[3, 0]], 1e-4
    s = floquet.steady(0.5 * A.z + 0.4 * q.cos(w * q.t) * A.x, A.loss(0.2), T)
    S = qt.steadystate_floquet(0.5 * qt.sigmaz(), [0.2**0.5 * qt.sigmap()], 0.4 * qt.sigmax(), w, n_it=10)
    yield "steadystate_floquet", s.mean(A.z)[:-1].mean(), qt.expect(qt.sigmaz(), S), 1e-4
    X = [(1.5 * qt.sigmax(), w)]
    yield "dysolve", floquet.run(H, t, T=T).mean(A.z), qt.dysolve(0.5 * qt.sigmaz(), X, up, t, e_ops=z).expect[0], 1e-3
    yield "dysolve_propagator", q.propagator(H, 1.3), qt.dysolve_propagator(0.5 * qt.sigmaz(), X, 1.3), 1e-3
    yield "Dysolve", q.propagator(H, 1.3), qt.Dysolve(0.5 * qt.sigmaz(), X).propagator(1.3), 1e-3


@theme("qlay.spins")
def alike():
    from qutip import piqs as p

    N = 4
    S, A = spins.many(N), [q.qubit() for _ in range(N)]
    noise = {"emission": 0.3, "dephasing": 0.2, "pumping": 0.1, "collective_emission": 0.05}
    t = np.linspace(0, 2, 5)
    r = q.run(0.4 * S.jx, t, S.ket(2), S.loss(0.3) + S.dephase(0.1) + S.gain(0.1) + S.loss(0.05, shared=True), tol=1e-7)
    D = p.Dicke(N, hamiltonian=0.4 * p.jspin(N, "x"), **noise)
    R = qt.mesolve(D.liouvillian(), p.dicke(N, 2, 0), t, e_ops=[p.jspin(N, "z")])
    yield "Dicke jspin", -r.mean(S.jz), R.expect[0], 1e-4
    seen = q.run(0.4 * S.jx, t, S.ket(N), detect=S.count(0.3, shared=True), shots=2000)
    D2 = p.Dicke(N, hamiltonian=0.4 * p.jspin(N, "x"), collective_emission=0.3)
    flash = 0.3 * p.jspin(N, "+") * p.jspin(N, "-")
    R2 = qt.mesolve(D2.liouvillian(), p.excited(N), np.linspace(0, 2, 201), e_ops=[flash]).expect[0]
    yield "Dicke", seen.record[:, 0].sum(-1).mean(), np.trapezoid(R2, dx=0.01), 0.1
    js = sorted(set(S.j))
    yield "num_dicke_states", S.dim, p.num_dicke_states(N)
    yield "num_dicke_ladders", len(js), p.num_dicke_ladders(N)
    yield "num_tls", S.N, p.num_tls(S.dim)
    yield "j_min j_vals", [S.j.min(), *js], [p.j_min(N), *p.j_vals(N)]
    yield "state_degeneracy", S.copies[S.j == 1][0], p.state_degeneracy(N, 1)
    yield "energy_degeneracy", S.copies[S.m == 1].sum(), p.energy_degeneracy(N, 1)
    yield "m_degeneracy", (S.m == 1).sum(), p.m_degeneracy(N, 1)
    same = np.argwhere(S.j[:, None] == S.j)
    yield "jmm1_dictionary", sorted((S.j[a], S.m[a], S.m[b]) for a, b in same), sorted(p.jmm1_dictionary(N)[1])
    yield "get_blocks block_matrix", (S.j[:, None] == S.j).sum(), p.block_matrix(N).sum()
    z = lambda rho: qt.expect(p.jspin(N, "z"), rho)
    xx = p.jspin(N, "x") ** 2
    ours = lambda s: [-s.mean(S.jz), s.mean(S.jx * S.jx)]
    theirs = lambda rho: [z(rho), qt.expect(xx, rho)]
    yield "excited", ours(S.ket(N)), theirs(p.excited(N))
    yield "ground", ours(S.ket(0)), theirs(p.ground(N))
    yield "superradiant", ours(S.ket((N + 1) // 2)), theirs(p.superradiant(N))
    yield "dicke", ours(S.dicke(1, 1)), theirs(p.dicke(N, 1, -1))
    yield "ghz", ours(S.ket(0) + S.ket(N)), theirs(p.ghz(N))
    yield "css", ours(S.coherent(np.pi - 0.7, 0.4)), theirs(p.css(N, 0.7, 0.4, coordinates="polar"))
    yield "ap am", [S.a.matrix()[0, 1], S.a.dag.matrix()[1, 0]], [p.ap(2, 1), p.am(2, 2)]
    rho = r.last.rho
    last = qt.mesolve(D.liouvillian(), p.dicke(N, 2, 0), t).states[-1]
    yield "entropy_vn_dicke", spins.entropy(r.last, np.e), p.entropy_vn_dicke(last), 1e-4
    yield "purity_dicke", spins.purity(r.last), p.purity_dicke(last), 1e-4
    per = rho / S.copies
    top = lambda f: sum(S.copies[S.j == k][0] * f(np.linalg.eigvalsh(per[S.j == k][:, S.j == k])).sum() for k in js)
    yield "dicke_function_trace", top(lambda v: v**3), p.dicke_function_trace(lambda v: v**3, last), 1e-4
    block = lambda k: np.linalg.eigvalsh(rho[S.j == k][:, S.j == k])
    yield "dicke_blocks", np.concatenate([block(k) for k in js]), np.concatenate(
        [np.linalg.eigvalsh(b) for b in p.dicke_blocks(last)[::-1]]
    ), 1e-4
    yield "dicke_blocks_full", sum(S.copies[S.j == k][0] for k in js), len(p.dicke_blocks_full(last))
    order = np.lexsort((S.m, -S.j))  # the levels in the order of PIQS, whose m is ours turned over
    s = q.state(np.diag(0.5 * (S.m == 0) * (S.j > 0)), S)
    yield "dicke_basis", s.rho[order][:, order], p.dicke_basis(N, {(1, 0, 0): 0.5, (2, 0, 0): 0.5})
    hop = sum(abs(k.matrix()) ** 2 for k in S.loss(0.3) + S.gain(0.1) + S.dephase(0.1))[order][:, order]
    pim = p.Pim(N, emission=0.3, pumping=0.1, dephasing=0.2)
    yield "Pim", hop - np.diag(hop.sum(0)), pim.coefficient_matrix().toarray()
    row = {int(p.tau_column(f"tau{i}", 6, 1)) for i in range(1, 10)} & set(range(S.dim))
    yield "tau_column", sorted({6, *np.nonzero(hop[6])[0]}), sorted(row)
    yield "isdiagonal", float(np.allclose(rho, np.diag(np.diag(rho)))), float(p.isdiagonal(last.full()))
    two = A[:2]
    yield "spin_algebra", two[0].x / 2 * two[1].x / 2, p.spin_algebra(2, "x")[0] * p.spin_algebra(2, "x")[1]
    yield "identity_uncoupled", two[0].x * two[1].x + 1, 4 * p.spin_algebra(2, "x")[0] * p.spin_algebra(2, "x")[
        1
    ] + p.identity_uncoupled(2)
    r = q.run(0.4 * (two[0].x + two[1].x) / 2, t, two[0].ket(1) * two[1].ket(1), [k.loss(0.3) for k in two], tol=1e-7)
    L = p.collapse_uncoupled(2, emission=0.3)
    R = qt.mesolve(
        0.4 * p.jspin(2, "x", "uncoupled"), p.excited(2, "uncoupled"), t, L, e_ops=[p.jspin(2, "z", "uncoupled")]
    )
    yield "collapse_uncoupled", -r.mean(two[0].z + two[1].z) / 2, R.expect[0], 1e-4
    yield "clebsch", spins.clebsch(0.5, 1, 1.5, 0.5, 0, 0.5), qt.clebsch(0.5, 1, 1.5, 0.5, 0, 0.5)


@theme("qlay.bath")
def baths():
    from qutip.core import environment as env
    from qutip.solver import heom
    from qutip.solver.nonmarkov.transfertensor import ttmsolve

    A, f = q.qubit(), q.fermion()
    H, Hq = 0.5 * A.z + 0.3 * A.x, 0.5 * qt.sigmaz() + 0.3 * qt.sigmax()
    X, up, z, t = qt.sigmax(), qt.basis(2, 1), [qt.sigmaz()], np.linspace(0, 6, 7)
    w, s = np.array([-2, -0.5, 0.5, 1, 3]), np.array([0.2, 1, 3])

    def look(e, E, w=w):
        return [*e.density(w[w > 0]), *e.spectrum(w), *e.corr(s)], [
            *E.spectral_density(w[w > 0]),
            *E.power_spectrum(w),
            *E.correlation_function(s),
        ]

    e, E = bath.drude(0.1, 1, T=0.5), qt.DrudeLorentzEnvironment(T=0.5, lam=0.1, gamma=1, Nk=100)
    yield "DrudeLorentzEnvironment BosonicEnvironment", *look(e, E), 1e-3
    yield "UnderDampedEnvironment", *look(
        bath.under(0.1, 1, 0.2, T=0.5), qt.UnderDampedEnvironment(T=0.5, lam=0.2**0.5, gamma=0.2, w0=1)
    ), 1e-3
    yield "OhmicEnvironment", *look(bath.ohmic(0.1, 3, T=0.5), qt.OhmicEnvironment(T=0.5, alpha=0.1, wc=3, s=1)), 1e-3
    l, M = bath.lorentz(0.3, 0.2, 5, T=0.4, mu=0.5), qt.LorentzianEnvironment(
        T=0.4, mu=0.5, gamma=0.3, W=5, omega0=0.2, Nk=200
    )
    yield "LorentzianEnvironment FermionicEnvironment", [
        *l.density(w),
        *l.spectrum(w)[0],
        *l.spectrum(w)[1],
        *l.corr(s)[0],
        *l.corr(s)[1],
    ], [
        *M.spectral_density(w),
        *M.power_spectrum_plus(w),
        *M.power_spectrum_minus(w),
        *M.correlation_function_plus(s),
        *M.correlation_function_minus(s),
    ], 1e-3
    x, E2 = bath.exps([0.1, 0.02j], [1, 0.5]), qt.ExponentialBosonicEnvironment([0.1], [1], [0.02], [0.5])
    yield "ExponentialBosonicEnvironment", [*x.spectrum(w), *x.corr(s)], [
        *E2.power_spectrum(w),
        *E2.correlation_function(s),
    ]
    x, E2 = bath.exps([0.1], [1 + 0.2j], hole=([0.2], [1 - 0.2j])), qt.ExponentialFermionicEnvironment(
        [0.1], [1 + 0.2j], [0.2], [1 - 0.2j]
    )
    yield "ExponentialFermionicEnvironment", x.corr(s), [
        E2.correlation_function_plus(s),
        E2.correlation_function_minus(s),
    ]
    c, v = e.fit(3).terms
    fit = qt.ExponentialBosonicEnvironment(exponents=[qt.CFExponent("R", a, b) for a, b in zip(c, v)])
    yield "CFExponent", e.fit(3).corr(s), fit.correlation_function(s)

    run = lambda H, m: bath.run(H, t, A.ket(1), e.on(A.x), method=m).mean(A.z)
    a_ops = [(X, lambda w: np.real(E.power_spectrum(w)))]
    yield "brmesolve", run(0.5 * A.z, "redfield"), qt.brmesolve(
        0.5 * qt.sigmaz(), up, t, a_ops, sec_cutoff=-1, e_ops=z
    ).expect[0], 1e-3
    R = qt.bloch_redfield_tensor(Hq, a_ops, sec_cutoff=-1, fock_basis=True)
    yield "bloch_redfield_tensor", bath.table(H, e.on(A.x)).real, turn(
        R.full()
    ).real, 1e-3  # QuTiP leaves out the shift
    T = qt.brterm(Hq, *a_ops[0], sec_cutoff=-1, fock_basis=True)
    yield "brterm", (bath.table(H, e.on(A.x)) - channel.liouvillian(H)).real, turn(T.full()).real, 1e-3
    e2, E2 = bath.drude(0.02, 500, T=500), qt.DrudeLorentzEnvironment(
        T=500, lam=0.02, gamma=500
    )  # no shift to speak of
    cross = sum(
        qt.brcrossterm(Hq, a, b, lambda w: np.real(E2.power_spectrum(w)), sec_cutoff=-1, fock_basis=True)
        for a, b in [(X, qt.sigmay()), (qt.sigmay(), X)]
    )
    both = (
        bath.table(H, e2.on(A.x + A.y)) - bath.table(H, e2.on(A.x)) - bath.table(H, e2.on(A.y)) + channel.liouvillian(H)
    )
    yield "brcrossterm", both, turn(cross.full()), 1e-3
    exact = {"ULME_creation": "eigen", "eigen_pv_integral_limits": 500}
    yield "ulmesolve", run(H, "lindblad"), qt.ulmesolve(Hq, up, t, [(X, E)], e_ops=z, options=exact).expect[0], 1e-3
    Hu, cu = qt.UL_transform(Hq, [(X, E)], options=exact)
    L = sum(qt.lindblad_dissipator(k(0)) for k in cu)
    yield "UL_transform", channel.liouvillian(0, bath.jumps(H, e.on(A.x))), turn(L.full()), 1e-4
    yield "UL_transform", bath.shift(H, e.on(A.x)), (Hu(0) - Hq).full(), 1e-3
    D = heom.DrudeLorentzPadeBath(qt.sigmax(), 0.1, 1, 0.5, Nk=3)
    h = heom.heomsolve(Hq, D, 5, up.proj(), t, e_ops=z, options={"store_ados": True})
    ours = run(H, "heom")
    yield "heomsolve HEOMResult Bath BosonicBath BathExponent DrudeLorentzPadeBath", ours, h.expect[0], 1e-3
    k, v = e.fit(3).terms
    r = bath.run(H, t, A.ket(1), e.fit(3).on(A.x), keep=True, tol=1e-6)
    D = heom.BosonicBath(qt.sigmax(), k.real, v.real, k.imag, v.real)
    m = heom.heomsolve(Hq, D, 7, up.proj(), t, options={"store_ados": True, "atol": 1e-10}).ado_states[-1]
    yield "HierarchyADOs", [k for _, _, k in r.terms], [k.vk for k in m.exponents]
    parts = [(1, 0, 0), (0, 1, 0), (2, 0, 0), (1, 1, 0)]
    yield "HierarchyADOsState", [r.memory[k][-1] for k in parts], [m.extract(k) for k in parts], 1e-5
    D = heom.DrudeLorentzBath(qt.sigmax(), 0.1, 1, 0.5, Nk=3)
    rest, cut = D.terminator()
    yield "DrudeLorentzBath", ours, heom.heomsolve(qt.liouvillian(Hq) + cut, D, 5, up.proj(), t, e_ops=z).expect[
        0
    ], 3e-3
    yield "system_terminator", channel.liouvillian(0, q.jump(A.x, 2 * rest)), turn(qt.system_terminator(X, rest).full())
    U = heom.UnderDampedBath(qt.sigmax(), 0.2**0.5 * 0.7, 0.2, 1, 0.5, Nk=2)
    r = bath.run(H, t[:4], A.ket(1), bath.under(0.049, 1, 0.2, T=0.5).on(A.x))
    yield "UnderDampedBath", r.mean(A.z), heom.heomsolve(Hq, U, 6, up.proj(), t[:4], e_ops=z).expect[0], 5e-3
    left = bath.lorentz(0.3, 0.5, 5, T=0.4, mu=0.5).on(f.a)
    d = qt.fdestroy(1, 0)
    F = heom.LorentzianPadeBath(d, 0.3, 5, 0.5, 0.4, Nk=6)
    r = bath.run(0.2 * f.n, t, f.ket(0), left)
    yield "LorentzianPadeBath FermionicBath", r.mean(f.n), heom.heomsolve(
        0.2 * d.dag() * d, F, 2, qt.basis(2, 0).proj(), t, e_ops=[d.dag() * d]
    ).expect[0], 1e-3
    F = heom.LorentzianBath(d, 0.3, 5, 0.5, 0.4, Nk=40)
    yield "LorentzianBath", r.mean(f.n), heom.heomsolve(
        0.2 * d.dag() * d, F, 2, qt.basis(2, 0).proj(), t, e_ops=[d.dag() * d]
    ).expect[0], 3e-3
    ours = bath.run(0.5 * A.z, t, A.h * A.ket(0), noise=q.jump(A.z, 0.3 * q.sin(q.t))).mean(A.x)
    rates = [(qt.sigmaz(), lambda t: 0.3 * np.sin(t))]
    m = qt.nm_mcsolve(
        0.5 * qt.sigmaz(), (qt.basis(2, 0) + qt.basis(2, 1)).unit(), t, rates, e_ops=[X], ntraj=1000, seeds=1
    )
    yield "nm_mcsolve NmmcResult", ours, m.average_expect[0], 0.15

    s = np.linspace(0, 10, 101)
    C = 0.1 * np.exp(-s) + 0.05 * np.exp(-0.3 * s)
    c, v = bath.custom(t=s, corr=C).terms
    main = np.sort_complex(v[np.argsort(-abs(c))[:2]])
    root = lambda out: np.sort_complex(-np.log(np.array(out[1])[:, 1]) / 0.1)
    for name, out in [
        ("prony_methods", env.prony_methods("prony", C, 2)),
        ("espira1", env.espira1(C, 2)),
        ("espira2", env.espira2(C, 2)),
    ]:
        yield name, main, root(out), 1e-4
    k = np.linspace(-20, 20, 2001)
    S = 2 * 0.1 / (1 + k**2) + 2 * 0.05 * 0.3 / (0.3**2 + (k - 2) ** 2)
    a = env.aaa(S, k)
    c2 = bath.custom(k, spectrum=S).fit(6)
    yield "aaa", c2.spectrum(w), a["function"](w), 1e-3
    y = 0.7 * np.exp(-0.5 * s)
    g = control.fit(lambda s, a, b: a * np.exp(-b * s), s, y, guess=[1, 1])
    yield "iterated_fit", g.values, qt.iterated_fit(
        lambda s, a, b: a * np.exp(-b * s), 2, s, y, guess=[1, 1], lower=[0, 0], upper=[2, 2]
    )[1][0], 1e-4

    t = np.linspace(0, 10, 41)
    starts = [A.ket(0), A.ket(1), A.rx(np.pi / 2) * A.ket(0), A.ry(np.pi / 2) * A.ket(0)]
    short = [bath.run(H, t, k, e.on(A.x)) for k in starts]
    rho = np.array([[np.ravel(k.rho) for k in r.states] for r in short])  # (start, time, 4)
    maps = [qt.Qobj(turn(np.linalg.solve(rho[:, 0], rho[:, k]).T), dims=[[[2], [2]]] * 2) for k in range(41)]
    late = np.linspace(0, 20, 81)
    theirs = ttmsolve(maps, up, late, e_ops=z)
    yield "ttmsolve", bath.memory(short, 20)[1].mean(A.z), theirs.expect[0], 2e-3


@theme("methods of QuTiP's classes")
def methods():
    from qutip.solver import heom

    A, B, D, t, quiet = q.qubit(), q.qubit(), q.qudit(3), np.linspace(0, 8, 9), {"progress_bar": False}
    X, Z, up, L = qt.sigmax(), qt.sigmaz(), qt.basis(2, 1), 0.5**0.5 * qt.sigmap()
    r = q.run(0.4 * A.x, t, A.ket(1), [A.loss(0.5), A.dephase(0.2)], method="jump", shots=2000)
    m = qt.mcsolve(0.4 * X, up, t, [L, 0.4**0.5 * qt.num(2)], ntraj=500, seeds=1, options=quiet)
    ours, theirs = [k for run in r.clicks for k in run], np.concatenate(m.col_times)
    yield "col_times", [len(ours) / 2000, np.mean([k for k, _ in ours])], [len(theirs) / 500, theirs.mean()], 0.2
    yield "col_which", np.mean([k for _, k in ours]), np.concatenate(m.col_which).mean(), 0.05
    s = np.linspace(0, 1, 101)
    watch = dict(start=A.ket(1), detect=A.homodyne(1), track=A.z)
    rec = q.run(0.5 * A.x, s, shots=1, **watch).record
    solver = qt.SMESolver(0.5 * X, [qt.sigmap()], False, options={**quiet, "store_measurement": "start", "dt": 0.01})
    e = solver.run_from_experiment(up.proj(), s, rec[0], e_ops=[Z], measurement=True).expect[0]
    yield "run_from_experiment", q.run(0.5 * A.x, s, record=rec, **watch).runs(A.z)[0], e, 0.03
    args = {"z": qt.MESolver.ExpectFeedback(Z, default=1.0)}
    Hq = qt.QobjEvo([-0.5 * X, [Z, lambda t, z: -2 * z.real]], args=args)
    e = qt.mesolve(Hq, qt.basis(2, 0).proj(), t, [L], e_ops=[Z]).expect[0]
    yield "ExpectFeedback", q.run(-2 * q.mean(A.z) * A.z - 0.5 * A.x, t, A.ket(0), A.loss(0.5)).mean(A.z), e, 1e-4
    hop, at = np.eye(3, k=1) + np.eye(3, k=-1), [q.op(np.outer(k, k), D) for k in np.eye(3)]
    own = lambda t, s: qt.Qobj(hop + 2 * np.diag(abs(s.full().ravel()) ** 2))  # each level feels its own chance
    Hq = qt.QobjEvo(own, args={"s": qt.SESolver.StateFeedback(default=qt.basis(3, 0))})
    e = qt.sesolve(Hq, qt.basis(3, 0), t[:4], e_ops=[qt.num(3)]).expect[0]
    yield "StateFeedback", q.run(q.op(hop, D) + 2 * sum(q.mean(k) * k for k in at), t[:4]).mean(D.n), e, 1e-3
    args = {"clicks": qt.MCSolver.CollapseFeedback()}  # a drive that stops at the first click
    Hq = qt.QobjEvo([[0.6 * X, lambda t, clicks: float(not clicks)]], args=args)
    m = qt.mcsolve(Hq, up, t, [L], e_ops=[qt.num(2)], ntraj=1000, seeds=1, options=quiet)
    seen = A.count(0.5)
    H = 0.6 * (1 - B.n) * A.x + np.pi / 2 * seen.signal * B.x
    r = q.run(H, t, A.ket(1), detect=seen, shots=2000, track=A.n)
    yield "CollapseFeedback", r.mean(A.n), m.average_expect[0], 0.05
    H, D = 0.5 * Z + 0.3 * X, heom.DrudeLorentzPadeBath(X, 0.1, 1, 0.5, Nk=3)
    s = bath.steady(0.5 * A.z + 0.3 * A.x, bath.drude(0.1, 1, T=0.5).on(A.x))
    yield "steady_state", s, heom.HEOMSolver(H, D, 5, options=quiet).steady_state()[0], 1e-3


def page():
    """The tables of the page "Coming from QuTiP": its names, and each piece of qlay in their last column."""
    with open(PAGE, encoding="utf-8") as f:
        rows = [re.split(r"(?<!\\)\|", line)[1:-1] for line in f if line.startswith("|")]
    code = [k for row in rows[rows.index([" QuTiP ", " qlay "], 2) :] for k in re.findall("`([^`]+)`", row[-1])]
    return {k for row in rows for k in re.findall("`([^`]+)`", row[0])}, code


def words():
    """What the page says its letters are."""
    A, B, C, c, d, D = q.qubit(), q.qubit(), q.qubit(), q.mode(), q.mode(), q.qudit(4)
    f, S, G, t, psi = q.fermion(), q.spin(1.5), spins.many(4), np.linspace(0, 10, 51), A.ket(1)
    x, seen = np.linspace(-4, 4, 41), A.count(0.3)
    H, k, th, T, I, lam, w0 = 0.5 * A.z + 0.3 * A.x, 0.3, 0.7, np.pi, np.eye(4), 1, 1
    s, u, (a, b) = info.random(A, B, rank=2), info.random(A, B, rank=4), q.modes(2, 5)
    r = q.run(c.n + A.n + 0.2 * (c.a.dag * A.a + c.a * A.a.dag), [0, 1, 2], psi, A.loss(k))
    m, h, W = q.propagator(H, 1, noise=A.loss(k)), H.matrix(), 0.5 * A.z + 1.5 * q.cos(2 * q.t) * A.x
    e, lead = bath.drude(0.1, 1, T=0.5), bath.lorentz(0.3, 0, 5, T=0.4, mu=0.5)
    on, rho, at = e.on(A.x), G.thermal(0.5).rho, G.j == 1
    one, qubits = rho / G.copies, [q.qubit() for _ in range(4)]
    L, rec = channel.liouvillian(H, A.loss(k)), q.run(H, t, psi, detect=A.homodyne(k), shots=1).record
    short = [bath.run(H, t, v, on) for v in (A.ket(0), psi, A.rx(T / 2) * A.ket(0), A.ry(T / 2) * A.ket(0))]
    return {**globals(), **locals()}


def covered(all=False):
    """The names in each row of the coverage file, by the row's title. all: also those left out."""
    with open(COVER, encoding="utf-8") as f:
        text = f.read().split("## Not checked" if all else "## Left out")[0]
    rows = [line[4:].split("**: ") for line in text.splitlines() if line[:4] == "- **"]
    return {title: names.replace("`", "").split(", ") for title, names in rows}


class QutipTest(unittest.TestCase):
    def test_every_row_is_here(self):
        rows = covered()
        self.assertEqual(len(THEMES), len(rows))
        for title in THEMES:
            self.assertEqual(sum(k.startswith(title) for k in rows), 1, title)
        size = lambda rows: sum(len(v) for k, v in rows.items() if not k.startswith("methods"))
        n, every = size(rows), size(covered(all=True))
        with open(COVER, encoding="utf-8") as f:
            self.assertIn(
                f"({every} of them), and where it lives in qlay. {n} are covered and {every - n} are", f.read()
            )

    def test_page(self):
        names, code = page()
        self.assertEqual({k for row in covered(all=True).values() for k in row} - names, set())
        space, home = words(), os.getcwd()
        with tempfile.TemporaryDirectory() as d, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            os.chdir(d)
            try:
                for k in code:
                    if not re.fullmatch(
                        r"\w+=.*|\..*|.* = .*", k
                    ):  # a keyword, a piece of a result, or a name being given
                        with self.subTest(k):
                            eval(k, space)
                            plot.plt.close("all")
            finally:
                os.chdir(home)


def check(title, f):
    def test(self):
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):  # QuTiP prints how far it is
            warnings.simplefilter("ignore")
            rows = list(f())
        for names, ours, theirs, *tol in rows:
            with self.subTest(names):
                ours, theirs = num(ours), num(theirs)
                self.assertEqual(ours.shape, theirs.shape)
                np.testing.assert_allclose(ours, theirs, rtol=0, atol=tol[0] if tol else 1e-6)
        names = next(v for k, v in covered().items() if k.startswith(title))
        self.assertEqual(sorted({k for row in rows for k in row[0].split()}), sorted(names))

    return test


for title, f in THEMES.items():
    setattr(QutipTest, "test_" + f.__name__, check(title, f))

if __name__ == "__main__":
    unittest.main()
