"""qlay.control against exact answers, QuTiP and scipy."""

import contextlib
import io
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
import qutip as qt
from scipy.optimize import curve_fit, minimize

import qlay as q
from qlay import PhysicsError, control
from qlay.control import _loss, fit, pulse
from qlay.fn import Fn

PAGE = Path(__file__).parent.parent / "docs" / "guide" / "control.md"
X, Y, Z, ONE = qt.sigmax(), qt.sigmay(), qt.sigmaz(), qt.qeye(2)


def plain(values, u=1):
    """The pulse's heights as plain numbers, in u."""
    return np.array([v / u for v in values])


def qutip(H0, drives, w, dt, noise=()):
    """QuTiP's own evolution under flat pieces: a propagator, or a map when there is noise."""
    U = 1
    for c in w.T:
        H = H0 + sum(a * d for a, d in zip(c, drives))
        U = ((qt.liouvillian(H, list(noise)) if noise else -1j * H) * dt).expm() * U
    return U


class Pulses(unittest.TestCase):
    def test_slope(self):  # the exact gradient, against small differences
        rng = np.random.default_rng(0)
        m = rng.normal(size=(3, 6, 6, 2)).view(complex)[..., 0] * 0.1
        m = m + m.conj().swapaxes(1, 2)
        x0, out = (np.linalg.qr(rng.normal(size=(n, k, 2)).view(complex)[..., 0])[0] for n, k in ((6, 4), (3, 2)))
        top = np.array([0, 0, 1.0, 0, 0, 1])
        to = np.divmod(np.arange(6), 2)  # three levels of what the goal names, with two of the rest
        f = _loss(m[0], m[1:], x0.reshape(6, 2, 2), out, np.array([0.7, np.inf]), top, to)
        x, d = rng.normal(size=(2, 7)), 1e-5
        num = [(f(x + d * e)[0] - f(x - d * e)[0]) / (2 * d) for e in np.eye(14).reshape(14, 2, 7)]
        np.testing.assert_allclose(f(x)[1].ravel(), num, atol=1e-8)

    def test_x(self):
        A = q.qubit()
        p = pulse(0.3 * A.z, A.x, A.x, 2.5, most=1.5, steps=40)
        w = plain(p.values)
        self.assertLessEqual(abs(w).max(), 1.5)
        U = qutip(0.3 * Z, [X], w, 2.5 / 40)
        self.assertAlmostEqual(p.fidelity, qt.average_gate_fidelity(U, X), 5)
        self.assertGreater(p.fidelity, 0.999)
        r = q.run(p.H, [0, 2.5, 5], start=A.ket(0))  # the drive is off once the pulse is over
        self.assertGreater(r.mean(A.n)[1], 0.999)
        self.assertAlmostEqual(r.mean(A.n)[2], r.mean(A.n)[1], 4)
        again = pulse(0.3 * A.z, A.x, A.x, 2.5, most=1.5, steps=40)
        np.testing.assert_array_equal(w, plain(again.values))  # same cell, same answer
        with self.assertWarns(UserWarning):  # too short: as good as scipy does on the heights themselves
            p = pulse(0.3 * A.z, A.x, A.x, 2.0, most=1.5, steps=40)
        h, start, to = (
            0.3 * np.diag([1, -1]) / 20,
            np.eye(2, dtype=complex)[:, :, None],
            (np.arange(2), np.zeros(2, int)),
        )
        f = _loss(h, X.full()[None] / 20, start, X.full(), np.array([np.inf]), np.zeros(2), to)
        g = lambda u: [np.ravel(a) if np.ndim(a) else a for a in f(u.reshape(1, -1))]  # noqa: E731
        best = min(minimize(g, np.full(40, a), jac=True, bounds=[(-1.5, 1.5)] * 40).fun for a in (-0.5, 0.3, 1.0))
        self.assertAlmostEqual(1 - p.fidelity, best, 5)

    def test_unreachable(self):  # says how close it came, and that is the true best
        A, c = q.qubit(), q.mode()
        with self.assertWarnsRegex(UserWarning, "fidelity 0.8054, under the 0.999"):
            p = pulse(0, A.x, A.x, 1.0, most=1.0)  # turns by 2 at most: |tr|^2 / 4 = sin(1)^2
        self.assertAlmostEqual(p.fidelity, (2 * np.sin(1) ** 2 + 1) / 3, 5)
        with self.assertWarns(UserWarning):  # x pushes along p only: |<alpha=1|0>|^2
            p = pulse(0, c.x, c.coherent(1), 5.0, steps=20)
        self.assertAlmostEqual(p.fidelity, np.exp(-1), 5)
        with self.assertWarns(UserWarning):  # a push never makes level 2: at best |<2|alpha>|^2 = 2 exp(-2)
            p = pulse(0, [c.x, c.p], c.ket(2), 5.0, steps=20)
        self.assertAlmostEqual(p.fidelity, 2 * np.exp(-2), 4)
        mix = q.state([[0.9, 0], [0, 0.1]], A)
        with self.assertWarns(UserWarning):
            self.assertAlmostEqual(pulse(0, A.x, A.ket(1), 1.0, start=mix).fidelity, 0.9, 5)

    def test_cz(self):  # units, limits for each drive, and noise, against QuTiP's map
        A, B = q.qubit(), q.qubit()
        t, T1 = 1 * q.us, 20 * q.us
        p = pulse(
            0.5 * q.MHz * B.z * A.z,
            [A.x, B.y, A.y, B.x],
            q.cz(A, B),
            t,
            steps=50,
            most=[4 * q.MHz, 5 * q.MHz, 4 * q.MHz, 5 * q.MHz],
            noise=[A.loss(1 / T1), B.dephase(1 / T1)],
        )
        w, MHz = plain(p.values, q.MHz) * 2 * np.pi, 2 * np.pi  # in rad per us
        self.assertTrue((abs(w).max(1) <= np.array([4, 5, 4, 5]) * MHz).all())
        ops = [qt.tensor(X, ONE), qt.tensor(ONE, Y), qt.tensor(Y, ONE), qt.tensor(ONE, X)]
        cz = qt.Qobj(np.diag([1, 1, 1, -1]), dims=[[2, 2], [2, 2]])
        H0 = 0.5 * MHz * qt.tensor(Z, Z)
        low, n = qt.Qobj([[0, 1], [0, 0]]), qt.Qobj([[0, 0], [0, 1]])
        noise = [(1 / 20) ** 0.5 * qt.tensor(low, ONE), (2 / 20) ** 0.5 * qt.tensor(ONE, n)]
        self.assertAlmostEqual(p._clean, qt.average_gate_fidelity(qutip(H0, ops, w, 1 / 50), cz), 4)
        self.assertAlmostEqual(p.fidelity, qt.average_gate_fidelity(qutip(H0, ops, w, 1 / 50, noise), cz), 4)
        self.assertGreater(p._clean, 0.999)
        self.assertLess(p.fidelity, 0.97)
        U = q.propagator(p.H, t)
        self.assertLess(abs(abs(np.trace(U.matrix() @ q.cz(A, B).matrix())) / 4 - 1), 1e-3)
        self.assertIn("with noise", repr(p))

    def test_transmon(self):  # a fast pulse that ends with nothing in level 2, where a plain bell leaves some
        T = q.transmon(EJ=20 * q.GHz, EC=0.25 * q.GHz, dim=5)
        e, t = q.eig(T.H), 6 * q.ns
        H0, x, flip = T.H - (e[1] - e[0]) * T.n, T.a + T.a.dag, np.zeros((5, 5))
        flip[0, 1] = flip[1, 0] = 1  # the other levels are not asked about
        p = pulse(H0, [x, 1j * (T.a.dag - T.a)], q.op(flip, T), t, most=150 * q.MHz)
        self.assertGreater(p.fidelity, 0.999)
        self.assertLess(abs(plain(p.values, q.MHz)).max(), 150 + 1e-9)
        leak = lambda H: 1 - np.diag(q.run(H, t, start=T.ket(0)).last.rho)[:2].real.sum()  # noqa: E731
        bell = q.gauss(3 * q.ns, 1 * q.ns) * (np.pi / 2 / (2 * np.pi) ** 0.5 / q.ns)
        self.assertLess(leak(p.H), 1e-3)
        self.assertGreater(leak(H0 + bell * x), 0.01)

    def test_cavity(self):  # a state of a mode, made through a qubit; the mode finds its own size
        A, c = q.qubit(), q.mode()
        H0, goal = c.a.dag * A.a + c.a * A.a.dag, c.ket(0) + c.ket(3)
        p = pulse(H0, [A.x, A.y], goal, 10.0)
        a, s = qt.tensor(ONE, qt.destroy(30)), qt.tensor(qt.Qobj([[0, 1], [0, 0]]), qt.qeye(30))
        drives = [qt.tensor(X, qt.qeye(30)), qt.tensor(Y, qt.qeye(30))]
        psi = qutip(a.dag() * s + a * s.dag(), drives, plain(p.values), 0.1) * qt.tensor(
            qt.basis(2, 0), qt.basis(30, 0)
        )
        want = (qt.basis(30, 0) + qt.basis(30, 3)).unit()
        self.assertAlmostEqual(p.fidelity, qt.expect(qt.ket2dm(want), psi.ptrace(1)), 4)
        self.assertGreater(p.fidelity, 0.999)
        got = q.run(p.H, 10.0, start=A.ket(0) * c.ket(0)).last.part(c)
        self.assertAlmostEqual(abs(np.vdot(goal.v, got.v[:4, :1])) ** 2, p.fidelity, 3)
        gate = pulse(H0, [A.x, A.y], q.op([[0, 1], [1, 0]], c), 12.0)  # a gate on two levels of the mode
        for a, b in ((0, 1), (1, 0)):
            r = q.run(gate.H, 12.0, start=A.ket(0) * c.ket(a))
            self.assertGreater((abs(r.last.part(c).v[b]) ** 2).sum(), 0.995)
        far = pulse(  # photons turn the qubit by 3/4 of a round: with few of them, the best is to do nothing
            0.5 * c.n * A.z, [c.x, c.p], A.ket(0) - 1j * A.ket(1), 1.0, start=A.h * A.ket(0), steps=30
        )
        self.assertGreater(far.fidelity, 0.999)
        small = q.mode(dim=6)  # a size you set holds for the whole pulse, or it is refused
        with self.assertRaisesRegex(PhysicsError, "small had 6 levels.*Leave dim out, or set more.$"):
            pulse(0.5 * small.n * A.z, [small.x, small.p, A.x, A.y], small.ket(1), 10.0, most=1, steps=30)
        with self.assertRaisesRegex(PhysicsError, "top of the 6 levels of small"):
            pulse(small.n, small.x, small.ket(5), 1.0)

    def test_shared(self):  # modes that share their photons: what the goal does not name may end anywhere
        A, (a, b), (c, d, e) = q.qubit(), q.modes(2, 3), q.modes(3, 2)
        hop = lambda a, b: a.a.dag * b.a + b.a.dag * a.a  # noqa: E731
        one = a.ket(1) * b.ket(0)
        p = pulse(0 * a.n, [hop(a, b)], a.ket(0), 3, start=one)
        self.assertGreater(p.fidelity, 0.999)
        self.assertGreater(q.run(p.H, 3, start=one).mean(b.n)[-1], 0.999)
        short, (f, g) = np.sin(0.5) ** 2, (q.mode(), q.mode())
        for goal, start, drive, best in (  # too short, or out of reach: the exact best
            (a.ket(0), one, hop(a, b), short),
            (b.ket(1), one, hop(a, b), short),
            (a.ket(0) * b.ket(1), one, hop(a, b), short),
            (q.run(0 * a.n, 1, start=b.ket(1)).last.part(b), one, hop(a, b), short),
            (f.ket(0), f.ket(1) * g.ket(0), hop(f, g), short),
            (c.ket(0), c.ket(1), hop(c, d) + hop(c, e), np.sin(0.5 * 2**0.5) ** 2),
            (a.ket(2), a.ket(1) * b.ket(1), hop(a, b), np.sin(1) ** 2 / 2),  # two photons leave together
            (A.ket(1) * a.ket(0), A.ket(0) * b.ket(1), A.x, np.sin(0.5) ** 2),
        ):
            with self.subTest(goal=goal), self.assertWarns(UserWarning) as w:
                self.assertAlmostEqual(pulse(0, drive, goal, 0.5, start=start, most=1).fidelity, best, 5)
            self.assertNotIn("q.modes", str(w.warning))  # no photon is added, so a larger most is no help
        p = pulse(0 * a.n, hop(a, b), b.ket(3), 3, start=a.ket(3))  # all the photons there may be
        self.assertGreater(p.fidelity, 0.999)

    def test_shared_top(self):  # every level that holds most photons is the top, not only the last one
        A = q.qubit()
        for most in (4, 6):
            a, b = q.modes(2, most)
            H0 = a.a.dag * A.a + a.a * A.a.dag + 0.2 * b.n
            p = pulse(H0, [A.x, A.y], a.ket(1), 8.0, steps=40)
            got = q.run(p.H, 8.0, start=A.ket(0) * a.ket(0) * b.ket(0)).last.part(a).rho[1, 1].real
            self.assertGreater(p.fidelity, 0.999)
            self.assertAlmostEqual(got, p.fidelity, 3)
        flip = np.zeros((7, 7))
        flip[0, 1] = flip[1, 0] = 1
        p = pulse(H0, [A.x, A.y], q.op(flip, a), 12.0, start=b.ket(1))  # a gate on one, beside a photon in the other
        self.assertGreater(p.fidelity, 0.999)
        for i in (0, 1):
            r = q.run(p.H, 12.0, start=A.ket(0) * a.ket(i) * b.ket(1)).last
            self.assertGreater(r.part(a).rho[1 - i, 1 - i].real, 0.995)
            self.assertGreater(r.part(b).rho[1, 1].real, 0.9999)
        with self.assertRaisesRegex(PhysicsError, "start is only for parts the goal does not name"):
            pulse(H0, A.x, q.op(flip, a), 1.0, start=a.ket(1))
        a, b = q.modes(2, 3)
        with self.assertRaisesRegex(PhysicsError, "top of the 3 photons of a, b.*above. Give q.modes a larger most.$"):
            pulse(0 * a.n, a.x, a.ket(3), 1.0)
        with self.assertRaisesRegex(PhysicsError, "too few photons.*Give q.modes a larger most.$"):
            pulse(0.3 * a.n, [a.x, a.p], a.ket(0) + 0.3 * a.ket(1), 2.0, steps=40)
        with self.assertWarnsRegex(UserWarning, "more steps, a larger most in q.modes or other drives"):
            pulse(0 * a.n, a.x, a.ket(1), 0.01, most=1)

    def test_parts(self):  # fermions, spins, and parts the goal does not name
        f, g, e = q.fermion(), q.fermion(), q.fermion()
        hop = f.a.dag * e.a + e.a.dag * f.a  # passes g, with its sign
        half = q.exp(-0.25j * np.pi * hop)
        p = pulse(0.3 * g.n, [hop, f.n, e.n], half, 4.0, start=g.ket(1))
        for s in (f.ket(1) * e.ket(0), f.ket(1) * e.ket(1), (f.ket(0) + f.ket(1)) * e.ket(0)):
            a, b = q.run(p.H, 4.0, start=g.ket(1) * s).last, half * (g.ket(1) * s)
            a, b = a.part(f, e).rho, b.part(f, e).rho
            self.assertGreater(np.trace(a @ b).real, 0.998)
        swap = pulse(0.3 * f.n, [f.a.dag * g.a + g.a.dag * f.a, f.n], g.ket(1), 4.0, start=f.ket(1))
        self.assertGreater(swap.fidelity, 0.999)
        S = q.spin(1)
        p = pulse(0.4 * S.jz**2, [S.jx, S.jy], S.ket(1), 6.0)
        self.assertGreater(q.run(p.H, 6.0, start=S.ket(0)).last.rho[1, 1].real, 0.999)
        A, B = q.qubit(), q.qubit()  # an X on A whatever B is
        p = pulse(A.x * B.x, [A.y, A.z], A.x, 4.0, start=q.state(np.eye(2) / 2, B))
        for b in (B.ket(0), B.h * B.ket(1)):
            self.assertGreater(q.run(p.H, 4.0, start=A.ket(0) * b).mean(A.n)[-1], 0.995)

    def test_plot(self):
        A = q.qubit()
        p = pulse(0, [A.x, A.y], A.h, 50 * q.ns, steps=10)
        ax = p.plot().axes[0]
        self.assertEqual((ax.get_xlabel(), ax.get_ylabel()[:7]), ("t (ns)", "drive ("))
        self.assertEqual([s.get_label() for s in ax.patches], ["A.x", "A.y"])
        self.assertRegex(repr(p), "^Pulse: 2 drives, 10 steps over 50 ns, fidelity 0.999")
        odd = pulse(0, [A.x, q.MHz * A.y], A.h, 1 * q.us, steps=10)  # drives of two kinds: a rate, and a plain number
        self.assertEqual(odd.plot().axes[0].get_ylabel(), "drive")

    def test_refused(self):
        A, B, c = q.qubit(), q.qubit(), q.mode()
        for word, args, kw in (
            ("drives is an operator", (0, [], A.x, 1.0), {}),
            ("one time above 0", (0, A.x, A.x, -1.0), {}),
            ("one time above 0", (0, A.x, A.x, [1, 2]), {}),
            ("steps is a whole number", (0, A.x, A.x, 1.0), {"steps": 0}),
            ("no lists", (A.z * [1, 2], A.x, A.x, 1.0), {}),
            ("stay fixed", (q.cos(q.t) * A.z, A.x, A.x, 1.0), {}),
            ("no partner", (0, A.a, A.x, 1.0), {}),
            ("unit", (q.MHz * A.z, A.x, A.x, 1.0), {}),
            ("as 50.q.MHz", (q.MHz * A.z, A.x, A.x, 1 * q.us), {"most": 2}),
            ("above 0", (0, A.x, A.x, 1.0), {"most": -1}),
            ("one for each of the 1", (0, A.x, A.x, 1.0), {"most": [1, 2]}),
            ("every start", (0, A.x, A.x, 1.0), {"start": A.ket(1)}),
            ("start is one state", (0, A.x, A.ket(1), 1.0), {"start": A.rx([1, 2]) * A.ket(0)}),
            ("not a gate", (0, A.x, A.a, 1.0), {}),
            ("not a gate", (0, A.x, A.n + A.x, 1.0), {}),
            ("small matrix", (0, c.x, c.D(1), 1.0), {}),
            ("one gate", (0, A.x, q.MHz * A.x, 1.0), {}),
            ("goal is a gate, as", (0, A.x, "x", 1.0), {}),
            ("one pure state", (0, A.x, q.state(np.eye(2) / 2, A), 1.0), {}),
            ("isn't in H", (0, A.x, B.x, 1.0), {}),
            ("does nothing", (0, [A.x, A.x**2], A.x, 1.0), {}),
            ("too many", (0, A.x, A.x, 1.0), {"steps": 10**7}),
        ):
            with self.subTest(word=word), self.assertRaisesRegex(PhysicsError, word):
                pulse(*args, **kw)


class Fits(unittest.TestCase):
    def test_t1(self):  # over many seeds the error bar holds the truth as often as it should: 68 in 100
        A = q.qubit()
        t = np.linspace(0, 60, 30)
        model = lambda t, T1: q.run(0, t, start=A.ket(1), noise=A.loss(1 / T1)).mean(A.n)  # noqa: E731
        off = []
        for seed in range(30):
            y = np.exp(-t / 20) + np.random.default_rng(seed).normal(size=30) * 0.05
            f = fit(model, t * q.us, y, 30 * q.us)
            off.append((f.values[0] - 20 * q.us) / f.errors[0])
        self.assertGreater(np.mean(np.abs(off) < 1), 0.5)
        self.assertTrue(0.7 < np.std(off) < 1.3, np.std(off))
        self.assertRegex(repr(f), "^Fit: T1 = .* ± .* us$")

    def test_rabi(self):
        A = q.qubit()
        t = np.linspace(0, 2, 50) * q.us
        model = lambda t, w, T2: q.run(w * A.x / 2, t, noise=A.dephase(1 / T2)).mean(A.n)  # noqa: E731
        y, off = model(t, 2 * q.MHz, 1.5 * q.us), []
        for seed in range(12):
            noisy = y + np.random.default_rng(seed).normal(size=50) * 0.05
            f = fit(model, t, noisy, [1.8 * q.MHz, 1 * q.us])
            off.append([(f.values[0] - 2 * q.MHz) / f.errors[0], (f.values[1] - 1.5 * q.us) / f.errors[1]])
        self.assertGreater(np.mean(np.abs(off) < 1), 0.5)
        self.assertLess(np.abs(off).max(), 4)
        with self.assertWarnsRegex(UserWarning, "T2 ended at a limit"):
            f = fit(model, t, noisy, [1.8 * q.MHz, 1 * q.us], high=[None, 1.2 * q.us])
        self.assertEqual(f.values[1], 1.2 * q.us)
        self.assertIn("at its limit", repr(f))

    def test_scipy(self):
        m = lambda x, a, b, w: a * np.exp(-x / b) * np.cos(w * x)  # noqa: E731
        x = np.linspace(0, 10, 60)
        y = m(x, 2, 4, 3) + np.random.default_rng(0).normal(size=60) * 0.1
        p, cov = curve_fit(m, x, y, [1, 3, 2.8])
        f = fit(m, x, y, [1, 3, 2.8])
        np.testing.assert_allclose(f.values, p, rtol=1e-5)
        np.testing.assert_allclose(f.errors, np.sqrt(np.diag(cov)), rtol=1e-2)
        lo, hi = [0, 0, 0], [1.5, np.inf, 10]  # with a limit in the way
        p, _ = curve_fit(m, x, y, [1, 3, 2.8], bounds=(lo, hi))
        with self.assertWarnsRegex(UserWarning, "a ended at a limit"):
            f = fit(m, x, y, [1, 3, 2.8], low=lo, high=hi)
        np.testing.assert_allclose(f.values, p, rtol=1e-3)

    def test_lists(self):  # one q.sweep where the model takes lists, one value at a time where it does not
        A, calls = q.qubit(), []

        def model(t, T1, up):
            calls.append(isinstance(T1, Fn))
            start = q.state([[0.1, 0], [0, 0.9]], A)
            return q.run(0, t, start=start, noise=A.loss(1 / T1) + A.gain(up)).mean(A.n)

        t = np.linspace(0, 10, 20)
        f = fit(model, t, model(t, 3.0, 0.05), [2.0, 0.1])
        np.testing.assert_allclose(f.values, [3, 0.05], rtol=1e-3)
        self.assertGreater(sum(calls), 2)
        wrong = lambda x, a: np.ones((2, 1)) * x if isinstance(a, Fn) else a * x**2  # noqa: E731
        self.assertAlmostEqual(fit(wrong, t, 3 * t**2, 1.0).values[0], 3, 6)

    def test_kinds(self):  # complex data, a guess of 0, and a y with a unit
        c, A, rng = q.mode(), q.qubit(), np.random.default_rng(0)
        ring = lambda t, d, k: q.run(d * c.n + 0.3 * c.x, t, noise=c.loss(k)).mean(c.a)  # noqa: E731
        t = np.linspace(0, 10, 25)
        f = fit(ring, t, ring(t, 1.2, 0.4) + 0.005 * rng.normal(size=(25, 2)).view(complex)[:, 0], [1.0, 0.3])
        for v, e, true in zip(f.values, f.errors, (1.2, 0.4)):
            self.assertLess(abs(v - true), 4 * e)
        tilt = lambda t, d: q.run(q.MHz * A.x / 2 + d * A.z / 2, t).mean(A.n)  # noqa: E731  even in d
        t = np.linspace(0, 2, 40) * q.us
        f = fit(tilt, t, tilt(t, 0.4 * q.MHz), 0 * q.MHz)
        self.assertAlmostEqual(abs(f.values[0] / q.MHz), 0.4, 3)
        line = lambda x, a, b: a * x + b  # noqa: E731
        x = np.linspace(0, 1, 9)
        f = fit(line, x, (3 * x + 1) * q.GHz, [1 * q.GHz, 2 * q.GHz])
        np.testing.assert_allclose([v / q.GHz for v in f.values], [3, 1], rtol=1e-6)
        want = fit(line, np.arange(5), [1, 3, 5, 7, 9.1], [1, 0]).values
        for x in ([0, 1, 2, 3, 4], (0, 1, 2, 3, 4), range(5)):  # a list is as good as an array
            self.assertEqual(fit(line, x, [1, 3, 5, 7, 9.1], [1, 0]).values, want)
        f = fit(lambda t, w: np.cos(w * t), [k * q.us for k in range(4)], np.cos([0, 1, 2, 3]), 0.9 / q.us)
        self.assertAlmostEqual(f.values[0] * q.us, 1, 6)
        level = lambda n, w: [w * c.ket(k).mean(c.n) for k in n]  # noqa: E731  whole numbers stay whole
        self.assertAlmostEqual(fit(level, [0, 1, 2], [0, 2, 4.0], 1.0).values[0], 2, 6)

    def test_warned(self):
        x = np.linspace(0, 10, 50)
        y = 3 * x + np.random.default_rng(0).normal(size=50) * 0.1
        with self.assertWarnsRegex(UserWarning, "do not fix a and b"):
            f = fit(lambda x, a, b: a * b * x, x, y, [1, 1])
        self.assertTrue(np.isinf(f.errors).all())
        with self.assertWarnsRegex(UserWarning, "not random"):
            fit(lambda x, a: a * x**2, x, y, 1.0)

    def test_refused(self):
        x, line = np.linspace(0, 1, 9), lambda x, a, b: a * x + b
        A = q.qubit()
        fall = lambda t, k: q.run(0, t, start=A.ket(1), noise=A.loss(k)).mean(A.n)  # noqa: E731
        for word, args, kw in (
            ("model is a function", (3, x, x, 1.0), {}),
            ("finite numbers", (line, x, x * np.nan, [1, 1]), {}),
            ("guess is a number", (line, x, x, []), {}),
            ("guess is a number", (line, x, x, "ab"), {}),
            ("takes after x. You gave 1: missing a required argument: 'b'", (line, x, x, [1]), {}),
            ("takes after x. You gave 3: too many", (line, x, x, [1, 1, 1]), {}),
            ("more than 2 points", (line, x[:2], x[:2], [1, 1]), {}),
            ("between low and high", (line, x, x, [1, 1]), {"low": [2, 0]}),
            ("low is one limit", (line, x, x, [1, 1]), {"low": [0, 0, 0]}),
            ("same unit as guess", (line, x, x, [1, 1]), {"low": -1 * q.us}),
            ("one number for each y", (lambda x, a: a, x, x, 1.0), {}),
            ("model and y need the same unit", (lambda x, a: a * x * q.MHz, x, x, 1.0), {}),
            ("real part", (lambda x, a: 1j * a * x, x, x, 1.0), {}),
            ("how big", (lambda x, a: a * x, x, x, 0 * q.mK), {}),
            ("Set low and high", (fall, x, np.ones(9), 0.0), {}),
            ("not finite at the guess", (lambda x, a: a * x * np.inf, x[1:], x[1:], 1.0), {}),
        ):
            with self.subTest(word=word), self.assertRaisesRegex(PhysicsError, word):
                fit(*args, **kw)


class Page(unittest.TestCase):
    def test_examples(self):
        text = PAGE.read_text()
        for n in control.__all__:
            self.assertRegex(text, rf"`{n}\b")
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for code in re.findall(r"```python run\n(.*?)```", text, re.S):
            with contextlib.chdir(folder.name), contextlib.redirect_stdout(io.StringIO()) as out:
                exec(code, {})
            want = code.split("# prints\n")[1]
            self.assertEqual(out.getvalue().strip(), re.sub("^# ?", "", want, flags=re.M).strip())


if __name__ == "__main__":
    unittest.main()
