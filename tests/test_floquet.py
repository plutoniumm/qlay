"""qlay.floquet against QuTiP, exact answers and q.run."""

import contextlib
import io
import re
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import qutip as qt

import qlay as q
from qlay import bath, floquet

PAGE = Path(__file__).parent.parent / "docs" / "guide" / "floquet.md"
OPT = dict(atol=1e-10, rtol=1e-10, nsteps=10**6, progress_bar="")
W, T = 2.0, np.pi
A, B = q.qubit(), q.qubit()
H = 0.5 * A.z + 1.5 * q.cos(W * q.t) * A.x  # driven three times as hard as it splits
QH = qt.QobjEvo([0.5 * qt.sigmaz(), [1.5 * qt.sigmax(), lambda t: np.cos(W * t)]])
PSI = A.ket(0) + 1j * A.ket(1)


class Env:
    """What floquet needs of a coupling from qlay.bath: the operator, and the spectrum of what the bath does to it."""

    def __init__(self, op, spectrum):
        self.op, self.spectrum = op, spectrum


def kerr(c, w=1.0):
    return 0.8 * c.n + 0.15 * c.n * (c.n - 1) + 0.3 * q.cos(w * q.t) * (c.a + c.a.dag)


def qkerr(d, w=1.0):
    a = qt.destroy(d)
    H0 = 0.8 * a.dag() * a + 0.15 * a.dag() * a.dag() * a * a
    return qt.QobjEvo([H0, [0.3 * (a + a.dag()), lambda t: np.cos(w * t)]])


class Case(unittest.TestCase):
    def near(self, a, b, tol=1e-4):
        self.assertLess(np.max(np.abs(np.asarray(a) - np.asarray(b))), tol)

    def same(self, r, s, *ops, tol=1e-4):
        for o in ops:
            self.near(r.mean(o), s.mean(o), tol)


class Modes(Case):
    def test_qutip(self):
        d = q.mode(dim=10)
        for m, Hq, t in ((floquet.modes(H, T), QH, T), (floquet.modes(kerr(d), 2 * np.pi), qkerr(10), 2 * np.pi)):
            b = qt.FloquetBasis(Hq, t, options=OPT)
            self.near(m.e, b.e_quasi, 1e-7)
            for s in (0, 0.7, 9.1):
                for x, y in zip(m.at(s), b.mode(s)):
                    self.near(abs(x.v[:, 0].conj() @ y.full()[:, 0]), 1, 1e-6)

    def test_slow_drive(self):  # the state follows H, so e is the mean energy over a round
        e = np.hypot(0.5, 0.8 * np.cos(np.arange(4000) * np.pi / 2000)).mean()
        m = floquet.modes(0.5 * A.z + 0.8 * q.cos(0.001 * q.t) * A.x, 2000 * np.pi)
        self.near(m.e[1], abs(e - 0.001 * round(e / 0.001)), 1e-6)

    def test_at_solves_the_equation(self):
        m = floquet.modes(H, T)
        for i, e in enumerate(m.e):  # from mode to mode, up to the phase e t
            r = q.run(H, [0.3, 5.0], m.at(0.3)[i], tol=1e-8)
            self.near(r.last.v[:, 0], np.exp(-1j * e * 4.7) * m.at(5.0)[i].v[:, 0], 1e-6)

    def test_equal_and_nearly_equal_energies(self):
        two = H + 0.5 * B.z + 1.5 * q.cos(W * q.t) * B.x
        for g in (0, 1e-12, 1e-9, 1e-4):
            m = floquet.modes(two + g * A.x * B.x, T)
            v = np.hstack([s.v for s in m.at(0.4)])
            self.near(v.conj().T @ v, np.eye(4), 1e-9)
            for i, s in enumerate(m.at(0)):
                got = q.run(two + g * A.x * B.x, [0, T], s, tol=1e-9).last.v[:, 0]
                self.near(got, np.exp(-1j * m.e[i] * T) * s.v[:, 0], 1e-7)
        e = floquet.modes(two, T).e
        one = floquet.modes(H, T).e
        self.near(e, [2 * one[0], 0, 0, 2 * one[1]], 1e-8)

    def test_energies_at_the_edge(self):  # + and - pi/T are the same energy
        m = floquet.modes(1.0 * A.z + 0 * q.cos(W * q.t) * A.x, T)
        self.near(abs(m.e), [1, 1], 1e-9)
        self.near(abs(np.hstack([s.v for s in m.at(0)])) ** 2 @ [1, 1], [1, 1], 1e-9)

    def test_sweep_and_units(self):
        k = q.sweep([0.2, 1.0, 1.5])
        m = floquet.modes(0.5 * A.z + k * q.cos(W * q.t) * A.x, T)
        self.assertEqual(m.e.shape, (3, 2))
        self.near(m.e[2], floquet.modes(H, T).e, 1e-9)
        self.near(m.at(1)[2][0].v, floquet.modes(H, T).at(1)[0].v, 1e-8)
        u = 5 * q.GHz
        m = floquet.modes(u * A.n + 50 * q.MHz * q.cos(u * q.t) * A.x, 2 * np.pi / u)
        self.near(m.e / q.MHz, [-25, 25], 0.1)
        self.assertEqual(len(m.at(0.05 * q.ns)), 2)
        self.assertIn("0.2 ns", repr(m))


class Run(Case):
    def test_rabi(self):  # the exact answer, after a million periods
        w0, w, g = 1.0, 1.1, 0.3
        R = np.hypot(g, w0 - w)
        Hr = w0 * A.n + g / 2 * (q.exp(-1j * w * q.t) * A.a.dag + q.exp(1j * w * q.t) * A.a)
        t = np.array([0, 7.7, 1e3, 1e5 + 0.4, 2 * np.pi / w * 1e6])
        r = floquet.run(Hr, t, None, 2 * np.pi / w)
        self.near(r.mean(A.n), (g / R * np.sin(R * t / 2)) ** 2)

    def test_qutip(self):
        ts = np.linspace(0, 200, 301)
        x = [qt.sigmax(), qt.sigmaz()]
        f = qt.fsesolve(QH, (qt.basis(2, 0) + 1j * qt.basis(2, 1)).unit(), ts, T, e_ops=x, options=OPT)
        r = floquet.run(H, ts, PSI, T)
        self.near(r.mean(A.x), f.expect[0])
        self.near(r.mean(A.z), f.expect[1])
        m = qt.mesolve(QH, qt.basis(2, 1), ts, [np.sqrt(0.02) * qt.destroy(2)], e_ops=x, options=OPT)
        r = floquet.run(H, ts, A.ket(1), T, A.loss(0.02))
        self.near(r.mean(A.x), m.expect[0])
        self.near(r.mean(A.z), m.expect[1])

    def test_dysolve(self):
        x, t = 0.2 * qt.sigmax(), [0.0, 40.3]
        U = qt.solver.dysolve_propagator(0.5 * qt.sigmaz(), [(x, W)], t, options={"max_order": 5})
        r = floquet.run(0.5 * A.z + 0.2 * q.cos(W * q.t) * A.x, t, A.ket(1), T)
        self.near(r.last.rho, (U[-1] * qt.ket2dm(qt.basis(2, 1)) * U[-1].dag()).full(), 1e-3)

    def test_noise_that_changes(self):
        n = [A.loss(0.03 * (1.2 + q.sin(W * q.t))), A.dephase(0.01)]
        ts = np.linspace(3.3, 90, 57)  # not from 0, and not in step with T
        r, s = floquet.run(H, ts, PSI, T, n), q.run(H, ts, PSI, n, tol=1e-6)
        self.same(r, s, A.x, A.y, A.z)
        with mock.patch.object(floquet, "MEM", 64 * 16 * 5):  # a few maps at a time
            self.same(floquet.run(H, ts, PSI, T, n), s, A.x, A.y, A.z)
        self.near(r.var(A.z), s.var(A.z))
        self.assertEqual(len(r.states), 57)

    def test_order_mixture_and_sweeps(self):
        ts, k = np.linspace(0, 300, 31), q.sweep([0.1, 0.5, 0.9], "k")
        Hk = 0.5 * A.z + 0.3 * B.z + k * q.cos(W * q.t) * A.x * B.x
        n = [B.loss(0.01), A.dephase(0.02)]
        mix = B.ket(1) * q.state([[0.3, 0.1j], [-0.1j, 0.7]], A)  # B first
        r, s = floquet.run(Hk, ts, mix, T, n), q.run(Hk, ts, mix, n, tol=1e-6)
        self.assertEqual(r.mean(A.z).shape, (3, 31))
        self.same(r, s, A.z, B.z, A.x * B.x)
        self.same(r[1], s[1], A.z)
        start = A.rx([0.1, 0.2, 1.0]) * (B.ket(1) * A.ket(0))  # a swept start beside a swept H
        self.same(floquet.run(Hk, ts, start, T), q.run(Hk, ts, start, tol=1e-6), A.z, B.z)
        self.same(floquet.run(Hk, ts, start, T, n), q.run(Hk, ts, start, n, tol=1e-6), A.z, B.z)

    def test_fermions(self):
        f, g, h = q.fermion(), q.fermion(), q.fermion()
        hop = lambda a, b: a.a.dag * b.a + b.a.dag * a.a  # noqa: E731
        Hf = f.n + 0.2 * g.n + (1 + q.cos(W * q.t)) * hop(f, h) + 0.4 * hop(g, h)
        s0, n, ts = h.ket(0) * f.ket(1) * g.ket(1), [g.loss(0.01), h.loss(0.02)], np.linspace(0, 600, 13)
        self.same(floquet.run(Hf, ts, s0, T, n), q.run(Hf, ts, s0, n, tol=1e-6), f.n, g.n, h.n, f.a.dag * g.a)

    def test_units(self):
        u = 5 * q.GHz
        Hu = u * A.n + 50 * q.MHz * q.cos(u * q.t) * A.x
        n, ts = A.noise(T1=10 * q.us, T2=8 * q.us), np.array([0, 100, 200.03]) * q.ns
        r = floquet.run(Hu, ts, None, 2 * np.pi / u, n)
        self.same(r, q.run(Hu, ts, None, n), A.x, A.z)
        self.near(r.t / q.ns, [0, 100, 200.03], 1e-9)

    def test_kerr(self):
        c, P = q.mode(), 2 * np.pi
        ts = np.linspace(0, 150 * P, 7)
        r = floquet.run(kerr(c), ts, c.coherent(0.5), P)
        self.same(r, q.run(kerr(c), ts, c.coherent(0.5), tol=1e-5), c.n, c.x)
        ts = 2 * ts
        r, s = (
            f(kerr(c), ts, c.coherent(0.5), *a) for f, a in ((floquet.run, (P, c.loss(0.05))), (q.run, (c.loss(0.05),)))
        )
        self.same(r, s, c.n, c.x)
        d = q.mode(dim=14)  # with a size, the same
        self.near(floquet.run(kerr(d), ts, d.coherent(0.5), P, d.loss(0.05)).mean(d.n), s.mean(c.n))

    def test_square_pulses(self):
        on = sum(q.step(2 * i + 0.5) - q.step(2 * i + 1.2) for i in range(60))
        Hs, ts = 0.5 * A.z + 2 * on * A.x, np.linspace(0, 100, 11)
        self.same(floquet.run(Hs, ts, None, 2.0, A.loss(0.01)), q.run(Hs, ts, None, A.loss(0.01), tol=1e-6), A.z)

    def test_many_periods_cost_little(self):
        at, n = [0, 3e3 * T + 0.3], A.loss(3e-4)
        t0 = time.perf_counter()
        r = floquet.run(H, at, PSI, T, n)
        t1 = time.perf_counter()
        s = q.run(H, at, PSI, n)
        self.assertLess(10 * (t1 - t0), time.perf_counter() - t1)  # measured: 70 times as fast, and 200 for 10,000
        self.same(r, s, A.z, A.x)

    def test_result(self):
        r = floquet.run(H, np.linspace(0, 100, 5), A.ket(1), T, A.loss(0.01))
        with tempfile.TemporaryDirectory() as d:
            r.save(d + "/r")
            self.near(q.load(d + "/r.npz").last.v, r.last.v, 1e-12)
        on = floquet.run(H, 20 * T, floquet.run(H, 30 * T, PSI, T), T)  # carried on after whole periods
        self.near(on.mean(A.z)[-1], floquet.run(H, [0, 50 * T], PSI, T).mean(A.z)[-1])
        self.near(floquet.run(0.5 * A.x, 9, None, T).mean(A.z), q.run(0.5 * A.x, 9).mean(A.z))  # H stands still
        self.near(floquet.run(H, [2.0], PSI, T).last.v, PSI.v, 1e-12)


class Bath(Case):
    g = 0.05

    def heat(self, w, T=0.7):  # an ohmic bath: 2 pi J(w) (1 + n(w)), J = g w / 2 pi
        return self.g * w / -np.expm1(-w / T)

    def test_qutip(self):
        ts, x = np.linspace(0, 60, 41), [qt.sigmax(), qt.sigmaz()]
        m = floquet.modes(H, T)
        for temp in (0, 0.7):
            S = (lambda w: self.heat(w)) if temp else (lambda w: self.g * np.maximum(w, 0))
            J = [lambda w: self.g * w / (2 * np.pi) * (w > 0)]
            env = Env(A.x, S)
            # QuTiP's rates are right. Its modes lose coherence at another rate than in test_against_a_true_bath, so this
            # starts in a mixture of modes, which has none
            rho = 0.8 * m.at(0)[0].rho + 0.2 * m.at(0)[1].rho
            f = qt.fmmesolve(QH, qt.Qobj(rho), ts, [qt.sigmax()], J, T, temp, e_ops=x, options=OPT)
            r = floquet.run(H, ts, q.state(rho, A), T, env=env)
            self.near(r.mean(A.x), f.expect[0], 1e-3)
            self.near(r.mean(A.z), f.expect[1], 1e-3)
            R = qt.floquet_tensor(QH, [qt.sigmax()], J, T, temp, kmax=10).full().real
            k = m.rates(env)
            self.near(R[[0, 3]][:, [0, 3]], k - np.diag(k.sum(0)), 1e-6)

    def test_against_a_true_bath(self):  # a leaky mode beside the qubit, all of it in q.run, is the bath
        g, leak, w0, m = 0.05, 1.5, 1.0, floquet.modes(H, T)
        b, P = q.mode(dim=6), np.hstack([s.v for s in m.at(0)])
        psi = q.state(P.sum(1) / np.sqrt(2), A)
        for o in (A.x, A.y, A.z):
            s = q.run(H + w0 * b.n + g * b.x * 2**0.5 * o, [0, 50 * T, 150 * T], psi * b.ket(0), b.loss(leak))
            env = Env(o, lambda w: g**2 * leak / ((w - w0) ** 2 + leak**2 / 4))
            r = floquet.run(H, [0, 50 * T, 150 * T], psi, T, env=env)
            for x, y in zip(r.states, s.states):  # the chances of the modes, and the size of their coherence
                x, y = (abs(P.conj().T @ a.part(A).rho @ P) for a in (x, y))
                self.near(x, y, 3e-3)

    def test_white_bath_is_noise(self):  # every hop has one rate: the Lindblad equation itself
        ts, white = np.linspace(0, 40, 21), lambda k: lambda w: k + 0 * w
        r = floquet.run(H, ts, PSI, T, env=Env(A.y, white(1.0)))  # strong: all hops act together
        self.same(r, q.run(H, ts, PSI, q.jump(A.y, 1.0), tol=1e-6), A.x, A.z, tol=2e-3)
        r = floquet.run(H, ts, PSI, T, env=Env(A.y, white(1e-4)))  # weak: they average out
        self.same(r, q.run(H, ts, PSI, q.jump(A.y, 1e-4), tol=1e-6), A.x, A.z, tol=3e-4)
        n = [A.loss(0.1), B.dephase(0.02)]  # with noise beside it, and a bath that does nothing
        two = H + 0.3 * B.x + 0.2 * A.z * B.z
        r = floquet.run(two, ts, PSI * B.ket(0), T, n, env=[Env(A.x, white(0))])
        self.same(r, q.run(two, ts, PSI * B.ket(0), n, tol=1e-6), A.x, A.z, B.z)

    def test_even_ladder(self):  # every hop of a harmonic mode gives the same energy: the bath is c.loss
        c = q.mode()
        Hh = 1.3 * c.n + 0.2 * q.cos(q.t) * (c.a + c.a.dag)
        ts = np.linspace(0, 200, 5)
        r = floquet.run(Hh, ts, c.coherent(1), 2 * np.pi, env=Env(c.a + c.a.dag, lambda w: 0.004 * (w > 0)))
        self.same(r, q.run(Hh, ts, c.coherent(1), c.loss(0.004)), c.n, c.x, tol=6e-3)  # it leaves out rate / energy

    def test_kerr_size(self):  # the size is found, and does not change the answer
        c, d, ts = q.mode(), q.mode(dim=14), np.linspace(0, 2000, 5)
        r, s = (
            floquet.run(kerr(x), ts, x.ket(1), 2 * np.pi, env=Env(x.a + x.a.dag, lambda w: 0.01 * np.maximum(w, 0)))
            for x in (c, d)
        )
        self.near(r.mean(c.n), s.mean(d.n))
        a = qt.destroy(12)
        ss = qt.fmmesolve(
            qkerr(12), qt.ket2dm(qt.basis(12, 1)), [0, 2000], [a + a.dag()], [lambda w: 0.01 * w / (2 * np.pi) * (w > 0)],
            2 * np.pi, e_ops=[a.dag() * a], options=OPT,
        )  # fmt: skip
        self.near(r.mean(c.n)[-1], ss.expect[0][-1], 2e-2)

    def test_start_sweep_and_units(self):
        u, G = 5 * q.GHz, 2 * np.pi
        Hu = u * A.n + 500 * q.MHz * q.cos(u * q.t) * A.x
        env = lambda o: Env(o, lambda w: 0.01 * w * (w / q.GHz > 0))  # noqa: E731
        ts = np.linspace(0, 50, 6)
        r = floquet.run(Hu, ts * q.ns, A.rx([0.0, 1.0]) * A.ket(0), 2 * np.pi / u, env=env(A.x))
        plain = 5 * G * A.n + 0.5 * G * q.cos(5 * G * q.t) * A.x
        s = floquet.run(plain, ts, A.rx(1.0) * A.ket(0), 0.2, env=Env(A.x, lambda w: 0.01 * np.maximum(w, 0)))
        self.near(r.mean(A.n)[1], s.mean(A.n), 1e-6)
        self.assertEqual(floquet.modes(Hu, 2 * np.pi / u).rates(env(A.x)).dim, (-1, 0))
        with self.assertRaisesRegex(q.PhysicsError, "same units"):
            floquet.run(Hu, ts * q.ns, None, 2 * np.pi / u, env=Env(A.x, lambda w: 0.1 + 0 * (w / q.GHz)))


class Steady(Case):
    def test_qutip(self):
        a = np.sqrt(0.1) * qt.destroy(2)
        r = floquet.steady(H, A.loss(0.1), T)
        s = qt.steadystate_fourier(0.5 * qt.sigmaz(), [a], 1.5 * qt.sigmax(), w_d=W, n_it=30)
        for o, x in ((A.x, qt.sigmax()), (A.y, qt.sigmay()), (A.z, qt.sigmaz())):
            self.near(r.mean(o)[:-1].mean(), qt.expect(x, s), 1e-6)
            self.near(r.mean(o)[0], r.mean(o)[-1], 1e-6)
        c, d = q.mode(), qt.destroy(14)
        Hq = qkerr(14)(0) - 0.3 * (d + d.dag())
        s = qt.steadystate_fourier(Hq, [np.sqrt(0.05) * d], 0.3 * (d + d.dag()), w_d=1, n_it=12)
        self.near(floquet.steady(kerr(c), c.loss(0.05), 2 * np.pi).mean(c.n)[:-1].mean(), qt.expect(d.dag() * d, s))

    def test_the_end_of_a_long_run(self):
        k = q.sweep([0.5, 1.5])
        Hk, n = 0.5 * A.z + 0.2 * A.x * B.x + k * q.cos(W * q.t) * A.x, [A.loss(0.2), B.loss(0.3, thermal=0.1)]
        ts = [1.1, 2.0, 30.0]
        r, s = floquet.steady(Hk, n, T, ts), q.run(Hk, [1.1 - 80 * T, *ts], A.ket(1), n)
        self.near(r.mean(A.x), s.mean(A.x)[:, 1:])
        self.near(r.mean(B.z), s.mean(B.z)[:, 1:])

    def test_many_levels(self):  # no table of D^4 numbers: these took minutes, or did not fit
        Q = [q.qubit() for _ in range(6)]
        Hq = sum(a.z * b.z for a, b in zip(Q, Q[1:])) + sum(0.4 * x.z + 2 * q.cos(3 * q.t) * x.x for x in Q)
        n, t3 = [x.loss(0.1) for x in Q], 2 * np.pi / 3
        r, s = floquet.steady(Hq, n, t3), q.run(Hq, [0, 60 * t3, 60.5 * t3], None, n)
        self.near(r.mean(Q[0].z)[[0, 50]], s.mean(Q[0].z)[1:], 2e-4)
        c, d = q.mode(), q.mode()
        a, b = qt.tensor(qt.destroy(8), qt.qeye(5)), qt.tensor(qt.qeye(8), qt.destroy(5))
        for k in (1, 0.02):  # also noise so weak that it takes 5000 to settle
            Hm = c.n + 1.2 * d.n + 0.3 * (c.a * d.a.dag + c.a.dag * d.a) + 0.2 * k * q.cos(q.t) * (c.a + c.a.dag)
            r = floquet.steady(Hm, [c.loss(0.4 * k), d.loss(0.2 * k)], 2 * np.pi)
            s = qt.steadystate_fourier(
                a.dag() * a + 1.2 * b.dag() * b + 0.3 * (a * b.dag() + a.dag() * b),
                [np.sqrt(0.4 * k) * a, np.sqrt(0.2 * k) * b], 0.2 * k * (a + a.dag()), w_d=1, n_it=4,
            )  # fmt: skip
            self.near(r.mean(c.n)[:-1].mean(), qt.expect(a.dag() * a, s))
            self.near(r.mean(d.n)[:-1].mean(), qt.expect(b.dag() * b, s))

    def test_weak_and_slow(self):
        for k in (1e-3, 1e-6):  # the answer no longer depends on k
            r = floquet.steady(H + 0.3 * A.x * B.x + 0.4 * B.z, [A.loss(0.1 * k), B.loss(0.2 * k, thermal=0.3)], T)
            self.near([r.mean(A.z)[:-1].mean(), r.mean(B.z)[:-1].mean()], [0.103837, 0.483121], 1e-5)
        r = floquet.steady(H + 1e-3 * B.x + 0.2 * A.z * B.z, [A.loss(0.1), B.dephase(0.1)], T)  # B turns in 1e5
        self.near([r.mean(A.z)[:-1].mean(), r.mean(B.z)[:-1].mean()], [0.1747892, -0.0238848], 1e-5)

    def test_env(self):
        e = bath.ohmic(0.02, 5, T=0.5).on(A.x)
        still, g = 0.5 * A.z + 0.3 * A.x, np.hypot(0.5, 0.3)
        r = floquet.steady(still, T=3.0, env=e)  # what stands still comes to the heat of the bath
        self.near(r.mean(A.z), -0.5 / g * np.tanh(g / 0.5), 1e-6)
        m, ts = floquet.modes(H, T), 0.7 + np.linspace(0, T, 5)
        R = m.rates(e)
        p = R[[0, 1], [1, 0]] / (R[0, 1] + R[1, 0])  # two modes, and the hops between them
        r = floquet.steady(H, None, T, env=e)
        self.near(r.states[0].rho, sum(x * s.rho for x, s in zip(p, m.at(0))), 1e-6)
        for n in (None, A.loss(0.01)):  # with noise beside it, the jumps turn against each other
            r, s = floquet.steady(H, n, T, ts, env=e), floquet.run(H, [0.7, *(ts + 500 * T)], None, T, n, env=e)
            self.near(r.mean(A.x), s.mean(A.x)[1:], 1e-5)
            self.near(r.mean(A.z), s.mean(A.z)[1:], 1e-5)
        c, e = q.mode(), lambda c: bath.ohmic(0.02, 5, T=0.3).on(c.x)  # the size is found
        r = floquet.steady(kerr(c), T=2 * np.pi, env=e(c))
        s = floquet.run(kerr(c), [0, 2000 * np.pi], None, 2 * np.pi, env=e(c))
        self.near(r.mean(c.n)[0], s.mean(c.n)[1], 1e-5)

    def test_still_and_units(self):
        u, n = 5 * q.GHz, A.noise(2 * q.us, 3 * q.us)
        still = 0.1 * q.MHz * A.x
        self.near(floquet.steady(still, n, 2 * np.pi / u).mean(A.z), q.steady(still, n).mean(A.z))
        r = floquet.steady(u * A.n + 1 * q.MHz * q.cos(u * q.t) * A.x, n, 2 * np.pi / u)
        near = q.steady(0.5 * q.MHz * A.x, n)  # the drive seen from a frame that turns with it
        self.near(r.mean(A.n), near.mean(A.n), 1e-3)


class Shared(Case):  # modes that share at most so many photons, in one part
    def test_modes(self):
        hop = lambda a, b: a.n + 1.3 * b.n + 0.1 * q.cos(0.3 * q.t) * (a.a.dag * b.a + b.a.dag * a.a)  # noqa: E731
        e, all_ = (floquet.modes(hop(*x), 2 * np.pi / 0.3).e for x in (q.modes(2, 1), (q.mode(dim=2), q.mode(dim=2))))
        self.near(abs(e[:, None] - all_).min(1), 0, 1e-8)  # with 1 photon at most, they are 3 of the 4
        a, b = q.modes(2, 3)
        e = floquet.modes(W * a.n + 1.1 * b.n + q.sweep([0, 1e-9]) * q.cos(W * q.t) * a.x, T).e  # this adds too little
        self.near(e[0], e[1], 1e-8)

    def test_run(self):
        a, b = q.modes(2, 3, name="m")
        H2 = a.n + 1.3 * b.n + 0.1 * a.n * a.n + 0.05 * q.cos(0.3 * q.t) * (a.a.dag * b.a + b.a.dag * a.a)
        ts, psi = np.array([0, 1, 300.3]) * 2 * np.pi / 0.3, a.ket(2) * b.ket(1)  # full, and nothing leaves
        self.same(floquet.run(H2, ts, psi, 2 * np.pi / 0.3), q.run(H2, ts, psi), a.n, b.n)
        c, t = q.mode(), np.array([0, 20, 3000]) * T
        push = lambda a: W * a.n + 1e-5 * q.cos(W * q.t) * (a.a + a.a.dag) + 0.5 * q.cos(W * q.t) * A.x  # noqa: E731
        r, s = floquet.run(push(a) + b.n, t, A.ket(1), T), floquet.run(push(c), t, A.ket(1), T)
        self.near(r.mean(a.n), s.mean(c.n), 1e-6)
        self.near(r.mean(A.z), s.mean(A.z), 1e-6)

    def test_env(self):  # as in test_even_ladder
        a, b = q.modes(2, 1)
        H2 = 1.3 * a.n + 1.3 * b.n + 0.1 * q.cos(q.t) * (a.a.dag * b.a + b.a.dag * a.a)
        ts = np.linspace(0, 200, 5)
        r = floquet.run(H2, ts, a.ket(1), 2 * np.pi, env=Env(a.a + a.a.dag, lambda w: 0.004 * (w > 0)))
        self.same(r, q.run(H2, ts, a.ket(1), a.loss(0.004)), a.n, b.n, tol=6e-3)

    def test_steady(self):
        (a, b), c = q.modes(2, 3), q.mode()
        r = floquet.steady(W * a.n + b.n + 0.002 * q.cos(W * q.t) * (a.a + a.a.dag), [a.loss(0.1), b.loss(0.1)], T)
        s = floquet.steady(W * c.n + 0.002 * q.cos(W * q.t) * (c.a + c.a.dag), c.loss(0.1), T)
        self.near(r.mean(a.n), s.mean(c.n), 1e-7)


class Refused(Case):
    def test_messages(self):
        c, E, ts = q.mode(), Env(A.x, lambda w: 0.1 + 0 * w), np.linspace(0, 90, 7)
        w = q.cos(W * q.t)
        a, b = q.modes(2, 3)
        two, far = a.a.dag * b.a.dag + a.a * b.a, np.array([0, 20, 4000]) * T  # two photons at a time, never 3
        pair, three = a.n + (W - 1) * b.n + 3e-4 * w * two, q.mode(dim=21)
        for why, f in (
            ("a, b .*too few photons: H adds some", lambda: floquet.modes(a.n + b.n + w * a.x, T)),
            ("too few photons: H adds some", lambda: floquet.modes(pair, T)),
            ("too few photons: what", lambda: floquet.run(pair, far, None, T)),
            (
                "too few photons: what",
                lambda: floquet.run(a.n + b.n, far, None, T, env=Env(two, lambda w: 1e-3 + 0 * w)),
            ),
            ("too few photons: what", lambda: floquet.steady(a.n + b.n, [a.gain(0.02), a.loss(0.1), b.loss(0.1)], T)),
            (
                "had 21 levels",  # level 18, the last it fills, is not among the top two
                lambda: floquet.run(W / 3 * three.n + 1e-5 * w * (three.a**3 + three.a.dag**3), 5 * far, None, T),
            ),
            ("does not repeat every T = 1.0: .* one T later", lambda: floquet.modes(H, 1.0)),
            ("does not repeat", lambda: floquet.run(H, ts, None, T / 2)),
            ("does not repeat", lambda: floquet.run(H, 1e5, None, 3.14159)),  # nearly, but not for so long
            ("does not repeat", lambda: floquet.run(H + q.gauss(60, 1) * A.x, ts, None, T)),
            ("does not repeat", lambda: floquet.run(H, ts, None, 1.0, env=E)),
            ("The noise does not repeat", lambda: floquet.run(H, ts, None, T, A.loss(q.exp(-q.t / 10)))),
            ("The noise does not repeat", lambda: floquet.steady(H, A.loss(q.exp(-q.t / 10)), T)),
            ("Give T", lambda: floquet.run(H, ts)),
            ("above 0", lambda: floquet.run(H, ts, None, -T)),
            ("above 0", lambda: floquet.modes(H, [T, 2 * T])),
            ("same unit", lambda: floquet.run(H, ts, None, 1 * q.ns)),
            ("needs a size", lambda: floquet.modes(kerr(c), 2 * np.pi)),
            ("no parts", lambda: floquet.modes(1, T)),
            ("one time", lambda: floquet.modes(H, T).at([1, 2])),
            ("one time", lambda: floquet.modes(H, T).at(1 * q.ns)),
            ("real energies", lambda: floquet.modes(1j * w * A.x, T)),
            ("real energies", lambda: floquet.run(1j * w * A.x, ts, None, T)),
            ("can't be negative", lambda: floquet.run(H, ts, None, T, A.loss(w))),
            ("had 5 levels", lambda: floquet.run(3 * w * q.mode(dim=5).x, ts, None, T)),
            ("write a pulse out for every round", lambda: floquet.modes(A.n + (q.step(1) - q.step(2)) * A.x, 3.0)),
            ("Without noise", lambda: floquet.steady(H, None, T)),
            ("Give T", lambda: floquet.steady(H, A.loss(0.1))),
            ("for ever", lambda: floquet.steady(H + B.z, None, T, env=E)),
            ("take no lists", lambda: floquet.steady(H * [1, 2], None, T, env=E)),
            ("more levels than fit", lambda: floquet.steady(W * c.n + w * c.x, [c.loss(0.1), c.gain(0.5)], T)),
            ("endless slow noise", lambda: floquet.run(H, ts, None, T, env=bath.ohmic(0.1, 5, s=0.5, T=0.2).on(A.z))),
            ("for ever", lambda: floquet.steady(H + B.z, A.loss(0.1), T)),
            ("env is a bath", lambda: floquet.run(H, ts, None, T, env=A.x)),
            ("0 or more", lambda: floquet.run(H, ts, None, T, env=Env(A.x, lambda w: w))),
            ("trades energy", lambda: floquet.run(H, ts, None, T, env=Env(A.a, E.spectrum))),
            ("trades energy", lambda: floquet.run(H, ts, None, T, env=Env(A.x, lambda w: np.array([w, w]) ** 2))),
            ("take no lists", lambda: floquet.run(H * [1, 2], ts, None, T, env=E)),
            ("isn't in H or start", lambda: floquet.run(H, ts, None, T, env=Env(B.x, E.spectrum))),
            ("start is a state", lambda: floquet.run(H, ts, 3, T)),
            ("whole periods", lambda: floquet.run(H, 10, q.run(H, 1.0), T)),
            ("so many periods", lambda: floquet.run(H, [0, 1e11], None, T, tol=1e-6)),
        ):
            with self.subTest(why), self.assertRaisesRegex(q.PhysicsError, why):
                f()


class Page(Case):
    def test_examples(self):
        blocks = re.findall(r"```python run\n(.*?)```", PAGE.read_text(), re.S)
        self.assertTrue(blocks)
        for b in blocks:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(b, {})
            want = "".join(x[2:] + "\n" for x in b.split("# prints\n")[1].splitlines())
            self.assertEqual(out.getvalue(), want, b)
        for n in floquet.__all__:
            self.assertIn("`" + n + "(", PAGE.read_text())


if __name__ == "__main__":
    unittest.main()
