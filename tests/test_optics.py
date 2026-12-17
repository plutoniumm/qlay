"""optics against QuTiP, and against answers known exactly."""

import contextlib
import io
import re
import unittest
from pathlib import Path

import numpy as np
import qutip as qt
from qutip import scattering as sc

import qlay as q
from qlay import bath, optics
from qlay.check import PhysicsError

PAGE = Path(__file__).parent.parent / "docs" / "guide" / "optics.md"
T = np.linspace(0, 6, 31)
TIGHT = {"atol": 1e-10, "rtol": 1e-9}


def near(x, y, tol):
    np.testing.assert_allclose(x, y, rtol=0, atol=tol)


def pair(N, drive, heat):
    """A cavity and a qubit that swap a photon: here, and in QuTiP with the qubit first."""
    c, A = q.mode(), q.qubit()
    H = 0.3 * c.n + 1.1 * (c.a * A.a.dag + c.a.dag * A.a) + drive * (c.a + c.a.dag) + 0.2 * A.n
    w = [c.loss(1, thermal=heat), A.loss(0.5), A.dephase(0.1)]
    a, s = qt.tensor(qt.qeye(2), qt.destroy(N)), qt.tensor(qt.basis(2, 0) * qt.basis(2, 1).dag(), qt.qeye(N))
    HQ = 0.3 * a.dag() * a + 1.1 * (a * s.dag() + a.dag() * s) + drive * (a + a.dag()) + 0.2 * s.dag() * s
    cs = [np.sqrt(1 + heat) * a, np.sqrt(heat) * a.dag(), np.sqrt(0.5) * s, np.sqrt(0.2) * s.dag() * s]
    return c, A, H, w, a, s, HQ, [x for x in cs if x.norm()]


class Correlations(unittest.TestCase):
    def test_qutip_steady(self):
        c, A, H, w, a, s, HQ, cs = pair(14, 0.4, 0.1)
        x = optics.corr(H, T, c.a.dag, right=c.a, noise=w)
        near(x, qt.correlation_2op_1t(HQ, None, T, cs, a.dag(), a, options=TIGHT), 1e-6)
        x = optics.corr(H, T, A.a, left=c.a.dag, noise=w)
        near(x, qt.correlation_2op_1t(HQ, None, T, cs, a.dag(), s, reverse=True, options=TIGHT), 1e-6)
        x = optics.corr(H, T[10:], A.n, left=c.a.dag, right=A.a, noise=w)  # a list that does not begin at 0
        near(x, qt.correlation_3op_1t(HQ, None, T, cs, a.dag(), s.dag() * s, s, options=TIGHT)[10:], 1e-6)
        near(optics.g1(H, T, c.a, w), qt.coherence_function_g1(HQ, None, T, cs, a, options=TIGHT)[0], 1e-5)
        near(optics.g2(H, T, c.a, w), qt.coherence_function_g2(HQ, None, T, cs, a, options=TIGHT)[0], 1e-5)

    def test_qutip_from_a_start(self):
        c, A, H, w, a, s, HQ, cs = pair(14, 0.4, 0.1)
        late, psi = [0, 0.5, 2], qt.tensor(qt.basis(2, 0), qt.basis(14, 0))  # at wait 0 right leaves nothing
        ops = a.dag(), s.dag() * s, s
        x = optics.corr(H, T, A.n, left=c.a.dag, right=A.a, noise=w, start=A.ket(0), wait=late)
        near(x, qt.correlation_3op_2t(HQ, psi, late, T, cs, *ops, options=TIGHT), 1e-6)
        x = optics.corr(H, T, A.n, left=c.a.dag, right=A.a, noise=w, start=A.ket(0), wait=0.5)
        near(x, qt.correlation_3op_2t(HQ, psi, late, T, cs, *ops, options=TIGHT)[1], 1e-6)
        mix = 0.3 * A.ket(0).rho + 0.7 * A.ket(1).rho  # a mixed start, and H that moves
        rho = qt.tensor(qt.Qobj(mix), qt.fock_dm(14, 2))
        HT = [HQ, [a.dag() * a, lambda t: np.cos(2 * t)]]
        x = optics.corr(
            H + q.cos(2 * q.t) * c.n,
            T,
            A.n,
            left=c.a.dag,
            right=A.a,
            noise=w,
            start=c.ket(2) * q.state(mix, A),
            wait=late,
        )
        near(x, qt.correlation_3op_2t(HT, rho, late, T, cs, *ops, options=TIGHT), 1e-6)
        x = optics.g2(H, T, c.a, w, start=q.run(0, 1, start=A.ket(1) * c.ket(2)))
        psi = qt.tensor(qt.basis(2, 1), qt.basis(14, 2))
        near(x, qt.coherence_function_g2(HQ, psi, T, cs, a, options=TIGHT)[0], 1e-5)

    def test_closed(self):  # no noise: <x(t) x(0)> of a mode in ket(0) is exp(-i t) / 2
        c = q.mode()
        near(optics.corr(c.n, T, c.x, right=c.x, start=c.ket(0)), np.exp(-1j * T) / 2, 1e-6)

    def test_known_ratios(self):
        c, A = q.mode(), q.qubit()
        for O in (1, 0.1, 1e-2, 2e-3):  # one driven atom (Carmichael and Walls), also when it hardly shines
            m = np.sqrt(complex(O**2 - 1 / 16))
            want = 1 - np.exp(-0.75 * T) * (np.cos(m * T) + 0.75 / m * np.sin(m * T)).real
            near(optics.g2(O * A.x / 2, T, A.a, A.loss(1)), want, 1e-5)
        for n in (8, 1, 1e-3, 1e-5):  # heat
            near(optics.g2(c.n, T, c.a, c.loss(1, thermal=n)), 1 + np.exp(-T), 1e-6)
            near(optics.g1(2 * c.n, T, c.a, c.loss(1, thermal=n)), np.exp(2j * T - T / 2), 1e-5)
        for E in (2, 1e-1, 1e-3):  # a laser
            near(optics.g2(E * c.x, T, c.a, c.loss(1)), 1, 1e-6)
            near(optics.g1(E * c.x, T, c.a, c.loss(1)), 1, 1e-6)
        near(optics.g2(c.n, [0, 10, 20], c.a, c.loss(1), start=c.ket(2)), 0.5, 1e-5)  # light that fades to 1e-9

    def test_dim_light(self):
        A, (a, b) = q.qubit(), (q.mode(), q.mode())
        with np.errstate(all="raise"):  # a sweep from no drive: nan there, and the rest as it is
            x = optics.g2(np.array([0, 1e-4, 1]) * A.x, [0, 1, 3], A.a, A.loss(1))
        self.assertTrue(np.isnan(x[0]).all())
        near(x[1], (1 - np.exp(-np.array([0, 1, 3]) / 2)) ** 2, 1e-7)
        near(x[2], optics.g2(A.x, [0, 1, 3], A.a, A.loss(1)), 1e-9)
        H = 0.275 * (a.n + b.n) + 0.0428 * (a.n * a.n - a.n + b.n * b.n - b.n) + 3 * (a.a.dag * b.a + b.a.dag * a.a)
        for E, want in (
            (0.1, (4.51025e-4, 0.6544919)),
            (0.01, (8.32704e-6, 0.6543604)),
        ):  # photon blockade, to 4e-7 photons
            x = optics.g2(H + E * (a.a + a.a.dag), [0, 0.5], a.a, [a.loss(1), b.loss(1)])
            self.assertAlmostEqual(x[0] / want[0], 1, 5)  # worked out with each level on its own scale
            self.assertAlmostEqual(x[1], want[1], 6)

    def test_a_size_you_set(self):
        for d, E in ((4, 0.01), (5, 0.1), (8, 0.3)):
            D = q.mode(dim=d)
            near(optics.g2(E * D.x, T, D.a, D.loss(1)), 1, 1e-5)
        for d, E in ((2, 0.1), (2, 1e-3), (4, 0.3)):  # too small: g2 would be wrong, 0 at dim=2
            D = q.mode(dim=d)
            self.assertRaisesRegex(PhysicsError, "Leave dim out", optics.g2, E * D.x, T, D.a, D.loss(1))

    def test_sweeps(self):
        c = q.mode()
        k, n, al = q.sweep([0.5, 1]), q.sweep([0.1, 0.4, 1]), [1, 2, 3]
        want = [[y * np.exp(1j * T - x * T / 2) for y in n.vals] for x in k.vals]
        near(optics.corr(c.n, T, c.a.dag, right=c.a, noise=c.loss(k, thermal=n)), want, 1e-5)
        near(optics.g2(c.n, T, c.a, c.loss(k, thermal=n))[:, 1], [1 + np.exp(-x * T) for x in k.vals], 1e-5)
        x = optics.corr(k * c.n, T, c.a.dag, right=c.a, noise=c.loss(1), start=c.coherent(al), wait=[0, 1])
        want = [[[y**2 * np.exp(1j * x * T - T / 2 - w) for w in (0, 1)] for y in al] for x in k.vals]
        near(x, want, 1e-5)
        near(optics.corr(c.n, T, [1, 2] * c.n, noise=c.loss(1, thermal=1))[:, 3], [1, 2], 1e-5)
        s = optics.spectrum(c.n, [0.5, 1], c.a, c.loss(k, thermal=n))
        near(s, [[[y * x / ((w - 1) ** 2 + x * x / 4) for w in (0.5, 1)] for y in n.vals] for x in k.vals], 1e-4)
        rate, spread = optics.counts(0 * c.n, c.loss(k, thermal=0.2), c.loss(k, thermal=0.2))
        self.assertEqual((rate.shape, spread.shape), ((2,), (2,)))
        near(rate, 0.48 * k.vals, 1e-5)

    def test_units(self):
        c, k = q.mode(), 2 * np.pi * 1e6
        w = c.loss(1 * q.MHz, thermal=0.3)
        t = np.linspace(0, 300, 7)
        near(abs(optics.corr(5 * q.GHz * c.n, t * q.ns, c.a.dag, right=c.a, noise=w)), 0.3 * np.exp(-k * t / 2e9), 1e-5)
        S = optics.spectrum(5 * q.GHz * c.n, [5] * q.GHz, c.a, w)
        near(S / q.ns, [1.2 / k * 1e9], 1e-2)
        rate, spread = optics.counts(5 * q.GHz * c.n, c.loss(1 * q.MHz), c.loss(1 * q.MHz))
        self.assertEqual((rate.val, spread.dim), (0, (-1, 0)))
        f = optics.scatter(5 * q.GHz * c.n, t * q.ns, c.ket(1), c.loss(1 * q.MHz), noise=[])
        near(f.val / k, np.exp(-k * t / 1e9), 1e-6)

    def test_fermions(self):
        f = [q.fermion() for _ in range(3)]
        start = f[0].ket(1) * f[1].ket(1) * f[2].ket(0)
        for H in (0, f[2].n, f[1].n + f[2].n):  # one fermion does not feel how the others come and go
            w = [f[1].loss(0.5), f[2].gain(0.3)]
            near(optics.corr(H, T, f[0].a.dag, right=f[0].a, noise=w, start=start), 1, 1e-6)
        H = sum(a.a.dag * b.a + b.a.dag * a.a for a, b in zip(f, f[1:])) + 0.3 * f[1].n
        w = [f[2].loss(0.7), f[0].gain(0.4)]
        # free fermions: C[i, j] = <a_i.dag(t) a_j(0)> obeys dC/dt = M C, and at t = 0 M C + C M† = -gain
        M = 1j * np.array([[0, 1, 0], [1, 0.3, 1], [0, 1, 0]]) - np.diag([0.2, 0, 0.35])
        big = np.kron(M, np.eye(3)) + np.kron(np.eye(3), M.conj())
        C = np.linalg.solve(big, -np.diag([0.4, 0, 0]).ravel()).reshape(3, 3)
        e, v = np.linalg.eig(M)
        want = [((v * np.exp(e * t)) @ np.linalg.solve(v, C))[0, 1] for t in T]
        near(optics.corr(H, T, f[0].a.dag, right=f[1].a, noise=w), want, 1e-6)
        s = [2 * np.linalg.solve(1j * x * np.eye(3) - M, C)[1, 1].real for x in (-1, 0, 2)]
        near(optics.spectrum(H, [-1, 0, 2], f[1].a, w), s, 1e-6)


class Baths(unittest.TestCase):
    """With a bath that remembers. QuTiP's correlation functions take no HEOMSolver, so its hierarchy is led by hand here."""

    def lead(self, H, e, op, depth, *ops):
        """QuTiP's hierarchy for a bath e of bosons on op: its solver, and the function that gives <left(0) o(t) right(0)>."""
        from qutip.solver import heom as qh

        m = next(m for m in e._fits if m.miss < 1e-4)
        b = qh.BosonicBath(op, (m.c + m.d) / 2, m.v, (m.c - m.d) / 2j, m.v)
        s = qh.HEOMSolver(H, b, depth, options=TIGHT | {"nsteps": 10**6, "store_ados": True, "max_step": 0.2})

        def go(ados, o, left, right, t=T):
            x = [(right * ados.extract(k) * left).full().T for k in range(len(ados._ado_state))]
            r = s.run(qh.HierarchyADOsState(qt.Qobj(x[0].T), ados, np.array(x)), t)
            return np.array([(o * y).tr() for y in r.states])

        return s, go

    def test_line_shape(self):
        """A bath that only blurs: <a(t) a.dag(0)> is exp(-i E t - g t / 2 - int_0^t (t - s) C(s) ds) (Kubo)"""
        A, E, w = q.qubit(), 1.5, np.linspace(-5, 1, 7)
        t, h = np.linspace(0, 80, 40001, retstep=True)
        for k, cut, hot in ((0.5, 0.3, 1.0), (0.2, 3, 1.0), (0.5, 0.3, 0.2)):
            v = 2 * np.pi * hot * np.arange(1, 2000)
            c = np.r_[k * cut * (1 / np.tan(cut / 2 / hot) - 1j), 4 * k * cut * hot * v / (v**2 - cut**2)]
            v = np.r_[cut, v]
            g = sum(a / b**2 * (np.exp(-b * t) + b * t - 1) for a, b in zip(c, v))
            C = np.exp(-1j * E * t - 0.05 * t - g)
            e = bath.drude(k, cut, hot).on(A.n)
            x = optics.corr(E * A.n, t[::5000], A.a, right=A.a.dag, noise=A.loss(0.1), env=e)
            near(x, C[::5000], 2e-4)
            S = 2 * np.trapezoid(np.exp(-1j * np.outer(w, t)) * C, dx=h).real
            near(optics.spectrum(E * A.n, w, A.a.dag, A.loss(0.1), env=e), S, 2e-3 * S.max())
            blind = A.loss(0.1) + bath.jumps(E * A.n, e)  # without a memory the line is another one
            off = optics.spectrum(E * A.n + bath.shift(E * A.n, e), w, A.a.dag, blind) - S
            self.assertGreater(abs(off).max(), 0.05 * S.max())

    def test_qutip(self):
        A, e = q.qubit(), bath.drude(0.2, 1, 0.5)
        x, z, a, n = qt.sigmax(), qt.sigmaz(), qt.destroy(2), qt.num(2)
        H, env = 0.5 * A.z + 0.3 * A.x, e.on(A.x)
        s, go = self.lead(0.5 * z + 0.3 * x, e, x, 6)
        ados = s.steady_state()[1]
        near(optics.corr(H, T, A.x, right=A.x, env=env), go(ados, x, 1, x), 2e-4)
        near(optics.corr(H, T, A.n, A.a.dag, A.a, env=env), go(ados, n, a.dag(), a), 2e-4)
        near(optics.corr(H, T[10:], A.a.dag, A.z, A.a, env=env), go(ados, a.dag(), z, a)[10:], 2e-4)
        # a drive, and the operators at three times after a start
        drive = [0.5 * z, [0.3 * x, lambda t: np.cos(2 * t)]]
        s, go = self.lead(qt.QobjEvo(drive), e, x, 6)
        first = s.run(qt.fock_dm(2, 1), [0, 1, 2]).ado_states
        want = [go(y, n, a.dag(), a, T + w) for w, y in enumerate(first)]
        H = 0.5 * A.z + 0.3 * q.cos(2 * q.t) * A.x
        near(optics.corr(H, T, A.n, A.a.dag, A.a, start=A.ket(1), wait=[0, 1, 2], env=env), want, 2e-4)

    def test_ratios(self):
        A, e = q.qubit(), bath.drude(0.05, 2, 0.5)
        a, n = qt.destroy(2), qt.num(2)
        for O in (1, 0.03):  # the second light is dim: 1e-3 photons
            s, go = self.lead(qt.liouvillian(O / 2 * qt.sigmax(), [a]), e, n, 4)
            ados = s.steady_state()[1]
            N, H, w = (ados.rho * n).tr(), O / 2 * A.x, (A.a, A.loss(1))
            near(optics.g2(H, T, *w, env=e.on(A.n)), go(ados, n, a.dag(), a) / N**2, 5e-4)
            near(optics.g1(H, T, *w, env=e.on(A.n)), go(ados, a.dag(), 1, a) / N, 5e-4)

    def test_free_fermions(self):
        """Two dots, a lead and a leak: exact from the Green's function, and Wick's theorem for four operators"""
        f, g = q.fermion(), q.fermion()
        e, w = bath.lorentz(0.5, 0.2, 2.0, 0.4).on(f.a), np.linspace(-100, 100, 40001)
        H, leak = 0.3 * f.n - 0.2 * g.n + 0.4 * (f.a.dag * g.a + g.a.dag * f.a), g.loss(0.3)
        green = w[:, None, None] * np.eye(2) - [[0.3, 0.4], [0.4, -0.2]] + 0j
        green[:, 0, 0] -= 0.5 / (w - 0.2 + 2j)
        green[:, 1, 1] += 0.15j
        col = np.linalg.inv(green)[:, :, 0]
        fill = 2 / ((w - 0.2) ** 2 + 4) * (1 - np.tanh(w / 0.8)) / 2
        C = np.trapezoid(
            np.exp(1j * np.outer(T, w))[:, None, None] * np.einsum("wi,wj,w->ijw", col.conj(), col, fill), w
        )
        C = C / 2 / np.pi  # [t, i, j]: <a_i.dag(t) a_j(0)>
        for i, p in enumerate((f, g)):
            x = optics.corr(H, T, p.a.dag, right=g.a, noise=leak, env=e)
            near(x, C[:, i, 1], 1e-4)
            near(optics.corr(H, T, p.a, left=g.a.dag, noise=leak, env=e), x.conj(), 1e-4)
            want = C[0, i, i].real * C[0, 1, 1].real - abs(C[:, i, 1]) ** 2
            near(optics.corr(H, T, p.n, g.a.dag, g.a, leak, env=e), want, 1e-4)
        near(optics.corr(H, T, f.n, right=g.a, noise=leak, env=e), 0, 1e-9)
        s = optics.spectrum(H, w[19900:20200:100], f.a, leak, env=e)
        near(s, (fill * abs(col[:, 0]) ** 2)[19900:20200:100], 2e-3)

    def test_mode(self):
        """An oscillator in a bath: <x(t) x(0)> from its response, as both are linear"""
        c, w = q.mode(), np.linspace(-100, 100, 200001) + 1e-9
        for p, t in ((c, [0, 1, 3]), (q.mode(dim=30), [1])):
            S = (1 / (1 - w**2 - 0.1 * 2 / (2 - 1j * w))).imag / np.pi / (1 - np.exp(-w / 0.6))
            want = np.trapezoid(np.exp(-1j * np.outer(t, w)) * S, w)
            near(optics.corr(p.n, t, p.x, right=p.x, env=bath.drude(0.05, 2, 0.6).on(p.x)), want, 2e-4)

    def test_one_and_the_same(self):
        A, e, t = q.qubit(), bath.drude(0.2, 1, 0.5), T[:10]
        H, env = 0.5 * A.z + 0.3 * A.x, e.on(A.x)
        x = optics.corr(H, t, A.x, right=A.x, start=A.ket(1), wait=2, env=env)
        near(optics.corr(H, t, A.x, right=A.x, start=bath.run(H, 2, A.ket(1), env), env=env), x, 1e-4)
        two = [bath.drude(0.1, 1, 0.5).on(A.x), bath.drude(0.1, 3, 1).on(A.z)]
        x = optics.corr(H, t, A.x, right=A.x, env=two)
        near(optics.corr(H, t, A.x, right=A.x, env=two[::-1]), x, 1e-6)
        # lists, in H, in the coupling and in the start
        x = optics.corr(0.5 * A.z + q.sweep([0.1, 0.3]) * A.x, t, A.x, right=A.x, env=e.on(q.sweep([1, 0.5]) * A.x))
        near(x[1, 1], optics.corr(H, t, A.x, right=A.x, env=e.on(0.5 * A.x)), 1e-9)
        x = optics.corr(H, t, A.x, right=A.x, start=A.rx([0, 1.0]) * A.ket(0), env=env)
        near(x[1], optics.corr(H, t, A.x, right=A.x, start=A.rx(1.0) * A.ket(0), env=env), 1e-9)
        # units, and both halves of a spectrum on their own
        w, hot = np.array([0, 0.5, 1.1]), bath.drude(0.2 * q.GHz, 1 * q.GHz, 0.5 * q.GHz).on(A.x)
        s = optics.spectrum(H, w, A.x, env=env)
        near(optics.spectrum(H, w, A.x, b=A.x + 0 * A.z, env=env), s, 1e-3)
        near(optics.spectrum(H * q.GHz, w * q.GHz, A.x, env=hot) / q.ns * 2 * np.pi, s, 1e-6)

    def test_refused(self):
        A, e = q.qubit(), bath.drude(0.2, 1, 0.5)
        for say, f, *a in (
            ("env is a bath", optics.corr, A.z, T, A.x, None, None, None, None, None, e),
            ("no steady state", optics.corr, q.cos(q.t) * A.z, T, A.x, None, None, None, None, None, e.on(A.x)),
            ("other baths", optics.g2, A.z, T, A.a, None, bath.run(A.z, 1, A.ket(1), e.on(A.x)), e.on(A.y)),
            ("no unit", optics.spectrum, A.z * q.GHz, 1 * q.GHz, A.a, None, None, e.on(A.x)),
        ):
            with self.subTest(say):
                self.assertRaisesRegex(PhysicsError, say, f, *a)


class Spectra(unittest.TestCase):
    def test_qutip(self):
        c, A, H, w, a, s, HQ, cs = pair(8, 0.1, 0)
        W = np.linspace(-4, 4, 21)
        near(optics.spectrum(H, W, c.a, w), qt.spectrum(HQ, W, cs, a.dag(), a, solver="pi"), 1e-6)
        t = np.linspace(0, 60, 3001)  # and the transform of corr, less its flat part
        C = optics.corr(H, t, c.a.dag, right=c.a, noise=w) - abs(q.steady(H, w, tol=1e-8).mean(c.a)) ** 2
        wf, S = qt.spectrum_correlation_fft(t, C)
        i = np.flatnonzero(abs(wf) < 4)[::9]
        near(optics.spectrum(H, wf[i], c.a, w), S[i], 2e-4)
        near(2 * np.trapezoid(np.exp(-1j * np.outer(wf[i], t)) * C, t).real, S[i], 2e-4)  # the line in the guide

    def test_two_operators(self):  # both halves, t < 0 as <b(0) a(-t)>
        c, A, H, w, *_ = pair(8, 0.1, 0)
        t, s = np.linspace(0, 60, 3001), q.steady(H, w, tol=1e-8)
        flat = s.mean(A.a.dag) * s.mean(c.a)
        late = optics.corr(H, t, A.a.dag, right=c.a, noise=w) - flat
        early = optics.corr(H, t, c.a, left=A.a.dag, noise=w) - flat
        for x in (-1.2, 0, 0.7):
            want = np.trapezoid(late * np.exp(-1j * x * t), t) + np.trapezoid(early * np.exp(1j * x * t), t)
            self.assertLess(abs(optics.spectrum(H, x, c.a, w, b=A.a.dag) - want), 2e-4)

    def test_known(self):
        c, A = q.mode(), q.qubit()
        W = np.linspace(-1, 5, 61)
        near(optics.spectrum(2 * c.n, W, c.a, c.loss(0.4, thermal=0.3)), 0.12 / ((W - 2) ** 2 + 0.04), 1e-4)
        O, p = 100, 10000 / 20001  # Mollow: the lines at 0 and +-O are 3 to 1 high, 1/2 and 3/4 wide to each side
        S = optics.spectrum(O * A.x / 2, [0, O, -O, 0.5, O + 0.75], A.a, A.loss(1))
        near(S / S[0], [1, 1 / 3, 1 / 3, 1 / 2, 1 / 6], 5e-3)
        W = np.linspace(-400, 400, 40001)  # its area is all the light but the part that the drive sends on
        area = np.trapezoid(optics.spectrum(O * A.x / 2, W, A.a, A.loss(1)), W) / (2 * np.pi)
        self.assertAlmostEqual(area, p - (O / (1 + 2 * O**2)) ** 2, 3)
        for E in (0.5, q.sweep([0, 0.5, 1])):  # a laser is all flat
            near(optics.spectrum(c.n + E * (c.a + c.a.dag), [-1, 0, 1, 2], c.a, c.loss(0.5)), 0, 1e-6)
        S = optics.spectrum(c.n + c.x, [0, 1], c.a, c.loss(0.5, thermal=1e-9))  # and a trace of heat under it is seen
        near(S * 1e9, [8 / 17, 8], 1e-3)
        near(optics.spectrum(c.n, [0, 1], c.a, c.loss(1, thermal=8)), [6.4, 32], 1e-5)


class Counts(unittest.TestCase):
    def test_qutip(self):
        c, A, H, w, a, s, HQ, cs = pair(8, 0.1, 0)
        L, seen = qt.liouvillian(HQ, cs), [cs[0], cs[1]]
        rho, W = qt.steadystate(L), [0, 0.7, 2]
        rate, spread, skew = optics.counts(H, w, w[:2], skew=True)
        near(rate, qt.countstat_current(L, rhoss=rho, J_ops=[qt.sprepost(x, x.dag()) for x in seen]), 1e-9)
        I, S, third = qt.countstat_current_noise(L, seen, rhoss=rho)
        near(rate, I, 1e-9)
        near(spread, np.reshape(S, (2, 2)), 1e-9)
        near(skew, np.ravel(third), 1e-9)
        S = qt.countstat_current_noise(L, seen, rhoss=rho, wlist=W)[1]
        near(optics.counts(H, w, w[:2], w=W)[1].real, S, 1e-9)  # QuTiP drops the imaginary part between two pieces
        both = optics.counts(H, w, w[0] + w[1])
        near(both, [rate.sum(), spread.sum()], 1e-12)

    def test_known(self):
        c, A = q.mode(), q.qubit()
        rate, spread = optics.counts(1.3 * A.x / 2, A.loss(1), A.loss(1))  # Mandel: one atom clicks evenly
        self.assertAlmostEqual(rate, 1.69 / 4.38, 9)
        self.assertAlmostEqual(spread / rate, 1 - 6 * 1.69 / 4.38**2, 9)
        near(optics.counts(c.x, c.loss(1), c.loss(1), skew=True), 2, 1e-5)  # a laser: Poisson
        rate, spread = optics.counts(0 * c.n, c.loss(1, thermal=0.5), c.loss(1, thermal=0.5)[0])
        self.assertAlmostEqual(rate, 0.75, 4)
        self.assertGreater(spread, rate)


class Scatter(unittest.TestCase):
    A, t = q.qubit(), np.linspace(0, 8, 81)
    H = 0.5 * np.pi / 0.4 * q.gauss(1, 0.2) * A.x
    HQ = qt.QobjEvo([[0.5 * qt.sigmax(), lambda t: np.pi / 0.4 * np.exp(-((t - 1) ** 2) / 0.08)]])
    s, g = qt.basis(2, 0) * qt.basis(2, 1).dag(), qt.basis(2, 0)

    def chance(self, f, n):
        p = abs(f) ** 2 if np.iscomplexobj(f) else f
        for _ in range(n):
            p = np.trapezoid(p, self.t)
        return p / max(n, 1)

    def test_qutip(self):
        for n in range(3):
            f = optics.scatter(self.H, self.t, self.A.ket(0), self.A.loss(1), n=n)
            self.assertEqual(np.shape(f), (81,) * n)
            want = sc.scattering_probability(self.HQ, self.g, n, [self.s], self.t)
            self.assertAlmostEqual(self.chance(f, n), want, 4)
            if n:
                psi = sc.temporal_scattered_state(self.HQ, self.g, n, [self.s], self.t).full().reshape(f.shape)
                i = np.arange(81) if n == 1 else np.triu_indices(81, 1)  # QuTiP fills t1 < t2 only
                near(f[i], psi[i], 1e-4)

    def test_noise(self):
        fs = [optics.scatter(self.H, self.t, self.A.ket(0), self.A.loss(1), self.A.dephase(0.5), n) for n in range(3)]
        self.assertAlmostEqual(sum(self.chance(f, n) for n, f in enumerate(fs)), 1, 2)  # three photons are rare
        x = q.step(103 * q.ns) - q.step(141 * q.ns)  # with units, a square pulse long before the end
        a = 5 * q.MHz * x * self.A.x, self.t * 1000 * q.ns, self.A.ket(0), self.A.loss(0.2 * q.MHz)
        top = (abs(optics.scatter(*a).val) ** 2).max()
        for n in (1, 2):  # against one photon's chance: a pulse between two times never gives two, but for rounding
            p = optics.scatter(*a, self.A.dephase(1e-6 * q.MHz), n)
            near(abs(optics.scatter(*a, n=n).val) ** 2 / top**n, p.val / top**n, 1e-4)
        x = q.step(1.03) - q.step(1.91)  # next to no noise: the amplitude squared, for pulses of every kind
        for f in (
            3 * x,
            q.data([0, 1, 1.5, 2, 8], [0, 0, 5, 0, 0]),
            3 * q.sin(q.t) ** 2 * (1 - q.step(3)),
            q.gauss(1, 0.2),
        ):
            for n in (0, 1, 2):
                a = self.A.z * 0.3 + f * self.A.x, self.t, self.A.ket(1), self.A.loss(2)
                near(abs(optics.scatter(*a, n=n)) ** 2, optics.scatter(*a, self.A.dephase(1e-9), n), 2e-4)

    def test_what_is_left(self):  # chances count every end, an amplitude only ket(0)
        A, c, t, u = q.qubit(), q.mode(), np.linspace(0, 3, 301), np.linspace(0, 1, 101)
        self.assertAlmostEqual(np.trapezoid(optics.scatter(A.x, t, A.ket(0), A.loss(1), []), t), 0.445, 3)
        p = np.exp(-1)
        self.assertAlmostEqual(np.trapezoid(optics.scatter(c.n, u, c.ket(2), c.loss(1), []), u), 2 * p * (1 - p), 4)

    def test_two_ways(self):
        c, t = q.mode(), np.linspace(0, 10, 11)
        w = [c.loss(0.3), c.loss(0.7)]
        f = optics.scatter(0.4 * c.n, t, c.ket(2), w, n=2)
        want = np.sqrt(2) * np.exp(-(t[:, None] + t) / 2)
        for i, x in enumerate((0.3, 0.7)):
            for j, y in enumerate((0.3, 0.7)):
                near(abs(f[i, :, j]), np.sqrt(x * y) * want, 1e-6)


class Refused(unittest.TestCase):
    def test_messages(self):
        c, A, old = q.mode(), q.qubit(), q.mode()
        w, t, ns = c.loss(1), [0, 1], [0, 1] * q.ns
        hot = 1 * q.GHz * c.n, c.loss(1 * q.MHz, thermal=1)
        for say, f, *a in (
            ("needs noise.*Or give a start", optics.corr, c.n, t, c.n),
            ("for ever.*add noise on A.*Or give a start", optics.g1, c.n + A.n, t, c.a, w),
            ("keep growing.*Or give a start", optics.corr, c.n, t, c.n, None, None, c.gain(1)),
            ("no steady state", optics.g2, q.cos(q.t) * c.n, t, c.a, w),
            ("too dim", optics.g2, c.n, t, c.a, w),
            ("too dim", optics.g2, c.n, [0, 50], c.a, w, c.ket(2)),
            ("o is an operator", optics.corr, c.n, t, 3, None, None, w),
            ("a is an operator", optics.g2, c.n, t, None, w),
            ("no A", optics.corr, c.n, t, A.a, None, None, w),
            ("0 or more", optics.corr, c.n, [-1, 0], c.a, None, None, w),
            ("no unit", optics.corr, hot[0], t, c.a, None, None, hot[1]),
            ("same unit", optics.corr, hot[0], ns, c.a, None, None, hot[1], c.ket(1), 3),
            ("isn't in H", optics.corr, c.n, t, c.a, None, None, old.loss(1), c.ket(1)),
            ("start is a state", optics.corr, c.n, t, c.a, None, None, w, [1]),
            ("no partner", optics.corr, c.a, t, c.a, None, None, w, c.ket(1)),
            ("no steady state|none while", optics.spectrum, q.cos(q.t) * c.n, 1, c.a, w),
            ("needs noise", optics.spectrum, c.n, 1, c.a, None),
            ("w is a frequency", optics.spectrum, c.n, [np.nan], c.a, w),
            ("w has no unit", optics.spectrum, hot[0], 5, c.a, hot[1]),
            ("not in noise", optics.counts, c.n, w, c.loss(2)),
            ("seen is empty", optics.counts, c.n, w, None),
            ("thermal part", optics.scatter, c.n, t, c.ket(1), c.loss(1, thermal=1)),
            ("whole number", optics.scatter, c.n, t, c.ket(1), w, None, -1),
            ("no lists", optics.scatter, [1, 2] * c.n, t, c.ket(1), w),
            ("too many", optics.scatter, c.n, np.linspace(0, 1, 3000), c.ket(1), w, None, 3),
            ("start is a state", optics.scatter, c.n, t, None, w),
            (r"noise=\[\] for the chance", optics.scatter, A.x, t, A.ket(0), A.loss(1)),
            ("in out and in noise", optics.scatter, A.x, t, A.ket(0), A.loss(1), [A.dephase(1), A.loss(1)]),
            ("no partner", optics.scatter, c.a, t, c.ket(1), w),
        ):
            with self.subTest(say):
                self.assertRaisesRegex(PhysicsError, say, f, *a)

    def test_page(self):
        text = PAGE.read_text()
        self.assertEqual(dir(optics), sorted(optics.__all__))
        for name in optics.__all__:
            self.assertIn(f"### `{name}(", text)
        for name in "info channel watch optics bath floquet spins control".split():
            self.assertIn(f"(guide/{name}.md)", (PAGE.parent.parent / "reference.md").read_text())
        for code in re.findall(r"```python run\n(.*?)```", text, re.S):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(code, {})
            want = [x[2:] for x in code.split("# prints\n")[1].splitlines()]
            self.assertEqual(out.getvalue().splitlines(), want)


if __name__ == "__main__":
    unittest.main()
