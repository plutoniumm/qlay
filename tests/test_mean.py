"""q.mean(o) in H and in rates, against scipy on the nonlinear equation, exact answers and QuTiP. docs/contract.md
section 8."""

import unittest

import numpy as np
import qutip as qt
from scipy.integrate import solve_ivp

import qlay as q
from qlay import PhysicsError, floquet, optics

c, d, A, B = q.mode("c"), q.mode("d"), q.qubit("A"), q.qubit("B")
T = np.linspace(0, 4, 5)
FINE = dict(rtol=1e-11, atol=1e-12, method="DOP853")


def solve(H, rho, ts, jumps=()):
    """d rho/dt = -i[H(t, rho), rho] and the jumps, with scipy: rho at each of ts."""

    def move(t, y):
        r = y.reshape(rho.shape)
        h = H(t, r) - 0.5j * sum((L.conj().T @ L for L in jumps), 0 * r)
        return (-1j * (h @ r - r @ h.conj().T) + sum(L @ r @ L.conj().T for L in jumps)).ravel()

    return solve_ivp(move, (ts[0], ts[-1]), rho.astype(complex).ravel(), t_eval=ts, **FINE).y.T.reshape(-1, *rho.shape)


def far(x, y):
    """The trace distance of two density matrices of one mode or spin, of any two sizes."""
    n = max(len(x), len(y))
    x, y = (np.pad(m, (0, n - len(m))) for m in (x, y))
    return abs(np.linalg.eigvalsh(x - y)).sum() / 2


class MeanField(unittest.TestCase):
    def test_kerr(self):  # U mean(n) n, driven: against scipy and QuTiP
        U, rho = 0.5, c.coherent(1).rho
        D = len(rho)
        a = np.diag(np.arange(1, D) ** 0.5, 1)
        n = a.T @ a
        H = U * q.mean(c.n) * c.n + 0.4 * (c.a + c.a.dag)
        b = qt.destroy(D)
        Hq = qt.QobjEvo(
            [0.4 * (b + b.dag()), [b.dag() * b, lambda t, e: U * e]],
            args={"e": qt.MESolver.ExpectFeedback(b.dag() * b)},
        )
        for k in (0, 0.3):
            r = q.run(H, T, start=c.coherent(1), noise=c.loss(k) if k else None)
            ref = solve(lambda t, r: U * np.trace(n @ r).real * n + 0.4 * (a + a.T), rho, T, [k**0.5 * a])
            self.assertLess(max(far(s.rho, y) for s, y in zip(r.states, ref)), r.err)
            self.assertLess(r.err, 1e-4)
            opts = {"progress_bar": "", "rtol": 1e-9, "atol": 1e-11, "nsteps": 10**5}
            s = qt.mesolve(Hq, qt.Qobj(rho), T, [k**0.5 * b] if k else [], e_ops=[b.dag() * b], options=opts)
            np.testing.assert_allclose(r.mean(c.n), s.expect[0], atol=1e-4)

    def test_light(self):  # g (mean(a) a† + mean(a†) a) turns mean(a) at g: exact, in any unit, with loss
        for u in (1, q.GHz / (2 * np.pi)):
            g, k, t = 0.8 * u, 0.3 * u, T / u
            H = g * (q.mean(c.a) * c.a.dag + q.mean(c.a.dag) * c.a)
            r = q.run(H, t, start=c.coherent(1.5), noise=c.loss(k))
            np.testing.assert_allclose(r.mean(c.a), 1.5 * np.exp((-0.8j - 0.15) * T), atol=1e-4)

    def test_sweep(self):
        H = lambda U, e: U * q.mean(c.n) * c.n + e * c.x  # noqa: E731
        r = q.run(H(q.sweep([0.2, 1]), q.sweep([0, 0.3, 0.5])), T, start=c.coherent(1))
        self.assertEqual((r.mean(c.n).shape, r.err.shape), ((2, 3, 5), (2, 3)))
        one = q.run(H(1, 0.5), T, start=c.coherent(1))
        np.testing.assert_allclose(r.mean(c.n)[1, 2], one.mean(c.n), atol=1e-4)
        r = q.run(H(0.5, 0.3), T, start=c.coherent([0, 1, 2]))
        np.testing.assert_allclose(r[2].mean(c.n), q.run(H(0.5, 0.3), T, start=c.coherent(2)).mean(c.n), atol=2e-4)

    def test_unstable(self):  # near the top of its hill a small error grows: r.err says so, and the run goes finer
        S = q.spin(2, "S")
        jz, jx = S.jz.matrix(), S.jx.matrix()
        for away in (0.1, 1e-3):
            start = S.coherent(np.pi / 2 + away, 0)
            r = q.run(3 * q.mean(S.jz) * S.jz + S.jx, [0, 3, 8], start=start)
            ref = solve(lambda t, r: 3 * np.trace(jz @ r).real * jz + jx, start.rho, [0, 3, 8])
            self.assertLess(max(far(s.rho, y) for s, y in zip(r.states, ref)), r.err)
            self.assertLess(r.err, 1e-4)

    def test_pairs(self):  # fermions: g mean(pair) pair†, from a mixed state of them, the parts in both orders
        f, g, h = q.fermion("f"), q.fermion("g"), q.fermion("h")
        up, D = g.a.dag * f.a.dag, q.mean(f.a * g.a)
        H = -0.8 * (D * up + q.mean(up) * f.a * g.a) + 0.3 * f.n + 0.2 * g.n
        turn = q.exp(0.4 * (up - up.dag))
        a = np.diag([1.0], 1)
        F, G = np.kron(a, np.eye(2)), np.kron(np.diag([1, -1]), a)
        P, n = F @ G, 0.3 * F.T @ F + 0.2 * G.T @ G
        rho = (turn * (f.ket(0) * g.ket(0))).rho
        ref = solve(lambda t, r: n - 0.8 * (np.trace(P @ r) * P.T + np.trace(P.T @ r) * P), rho, T)
        want = [np.trace(P @ y) for y in ref]
        for start in (f.ket(0) * g.ket(0), h.ket(1) * g.ket(0) * f.ket(0)):
            r = q.run(H, T, start=turn * start)
            np.testing.assert_allclose(r.mean(f.a * g.a), want, atol=1e-4)

    def test_functions_and_pulses(self):
        z, x, n = np.diag([1, -1]), np.array([[0, 1], [1, 0]]), np.diag([0, 1])
        start = A.ry(0.4) * A.ket(0)
        r = q.run(q.cos(3 * q.mean(A.x)) * A.z + A.x, T, start=start)
        ref = solve(lambda t, r: np.cos(3 * np.trace(x @ r).real) * z + x, start.rho, T)
        np.testing.assert_allclose(r.mean(A.n), ref[:, 1, 1].real, atol=1e-4)
        r = q.run((q.step(1) - q.step(3)) * (1 + q.mean(A.n)) * A.x, [0, 5])  # a pulse between the only two times
        ref = solve(lambda t, r: (1 + np.trace(n @ r).real) * x, A.ket(0).rho, [0, 2])
        self.assertAlmostEqual(r.mean(A.n)[-1], ref[-1, 1, 1].real, 4)

    def test_rates(self):
        r = q.run(0, T, start=A.ket(1), noise=A.loss(0.5) * (1 + 2 * q.mean(A.n)))
        ref = solve_ivp(lambda t, n: -0.5 * (1 + 2 * n) * n, (0, 4), [1.0], t_eval=T, **FINE).y[0]
        np.testing.assert_allclose(r.mean(A.n), ref, atol=1e-4)
        for k, want in ((-1 - 0 * q.sin(q.t), np.exp(-2)), (-1 * q.mean(A.n), 5**-0.5)):  # n' = -n/2 and -n^3/2
            for loss in (A.loss(0.5), A.homodyne(0.5)):  # two numbers below 0 make a rate above it
                r = q.run(0, [0, 4], start=A.ket(1), noise=loss * k * k)
                self.assertAlmostEqual(r.mean(A.n)[-1], want, 4)
        r = q.run(0, [0, 3], start=A.ket(1), noise=A.loss(q.step(1) - q.step(2)) * q.mean(A.n))  # n' = -n^2, 1 to 2
        np.testing.assert_allclose(r.mean(A.n), [1, 0.5], atol=1e-4)
        n, x = q.mean(A.n), q.mean(A.x * A.x)
        for k in (1 - n, 1 - x, 0.1 + n - n - 0.1, (0.3 + n) - n - 0.1 - 0.2):  # 0, but for rounding
            r = q.run(0.5 * A.z, T, start=A.ket(1), noise=q.jump(A.a, k))
            np.testing.assert_allclose(r.mean(A.n), 1, atol=1e-7)
        with self.assertRaisesRegex(PhysicsError, "rate.*0 or more.*at t = 0.8"):  # mean(z) passes 0 there
            q.run(A.x, 5, noise=A.loss(0.3) * q.mean(A.z))

    def test_go_on(self):  # a run goes on from another, and one with only its last state kept agrees
        H = q.mean(B.z) * A.z + q.mean(A.z) * B.z + 0.7 * A.x + 0.4 * B.x
        start, noise = B.ket(0) * A.ket(0), A.loss(0.2)
        r = q.run(H, [0, 1, 3], start=start, noise=noise)
        on = q.run(H, 2, start=q.run(H, 1, start=start, noise=noise), noise=noise)
        np.testing.assert_allclose(on.mean(A.n)[-1], r.mean(A.n)[-1], atol=2e-4)
        self.assertEqual(q.run(H, 0, start=start).mean(A.n), 0)

    def test_refused(self):
        H, k = q.mean(A.n) * A.x, A.loss(1)
        for f in (
            lambda: q.run(H, 1, noise=k, method="jump"),
            lambda: q.run(H, 1, detect=A.count(1)),
            lambda: q.run(A.x, 1, track=H),
            lambda: q.steady(H, k),
            lambda: q.steady(A.x, A.loss(1) * q.mean(A.n)),
            lambda: q.eig(H),
            lambda: q.propagator(H, 1),
            lambda: floquet.run(H * q.cos(q.t), 10, T=2 * np.pi),
            lambda: optics.corr(H, [0, 1], A.a, right=A.a.dag, noise=k),
        ):
            self.assertRaisesRegex(PhysicsError, r"q\.mean\(o\) follows the state", f)
        for o in (3, A.ket(0), q.t):
            self.assertRaisesRegex(PhysicsError, "takes an operator", q.mean, o)
        for H in (1j * q.mean(c.n) * c.n, q.mean(c.a) * c.n, q.mean(c.a) * c.a.dag):
            self.assertRaisesRegex(PhysicsError, "real energies", q.run, H, 1, start=c.coherent(1))
        self.assertRaisesRegex(PhysicsError, "too fast.*1 / q.mean", q.run, 1 / q.mean(c.n) * c.n + c.x, 1)


if __name__ == "__main__":
    unittest.main()
