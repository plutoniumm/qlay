"""QuTiP is the answer key: the same physics through qlay's public API and through QuTiP at tight settings.

A mismatch is a bug in qlay until shown otherwise. Never loosen TOL to pass.
"""

import unittest

import numpy as np
import qutip as qt

import qlay as q
from qlay import _core

TOL = 1e-4
TIGHT = {"atol": 1e-11, "rtol": 1e-10, "nsteps": 10**6}
I2 = qt.qeye(2)


def pad(m, dims, to):
    m = m.reshape(*dims, *dims)
    return np.pad(m, [(0, b - a) for a, b in zip(dims, to)] * 2).reshape(np.prod(to), -1)


def dist(st, want, *parts):
    """Trace distance between a qlay state and a QuTiP one on `parts`, in that order, both padded to the larger size."""
    i = [list(st.parts).index(p) for p in parts]
    v, dims = np.asarray(st.v), [st.dims[k] for k in i]
    v = v.reshape(*st.dims, -1).transpose(*i, len(i)).reshape(-1, v.shape[-1])
    want = want.proj() if want.isket else want
    to = [max(a, b) for a, b in zip(dims, want.dims[0])]
    return abs(np.linalg.eigvalsh(pad(v @ v.conj().T, dims, to) - pad(want.full(), want.dims[0], to))).sum() / 2


def final(H, start, t, c_ops=()):
    return qt.mesolve(H, start, [0, t], list(c_ops), options=TIGHT).final_state


def jc():
    """A driven leaky mode with a qubit, in qlay and in QuTiP."""
    c, A, N = q.mode(), q.qubit(), 25
    a, b = qt.destroy(N) & I2, qt.qeye(N) & qt.destroy(2)
    H = 0.2 * c.n - 0.1 * A.n + 0.5 * (c.a.dag * A.a + c.a * A.a.dag) + 0.3 * (c.a + c.a.dag)
    Hq = 0.2 * a.dag() * a - 0.1 * b.dag() * b + 0.5 * (a.dag() * b + a * b.dag()) + 0.3 * (a + a.dag())
    return c, A, H, [c.loss(0.4), A.loss(0.05)], Hq, [0.4**0.5 * a, 0.05**0.5 * b], qt.basis([N, 2], [0, 1]), a, b


def transmon(EJ, EC, L, T=None):
    """Its lowest L energies and its charge in that basis, from the charge basis. With T, signs follow qlay's levels."""
    n = np.arange(-30, 31)
    e, u = np.linalg.eigh(np.diag(4 * EC * n**2) - EJ / 2 * (np.eye(61, k=1) + np.eye(61, k=-1)))
    Q = u[:, :L].T @ (n[:, None] * u[:, :L])
    if T is not None:  # an energy level's sign is a free choice: take qlay's, read off <k|charge|k+1>
        s = [np.sign(Q[k, k + 1] * (T.ket(k) + T.ket(k + 1)).mean(T.charge)) for k in range(L - 1)]
        Q *= np.outer(*[np.cumprod([1, *s])] * 2)
    return e[:L] - e[0], Q


class Run(unittest.TestCase):
    """The final state of q.run against qt.mesolve."""

    def near(self, st, want, *parts):
        self.assertLess(dist(st, want, *parts), TOL)

    def test_driven_mode_qubit(self):
        c, A, H, noise, Hq, L, start, *_ = jc()
        self.near(q.run(H, 6, start=A.ket(1), noise=noise).last, final(Hq, start, 6, L), c, A)

    def test_kerr_cat(self):
        c, a = q.mode(), qt.destroy(40)
        r = q.run(-1 * c.a.dag**2 * c.a**2 + 1.5 * (c.a.dag**2 + c.a**2), 2, noise=c.loss(0.05))
        want = final(-(a.dag() ** 2) * a**2 + 1.5 * (a.dag() ** 2 + a**2), qt.basis(40, 0), 2, [0.05**0.5 * a])
        self.near(r.last, want, c)

    def test_two_photon_loss(self):
        c, a = q.mode(), qt.destroy(40)
        r = q.run(0, 2, start=c.coherent(2), noise=q.jump(c.a**2, 0.5))
        self.near(r.last, final(0 * a, qt.coherent(40, 2, method="analytic"), 2, [0.5**0.5 * a**2]), c)

    def test_warm_mode(self):
        c, a = q.mode(), qt.destroy(40)
        r = q.run(0.5 * c.n, 4, start=c.coherent(1.5), noise=c.loss(0.3, thermal=0.4))
        L = [(0.3 * 1.4) ** 0.5 * a, (0.3 * 0.4) ** 0.5 * a.dag()]
        self.near(r.last, final(0.5 * a.dag() * a, qt.coherent(40, 1.5, method="analytic"), 4, L), c)

    def test_transmon_mode(self):
        T, c, L, N = q.transmon(20, 0.25), q.mode(), 10, 12
        e, Q = transmon(20, 0.25, L, T)
        H = T.H + 5.8 * c.n + 0.05 * T.charge * (c.a + c.a.dag) + 0.05 * q.cos(6 * q.t) * T.charge
        r = q.run(H, 10, noise=[T.loss(0.02), c.loss(0.05)])
        a, Qq = qt.qeye(L) & qt.destroy(N), qt.Qobj(Q) & qt.qeye(N)
        Hq = (qt.Qobj(np.diag(e)) & qt.qeye(N)) + 5.8 * a.dag() * a + 0.05 * Qq * (a + a.dag())
        loss = [0.02**0.5 * qt.destroy(L) & qt.qeye(N), 0.05**0.5 * a]  # a transmon's a is a mode's a, by level
        want = final([Hq, [0.05 * Qq, lambda t: np.cos(6 * t)]], qt.basis([L, N], [0, 0]), 10, loss)
        self.near(r.last, want, T, c)

    def test_spin_chain(self):
        s = [q.qubit() for _ in range(4)]
        H = sum(0.5 * (u.x * w.x + u.y * w.y) + 0.3 * u.z * w.z for u, w in zip(s, s[1:]))
        H = H + sum(0.1 * (k + 1) * u.z for k, u in enumerate(s))
        r = q.run(H, 5, start=s[0].ket(1), noise=[u.dephase(0.1) for u in s])
        o = lambda m, k: qt.tensor([m if j == k else I2 for j in range(4)])  # noqa: E731
        x, y, z = qt.sigmax(), qt.sigmay(), qt.sigmaz()
        Hq = sum(0.5 * (o(x, k) * o(x, k + 1) + o(y, k) * o(y, k + 1)) + 0.3 * o(z, k) * o(z, k + 1) for k in range(3))
        Hq += sum(0.1 * (k + 1) * o(z, k) for k in range(4))
        L = [0.2**0.5 * o(qt.num(2), k) for k in range(4)]
        self.near(r.last, final(Hq, qt.basis([2] * 4, [1, 0, 0, 0]), 5, L), *s)

    def test_loss_in_time(self):
        c, a = q.mode(), qt.destroy(30)
        r = q.run(0.3 * c.n, 4, start=c.coherent(2), noise=c.loss(0.4 * (1 + 0.5 * q.sin(0.8 * q.t))))
        L = [qt.QobjEvo([a, lambda t: (0.4 * (1 + 0.5 * np.sin(0.8 * t))) ** 0.5])]
        self.near(r.last, final(0.3 * a.dag() * a, qt.coherent(30, 2, method="analytic"), 4, L), c)

    def test_fermions(self):
        f, g = q.fermion(), q.fermion()
        H = 0.4 * f.n + 0.1 * g.n + 0.5 * (f.a.dag * g.a + g.a.dag * f.a) + 0.3 * (f.a * g.a + g.a.dag * f.a.dag)
        rho = np.diag([0, 0, 0.5, 0.5])  # half |10>, half |11>: hopping acts on one, pairing on the other
        r = q.run(H, 5, start=q.state(rho, f, g), noise=q.jump(g.a, 0.2))
        fa, ga = qt.destroy(2) & I2, qt.sigmaz() & qt.destroy(2)
        Hq = 0.4 * fa.dag() * fa + 0.1 * ga.dag() * ga + 0.5 * (fa.dag() * ga + ga.dag() * fa)
        Hq += 0.3 * (fa * ga + ga.dag() * fa.dag())
        self.assertEqual(list(r.last.parts), [f, g])  # the signs between fermions follow this order
        self.near(r.last, final(Hq, qt.Qobj(rho, dims=[[2, 2], [2, 2]]), 5, [0.2**0.5 * ga]), f, g)

    def test_pulse(self):
        A, ts, s = q.qubit(), np.linspace(0, 10, 201), 1.2
        pulse = lambda t: np.pi / (s * (2 * np.pi) ** 0.5) * np.exp(-((t - 5) ** 2) / (2 * s**2))  # noqa: E731
        r = q.run(0.2 * A.z + 0.5 * q.data(ts, pulse(ts)) * A.x, 10, noise=A.noise(30, 20))
        b = qt.destroy(2)
        L = [(1 / 30) ** 0.5 * b, (2 * (1 / 20 - 1 / 60)) ** 0.5 * b.dag() * b]
        self.near(r.last, final([0.2 * qt.sigmaz(), [0.5 * qt.sigmax(), pulse]], qt.basis(2, 0), 10, L), A)


class Others(unittest.TestCase):
    """steady, propagator, eig, random runs and the GPU."""

    def test_steady(self):
        c, A, H, noise, Hq, L, *_ = jc()
        self.assertLess(dist(q.steady(H, noise), qt.steadystate(Hq, L), c, A), TOL)

    def test_propagator(self):
        A, S = q.qubit(), q.spin(1)
        H = 0.7 * A.z + 0.3 * S.jz + 0.4 * A.x * S.jx + 0.5 * q.cos(1.3 * q.t) * A.x
        x, z = qt.sigmax() & qt.qeye(3), qt.sigmaz() & qt.qeye(3)
        Hq = 0.7 * z + 0.3 * (I2 & qt.jmat(1, "z")) + 0.4 * x * (I2 & qt.jmat(1, "x"))
        U, Uq = q.propagator(H, 3), qt.propagator([Hq, [0.5 * x, lambda t: np.cos(1.3 * t)]], 3, options=TIGHT)
        psi = [1, 1j] @ np.random.default_rng(0).normal(size=(2, 6))
        for v in [*np.eye(6), psi / np.linalg.norm(psi)]:  # every column, then their phases
            want = qt.Qobj(Uq.full() @ v, dims=[[2, 3], [1]])
            self.assertLess(dist(U * q.state(v, A, S), want, A, S), TOL)

    def test_eig(self):
        np.testing.assert_allclose(q.eig(q.transmon(20, 0.25).H, k=5), transmon(20, 0.25, 5)[0], atol=TOL)
        c, A, a, b = q.mode(), q.qubit(), qt.destroy(30) & I2, qt.qeye(30) & qt.destroy(2)
        H = 0.2 * c.n + 0.25 * A.n + 0.1 * (c.a.dag * A.a + c.a * A.a.dag)
        Hq = 0.2 * a.dag() * a + 0.25 * b.dag() * b + 0.1 * (a.dag() * b + a * b.dag())
        np.testing.assert_allclose(q.eig(H, k=6), Hq.eigenenergies()[:6], atol=TOL)
        s = [q.spin(0.5) for _ in range(4)]  # open Heisenberg chain, one ground state
        j = lambda k, m: qt.tensor([qt.jmat(0.5, m) if i == k else I2 for i in range(4)])  # noqa: E731
        e, st = q.eig(sum(u.jx * w.jx + u.jy * w.jy + u.jz * w.jz for u, w in zip(s, s[1:])), k=4, states=True)
        want, u = sum(j(k, m) * j(k + 1, m) for k in range(3) for m in "xyz").eigenstates()
        np.testing.assert_allclose(e, want[:4], atol=TOL)
        self.assertLess(dist(st[0], u[0], *s), TOL)

    def test_jump(self):
        """Ten seeds of 200 random runs: their average is within 5 error bars of the exact one at every time."""
        c, A, H, noise, Hq, L, start, a, b = jc()
        ts = np.linspace(0, 6, 7)
        rs = [q.run(H, ts, start=A.ket(1), noise=noise, method="jump", shots=200, seed=k) for k in range(10)]
        m = np.array([[r.mean(c.n), r.mean(A.n)] for r in rs])
        want = qt.mesolve(Hq, start, ts, L, e_ops=[a.dag() * a, b.dag() * b], options=TIGHT).expect
        sem = m.std(0, ddof=1) / 10**0.5
        self.assertTrue((abs(m.mean(0) - np.array(want)) <= 5 * sem + 1e-6).all(), (m.mean(0) - want, sem))

    def test_gpu(self):
        if not _core.device()["kind"]:
            self.skipTest("no GPU: " + _core.device()["note"])
        c, A, H, noise, *_ = jc()
        cpu, gpu = (q.run(H, 6, start=A.ket(1), noise=noise, device=d).last for d in ("cpu", "gpu"))
        v = np.asarray(cpu.v)
        self.assertLess(dist(gpu, qt.Qobj(v @ v.conj().T, dims=[list(cpu.dims)] * 2), *cpu.parts), TOL)


if __name__ == "__main__":
    unittest.main()
