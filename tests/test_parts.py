import unittest

import numpy as np
from scipy.linalg import expm

from qlay import _core
from qlay.check import PhysicsError
from qlay.fn import gauss, sweeps, t
from qlay.gates import cx, cz, swap
from qlay.low import mat, prog
from qlay.op import exp, jump
from qlay.parts import fermion, mode, qubit, qudit, spin, transmon
from qlay.units import MHz, GHz, mK, ns, split, us


def near(a, b, d=(3, 12)):
    x = a - b
    for k in d:
        m = mat(x, x.parts, [p.dim or k for p in x.parts])
        np.testing.assert_allclose(m, 0, atol=1e-9)


def flow(H, noise, track, parts, v0, t):
    dims = [p.dim for p in parts]
    p = prog(H, noise, track, parts, dims, dims, [])
    out = _core.flow(p, np.asarray(v0, "<c16").tobytes(), 1, np.asarray(t, "<f8").tobytes(), 1e-8, False, "cpu")
    return np.frombuffer(out["mean"], "<c16").reshape(len(t), len(track)).real.T


class TestParts(unittest.TestCase):
    def test_physics(self):
        c, A, S = mode(), qubit(), spin(3 / 2)
        near(c.x * c.p - c.p * c.x, 1j)  # on every level
        near(c.n, c.a.dag * c.a)
        near(A.x * A.y, 1j * A.z)
        near(A.z, 1 - 2 * A.n)
        near(S.jx * S.jy - S.jy * S.jx, 1j * S.jz)
        near(S.jp, S.jx + 1j * S.jy)
        near(S.jx * S.jx + S.jy * S.jy + S.jz * S.jz, 15 / 4)
        f, g = fermion(), fermion()
        near(f.a * g.a + g.a * f.a, 0)
        near(f.a * g.a.dag + g.a.dag * f.a, 0)
        near(f.a * f.a.dag + f.a.dag * f.a, 1)
        near(g.a * g.a.dag + g.a.dag * g.a, 1)
        near(qudit(3).a ** 3, 0)
        for bad in (0.7, [0.5, 1]):
            with self.assertRaises(PhysicsError):
                spin(bad)

    def test_states(self):
        c, A = mode(), qubit()
        self.assertAlmostEqual(c.coherent(2).mean(c.n), 4, 6)
        self.assertAlmostEqual(c.ket(3).mean(c.n), 3, 9)
        self.assertAlmostEqual((c.D(2) * c.ket(0)).mean(c.n), 4, 6)
        self.assertAlmostEqual((c.S(0.5) * c.ket(0)).var(c.x), np.exp(-1) / 2, 6)
        self.assertAlmostEqual(c.thermal(0.5).mean(c.n), 0.5, 6)
        self.assertAlmostEqual(c.thermal(T=20 * mK, w=1 * GHz).mean(c.n), 0.0998, 3)
        self.assertAlmostEqual(A.ket(1).mean(A.z), -1, 9)
        self.assertAlmostEqual(A.thermal(1).mean(A.n), 1 / 3, 9)  # as loss(k, thermal=1) leaves it
        s = spin(1)
        self.assertAlmostEqual(s.ket(0).mean(s.jz), 1, 9)  # index 0 is m = +j
        self.assertGreater(A.thermal(T=-20 * mK, w=5 * GHz).mean(A.n), 0.99)  # a temperature may be negative on a qubit
        for bad in (
            lambda: A.ket(2),
            lambda: c.ket(-1),
            lambda: c.thermal(-0.1),
            lambda: A.thermal(-2),
            lambda: c.thermal(T=1, w=0),
            lambda: mode(dim=10).coherent(5),
            lambda: c.thermal(20 * mK),  # a temperature given as nth
            lambda: c.coherent(2 * GHz),
            lambda: c.thermal(1000),  # past the size limit, refused before the memory is taken
            lambda: c.coherent(100),
        ):
            with self.assertRaises(PhysicsError):
                bad()
        mode(dim=60).coherent(5)

    def test_swept_states(self):
        c, A = mode(), qubit()
        np.testing.assert_allclose(c.coherent([0, 1, 2]).mean(c.n), [0, 1, 4], atol=1e-9)
        np.testing.assert_allclose(c.thermal([0.1, 0.5]).mean(c.n), [0.1, 0.5], atol=1e-9)
        np.testing.assert_allclose((A.rx([0, np.pi / 2, np.pi]) * A.ket(0)).mean(A.z), [1, 0, -1], atol=1e-12)
        with self.assertRaises(PhysicsError):
            c.coherent(t)

    def test_gates(self):
        A, B = qubit(), qubit()
        bell = cx(A, B) * A.h * (A.ket(0) * B.ket(0))
        self.assertEqual(set(bell.measure(shots=100)), {"00", "11"})
        near(A.rx(np.pi), -1j * A.x)
        near(A.ry(np.pi), -1j * A.y)
        near(A.rz(np.pi), -1j * A.z)
        near(A.h * A.h, 1)
        near(A.s * A.s, A.z)
        near(A.t * A.t, A.s)
        near(swap(A, B) * A.x, B.x * swap(A, B))
        near(cz(A, B), A.h * cx(B, A) * A.h)  # B controls, A is turned by h on both sides
        c = mode()
        m = mat(c.D(0.5j), [c], [40])
        np.testing.assert_allclose(mat(c.D(0.5j), [c], [10]), m[:10, :10], atol=1e-12)  # the cut rule
        np.testing.assert_allclose(m[:, :10].conj().T @ m[:, :10], np.eye(10), atol=1e-9)
        v = c.coherent(0.5j).v[:, 0]
        np.testing.assert_allclose(m[: len(v), 0], v, atol=1e-9)
        near(c.D(1j).dag * c.a * c.D(1j), c.a + 1j, d=(6,))
        for bad in (
            lambda: c.D([1, 2]),
            lambda: c.S(t),
            lambda: c.D(1 * GHz),
            lambda: cx(A, c),
            lambda: swap(A, qudit(3)),
        ):
            with self.assertRaises(PhysicsError):
                bad()
        self.assertRaisesRegex(PhysicsError, "cx needs two different parts", cx, A, A)

    def test_transmon(self):
        T = transmon(20, 0.25)
        e = np.linalg.eigvalsh(mat(T.H, [T], [T.dim]))
        self.assertAlmostEqual(e[0], 0, 9)
        self.assertAlmostEqual(e[1] - e[0], 6.063, 3)
        self.assertAlmostEqual(e[2] - e[1], 5.786, 3)
        # swept EJ gives a swept H on one axis
        S = transmon([18, 20], 0.25)
        H = S.H
        sw = sweeps(*[t.c for t in H.terms])
        self.assertEqual(len(sw), 1)
        e = np.frombuffer(_core.eig(prog(H, [], [], [S], [S.dim], [S.dim], sw), 2, 1e-9)["e"], "<f8").reshape(2, 2)
        self.assertAlmostEqual(e[1, 1] - e[1, 0], 6.063, 3)
        U = transmon(18, 0.25)
        g = np.linalg.eigvalsh(mat(U.H, [U], [U.dim]))
        self.assertAlmostEqual(e[0, 1] - e[0, 0], g[1] - g[0], 9)
        np.testing.assert_allclose(mat(S.H, [S], [S.dim])[1], mat(T.H, [T], [T.dim]), atol=1e-9)
        q = mat(T.charge, [T], [T.dim])
        np.testing.assert_allclose(mat(S.charge, [S], [S.dim])[1], q, atol=1e-9)  # signs fixed the same way
        self.assertGreater(q[0, 1], 0.5)
        np.testing.assert_allclose(q, q.T, atol=1e-12)
        rho = T.thermal(0.1).v @ T.thermal(0.1).v.T
        self.assertAlmostEqual(rho[1, 1] / rho[0, 0], 0.1 / 1.1, 9)  # where loss(k, thermal=0.1) settles
        self.assertAlmostEqual(rho[2, 2] / rho[1, 1], 0.1 / 1.1, 9)
        P1, P2 = transmon(20, 0.25, ng=35.3), transmon(20, 0.25, ng=0.3)
        np.testing.assert_allclose(mat(P1.H, [P1], [10]), mat(P2.H, [P2], [10]), atol=1e-9)  # H repeats in ng
        D = transmon(5e4, 1)
        e = np.linalg.eigvalsh(mat(D.H, [D], [10]))
        self.assertAlmostEqual(e[1] - e[0], 631.4539, 3)  # deep well: a wider charge basis
        self.assertAlmostEqual(e[9] - e[0], 5646.7516, 3)
        with self.assertWarns(UserWarning):
            transmon(4, 0.25)
        for bad in ((0, 0.25), (20, 0), (20, -1)):
            with self.assertRaises(PhysicsError):
                transmon(*bad)

    def test_noise(self):
        A, T1, T2 = qubit(), 10.0, 8.0
        ts = np.linspace(0, 20, 11)
        n, x = flow(0 * A.n, A.noise(T1, T2), [A.n, A.x], [A], [[0], [1]], ts)
        np.testing.assert_allclose(n, np.exp(-ts / T1), atol=1e-6)
        n, x = flow(0 * A.n, A.noise(T1, T2), [A.n, A.x], [A], [[2**-0.5], [2**-0.5]], ts)
        np.testing.assert_allclose(x, np.exp(-ts / T2), atol=1e-6)
        c = mode(dim=8)
        (n,) = flow(0 * c.n, c.loss(0.5), [c.n], [c], np.eye(8)[:, [3]], ts)
        np.testing.assert_allclose(n, 3 * np.exp(-0.5 * ts), atol=1e-6)
        (n,) = flow(0 * c.n, c.loss(0.5, thermal=0.2) + c.dephase(1), [c.n], [c], np.eye(8)[:, [0]], ts)
        np.testing.assert_allclose(n[-1], 0.2, atol=1e-3)  # the bath's thermal quanta
        A.noise(80 * us, 160 * us)
        for L in (c.loss(1, thermal=[0.1, 0.5]), c.loss([1, 2], thermal=0.5), A.noise([10, 20], 15)):
            self.assertEqual(len(sweeps(*[x.c for o in L for x in o.terms])), 1)  # one list typed, one sweep
        for bad in (lambda: A.noise(1, 3), lambda: A.loss(-1), lambda: c.loss(1, thermal=-1)):
            with self.assertRaises(PhysicsError):
                bad()

    def test_names(self):
        self.assertEqual(mode("a"), mode("a"))
        self.assertNotEqual(mode(), mode())
        self.assertNotEqual(mode("a"), qubit("a"))

    def test_hunt_noise(self):
        A = qubit()
        self.assertAlmostEqual(A.thermal(T=-0.1 * mK, w=5 * GHz).mean(A.n), 1)  # all turned over, no overflow
        self.assertRaisesRegex(PhysicsError, "counts quanta", A.loss, 0.1, 20 * mK)
        self.assertRaisesRegex(PhysicsError, "q.op", jump, np.array([[0, 1], [0, 0]]), 0.1)
        self.assertRaisesRegex(PhysicsError, "takes a number", A.loss, "0.1")

    def test_hunt_circuits_chains(self):  # plain messages and lists
        A, S = qubit(), spin(0.5)
        self.assertRaisesRegex(PhysicsError, "q.jump", S.loss, 0.1)
        self.assertRaisesRegex(PhysicsError, "as a number", spin, "1/2")
        self.assertRaisesRegex(PhysicsError, "same unit", gauss, 20 * ns, 5)
        self.assertRaisesRegex(PhysicsError, "takes a rate", A.dephase, 20 * us)
        self.assertRaisesRegex(PhysicsError, "no unit", A.rx, 1 * MHz)
        self.assertRaisesRegex(PhysicsError, "same kind of unit", transmon, 20 * GHz, 0.25)
        self.assertRaisesRegex(PhysicsError, "has no unit", transmon(20, 0.25).thermal, T=50 * mK)
        self.assertEqual((0.0 * A.z + GHz * A.x).matrix().dim, (-1, 0))  # nothing needs no unit
        np.testing.assert_allclose(split(range(0, 30, 10) * ns)[0], [0, 1e-8, 2e-8])
        J = [0.5, 1.0]  # one list object, used on every bond, is one sweep
        self.assertEqual(len(sweeps(*(x.c for x in (J * A.z + J * A.x + [1, 2] * (A.z + A.x)).terms[:2]))), 1)

    def test_light(self):  # a gate acts on a state by steps of its generator, with no matrix
        a, b, c = mode("a"), mode("b"), mode()
        BS = exp(-1j * (a.a.dag * b.a + a.a * b.a.dag) * np.pi / 4)
        self.assertAlmostEqual((BS * (a.ket(1) * b.ket(1))).mean(a.n * b.n), 0)  # Hong-Ou-Mandel
        self.assertAlmostEqual((BS * (a.ket(3) * b.ket(2))).mean(a.n), 2.5)
        self.assertAlmostEqual((BS * (a.coherent(1.5) * b.ket(0))).mean(b.a), -1.5j / 2**0.5, 9)
        tms = exp(0.6 * (a.a.dag * b.a.dag - a.a * b.a)) * (a.ket(0) * b.ket(0))
        self.assertAlmostEqual(tms.mean(a.n), np.sinh(0.6) ** 2, 9)
        self.assertAlmostEqual((c.S(1.4) * c.ket(0)).var(c.x), np.exp(-2.8) / 2, 7)
        self.assertRaisesRegex(PhysicsError, "needs about 40 levels", mode(dim=10).thermal, 3)
        H, N = 0.2 * c.n * c.n + 0.4 * (c.a + c.a.dag), 60  # a Kerr gate, which settles through eigh
        v = c.coherent(1).v[:, 0]
        want = expm(-4j * mat(H, [c], [N])) @ np.pad(v, (0, N - len(v)))
        self.assertAlmostEqual((exp(-4j * H) * c.coherent(1)).mean(c.n), want.conj() @ (np.arange(N) * want), 7)
        self.assertEqual(mat(exp(-4j * H), [c], [10]).shape, (10, 10))
        self.assertEqual(c.coherent(1).wigner(c, 0, 0).shape, (1, 1))
        self.assertRaisesRegex(PhysicsError, "goes first", lambda: a.ket(1) * b.a)


if __name__ == "__main__":
    unittest.main()
