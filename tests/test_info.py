"""qlay.info against QuTiP, known answers, and the inputs it must refuse."""

import contextlib
import io
import re
import time
import unittest
from pathlib import Path

import numpy as np
import qutip
from scipy.linalg import sqrtm

import qlay as q
from qlay import PhysicsError, info, spins
from tests.test_spins import copies

A, B, C = q.qubit(name="A"), q.qudit(3, name="B"), q.qubit(name="C")
f, g, h = q.fermion(name="f"), q.fermion(name="g"), q.fermion(name="h")
c, d = q.mode(name="c"), q.mode(name="d")
ABC = (A, B, C)
bell = q.cx(A, C) * A.h * (A.ket(0) * C.ket(0))
GHZ = 0 * A.z + 1  # the identity, to name a part


def qu(s, *parts):
    """s as a QuTiP density matrix with its parts in this order."""
    dims = [s.dims[s.parts.index(p)] for p in parts]
    v = s._to(parts, dims)[0]
    return qutip.Qobj(v @ v.conj().T, dims=[dims, dims])


def pairs(sc, **kw):
    """Mixed, pure, full and thin states on A B C, the second one with its parts in another order."""
    for i, (r, k) in enumerate([(1, 1), (1, 4), (3, 5), (12, 12), (2, 12)]):
        yield info.random(A, B, C, rank=r, seed=i), info.random(C, A, B, rank=k, seed=i + 50)


class Alike(unittest.TestCase):
    def test_qutip(self):
        for s, t in pairs(self):
            S, T = qu(s, *ABC), qu(t, *ABC)
            self.assertAlmostEqual(info.fidelity(s, t), qutip.fidelity(S, T) ** 2, 7)
            self.assertAlmostEqual(info.fidelity(s, t), info.fidelity(t, s), 13)
            x = (S - T).full()
            e = np.linalg.eigvalsh(x)
            self.assertAlmostEqual(info.distance(s, t), abs(e).sum() / 2, 13)
            self.assertAlmostEqual(info.distance(s, t), qutip.tracedist(S, T), 6)
            self.assertAlmostEqual(info.distance(s, t, "hilbert") ** 2, qutip.hilbert_dist(S, T), 13)
            self.assertAlmostEqual(info.distance(s, t, "bures"), qutip.bures_dist(S, T), 6)
            self.assertAlmostEqual(info.distance(s, t, "angle"), qutip.bures_angle(S, T), 6)
            self.assertAlmostEqual(info.distance(s, t, "hellinger"), qutip.hellinger_dist(S, T), 6)
            want = np.linalg.norm(sqrtm(S.full()) - sqrtm(T.full()))
            self.assertAlmostEqual(info.distance(s, t, "hellinger"), want, 6)
            self.assertAlmostEqual(info.relative(s, t, np.e), qutip.entropy_relative(S, T), 9)

    def test_equal(self):  # no square root of a rounding error
        for s, _ in pairs(self):
            t = s.part(C, A, B)
            self.assertAlmostEqual(info.fidelity(s, t), 1, 13)
            for kind in ("trace", "bures", "angle", "hilbert"):
                self.assertLess(info.distance(s, t, kind), 1e-13, kind)
            self.assertLess(info.distance(s, t, "hellinger"), 1e-7)
            self.assertAlmostEqual(info.relative(s, t), 0, 11)

    def test_sizes(self):  # modes of other sizes, and answers known by hand
        self.assertAlmostEqual(info.fidelity(c.coherent(0.5), c.coherent(3j)), np.exp(-9.25), 12)
        self.assertAlmostEqual(info.distance(c.coherent(0.5), c.coherent(3j)), (1 - np.exp(-9.25)) ** 0.5, 12)
        self.assertEqual(info.distance(c.ket(0), c.ket(9)), 1)
        m = q.mode(dim=90)
        n, k = 0.5, 2.0
        want = 9 * np.log2((1 + n) / n) + np.log2(1 + n)
        self.assertAlmostEqual(info.relative(m.coherent(3), m.thermal(n)), want, 9)
        S = lambda x: (x + 1) * np.log2(x + 1) - x * np.log2(x)  # noqa: E731
        self.assertAlmostEqual(info.entropy(c.thermal(k)), S(k), 9)
        self.assertAlmostEqual(info.relative(m.thermal(k), m.thermal(n)), k * np.log2(3) + np.log2(1.5) - S(k), 9)
        self.assertAlmostEqual(info.purity(c.thermal(k)), 1 / (2 * k + 1), 12)

    def test_inf(self):  # inf is an answer, but never when only the cut of a mode makes it so
        self.assertEqual(info.relative(A.thermal(0.1), A.ket(0)), np.inf)
        self.assertEqual(info.relative(c.ket(1), c.ket(0)), np.inf)
        self.assertEqual(info.relative(c.coherent(3), c.coherent(1)), np.inf)
        self.assertTrue(np.isfinite(info.relative(A.ket(0), A.thermal(0.1))))
        self.assertEqual(info.relative(info.random(A, B, rank=2), info.random(A, B, rank=3, seed=1)), np.inf)
        R = self.assertRaisesRegex
        R(PhysicsError, r"fades out.*dim=", info.relative, c.ket(40), c.thermal(0.5))
        R(PhysicsError, "fades out", info.relative, c.ket(40) * A.ket(0), A.ket(0) * c.thermal([0, 0.5]))
        R(PhysicsError, "fades out", info.relative, c.coherent(2), q.steady(c.n + 0.3 * c.x, c.loss(1, thermal=0.2)))
        m = q.mode(dim=80)
        R(PhysicsError, "fades out", info.relative, m.ket(50), (m.thermal(0.5) * A.ket(0)).part(m))
        self.assertAlmostEqual(info.relative(m.ket(50), m.thermal(0.5)), 50 * np.log2(3) + np.log2(1.5), 9)

    def test_swept(self):
        al = [0, 1, 2]
        np.testing.assert_allclose(info.fidelity(c.coherent(al), c.coherent(1)), np.exp([-1, 0, -1]), atol=1e-12)
        np.testing.assert_allclose(info.fidelity(c.ket(0), c.coherent(al)), np.exp([0, -1, -4]), atol=1e-12)
        s, ks = c.thermal([0.1, 1]), [c.thermal(0.1), c.thermal(1)]
        for k in ("trace", "bures", "angle", "hellinger", "hilbert"):
            want = [info.distance(x, c.coherent(1), k) for x in ks]
            np.testing.assert_allclose(info.distance(s, c.coherent(1), k), want, atol=1e-9)
        for fn in (info.entropy, info.purity, lambda x: info.relative(c.ket(1), x)):
            np.testing.assert_allclose(fn(s), [fn(x) for x in ks], atol=1e-9)
        self.assertRaisesRegex(PhysicsError, "two separate lists", info.fidelity, s, c.coherent([1, 2]))


class Mixed(unittest.TestCase):
    def test_qutip(self):
        for s, _ in pairs(self):
            S = qu(s, *ABC)
            self.assertAlmostEqual(info.purity(s), S.purity(), 12)
            self.assertAlmostEqual(info.entropy(s), qutip.entropy_vn(S, 2), 12)
            self.assertAlmostEqual(info.entropy(s, np.e), qutip.entropy_vn(S), 12)
            self.assertAlmostEqual(info.entropy(s, kind="linear"), qutip.entropy_linear(S), 12)
            self.assertAlmostEqual(info.mutual(s, C, A, np.e), qutip.entropy_mutual(S.ptrace([0, 2]), [0], [1]), 11)
            self.assertAlmostEqual(info.mutual(s, [C, A], B), qutip.entropy_mutual(S, [0, 2], [1], base=2), 11)
            self.assertAlmostEqual(info.conditional(s, [A, B], C), qutip.entropy_conditional(S, 2, base=2), 11)

    def test_known(self):
        for got, want in [
            (info.entropy(bell), 0),
            (info.entropy(bell.part(A)), 1),
            (info.mutual(bell, A, C), 2),
            (info.conditional(bell, A, C), -1),
            (info.mutual(A.thermal(0.2) * C.thermal(0.3), A, C), 0),
        ]:
            self.assertAlmostEqual(got, want, 12)
        self.assertGreaterEqual(info.entropy(bell), 0)  # not -1e-16
        hot = c.thermal(T=50 * q.mK, w=2 * q.GHz)  # units
        n = hot.mean(c.n)
        self.assertAlmostEqual(info.entropy(hot, np.e), (n + 1) * np.log(n + 1) - n * np.log(n), 9)

    def test_warm(self):  # two warm modes have nearly 2000 levels, all in use. Eigenvalues only where they are needed
        s = c.thermal(1) * d.thermal(1)
        t = time.time()
        self.assertAlmostEqual(info.purity(s), 1 / 9, 11)
        self.assertAlmostEqual(info.entropy(s), 4, 9)
        self.assertAlmostEqual(info.mutual(s, c, d), 0, 9)
        self.assertAlmostEqual(info.conditional(s, c, d), 2, 9)
        self.assertLess(time.time() - t, 2)  # 0.2 s. It was 15
        s = q.exp(0.4 * (c.a.dag * d.a - c.a * d.a.dag)) * (c.thermal(0.6) * d.thermal(0.1))  # not one level each
        want = sum((n + 1) * np.log2(n + 1) - n * np.log2(n) for n in (0.6, 0.1))
        self.assertAlmostEqual(info.entropy(s), want, 8)
        one = info.entropy(s.part(c)) + info.entropy(s.part(d)) - info.entropy(s)
        self.assertAlmostEqual(info.mutual(s, c, d), one, 9)
        self.assertGreater(one, 0.05)


class Lists(unittest.TestCase):
    def test_sweeps(self):  # what a run or a steady gives for more than one state
        x, k = q.sweep([0.1, 0.2, 0.3], "x"), q.sweep([0.1, 0.3], "k")
        r = q.run(x * A.x, t=[0, 1, 2], start=A.ket(0), noise=A.loss(k))
        want = [[info.entropy(r[i][j].last) for j in range(2)] for i in range(3)]
        np.testing.assert_allclose(info.entropy(r.last).reshape(3, 2), want, atol=1e-12)  # as the page says
        rows = [r.last[:2], r.last[2:4], r.last[4:]]
        np.testing.assert_allclose(info.entropy(rows), want, atol=1e-12)  # a table of them keeps its shape
        self.assertEqual(info.covariance(r.last, A.x, A.z).shape, (6, 2, 2))
        np.testing.assert_allclose(
            info.covariance(r.last, q.GHz * A.x)[:, 0, 0] / q.GHz / q.GHz, [s.var(A.x) for s in r.last]
        )
        s = q.steady(x * A.x, A.loss(1))
        np.testing.assert_allclose(info.purity(s), [info.purity(y) for y in s])
        self.assertEqual(info.purity(s).shape, (3,))
        one = r[0][0].states
        np.testing.assert_allclose(info.fidelity(one, A.ket(0)), [y.mean(1 - A.n) for y in one], atol=1e-12)
        np.testing.assert_allclose(info.distance(A.ket(0), one, "angle"), info.distance(one, A.ket(0), kind="angle"))
        np.testing.assert_allclose(info.relative(one, one), 0, atol=1e-9)
        self.assertRaisesRegex(PhysicsError, "same length", info.fidelity, one, r.last)
        self.assertRaisesRegex(PhysicsError, "needs a state", info.purity, [])
        lists = [c.coherent([0, 1]), c.coherent([0, 1, 2])]
        self.assertRaisesRegex(PhysicsError, "one by one", info.purity, lists)

    def test_sizes(self):  # modes cut at other levels still give one array
        s = [c.ket(0) * A.ket(1), A.ket(0) * c.ket(3), (c.ket(0) * A.ket(0) + c.ket(4) * A.ket(1))]
        np.testing.assert_allclose(info.schmidt(s, A), [[1, 0], [1, 0], [0.5**0.5] * 2], atol=1e-12)
        np.testing.assert_allclose(info.negativity(s, [c]), [0, 0, 0.5], atol=1e-12)
        self.assertEqual(info.transpose(s, A).shape, (3, 10, 10))

    def test_name(self):  # one named mode at two sizes: it is only cut elsewhere
        a, b = q.mode("w", dim=20), q.mode("w", dim=30)
        self.assertAlmostEqual(info.fidelity(a.coherent(1), b.coherent(2)), np.exp(-1), 9)
        self.assertAlmostEqual(info.distance(A.ket(0) * b.ket(2), a.ket(2) * A.ket(0)), 0)
        self.assertRaisesRegex(PhysicsError, "dim=30.*dim=20", info.negativity, b.ket(0) * A.ket(0), a)
        both = a.ket(1) * b.ket(2)  # in one state they are two, and stay so
        self.assertAlmostEqual(info.fidelity(both, b.ket(2) * a.ket(1)), 1)
        for s in (a.ket(1), b.ket(2), q.mode("w", dim=25).ket(1)):
            self.assertRaisesRegex(PhysicsError, "dim=", info.fidelity, s, both)
            self.assertRaisesRegex(PhysicsError, "dim=", info.fidelity, both, s)
        x, y = q.qudit(3, "x"), q.qudit(4, "x")
        self.assertRaisesRegex(PhysicsError, "dim=4.*dim=3", info.fidelity, x.ket(0), y.ket(0))


class Entangled(unittest.TestCase):
    def test_qutip(self):
        for s, _ in pairs(self):
            S = qu(s, *ABC)
            for a, i in (A, 0), (B, 1), (C, 2):
                self.assertAlmostEqual(info.negativity(s, a), qutip.negativity(S, i), 6)
                self.assertAlmostEqual(info.negativity(s, a, log=True), qutip.negativity(S, i, logarithmic=True), 6)
                rest = [p for p in ABC if p is not a]
                self.assertAlmostEqual(info.negativity(s, rest), info.negativity(s, a), 9)
                want = qutip.partial_transpose(S, [p is a for p in ABC]).full()
                np.testing.assert_allclose(info.transpose(s, a), want, atol=1e-12)
                e = np.linalg.eigvalsh(want)
                self.assertAlmostEqual(info.negativity(s, a), -e[e < 0].sum(), 11)
            self.assertAlmostEqual(info.concurrence(s.part(C, A)), qutip.concurrence(S.ptrace([0, 2])), 7)
        np.testing.assert_allclose(info.transpose(bell, [A, C]), bell.rho.T)

    def test_werner(self):  # p Bell + (1 - p) noise is entangled above p = 1/3 only
        for p in (0.2, 0.5, 0.9):
            s = q.state(p * bell.rho + (1 - p) * np.eye(4) / 4, A, C)
            self.assertAlmostEqual(info.concurrence(s), max(0, (3 * p - 1) / 2), 12)
            self.assertAlmostEqual(info.negativity(s, C), max(0, (3 * p - 1) / 4), 12)

    def test_schmidt(self):
        s = info.random(A, B, C, seed=3)
        np.testing.assert_allclose(info.schmidt(s, B) ** 2, np.linalg.eigvalsh(s.part(B).rho)[::-1], atol=1e-12)
        self.assertAlmostEqual((info.schmidt(s, B) ** 2).sum(), 1)
        self.assertEqual(len(info.schmidt(s, [A, B])), 2)
        x = q.sweep([0, np.pi / 4])
        s = q.cx(A, C) * (q.cos(x) * GHZ + q.sin(x) * A.ry(np.pi)) * (A.ket(0) * C.ket(0))
        np.testing.assert_allclose(info.schmidt(s, A), [[1, 0], [0.5**0.5] * 2], atol=1e-12)
        np.testing.assert_allclose(info.negativity(s, A), [0, 0.5], atol=1e-12)
        np.testing.assert_allclose(info.concurrence(s), [0, 1], atol=1e-12)
        self.assertEqual(info.transpose(s, A).shape, (2, 4, 4))
        self.assertRaisesRegex(PhysicsError, "pure", info.schmidt, s.part(A), A)

    def test_run(self):  # a Bell pair that loses its phase, as it comes out of q.run
        r = q.run(0 * A.z, t=1, start=bell, noise=A.dephase(0.5))
        self.assertAlmostEqual(info.concurrence(r.last), np.exp(-0.5), 3)
        self.assertAlmostEqual(info.negativity(r.last, A), np.exp(-0.5) / 2, 3)

    def test_power(self):
        for U in (q.cx(A, C), q.swap(A, C), q.cz(C, A), A.h * C.x, info.random(A, C, kind="unitary", seed=3)):
            want = qutip.entangling_power(qutip.Qobj(U.matrix(), dims=[[2, 2]] * 2))
            self.assertAlmostEqual(info.power(U), want, 12)
        U = info.random(A, B, kind="unitary", seed=3)  # other sizes: its meaning, by 4000 random product states
        a, b = (np.array([info.random(p, seed=i + j).v[:, 0] for i in range(4000)]) for p, j in ((A, 0), (B, 9999)))
        x = (np.einsum("ni,nj->nij", a, b).reshape(-1, 6) @ U.matrix().T).reshape(-1, 2, 3)
        e = 1 - (np.linalg.svd(x, compute_uv=False) ** 4).sum(-1)
        self.assertLess(abs(info.power(U) - e.mean()), 4 * e.std() / 4000**0.5)
        k = q.sweep([0, np.pi / 4])
        np.testing.assert_allclose(info.power(q.cos(k) * GHZ - 1j * q.sin(k) * A.z * C.z), [0, 2 / 9], atol=1e-12)
        H = 0.3 * (A.x * C.x + A.y * C.y)
        self.assertGreater(info.power(q.propagator(H, 1.0)), 0.01)  # a gate made by a run counts as one

    def test_digits(self):  # exp(-2r) beside exp(2r) is lost in a covariance matrix from r = 7 on
        def V(r):
            C, S = np.cosh(2 * r) / 2, np.sinh(2 * r) / 2
            return np.array([[C, 0, S, 0], [0, C, 0, -S], [S, 0, C, 0], [0, -S, 0, C]])

        for r in (0, 1, 3, 6):
            self.assertAlmostEqual(info.negativity(V(r), 0, log=True), 2 * r / np.log(2), 4)
        for r in (8, 9, 10, 20, 30):
            self.assertRaisesRegex(PhysicsError, "double precision", info.negativity, V(r), 0)
        self.assertRaisesRegex(PhysicsError, "double precision", info.negativity, np.array([V(1), V(9)]), 0)
        self.assertEqual(info.negativity(np.diag([1e13, 1e13, 0.5, 0.5]), 0), 0)  # large alone is no trouble
        self.assertAlmostEqual(info.negativity(np.diag([np.exp(20), np.exp(-20), 1, 1]) / 2, 1), 0)

    def test_gauss(self):  # two warm modes squeezed together
        ma, mb = q.mode(name="ma"), q.mode(name="mb")
        s = q.exp(0.3 * (ma.a.dag * mb.a.dag - ma.a * mb.a)) * (ma.thermal(0.05) * mb.thermal(0.02))
        V = info.covariance(s)
        a1, a2 = (qutip.tensor(*x) for x in ((qutip.destroy(12), qutip.qeye(12)), (qutip.qeye(12), qutip.destroy(12))))
        small = s.rho.reshape([40, 32] * 2)[:12, :12, :12, :12].reshape(144, 144)
        small = qutip.Qobj(small, dims=[[12, 12]] * 2)
        np.testing.assert_allclose(V, qutip.wigner_covariance_matrix(a1, a2, rho=small), atol=1e-4)
        want = qutip.logarithmic_negativity(V) / np.log(2)
        self.assertGreater(want, 0.5)
        self.assertAlmostEqual(info.negativity(V, 0, log=True), want, 12)
        self.assertAlmostEqual(info.negativity(s, ma, log=True), want, 8)
        self.assertAlmostEqual(info.negativity(s, mb), info.negativity(V, [1]), 8)
        self.assertEqual(info.negativity(info.covariance(c.coherent([1, 2]) * d.ket(0)), 0).round(12).tolist(), [0, 0])
        for bad in (0.1 * np.eye(4), np.diag([1, 1, 1, -1.0]), np.eye(4) + np.eye(4, k=1)):
            self.assertRaisesRegex(PhysicsError, "No state has", info.negativity, bad, 0)
        for a in (2, -1, [0, 0], 0.5, []):
            self.assertRaisesRegex(PhysicsError, "mode's number", info.negativity, V, a)
        for bad in (np.eye(3), np.eye(2) * 1j, np.ones(4)):
            self.assertRaisesRegex(PhysicsError, "real numbers", info.negativity, bad, 0)


class Fermions(unittest.TestCase):
    pair = f.a.dag * g.a.dag  # f†g† = -g†f†: the sign that other orders must keep

    def test_order(self):
        start = f.ket(0) * g.ket(0) * h.ket(0)
        s = start + self.pair * start
        t = s.part(h, g, f)  # the same state, told in another order
        self.assertAlmostEqual(abs(np.vdot(s.v, t.v.reshape(2, 2, 2).transpose(2, 1, 0))), 0)  # the arrays do differ
        self.assertAlmostEqual(info.fidelity(s, t), 1)
        self.assertAlmostEqual(info.distance(s, t), 0)
        self.assertAlmostEqual(info.fidelity(s, start - self.pair * start), 0)
        r = h.ket(0) * g.ket(0) * f.ket(0)
        self.assertAlmostEqual(info.fidelity(s, r + self.pair * r), 1)  # the same formula on the other order

    def test_split(self):
        s = f.a.dag * (f.ket(0) * h.ket(0) * g.ket(0)) + g.a.dag * (f.ket(0) * h.ket(0) * g.ket(0))
        self.assertAlmostEqual(info.mutual(s, f, g), 2)
        np.testing.assert_allclose(info.schmidt(s, g), [0.5**0.5] * 2)
        for fn in (info.negativity, info.transpose):
            self.assertRaisesRegex(PhysicsError, "fermions", fn, s, f)
        self.assertRaisesRegex(PhysicsError, "fermions", info.concurrence, s.part(f, g))
        one = q.state(np.diag([0.5, 0, 0, 0.5]) + 0.5 * np.fliplr(np.diag([1, 0, 0, 1])), f, A)
        self.assertAlmostEqual(info.negativity(one, f), 0.5)  # no second fermion, no sign to lose
        two = s * bell
        self.assertAlmostEqual(info.negativity(two, [f, g, h]), 0)
        self.assertAlmostEqual(info.negativity(two, [g, A, f, h]), 0.5)


class Spread(unittest.TestCase):
    def test_qutip(self):
        c, d = q.mode(dim=5), q.mode(dim=4)
        s = info.random(c, d, rank=3, seed=4)
        N = 8  # room, so that x^2 is right at the top level
        S = np.zeros((N,) * 4, complex)
        S[:5, :4, :5, :4] = s.rho.reshape(5, 4, 5, 4)
        S = qutip.Qobj(S.reshape(N * N, -1), dims=[[N, N]] * 2)
        a1, a2 = qutip.tensor(qutip.destroy(N), qutip.qeye(N)), qutip.tensor(qutip.qeye(N), qutip.destroy(N))
        np.testing.assert_allclose(info.covariance(s), qutip.wigner_covariance_matrix(a1, a2, rho=S), atol=1e-12)
        plain = lambda ops: [[s.mean(b * a) for b in ops] for a in ops]  # noqa: E731  as the page says
        ops, qops = [c.a, c.a.dag, d.a, d.a.dag], [a1, a1.dag(), a2, a2.dag()]
        np.testing.assert_allclose(plain(ops), qutip.correlation_matrix(qops, S), atol=1e-12)
        got, want = plain([c.x, c.p, d.x, d.p]), qutip.correlation_matrix_quadrature(a1, a2, S)
        np.testing.assert_allclose(got, want, atol=1e-12)
        np.testing.assert_allclose(info.covariance(s, *ops), qutip.covariance_matrix(qops, S), atol=1e-12)
        np.testing.assert_allclose(info.covariance(s, d.x, c.n)[0, 0], s.var(d.x), atol=1e-12)

    def test_known(self):
        np.testing.assert_allclose(info.covariance(c.coherent(2j)), np.eye(2) / 2, atol=1e-10)
        want = np.diag(np.exp([-1, 1])) / 2
        np.testing.assert_allclose(info.covariance(c.S(0.5) * c.ket(0)), want, atol=1e-8)
        V = info.covariance(c.thermal([0, 1]) * A.ket(0))  # swept
        np.testing.assert_allclose(V, [np.eye(2) / 2, 1.5 * np.eye(2)], atol=1e-9)
        np.testing.assert_allclose(info.covariance(bell, A.z, C.z, A.x), [[1, 1, 0], [1, 1, 0], [0, 0, 1]], atol=1e-12)
        V = info.covariance(bell, q.sweep([1, 2]) * A.z, C.z)
        np.testing.assert_allclose(V, [[[1, 1], [1, 1]], [[4, 2], [2, 1]]], atol=1e-12)
        V = info.covariance(bell, q.GHz * A.z, q.MHz * C.z) / q.GHz / q.GHz
        np.testing.assert_allclose(V, [[1, 1e-3], [1e-3, 1e-6]], atol=1e-12)
        self.assertRaisesRegex(PhysicsError, "different units", info.covariance, bell, q.GHz * A.z, C.z)
        self.assertRaisesRegex(PhysicsError, "takes operators", info.covariance, bell)
        self.assertRaisesRegex(PhysicsError, "takes operators", info.covariance, bell, A.ket(0))


class Same(unittest.TestCase):
    """N identical spins as one part, beside a qudit, against the same state of N real qubits."""

    def test_qubits(self):
        for N in (1, 2, 3, 4):
            S, E = copies(N)
            Q = [q.qubit() for _ in range(N)]

            def real(s):
                v = s._to([S, B], [S.dim, 3])[0]
                m = (v @ v.conj().T).reshape(S.dim, 3, S.dim, 3)
                same = zip(*np.nonzero(S.j[:, None] == S.j))
                return q.state(sum(np.kron(E[i] @ E[k].conj().T / S.copies[i], m[i, :, k]) for i, k in same), *Q, B)

            H = 0.7 * S.jx + 0.4 * S.n * B.n + 0.9 * (S.a * B.a.dag + S.a.dag * B.a)
            noise = S.loss(0.3) + S.dephase(0.2) + S.gain(0.3) + B.loss(0.2) + B.gain(0.1)
            s, t = (q.run(H, x, S.ket(k) * B.ket(1), noise, tol=1e-7).last for x, k in ((0.7, 1), (1.3, N)))
            x, y, kinds = real(s), real(t), ("trace", "bures", "angle", "hellinger", "hilbert")
            near = lambda a, b: self.assertAlmostEqual(a, b, 7)  # noqa: E731
            near(info.fidelity(s, t), info.fidelity(x, y))
            [near(info.distance(s, t.part(B, S), k), info.distance(x, y, k)) for k in kinds]
            near(info.relative(s, t), info.relative(x, y))
            for a, b in ((s, x), (s.part(S), x.part(*Q)), (s.part(B), x.part(B))):
                near(info.purity(a), info.purity(b))
                near(info.entropy(a), info.entropy(b))
                near(info.entropy(a, kind="linear"), info.entropy(b, kind="linear"))
            near(info.mutual(s, S, B), info.mutual(x, Q, B))
            near(info.conditional(s, S, B), info.conditional(x, Q, B))
            near(info.conditional(s, B, S), info.conditional(x, B, Q))
            self.assertGreater(info.negativity(s, S), 1e-3)
            near(info.negativity(s, S), info.negativity(x, Q))
            near(info.negativity(s, B, log=True), info.negativity(x, B, log=True))
            ops = sum(a.x for a in Q) / 2, B.n, sum(a.n for a in Q)
            np.testing.assert_allclose(info.covariance(s, S.jx, B.n, S.n), info.covariance(x, *ops), atol=1e-9)

    def test_schmidt(self):  # one level of a smaller j is a mixture of its copies, so it has no Schmidt numbers
        S = spins.many(4)
        np.testing.assert_allclose(info.schmidt(S.ket(0) * B.ket(1) + S.ket(1) * B.ket(0), S)[:2], [0.5**0.5] * 2)
        psi = S.dicke(1, 1) * B.ket(1) + S.dicke(1, 0) * B.ket(0)
        self.assertRaisesRegex(PhysicsError, "mixed", info.schmidt, psi, S)
        self.assertAlmostEqual(info.negativity(psi, S), 0.5)
        self.assertAlmostEqual(info.entropy(psi), np.log2(3))
        np.testing.assert_allclose(info.purity(S.thermal([0, 0.5]) * B.ket(1)), [1, (10 / 16) ** 4])

    def test_refused(self):
        S = spins.many(3)
        for kind in "state", "hermitian", "unitary":
            self.assertRaisesRegex(PhysicsError, "two j", info.random, S, kind=kind)
        self.assertRaisesRegex(PhysicsError, "spins.many", info.power, q.exp(-1j * S.jx * A.x))


class Random(unittest.TestCase):
    """Moments of the right distribution, each within 4 standard errors."""

    def near(self, x, want):
        x = np.asarray(x)
        self.assertLess(abs(x.mean() - want), 4 * x.std() / len(x) ** 0.5)

    def test_states(self):
        n = range(3000)
        p = abs(np.array([info.random(A, B, seed=i).v[:, 0] for i in n])) ** 2
        for k in 0, 5:  # Haar: the chance of any one level has density (D - 1) (1 - p)^(D - 2)
            for m, want in (1, 1 / 6), (2, 2 / 42), (3, 6 / 336):
                self.near(p[:, k] ** m, want)
        self.near([info.purity(info.random(A, B, seed=i).part(A)) for i in n], 5 / 7)  # (a + b) / (a b + 1)
        for r in 2, 6:  # (D + r) / (D r + 1)
            self.near([info.purity(info.random(A, B, rank=r, seed=i)) for i in n], (6 + r) / (6 * r + 1))
        self.assertEqual(np.linalg.matrix_rank(info.random(A, B, rank=2).rho), 2)

    def test_gates(self):
        U = np.array([info.random(B, kind="unitary", seed=i).matrix() for i in range(4000)])
        np.testing.assert_allclose(U @ U.conj().swapaxes(1, 2), np.broadcast_to(np.eye(3), U.shape), atol=1e-12)
        tr = np.trace(U, axis1=1, axis2=2)
        for m, want in (1, 1), (2, 2), (3, 6):  # Haar: m! for m up to D. Plain qr fails this
            self.near(abs(tr) ** (2 * m), want)
        self.near(tr.real, 0)
        self.near(abs(np.trace(U @ U, axis1=1, axis2=2)) ** 2, 2)
        s = info.random(A, B, rank=2)
        self.assertAlmostEqual(info.purity(info.random(B, kind="unitary") * s), info.purity(s), 12)
        m = q.mode(dim=6)
        self.assertAlmostEqual(info.purity(info.random(m, kind="unitary") * info.random(m, rank=2)), 5 / 7, 0)

    def test_hermitian(self):
        H = np.array([info.random(B, kind="hermitian", seed=i).matrix() for i in range(4000)])
        np.testing.assert_allclose(H, H.conj().swapaxes(1, 2), atol=1e-15)
        self.near(H[:, 0, 0].real ** 2, 1)
        self.near(abs(H[:, 0, 2]) ** 2, 1)
        self.near((H[:, 0, 2] ** 2).real, 0)
        self.assertEqual(len(q.eig(info.random(A, B, kind="hermitian"), k=3)), 3)  # works as an H

    def test_seed(self):
        for kw in {}, {"rank": 3}, {"kind": "unitary"}, {"kind": "hermitian"}:
            x = lambda i: (lambda r: r.matrix() if "kind" in kw else r.v)(info.random(A, B, seed=i, **kw))  # noqa
            self.assertEqual(x(7).tobytes(), x(7).tobytes())
            self.assertGreater(abs(x(7) - x(8)).max(), 0.01)
        P = abs(info.random(B, kind="unitary").matrix()) ** 2  # rand_stochastic, as the page says
        np.testing.assert_allclose(P.sum(0), 1)

    def test_big(self):
        ps = [q.qubit() for _ in range(16)]  # 65536 levels: no rho, no wait
        s = info.random(*ps)
        self.assertAlmostEqual(info.negativity(s, ps[:8], log=True), np.log2(info.schmidt(s, ps[:8]).sum() ** 2), 9)
        self.assertGreater(info.entropy(s.part(*ps[:8])), 7.2)
        self.assertLess(info.distance(s, info.random(*ps, seed=1), "bures"), 2**0.5)


class Refused(unittest.TestCase):
    def test_inputs(self):
        s, R = info.random(A, C, rank=2), self.assertRaisesRegex
        r = q.run(A.x, t=1)
        for fn in (info.purity, info.entropy, info.concurrence, info.covariance):
            R(PhysicsError, "r.last", fn, r)
            R(PhysicsError, "q.state", fn, [1, 0])
        for fn in (info.negativity, info.transpose, info.schmidt):
            R(PhysicsError, "r.last", fn, r, A)
            R(PhysicsError, "part", fn, s, 0)
            R(PhysicsError, "part", fn, s, [])
            R(PhysicsError, "no B", fn, s, B)
            R(PhysicsError, "twice", fn, s, [A, A])
        for fn in (info.fidelity, info.distance, info.relative):
            R(PhysicsError, "r.last", fn, s, r)
            R(PhysicsError, "no C", fn, s, A.ket(0))
            R(PhysicsError, "no C", fn, A.ket(0), s)
        for fn in (info.mutual, info.conditional):
            R(PhysicsError, "twice", fn, s, A, [C, A])
            R(PhysicsError, "base", fn, s, A, C, 1)
        for b in (1, 0, -2, "2", np.inf, None):
            R(PhysicsError, "base", info.entropy, s, b)
            R(PhysicsError, "base", info.relative, s, s, b)
        R(PhysicsError, "'bures'", info.distance, s, s, "euclid")
        R(PhysicsError, "'linear'", info.entropy, s, kind="renyi")
        R(PhysicsError, "two qubits.*s.part", info.concurrence, info.random(A, B))
        R(PhysicsError, "two qubits", info.concurrence, A.ket(0))

    def test_power(self):
        R = self.assertRaisesRegex
        for U in (A.h, c.n * A.z, f.a.dag * g.a + g.a.dag * f.a, np.eye(4), q.cx(A, C) * q.cx(C, q.qubit())):
            R(PhysicsError, "two parts of fixed size", info.power, U)
        for U in (A.x * C.x + A.z * C.z, 2 * q.cx(A, C), q.GHz * A.x * C.x):
            R(PhysicsError, "not a gate", info.power, U)

    def test_random(self):
        R = self.assertRaisesRegex
        R(PhysicsError, "q.mode\\(dim", info.random, c)
        R(PhysicsError, "even and an odd", info.random, f, g)
        R(PhysicsError, "twice", info.random, A, A)
        R(PhysicsError, "takes the parts", info.random)
        R(PhysicsError, "takes the parts", info.random, 4)
        R(PhysicsError, "'unitary'", info.random, A, kind="ket")
        for r in (0, 3, 1.5, None, True):
            R(PhysicsError, "rank", info.random, A, rank=r)
        R(PhysicsError, "rank", info.random, A, kind="unitary", rank=2)
        for seed in (-1, 0.5, None):
            R(PhysicsError, "seed", info.random, A, seed=seed)
        R(PhysicsError, "fits in memory", info.random, *[q.qubit() for _ in range(15)], kind="unitary")


class Page(unittest.TestCase):
    def test_examples(self):  # each runs and prints what it says, and every name has one
        page = (Path(__file__).parent.parent / "docs" / "guide" / "info.md").read_text()
        blocks = re.findall(r"~~~python run\n(.*?)~~~".replace("~", chr(96)), page, re.S)
        for b in blocks:
            code, want = b.split("# prints\n")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                exec(code, {"__name__": "page"})
            self.assertEqual(out.getvalue().split("\n")[:-1], [x[2:] for x in want.split("\n")[:-1]], code)
        for n in info.__all__:
            self.assertTrue(any(f"info.{n}(" in b for b in blocks), n)


if __name__ == "__main__":
    unittest.main()
