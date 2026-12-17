"""Formulas, and lowering them to a dense matrix or a program for the core. docs/contract.md sections 3 and 4."""

import time
import unittest
from itertools import permutations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from qlay import _core as core
from qlay._abi import pack, unpack
from qlay.check import PhysicsError
from qlay.fn import cos, data, fn, gauss, sweeps, t
from qlay.low import _blocks, mat, prog
from qlay.op import Band, Op, Part, Prim, Term, band, exp, jump, mark, op
from qlay.parts import mode as qmode
from qlay.state import state
from qlay.units import GHz


def mode(name):
    c = Part(name, None, "mode")
    return c, Op([Term(fn(1), (Prim((c,), "a", lambda d: np.diag(np.sqrt(np.arange(1, d[0])), 1)),))])


LOW = [[0, 1], [0, 0]]  # a on a fermion or a qubit


def run(p, v0, ts):  # the core's density matrices and tracked means
    out = core.flow(p, pack(np.asarray(v0, complex)), 1, pack(ts), 1e-9, True, "cpu")
    vs = [unpack(v, "<c16", (len(v0), -1)) for v in out["v"][0]]
    return [v @ v.conj().T for v in vs], unpack(out["mean"], "<c16", (len(ts), -1))


class Op_(unittest.TestCase):
    def test_rules(self):
        (c, a), (d, b) = mode("c"), mode("d")
        near = lambda x, y: np.testing.assert_allclose(mat(x, [c, d], [5, 4]), mat(y, [c, d], [5, 4]), atol=1e-12)
        near(a * b, b * a)
        near((a * b).dag, b.dag * a.dag)
        near(a * a.dag - a.dag * a, op(np.eye(5), c))  # true on every level, so the cut is right
        near((2j * a).dag, -2j * a.dag)
        near(a**2, a * a)
        near(a + 1, 1 + a)
        near(a / 2 - a, -0.5 * a)
        self.assertEqual((np.array([1, 2]) * a).terms[0].c.op, "sweep")  # numpy does not split it up
        self.assertEqual(mat([1, 2] * a, [c], [3]).shape, (2, 3, 3))
        self.assertRaisesRegex(PhysicsError, "fixed in time", mat, cos(t) * a, [c], [3])  # changes with time: say so
        np.testing.assert_allclose(mat(cos(t) * a, [c], [3], t=0.5), np.cos(0.5) * mat(a, [c], [3]))
        self.assertRaisesRegex(PhysicsError, "q.run", exp, cos(t) * a)
        self.assertRaisesRegex(PhysicsError, "list", exp, [1, 2] * a)
        v = np.cumprod([1] + [1.5 / k**0.5 for k in range(1, 12)])  # a coherent state on 12 levels
        P = op(np.outer(v, v) / (v @ v), c)
        for n in (1, 2, 5):  # the room counts the matrix's own size
            np.testing.assert_allclose(mat(P * P, [c], [n]), mat(P, [c], [n]), atol=1e-12)
        np.testing.assert_allclose(mat(op([[0, 1], [1, 0]], c), [c], [3]), [[0, 1, 0], [1, 0, 0], [0, 0, 0]])
        self.assertEqual(Part("c", None, "mode"), c)
        self.assertNotEqual(Part(None, None, "mode"), Part(None, None, "mode"))
        self.assertEqual((a.dag * b + 2).parts, [c, d])
        self.assertRaises(PhysicsError, lambda: a**0.5)
        self.assertRaises(PhysicsError, op, np.eye(3), Part("q", 2, "qubit"))

    def test_fermions(self):  # a 1 - 2n on every earlier fermion
        f, g = Part("f", 2, "fermion"), Part("g", 2, "fermion")
        fa, ga = op(LOW, f), op(LOW, g)
        near = lambda x, y: np.testing.assert_allclose(mat(x, [f, g], [2, 2]), y, atol=1e-12)
        near(fa * ga + ga * fa, np.zeros((4, 4)))
        near(fa * ga.dag + ga.dag * fa, np.zeros((4, 4)))
        near(ga * ga.dag + ga.dag * ga, np.eye(4))
        near(ga.dag * ga, mat(op(np.diag([0, 1]), g), [f, g], [2, 2]))  # n carries no sign
        self.assertRaises(PhysicsError, mat, op([[1, 1], [0, 0]], g), [f, g], [2, 2])  # even and odd mixed
        self.assertRaises(PhysicsError, mat, fa, [g], [2])  # f is not among the parts

    def test_fermion_matrix(self):  # a q.op over fermions, placed among other parts, is the same operator
        e, f, g, h = (Part(k, 2, "fermion") for k in "efgh")
        q = Part("q", 2, "qubit")
        ea, fa, ga, ha = (op(LOW, p) for p in (e, f, g, h))
        every, two = [e, f, q, h, g], [2] * 5
        X = op([[0, 1], [1, 0]], q)
        for x in (fa.dag * ga + ga.dag * fa, fa.dag * ga.dag, ga * X, fa * ga.dag * ga, ea * ha.dag * ga):
            for ps in permutations(x.parts):
                y = op(mat(x, ps, [2] * len(ps)), *ps)
                np.testing.assert_allclose(mat(y, every, two), mat(x, every, two), atol=1e-12)
        hop = fa.dag * ga + ga.dag * fa
        np.testing.assert_allclose(mat(exp(-0.3j * hop), every, two), expm(-0.3j * mat(hop, every, two)), atol=1e-12)
        self.assertRaises(PhysicsError, mat, op(np.eye(4) + np.kron(LOW, np.eye(2)), f, g), every, two)  # mixed
        mat(op(mat(hop, [f, g], [2, 2]) + 1e-16 * np.kron(LOW, np.eye(2)), f, g), every, two)  # rounding is fine

    def test_band(self):  # products of bands are the products of the full matrices
        c, d = qmode(), qmode()
        full = lambda o, n: np.asarray(o.terms[0].f[0].mat([n]))  # noqa: E731
        a, up, n = (full(o, 9) for o in (c.a, c.a.dag, c.n))
        np.testing.assert_allclose(a, np.diag(np.arange(1, 9) ** 0.5, 1))
        for o, want in (
            (c.a * c.a, a @ a),
            (c.a.dag * c.n * c.a, up @ n @ a),
            (c.a * c.a * c.a.dag, a @ a @ up),
            ((1j * c.a * c.n).dag, -1j * n @ up),
            (c.a**5, np.linalg.matrix_power(a, 5)),
        ):
            for k in (1, 2, 4):  # also where the band lies outside the block
                np.testing.assert_allclose(mat(o, [c], [k]), want[:k, :k], atol=1e-12)
                self.assertIsInstance(_blocks(o.terms[0], [c], [k])[0][1], Band)
        p = prog(c.a.dag * c.a * d.n + c.n * d.a, [c.a * c.a], [], [c, d], [4, 4], [4, 4], [])
        self.assertEqual([off for off, _, _ in p["loc"]], [0, 0, 1, 2])  # a.dag * a is n up to rounding
        self.assertEqual(band(np.zeros((3, 3))).k, 0)
        self.assertIs(type(band(np.ones((2, 2)))), np.ndarray)
        A = Part("q", 2, "qubit")
        same = [Prim((A,), "x", lambda d, m=m: m) for m in (band(np.diag([1.0, 2])), np.diag([1.0, 2 + 1e-12]))]
        self.assertEqual(*map(mark, same))

    def test_prog(self):  # the lowered program, run in the core, is the dense matrix
        (c, a), (d, b) = mode("c"), mode("d")
        H0, n = 0.3 * (a.dag * b + a * b.dag), a.dag * a
        ps, dims, ts = [c, d], [6, 5], np.linspace(0, 2, 5)
        p = prog(H0 + cos(t) * n, [0.2 * a], [n], ps, dims, dims, [])
        self.assertEqual(len(p["loc"]), 5)  # a, a.dag, n on c and b, b.dag on d, each once
        self.assertTrue(all(off is not None for off, _, _ in p["loc"]))  # all diagonals
        self.assertEqual(len(prog(a + a, [], [], [c], [3], [3], [])["h"]), 1)  # equal terms merged
        h, m, L = mat(H0, ps, dims), mat(n, ps, dims), mat(0.2 * a, ps, dims)
        v0 = np.kron([1, 1, 0, 0, 0, 0], [0, 1, 0, 0, 0]) / 2**0.5

        def rhs(s, y):
            r, k = y.reshape(30, 30), h + np.cos(s) * m
            return (-1j * (k @ r - r @ k) + L @ r @ L.conj().T - (L.conj().T @ L @ r + r @ L.conj().T @ L) / 2).ravel()

        want = solve_ivp(rhs, (0, 2), np.outer(v0, v0).ravel().astype(complex), t_eval=ts, rtol=1e-11, atol=1e-12).y.T
        rhos, mean = run(p, v0, ts)
        np.testing.assert_allclose(rhos[-1], want[-1].reshape(30, 30), atol=1e-6)
        np.testing.assert_allclose(mean[:, 0], [np.trace(m @ w.reshape(30, 30)) for w in want], atol=1e-6)

    def test_two_part_matrix(self):
        p, r = Part("p", 2, "qudit"), Part("r", 3, "qudit")
        u = np.random.default_rng(1).normal(size=(6, 6, 2)) @ [1, 1j]
        np.testing.assert_allclose(mat(op(u, p, r), [p, r], [2, 3]), u, atol=1e-12)
        swapped = u.reshape(2, 3, 2, 3).transpose(1, 0, 3, 2).reshape(6, 6)
        np.testing.assert_allclose(mat(op(u, p, r), [r, p], [3, 2]), swapped, atol=1e-12)
        h = u + u.conj().T
        pr = prog(op(h, p, r), [], [], [p, r], [2, 3], [2, 3], [])
        self.assertLessEqual(len(pr["h"]), 4)
        self.assertTrue(all(len({k for k, _ in f}) == len(f) for f, _ in pr["h"]))  # one factor per part
        v0 = np.eye(6)[0]
        rho = run(pr, v0, np.array([0, 1.0]))[0][-1]
        w = expm(-1j * h) @ v0
        np.testing.assert_allclose(rho, np.outer(w, w.conj()), atol=1e-6)

    def test_jump_exp(self):
        c, a = mode("c")
        p = Part("p", 2, "qubit")
        z = op(np.diag([1, -1]), p)
        near = lambda x, y, ps=[p], ds=[2], t=None: np.testing.assert_allclose(  # noqa: E731
            mat(x, ps, ds, t), mat(y, ps, ds, t), atol=1e-12
        )
        self.assertRaises(PhysicsError, jump, a, -0.1)
        self.assertRaises(PhysicsError, jump, a, [0.1, -0.1])
        k = gauss(5, 1)
        (L,) = jump(a, k)  # a rate that changes with time
        self.assertIs(L.rate, k)
        near(L, a, [c], [4], 5.0)
        near(jump(a, 0.1 * cos(t) ** 2)[0], 0.1**0.5 * np.cos(1.0) * a, [c], [4], 1.0)
        np.testing.assert_allclose(
            mat(jump(a, [0.04, 0.25])[0], [c], [3]), np.multiply.outer([0.2, 0.5], mat(a, [c], [3]))
        )
        self.assertRaisesRegex(PhysicsError, "unit", exp, -1j * (5 * GHz) * a)
        D = exp(1j * a.dag + 1j * a)  # dense gates in a product: D(1j).dag a D(1j) = a + 1j, on every level
        near(D.dag * a * D, a + 1j, [c], [6])
        near(jump(a, 0.25)[0], 0.5 * a, [c], [4])
        near(exp(-0.5j * (z * 1.0)), op(np.diag(np.exp([-0.5j, 0.5j])), p))
        x = 0.3 * (a.dag - a)
        np.testing.assert_allclose(mat(exp(x), [c], [8])[:4, :4], expm(mat(x, [c], [40]))[:4, :4], atol=1e-8)

    def test_marks(self):  # times no step of the core may cross, so a pulse far into a run is not stepped over
        c, a = mode("c")
        marks = lambda f, times=(0, 100): np.frombuffer(prog(f * a, [], [], [c], [3], [3], sweeps(f), times)["marks"])
        np.testing.assert_allclose(marks(gauss(37, 0.2), ()), [36.2, 37, 37.8])  # its middle, 4 widths to each side
        self.assertTrue({20, 60} <= set(marks(gauss([20, 60], 1), ())))  # every value of a sweep
        np.testing.assert_allclose(marks(data([0, 1, 3], [0, 1, 0]), ()), [0, 1, 3])  # data at its knots
        self.assertEqual(len(marks(data([120, 130], [1, 2]))), 0)  # only marks inside the run
        m = marks(exp(-((t - 37) ** 2)))  # by hand: found by a scan for where it stops being flat
        self.assertTrue(((m > 30) & (m < 37)).any() and ((m > 37) & (m < 44)).any())
        self.assertEqual(len(marks(cos(t))), 0)  # moves everywhere: nothing to mark
        self.assertEqual(len(sweeps(*(x.c for x in ([0.5, 1, 2] * (a + a.dag)).terms))), 1)  # one list, not one each

    def test_many_parts(self):  # a dense operator on 8 qubits is used as it is: no split into 4^8 products
        qs = [Part(f"q{i}", 2, "qubit") for i in range(8)]
        u = np.linalg.qr(np.random.default_rng(1).normal(size=(256, 256)) + 1j)[0]
        np.testing.assert_allclose(mat(op(u, *qs), qs, [2] * 8), u, atol=1e-12)
        X, Z = np.array([[0, 1], [1, 0]]), np.diag([1.0, -1.0])
        H = sum(op(np.kron(Z, Z), qs[i], qs[i + 1]) for i in range(7)) + 0.7 * sum(op(X, q) for q in qs)
        start = time.perf_counter()
        psi = exp(-0.3j * H) * state(np.eye(256)[0], *qs)
        self.assertLess(time.perf_counter() - start, 1)
        np.testing.assert_allclose(psi.v[:, 0], expm(-0.3j * mat(H, qs, [2] * 8))[:, 0], atol=1e-10)


if __name__ == "__main__":
    unittest.main()
