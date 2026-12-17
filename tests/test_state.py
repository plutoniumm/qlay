import copy
import pickle
import time
import unittest

import numpy as np
from scipy.linalg import expm

from qlay.check import PhysicsError
from qlay.fn import cos, fn, sin, sweep, sweeps, t
from qlay.low import mat
from qlay.op import Op, Part, Prim, Term, exp, op
from qlay.parts import fermion, mode, qubit, spin, transmon
from qlay.state import State, state
from qlay.units import GHz, ns, us

p, r = Part("p", 2, "qubit"), Part("r", 2, "qubit")
X, Z = np.array([[0, 1], [1, 0]]), np.diag([1, -1])
x, z = op(X, p), op(Z, p)
x_p, x_r = x, op(X, r)
zero, one = state([1, 0], p), state([0, 1], p)
bell = state(np.array([1, 0, 0, 1]) / 2**0.5, p, r)


class TestState(unittest.TestCase):
    def test_rules(self):
        self.assertAlmostEqual((zero + one).mean(x), 1)  # rescaled by itself
        self.assertRaisesRegex(PhysicsError, "nothing left", lambda: zero - zero)
        self.assertEqual((zero * state([0, 1], r)).measure(shots=10), {"01": 10})
        self.assertRaises(PhysicsError, lambda: zero * one)  # the same part twice
        self.assertAlmostEqual((x * zero).mean(z), -1)  # an operator or gate on a state
        self.assertAlmostEqual(bell.part(p).mean(z), 0)

    def test_input(self):
        self.assertRaisesRegex(PhysicsError, "total", state, [1, 1], p)
        self.assertRaisesRegex(PhysicsError, "-50%", state, np.diag([1.5, -0.5]), p)
        state(np.diag([1 + 1e-6, -1e-6]), p)  # a small slip is repaired

    def test_measure(self):
        self.assertEqual(bell.measure(shots=1000), bell.measure(shots=1000))  # same seed, same counts
        self.assertEqual(set(bell.measure(shots=1000)), {"00", "11"})
        self.assertEqual(set(bell.measure([x_p, x_r], shots=100)), {(1.0, 1.0), (-1.0, -1.0)})
        self.assertEqual(set(bell.measure(x_p)), {1.0, -1.0})  # one operator, not a list of one
        self.assertEqual(set(zero.measure([z, x, z], shots=400)), {(1, a, b) for a in (1, -1) for b in (1, -1)})

    def test_sizes(self):
        c = Part("c", None, "mode")
        a = Op([Term(fn(1), (Prim((c,), "a", lambda d: np.diag(np.sqrt(np.arange(1, d[0])), 1)),))])
        n = a.dag * a
        mix = state([1, 0], c) + state([0, 0, 1], c)  # padded to 3 levels
        self.assertEqual(mix.dims, [3])
        self.assertAlmostEqual(mix.mean(n), 1)
        self.assertAlmostEqual((a.dag * state([1], c)).mean(n), 1)  # the state grows to hold the answer
        self.assertAlmostEqual(state([0, 1], c).var(a + a.dag), 3)  # <1|x^2|1> needs the level above
        self.assertEqual(bell.part(p).v.shape[1], 2)  # low rank: two columns, not four
        self.assertEqual((zero * state([0, 1], r)).part(p).v.shape[1], 1)
        self.assertAlmostEqual(
            (state([0, 1], r) * zero).part(p, r).mean(op(np.kron(Z, Z), p, r)), -1
        )  # parts reordered
        xc = (a + a.dag) / 2**0.5
        k = state([0, 1], c).measure(xc, shots=1000)  # measuring makes room too
        m1, m2 = (sum(n * v**j for v, n in k.items()) / 1000 for j in (1, 2))
        self.assertLess(abs(m2 - m1**2 - 1.5), 4 * (1.5 / 1000) ** 0.5)

    def test_fixed(self):  # a size you set must hold the answer, and a gate is not read at t = 0
        c = Part("c", 10, "mode")
        a = Op([Term(fn(1), (Prim((c,), "a", lambda d: np.diag(np.sqrt(np.arange(1, d[0])), 1)),))])
        self.assertRaisesRegex(
            PhysicsError, "needs about 60 levels, you set 10", lambda: exp(5 * a.dag - 5 * a) * state([1] + [0] * 9, c)
        )
        self.assertRaisesRegex(PhysicsError, "about 20", lambda: exp(1.5 * a.dag - 1.5 * a) * state([1] + [0] * 9, c))
        psi = exp(a.dag - a) * state([1] + [0] * 9, c)  # it cuts 1e-7 of the chance, so 3e-4 of the state
        self.assertEqual(psi.dims, [10])
        self.assertAlmostEqual(psi.mean(a.dag * a), 1, 5)
        self.assertAlmostEqual((a.dag * a * state([0] * 9 + [1], c)).mean(a.dag * a), 9)  # the top level is fine
        self.assertRaisesRegex(PhysicsError, "time", lambda: (cos(t) * x) * zero)
        self.assertRaisesRegex(PhysicsError, "time", zero.mean, cos(t) * z)

    def test_weights(self):  # the number in front is kept apart: v always has total chance 1
        n, plus = op(np.diag([0, 1]), p), zero + one
        self.assertAlmostEqual((2 * plus).mean(n), plus.mean(n))
        np.testing.assert_allclose(abs((2 * zero + one).v.ravel()) ** 2, [0.8, 0.2])
        self.assertAlmostEqual((zero - -one).mean(x), 1)
        self.assertAlmostEqual((zero / 2 + one / 2).mean(x), 1)
        self.assertRaises(PhysicsError, state, [1, 0, 0, 0], p, p)  # a part twice
        self.assertRaises(PhysicsError, bell.part, p, p)

    def test_sweep(self):  # a state holds one list at most
        k = sweep([0, np.pi])
        psi = (cos(k / 2) * op(np.eye(2), p) - 1j * sin(k / 2) * x) * zero
        self.assertEqual(psi.v.shape, (2, 2, 1))
        np.testing.assert_allclose(psi.mean(z), [1, -1], atol=1e-12)
        np.testing.assert_allclose((psi * state([1, 0], r)).part(p).mean(z), [1, -1], atol=1e-12)  # joins keep it
        np.testing.assert_allclose((psi + zero).mean(z), [1, 0], atol=1e-12)
        self.assertEqual(psi.measure(shots=10), [{"0": 10}, {"1": 10}])
        self.assertEqual(psi.wigner(p).shape, (2, 121, 121))
        self.assertRaisesRegex(PhysicsError, "in H", lambda: cos(sweep([1, 2])) * x * psi)

    def test_fermion_order(self):  # parts that change places keep their signs: Jordan-Wigner written out by hand
        f1, f2, f3 = (Part(n, 2, "fermion") for n in ("f1", "f2", "f3"))
        L, one_, Zf = np.array([[0, 1], [0, 0]]), np.eye(2), np.diag([1, -1])
        a1, a3 = np.kron(np.kron(L, one_), one_), np.kron(np.kron(Zf, Zf), L)
        v = np.zeros(8, complex)
        v[[1, 3, 4, 6]] = [0.5, 0.5, 0.5, 0.5j]  # |001> |011> |100> |110>, f1 slowest
        want = v.conj() @ a1.T @ a3 @ v  # 0.25 + 0.25j: the |011> path carries a sign from f2
        psi, o = state(v, f1, f2, f3), op(L, f1).dag * op(L, f3)
        self.assertAlmostEqual(psi.mean(o), want)
        self.assertAlmostEqual(psi.part(f1, f3).mean(o), want)
        self.assertAlmostEqual(psi.part(f3, f1).mean(o), want)
        n = np.arange(2)
        w = v.reshape(2, 2, 2).transpose(2, 0, 1) * (-1) ** (n[:, None, None] * (n[None, :, None] + n[None, None, :]))
        other = state(w.ravel(), f3, f1, f2)  # the same state with f3 first: (-1)^(n3 (n1 + n2))
        self.assertAlmostEqual(other.mean(o), want)
        self.assertAlmostEqual((psi + other).mean(o), want)
        self.assertAlmostEqual((other + psi).mean(o), want)

    def test_wide_gates(self):  # gates on modes are steps on the state, also at a set size and for hundreds of levels
        c, d = mode(), mode()
        for r in (0.5, 1.5):
            s, k = c.S(r) * c.ket(0), np.arange(40)
            amp = np.cumprod(np.append(1, -np.tanh(r) * np.sqrt((2 * k[1:] - 1) / (2 * k[1:])))) / np.cosh(r) ** 0.5
            np.testing.assert_allclose(s.v[::2, 0][:40], amp, atol=1e-12)
        for dim, r in ((100, 1.0), (1000, 2.0)):
            e = mode(dim=dim)
            s = e.S(r) * e.ket(0)
            self.assertEqual(s.dims, [dim])
            self.assertAlmostEqual(s.mean(e.n), np.sinh(r) ** 2, 8)
        self.assertRaisesRegex(PhysicsError, "use q.run", lambda: c.S(4) * c.ket(0))
        s = exp(0.6 * (c.a.dag * d.a.dag - c.a * d.a)) * (c.ket(0) * d.ket(0) * qubit().ket(1))
        self.assertAlmostEqual(s.mean(d.n), np.sinh(0.6) ** 2, 10)
        F, G = fermion(), fermion()  # blocks that are no bands take the same steps
        s = exp(-0.5j * np.pi * (c.n + 1) * (F.a.dag * G.a + G.a.dag * F.a)) * (c.ket(2) * F.ket(1) * G.ket(0))
        self.assertAlmostEqual(s.mean(G.n), 1, 10)

    def test_lookalike(self):  # a part made again by a cell that ran twice
        a, b = Part("a", 2, "qudit"), Part("a", 3, "qudit")
        self.assertRaisesRegex(PhysicsError, "dim=2.*dim=3.*same size", state([1, 0], a).mean, op(np.eye(3), b))
        a, b = Part(None, 2, "qubit"), Part(None, 2, "qubit")  # unnamed: maybe just not in the state
        self.assertRaisesRegex(PhysicsError, "no b. Its parts are a: .*re-ran", state([1, 0], a).mean, op(Z, b))
        S = [qubit() for _ in range(3)]
        psi = S[1].ket(1) * S[2].ket(0)
        self.assertRaisesRegex(PhysicsError, r"no S\[0\]. Its parts are S\[1\], S\[2\]:", lambda: S[0].h * psi)
        self.assertRaisesRegex(PhysicsError, r"not S\[1\], S\[2\] and S\[0\]\.", lambda: psi + S[0].ket(0))
        k = sweep(np.array([10, 20]) * GHz)
        self.assertIn("GHz", repr(State([p], [2], np.ones((2, 2, 1)) / 2**0.5, axis=k)))

    def test_hunt(self):  # finds of the gates and notebook hunts
        Y = np.array([[0, -1j], [1j, 0]])
        q3 = Part("q3", 3, "qudit")
        k = [state(np.eye(3)[i], q3) for i in range(3)]
        np.testing.assert_allclose(abs((k[0] + k[1] + k[2]).v.ravel()) ** 2, [1 / 3] * 3)  # an equal mix
        np.testing.assert_allclose(abs(sum(k).v.ravel()) ** 2, [1 / 3] * 3)  # sum() starts at 0
        np.testing.assert_allclose(abs((zero + one - one).v.ravel()) ** 2, [1, 0], atol=1e-12)
        plus = zero + one
        self.assertEqual(set(plus.measure([1e-11 * z])), {(1e-11,), (-1e-11,)})  # small outcomes stay apart
        trip = state(np.array([0, 1, 1, 0]) / 2**0.5, p, r)
        J = op(
            0.91275557735 * (np.kron(X, X) + np.kron(Y, Y) + np.kron(Z, Z)), p, r
        )  # its eigenvalue on a rounding edge
        P = op(np.outer(trip.v[:, 0], trip.v[:, 0].conj()), p, r)
        self.assertEqual(trip.measure([J, P], shots=2000), {(0.91275557735, 1.0): 2000})  # one outcome, Lueders rule
        self.assertEqual({repr(a) for (a,) in plus.measure([5 * GHz * z])}, {"5 GHz", "-5 GHz"})
        for f in np.random.default_rng(0).random(300):  # an outcome is found by its value, whatever its digits
            self.assertEqual(sum(plus.measure([f * GHz * z], 10)[(a * f * GHz,)] for a in (1, -1)), 10)
        n = (zero * state([1, 0], r)).measure([x_p + x_r])  # 0 comes out as 0, not as 1e-16
        self.assertEqual(set(n), {(-2,), (0,), (2,)})
        for a, b in ((x @ zero, x * zero), (zero @ state([0, 1], r), zero * state([0, 1], r))):  # @ as in QuTiP
            np.testing.assert_array_equal(a.v, b.v)
        self.assertEqual(repr(x @ z), repr(x * z))
        self.assertRaisesRegex(PhysicsError, "goes first", lambda: zero @ x)
        self.assertRaises(TypeError, lambda: x @ np.array([1, 0]))  # not a list of numbers
        self.assertRaisesRegex(PhysicsError, "chance 0", lambda: op(np.diag([0, 1]), p) * zero)
        for bad in (-1, 1.5, True):
            self.assertRaisesRegex(PhysicsError, "shots", zero.measure, z, bad)
        self.assertRaisesRegex(PhysicsError, "operators", zero.measure, "z")
        self.assertRaisesRegex(PhysicsError, "parts to keep", zero.part)
        self.assertEqual(state([1, 0], Part(None, None, "mode")).wigner().shape, (121, 121))  # the only mode
        self.assertRaisesRegex(PhysicsError, "pass the mode", bell.wigner)

    def test_tutorials(self):  # list nine of the hunt
        A, c, d = qubit(), mode(), mode(dim=10)
        rho = np.diag([1.0, 0])
        self.assertRaisesRegex(PhysicsError, "adds kets", lambda: state(rho, A) + state(rho, A))
        s = c.D(2) * c.S(1.0) * c.ket(0)  # gates one after another, each on the state
        self.assertAlmostEqual(s.mean(c.n), 4 + np.sinh(1) ** 2, 8)
        self.assertAlmostEqual((c.D(2).dag * (c.D(2) * c.ket(0))).mean(c.n), 0, 8)
        a, b = mode("a", dim=600), mode("b", dim=600)  # 360,000 levels: a dense matrix would not fit anywhere
        psi = a.coherent(2) * b.coherent(1)
        self.assertAlmostEqual(psi.mean(a.n * b.n), 4, 8)
        self.assertIsInstance(psi.mean(a.n * b.n), float)
        self.assertIsInstance(c.coherent(1).mean(c.a), complex)
        self.assertAlmostEqual(d.ket(9).mean(d.x**2), 9.5)  # a set size: multiply with room, then cut
        self.assertAlmostEqual(d.ket(9).mean(d.a * d.a.dag - d.a.dag * d.a), 1)
        self.assertRaisesRegex(PhysicsError, "takes an operator", A.ket(0).mean, 3)

    def test_review(self):  # the review of fixa
        A, B, c = qubit(), qubit(), mode()
        for g in (c.D(0), c.S(0), exp(0 * c.n)):  # a gate that does nothing
            self.assertAlmostEqual((g * c.ket(1)).mean(c.n), 1)
        self.assertAlmostEqual((exp(-1j * 0 * A.z) * A.ket(0)).mean(A.z), 1)
        t0, th = time.time(), 2 * np.pi * 5e9 * 1e-6  # big phases go through the eigh matrix, at once
        self.assertAlmostEqual((exp(-1j * (5 * GHz) * (1 * us) * A.z) * (A.h * A.ket(0))).mean(A.x), np.cos(2 * th), 6)
        exp(-1j * 2 * np.pi * 5e9 * A.z) * A.ket(0)
        a = (exp(-1j * (5 * GHz) * (100 * ns) * c.n) * c.coherent(2)).mean(c.a)
        self.assertAlmostEqual(abs(a - 2 * np.exp(-1j * th / 10)), 0, 6)
        self.assertAlmostEqual((exp(-20j * c.n * c.n) * c.coherent(1)).mean(c.n), 1, 9)
        self.assertLess(time.time() - t0, 5)
        m = np.diag(np.sqrt(np.arange(1, 300)), 1)  # a gate on a mode of free size is as right as tails cut at 1e-18
        want, v = expm((m @ m - m.T @ m.T) / 2)[:, 0], (c.S(1) * c.ket(0)).v[:, 0]
        self.assertLess(abs(v - want[: len(v)]).max(), 1e-9)  # was 6e-7
        s = A.n * (A.ket(0) + A.ket(1)) + A.ket(0)  # o v keeps its length for the next +
        np.testing.assert_allclose(abs(s.v[:, 0]) ** 2, [0.5, 0.5])
        k = [0.1, 0.2]
        self.assertRaisesRegex(
            PhysicsError, "separate lists", lambda: A.rx(k) * A.ket(0) * (B.rx([0.1, 0.2]) * B.ket(0))
        )
        d = mode(dim=10)
        self.assertAlmostEqual((A.ket(0) * d.ket(0)).mean(1e8 * d.n + 1j * A.z), 1j)
        self.assertAlmostEqual(A.ket(1).mean(5 * GHz * A.n) / GHz, 5)  # a mean keeps its unit, as measure does
        self.assertAlmostEqual((A.h * A.ket(0)).var(5 * GHz * A.z) / GHz**2, 25)
        self.assertIn("GHz", repr(A.ket(1).mean(5 * GHz * A.n)))
        b1, b2 = mode("b1", dim=40), mode("b2", dim=40)  # 1600 levels: steps on the state, not a 1600-level eigh
        bs = 0.5 * (b1.a.dag * b2.a + b1.a * b2.a.dag)
        self.assertAlmostEqual((exp(-1j * bs) * b1.D(1) * (b1.ket(0) * b2.ket(0))).mean(b1.n + b2.n), 1, 9)
        self.assertRaisesRegex(PhysicsError, "too far", lambda: exp(-1e6j * bs) * (b1.ket(1) * b2.ket(0)))

    def test_copies(self):  # pickle and deepcopy, after operators were made on first use
        c = mode("c")
        psi = c.ket(1)
        c.n, c.x
        self.assertAlmostEqual(pickle.loads(pickle.dumps(psi)).mean(c.n), 1)
        d = mode()
        self.assertAlmostEqual(copy.deepcopy(d.ket(2)).mean(d.n), 2)
        T = transmon(20, 0.25)
        self.assertEqual(pickle.loads(pickle.dumps(T)).H.terms[0].f[0].name, "H")
        self.assertEqual(repr(c.n), "c.n")
        T = transmon([20, 21], 0.25)
        B, j = qubit(), spin(1)
        for o in (  # operators too, for worker pools, and an unnamed part is still the parent's
            d.a.dag * B.a,
            d.D(0.3).dag * d.S(0.2),
            B.h * B.rx(0.3),
            j.jx * j.jz,
            op(np.diag([1, 2, 3]), d),
            exp(-0.3j * (d.a * B.a.dag + d.a.dag * B.a)),
            T.H * cos(0),
        ):
            x = pickle.loads(pickle.dumps(o))
            self.assertEqual(x.parts, o.parts)
            n = [p.dim or 5 for p in o.parts]
            np.testing.assert_array_equal(mat(x, o.parts, n), mat(o, o.parts, n))
        self.assertNotEqual(qubit(), qubit())
        self.assertNotIn("0x", repr(c.D(1)))
        A = qubit()
        self.assertRaisesRegex(PhysicsError, "not a function", A.h)
        self.assertEqual(len(sweeps(*(x.c for x in ((0.5, 1.0) * A.z).terms))), 1)  # a tuple is a list
        for bad in (1j, np.nan, "pi"):
            self.assertRaises(PhysicsError, A.rx, bad)
        self.assertRaises(PhysicsError, A.ket, True)
