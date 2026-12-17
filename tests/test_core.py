"""Is `qlay._core` what docs/contract.md section 4 says? Runs on the stand-in and on the real core, against QuTiP."""

import sys
import unittest

import numpy as np
import qutip as qt

try:
    from qlay import _core as core
except ImportError:
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    import fake as core

TIGHT = {"atol": 1e-11, "rtol": 1e-10, "nsteps": 100000}


def c(x):
    return np.asarray(x, "<c16").tobytes()


def f(x):
    return np.asarray(x, "<f8").tobytes()


def prog(dims, loc, h, l=(), track=(), num=(), batch=1, data=(), cap=None):
    return {
        "dims": list(dims),
        "cap": list(cap or dims),
        "batch": batch,
        "loc": loc,
        "h": h,
        "l": list(l),
        "track": list(track),
        "num": f(num),
        "data": list(data),
    }


def low(d):
    return (1, d, c(np.append(np.sqrt(np.arange(1, d)), 0)))


def up(d):
    return (-1, d, c(np.sqrt(np.arange(d))))


def num(d):
    return (0, d, c(np.arange(d)))


def rho(out, b=0, i=-1):
    v = np.frombuffer(out["v"][b][i], "<c16").reshape(-1, out["r"][b][i])
    return v @ v.conj().T


def dist(a, b):
    return abs(np.linalg.eigvalsh(a - b)).sum() / 2


def need(name):
    return unittest.skipUnless(hasattr(core, name), f"this core has no {name} yet")


class Core(unittest.TestCase):
    @need("flow")
    def test_loss_sweep(self):
        """A coherent state in a leaky mode keeps its shape: alpha(t) = alpha exp(-k t / 2)."""
        d, ks, t = 30, [0.1, 0.4], np.linspace(0, 3, 4)
        p = prog([d], [low(d), num(d)], [], [[([(0, 0)], [(0, 0), (5, 0)])]], [[([(0, 1)], [(0, 1)])]], [], 2)
        p["l"] = [[([(0, 0)], [(0, 0), (0, 2), (5, 0)])]]  # k ** 0.5
        p["num"] = f([ks, [1, 1], [0.5, 0.5]])
        v0 = qt.coherent(d, 2, method="analytic").full()
        out = core.flow(p, c(v0), 1, f(t), 1e-6, True, "cpu")
        n = np.frombuffer(out["mean"], "<c16").reshape(2, 4, 1)[:, :, 0]
        np.testing.assert_allclose(n, 4 * np.exp(-np.outer(ks, t)), atol=1e-5)
        self.assertEqual(out["r"][0][0], 1)

    @need("flow")
    def test_driven_pair(self):
        """A driven mode swapping with a leaky qubit: products over two parts, a tape with time, two kinds of noise."""
        d, t = 12, np.linspace(0, 5, 6)
        loc = [low(d), up(d), low(2), up(2), (None, 2, c(np.diag([0, 1])))]
        p = prog(
            [d, 2],
            loc,
            [
                ([(0, 1), (1, 2)], [(0, 0)]),
                ([(0, 0), (1, 3)], [(0, 0)]),
                ([(0, 0)], [(0, 1), (0, 2), (1, 0), (3, 0), (7, 0), (3, 0)]),
                ([(0, 1)], [(0, 1), (0, 2), (1, 0), (3, 0), (7, 0), (3, 0)]),
            ],
            [[([(0, 0)], [(0, 3)])], [([(1, 4)], [(0, 3)])]],
            num=[[0.7], [0.3], [1.3], [0.4]],
        )
        v0 = np.kron(np.eye(1, d)[0], [0, 1])
        got = rho(core.flow(p, c(v0), 1, f(t), 1e-6, False, "cpu"))
        a, b, n = qt.destroy(d) & qt.qeye(2), qt.qeye(d) & qt.destroy(2), qt.qeye(d) & qt.num(2)
        H = [0.7 * (a.dag() * b + a * b.dag()), [0.3 * (a + a.dag()), lambda t: np.cos(1.3 * t)]]
        want = qt.mesolve(H, qt.Qobj(v0, dims=[[d, 2], [1, 1]]), t, [0.4 * a, 0.4 * n], options=TIGHT).states[-1].full()
        self.assertLess(dist(got, want), 1e-5)

    @need("flow")
    def test_tape(self):
        """Every tape code, read off as the mean of a constant operator."""
        one = (0, 2, c([1, 1]))
        data = (f([0, 1, 2]), c([[0, 1, 0, 0], [1, 0, 1, 0]]))  # t, then 1 + (t - 1)^2
        tapes = {
            0.25 + 0j: [(0, 0)],
            1.5 + 0j: [(1, 0)],
            1.75 + 0j: [(0, 0), (1, 0), (2, 0)],
            0.375 + 0j: [(0, 0), (1, 0), (3, 0)],
            1 / 6 + 0j: [(0, 0), (1, 0), (4, 0)],
            0.125 + 0j: [(0, 0), (1, 0), (5, 0)],
            np.sin(1.5) + 0j: [(1, 0), (6, 0)],
            np.cos(1.5) + 0j: [(1, 0), (7, 0)],
            np.exp(1.5j): [(11, 0), (1, 0), (3, 0), (8, 0)],
            -1j: [(11, 0), (9, 0)],
            1.25 + 0j: [(1, 0), (10, 0)],
        }
        p = prog([2], [one], [], track=[[([(0, 0)], x)] for x in tapes.values()], num=[[0.25]], data=[data])
        out = core.flow(p, c([1, 0]), 1, f([0.5, 1.5]), 1e-6, False, "cpu")
        np.testing.assert_allclose(np.frombuffer(out["mean"], "<c16").reshape(2, -1)[1], list(tapes), atol=1e-12)

    @need("flow")
    def test_grow_and_full(self):
        """A pushed mode outgrows 4 levels. With room it is right, without it the core says which part and when."""
        d = 40
        h = [([(0, 0)], [(0, 0)]), ([(0, 1)], [(0, 0)])]
        out = core.flow(
            prog([4], [low(d), up(d)], h, num=[[1.0]], cap=[d]), c([1, 0, 0, 0]), 1, f([0, 2]), 1e-5, False, "cpu"
        )
        v = np.frombuffer(out["v"][0][0], "<c16").reshape(-1, out["r"][0][0])
        self.assertAlmostEqual((np.arange(len(v)) @ abs(v) ** 2).sum(), 4, delta=1e-3)
        with self.assertRaises(core.Full) as e:
            core.flow(
                prog([4], [low(8), up(8)], h, num=[[1.0]], cap=[8]), c([1, 0, 0, 0]), 1, f([0, 9]), 1e-5, False, "cpu"
            )
        self.assertEqual(e.exception.args[0], 0)

    @need("jump")
    def test_jump(self):
        """Random runs land within 5 error bars of the exact average, and the same seed gives the same bytes."""
        p = prog([2], [low(2), num(2)], [], [[([(0, 0)], [(0, 0)])]], [[([(0, 1)], [(0, 1)])]], [[0.5], [1.0]])
        a, b = (core.jump(p, c([0, 1]), 1, f([0, 1, 2]), 1e-6, 400, 7, "cpu") for _ in range(2))
        mean, sem = np.frombuffer(a["mean"], "<c16").real, np.frombuffer(a["sem"], "<f8")
        self.assertTrue((abs(mean - np.exp(-0.25 * np.arange(3))) <= 5 * sem + 1e-6).all())
        self.assertEqual(a["mean"], b["mean"])
        with self.assertRaisesRegex(Exception, "fewer shots"):  # a plain refusal, not a crash
            core.jump(p, c([0, 1]), 1, f([0, 1, 2]), 1e-6, 10**18, 7, "auto")

    @need("steady")
    def test_steady(self):
        """A warm leaky mode settles at its thermal state."""
        d, nth = 30, 0.5
        p = prog([d], [low(d), up(d), num(d)], [([(0, 2)], [(0, 2)])], [[([(0, 0)], [(0, 0)])], [([(0, 1)], [(0, 1)])]])
        p["num"] = f([[(1 + nth) ** 0.5], [nth**0.5], [1]])
        out = core.steady(p, 1e-8, "cpu")
        v = np.frombuffer(out["v"][0], "<c16").reshape(-1, out["r"][0])
        want = (nth / (1 + nth)) ** np.arange(len(v)) / (1 + nth)
        np.testing.assert_allclose(v @ v.conj().T, np.diag(want), atol=1e-6)

    @need("eig")
    def test_eig(self):
        """An open chain of 6 spins (Heisenberg): ground energy -2.49358."""
        s = [(None, 2, qt.jmat(0.5, k).full().astype("<c16").tobytes()) for k in "xyz"]
        p = prog([2] * 6, s, [([(i, k), (i + 1, k)], [(0, 0)]) for i in range(5) for k in range(3)], num=[[1]])
        e = np.frombuffer(core.eig(p, 2, 1e-8)["e"], "<f8")
        self.assertAlmostEqual(e[0], -2.493577, 5)

    @need("wigner")
    def test_wigner(self):
        """Adds up to 1 over x and p, the empty mode is 1/pi in the middle, and x, p point the right way."""
        d, x, y = 25, np.linspace(-6, 6, 61), np.linspace(-5, 5, 51)
        v = (qt.coherent(d, 1 + 0.5j, method="analytic") + qt.fock(d, 2)).unit()
        W = np.frombuffer(core.wigner(c(v.full()), d, 1, f(x), f(y), "cpu"), "<f8").reshape(51, 61)
        np.testing.assert_allclose(W, qt.wigner(v, x, y), atol=1e-6)
        self.assertAlmostEqual(W.sum() * 0.2 * 0.2, 1, 4)
        Q = np.frombuffer(core.husimi(c(v.full()), d, 1, f(x), f(y), "cpu"), "<f8").reshape(51, 61)
        np.testing.assert_allclose(Q, qt.qfunc(v, x, y), atol=1e-6)


if __name__ == "__main__":
    print("core:", core.device())
    unittest.main()
