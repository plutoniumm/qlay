"""`_core.solve` against a dense table: X with (i w - L) X = b, L the whole right side of the master equation."""

import unittest
from functools import reduce

import numpy as np

from .test_core import c, core, f, low, need, num, prog, up

PART = {"a": low, "c": up, "n": num}
GHZ = 2e9 * np.pi


def dense(dims, x):
    """A sum of products as one matrix. x: (number, {part: name}) each"""

    def one(d, name):
        return {"a": np.diag(np.sqrt(np.arange(1, d)), 1), "c": np.diag(np.sqrt(np.arange(1, d)), -1)}.get(
            name, np.diag(np.arange(d)) if name else np.eye(d)
        )

    zero = np.zeros((np.prod(dims),) * 2)
    return sum((k * reduce(np.kron, [one(d, t.get(i)) for i, d in enumerate(dims)]) for k, t in x), zero)


def both(dims, h, l, track):
    """The same system as a prog and as a table on X row by row"""
    names = [(i, x) for i in range(len(dims)) for x in PART]
    nums = []

    def terms(x):
        nums.extend(k for k, _ in x)
        at = len(nums) - len(x)
        return [([(i, names.index((i, s))) for i, s in t.items()], [(0, at + j)]) for j, (_, t) in enumerate(x)]

    made = terms(h), [terms(x) for x in l], [terms(x) for x in track]
    p = prog(dims, [PART[x](dims[i]) for i, x in names], *made, num=np.reshape(nums, (-1, 1)))
    H, one = dense(dims, h), np.eye(np.prod(dims))
    table = -1j * (np.kron(H, one) - np.kron(one, H.T))
    for L in (dense(dims, x) for x in l):
        n = L.conj().T @ L
        table = table + np.kron(L, L.conj()) - (np.kron(n, one) + np.kron(one, n.T)) / 2
    return p, table


def scaled(h, l, s):
    return [(k * s, t) for k, t in h], [[(k * s**0.5, t) for k, t in x] for x in l]


JC = (
    [6, 2],
    [(1.0, {0: "a", 1: "c"}), (1.0, {0: "c", 1: "a"}), (0.4, {0: "a"}), (0.4, {0: "c"}), (0.7, {1: "n"})],
    [[(0.6, {0: "a"})], [(0.3, {0: "c"})], [(0.5, {1: "a"})], [(0.4, {1: "n"})]],
)
SYSTEMS = {
    "warm driven pair": JC,
    "cold qubit": ([2], [(1.0, {0: "n"})], [[(0.3, {0: "a"})]]),
    "driven mode": ([28], [(0.3, {0: "n"}), (1.5, {0: "a"}), (1.5, {0: "c"})], [[(1.0, {0: "a"})]]),
    "warm mode": ([24], [(1.0, {0: "n"})], [[(1.4, {0: "a"})], [(1.0, {0: "c"})]]),
    "slow part": (
        [3, 2],
        [(1.0, {0: "a", 1: "c"}), (1.0, {0: "c", 1: "a"}), (0.2, {0: "a"}), (0.2, {0: "c"})],
        [[(1.0, {0: "a"})], [(1e-3, {1: "n"})]],
    ),
    "no H": ([4], [], [[(1.0, {0: "a"})], [(0.5, {0: "c"})]]),
}


@need("solve")
class Solve(unittest.TestCase):
    def check(self, dims, h, l, b, w, tol=1e-8):
        track = [[(1.0, {0: "n"})], [(0.5, {0: "a"}), (2.0, {0: "c"})]]
        p, table = both(dims, h, l, track)
        n = int(np.prod(dims))
        out = core.solve(p, c(b), f(w), tol)
        x = np.frombuffer(out["x"], "<c16").reshape(len(w), n, n)
        mean = np.frombuffer(out["mean"], "<c16").reshape(len(w), len(track))
        err = np.frombuffer(out["err"], "<f8")
        self.assertEqual(err.shape, (len(w),))
        self.assertTrue((err <= tol).all(), err)
        for x, mean, w in zip(x, mean, w):
            a = 1j * w * np.eye(n * n) - table
            if w == 0:  # singular: the trace, none, takes the place of the first row
                a[0] = np.abs(table).max() * np.eye(n).ravel()
            want = np.linalg.solve(a, np.append(0, b.ravel()[1:]) if w == 0 else b.ravel()).reshape(n, n)
            self.assertLess(np.linalg.norm(x - want), 2 * tol * np.linalg.norm(want), w)
            for m, o in zip(mean, track):
                self.assertLess(abs(m - np.trace(dense(dims, o) @ x)), 1e-12 * n * np.linalg.norm(x))

    def test_table(self):
        """Small systems, warm, cold, driven and slow, at w below, at and above 0, also in rad/s at GHz."""
        rng = np.random.default_rng(1)
        w = np.array([-2.0, 0.0, 0.01, 0.7, 30.0])
        for name, (dims, h, l) in SYSTEMS.items():
            n = int(np.prod(dims))
            b = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
            b -= np.trace(b) / n * np.eye(n)
            for s in (1, GHZ):
                with self.subTest(name, s=s):
                    self.check(dims, *scaled(h, l, s), b, w * s)

    def test_trace(self):
        """With a trace, X holds tr b / (i w) of it. At w = 0 that has no answer."""
        dims, h, l = JC
        b = np.zeros((12, 12), complex)
        b[0, 0] = b[3, 4] = 1
        self.check(dims, h, l, b, np.array([-1.0, 1e-3, 5.0]))
        p, _ = both(dims, h, l, [])
        with self.assertRaisesRegex(core.Fail, "trace"):
            core.solve(p, c(b), f([1.0, 0.0]), 1e-6)

    def test_line(self):
        """The light of a warm leaky mode: a line of width k at the mode's own frequency."""
        d, nth, k, w0 = 40, 0.3, 0.5, 2.0
        l = [[((k * (1 + nth)) ** 0.5, {0: "a"})], [((k * nth) ** 0.5, {0: "c"})]]
        p, _ = both([d], [(w0, {0: "n"})], l, [[(1.0, {0: "c"})]])
        rho = np.diag((nth / (1 + nth)) ** np.arange(d) / (1 + nth))
        w = np.linspace(-1, 4, 101)
        out = core.solve(p, c(dense([d], [(1, {0: "a"})]) @ rho), f(w), 1e-8, keep=False)
        self.assertNotIn("x", out)
        np.testing.assert_allclose(np.frombuffer(out["mean"], "<c16"), nth / (1j * (w - w0) + k / 2), atol=1e-7)
