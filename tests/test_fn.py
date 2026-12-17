"""Units and numbers that change: docs/contract.md section 3, units.py and fn.py."""

import unittest

import numpy as np
from scipy.interpolate import PchipInterpolator

from qlay import _core as core
from qlay._abi import pack
from qlay.check import PhysicsError
from qlay.fn import at, cos, data, exp, fn, gauss, sin, sweep, sweeps, t, tape
from qlay.units import GHz, J, MHz, eV, meV, split, us


class Fn(unittest.TestCase):
    def test_list_memory(self):  # one list object is one sweep, however many lists come between
        ks = [0.1, 0.2]
        a = fn(ks)
        [fn([i, i + 1]) for i in range(100)]
        self.assertIs(fn(ks).axis, a.axis)
        ks.append(0.3)  # a list that grew is a new sweep, not a raw numpy error
        self.assertEqual(len(fn(ks).vals), 3)
        self.assertIsNot(fn(ks).axis, a.axis)

    def test_units(self):
        self.assertAlmostEqual(float(5 * GHz / GHz), 5)
        self.assertAlmostEqual(split(1 / (80 * us))[0], 12500)
        self.assertEqual(split(1 / (80 * us))[1], (-1, 0))
        self.assertAlmostEqual(split((8 * GHz * GHz) ** 0.5)[0], 8**0.5 * 2e9 * np.pi, delta=1)
        for bad in (lambda: 1 * GHz + 1 * us, lambda: 1 * GHz + 1, lambda: float(1 * GHz), lambda: fn(GHz) + cos(t)):
            self.assertRaises(PhysicsError, bad)
        with self.assertRaisesRegex(PhysicsError, "1 GHz.* 1 "):  # names both
            1 * GHz + 1
        self.assertEqual(repr(6.063 * GHz), "6.06 GHz")
        self.assertEqual((fn(2) * 3).op, "num")  # plain numbers fold at once
        self.assertEqual(split([4.9 * GHz, 5 * GHz])[1], (-1, 0))
        self.assertEqual(split(np.zeros(3) + 5 * GHz)[0].shape, (3,))
        self.assertRaises(PhysicsError, split, [1 * GHz, 1 * us])
        self.assertEqual(np.cos(2 * t).op, "cos")
        self.assertEqual((np.array([1, 2]) * t).args[0].op, "sweep")
        self.assertRaises(PhysicsError, np.linspace, 0, 100 * us, 3)

    def test_equal(self):  # to 10 digits, and equal ones have one hash; an array answers for each value
        a = 5 * GHz
        for b in (5 * GHz, 5000 * MHz, 5 * GHz * (1 + 1e-14), np.float64(5) * GHz):
            self.assertIs(a == b, True)
            self.assertIs(a != b, False)
            self.assertEqual({a: 1}[b], 1)
        for b in (5.001 * GHz, 5 * us, 5, a.val, "5 GHz", None):
            self.assertFalse(a == b)
            self.assertTrue(a != b)
        self.assertTrue(0 * GHz == 0 == 0 * us and hash(0 * GHz) == hash(-0.0 * us) == hash(0))  # 0 needs no unit
        t = np.array([0, 5, 10]) * us
        np.testing.assert_array_equal(t == 5 * us, [False, True, False])
        np.testing.assert_array_equal(t != 5 * us, [True, False, True])
        np.testing.assert_array_equal(t == t, [True] * 3)
        self.assertRaises(TypeError, hash, t)
        np.testing.assert_array_equal(t < 5 * us, [True, False, False])  # a mask, as in r.t[r.t < 5 * q.us]
        np.testing.assert_array_equal(t <= 5 * us, [True, True, False])
        np.testing.assert_array_equal(0 < t, [False, True, True])  # 0 needs no unit
        self.assertEqual([x / us for x in (t[t > 5 * us][0], max(t))], [10, 10])
        self.assertIs(4 * GHz < a, True)
        b = a * (1 + 1e-14)  # equal, so neither less nor more
        self.assertEqual([a < b, a > b, a <= b, a >= b], [False, False, True, True])
        self.assertRaisesRegex(PhysicsError, "5 GHz.* 1 us", lambda: a < 1 * us)
        self.assertRaises(PhysicsError, lambda: a >= 1)

    def test_unit_arrays(self):
        import matplotlib.pyplot as plt

        e = np.array([0, 6.063, 11.85]) * GHz
        self.assertEqual(repr(e[1] - e[0]), "6.06 GHz")
        self.assertEqual((len(e), len(e[1:])), (3, 2))
        np.testing.assert_allclose([float(x / GHz) for x in e], [0, 6.063, 11.85])
        self.assertEqual(repr(2.0 * GHz * np.float64(3)), "6 GHz")
        self.assertTrue(5 * GHz)
        for bad in (lambda: np.asarray(e), lambda: np.sin(e), lambda: np.sort(e), lambda: plt.plot(e, [1, 2, 3])):
            with self.assertRaisesRegex(PhysicsError, "r.t / q.us"):
                bad()
        plt.close("all")
        self.assertRaises(TypeError, len, 5 * GHz)
        self.assertEqual(f"{50e-9 * GHz / GHz * us / us:g}", "5e-08")  # no unit left: a plain number
        self.assertEqual(f"{e[1]:.3g}", "6.06 GHz")
        z = np.array([[3 + 4j, 1], [0, -2j]]) * MHz  # as r.record and optics.scatter give them
        for f in (np.mean, np.sum, np.std, abs, lambda x: x.conj(), lambda x: x.real, lambda x: x.imag):
            np.testing.assert_allclose(f(z) / MHz, f(z / MHz))
        np.testing.assert_allclose(z.var(axis=0) / MHz**2, np.var(z / MHz, axis=0))
        np.testing.assert_allclose(abs(z) ** 2 / MHz**2, [[25, 1], [0, 4]])
        self.assertEqual((z.shape, (5 * GHz).shape, abs(z).max(), abs(z).min()), ((2, 2), (), 5 * MHz, 0))

    def test_energies(self):  # E / hbar
        import qutip as qt

        for name, u in (("meV", meV), ("J", J)):
            self.assertAlmostEqual(u / GHz / qt.convert_unit(1, name, "GHz"), 1, 6)  # its constants have 8 digits
        self.assertEqual((1000 * meV, 1.602176634e-19 * J), (eV, eV))
        self.assertEqual(repr(1 * meV), "242 GHz")

    def test_values(self):
        k, m = sweep([1, 2]), sweep([10, 20, 30])
        f = fn(3) * cos(2 * t) + k
        np.testing.assert_allclose(at(f, 0.5, sweeps(f)), 3 * np.cos(1) + np.array([1, 2]))
        self.assertEqual(sweeps(k * k, k), [k])
        np.testing.assert_allclose(at(k + m, 0, sweeps(k, m)), [11, 21, 31, 12, 22, 32])  # first one slowest
        with self.assertRaisesRegex(PhysicsError, "q.sweep"):
            sweeps(fn([1, 2]), fn([3, 4]))

    def test_tape(self):  # what the core computes is what at() says
        k = sweep([0.5, 2])
        f = exp(1j * k * t) * gauss(1, 0.3) / (2 + sin(t)) ** 2 + data([0, 1, 2], [0, 1, 0])
        s, num, data_ = sweeps(f), [], []
        code = tape(f, s, num, data_)
        one = (0, 2, pack(np.ones(2, complex)))
        p = {"dims": [2], "cap": [2], "batch": 2, "loc": [one], "h": [], "l": [], "track": [[([(0, 0)], code)]]}
        p.update(num=pack(np.array(num)), data=data_)
        out = core.flow(p, pack(np.array([1, 0], complex)), 1, pack([0.0, 0.7]), 1e-6, False, "cpu")
        got = np.frombuffer(out["mean"], "<c16").reshape(2, 2)[:, 1]
        np.testing.assert_allclose(got, at(f, 0.7, s), atol=1e-12)

    def test_data(self):
        x, ts = np.linspace(0, np.pi, 50), np.linspace(0, np.pi, 5001)  # 50 points on a sine: right to 1e-3
        self.assertLess(abs(at(data(x, np.sin(x)), ts, [])[:, 0] - np.sin(ts)).max(), 1e-3)
        self.assertRaises(PhysicsError, data, [0, 2, 1], [1, 2, 3])  # times must rise
        self.assertRaises(PhysicsError, data, [0, 1], [1, np.nan])
        self.assertEqual(data([0, 1] * us, [1, 2]).tdim, (1, 0))
        self.assertRaises(PhysicsError, gauss, 1, 0)

    def test_hunt_noise(self):  # a measured rate keeps its sign between knots; what is not a number is refused
        ts = np.linspace(0, 5, 501)
        for x, y in (([0, 1, 2, 3, 4, 5], [0, 0, 1, 0, 0, 0]), ([0, 1, 1.1, 5], [0, 0, 1, 1])):
            self.assertGreaterEqual(at(data(x, y), ts, []).real.min(), 0)
            self.assertLessEqual(at(data(x, -np.array(y)), ts, []).real.max(), 0)
        for x, y in (  # Fritsch and Carlson's slopes, as PCHIP's
            (np.linspace(0, 5, 9), 2 + np.sin(np.linspace(0, 5, 9))),
            ([0, 1, 3], [0, 1, -1]),
            ([0, 2], [1, -1]),
            (np.sort(np.random.default_rng(1).random(30)) * 5, np.cos(np.arange(30))),
        ):
            want = PchipInterpolator(x, y)(np.clip(ts, x[0], x[-1]))
            np.testing.assert_allclose(at(data(x, y), ts, [])[:, 0].real, want, atol=1e-12)
        v = at(data([0, 0.5, 0.5000001, 1], [0, 0, 1, 1]), np.linspace(0.4, 0.6, 200001), [])[:, 0].real
        self.assertTrue(0 <= v.min() and v.max() <= 1)  # a short gap next to a long one swung to 1.9e6
        np.testing.assert_allclose(at(data([0, 1, 1.5, 4], [1, 3, 4, 9]), ts * 0.8, [])[:, 0], 1 + 1.6 * ts, atol=1e-12)
        for bad in (None, "0.1", True, ["a"]):
            self.assertRaisesRegex(PhysicsError, "takes a number", fn, bad)

    def test_hunt_tutorials(self):  # what QuTiP users try with time gets a plain message
        from qlay.parts import qubit

        A = qubit()
        self.assertRaisesRegex(PhysicsError, "q.data", lambda: A.x * (lambda t: np.cos(t)))
        self.assertRaisesRegex(PhysicsError, "q.data", lambda: (lambda t: 1) * A.x)
        self.assertRaisesRegex(PhysicsError, "abs.*q.t", abs, t - 1)
        self.assertRaisesRegex(PhysicsError, "heaviside.*q.data", np.heaviside, t - 1, 1)


if __name__ == "__main__":
    unittest.main()
