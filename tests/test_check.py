import subprocess
import sys
import unittest
from math import lgamma
from types import SimpleNamespace

import numpy as np

from qlay import check
from qlay.check import PhysicsError
from qlay.fn import cos, data, exp, fn, sin, t
from qlay.low import mat
from qlay.op import Op, Part, Prim, Term
from qlay.parts import mode
from qlay.units import GHz, MHz, mK, ms, ns, us


def lower(d):
    return np.diag(np.sqrt(np.arange(1, d[0])), 1).astype(complex)


def number(d):
    return np.diag(np.arange(d[0])).astype(complex)


def one(p, name, m):  # an operator on one part, made by hand as parts.py would
    return Op([Term(fn(1), (Prim((p,), name, m),))])


class Check(unittest.TestCase):
    def test_import(self):  # units alone, before anything else: no import circle
        subprocess.run([sys.executable, "-c", "import qlay.units"], check=True)

    def test_herm(self):
        c, A = Part(None, None, "mode"), Part(None, 2, "qubit")
        ca, Aa, n = one(c, "a", lower), one(A, "a", lower), one(c, "n", number)
        H = 0.1 * ca.dag * Aa
        with self.assertRaisesRegex(PhysicsError, r"real energies.*no partner: 0\.1\*c\.a\.dag\*A\.a\. Add its mirror"):
            check.herm(H)
        check.herm(H + 0.1 * ca * Aa.dag)  # its mirror, as the message says
        check.herm(H + 0.1 * Aa.dag * ca)  # the same mirror, written the other way round
        self.assertRaisesRegex(PhysicsError, "Make the partner 0.1", check.herm, H + 0.2 * ca * Aa.dag)
        self.assertRaisesRegex(PhysicsError, "own mirror", check.herm, 0.1j * n)
        check.herm(0.1 * n + ca.dag * ca)
        self.assertRaisesRegex(PhysicsError, r"10 MHz\*c\.a\.dag", check.herm, 10 * MHz * ca.dag * Aa)  # in its unit
        self.assertRaisesRegex(PhysicsError, "real number", check.herm, 1j)
        # right physics written in another order: no term has a partner, but the matrix is its own mirror
        check.herm(ca * n + n * ca.dag)
        check.herm(ca * n + ca.dag * n + ca.dag)
        X, Y = one(A, "x", lambda d: np.array([[0, 1], [1, 0]], complex)), one(
            A, "y", lambda d: np.array([[0, -1j], [1j, 0]])
        )
        check.herm(1j * X * Y)  # -z
        check.herm(cos(t) * (ca * n + n * ca.dag) + 0.1 * Aa.dag * ca + 0.1 * ca.dag * Aa, [0, 5])
        self.assertRaisesRegex(PhysicsError, "no partner: c.a\\*c.n", check.herm, ca * n + ca.dag * n)  # really wrong
        self.assertRaisesRegex(PhysicsError, r"no partner: A\.x\*A\.y", check.herm, X * Y)  # i z
        check.herm(1)

    def test_herm_in_time(self):  # at the run's own times; without them, what changes with time waits for the run
        c = Part(None, None, "mode")
        ca = one(c, "a", lower)
        check.herm(cos(t) * (ca + ca.dag), [0, 10])
        bad = exp(1j * t) * (ca + ca.dag)  # real at t = 0 only
        check.herm(bad)
        self.assertRaisesRegex(PhysicsError, "do not match", check.herm, bad, [0, 10])
        check.herm(exp(1j * t) * ca + exp(-1j * t) * ca.dag, [0, 10])
        d1, d2 = 5 * GHz, 4.9 * GHz  # fast phases at ns times, as in a real run
        g = exp(1j * (d1 - d2) * t) * ca * ca + exp(-1j * d1 * t) * exp(1j * d2 * t) * ca.dag * ca.dag
        check.herm(0.01 * GHz * g, 100 * ns)
        with self.assertRaisesRegex(PhysicsError, "NaN or infinity.*Change its formula"):
            check.herm((sin(t) / t) * (ca + ca.dag), [0, 1])
        check.herm((sin(t) / (t + 1e-12)) * (ca + ca.dag), [0, 1])
        from unittest import mock

        from qlay import fn as F

        with mock.patch.object(F, "at", wraps=F.at) as at:  # each formula at all 1000 times in one call
            check.herm(cos(t) * (ca + ca.dag), [0, 10])
        self.assertLessEqual(at.call_count, 2)

    def test_herm_fermions(self):  # term order carries a sign between fermions; the dense matrix agrees
        f, g = Part(None, 2, "fermion"), Part(None, 2, "fermion")
        fa, ga = one(f, "a", lower), one(g, "a", lower)
        for H, ok in [
            (fa.dag * ga + ga.dag * fa, True),
            (fa.dag * ga + fa * ga.dag, False),
            (fa * ga + ga.dag * fa.dag, True),
        ]:
            m = mat(H, [f, g], [2, 2])
            self.assertEqual(np.allclose(m, m.conj().T), ok)
            if ok:
                check.herm(H)
            else:
                self.assertRaises(PhysicsError, check.herm, H)

    def test_state(self):
        with self.assertRaisesRegex(PhysicsError, "-50% chance"):
            check.rho(np.diag([1.5, -0.5]), 1e-4)
        self.assertRaisesRegex(PhysicsError, "-0.02% chance", check.rho, np.diag([1 + 2e-4, -2e-4]), 1e-4)
        v = check.rho(np.diag([1 + 1e-6, -1e-6]), 1e-4)  # a small slip is repaired
        np.testing.assert_allclose(v @ v.conj().T, np.diag([1, 0]), atol=1e-12)
        v = np.array([1, 1])
        self.assertRaisesRegex(PhysicsError, "total.*v / np.linalg.norm", check.rho, v, 1e-4)
        check.rho(v / np.linalg.norm(v), 1e-4)
        r = np.diag([1.0, 1.0])
        self.assertRaisesRegex(PhysicsError, "total.*rho / np.trace", check.rho, r, 1e-4)
        check.rho(r / np.trace(r), 1e-4)
        np.testing.assert_allclose(check.rho([0.6, 0.8j], 1e-4), [[0.6], [0.8j]])
        np.testing.assert_allclose(check.rho([[0.6], [0.8j]], 1e-4), [[0.6], [0.8j]])  # a column, as QuTiP gives
        self.assertRaisesRegex(PhysicsError, "nothing left", check.total, np.zeros((2, 1)))
        import qlay as q

        A = q.qubit()
        self.assertRaisesRegex(PhysicsError, "leaves nothing of .*: that outcome has chance 0", lambda: A.n * A.ket(0))
        np.testing.assert_allclose(check.total(np.array([[1], [1]])), [[0.5**0.5], [0.5**0.5]])

    def test_rate(self):
        self.assertRaisesRegex(
            PhysicsError, "loss can't be negative, you gave -1e-09. Use 0 or more", check.rate, -1e-9, "loss"
        )
        check.rate(0, "loss")
        check.rate(data([0, 1, 1.001, 2], [1, 1, 0, 0]), "loss", np.linspace(0, 2, 2001))  # a step down stays 0 or more
        self.assertRaisesRegex(PhysicsError, "-0.05", check.rate, [0.1, -0.05], "loss")
        for bad in (0.1 + 0.1j, (-0.01) ** 0.5, np.nan):
            self.assertRaisesRegex(PhysicsError, "loss must be a real number", check.rate, bad, "loss")
        # one that changes with time is checked over the whole run, and says when it goes below 0
        check.rate(cos(t), "loss")  # no run yet: the run checks it
        check.rate(cos(t), "loss", 1.5)
        self.assertRaisesRegex(PhysicsError, "you gave -.* at t = 1.57", check.rate, cos(t), "loss", 2)
        check.rate(0.1 * (1 - t / 10), "loss", 10)
        self.assertRaisesRegex(PhysicsError, "at t = 0.25 ns", check.rate, 1 * GHz * cos(1 * GHz * t), "loss", 1 * ns)
        check.rate(1 * MHz * (1 - t / (1 * us)), "loss", 1 * us)

    def test_times(self):
        with self.assertRaisesRegex(
            PhysicsError, "T2 can be at most twice T1: 160 us here, you gave 200 us. Use T2 = 160 us"
        ):
            check.times(80 * us, 200 * us)
        check.times(80 * us, 160 * us)
        check.times(50 * us, 0.1 * ms)  # 2 T1 in other units
        self.assertRaisesRegex(PhysicsError, "at most twice T1", check.times, 10, 20.01)
        check.times(10, 20)
        self.assertRaisesRegex(PhysicsError, "above 0", check.times, 0, 1)
        self.assertRaisesRegex(PhysicsError, "same unit", check.times, 80 * us, 100)

    def test_temp(self):
        cavity, qubit = Part(None, None, "mode"), Part(None, 2, "qubit")
        self.assertRaisesRegex(
            PhysicsError, "can't be below 0 K for a cavity, you gave -20 mK", check.temp, -20 * mK, cavity
        )
        self.assertRaisesRegex(PhysicsError, "photons can't be below 0, you gave -1e-09", check.temp, -1e-9, cavity)
        check.temp(0, cavity)
        check.temp(0 * mK, cavity)
        check.temp(-20 * mK, qubit)  # a turned-over qubit has a temperature below 0 K
        with self.assertRaisesRegex(PhysicsError, "use gain, or thermal"):
            check.temp(-0.1, qubit)  # no temperature gives -0.1 photons
        self.assertRaisesRegex(PhysicsError, "real number", check.temp, 0.1j, cavity)
        self.assertRaisesRegex(PhysicsError, "below 0", check.temp, -0.1, "bath")
        check.temp(-0.5, qubit, hot=True)  # thermal(T=-0.5, w=1) in plain numbers: a qubit turned over

    def test_spin(self):
        self.assertRaisesRegex(PhysicsError, r"a spin is 1/2, 1, 3/2, \.\.\., you gave 0.7", check.spin, 0.7)
        self.assertRaisesRegex(PhysicsError, "you gave 0", check.spin, 0)
        check.spin(3 / 2)
        check.spin(1)

    def test_size(self):
        n = np.arange(200)
        chances = np.exp(-25 + n * np.log(25) - np.array([lgamma(k + 1) for k in n]))  # coherent(5)
        c = Part(None, None, "mode")
        self.assertRaisesRegex(
            PhysicsError, "c, needs about 50 levels, you set 10. Set dim to 50", check.size, c, 10, chances
        )
        check.size(c, 50, chances)

    def test_finite(self):
        self.assertRaisesRegex(PhysicsError, "n can't be NaN", check.finite, np.nan, "n")
        self.assertRaisesRegex(PhysicsError, "infinity", check.finite, [1, np.inf], "n")
        check.finite(1.0, "n")
        check.finite(1 + 2j, "alpha")

    def test_units(self):
        c = Part(None, None, "mode")
        n = one(c, "n", number)
        with self.assertRaisesRegex(PhysicsError, "t has no unit, but H has one .a rate.. Give every number a unit"):
            check.units(5 * GHz * n, 10, None)
        check.units(5 * GHz * n, 10 * ns, None)
        from unittest import mock

        with mock.patch.object(check, "_term", side_effect=AssertionError("named a right term")):
            check.units(5 * GHz * n, 10 * ns, [[(1 / (80 * us)) ** 0.5 * n]])  # nothing wrong: no names built
        self.assertRaisesRegex(PhysicsError, "no unit", check.units, 5 * GHz * n + 0.1 * n * n, 10 * ns, None)
        self.assertRaisesRegex(PhysicsError, "no unit", check.units, 5 * GHz * n, 10 * ns, [[0.1 * n]])
        check.units(5 * GHz * n, 10 * ns, [[(1 / (80 * us)) ** 0.5 * n]])
        check.units(5 * n, 10, [[0.1 * n]])
        check.units(0, 10, None)
        self.assertRaisesRegex(
            PhysicsError, "t is a rate, but should be a time. Use .* ns", check.units, 5 * GHz * n, 10 * GHz, None
        )
        # t takes the run's time unit, and sin, cos and exp take numbers with none
        self.assertRaisesRegex(
            PhysicsError, r"as in cos\(5 \* q.GHz \* t\)", check.units, 1 * GHz * cos(5 * t) * n, 10 * ns, None
        )
        check.units(1 * GHz * cos(5 * GHz * t) * n, 10 * ns, None)
        H = 5 * GHz * n + 1 * GHz * cos(5 * GHz * t) * n
        self.assertRaisesRegex(PhysicsError, "t has none.*t = 100 \\* q.ns", check.units, H, 10, None)
        check.units(H, 100 * ns, None)
        # so does a measured curve's time axis
        pulse = data([0, 1, 2], [0, 1, 0]) * n
        with self.assertRaisesRegex(PhysicsError, "curve's times have no unit.*q.data\\(times \\* q.ns, values\\)"):
            check.units(5 * GHz * n + pulse, 10 * ns, None)
        check.units(5 * n + pulse, 10, None)
        pulse = data([0, 1, 2] * ns, [0, 1, 0] * GHz) * n
        check.units(5 * GHz * n + pulse, 10 * ns, None)
        self.assertRaisesRegex(PhysicsError, "t has no unit", check.units, pulse, 10, None)

    def test_known(self):
        c, old = Part(None, None, "mode"), Part(None, None, "mode")
        H = one(c, "a", lower)
        with self.assertRaisesRegex(PhysicsError, "This mode, old, isn't in H.*or add it to start"):
            check.known([old], H, None)
        check.known([c], H, None)
        self.assertRaisesRegex(PhysicsError, "H acts on one mode", check.known, [old], H, SimpleNamespace(parts=[old]))
        check.known([old], H, SimpleNamespace(parts=[c, old]))  # two modes, joined
        check.known([old], one(Part(None, 2, "qubit"), "a", lower), None, [old])  # the only mode, in the noise: new
        self.assertRaisesRegex(PhysicsError, "This mode, old,", check.known, [old], H, None, [old])
        _ = old  # IPython's last output is not a name for it
        self.assertRaisesRegex(PhysicsError, "This mode, old,", check.known, [old], H, None)
        self.assertRaisesRegex(PhysicsError, "This mode isn't", check.known, [Part(None, None, "mode")], H, None)

    def test_size(self):  # a chance p left out moves a state by sqrt(p), and a mixture by p
        c = mode(dim=12)
        self.assertRaisesRegex(PhysicsError, "c, needs about 20 levels, you set 12", c.coherent, 1.5)  # 4e-5 left out
        self.assertEqual(mode(dim=20).coherent(1.5).dims, [20])
        self.assertEqual(c.thermal(0.5).dims, [12])  # 2e-6 left out

    def test_out(self):
        v = np.array([[0.6], [0.8]])
        check.out(v, 1e-4)
        check.out(v * (1 + 1e-5), 1e-4)
        self.assertRaisesRegex(PhysicsError, "tol", check.out, v * 0.98, 1e-4)
        self.assertRaises(PhysicsError, check.out, v * np.nan, 1e-4)


if __name__ == "__main__":
    unittest.main()
