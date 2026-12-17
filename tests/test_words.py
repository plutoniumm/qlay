"""The names the owner added: s.rho, o.matrix, husimi and q.step. docs/contract.md sections 2 and 3."""

import unittest

import matplotlib
import numpy as np

import qlay as q
from qlay import PhysicsError, plot
from qlay.fn import at

matplotlib.use("Agg")


class Words(unittest.TestCase):
    def test_rho(self):
        A, c = q.qubit("A"), q.mode()
        a, b = A.ket(0), (A.ket(0) + A.ket(1)) / 2**0.5
        np.testing.assert_allclose(b.rho, np.full((2, 2), 0.5), atol=1e-15)
        m = q.state(0.3 * a.rho + 0.7 * b.rho, A)  # a mixture
        self.assertAlmostEqual(m.mean(A.n), 0.35)
        self.assertEqual(m.v.shape[-1], 2)
        self.assertRaisesRegex(PhysicsError, r"a\.rho.*, A\)", lambda: q.state(a.rho, A) + q.state(b.rho, A))
        self.assertEqual(c.coherent([1, 2]).rho.shape[0], 2)
        big = q.mode("x", dim=200).ket(0) * q.mode("y", dim=200).ket(0)  # its rho would take 26 GB
        self.assertRaisesRegex(PhysicsError, "GB.*part", lambda: big.rho)

    def test_matrix(self):
        A, B, c = q.qubit(), q.qubit(), q.mode()
        X, Z = np.array([[0, 1], [1, 0]]), np.diag([1, -1])
        np.testing.assert_allclose((A.z * B.x).matrix(), np.kron(Z, X))
        np.testing.assert_allclose((B.x * A.z).matrix(), np.kron(X, Z))  # parts in the order of .parts
        np.testing.assert_allclose(c.a.matrix(dim=3), np.diag([1, 2**0.5], 1))
        np.testing.assert_allclose((c.a * c.a.dag).matrix(dim=3), np.diag([1, 2, 3]))  # multiplied, then cut
        self.assertRaisesRegex(PhysicsError, "no size of its own.*dim=10", c.a.matrix)
        self.assertRaisesRegex(PhysicsError, "dim=0", c.a.matrix, 0)
        np.testing.assert_allclose((5 * q.GHz * A.z).matrix() / q.GHz, 5 * Z)
        self.assertEqual(([1, 2] * A.z).matrix().shape, (2, 2, 2))
        self.assertRaisesRegex(PhysicsError, "fixed in time", (q.cos(q.t) * A.x).matrix)
        self.assertNotIn("object at", repr(A.x + 2 * B.z))

    def test_husimi(self):
        c = q.mode()
        self.assertAlmostEqual(c.ket(0).husimi(c, 0, 0)[0, 0], 1 / (2 * np.pi))
        self.assertAlmostEqual(c.coherent(1 + 1j).husimi(c, 2**0.5, 2**0.5)[0, 0], 1 / (2 * np.pi))  # its peak
        x = np.linspace(-8, 8, 161)
        self.assertAlmostEqual(c.coherent(1 + 1j).husimi(c, x, x).sum() * (x[1] - x[0]) ** 2, 1, 6)
        r = q.run(c.n, t=[0, 1], start=c.coherent(1))
        np.testing.assert_allclose(r.husimi(), r.last.husimi(c))
        self.assertEqual(type(plot.husimi(c.coherent(1))).__name__, "Figure")
        self.assertRaisesRegex(PhysicsError, "pass the mode", (c.ket(0) * q.mode().ket(0)).husimi)

    def test_turned_over(self):  # a plain T below 0 turns a qubit over; a mode refuses it
        A = q.qubit()
        self.assertAlmostEqual(A.thermal(T=-0.5, w=1).mean(A.n), np.exp(2) / (1 + np.exp(2)))
        self.assertRaisesRegex(PhysicsError, "below 0 K", q.mode().thermal, T=-0.5, w=1)

    def test_step(self):
        np.testing.assert_allclose(at(q.step(2), np.array([1.9, 2.0, 5]), [])[:, 0].real, [0, 1, 1])
        self.assertEqual(at(q.step(0), np.array([-1, 3]), [])[:, 0].real.tolist(), [1, 1])
        for bad in ([1, 2], 5 * q.GHz, q.t):
            self.assertRaisesRegex(PhysicsError, "one time", q.step, bad)
        A = q.qubit()
        for unit, tu in ((1, 1), (1 / q.ns, q.ns)):  # a square pi pulse, between the only two times asked for
            H = np.pi / 4 * unit * (q.step(1 * tu) - q.step(3 * tu)) * A.x
            for m in ("exact", "jump"):
                self.assertAlmostEqual(q.run(H, [0, 10] * tu, start=A.ket(0), method=m).mean(A.n)[-1], 1, 4)
            # ponytail: q.propagator (tol 1e-10) and run at tol 1e-10 join once flow takes a hair-thin step there
        H0 = np.pi / 4 / q.ns * q.step(0) * A.x  # a plain 0 goes with any unit
        self.assertAlmostEqual(q.run(H0, [0, 2] * q.ns, start=A.ket(0)).mean(A.n)[-1], 1, 4)


if __name__ == "__main__":
    unittest.main()
