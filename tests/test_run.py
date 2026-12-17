import pickle
import subprocess
import tracemalloc
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from scipy.linalg import expm

import qlay as q
from qlay import PhysicsError


class TestRun(unittest.TestCase):
    def test_steps(self):  # past the edge of a pulse: no endless run, and no pulse refused
        c, A, T = q.mode(), q.qubit(), 4.6
        x = c.a + c.a.dag
        H = 0.58 * c.n + 0.1 * A.z + 1.23 * x + 0.44 * (q.exp(0.3j * x) + q.exp(-0.3j * x))
        H = H + 2.46 * (q.step(0.2 * T) - 2 * q.step(0.4 * T) + q.step(0.6 * T)) * x
        n = [q.run(H, [0, 2.8], start=c.ket(0) * A.ket(1), noise=c.loss(0.89), dim=d).mean(c.n)[-1] for d in (None, 40)]
        self.assertAlmostEqual(n[0], n[1], 3)
        H, w = A.z + 2.6 * (q.step(1.01) - q.step(3.75)) * A.x, A.loss(0.1)
        j, r = (q.run(H, 6, noise=w, track=[A.z], method=m, shots=500, seed=1) for m in ("jump", "exact"))
        self.assertLess(abs(j.mean(A.z)[-1] - r.mean(A.z)[-1]), 5 * j.sem(A.z)[-1])

    def test_data(self):  # the engines integrate the curve q.data draws: a phase of the integral, exact by Simpson
        A = q.qubit()
        rng = np.random.default_rng(2)
        for x, y in (
            ([0, 0.5, 0.5000001, 1], [0, 0, 1, 1]),
            (np.r_[0, np.sort(rng.random(8)) * 3, 3], 5 * rng.random(10)),
        ):
            f, x = q.data(x, y), np.asarray(x)
            mid = q.fn.at(f, (x[1:] + x[:-1]) / 2, [])[:, 0].real
            phase = np.sum(np.diff(x) / 6 * (y[:-1] + 4 * mid + y[1:]))
            r = q.run(f * A.n, t=x[-1], start=A.rx(np.pi / 2) * A.ket(0))
            z = r.mean(A.x) - 1j * r.mean(A.y)
            self.assertLess(abs(z[-1] / z[0] - np.exp(1j * phase)), 1e-6)

    def test_examples(self):
        c = q.mode()
        r = q.run(0, t=1, start=c.coherent(2) + c.coherent(-2), noise=c.loss(0.1))
        self.assertAlmostEqual(r.mean(c.n)[-1], 4 * np.tanh(4) * np.exp(-0.1), 3)
        A = q.qubit()
        half = A.rx(np.pi / 2)
        r = q.run(0.5 * A.z, t=20, start=half * A.ket(0), noise=A.dephase(0.1))
        np.testing.assert_allclose((half * r).mean(A.z), -np.exp(-0.1 * r.t) * np.cos(r.t), atol=2e-4)
        self.assertAlmostEqual(np.diff(q.eig(q.transmon(EJ=20, EC=0.25).H)[:2])[0], 6.063, 3)
        s = [q.spin(0.5) for _ in range(6)]  # open Heisenberg chain
        self.assertAlmostEqual(
            q.eig(sum(a.jx * b.jx + a.jy * b.jy + a.jz * b.jz for a, b in zip(s, s[1:])))[0], -2.4936, 4
        )

    def test_notebook_traps(self):
        c, old = q.mode(), q.mode()
        self.assertRaisesRegex(PhysicsError, "re-run", q.run, c.n, 1, noise=old.loss(0.1))  # a re-run cell
        self.assertRaisesRegex(PhysicsError, "q.sweep", q.run, [1, 2] * c.n, 1, noise=c.loss([0.1, 0.2]))
        self.assertEqual(q.run(c.n, t=0).last.mean(c.n), 0)  # no time at all
        self.assertRaisesRegex(PhysicsError, "rise", q.run, c.n, [0, 2, 1])
        self.assertRaisesRegex(PhysicsError, "negative", q.run, c.n, 4, noise=q.jump(c.a, q.cos(q.t)))  # later on
        H = 1 * q.MHz * (c.a**2 + c.a.dag**2)  # the time in the run's unit
        self.assertRaisesRegex(PhysicsError, r"photons keep growing: stopped at t = \d+ ns", q.run, H, 50 * q.us)
        self.assertRaisesRegex(PhysicsError, "no lowest", q.eig, -1 * c.n)
        r = q.run(c.n, 1, start=c.coherent([0, 1, 4]))  # sizes differ
        np.testing.assert_allclose(r.mean(c.n)[:, -1], [0, 1, 16], atol=1e-2)
        d = q.mode()
        H = d.n + 0.1 * (d.a + d.a.dag)
        d = q.mode()  # the cell that makes the mode, run again
        self.assertRaisesRegex(PhysicsError, "H acts on one mode", q.run, H, 1, start=d.coherent(1), noise=d.loss(0.1))
        A = q.qubit()
        psi = A.h * A.ket(0)
        A = q.qubit()
        self.assertRaisesRegex(PhysicsError, "H acts on one qubit", q.run, 0.5 * A.z, 1, start=psi)
        e = q.mode("cav")
        H = e.n + 0.1 * (e.a + e.a.dag)
        e = q.mode("cav", dim=30)  # named, but edited
        self.assertRaisesRegex(PhysicsError, "start=c.ket", q.run, H, 1, start=e.coherent(1))

    def test_student(self):  # what a student might type: each is a PhysicsError, never a raw one
        c, A = q.mode(), q.qubit()
        r = q.run(c.n, 1, start=c.ket(1), noise=c.loss([0.1, 0.2]))
        tries = {
            "start=0": lambda: q.run(c.n, 1, start=0),
            "start=c": lambda: q.run(c.n, 1, start=c),
            "start=A.ket": lambda: q.run(A.z, 1, start=A.ket),
            "start=array": lambda: q.run(A.z, 1, start=np.array([0, 1])),
            "noise=0.1": lambda: q.run(c.n, 1, noise=0.1),
            "noise=c.loss": lambda: q.run(c.n, 1, noise=c.loss),
            "noise=c": lambda: q.run(c.n, 1, noise=c),
            'noise="loss"': lambda: q.run(c.n, 1, noise="loss"),
            'track="n"': lambda: q.run(c.n, 1, track="n"),
            "tol=None": lambda: q.run(c.n, 1, tol=None),
            "tol=1": lambda: q.run(c.n, 1, tol=1),
            "t=None": lambda: q.run(c.n, None),
            "t=1j": lambda: q.run(c.n, 1j),
            't="5"': lambda: q.run(c.n, "5"),
            "dim=2.5": lambda: q.run(c.n, 1, dim=2.5),
            "shots=0": lambda: q.run(c.n, 1, shots=0),
            'device="cuda"': lambda: q.run(c.n, 1, device="cuda"),
            "H=eye": lambda: q.run(np.eye(2), 1, start=A.ket(0)),
            'H="x"': lambda: q.run("x", 1, start=A.ket(0)),
            "H=None": lambda: q.run(None, 1, start=A.ket(0)),
            "r[5]": lambda: r[5],
            "r[1:3]": lambda: r[1:3],
            "r.mean(c)": lambda: r.mean(c),
            'r.mean("n")': lambda: r.mean("n"),
            "r * A.x": lambda: r * c.n,
            "steady without noise": lambda: q.steady(c.n, None),
            "from_qutip(array)": lambda: q.from_qutip(np.eye(2), A),
            'load("nope.npz")': lambda: q.load("nope.npz"),
        }
        for name, f in tries.items():
            with self.subTest(name):
                self.assertRaises(PhysicsError, f)

    def test_fermions(self):  # parts come in H's order; the start's fermion signs stay right
        f1, f2 = q.fermion(), q.fermion()
        psi = f1.ket(0) * f2.ket(0) + f1.ket(1) * f2.ket(1)
        o = f1.a * f2.a
        self.assertAlmostEqual(q.run(f2.n + f1.n, 0, start=psi).mean(o)[-1], psi.mean(o))

    def test_same_twice(self):
        c = q.mode()
        for method in ("auto", "jump"):
            a, b = (q.run(c.a + c.a.dag, 2, start=c.ket(1), noise=c.loss(0.2), method=method) for _ in range(2))
            self.assertEqual(a.mean(c.n).tobytes(), b.mean(c.n).tobytes())
            self.assertEqual(a.last.v.tobytes(), b.last.v.tobytes())
        self.assertEqual((a.method, q.run(c.n, 1).method), ("jump", "exact"))
        self.assertIn("random error", repr(a))
        self.assertIn("from 0 to 2, jump", repr(a))

    def test_result(self):
        c, k = q.mode("c"), q.sweep([0.1, 0.3], "k")
        r = q.run(0, 1, start=c.ket(2), noise=c.loss(k))
        self.assertEqual(r.mean(c.n).shape, (2, 101))
        self.assertEqual([a.tolist() for a in r.axes], [[0.1, 0.3]])
        np.testing.assert_allclose(r[1].mean(c.n), 2 * np.exp(-0.3 * r.t), atol=1e-3)
        self.assertAlmostEqual(r[1].last.mean(c.n), 2 * np.exp(-0.3), 3)
        np.testing.assert_allclose(r.last.mean(c.n), 2 * np.exp(-np.array([0.1, 0.3])), atol=1e-3)  # one swept state
        import matplotlib

        matplotlib.use("Agg")
        self.assertTrue(r[1].plot().axes)
        on = q.run(0, 1, start=r[0], noise=c.loss(0.1))  # carries on
        self.assertAlmostEqual(on.mean(c.n)[-1], 2 * np.exp(-0.2), 3)
        j = q.run(0, 1, start=c.coherent(1), noise=c.loss(0.1), method="jump", track=[c.x])
        self.assertAlmostEqual(j.var(c.x)[-1], 0.5, 3)  # from tracked means, found by value
        with tempfile.TemporaryDirectory() as d:
            r.save(d + "/r.npz")
            np.load(d + "/r.npz", allow_pickle=False)  # plain arrays, no pickle
            back = q.load(d + "/r.npz")
            j.save(d + "/j")
            jback = q.load(d + "/j")  # numpy added .npz
            np.savez(d + "/x.npz", a=[1])
            self.assertRaisesRegex(PhysicsError, "not a result saved", q.load, d + "/x.npz")
            with open(d + "/t.txt", "w") as f:
                f.write("hi")
            self.assertRaisesRegex(PhysicsError, "not a result saved", q.load, d + "/t.txt")
        np.testing.assert_array_equal(back.mean(c.n), r.mean(c.n))
        np.testing.assert_array_equal(back.t, r.t)
        np.testing.assert_array_equal(jback.mean(c.x), j.mean(c.x))  # what was tracked comes back
        self.assertEqual(back.method, r.method)
        self.assertIn("exact", repr(r))
        self.assertIn("tol:", q.run.__doc__)
        self.assertIn("r.mean(c.n)", r.mean.__doc__)
        import matplotlib.pyplot as plt

        w = q.run(0, 1, start=c.coherent(1), noise=c.loss(0.1))
        self.assertEqual(np.shape(w.wigner()), np.shape(w.last.wigner(c)))  # the only mode
        m = w.movie()
        self.assertEqual(m._repr_html_, m.to_jshtml)  # a notebook plays it
        self.assertNotIn(m._fig.number, plt.get_fignums())  # and does not also show its first frame
        two = q.run(0, 1, start=c.ket(1) * q.mode().ket(1))
        self.assertRaisesRegex(PhysicsError, r"pass the mode, as in r.movie\(c\)", two.movie)

    def test_units(self):  # a Rabi flop at 10 MHz is full at 50 ns
        A = q.qubit()
        r = q.run(0.5 * (10 * q.MHz) * A.x, t=50 * q.ns)
        self.assertAlmostEqual(r.mean(A.n)[-1], 1, 4)
        self.assertAlmostEqual((r.t / q.ns)[-1], 50)
        self.assertRaisesRegex(PhysicsError, "unit", q.run, 0.5 * (10 * q.MHz) * A.x, 50)
        e = q.eig(q.transmon(EJ=20 * q.GHz, EC=0.25 * q.GHz).H)
        self.assertAlmostEqual((e[1] - e[0]) / q.GHz, 6.063, 3)
        c = q.mode()
        self.assertRaisesRegex(
            PhysicsError, "noise rate, in c.a, has no unit", q.steady, 1 * q.MHz * (c.a + c.a.dag), c.loss(1)
        )

    def test_others(self):
        c, A = q.mode(), q.qubit()
        self.assertAlmostEqual(q.steady(c.n, c.loss(1, thermal=0.5), tol=1e-6).mean(c.n), 0.5, 4)
        self.assertRaisesRegex(PhysicsError, "changes with time", q.steady, c.n, c.loss(1 + q.cos(q.t)))
        self.assertRaisesRegex(PhysicsError, "changes with time", q.steady, q.cos(q.t) * c.n, c.loss(1))
        self.assertRaisesRegex(PhysicsError, "changes with time", q.eig, q.cos(q.t) * A.z + A.x)
        self.assertAlmostEqual((q.propagator(0.5 * A.x, np.pi) * A.ket(0)).mean(A.n), 1, 6)
        self.assertAlmostEqual((q.propagator(q.cos(q.t) * A.x, np.pi / 2) * A.ket(0)).mean(A.n), np.sin(1) ** 2, 5)
        self.assertRaises(PhysicsError, q.propagator, c.a, 1)  # not Hermitian
        self.assertRaises(PhysicsError, q.propagator, [0.5, 1.0] * q.cos(0 * q.t) * A.x, np.pi)  # one gate only
        U = q.propagator(0.5 * q.cos(0 * q.t) * (c.a + c.a.dag), 5)  # the mode grows as the state needs
        self.assertAlmostEqual((U * c.ket(0)).mean(c.n), 6.25, 4)
        U = q.propagator(q.cos(q.t) * c.n, 1)  # solved at the size the state asks for, never zero above a size it chose
        self.assertAlmostEqual((U * c.coherent(9)).mean(c.n), 81, 3)
        self.assertAlmostEqual((q.propagator(0.5 * A.x, -np.pi) * A.ket(0)).mean(A.n), 1, 6)  # back in time
        H1, H2 = A.z + q.cos(q.t) * A.x, A.z + q.cos(q.t - 1) * A.x  # H2 runs from 0 to 1 what H1 does from -1 to 0
        self.assertAlmostEqual((q.propagator(H1, -1) * (q.propagator(H2, 1) * A.ket(0))).mean(A.n), 0, 8)
        B = q.qubit()
        H, s = A.z * B.z + q.cos(q.t) * (A.x + B.x) + 0.3 * A.y, A.h * A.ket(0) * B.ket(1)
        r = q.run(H, 1, start=s, tol=1e-8)  # every column of the gate stays in its place
        for o in (A.x * B.y, A.z, B.x):
            self.assertAlmostEqual((q.propagator(H, 1) * s).mean(o), r.mean(o)[-1], 6)
        self.assertEqual(repr(c.coherent([1, 2])).splitlines()[1], "  swept values: [1, 2]")
        self.assertIn("mixed", repr(q.steady(c.n, c.loss(1, thermal=0.5))))
        e, v = q.eig(A.z, k=2, states=True)
        np.testing.assert_allclose(e, [-1, 1])
        self.assertAlmostEqual(v[0].mean(A.n), 1)
        np.testing.assert_allclose(q.eig(c.n, k=3), [0, 1, 2], atol=1e-9)
        self.assertIn("name", q.status())

    def test_many_edges(self):  # pulses of 5 to 120 pieces, each edge 1e-12 wide: exact, with noise and by shots
        A, B, one = q.qubit(), q.qubit(), np.eye(2)
        low, n1, x = np.array([[0, 1.0], [0, 0]]), np.diag([0, 1.0]), np.array([[0, 1.0], [1, 0]])

        def pulse(v):
            t = np.linspace(0, 4, len(v) + 1)
            return sum(a * (q.step(t[i]) - (q.step(t[i + 1]) if i < len(v) - 1 else 0)) for i, a in enumerate(v))

        jobs = [(1, 0, {})] * 3 + [(1, 0, dict(tol=1e-6)), (30, 0, {})]
        jobs += [(30, 0.3, dict(tol=1e-6)), (1, 0.3, dict(method="jump", shots=100))]
        for seed, (size, g, kw) in enumerate(jobs):
            rng = np.random.default_rng(seed)
            v = size * rng.normal(size=(2, rng.integers(40, 120)))
            r = q.run(pulse(v[0]) * A.x + pulse(v[1]) * A.n, 4, start=A.ket(1), noise=[A.loss(g)] if g else [], **kw)
            rho = np.array([0, 0, 0, 1.0])
            for a, b in v.T:
                h = -1j * (a * x + b * n1) - g / 2 * n1
                rho = expm((np.kron(h, one) + np.kron(one, h.conj()) + g * np.kron(low, low)) * 4 / v.shape[1]) @ rho
            off = 5 * r.sem(A.n)[-1] if "shots" in kw else kw.get("tol", 1e-4)
            self.assertLess(abs(r.mean(A.n)[-1] - rho[3].real), off, (seed, size, g))
        v = np.random.default_rng(0).normal(size=(3, 50))  # both up: nothing happens, and a step's error is rounding
        H = pulse(v[0]) * (A.x * B.x + A.y * B.y) + pulse(v[1]) * A.n + pulse(v[2]) * B.n
        for tol in (1e-4, 1e-6):
            self.assertAlmostEqual(q.run(H, 4, start=A.ket(1) * B.ket(1), tol=tol).mean(A.n * B.n)[-1], 1)
        for e in (np.nextafter(1, 0), 1, np.nextafter(1, 2)):  # noise and a drive from or up to a time of the list
            on, off = q.step(e), 1 - q.step(e)
            for rate, want in (
                (on, [1, 1, np.exp(-1)]),
                (off, [1, np.exp(-1), np.exp(-1)]),
                (on - q.step(2), [1, 1, np.exp(-1)]),
            ):
                r = q.run(0 * A.n, [0, 1, 2], A.ket(1), noise=A.loss(rate))
                np.testing.assert_allclose(r.mean(A.n), want, atol=1e-4)
            r = q.run(on * A.x, [0, 1, 2], A.ket(0))
            np.testing.assert_allclose(r.mean(A.n), [0, 0, np.sin(1) ** 2], atol=1e-4)
        flip = (np.pi / 8) ** 0.5 / 1e-5 * q.gauss(500, 1e-5) * A.x  # steep so late that rounding the time is felt
        for noise, want in (([], 1), (A.loss(1e-4), np.exp(-0.05))):
            r = q.run(flip, 1000, start=A.ket(0), noise=noise, tol=1e-6)
            self.assertAlmostEqual(r.mean(A.n)[-1], want, 6)

    def test_states_inside_a_step(self):  # there rho may be a little under 0: what is kept must still meet tol
        c = q.mode(dim=40)
        H, t = (2 + q.cos(5 * q.t)) * c.n + 0.7 * (c.a + c.a.dag), np.linspace(0, 1, 21)
        go = lambda tol: q.run(H, t, start=c.coherent(2), noise=c.loss(0.3), tol=tol)
        best = go(1e-9).states
        for tol in (1e-3, 7e-4, 4e-4, 1e-4, 1.7e-5, 1e-6):
            for a, b in zip(go(tol).states, best):
                self.assertLess(abs(np.linalg.eigvalsh(a.rho - b.rho)).sum() / 2, tol)

    def test_noise_window(self):  # a rate that rounding alone takes below 0 is 0; any other stays refused
        A, rng = q.qubit(), np.random.default_rng(7)
        for _ in range(40):
            a, b = np.sort(rng.uniform(0.2, 3.8, 2))
            k, t = 10.0 ** rng.uniform(-2, 1), [0, a, (a + b) / 2, b, 4]
            r = q.run(0 * A.n, t, A.ket(1), noise=A.loss(k * (q.step(a) - q.step(b))))
            np.testing.assert_allclose(r.mean(A.n), np.exp(-k * np.clip(np.array(t) - a, 0, b - a)), atol=1e-4)
        one = q.cos(0 * q.t)
        L = A.loss(0.3 * one - 0.1 * one - 0.2 * one)  # -3e-17
        self.assertAlmostEqual(q.run(0 * A.n, 2, A.ket(1), noise=L).mean(A.n)[-1], 1)
        at = lambda f: q.fn.at(f, 2.0, [])[0]  # noqa: E731
        self.assertLess(at(L[0].rate).real, 0)
        self.assertEqual(at(q.run.__globals__["_zeroed"](L[0].terms[0].c)), 0)  # what the core sees
        for k in (q.step(1) - (1 + 1e-9) * q.step(2), 1e-9 * (q.step(1) - 2 * q.step(2)), 0.3 * q.cos(q.t) + 0.2999):
            self.assertRaisesRegex(PhysicsError, "negative", q.run, 0 * A.n, 4, A.ket(1), noise=A.loss(k))

    def test_weak_and_strong_noise(self):  # both are seen: far under tol, or a reset that is switched on or off
        A, c, s = q.qubit(), q.mode(), q.spin(7)
        for g in (1e-5, 1e-8):
            self.assertAlmostEqual(1 - q.run(0 * A.n, 1, A.ket(1), noise=A.loss(g)).mean(A.n)[-1], g, delta=g / 1e3)
            self.assertAlmostEqual(q.run(c.n, 1, c.ket(0), noise=c.loss(g, 1)).mean(c.n)[-1], g, delta=g / 1e3)
        for g in (1e5, 1e7, 1e9):
            for rate, want in ((q.step(1), [1, 1, 0]), (1 - q.step(1), [1, 0, 0])):
                r = q.run(0 * A.n, [0, 1, 2], A.ket(1), noise=A.loss(g * rate))
                np.testing.assert_allclose(r.mean(A.n), want, atol=1e-3)  # the edge is 1e-12 wide
        # a flash into a mode that grows
        H, start = c.a * s.jp + c.a.dag * s.jm, s.ket(0) * c.ket(0)
        a, b = (q.run(H, [0, 0.5, 1], start, c.loss(10), tol=tol).mean(c.n) for tol in (1e-4, 1e-7))
        np.testing.assert_allclose(a, b, atol=2e-3)

    def test_fast_drives(self):  # one that no run can follow is refused at once, a short strong burst is not
        A, w, T = q.qubit(), 4e3 * np.pi, 1e5
        for kw in ({}, dict(noise=A.loss(1e-9)), dict(noise=A.loss(1e-9), method="jump", shots=5)):
            with self.assertRaises(PhysicsError):
                q.run(q.cos(1e16 * q.t) * A.x, 1, A.ket(0), **kw)
            r = q.run((w + 1) * (q.step(1) - q.step(1.25)) * A.x, T, A.ket(0), **kw)
            self.assertAlmostEqual(r.mean(A.n)[-1], np.sin(0.25) ** 2, 2)

    def test_hunts(self):  # sizes, many steady states, eig, units and noise, as the hunts found them
        c, A = q.mode(), q.qubit()
        self.assertAlmostEqual(q.steady(0.5 * 50**0.5 * (c.a + c.a.dag), c.loss(1.0)).mean(c.n), 50, 3)  # it grows
        d, e = q.mode(dim=20), q.mode(dim=10)
        self.assertRaisesRegex(PhysicsError, "d had 20 levels.*check=False", q.run, 0.5 * (d.a + d.a.dag), 20)
        self.assertRaisesRegex(PhysicsError, "e had 10 levels", q.steady, 2.5 * (e.a + e.a.dag), e.loss(1.0))
        H = 0.5 * c.n * A.z + 0.3 * (c.a + c.a.dag)
        self.assertRaisesRegex(PhysicsError, "keeps something for ever.*add noise on A", q.steady, H, c.loss(1.0))
        self.assertAlmostEqual(q.steady(A.x, [A.loss(1), q.qubit().loss(1)]).mean(A.n), 4 / 9)  # noise alone settles
        b = q.mode()  # two free modes start small
        self.assertAlmostEqual(q.steady(c.n + b.n + (c.a + c.a.dag), [c.loss(1), b.loss(1)]).mean(c.n), 4 / 5, 4)
        self.assertRaisesRegex(PhysicsError, "no lowest", q.eig, c.a.dag * A.a + c.a * A.a.dag)
        self.assertRaisesRegex(PhysicsError, "to -.* GHz", q.eig, 5 * q.GHz * c.n - 100 * q.MHz * c.a.dag**2 * c.a**2)
        rate = 0.3 * q.MHz * (1 + q.sin(2 * q.MHz * q.t))
        r = q.run(0, 5 * q.us, start=A.ket(1), noise=A.loss(rate), tol=1e-6)  # the rate touches 0
        self.assertAlmostEqual(r.mean(A.n)[-1], 8.06995e-05, 8)
        k = A.loss(0.3 * q.cos(q.t))
        self.assertRaisesRegex(
            PhysicsError, "not even with check=False", q.run, 0, 5, start=A.ket(1), noise=k, check=False
        )
        self.assertRaisesRegex(PhysicsError, "shots", q.run, A.x, 1, noise=A.loss(1), method="jump", shots=10**18)
        j = q.run(0.7 * A.x, 3, noise=A.loss(0.5), method="jump", shots=200)  # driven: the runs differ
        self.assertGreater(j.sem(A.n)[-1], 0)
        self.assertEqual(q.run(0 * A.n, 1, start=A.ket(1)).sem(A.n)[-1], 0)
        dt = q.sweep(np.linspace(-20, 20, 5) * q.MHz, "detuning")
        r = q.run(dt / 2 * A.z + 10 * q.MHz / 2 * A.x, t=np.linspace(0, 200, 21) * q.ns)
        np.testing.assert_allclose(r.axes[0] / q.MHz, [-20, -10, 0, 10, 20])  # in its unit, as r.t
        self.assertEqual(len(r[0].states), 21)
        self.assertAlmostEqual(r[0].states[10].mean(A.n), r[0].mean(A.n)[10])
        self.assertRaisesRegex(PhysicsError, "pick one", lambda: r.states)
        self.assertIn("MHz", repr(r).splitlines()[2])
        with tempfile.TemporaryDirectory() as f:
            r.save(f + "/r")
            np.testing.assert_allclose(q.load(f + "/r").axes[0] / q.MHz, [-20, -10, 0, 10, 20])
        delta = 0  # 0 has every unit
        q.run(delta / 2 * A.z + 1 * q.MHz * A.x, t=40 * q.us, noise=A.noise(30 * q.us, 20 * q.us))
        H = 0.1 * (c.a.dag * A.a + c.a * A.a.dag) + 0.05 * c.n * c.n
        kw = dict(t=10, start=A.ket(1) * c.coherent(0.5))
        r = q.run(H, noise=[c.loss([0.01, 0.1]), A.loss(0.005)], **kw)  # r[i] has the bytes of that run alone
        s = q.run(H, noise=[c.loss(0.1), A.loss(0.005)], **kw)
        self.assertEqual(r[1].mean(c.n).tobytes(), s.mean(c.n).tobytes())
        H = 0.5 * A.z + 0.4 * q.cos(1.1 * q.t) * A.x
        r = q.run(H, 5, start=A.ket(0))
        self.assertRaisesRegex(PhysicsError, r"goes on from t = 5.*t=\[5, 10\]", q.run, H, 5, start=r)
        self.assertEqual(q.run(H, [5, 10], start=r).t[0], 5)
        S = [q.qubit() for _ in range(3)]  # a chain: a part in a list is named by its place
        self.assertIn("parts S[0], S[1], S[2]", repr(q.run(S[0].z + S[1].z + S[2].z, 1)))
        self.assertRaisesRegex(PhysicsError, r"S\[1\].a.dag\*S\[2\].a", q.eig, S[0].z + S[1].a.dag * S[2].a)
        self.assertRaisesRegex(PhysicsError, r"has no S\[2\]: its parts are S\[0\]\.", q.run(S[0].z, 1).mean, S[2].z)
        F = [q.fermion() for _ in range(2)]  # the mirror as a student writes it, with no fermion sign
        self.assertRaisesRegex(PhysicsError, r"mirror: F\[0\].a.dag\*F\[1\].a$", q.eig, F[1].a.dag * F[0].a)
        H = sum(x.z for x in [q.qubit() for _ in range(3)])  # held by no name: counted in H's order
        self.assertIn("parts qubit 0, qubit 1, qubit 2", repr(q.run(H, 1)))
        H = H + H.parts[1].a.dag * H.parts[2].a
        self.assertRaisesRegex(PhysicsError, r"a.dag\(qubit 1\)\*a\(qubit 2\)", q.eig, H)

    def test_review(self):  # what the fixb review found
        A, c = q.qubit(), q.mode()
        H = 0.5 * A.z + 0.3 * q.cos(q.t) * A.x  # a slow drive over 5 periods: a tol rounding allows
        n = q.run(H, 30, start=A.ket(0), tol=1e-8).mean(A.n)[-1]
        self.assertAlmostEqual((q.propagator(H, 30) * A.ket(0)).mean(A.n), n, 6)
        H = A.z + 0.1 * q.cos(q.t) * A.a + 0.1 * A.a.dag  # the cos on one side only
        self.assertRaisesRegex(PhysicsError, "partner do not match", q.run, H, 10)
        H = 5 * q.GHz / 2 * A.z + 50 * q.MHz * A.x
        r = q.run(H, 2 * q.ns)
        self.assertEqual((repr(r.mean(H)[-1]), r.var(H).dim), ("2.5 GHz", (-2, 0)))
        self.assertTrue(repr(r.var(H)[-1]).endswith("MHz^2"))  # the unit squared, not s^-2
        self.assertRaisesRegex(PhysicsError, "different units", r.mean, 5 * q.GHz * A.n + A.x)
        self.assertRaisesRegex(PhysicsError, "different units", r.mean, 5 * q.GHz * A.n + 1 * q.ns * A.x)
        self.assertFalse(isinstance(r.mean(0 * q.GHz * A.n + A.x), q.units.Qty))  # 0 has every unit
        j = q.run(H, 2 * q.ns, noise=A.loss(1 * q.MHz), method="jump", shots=20, track=[5 * q.GHz * A.n])
        self.assertEqual((j.mean(5 * q.GHz * A.n).dim, j.sem(5 * q.GHz * A.n).dim), ((-1, 0), (-1, 0)))
        from qlay import plot

        self.assertEqual(plot.lines(r, H).axes[0].get_ylabel()[-5:], "(GHz)")
        d = q.sweep([-2, -1, 0, 1, 2]) * q.MHz  # the operator holds the run's own list: each row takes its own value
        Hd = d / 2 * A.z + 5 * q.MHz * A.x
        s = q.run(Hd, 50 * q.ns)
        self.assertEqual(np.shape(s.mean(Hd).val), (5, 101))
        np.testing.assert_allclose(s.mean(Hd)[1].val, s[1].mean(-1 * q.MHz / 2 * A.z + 5 * q.MHz * A.x).val)
        plot.lines(s, Hd)
        np.testing.assert_allclose(q.eig(-c.n + 0.004 * c.n * c.n, k=2), [-62.5, -62.496])  # a deep minimum
        d, B = q.mode(), q.qubit()  # a qubit keeps its two levels while H on a free mode is looked at alone
        for H, k, e in [
            (2.5 * A.z + 5 * c.n + 0.1 * (c.a.dag * A.a + c.a * A.a.dag), 4, [-2.501, 2.498, 2.5, 7.497001]),
            (A.n + c.n + 0.5 * A.x * (c.a + c.a.dag), 4, [-0.133294, 0.379976, 1.195394, 1.325305]),
            (
                A.n + c.n + 1.1 * d.n + 0.1 * A.x * (c.a + c.a.dag) + 0.1 * (c.a.dag * d.a + c.a * d.a.dag),
                4,
                [-0.005025, 0.869356, 1.041552, 1.173992],
            ),
            (A.x + c.n, 3, [-1, 0, 1]),
            (A.n + B.n + c.n + 0.1 * (A.x + B.x) * (c.a + c.a.dag), 3, [-0.010152, 0.843023, 1]),
        ]:
            np.testing.assert_allclose(q.eig(H, k=k), e, atol=1e-6)
        n = 460  # a double well: its lowest pair nearly equal, and H large at high levels
        a, x = np.diag(np.sqrt(np.arange(1, n)), 1), c.a + c.a.dag
        X = a + a.T
        well = np.linalg.eigvalsh(
            (np.diag(np.arange(n * 1.0)) - 0.6 * X @ X + 0.02 * np.linalg.matrix_power(X, 4))[:400, :400]
        )
        np.testing.assert_allclose(q.eig(c.n - 0.6 * x**2 + 0.02 * x**4, k=6), well[:6], atol=1e-9)
        C, S = [q.mode() for _ in range(3)], [q.qubit() for _ in range(3)]  # JCHM: free modes start at 8, not 64
        H = sum(x.n + s.n + 0.1 * (x.a * s.a.dag + x.a.dag * s.a) for x, s in zip(C, S))
        H = H + sum(0.05 * (C[i].a.dag * C[i + 1].a + C[i].a * C[i + 1].a.dag) for i in range(2))
        self.assertAlmostEqual(q.eig(H, k=1)[0], 0, 9)
        np.testing.assert_allclose(q.eig(5 * c.n - 0.1 * c.a.dag**2 * c.a**2, dim=20, k=3), [0, 5, 9.8], atol=1e-9)
        self.assertAlmostEqual(q.run(A.x, 1, check=0).mean(A.n)[-1], np.sin(1) ** 2, 4)
        self.assertAlmostEqual(q.run(c.a + c.a.dag, [0, 48], tol=1e-3).mean(c.n)[-1] / 48**2, 1, 6)  # past 2048
        with tempfile.TemporaryDirectory() as d:
            q.run(c.n, 1).save(d + "/r.npz")
            self.assertRaisesRegex(PhysicsError, r"pass the operators, as r.plot\(c.n\)", q.load(d + "/r.npz").plot)
        self.assertRaisesRegex(PhysicsError, "A.x, has no unit, but H has one", q.eig, 5 * q.GHz * A.z + A.x)
        Q = [q.qubit() for _ in range(27)]  # refused before the 2 GB state is built
        self.assertRaisesRegex(PhysicsError, "27 parts need 2 GB for one state", q.run, sum(P.x for P in Q), 0.01)
        Q, sent = Q[:11], []  # 11 lossy qubits: the full matrix does not fit, so flow gets most=shots
        flow, core = q.run.__globals__["_core"].flow, q.run.__globals__["_core"]

        def full(p, *a):  # flow when the state needs more columns than most
            sent.append(p.get("most"))
            raise core.Full(-1, 0.05)

        core.flow = full
        try:
            r = q.run(sum(P.x for P in Q), 0.1, noise=[P.loss(0.1) for P in Q], shots=10)
        finally:
            core.flow = flow
        self.assertEqual((sent, r.method), ([10], "jump"))
        self.assertEqual(q.run(A.x, 1, noise=A.loss(0.1)).method, "exact")
        a, b, core = q.mode(), q.mode(), q.run.__globals__["_core"]
        jump, H = core.jump, 0.1 * (a.a.dag * A.a + a.a * A.a.dag + b.a.dag * A.a + b.a * A.a.dag) + 0.2 * (
            a.a + a.a.dag
        )

        def reached(*a):  # past the memory check: 500 shots of [64, 2, 64] levels fit
            raise RuntimeError("reached the core")

        core.jump = reached
        try:
            with self.assertRaisesRegex(RuntimeError, "reached the core"):
                q.run(H, 3, start=A.ket(1), noise=[a.loss(0.1), b.loss(0.1), A.loss(0.02)], method="jump", shots=500)
        finally:
            core.jump = jump
        H, L = A.x, A.loss(0.1)  # 10**8 random runs of a qubit would take 20 GB
        self.assertRaisesRegex(
            PhysicsError, r"shots do not fit .* about 3,355,442 do", q.run, H, 1, noise=L, method="jump", shots=10**8
        )
        self.assertRaisesRegex(PhysicsError, "but the noise rate has one", q.steady, A.z, A.loss(1 * q.MHz))

    def test_eig_free(self):  # a free mode costs what a set size does: H at 256 levels is solved only where it may fall
        A, c, d = q.qubit(), q.mode(), q.mode(dim=60)
        H = lambda c: c.n + A.n + q.sweep([0, 1, 2]) * (c.a + c.a.dag) * A.x  # noqa: E731
        with mock.patch.object(sys.modules["qlay.run"], "mat", side_effect=AssertionError):
            np.testing.assert_allclose(q.eig(H(c), k=4), q.eig(H(d), k=4), atol=1e-9)
        swap = c.a.dag**2 * c.a + c.a.dag * c.a**2  # level 0 is exact, and past 100 levels H falls off its diagonal
        self.assertRaisesRegex(PhysicsError, "no lowest", q.eig, c.n - 0.05 * swap, k=1)
        x = c.a + c.a.dag
        np.testing.assert_allclose(q.eig(c.n + 0.05 * x**4, k=4, dim=1000), q.eig(c.n + 0.05 * x**4, k=4), atol=1e-8)

    def test_tail(self):  # an auto-sized start leaves out 1e-13 in trace distance, under any tol; was 4.2e-10
        c = q.mode()
        r = q.run(c.n, t=5, start=c.coherent(2), noise=c.loss(0.1), tol=1e-10)
        k = np.arange(80)
        lf = np.cumsum(np.log(np.maximum(k, 1)))  # log k!
        for s, t in zip(r.states, r.t):  # the exact state: coherent(2 exp(-(i + 0.05) t))
            b = 2 * np.exp(-(1j + 0.05) * t)
            psi = np.exp(k * np.log(b) - lf / 2 - abs(b) ** 2 / 2)
            v = np.zeros((80, s.v.shape[-1]), complex)
            v[: s.dims[0]] = s.v
            self.assertLess(abs(np.linalg.eigvalsh(v @ v.conj().T - np.outer(psi, psi.conj()))).sum() / 2, 1e-11)
        d = c.thermal(1).dims[0]  # a mixed start leaves out 1e-13 of weight, which is its trace distance: 0.5**d
        self.assertTrue(0.5**d < 1e-13 and d <= 60, d)  # and no more levels than at 1e-18
        r = q.run(c.n, t=0.1, start=c.thermal(20))  # 612 levels; 1226 at 1e-26, past the limit
        self.assertAlmostEqual(r.mean(c.n)[0], 20, 9)

    def test_eig_fail(self):  # a failure in eig asks for mode sizes only when H has a mode of free size
        core, A, B = q.run.__globals__["_core"], q.qubit(), q.qubit()
        eig = core.eig

        def fail(*a):
            raise core.Fail("eig: the 4 lowest energies did not settle within 300 Lanczos states")

        core.eig = fail
        try:
            self.assertRaisesRegex(
                PhysicsError, r"did not settle at 4 levels\. Ask for fewer", q.eig, A.z * B.z + A.x, k=4
            )
            self.assertRaisesRegex(PhysicsError, "Give each mode a small size", q.eig, q.mode().n + A.z, k=4)
        finally:
            core.eig = eig

    def test_wide(
        self,
    ):  # operators on one part are bands: a large set size needs little, and what can't fit is refused
        c, A = q.mode(dim=20000), q.qubit()
        H = c.n + 0.1 * (c.a + c.a.dag)
        tracemalloc.start()
        r = q.run(0.001 * H + A.z * c.a.dag * c.a, 0.01, start=c.ket(1), track=c.n)
        most = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        self.assertAlmostEqual(r.mean(c.n)[-1], 1, 4)
        self.assertLess(most, 1 << 28)  # one full 20000 x 20000 matrix takes 6 GB
        big = q.mode(dim=10**9)
        for f in (lambda: q.run(big.n, 1), lambda: q.eig(big.n), lambda: q.steady(big.n, big.loss(1))):
            self.assertRaisesRegex(PhysicsError, "This part needs .* GB for one state", f)
        self.assertRaisesRegex(PhysicsError, "70 parts need", q.eig, sum(q.qubit().z for _ in range(70)))

    def test_noise_only(self):  # a part that only the noise touches starts in ket(0), as any other
        c, A, old = q.mode(), q.qubit(), q.mode()
        r = q.run(0 * c.n, 2, noise=q.jump(c.a + 0.5, 1), track=c.n)
        self.assertAlmostEqual(r.mean(c.n)[-1], 0.099894, 5)
        np.testing.assert_allclose(q.run(A.x, 2, noise=q.jump(c.a + 0.5, 1)).mean(c.n), r.mean(c.n), atol=2e-4)
        self.assertRaisesRegex(PhysicsError, "isn't in H or start", q.run, c.n, 2, noise=old.loss(1))  # a stale mode
        self.assertRaisesRegex(PhysicsError, "isn't in H or start", q.run, A.x, 2, track=c.n)

    def test_noise_math(self):  # sum holds all pieces, a number scales the rates
        A, B = q.qubit(), q.qubit()
        start = A.ket(1) * B.ket(1)
        n = lambda noise, **kw: q.run(0, 1, start, noise, **kw).mean(A.n)[..., -1]  # noqa: E731
        both = sum(x.loss(0.3) for x in (A, B))
        self.assertEqual([len(both), len([A.x] + both), len(both + [])], [2, 3, 2])
        for half in (0.5 * both, both * np.float64(0.5), both / 2, sum([0.25 * both, 0.25 * both])):
            self.assertAlmostEqual(n(half), np.exp(-0.15), 5)
        self.assertAlmostEqual(n(0 * both), 1, 6)
        np.testing.assert_allclose(n(q.sweep([1, 2]) * both), np.exp([-0.3, -0.6]), atol=1e-4)
        self.assertAlmostEqual(n(q.cos(q.t) ** 2 * both), np.exp(-0.3 * (0.5 + np.sin(2) / 4)), 4)
        kw = dict(H=0, t=1 * q.us, start=start)
        self.assertAlmostEqual(q.run(noise=q.MHz * A.loss(0.1), **kw).mean(A.n)[-1], np.exp(-0.2 * np.pi), 4)
        for k in (-1, 1j):
            self.assertRaisesRegex(PhysicsError, "can't be negative or complex", lambda: k * both)
        self.assertRaisesRegex(PhysicsError, "rate", n, q.cos(4 * q.t) * both)
        c = q.mode(dim=2)  # dephasing leaves no level, so two are enough
        self.assertAlmostEqual(q.run(0, 1, (c.ket(0) + c.ket(1)) / 2**0.5, c.dephase(1)).mean(c.n)[-1], 0.5, 6)

    def test_right_size(self):  # a full top level is fine when neither H nor the noise leaves it
        c, A, d = q.mode(dim=2), q.qubit(), q.mode()
        swap = lambda c: 0.5 * (c.a.dag * A.a + c.a * A.a.dag)  # noqa: E731
        kw = dict(t=30, start=A.ket(1))
        r = q.run(swap(c), noise=[c.loss(0.1), A.loss(0.05)], **kw)  # one shared quantum
        free = q.run(swap(d), noise=[d.loss(0.1), A.loss(0.05)], **kw)
        np.testing.assert_allclose(r.mean(c.n), free.mean(d.n), atol=1e-4)
        self.assertAlmostEqual(q.steady(swap(c), [c.loss(1), A.loss(1)]).mean(c.n), 0, 6)
        for H, noise in (
            (swap(c) + 0.1 * (A.a + A.a.dag), None),  # a drive brings a second quantum
            (swap(c), c.gain(0.01)),
            (swap(c) + 0.01 * (c.a + c.a.dag), None),
            (swap(c) + 0.01 * (c.a * c.a + c.a.dag * c.a.dag), None),  # two at a time, from both levels
        ):
            self.assertRaisesRegex(PhysicsError, "c had 2 levels.*check=False", q.run, H, noise=noise, **kw)
        self.assertRaisesRegex(PhysicsError, "c had 2 levels", q.steady, swap(c), [c.loss(1, thermal=0.5), A.loss(1)])

    def test_set_size(self):  # the core watches a size you set, also between the output times
        a, w = 0, 1.3j + 0.025  # a pulse fills a leaky mode and empties it: da/dt = -w a - i e
        for e in (0, 3, -3, 0):
            a = a * np.exp(-w) - 1j * e * (1 - np.exp(-w)) / w

        def go(d, t):
            c = q.mode("c", dim=d)
            e = 3.0 * (q.step(1) - 2 * q.step(2) + q.step(3))
            return q.run(1.3 * c.n + e * (c.a + c.a.dag), t, noise=c.loss(0.05)), c

        for t in ([0, 4], np.linspace(0, 4, 101)):
            self.assertRaisesRegex(PhysicsError, "c had 10 levels.*check=False", go, 10, t)
            r, c = go(40, t)
            self.assertAlmostEqual(r.mean(c.n)[-1], abs(a) ** 2, 4)
            self.assertEqual({s.dims[0] for s in r.states}, {40})
        c = q.mode(dim=20)  # a true state on 20 levels, its tail 1e-4 of the state
        self.assertAlmostEqual(q.run(c.n, 2 * np.pi, start=c.coherent(2)).mean(c.a)[-1], 2, 3)
        drive = lambda c: c.a + c.a.dag  # noqa: E731
        r = q.run(drive(c), 10, noise=c.loss(1))  # 3e-5 off, at the edge
        self.assertAlmostEqual(r.mean(c.n)[-1], 4 * (1 - np.exp(-5)) ** 2, 3)
        self.assertEqual(q.run(0.5 * drive(c), 5, noise=c.loss(1), method="jump", shots=50).dims, [20])
        c = q.mode(dim=15)
        self.assertAlmostEqual(q.run(c.n, 20, c.ket(5), c.loss(1, thermal=0.5)).mean(c.n)[-1], 0.5, 3)
        self.assertAlmostEqual(q.steady(c.n, c.loss(1, thermal=0.5)).mean(c.n), 0.5, 3)
        for d in (2, 3):  # a step up past the size in one go
            c = q.mode("c", dim=d)
            self.assertRaisesRegex(PhysicsError, f"c had {d} levels", q.run, c.a**3 + c.a.dag**3, 1)

    def test_free_size_grows(self):  # from any start, also one whose size is a power of two
        m = q.mode()
        H, kw = m.n + (m.a + m.a.dag), dict(t=[0, 3], noise=m.loss(0.01))
        w = 1j + 0.005
        for k in (62, 63, 64, 127):  # <n> = |a|^2 of the drive alone + k e^(-loss t)
            want = abs((1 - np.exp(-3 * w)) / w) ** 2 + k * np.exp(-0.03)
            self.assertAlmostEqual(q.run(H, start=m.ket(k), **kw).mean(m.n)[-1], want, 2)
        want, e = q.run(H, start=m.ket(63), method="jump", shots=200, **kw), abs((1 - np.exp(-3 * w)) / w) ** 2
        self.assertLess(abs(want.mean(m.n)[-1] - e - 63 * np.exp(-0.03)), 4 * want.sem(m.n)[-1] + 1e-2)
        for x in (0.5, 1.0, 1.5, 2.0):  # q.steady's sizes are powers of two
            s = q.steady(x * (m.a + m.a.dag), m.loss(1.0))
            a = -2j * x * np.exp(-3 * w) - 2j * (1 - np.exp(-3 * w)) / w
            r = q.run(m.n + 2.0 * (m.a + m.a.dag), start=s, **kw)
            self.assertAlmostEqual(r.mean(m.n)[-1], abs(a) ** 2, 2)

    def test_cut_moves_the_state(self):  # a set size is judged by how far the cut moves the state, not by a chance
        sq = lambda c: 0.1j * (c.a.dag**2 - c.a**2)  # noqa: E731
        free = q.mode()
        want = q.run(sq(free), 20, noise=free.loss(1.0), tol=1e-6).mean(free.x**2)[-1]
        small, big = q.mode(dim=8), q.mode(dim=40)
        self.assertRaisesRegex(
            PhysicsError, "small had 8 levels.*check=False", q.run, sq(small), 20, None, small.loss(1.0)
        )  # it would be 4e-4 off, with 3e-6 of the chance at the top
        self.assertRaisesRegex(PhysicsError, "small had 8 levels", q.steady, sq(small), small.loss(1.0))
        self.assertAlmostEqual(q.run(sq(big), 20, noise=big.loss(1.0)).mean(big.x**2)[-1], want, 4)
        self.assertAlmostEqual(q.steady(sq(big), big.loss(1.0)).mean(big.x**2), want, 4)
        w = q.sweep([0.0, 3.0])  # the rate at which a pulse or a sweep leads past the cut counts
        self.assertRaisesRegex(
            PhysicsError, "small had 8 levels", q.run, w * q.sin(q.t) * (small.a + small.a.dag), 2, tol=1e-3
        )
        c, A = q.mode(dim=20), q.qubit()  # a bath mixes: its small chance at the top is all there is, with no root
        H, noise = 0.3 * (c.a.dag * A.a + c.a * A.a.dag), [c.loss(0.05, thermal=0.75), A.loss(0.05)]
        self.assertLess(q.run(H, 25, A.ket(1), noise).mean(c.n)[-1], 0.75)

    def test_endless_growth(self):  # with noise, growth that gains no time is stopped before it takes hours
        core, c, sizes = q.run.__globals__["_core"], q.mode(), []
        flow, steady = core.flow, core.steady

        def fill(p, *a):  # a run that fills every size, at the times given
            sizes.append(p["cap"][0])
            raise core.Full(0, times[len(sizes) - 1])

        core.flow = core.steady = fill
        try:
            times = [0.7, 1.4, 2.1, 2.8, 3.5]  # doubles each 0.7
            self.assertRaisesRegex(
                PhysicsError, "growing: stopped at t = 2.8 with 512", q.run, 0, 50, c.ket(1), c.gain(1)
            )
            self.assertEqual(sizes, [64, 128, 256, 512])
            sizes.clear()
            times = [0.1, 0.3, 0.7, 1.5, 3.1, 6.3, 12.7, 25.5]  # slower and slower: it may settle, so memory decides
            self.assertRaisesRegex(PhysicsError, "growing", q.run, c.a + c.a.dag, 50, None, c.loss(1))
            self.assertGreater(sizes[-1], 1000)
            for t, most in ((2, 256), (1.6, 512)):  # a displaced jump, whose photons run off: three sizes tell
                sizes.clear()
                times, L = [0.5, 1.36, 1.53, 1.59], q.exp(-0.5j * c.p) * c.a
                self.assertRaisesRegex(PhysicsError, f"with {most}.*tol", q.run, 0, t, c.ket(1), q.jump(L, 1))
                self.assertEqual(sizes[-1], most)
            sizes.clear()
            times = [np.nan]  # q.steady: too small at any size
            self.assertRaisesRegex(
                PhysicsError, r"growing, or settle above 8 levels.*q.mode\(dim=1024\)", q.steady, c.n, c.loss(1)
            )
            sizes.clear()
            self.assertRaisesRegex(PhysicsError, "had 20 levels", q.steady, c.n, c.loss(1), dim=20)

            def gone(*a):
                raise core.Fail('device="gpu", but there is none: this process was forked')

            core.flow = gone  # it says what to do: no bug
            self.assertRaisesRegex(PhysicsError, r"was forked\.$", q.run, c.n, 1)
        finally:
            core.flow, core.steady = flow, steady

    def test_mean_of_all(self):  # all states in one go gives what each gives alone, with lists and growing sizes
        c, A, g, k = q.mode(), q.qubit(), q.sweep([0.1, 0.5]), q.sweep([0.2, 1.0, 3.0])
        H = g * (c.a + c.a.dag) + k * c.a.dag * A.a + k * c.a * A.a.dag
        r = q.run(H, 2, start=A.ket(1), noise=c.loss(0.1))
        for o in (c.n, c.a, A.z * c.x):
            want = [[s.mean(o) for s in row] for row in r._v]
            np.testing.assert_allclose(r.mean(o).reshape(6, -1), want, atol=1e-13)
        np.testing.assert_allclose(r.mean(k * c.n), np.array([0.2, 1, 3])[:, None] * r.mean(c.n), atol=1e-12)
        np.testing.assert_allclose(r.mean([1, 2] * c.n)[..., 1], 2 * r.mean(c.n), atol=1e-12)
        self.assertTrue(np.isrealobj(r.mean(c.n)) and np.iscomplexobj(r.mean(c.a)))

    def test_pickle(self):  # a job sent to a worker, and its answer read with the parent's parts
        c, A = q.mode(), q.qubit()
        job = 0.3 * q.cos(q.t) * (c.a + c.a.dag) + c.n * A.z, 2, A.ket(1), [c.loss(0.1), q.jump(A.z, q.exp(-q.t))]
        back = pickle.loads(pickle.dumps(q.run(*pickle.loads(pickle.dumps(job)))))
        np.testing.assert_array_equal(back.mean(c.n), q.run(*job).mean(c.n))
        U = q.propagator(q.cos(q.t) * A.x, 1)
        np.testing.assert_array_equal(pickle.loads(pickle.dumps(U)).matrix(), U.matrix())

    def test_matmul(self):  # a gate on every state of a run, with @ as with *
        A = q.qubit()
        r = q.run(A.x, 1)
        np.testing.assert_array_equal((A.h @ r).mean(A.z), (A.h * r).mean(A.z))

    def test_from_qutip(self):
        import qutip

        c, A = q.mode(), q.qubit()
        self.assertAlmostEqual(q.from_qutip(qutip.basis(2, 1), A).mean(A.n), 1)
        self.assertAlmostEqual(q.from_qutip(qutip.fock_dm(3, 2), c).mean(c.n), 2)
        self.assertAlmostEqual((q.from_qutip(qutip.sigmax(), A) * A.ket(0)).mean(A.n), 1)

    def test_quick(self):  # import qlay does not import matplotlib
        subprocess.run([sys.executable, "-c", "import sys, qlay; assert 'matplotlib' not in sys.modules"], check=True)
        self.assertIn("run", dir(q))
        self.assertNotIn("check", dir(q))  # tab completion shows the names, not the modules


if __name__ == "__main__":
    unittest.main()
