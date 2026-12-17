"""Watched runs: detectors, their record and feedback, against exact answers and QuTiP. docs/contract.md section 8."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import qutip as qt
from scipy.stats import chi2, ks_2samp, poisson

import qlay as q
from qlay import PhysicsError

A, c = q.qubit("A"), q.mode("c")
S, f, g = q.spin(1, "S"), q.fermion("f"), q.fermion("g")
T = np.linspace(0, 2, 6)
SWITCH = q.step(0.4) - q.step(1.3)  # on at one of the times in T, off between two
TILTED = A.ket(0) + (0.64 + 0.48j) * A.ket(1)


class Watch(unittest.TestCase):
    def near(self, r, o, want, name=""):
        """Every mean of o within 4.5 of its error bars, and 2 of them on average."""
        z = abs(r.mean(o) - want) / np.maximum(r.sem(o), 1e-3)
        self.assertLess(z.max(), 4.5, f"{name} {o}")
        self.assertLess(np.mean(z**2) ** 0.5, 2, f"{name} {o}")

    def test_mean_is_run(self):
        """The mean over the shots is the run that nobody watches."""
        H, drive = 2 * A.x, c.n + c.a + c.a.dag
        both = c.n + A.n + c.a * A.a.dag + c.a.dag * A.a
        cat, hop = c.coherent(1.5) + c.coherent(-1.5), f.a.dag * g.a + g.a.dag * f.a
        mixed = q.state(0.7 * A.ket(0).rho + 0.3 * A.ket(1).rho, A)
        for name, H, start, detect, noise, track in (
            ("current", H, TILTED, A.homodyne(1, phase=1), [], [A.x, A.y, A.z]),
            ("unseen", H, TILTED, A.homodyne(1, eff=0.4), A.dephase(0.2), [A.x, A.y, A.z]),
            ("clicks", H, TILTED, A.count(1), [], [A.x, A.y, A.z]),
            ("mixed start", H, mixed, A.count(1, eff=0.5), A.loss(0.2, thermal=0.3), [A.x, A.y, A.z]),
            ("at odds", H, TILTED, [A.homodyne(1, eff=0.7), q.watch(A.z, 0.5), A.count(0.5)], [], [A.x, A.y, A.z]),
            ("moving", q.cos(3 * q.t) * A.x, TILTED, A.homodyne(q.exp(-q.t)), [], [A.x, A.y, A.z]),
            ("pulse", 5 * (q.step(0.5) - q.step(0.7)) * A.x, TILTED, A.homodyne(1), [], [A.x, A.y, A.z]),
            ("switched", H, TILTED, [A.homodyne(SWITCH), A.count(0.5 - 0.5 * SWITCH)], [], [A.x, A.y, A.z]),
            ("switched, unseen", H, TILTED, q.watch(A.z, SWITCH, eff=0.5), A.loss(SWITCH), [A.x, A.y, A.z]),
            ("cat", 0 * c.n, cat, c.homodyne(1, eff=0.5), [], [c.n, c.x * c.x, c.p * c.p]),
            ("two currents", drive + 0.1 * c.n * c.n, c.coherent(1), c.heterodyne(1), [], [c.n, c.x, c.p]),
            ("thermal", c.n, c.thermal(0.5), c.count(1), c.gain(0.2), [c.n]),
            ("two parts", both, A.ket(1) * c.coherent(1), c.homodyne(0.5), A.loss(0.2), [c.n, A.n, c.x]),
            ("other order", both, c.coherent(1) * A.ket(1), [A.count(0.5), c.count(0.5)], [], [c.n, A.n]),
            ("spin", S.jx, S.ket(0), q.watch(S.jz, 0.5), q.jump(S.jm, 0.2), [S.jz, S.jy]),
            ("fermions", hop, f.ket(1) * g.ket(0), [g.count(1), q.watch(f.n, 0.5)], [], [f.n, g.n, hop]),
        ):
            r = q.run(H, T, start=start, detect=detect, noise=noise, track=track, shots=400, seed=1)
            seen = detect if type(detect) is list else [detect]
            e = q.run(H, T, start=start, noise=[*seen, noise], track=track, method="exact")
            self.assertEqual((r.method, r.record.shape), ("watch", (400, len(seen), 5)), name)
            for o in track:
                self.near(r, o, e.mean(o), name)
                np.testing.assert_allclose(r.runs(o).mean(0), r.mean(o), atol=1e-12)
                self.assertLess(abs(r.last.mean(o) - r.mean(o)[-1]), 1e-9)

    def test_order(self):
        """Steps as long as a loose tol allows do not shift the mean: the draws count what comes after them in a step."""
        d, want = c.homodyne(1), 1.5 * 2**0.5 * np.exp(2 * (0.3 * 2**0.5 - 0.5))
        r = q.run(0.3 * d.signal * c.p, [0, 2], start=c.coherent(1.5), detect=d, track=c.x, shots=40_000, tol=0.03)
        self.assertLess(abs(r.mean(c.x)[-1] - want), 3 * r.sem(c.x)[-1])

    def test_record(self):
        """A current is sqrt(eff) mean(L + L.dag) and noise of 1 / time, here of light whose runs are all alike."""
        N = 1000
        for phase, eff, alpha in ((0, 1, 1.5), (np.pi / 2, 0.6, 1 + 1j), (0.4, 0, 1)):
            r = q.run(0 * c.n, T, start=c.coherent(alpha), detect=c.homodyne(2, phase, eff), track=c.a, shots=N)
            a = alpha * (np.exp(-T[:-1]) - np.exp(-T[1:])) / 0.4  # its mean between two times
            want = (2 * eff) ** 0.5 * 2 * (np.exp(-1j * phase) * a).real
            np.testing.assert_allclose(r.record[:, 0].mean(0), want, atol=4.5 * (1 / 0.4 / N) ** 0.5)
            np.testing.assert_allclose(r.record[:, 0].var(0) * 0.4, 1, atol=4.5 * (2 / N) ** 0.5)
            self.assertLess(abs(r.runs(c.a) - alpha * np.exp(-T)).max(), 1e-3)
        r = q.run(0 * c.n, T, start=c.coherent(1 - 2j), detect=c.heterodyne(2, 0.5), shots=N)
        a = (1 - 2j) * (np.exp(-T[:-1]) - np.exp(-T[1:])) / 0.4
        np.testing.assert_allclose(r.record[:, 0].mean(0), 2**0.5 * a, atol=4.5 * (2 / 0.4 / N) ** 0.5)

    def test_pure(self):
        """Who sees everything knows the state: a pure start stays pure in each run, and a mixed one becomes so."""
        mixed, track = q.state(0.7 * A.ket(0).rho + 0.3 * A.ket(1).rho, A), [A.x, A.y, A.z]
        for d in (A.homodyne(1), A.heterodyne(1), A.count(1), q.watch(A.z, 1)):
            r = q.run(2 * A.x, T, start=TILTED, detect=d, track=track, shots=50)
            np.testing.assert_allclose(sum(r.runs(o) ** 2 for o in track), 1, atol=1e-9)
        r = q.run(2 * A.x, T, start=mixed, detect=q.watch(A.z, 5), track=track, shots=50)
        size = sum(r.runs(o) ** 2 for o in track)
        self.assertLess(size[:, 0].max(), 0.17)
        self.assertGreater(size[:, -1].min(), 0.99)
        r = q.run(2 * A.x, T, start=TILTED, detect=A.homodyne(1, eff=0.5), track=track, shots=50)
        self.assertLess(sum(r.runs(o) ** 2 for o in track)[:, -1].mean(), 0.95)

    def test_poisson(self):
        for eff in (1, 0.5):
            r = q.run(c.n, [0, 1, 2], start=c.coherent(2), detect=c.count(1, eff), shots=4000)
            clicks, mean = r.record[:, 0], 4 * eff * (np.exp([0, -1]) - np.exp([-1, -2]))
            for n, m in zip(clicks.T, mean):
                k = np.arange(8)
                want = 4000 * np.append(poisson.pmf(k, m), poisson.sf(7, m))
                got = np.append([(n == i).sum() for i in k], (n > 7).sum())
                big = want > 5
                self.assertGreater(chi2.sf(((got - want) ** 2 / want)[big].sum(), big.sum()), 1e-3)
            self.assertLess(
                abs(np.corrcoef(clicks.T)[0, 1]), 4 / 4000**0.5
            )  # light of a laser: no click tells of another

    def test_meter(self):
        """A watched A.z ends in 0 or 1 with the chances of the start, and the record says which."""
        start = 0.3**0.5 * A.ket(0) + 0.7**0.5 * A.ket(1)
        r = q.run(0, [0, 4], start=start, detect=q.watch(A.z, 2), track=A.z, shots=4000)
        z = r.runs(A.z)[:, -1]
        self.assertGreater(abs(z).min(), 0.99)
        self.assertLess(abs((z < 0).mean() - 0.7), 4 * (0.21 / 4000) ** 0.5)
        self.assertTrue(((r.record[:, 0, 0] > 0) == (z > 0)).all())

    def test_qutip(self):
        """The spread over the runs, not only their mean, is that of smesolve and ssesolve."""
        t, n = qt.destroy(2), qt.num(2)
        for eff in (1, 0.5):
            r = q.run(1.5 * A.x, T, start=A.ket(1), detect=A.homodyne(1, eff=eff), track=[A.n, A.y], shots=400)
            how = dict(store_measurement=True, keep_runs_results=True, dt=0.004, progress_bar="", map="serial")
            H, ops = 1.5 * qt.sigmax(), dict(sc_ops=[eff**0.5 * t], e_ops=[n, qt.sigmay()], ntraj=400, seeds=1)
            if eff == 1:
                e = qt.ssesolve(H, qt.basis(2, 1), T, options=how, **ops)
            else:
                e = qt.smesolve(H, qt.basis(2, 1), T, c_ops=[(1 - eff) ** 0.5 * t], options=how, **ops)
            for mine, theirs in (
                (r.runs(A.n)[:, 2], np.array(e.runs_expect[0])[:, 2]),
                (r.runs(A.y)[:, -1], np.array(e.runs_expect[1])[:, -1]),
                (r.record[:, 0].mean(-1), np.array(e.measurement)[:, 0].real.mean(-1)),
            ):
                self.assertGreater(ks_2samp(mine, theirs).pvalue, 1e-3)

    def test_feedback(self):
        """Wiseman and Milburn: light whose current x pushes it along x: mean and spread of x are known."""
        for k, s in ((1, -0.5), (2, 0.3)):
            d, fall = c.homodyne(k), s * (2 * k) ** 0.5 - k / 2
            r = q.run(s * d.signal * c.p, T, start=c.coherent(1.5), detect=d, track=c.x, shots=2000)
            self.near(r, c.x, 1.5 * 2**0.5 * np.exp(fall * T))
            var = s**2 * np.expm1(2 * fall * 2) / (2 * fall)
            self.assertLess(abs(r.runs(c.x)[:, -1].var() / var - 1), 4.5 * (2 / 2000) ** 0.5)
        d = c.heterodyne(1)
        H = 0.2j * (d.signal * c.a.dag - np.conj(d.signal) * c.a)
        r = q.run(H, T, start=c.coherent(1 + 2j), detect=d, track=[c.x, c.p], shots=1000)
        for o, x in ((c.x, 1), (c.p, 2)):
            self.near(r, o, x * 2**0.5 * np.exp((0.2 * 2**0.5 - 0.5) * T))

    def test_feedback_unseen(self):
        """With part of the light lost, and a push that moves with time, against the exact equation."""
        d, F, L = A.homodyne(1, eff=0.6), 0.6 * q.cos(2 * q.t) * A.y, A.a
        H = A.x + 0.6 * np.conj(q.cos(2 * q.t) * d.signal) * A.y
        r = q.run(H, T, start=A.ket(1), detect=d, noise=A.dephase(0.1), track=[A.z, A.x], shots=1000)
        noise = [q.jump(0.6**0.5 * L - 1j * F, 1), q.jump(L, 0.4), A.dephase(0.1)]
        e = q.run(A.x + 0.6**0.5 * (F * L + L.dag * F) / 2, T, start=A.ket(1), noise=noise, track=[A.z, A.x])
        [self.near(r, o, e.mean(o)) for o in (A.z, A.x)]

    def test_feedback_clicks(self):
        d = A.count(1)  # each click flips the qubit back up, so it never falls, and clicks go on at rate 1
        r = q.run(np.pi / 2 * d.signal * A.x, [0, 3], start=A.ket(1), detect=d, track=A.n, shots=2000)
        np.testing.assert_allclose(r.runs(A.n), 1, atol=1e-9)
        n = r.record[:, 0, 0]
        self.assertLess(abs(n.mean() - 3), 4.5 * (3 / 2000) ** 0.5)
        self.assertLess(abs(n.var() / 3 - 1), 4.5 * (2 / 2000) ** 0.5)
        d = A.count(1, eff=0.5)  # half of the clicks are missed: it stays up with chance exp(-t / 2)
        r = q.run(np.pi / 2 * d.signal * A.x, T, start=A.ket(1), detect=d, track=A.n, shots=2000)
        self.near(r, A.n, np.exp(-T / 2))
        d = c.count(1)  # a mode is pushed by each click
        r = q.run(0.5 * d.signal * c.p, T, start=c.ket(1), detect=d, track=c.x, shots=1000)
        L = q.jump(q.exp(-0.5j * c.p) * c.a, 1)
        e = q.run(0, T, start=c.ket(1), noise=L, track=c.x, method="jump", shots=4000)
        self.near(r, c.x, e.mean(c.x))

    def test_replay(self):
        """A run given its own record goes the same way: it is off by about the time between two points of the record, or by
        its root when the order of what two detectors show matters, which no record tells."""
        drive, push = 1.5 * A.x + 0.3 * A.z, c.n + 0.5 * (c.a + c.a.dag)
        mixed, d = q.state(0.7 * A.ket(0).rho + 0.3 * A.ket(1).rho, A), A.homodyne(1, eff=0.6)
        for name, H, start, detect, noise, o in (
            ("current", drive, A.ket(1), A.homodyne(1, phase=1), None, A.z),
            ("unseen", drive, mixed, A.homodyne(1, eff=0.5), A.dephase(0.2), A.z),
            ("two currents", drive, A.ket(1), A.heterodyne(1), None, A.y),
            ("clicks", drive, A.ket(1), A.count(1), None, A.z),
            ("clicks, unseen", drive, mixed, A.count(1, eff=0.5), A.loss(0.2, thermal=0.3), A.z),
            ("at odds", drive, A.ket(1), [q.watch(A.z, 0.5, clicks=True), A.homodyne(0.5), A.count(0.5)], None, A.x),
            ("moving", q.cos(3 * q.t) * A.x, A.ket(1), A.homodyne(q.exp(-q.t)), None, A.z),
            ("pulse", 5 * (q.step(0.52) - q.step(0.7)) * A.x, A.ket(1), A.homodyne(1), None, A.z),
            ("switched", drive, A.ket(1), A.homodyne(SWITCH), None, A.z),
            ("bell", drive, A.ket(1), A.homodyne(q.gauss(1.5, 0.2)), None, A.z),  # it starts at 1.5 - 0.8, all but 0.7
            ("pushed back", A.x + 0.6 * d.signal * A.y, A.ket(1), d, None, A.z),
            ("mode, clicks", push, c.ket(3), c.count(1), None, c.n),
            ("mode, current", push, c.ket(1), c.homodyne(1, eff=0.7), None, c.x),
            ("two parts", c.n + A.x * c.x, c.coherent(1) * A.ket(1), [A.count(0.5), c.count(0.5)], None, A.z),
        ):
            off = []
            for n in (20, 80):
                kw = dict(start=start, detect=detect, noise=noise, track=o)
                r = q.run(H, np.linspace(0, 2, n + 1), **kw, shots=30)
                p = q.run(H, r.t, **kw, record=r.record)
                np.testing.assert_array_equal(p.record, r.record)
                off.append(np.mean(abs(r.runs(o) - p.runs(o)) ** 2) ** 0.5)
            self.assertLess(off[1], 0.1 if name == "at odds" else 0.02, name)
            self.assertLess(off[1], (0.8 if name == "at odds" else 0.5) * off[0], name)

    def test_replay_exact(self):
        """What a record tells where that is known. An empty count takes the light down by k / 2, as loss does. Where in its
        time step a click came nobody knows."""
        t, k = [0, 0.5, 1.5], 0.8
        r = q.run(0, t, start=A.h * A.ket(0), detect=A.count(k), track=A.n, record=np.zeros((1, 1, 2)))
        np.testing.assert_allclose(r.mean(A.n), 1 / (1 + np.exp(k * np.array(t))), atol=1e-6)
        r = q.run(0, t, start=c.ket(5), detect=c.count(k), track=c.n, record=[[[0, 2]]])
        np.testing.assert_allclose(r.mean(c.n), [5, 5, 3], atol=1e-6)
        p = 1 / (1 + np.exp(4 * np.array([0, 0.2, -0.3]) * k**0.5))  # a meter that has shown these sums
        r = q.run(0, t, start=A.h * A.ket(0), detect=q.watch(A.z, k), track=A.n, record=[[[0.4, -0.5]]])
        np.testing.assert_allclose(r.mean(A.n), p, atol=1e-6)
        g = 2.0  # up at rate g, a click at rate 1 back down: one click in a time 1.5, at u, then no more
        u = np.linspace(0, 1.5, 100_001)
        up = lambda t: (np.exp(-t) - np.exp(-g * t)) * g / (g - 1)  # no click yet, and it is up  # noqa: E731
        weight, low = up(u), np.exp(-g * (1.5 - u))
        n = np.trapezoid(weight * up(1.5 - u), u) / np.trapezoid(weight * (low + up(1.5 - u)), u)
        r = q.run(0, [0, 1.5], start=A.ket(0), detect=A.count(1), noise=A.gain(g), track=A.n, record=[[[1]]])
        self.assertLess(abs(r.mean(A.n)[-1] - n), 1e-4)

    def test_replay_qutip(self):
        """The same record through QuTiP's solver, whose steps are as long as the record's."""
        t, z = np.linspace(0, 2, 401), 1 - 2 * qt.num(2)
        for eff in (1, 0.6):
            d = A.homodyne(1, eff=eff)
            r = q.run(1.5 * A.x + 0.3 * A.z, t, start=A.ket(1), detect=d, shots=5)
            r = q.run(1.5 * A.x + 0.3 * A.z, t, start=A.ket(1), detect=d, track=A.z, record=r.record)
            lost = dict(c_ops=[(1 - eff) ** 0.5 * qt.destroy(2)]) if eff < 1 else {}
            how = dict(dt=t[1], method="platen", progress_bar="")
            s = qt.SMESolver(
                1.5 * qt.sigmax() + 0.3 * z, [eff**0.5 * qt.destroy(2)], heterodyne=False, options=how, **lost
            )
            for y, mine in zip(r.record, r.runs(A.z)):
                e = s.run_from_experiment(qt.basis(2, 1), t, y, e_ops=[z], measurement=True)
                self.assertLess(abs(e.expect[0] - mine).max(), 0.03)

    def test_replay_shapes(self):
        """One record for each swept value, or one for all, and with units."""
        t, kw = [0, 0.5, 1], dict(start=A.ket(1), detect=A.heterodyne(1), track=A.z)
        w = q.sweep([1, 2, 3], "w")
        r = q.run(w * A.x, t, **kw, shots=4)
        p = q.run(w * A.x, t, **kw, record=r.record)
        one = q.run(2 * A.x, t, **kw, record=r[1].record)
        np.testing.assert_allclose(p[1].runs(A.z), one.runs(A.z), atol=1e-12)
        p = q.run(w * A.x, t, **kw, record=r[1].record)
        np.testing.assert_allclose(p[1].runs(A.z), one.runs(A.z), atol=1e-12)
        self.assertEqual((p.record.shape, p.runs(A.z).shape), ((3, 4, 1, 2), (3, 4, 3)))
        kw["detect"] = A.heterodyne(1 * q.MHz / (2 * np.pi))
        r = q.run(2 / q.us * A.x, np.array(t) * q.us, **kw, record=r[1].record / q.us**0.5)
        np.testing.assert_allclose(r.runs(A.z), one.runs(A.z), atol=1e-6)

    def test_replay_refused(self):
        T, d, e = [0, 0.5, 1, 2], A.homodyne(1), A.count(1)
        y = q.run(0, T, start=A.ket(1), detect=d, shots=4).record
        n = np.array([[[0, 1, 0]]])
        for says, detect, record, more in (
            ("needs the detectors", None, y, {}),
            (r"\(runs, 1, 3\) here. You gave the shape \(4, 1, 2\)", d, y[..., 1:], {}),
            (r"rec\[None\]", d, y[0], {}),
            ("what r.record gives", d, "here", {}),
            ("what r.record gives", d, y[:0], {}),
            ("what r.record gives", [d, e], y, {}),
            ("NaN", d, y * np.nan, {}),
            ("shows real numbers", d, 1j * y, {}),
            ("whole numbers", e, n + 0.5, {}),
            ("whole numbers", e, -n, {}),
            ("should have none", d, y / q.us**0.5, {}),
            (r"can't be: what run 0 shows between t\[0\] and t\[1\]", d, 100 * y, {}),
            (r"can't be: what run 0 shows between t\[1\] and t\[2\]", e, n, dict(start=A.ket(0))),
            (r"can't be: what run 0 shows between t\[2\] and t\[3\]", e, n + [0, 0, 1], {}),
            ("too many to place", c.count(1), 0 * n + 90, dict(start=c.coherent(20))),
        ):
            with self.assertRaisesRegex(PhysicsError, says) as got:
                q.run(0, T, **{"start": A.ket(1), **more}, detect=detect, record=record)
            self.assertNotIn("bug", str(got.exception))

    def test_clicks(self):
        """When each detector clicks, against mcsolve: the first time of each, the waits, and how many runs have none."""
        H, t, two = 1.5 * A.x + 0.3 * A.z, np.linspace(0, 3, 7), 1 - 2 * qt.num(2)
        ops, how = [qt.destroy(2), 0.8**0.5 * two, 0.1**0.5 * qt.create(2)], dict(progress_bar="")
        e = qt.mcsolve(1.5 * qt.sigmax() + 0.3 * two, qt.basis(2, 1), t, ops, ntraj=2000, seeds=1, options=how)
        theirs = [list(zip(*x)) for x in zip(e.col_times, e.col_which)]
        seen = [A.count(1), q.watch(A.z, 0.8, clicks=True), q.watch(A.a.dag, 0.1, clicks=True)]
        noise = dict(noise=[A.loss(1), [q.jump(A.z, 0.8), A.gain(0.1)]], method="jump")
        for name, kw in (("jumps", noise), ("detect", dict(detect=seen)), ("track", dict(detect=seen, track=A.z))):
            r = q.run(H, t, start=A.ket(1), shots=2000, **kw)
            mine = r.clicks
            for k in range(3):
                first = lambda runs: [min(x) for y in runs if (x := [t for t, d in y if d == k])]  # noqa: B023, E731
                many = lambda runs: [sum(d == k for _, d in y) for y in runs]  # noqa: B023, E731
                self.assertGreater(ks_2samp(first(mine), first(theirs)).pvalue, 1e-3, name)
                self.assertGreater(ks_2samp(many(mine), many(theirs)).pvalue, 1e-3, name)
            waits = lambda runs: [b[0] - a[0] for y in runs for a, b in zip(y, y[1:])]  # noqa: E731
            self.assertGreater(ks_2samp(waits(mine), waits(theirs)).pvalue, 1e-3, name)
            self.assertTrue(all(y == sorted(y) for y in mine))
            if "detect" in kw:  # the record counts them
                count = [[np.histogram([t for t, d in y if d == k], t)[0] for k in range(3)] for y in mine]
                np.testing.assert_array_equal(r.record, count)

    def test_clicks_kept(self):
        """Runs with none, two jumps of one piece, units, sweeps and saved files."""
        r = q.run(0, [0, 3], start=A.ket(1), noise=A.loss(0.1), method="jump", shots=4000)
        none = np.exp(-0.3)
        self.assertLess(abs(np.mean([not y for y in r.clicks]) - none), 4 * (none * (1 - none) / 4000) ** 0.5)
        pieces = [A.dephase(1), A.loss(1, thermal=1)]
        r = q.run(0, [0, 3], start=A.ket(1), noise=pieces, method="jump", shots=20)
        self.assertEqual({k for y in r.clicks for _, k in y}, {0, 1})
        t, kw = [0, 1 * q.us, 4 * q.us], dict(start=A.ket(1), shots=30)
        for more in ({}, dict(track=A.z)):
            r = q.run(0, t, detect=A.count([0.2 / q.us, 1 / q.us], eff=0.5), **kw, **more)
            self.assertRaisesRegex(PhysicsError, r"r\[i\]", lambda: r.clicks)  # noqa: B023
            self.assertNotIn("clicks", dir(r))
            with tempfile.TemporaryDirectory() as at:
                r.save(Path(at) / "r.npz")
                back = q.load(Path(at) / "r.npz")
            one = q.run(0, t, detect=A.count(1 / q.us, eff=0.5), **kw, **more)
            for x in (r[1], back[1], one):
                self.assertEqual(x.clicks, one.clicks)
                self.assertEqual([len(y) for y in x.clicks], x.record.sum((1, 2)).tolist())
            self.assertIn("clicks", dir(one))
            self.assertTrue(all(0 * q.us < t < 4 * q.us for y in one.clicks for t, _ in y))
        for kw in (dict(), dict(detect=A.homodyne(1)), dict(detect=A.count(1), record=[[[0]]])):
            r = q.run(0, [0, 1], start=A.ket(1), **kw)
            self.assertRaisesRegex(PhysicsError, "no list of clicks", lambda: r.clicks)  # noqa: B023

    def test_counters(self):
        """Counters alone go by dice alone: the same law as when the mean of each run is kept, and quicker."""
        H, kw = c.n + A.x + c.a * A.a.dag + c.a.dag * A.a, dict(start=A.ket(1) * c.ket(2), noise=A.dephase(0.2))
        seen = [c.count(1, eff=0.6), A.count(0.5)]
        a = q.run(H, T, detect=seen, shots=2000, **kw)
        b = q.run(H, T, detect=seen, shots=2000, track=A.z, **kw)
        e = q.run(H, T, **{**kw, "noise": [*seen, kw["noise"]]})
        self.assertEqual((a.method, a.record.shape), ("watch", b.record.shape))
        for k in (0, 1):
            x, y = (r.record[:, k].sum(1) for r in (a, b))
            self.assertLess(abs(x.mean() - y.mean()), 4.5 * ((x.var() + y.var()) / 2000) ** 0.5)
            self.assertGreater(ks_2samp(x, y).pvalue, 1e-3)
        for o in (c.n, A.n):
            self.near(a, o, e.mean(o))
        self.assertRaisesRegex(PhysicsError, "track=A.z", a.mean, A.z)
        self.assertRaisesRegex(PhysicsError, "track", a.runs, A.n)
        none = q.run(H, T, detect=c.count(1, eff=0), shots=50, **kw)
        self.assertEqual((none.record.sum(), none.clicks), (0, [[]] * 50))

    def test_sem(self):
        """Runs that are all equal have no random error. Until the first click comes, a bar is there for it."""
        for d in (A.homodyne(1), A.count(1)):
            for more in ({}, dict(track=A.n)):
                r = q.run(A.x, [0, 1, 2], start=A.ket(1), detect=d, shots=50, **more)
                self.assertEqual(r.sem(A.n)[0], 0)
                self.assertGreater(r.sem(A.n)[1:].min(), 0)

    def test_until(self):
        """sem= goes on until every tracked mean is that sure, and the batches read as one run."""
        kw = dict(start=A.ket(1), track=[A.z, A.y], shots=10**5, sem=0.02, seed=3)
        e = q.run(1.5 * A.x, T, start=A.ket(1), noise=A.loss(1))
        for name, k in (
            ("jump", dict(noise=A.loss(1), method="jump")),
            ("current", dict(detect=A.homodyne(1, eff=0.5))),
            ("clicks", dict(detect=[A.count(0.6), A.count(0.4, eff=0.5)])),
        ):
            r = q.run(1.5 * A.x, T, **kw, **k)
            for o in (A.z, A.y):
                self.assertLess(r.sem(o).max(), 0.02, name)
                self.near(r, o, e.mean(o), name)
                self.assertLess(abs(r.last.mean(o) - r.mean(o)[-1]), 1e-9, name)
                if "detect" in k:
                    x = r.runs(o)
                    self.assertLess(abs(r.mean(o) - x.mean(0)).max(), 1e-12, name)
                    self.assertLess(abs(r.sem(o) - x.std(0, ddof=1) / len(x) ** 0.5).max(), 1e-12, name)
                    self.assertEqual(len(x), len(r.record), name)
                    self.assertTrue(100 < len(x) < 10**4, name)
            self.assertTrue(np.array_equal(r.mean(A.z), q.run(1.5 * A.x, T, **kw, **k).mean(A.z)), name)
        self.assertEqual([len(x) for x in r.clicks], r.record.sum((1, 2)).tolist())

    def test_until_sweep(self):
        """Swept, with a mode that sizes itself: each row keeps its own clicks."""
        both, k = [c.count(1), A.count(0.5)], [0.5, 1.5]
        H = np.array(k) * (A.x + c.x)
        r = q.run(H, T, start=A.ket(1) * c.ket(1), detect=both, track=[A.z, c.n], sem=0.03, shots=10**5)
        self.assertGreater(r.record.shape[1], 100)
        for i, w in enumerate(k):
            x, e = r[i], q.run(w * (A.x + c.x), T, start=A.ket(1) * c.ket(1), noise=[c.loss(1), A.loss(0.5)])
            for o in (A.z, c.n):
                self.assertLess(x.sem(o).max(), 0.03)
                self.near(x, o, e.mean(o), w)
                self.assertLess(abs(x.last.mean(o) - x.mean(o)[-1]), 1e-6)
            for d in (0, 1):
                self.assertEqual([sum(m == d for _, m in y) for y in x.clicks], x.record[:, d].sum(1).tolist())

    def test_until_limits(self):
        go = lambda **k: q.run(A.x, 1, **{**dict(start=A.ket(1), track=A.z, sem=0.01, shots=300), **k})  # noqa: E731
        jump, d = dict(noise=A.loss(1), method="jump"), dict(detect=A.homodyne(1))
        with self.assertWarnsRegex(UserWarning, "^300 runs have a random error of 0.0.* give a larger shots"):
            self.assertEqual(len(go(**jump).clicks), 300)
        r = go(track=q.MHz * A.z, sem=0.1 * q.MHz, shots=10**5, **jump)
        self.assertLess(max(r.sem(q.MHz * A.z) / q.MHz), 0.1)
        self.assertGreater(len(go(detect=A.count(1e-9), shots=1000).clicks), 299)  # no click yet is not certainty
        for says, k in (
            ("sem is for random runs", {}),
            ("sem is for random runs", dict(noise=A.loss(1))),
            ("sem is for random runs", dict(method="jump")),
            ("sem is for random runs", dict(detect=A.homodyne(1), record=np.zeros((1, 1, 100)))),
            ("give them in track", dict(track=None, **d)),
            ("a number above 0", dict(sem=0, **d)),
            ("a number above 0", dict(sem=True, **d)),
            ("a number above 0", dict(sem=[0.1, 0.2], **d)),
            ("unit of the means", dict(sem=q.MHz, **d)),
            ("unit of the means", dict(track=q.MHz * A.z, **d)),
            ("One run alone", dict(shots=1, **d)),
        ):
            self.assertRaisesRegex(PhysicsError, says, lambda: go(**k))

    def test_heterodyne(self):
        """Its signal is complex: pushed with its mirror, or by one part, as the light's x and p say."""
        d = c.heterodyne(1)
        X, kw = 0.2j * d.signal * c.a.dag, dict(start=c.coherent(1 + 2j), detect=d, track=c.a, shots=50)
        two = 0.2j * (d.signal.real * (c.a.dag - c.a) + 1j * d.signal.imag * (c.a.dag + c.a))
        a, b = q.run(X + X.dag, T, **kw), q.run(two, T, **kw)
        np.testing.assert_allclose(a.runs(c.a), b.runs(c.a), atol=1e-6)
        self.assertRaisesRegex(PhysicsError, r"X \+ X.dag", q.run, X, T, **kw)

    def test_units(self):
        t = [0, 0.5 * q.us, 1 * q.us]
        kw = dict(start=A.ket(1), track=A.z, shots=100)
        d = A.homodyne(2 / q.us)
        r = q.run(0.2 * q.MHz * A.x + 0.5 * (1 / q.us) ** 0.5 * d.signal * A.y, t, detect=d, **kw)
        d = A.homodyne(2)
        p = q.run(0.4 * np.pi * A.x + 0.5 * d.signal * A.y, [0, 0.5, 1], detect=d, **kw)
        np.testing.assert_allclose(r.record / (1 / q.us) ** 0.5, p.record, rtol=1e-6)
        np.testing.assert_allclose(r.runs(A.z), p.runs(A.z), atol=1e-6)
        r = q.run(0.2 * q.MHz * A.x, t, detect=A.count(2 / q.us), **kw)
        self.assertEqual(type(r.record), np.ndarray)  # clicks have no unit
        two = [A.homodyne(1 / q.us), A.count(1 / q.us)]
        self.assertRaisesRegex(PhysicsError, "one r.record", q.run, 0, t, detect=two, **kw)
        d, e = A.homodyne(2 / q.us), A.count(2 / q.us)
        for says, H, seen in (
            (r"0.3 \* q.MHz\*\*0.5", 0.3 * d.signal * A.y, d),
            (r"0.3 \* q.MHz\*\*0.5", 0.3 * q.MHz * d.signal * A.y, d),
            ("a plain number", 0.3 * q.MHz * e.signal * A.y, e),
        ):
            self.assertRaisesRegex(PhysicsError, says, q.run, H, t, detect=seen, **kw)
        q.run(0.3 * q.MHz**0.5 * d.signal * A.y, t, detect=d, **kw)
        d = A.homodyne(2)
        self.assertRaisesRegex(PhysicsError, "t has no unit", q.run, q.MHz**0.5 * d.signal * A.y, 1, detect=d, **kw)

    def test_sweep(self):
        """Each swept value is its own run, bytes and all. A saved result comes back whole."""
        d, t = [A.homodyne(0.5, eff=0.5), A.count([0.1, 0.5, 2])], [0, 1, 2]
        kw = dict(start=A.ket(1), track=[A.z, A.a], shots=20, seed=4)
        r = q.run(q.sweep([1, 2], "w") * A.x, t, detect=d, **kw)
        self.assertEqual((r.record.shape, r.runs(A.z).shape), ((2, 3, 20, 2, 2), (2, 3, 20, 3)))
        self.assertTrue(np.isrealobj(r.runs(A.z)) and np.iscomplexobj(r.runs(A.a)))
        one = q.run(2 * A.x, t, detect=[A.homodyne(0.5, eff=0.5), A.count(0.1)], **kw)
        with tempfile.TemporaryDirectory() as at:
            r.save(Path(at) / "r.npz")
            back = q.load(Path(at) / "r.npz")
        for x in (r[1][0], back[1][0], one):
            self.assertEqual(x.record.tobytes(), one.record.tobytes())
            self.assertEqual(x.runs(A.a).tobytes(), one.runs(A.a).tobytes())
        self.assertFalse(
            (q.run(2 * A.x, t, detect=A.homodyne(1), **{**kw, "seed": 5}).record == one.record[:, :1]).any()
        )

    def test_size(self):
        """A mode finds its size from any start, and one whose size is set too small is refused, as without detect."""
        H, n = c.n + 2 * (c.a + c.a.dag), dict(track=c.n, shots=50)
        for start in (c.ket(0), c.coherent(1)):
            e = q.run(H, T, start=start, noise=c.loss(1), track=c.n)
            for d in (c.count(1), c.homodyne(1, eff=0.5)):
                r = q.run(H, T, start=start, detect=d, **n)
                np.testing.assert_allclose(r.mean(c.n), e.mean(c.n), atol=2e-3)  # a coherent state tells nothing
        for d in (c.count(1), c.homodyne(1, eff=0.5)):
            self.assertRaisesRegex(PhysicsError, "had 8 levels", q.run, H, T, start=c.ket(0), detect=d, dim=8, **n)
            r = q.run(H, T, start=c.ket(0), detect=d, dim=40, **n)
            np.testing.assert_allclose(r.mean(c.n), q.run(H, T, start=c.ket(0), noise=d).mean(c.n), atol=2e-3)

    def test_scaled(self):
        """A number times a detector, as plain noise, scales its rate, also when two numbers below 0 make it."""
        f, want = 0 * q.t - 1, np.exp(-T)
        for d in (A.homodyne(f, phase=1), A.heterodyne(f), A.count(f), q.watch(A.a, f)):
            for noise in (d * f, f * d, d * -0.5 * (-2 * f), d / f):
                np.testing.assert_allclose(q.run(0, T, start=A.ket(1), noise=noise).mean(A.n), want, atol=1e-4)
            self.assertRaisesRegex(PhysicsError, "can't be negative", q.run, 0, T, start=A.ket(1), detect=d)

    def test_small(self):
        r = q.run(0, [0, 1], start=A.ket(1), detect=A.count(1), track=A.n, shots=1)
        self.assertTrue(np.isnan(r.sem(A.n)).all())
        r = q.run(0, 0, start=A.ket(1), detect=A.count(1), track=A.n, shots=3)
        self.assertEqual((r.record.shape, r.runs(A.n).tolist()), ((3, 1, 0), [[1]] * 3))
        self.assertEqual(q.run(0, 1, start=A.ket(1), detect=[]).method, "exact")
        first = q.run(A.x, [0, 1], start=A.ket(1), detect=A.homodyne(1), shots=30)
        self.assertEqual(q.run(A.x, [0, 1], start=first, detect=A.homodyne(1), shots=30).record.shape, (30, 1, 1))

    def test_refused(self):
        d, e = A.homodyne(1), A.count(1)
        go = lambda H, **k: lambda: q.run(H, 1, start=A.ket(1), **k)  # noqa: E731
        s = d.signal
        for says, what in (
            ("detect is a detector", go(A.x, detect=A.loss(1))),
            ("detect is a detector", go(A.x, detect=3)),
            ("given twice", go(A.x, detect=[d, d])),
            ("given twice", go(A.x, detect=d, noise=d)),
            ("its own method", go(A.x, detect=d, method="jump")),
            ("its own method", go(A.x, detect=d, device="gpu")),
            ("only in H", go(s * A.x)),
            ("only in H", lambda: A.loss(s)),
            ("only in H", lambda: q.eig(s * A.x)),
            ("does not watch", go(s * A.x, detect=e)),
            ("no power", go(s**2 * A.x, detect=d)),
            ("no power", go(q.sin(s) * A.x, detect=d)),
            ("no power", go(s * s * A.x, detect=d)),
            ("no power", go(A.x / s, detect=d)),
            ("real energies", go(s * A.a, detect=d)),
            ("beside an operator", go(0.3 * s, detect=d)),
            ("beside an operator", go(A.x + 0.3 * s, detect=d)),
            ("has to be fixed", go(e.signal * q.t * A.x, detect=e)),
            ("has to be fixed", go(e.signal * [1, 2] * A.x, detect=e)),
            ("can't be negative", lambda: A.homodyne(-1)),
            ("no unit", lambda: A.homodyne(1, phase=2 * q.GHz)),
            ("real number", lambda: A.homodyne(1, phase=1j)),
            ("takes a rate", lambda: A.count(5 * q.us)),
            ("0 to 1", lambda: A.homodyne(1, eff=1.2)),
            ("0 to 1", lambda: A.count(1, eff=[0.1, 0.2])),
            ("0 to 1", lambda: q.watch(A.z, 1, eff=True)),
            ("takes an operator", lambda: q.watch(3, 1)),
            ("f.count", lambda: f.homodyne(1)),
            ("number of fermions", lambda: q.watch(f.a, 1)),
            ("number of fermions", lambda: q.watch(f.a * g.n, 1)),
            ("q.watch", lambda: S.count(1)),
            ("no unit, but t has one", lambda: q.run(q.MHz * A.x, 1 * q.us, detect=d)),
            ("Nothing was watched", lambda: q.run(A.x, 1).record),
            ("Nothing was watched", lambda: q.run(A.x, 1, track=A.n).runs(A.n)),
            ("track", lambda: q.run(A.x, 1, detect=d, shots=3).runs(A.x)),
        ):
            self.assertRaisesRegex(PhysicsError, says, what)


if __name__ == "__main__":
    unittest.main()
