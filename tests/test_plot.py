import unittest
from types import SimpleNamespace as NS

import matplotlib

matplotlib.use("Agg")
import numpy as np

import qlay as q
from qlay import plot
from qlay.check import PhysicsError
from qlay.op import Part
from qlay.state import state

MODE, QUBIT, Q2 = Part("m", 8, "mode"), Part("q", 2, "qubit"), Part("r", 2, "qubit")


def S(v, *parts):
    return state(np.asarray(v, complex) / np.linalg.norm(v), *parts)


class R:
    def __init__(self, last, axes):
        self.last, self._axes, self.t = last, axes, np.linspace(0, 1, 5)

    def mean(self, o):
        n = [len(a.vals) for a in self._axes]
        return np.ones((*n, 5)) * (np.arange(int(np.prod(n or [1]))).reshape(*n, 1) if n else 1)


class Plot(unittest.TestCase):
    def tearDown(self):
        matplotlib.pyplot.close("all")

    def test_wigner_scale_is_centred(self):
        f = plot.wigner(S([0, 1] + [0] * 6, MODE))
        a = f.axes[0]
        self.assertEqual((a.get_xlabel(), a.get_ylabel()), ("x", "p"))
        lo, hi = a.collections[0].get_clim()
        self.assertEqual(lo, -hi)

    def test_bloch(self):
        f = plot.bloch(S([1, 1], QUBIT))
        self.assertEqual(f.axes[0].get_zlabel(), "z")
        with self.assertRaises(PhysicsError):
            plot.bloch(S([1, 0, 0], Part("t", 3, "qudit")))

    def test_bars(self):
        f = plot.bars(S([0.6, 0.8], QUBIT))
        np.testing.assert_allclose([b.get_height() for b in f.axes[0].patches], [0.36, 0.64])
        self.assertEqual(f.axes[0].get_xlabel(), "level")
        bell = plot.bars(S([1, 0, 0, 1], QUBIT, Q2), QUBIT)  # one part of two, traced out
        np.testing.assert_allclose([b.get_height() for b in bell.axes[0].patches], [0.5, 0.5])

    def test_levels(self):
        self.assertEqual(plot.levels([0, 1, 2.5]).axes[0].get_ylabel(), "energy")
        self.assertEqual(len(plot.levels(np.zeros((4, 3))).axes[0].lines), 3)

    def test_lines_one_per_swept_value(self):
        sw = NS(dim=(0, 0), name="g", vals=[0.1, 0.2, 0.3])
        a = plot.lines(R(None, [sw]), "n").axes[0]
        self.assertEqual(len(a.lines), 3)
        self.assertEqual([t.get_text() for t in a.get_legend().get_texts()], ["g=0.1", "g=0.2", "g=0.3"])
        self.assertEqual(a.get_xlabel(), "t")
        with self.assertRaises(PhysicsError):
            plot.lines(R(None, []))

    def test_plot_picks(self):
        m, q = S([0, 1] + [0] * 6, MODE), S([1, 0], QUBIT)
        m.parts[0].n = q.parts[0].n = "n"  # the stand-in result ignores the operator
        self.assertEqual(len(plot.plot(R(m, [])).axes), 3)  # lines, wigner, colour bar
        self.assertEqual(len(plot.plot(R(q, [])).axes), 1)
        mq = S([1, 0] * 8, MODE, QUBIT)  # a mode with a qubit still draws its Wigner picture
        mq.parts[0].n = mq.parts[1].n = "n"
        self.assertEqual(len(plot.plot(R(mq, [])).axes), 3)

    def test_swept_state(self):
        sw = NS(dim=(0, 0), name="g", vals=[1, 2, 3])
        s = S([1, 0], QUBIT)
        s.axis, s.v = sw, np.stack([s.v] * 3)
        for f in (plot.bars, plot.bloch, plot.wigner):
            with self.assertRaisesRegex(PhysicsError, "3 runs: pick one"):
                f(s)
        s.parts[0].n = "n"
        self.assertEqual(len(plot.plot(R(s, [sw])).axes), 1)

    def test_lines_labels_and_complex(self):
        sw = NS(dim=(0, 0), name="g", vals=[1, 2])
        a = plot.lines(R(None, [sw]), "x", "n").axes[0]
        self.assertEqual(a.get_legend().get_texts()[0].get_text(), "x g=1")
        r = R(None, [])
        r.mean = lambda o: np.ones(5) * 1j
        with self.assertRaisesRegex(PhysicsError, "not real"):
            plot.lines(r, "a")

    def test_units_and_two_lists(self):
        from qlay.units import GHz, MHz, Qty

        sw = NS(dim=(-1, 0), name="d", vals=(np.array([-20, 20]) * MHz).val)  # a swept value shows in its unit
        self.assertEqual(plot.lines(R(None, [sw]), "n").axes[0].lines[0].get_label(), "d=-20 MHz")
        sw.vals = (np.array([-20, 0, 0.5]) * MHz).val  # one unit for the whole list
        labels = [x.get_label() for x in plot.lines(R(None, [sw]), "n").axes[0].lines]
        self.assertEqual(labels, ["d=-20 MHz", "d=0 MHz", "d=0.5 MHz"])

        r = R(None, [])
        r.t = Qty(np.linspace(0, 5e-8, 5), (1, 0))
        a = plot.lines(r, "n").axes[0]
        self.assertEqual((a.get_xlabel(), a.get_ylabel()), ("t (ns)", "mean n"))
        np.testing.assert_allclose(a.lines[0].get_xdata()[-1], 50)
        self.assertEqual(plot.levels(np.array([0, 6.06]) * GHz).axes[0].get_ylabel(), "energy (GHz)")
        m = S([0, 1] + [0] * 6, MODE)
        m.parts[0].n = "n"
        two = R(
            [m, m], [NS(dim=(0, 0), name="g", vals=[1, 2]), NS(dim=(0, 0), name="k", vals=[3])]
        )  # two lists: last is a list of states
        self.assertEqual(len(plot.plot(two).axes), 1)

    def test_shown_once(self):  # by the cell's last line, which closes it, or else by the notebook when the cell ends
        import sys

        import matplotlib.pyplot as plt

        shown = []
        sys.modules["IPython.display"] = NS(display=shown.append)
        try:
            f = plot.bars(S([1, 0], QUBIT))
            self.assertIn(f.number, plt.get_fignums())  # open, so a plot not on the last line still shows
            f._ipython_display_()
            self.assertEqual(shown, [f])
            self.assertNotIn(f.number, plt.get_fignums())
            self.assertFalse(hasattr(f, "_ipython_display_"))  # shown as a plain figure, once
            mine, ax = plt.subplots(1, 2)  # the same on the user's own axes
            plot.bars(S([1, 0], QUBIT), ax=ax[0])
            plot.lines(R(None, []), "n", ax=ax[1])._ipython_display_()
            self.assertEqual(shown, [f, mine])
            self.assertNotIn(mine.number, plt.get_fignums())
        finally:
            del sys.modules["IPython.display"]
            plt.close("all")

    def test_ball_numbers(self):  # spin_wigner and spin_q_function
        import qutip as qt

        th, ph, rng = np.linspace(0, np.pi, 9), np.linspace(0, 2 * np.pi, 14), np.random.default_rng(0)
        for part in (q.qubit(), q.spin(0.5), q.spin(1), q.spin(1.5), q.spin(6)):
            d = part.dim
            for r in (1, 3):  # pure and mixed
                v = rng.normal(size=(d, r, 2)) @ (1, 1j)
                s = q.state(v @ v.conj().T / np.linalg.norm(v) ** 2, part)
                np.testing.assert_allclose(
                    s.wigner(part, th, ph), qt.spin_wigner(qt.Qobj(s.rho), th, ph)[0], atol=1e-12
                )
                np.testing.assert_allclose(
                    s.husimi(part, th, ph), qt.spin_q_function(qt.Qobj(s.rho), th, ph)[0], atol=1e-12
                )
        S = q.spin(40)  # a big one: its sum over the ball, and over W^2, which is 1 for a pure state
        x, w = np.polynomial.legendre.leggauss(90)
        ph, dp = np.arange(170) * np.pi / 85, np.pi / 85
        W, Q = S.ket(3).wigner(S, np.arccos(x), ph), S.ket(3).husimi(S, np.arccos(x), ph)
        self.assertAlmostEqual((W @ w).sum() * dp, (4 * np.pi / 81) ** 0.5, 10)
        self.assertAlmostEqual((W**2 @ w).sum() * dp, 1, 10)
        self.assertAlmostEqual((Q @ w).sum() * dp, 4 * np.pi / 81, 10)

    def test_ball_parts(self):
        A, S, c = q.qubit("A"), q.spin(1, "S"), q.mode("c")
        n = lambda a: (1 + 3**0.5 * a) / (8 * np.pi) ** 0.5  # W of a qubit, a = its arrow along (th, ph)
        self.assertAlmostEqual((A.ry(0.4) * A.ket(0)).wigner(A, 0.4, 0)[0, 0], n(1))
        self.assertAlmostEqual((A.h * A.ket(0)).wigner(A, np.pi / 2, np.pi)[0, 0], n(-1))
        a, b = S.ket(1) * A.ket(1), A.ket(1) * S.ket(1)  # parts in any order
        np.testing.assert_allclose(a.wigner(S), S.ket(1).wigner(), atol=1e-14)
        np.testing.assert_allclose(b.husimi(S), S.ket(1).husimi(), atol=1e-14)
        self.assertEqual(a.wigner(S, np.zeros(3), np.zeros(5)).shape, (5, 3))
        swept = A.rx([0, 1, 2]) * A.ket(0)
        np.testing.assert_allclose(swept.wigner()[2], (A.rx(2) * A.ket(0)).wigner(), atol=1e-14)
        self.assertEqual((c.ket(0) * A.ket(0)).wigner().shape, (121, 121))  # a mode goes first, as before
        r = q.run(A.x, [0, 1], start=A.ket(0))
        np.testing.assert_allclose(r.wigner(), r.last.wigner(A))
        self.assertRaisesRegex(PhysicsError, "0 modes and 2 qubits or spins", a.wigner)
        self.assertRaisesRegex(PhysicsError, "unit", A.ket(0).wigner, A, 1 * q.ns)
        self.assertRaisesRegex(PhysicsError, "NaN", A.ket(0).wigner, A, np.nan)
        self.assertRaisesRegex(PhysicsError, "one list", A.ket(0).wigner, A, np.zeros((2, 2)))

    def test_sphere(self):
        A, S = q.qubit("A"), q.spin(2, "S")
        for f, lo in ((plot.sphere(S.ket(1)), -1), (plot.wigner(S.ket(1)), -1), (plot.husimi(S.ket(1)), 0)):
            self.assertEqual(len(f.axes), 3)  # both sides, colour bar
            a, b = f.axes[0].collections[0].get_clim()
            self.assertAlmostEqual(a, lo * b)
        self.assertEqual(len(plot.sphere(S.ket(1) * A.ket(0), A, kind="husimi").axes), 3)
        self.assertRaisesRegex(PhysicsError, "plot.wigner", plot.sphere, q.mode().ket(0))
        self.assertRaisesRegex(PhysicsError, "kind is", plot.sphere, A.ket(0), A, "bloch")
        self.assertRaisesRegex(PhysicsError, "no x, p or ax", plot.wigner, A.ket(0), x=[0, 1])
        self.assertRaisesRegex(PhysicsError, "pick one", plot.sphere, A.rx([0, 1]) * A.ket(0))

    def test_matrix(self):
        A, B = q.qubit("A"), q.qubit("B")
        s = A.rx(1) * A.ket(0) * B.ket(1)

        def look(f, n):  # the numbers drawn, and the names of rows and columns
            self.assertEqual(len(f.axes), n + 1)
            a = f.axes[0]
            lo, hi = a.collections[0].get_clim()
            self.assertEqual(lo, -hi)
            names = [[t.get_text() for t in x.get_ticklabels()] for x in (a.yaxis, a.xaxis)]
            return [x.collections[0].get_array().reshape(len(names[0]), -1) for x in f.axes[:n]], names

        (re, im), names = look(plot.matrix(s), 2)
        np.testing.assert_allclose(re + 1j * im, s.rho)
        self.assertEqual(names, [["00", "01", "10", "11"]] * 2)
        f = plot.matrix(5 * q.GHz * A.z * B.x)  # real: one picture, in its unit
        np.testing.assert_allclose(look(f, 1)[0][0], 5 * (A.z * B.x).matrix().real)
        self.assertEqual(f.axes[-1].get_ylabel(), "value (GHz)")
        self.assertEqual(f.axes[0].get_ylim(), (4, 0))  # the first row on top
        self.assertEqual(look(plot.matrix([[0, 1, 2], [3, 4, 5]]), 1)[1], [["0", "1"], ["0", "1", "2"]])
        self.assertEqual(look(plot.matrix(np.eye(2), names=["up", "down"]), 1)[1], [["up", "down"]] * 2)
        self.assertEqual(len(plot.matrix(np.eye(100)).axes[0].get_xticks()), 15)  # not a hundred names
        chi = np.array([[0.5, 0, 0, 0.5j], [0] * 4, [0] * 4, [-0.5j, 0, 0, 0.5]])
        (re, im), names = look(plot.matrix(NS(parts=(A,), choi=0, chi=chi)), 2)  # a map of a qubit
        np.testing.assert_allclose(re + 1j * im, chi)
        self.assertEqual(names[0], ["I", "X", "Y", "Z"])
        _, names = look(plot.matrix(NS(parts=(q.qudit(3),), choi=np.eye(9))), 1)  # and of a qutrit
        self.assertEqual(names[0][:4], ["00", "01", "02", "10"])
        plot.matrix(np.zeros((2, 2)))  # nothing in it
        for bad, why in (
            ([1, 2], "one table"),
            ([1, 2] * A.z, "one table"),
            (A.rx([0, 1]) * A.ket(0), "pick one"),
            ([[np.nan, 0], [0, 1]], "NaN"),
            ([s, s], "you gave"),
            (q.mode().a, "matrix\\(dim=10\\)"),
        ):
            self.assertRaisesRegex(PhysicsError, why, plot.matrix, bad)
        self.assertRaisesRegex(PhysicsError, "you gave 3", plot.matrix, np.eye(2), ["a", "b", "c"])

    def test_schmidt(self):
        A, B, C, f, g = q.qubit("A"), q.qubit("B"), q.qudit(3, "C"), q.fermion("f"), q.fermion("g")
        bell = 1j * (q.cx(A, B) * A.h * (A.ket(0) * B.ket(0))) * C.ket(2)
        p = plot.schmidt(bell, A)
        self.assertEqual(p.get_suptitle(), "Schmidt numbers 0.707, 0.707")
        self.assertEqual(
            [x.get_xlabel() + x.get_ylabel() for x in p.axes[:2]], ["level of B, Clevel of A", "level of B, C"]
        )
        a = p.axes[0].collections[0].get_array()
        np.testing.assert_allclose(a, [[0, 0, 0.5**0.5, 0, 0, 0], [0, 0, 0, 0, 0, 0.5**0.5]], atol=1e-12)  # no phase
        self.assertEqual(plot.schmidt(bell, [A, B]).get_suptitle(), "Schmidt numbers 1")
        a = plot.schmidt(f.ket(1) * g.ket(0) + f.ket(0) * g.ket(1), g).axes[0].collections[0].get_array()
        np.testing.assert_allclose(abs(a), [[0, 0.5**0.5], [0.5**0.5, 0]], atol=1e-12)
        self.assertRaisesRegex(PhysicsError, "mixed", plot.schmidt, A.thermal(1) * B.ket(0), A)
        self.assertRaisesRegex(PhysicsError, "not all", plot.schmidt, A.ket(0), A)
        self.assertRaisesRegex(PhysicsError, "has no", plot.schmidt, A.ket(0) * B.ket(0), C)

    def test_ball_many(self):  # spins.many: with the largest j, q.spin(N / 2)
        from qlay import spins

        th, ph = np.linspace(0, np.pi, 5), np.linspace(0, 6, 7)
        x, w = np.polynomial.legendre.leggauss(20)
        for N in (1, 4, 5):
            S, J = spins.many(N, "S"), q.spin(N / 2)
            for s in (S.coherent(0.7, 1.1), S.ket(0) + 1j * S.ket(N)):
                for how in ("wigner", "husimi"):
                    want = getattr(q.state(s.v[: N + 1, 0], J), how)(J, th, ph)
                    np.testing.assert_allclose(getattr(s, how)(S, th, ph), want, atol=1e-12)
            for how, total in (("wigner", (4 * np.pi / (N + 1)) ** 0.5), ("husimi", 4 * np.pi / (N + 1))):
                p = getattr(S.thermal(0.5), how)(S, np.arccos(x), np.arange(40) * np.pi / 20)  # every j at once
                self.assertAlmostEqual((p @ w).sum() * np.pi / 20, total, 10)
        S, J = spins.many(4, "S"), q.spin(1)
        np.testing.assert_allclose(S.dicke(1, 0).husimi(S, th, ph), 3 / 5 * J.ket(1).husimi(J, th, ph), atol=1e-12)
        self.assertEqual(S.coherent([0, 1]).wigner(S, th, ph).shape, (2, 7, 5))
        want = S.ket(1).wigner(S, *plot.TILES).ravel()
        r = q.run(0 * S.n, [0, 1], start=S.ket(1))
        for f in (plot.sphere(S.ket(1)), plot.wigner(S.ket(1)), plot.wigner(r), r.movie(S)._fig):
            self.assertEqual(len(f.axes), 3)  # two sides of a ball and the colour bar, no x and p
            np.testing.assert_allclose(f.axes[0].collections[0].get_array(), want, atol=1e-12)

    def test_wave(self):
        import qutip as qt

        c, d, A = q.mode("c"), q.mode("d"), q.qubit("A")
        x, y = np.linspace(-10, 10, 401), np.linspace(-4, 4, 41)
        s = c.coherent(1 + 0.5j) + 1j * c.ket(3)
        w = s.wave(c, x)
        S = (qt.coherent(60, 1 + 0.5j) + 1j * qt.basis(60, 3)).unit()
        want = qt.distributions.HarmonicOscillatorWaveFunction(S, extent=[-10, 10], steps=401).data
        np.testing.assert_allclose(w, want, atol=1e-5)
        np.testing.assert_allclose(abs(w) ** 2, s.wigner(c, x, x).sum(0) * 0.05, atol=1e-5)  # x is that of wigner
        self.assertAlmostEqual((x * abs(w) ** 2).sum() * 0.05, s.mean(c.x), 5)
        self.assertAlmostEqual((w.conj() * -1j * np.gradient(w, x)).sum().real * 0.05, s.mean(c.p), 2)
        for t in (A.ket(1) * s, s * d.ket(2)):  # beside other parts, the same one
            np.testing.assert_allclose(t.wave(c, x), w, atol=1e-12)
        far = np.linspace(-46, 46, 2001)  # exp(-x^2 / 2) is 0 where most of it is
        self.assertAlmostEqual((abs(c.ket(900).wave(c, far)) ** 2).sum() * 0.046, 1, 6)
        two = c.coherent(0.7) * d.ket(0) + c.ket(1) * d.ket(2)  # tied
        S = (qt.tensor(qt.coherent(30, 0.7), qt.basis(30, 0)) + qt.tensor(qt.basis(30, 1), qt.basis(30, 2))).unit()
        P = qt.distributions.TwoModeQuadratureCorrelation(S, 0, 0, [[-4, 4]] * 2, 41).data
        np.testing.assert_allclose(abs(two.wave((c, d), (y, y))) ** 2, P, atol=1e-5)
        ww = two.wave((c, d), (x, x[::2]))
        self.assertEqual(ww.shape, (201, 401))
        self.assertAlmostEqual((abs(ww) ** 2).sum() * 0.05 * 0.1, 1, 6)
        np.testing.assert_allclose(two.wave((d, c), (x[::2], x)), ww.T, atol=1e-12)
        a, b = q.modes(2, 3)  # modes that share photons
        np.testing.assert_allclose((a.ket(1) * b.ket(2)).wave(a, x), c.ket(1).wave(c, x), atol=1e-12)
        self.assertEqual(c.coherent([0, 1, 2]).wave(c, x).shape, (3, 401))
        r = q.run(c.n, [0, np.pi / 2], c.coherent(1))
        np.testing.assert_allclose(abs(r.wave(c, x)), abs(c.coherent(-1j).wave(c, x)), atol=1e-3)
        for f, why in (
            (lambda: two.wave(c, x), "c has no wave function here.*ties it"),
            (lambda: c.thermal(0.1).wave(c, x), "mixed"),
            (lambda: A.ket(0).wave(A, x), "is for modes.*A"),
            (lambda: two.wave((c, d), x), "one list of x for each"),
            (lambda: two.wave((c, d), 1), "one list of x for each"),
            (lambda: s.wave(c, [[0, 1]]), "You gave a table"),
            (lambda: s.wave(d, x), "has no d"),
        ):
            self.assertRaisesRegex(PhysicsError, why, f)

    def test_matrix_phase(self):
        from unittest.mock import patch

        import qutip as qt
        from mpl_toolkits.mplot3d import Axes3D

        A = q.qubit("A")
        m = np.array([[1, 0, -2], [0.5j, -3j, 0]])
        with patch.object(Axes3D, "bar3d", autospec=True) as bars:
            f = plot.matrix(m, phase=True)
            qt.matrix_histogram(qt.Qobj(m), bar_style="abs", color_style="phase")
        _, x, y, _, _, _, high = bars.call_args_list[0].args
        theirs = [z for call in bars.call_args_list[1:] for z in np.ravel(call.args[6])]
        np.testing.assert_allclose(high, np.abs(m)[y.astype(int), x.astype(int)])
        np.testing.assert_allclose(np.sort(high), np.sort(theirs)[-4:])
        colors = dict(zip(high, bars.call_args_list[0].kwargs["color"]))
        for size, i in ((1, 4), (2, 3), (0.5, 5), (3, 2)):  # 1 red, -1 blue, i pink, -i green
            np.testing.assert_allclose(colors[size], matplotlib.colors.to_rgb(plot.COLORS[i]), atol=0.02)
        self.assertEqual([t.get_text() for t in f.axes[0].get_yticklabels()], ["0", "1"])
        self.assertEqual(
            plot.matrix(A.ket(0), phase=True).axes[0].get_zlim()[1], 1
        )  # the same in each frame of a movie
        self.assertEqual(plot.matrix(np.zeros((2, 2)), phase=True).axes[1].get_ylabel(), "phase")
        self.assertRaisesRegex(PhysicsError, "4225", plot.matrix, np.eye(65), phase=True)

    def test_sphere_of_numbers(self):
        S = q.spin(2)
        s = S.coherent(0.7, 1.1) + S.ket(4)
        for how in ("wigner", "husimi"):  # the array a state gives draws the picture of the state
            mine, own = plot.sphere(getattr(s, how)(S)), plot.sphere(s, kind=how)
            a, b = (f.axes[0].collections[0] for f in (mine, own))
            np.testing.assert_allclose(a.get_array(), b.get_array(), atol=5e-3)
            self.assertEqual(a.get_cmap().name, b.get_cmap().name)
        few = np.cos(np.linspace(0, np.pi, 41)) * np.ones((3, 1))
        np.testing.assert_allclose(
            plot.sphere(few).axes[0].collections[0].get_array().reshape(120, 60)[7], np.cos(plot.TILES[0]), atol=2e-3
        )
        for bad in (np.zeros((2, 3, 4)), np.zeros((3, 4)) * 1j, np.zeros(5), np.array([S.ket(0)])):
            self.assertRaisesRegex(PhysicsError, "len phi, len theta", plot.sphere, bad)
        self.assertRaisesRegex(PhysicsError, "NaN", plot.sphere, np.full((3, 4), np.nan))

    def test_qubism(self):
        import matplotlib.pyplot as plt
        import qutip as qt

        Q = [q.qubit(n) for n in "ABCDE"]
        rng = np.random.default_rng(1)
        for n in (2, 3, 4, 5):
            v = rng.random(2**n) * np.exp(2j * np.pi * rng.random(2**n))
            v[2] = 2  # the largest, so that the phase in front is already that of QuTiP
            v /= np.linalg.norm(v)
            f = plot.qubism(q.state(v, *Q[:n]))
            mine = np.asarray(f.axes[0].images[0].get_array())
            _, ax = qt.plot_qubism(qt.Qobj(v, dims=[[2] * n, [1] * n]))
            theirs = np.asarray(ax.images[0].get_array())[..., :3]
            size = np.abs(v).reshape([2] * n).transpose(*range(0, n, 2), *range(1, n, 2)).reshape(mine.shape[:2]) / max(
                abs(v)
            )
            wide = theirs.shape[1] // mine.shape[1]  # QuTiP draws an odd number with each square twice
            np.testing.assert_allclose(1 - theirs.min(-1), np.repeat(size, wide, 1), atol=0.02)  # the same places
            phase = np.angle(v).reshape([2] * n).transpose(*range(0, n, 2), *range(1, n, 2)).reshape(size.shape)
            want = 1 - size[..., None] * (1 - plot.PHASE(phase / (2 * np.pi) + 0.5)[..., :3])
            np.testing.assert_allclose(mine, want, atol=0.02)
        plt.close("all")
        A, B, C, c = *Q[:3], q.mode("c")
        f = plot.qubism(A.ket(0) * B.ket(1) * C.ket(0))
        self.assertEqual((f.axes[0].get_xlabel(), f.axes[0].get_ylabel()), ("level of B", "level of A, C"))
        bell = q.cx(A, B) * A.h * (A.ket(0) * B.ket(0))
        for s, why in (
            (A.ket(0), "two qubits"),
            (A.ket(0) * c.ket(0), "qubit, mode"),
            ((bell * C.ket(0)).part(A, C), "mixed"),
        ):
            self.assertRaisesRegex(PhysicsError, why, plot.qubism, s)
        r = q.run(A.x * B.x, [0, 0.5, 1], A.ket(0) * B.ket(0))
        for draw in (plot.qubism, lambda s: plot.matrix(s, phase=True)):
            self.assertIn("<img", r.movie(draw).to_jshtml())

    def test_names_are_on_the_page(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        A, B, c = q.qubit("A"), q.qubit("B"), q.mode("c", dim=12)
        for f in (plot.matrix(A.x * B.z), plot.matrix(c.n * A.z), plot.matrix(A.ket(0) * B.ket(0)), plot.matrix(c.n)):
            FigureCanvasAgg(f).draw()
            for t in (t for a in f.axes for x in (a.xaxis, a.yaxis) for t in [x.label, *x.get_ticklabels()]):
                box = t.get_window_extent()
                self.assertTrue(not t.get_text() or box.x0 >= 0 and box.y0 >= 0 and box.x1 <= f.bbox.x1, t)
        f = plot.bars(A.ket(0))
        self.assertEqual([t for t in f.axes[0].get_xticks() if -0.5 < t < 1.5], [0, 1])  # and no level 0.25

    def test_wrong_things(self):  # said in plain words, and a result is drawn as its last state
        A, B = q.qubit("A"), q.qubit("B")
        r = q.run(A.x * B.x, [0, 0.5], A.ket(0) * B.ket(0))
        self.assertEqual(plot.schmidt(r, A).get_suptitle(), plot.schmidt(r.last, A).get_suptitle())
        for f in (plot.matrix, lambda r: plot.bars(r, A), lambda r: plot.bloch(r, A)):
            self.assertEqual(type(f(r)).__name__, "Figure")
        two = q.run(q.sweep([1, 2], "a") * A.x + q.sweep([1, 2, 3], "b") * A.z, [0, 1], A.ket(0))
        for f, why in (
            (lambda: plot.sphere([A.ket(0), A.ket(1)]), "one state.*list"),
            (lambda: plot.wigner(A.x), "one state"),
            (lambda: plot.bars(two), "6 runs: pick one"),
            (lambda: plot.bars(A.ket(0), "A"), "takes a part.*'A'"),
            (lambda: A.ket(0).wigner("A"), "takes a part"),
            (lambda: A.ket(0).part("A"), "takes a part"),
            (lambda: r.movie(A, "bars"), "You gave 'bars'"),
            (lambda: r.movie("bars"), "takes a part"),
            (lambda: r.movie(draw=lambda s: s.mean(A.n)), "Yours made 0.0"),
        ):
            self.assertRaisesRegex(PhysicsError, why, f)

    def test_bloch_path(self):
        A = q.qubit("A")
        r = q.run(0.5 * A.x, [0, 1, 2], start=A.ket(0))
        s = r.states
        names = lambda f: [t.get_text() for t in f.axes[0].texts]
        for f in (plot.bloch(s, path=True), plot.bloch(r, path=True)):
            np.testing.assert_allclose(f.axes[0].lines[0].get_data_3d()[2], np.cos([0, 1, 2]), atol=1e-4)
            self.assertEqual(names(f), [""])
        self.assertRaisesRegex(PhysicsError, "two states or more", plot.bloch, s[0], path=True)
        f = plot.bloch(s)  # separate arrows
        self.assertEqual((len(f.axes[0].lines), names(f)), (0, ["0", "1", "2"]))
        B = q.qubit("B")  # of any qubit, also one with no arrow at all
        f = plot.bloch({"up": A.ket(0), "mixed": q.state(np.eye(2) / 2, B)})
        self.assertEqual(names(f), ["up", "mixed"])
        np.testing.assert_allclose(f.axes[0].texts[0].get_position_3d(), [0, 0, 1.25])
        self.assertRaisesRegex(PhysicsError, "at least one", plot.bloch, [])
        self.assertRaisesRegex(PhysicsError, "pick one", plot.bloch, [A.ket(0), A.rx([0, 1]) * A.ket(0)])

    def test_movie(self):
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        A, B, S = q.qubit("A"), q.qubit("B"), q.spin(1, "S")
        r = q.run(0.5 * A.x + 0.3 * A.x * B.x + S.jx, [0, 0.7, 1.4], start=A.ket(0) * B.ket(0) * S.ket(0))
        seen = []

        def mine(s):
            seen.append(plot.matrix(s.part(A)))
            return seen[-1]

        for a in ((S,), (S, plot.husimi), (A, plot.bars), (A, plot.bloch), (A, plot.schmidt), (plot.matrix,), (mine,)):
            m = r.movie(*a)
            pages = []
            for i in range(3):
                m._func(i)
                page = FigureCanvasAgg(m._fig)
                page.draw()
                pages.append(np.array(page.buffer_rgba()))
            self.assertEqual(pages[0].shape, pages[2].shape)
            self.assertGreater(np.abs(pages[0].astype(int) - pages[2]).max(), 50)  # it moves
        for how in ("wigner", "husimi"):
            m = r.movie(S, getattr(plot, how))
            m._func(2)  # and shows the right numbers
            for ax in m._fig.axes[:2]:
                np.testing.assert_allclose(ax.collections[0].get_array(), getattr(r.last, how)(S, *plot.TILES).ravel())
        c = q.mode("c")
        m = q.run(c.n, [0, 1, 2], start=c.coherent(1)).movie()
        m._func(1)
        np.testing.assert_allclose(
            m._fig.axes[0].collections[0].get_array().ravel(), c.coherent(np.exp(-1j)).wigner().ravel(), atol=1e-3
        )
        top = max(abs((s.part(A)).rho).max() for s in r.states)
        self.assertAlmostEqual(seen[-1].axes[0].collections[0].get_clim()[1], top)  # one scale for all of it
        self.assertEqual(plt.get_fignums(), [])
        self.assertIn("<img", r.movie(A).to_jshtml())
        self.assertRaisesRegex(PhysicsError, "as in r.movie", r.movie)

    def test_which_part(self):
        with self.assertRaises(PhysicsError):
            plot.bars(S([1, 0, 0, 0], QUBIT, Q2))


if __name__ == "__main__":
    unittest.main()
