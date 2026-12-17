"""qlay.bath against QuTiP, exact answers, and itself."""

import contextlib
import io
import pickle
import re
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import qutip as qt
from qutip.core import environment as qe
from qutip.solver.heom import HEOMSolver
from qutip.solver.nonmarkov.transfertensor import ttmsolve
from qutip.solver.ulmesolve import UL_transform
from scipy.integrate import quad
from scipy.linalg import expm

import qlay as q
from qlay import bath, channel, floquet

PAGE = Path(__file__).parent.parent / "docs" / "guide" / "bath.md"
OPT = dict(store_states=True, nsteps=10**6, atol=1e-10, rtol=1e-8, progress_bar="")
A, B, f, g = q.qubit("A"), q.qubit("B"), q.fermion("f"), q.fermion("g")
sz, sx, sm, up = qt.sigmaz(), qt.sigmax(), qt.destroy(2), qt.ket2dm(qt.basis(2, 1))
H, QH = 0.5 * A.z + 0.3 * A.x, 0.5 * sz + 0.3 * sx
DRIVE, QDRIVE = H + 0.4 * q.cos(2 * q.t) * A.x, qt.QobjEvo([QH, [0.4 * sx, lambda t: np.cos(2 * t)]])
PSI, TS = A.ket(1), np.linspace(0, 10, 21)
STARTS = [A.ket(0), A.ket(1), A.rx(np.pi / 2) * A.ket(0), A.ry(np.pi / 2) * A.ket(0)]
WARM = bath.drude(0.1, 1, T=0.5)
WEAK, QWEAK = bath.drude(0.05, 3, T=0.5), qe.DrudeLorentzEnvironment(0.5, 0.05, 3.0, Nk=200)


class Case(unittest.TestCase):
    def near(self, a, b, tol=1e-4):
        a, b = np.asarray(a), np.asarray(b)
        self.assertEqual(a.shape, b.shape)
        self.assertLess(np.max(np.abs(a - b)), tol)

    def same(self, r, s, tol=1e-4):
        self.near(
            [x.rho for x in r.states],
            [getattr(x, "rho", None) if hasattr(x, "rho") else x.full() for x in s.states],
            tol,
        )


class Spectra(Case):
    def test_qutip(self):
        w, t = np.array([0.1, 0.5, 1, 2]), np.array([0.3, 1, 3, 10])
        for e, o, tol in (
            (bath.drude(0.1, 1.2, 0.5), qe.DrudeLorentzEnvironment(0.5, 0.1, 1.2, Nk=400), 1e-9),
            (bath.under(0.1, 1.1, 0.3, 0.5), qe.UnderDampedEnvironment(0.5, 1.1 * 0.2**0.5, 0.3, 1.1), 1e-4),
            (bath.ohmic(0.1, 1.3, 1.5, 0.5), qe.OhmicEnvironment(0.5, 0.1, 1.3, 1.5), 1e-9),
            (bath.ohmic(0.1, 1.3), qe.OhmicEnvironment(0, 0.1, 1.3, 1), 1e-9),
        ):
            with self.subTest(str(e)):
                self.near(e.density(w), o.spectral_density(w), 1e-12)
                self.near(e.spectrum(w), o.power_spectrum(w), 1e-12)
                self.near(e.spectrum(-w), o.power_spectrum(-w), 1e-12)
                self.near(e.corr(t), o.correlation_function(t), tol)
                self.near(e.corr(-t), e.corr(t).conj(), 1e-12)
        e, o = bath.lorentz(0.5, 0.3, 1.1, 0.2, mu=-0.1), qe.LorentzianEnvironment(0.2, -0.1, 0.5, 1.1, 0.3, Nk=400)
        self.near(e.density(w), o.spectral_density(w), 1e-12)
        self.near(e.spectrum(w), [o.power_spectrum_plus(w), o.power_spectrum_minus(w)], 1e-12)
        self.near(e.corr(t), [o.correlation_function_plus(t), o.correlation_function_minus(t)], 1e-9)

    def test_heating_and_cooling_match_the_temperature(self):
        w = np.array([0.2, 1, 4])
        x = np.linspace(0, 9, 200)
        for T in (0.3, 2.0):
            many = [bath.ohmic(0.1, 2, s, T) for s in (0.5, 1, 3)] + [bath.drude(0.1, 2, T), bath.under(0.1, 1, 0.2, T)]
            for e in many + [bath.custom(x, x * np.exp(-x), T=T)]:
                self.near(e.spectrum(-w), e.spectrum(w) * np.exp(-w / T), 1e-12)
        for e in (bath.ohmic(0.1, 2), bath.drude(0.1, 2, 0), bath.under(0.1, 1, 0.2, 0)):
            self.near(e.spectrum(-w), 0 * w, 1e-15)
            self.near(e.spectrum(w), 2 * e.density(w), 1e-15)
        e = bath.drude(0.1, 2, 0.3)
        self.near(e.spectrum(0.0), 2 * 0.3 * 2 * 0.1 / 2, 1e-9)  # 2 T J'(0)

    def test_fits(self):
        t, w = np.linspace(0.2, 20, 50), np.linspace(-6, 6, 101)
        for e in (
            bath.ohmic(0.1, 1),
            bath.ohmic(0.1, 1, 0.5, 0.3),
            bath.ohmic(0.1, 1, 3),
            bath.drude(0.1, 1, 0),
            bath.drude(0.1, 1, 0.05),
            bath.under(0.1, 1, 0.005, 0),
            bath.under(0.1, 1, 2, 0.5),
            bath.under(0.1, 1, 5, 0.5),
            bath.lorentz(0.5, 0.3, 1, 0, mu=0.1),
            bath.lorentz(0.5, 0, 10, 0.025),
        ):
            m = e.fit(16)
            with self.subTest(str(m)):
                self.assertLess(m._modes.worst, 5e-3)
                top = np.max(e.spectrum(w[w != 0]))
                self.near(m.spectrum(w[w != 0]) / top, e.spectrum(w[w != 0]) / top, 1e-2)
                self.near(m.corr(t), e.corr(t), 2e-2 * np.max(abs(e.corr(t[0]))))

    def test_custom(self):
        t, w, u, o = np.array([0.3, 1, 5, 20]), np.array([-2, -0.3, 0.4, 2]), WARM, bath.ohmic(0.1, 1, T=0.4)
        x, s = np.linspace(0, 30, 300), np.linspace(-12, 12, 1201)
        y, l = np.linspace(0, 12, 400), bath.lorentz(0.5, 0.3, 1, 0.2, mu=-0.1)
        e = bath.under(0.1, 1.1, 0.3, 0.5)
        for c, e, tol in (
            (bath.custom(t=x, corr=e.corr(x)), e, 1e-5),
            (bath.custom(y, o.density(y), T=0.4), o, 1e-5),
            (bath.custom(s, spectrum=o.spectrum(s)), o, 1e-5),
            (bath.custom(s, l.density(s), T=0.2, mu=-0.1), l, 5e-3),
            (bath.exps(*u.fit(8).terms), u, 1e-4),
            (bath.exps(*l.fit(8).terms), l, 1e-3),
        ):
            with self.subTest(str(c)):
                self.near(c.corr(t), e.corr(t), tol)
                self.near(c.spectrum(w), e.spectrum(w), tol * 10)
                self.near(c.density(abs(w)), e.density(abs(w)), tol * 10)
        near, one = np.linspace(-6, 6, 50), lambda s: 0.1 * np.exp(-(1 + 2j) * s)  # noqa: E731
        for c, want, n in (
            (one, lambda w: 0.2 / (1 + (w - 2) ** 2), 2),
            (
                lambda s: 0.1 * np.exp(-s) + 0.05 * np.exp(-0.3 * s),
                lambda w: 0.2 / (1 + w * w) + 0.03 / (0.09 + w * w),
                2,
            ),
            (lambda s: 0.1 * (1 + s) * np.exp(-s), lambda w: 0.4 / (1 + w * w) ** 2, 2),  # two decays that are one
        ):
            for m in (21, 51, 101, 201, 401, 1501):
                s = np.linspace(0, 10, m)
                e = bath.custom(t=s, corr=c(s))
                self.near(e.spectrum(near), want(near), 1e-4)
                self.near(e.fit(n).spectrum(near), want(near), 1e-4)
                self.assertLess(abs(e.terms[0]).max(), 10)
        s = np.sort(np.r_[0, 10, np.random.default_rng(1).uniform(0, 10, 80)])
        self.near(bath.custom(t=s, corr=one(s)).spectrum(near), 0.2 / (1 + (near - 2) ** 2), 2e-3)
        e = bath.exps([0.1, 0.2j], [1, 2 + 1j])
        self.near(e.corr(t), 0.1 * np.exp(-t) + 0.2j * np.exp(-(2 + 1j) * t), 1e-12)

    def test_units(self):
        n = 2 * np.pi  # 1 GHz, in turns of 1 rad per ns
        a = bath.drude(0.05 * q.GHz, 1 * q.GHz, 20 * q.mK)
        b = bath.drude(0.05 * n, n, 20e-3 * 1.380649e-23 / 1.054571817e-34 * 1e-9)
        self.near(a.spectrum(3 * q.GHz) / q.GHz * n, b.spectrum(3 * n), 1e-9)
        self.near(a.corr(0.2 * q.ns) / q.GHz**2 * n * n, b.corr(0.2), 1e-9)
        t = np.linspace(0, 2, 5)
        for m in bath.HOW:
            r = bath.run(0.5 * q.GHz * A.z, t * q.ns, PSI, a.on(A.x), method=m)
            s = bath.run(0.5 * n * A.z, t, PSI, b.on(A.x), method=m)
            self.same(r, s, 1e-4 if m == "heom" else 1e-6)
        c, d = a.on(A.x), b.on(A.x)
        x = bath.current(bath.run(0.5 * q.GHz * A.z, t * q.ns, PSI, c), c)
        self.near(x / q.GHz**2 * n * n, bath.current(bath.run(0.5 * n * A.z, t, PSI, d), d), 4e-3)


def fade(e, t):
    """ln of how far A.z * B dephases a qubit by time t, exactly."""
    s = lambda w: (e.spectrum(w) + e.spectrum(-w)) * (1 - np.cos(w * t)) / w**2  # noqa: E731
    return sum(quad(s, a, b, limit=2000)[0] for a, b in ((1e-9, 1), (1, 10), (10, 200))) * 2 / np.pi


class Memory(Case):
    def test_dephasing_is_exact(self):
        t = np.linspace(0, 6, 7)
        for e, tol in (
            (WARM, 1e-4),
            (bath.drude(0.1, 1, 0), 1e-3),
            (bath.under(0.1, 1, 0.5, 0.2), 1e-4),
            (bath.ohmic(0.1, 1), 1e-4),
            (bath.ohmic(0.1, 2, 3, 1), 1e-3),
        ):
            with self.subTest(str(e)):
                c = e.on(A.z)
                r = bath.run(0.5 * A.z, t, A.h * A.ket(0), c, tol=tol)
                self.near(abs(r.mean(A.a)), [0.5 * np.exp(-fade(e, s)) if s else 0.5 for s in t], tol)
                self.assertLessEqual(np.max(r.err), tol)
                self.near(bath.current(r, c)[1:], -2 * e.corr(t[1:]).imag, 2e-3)  # the energy the bath gains, exactly
        e = bath.ohmic(0.1, 1)
        self.near(fade(e, 3.0), 0.2 / np.pi * np.log(10), 1e-6)

    def test_qutip(self):
        e = qe.DrudeLorentzEnvironment(0.5, 0.2, 1.0).approximate("pade", Nk=4)
        s = HEOMSolver(QH, (e, sx), 7, options=OPT).run(up, TS)
        self.same(bath.run(H, TS, PSI, bath.drude(0.2, 1, 0.5).on(A.x)), s)
        e = qe.UnderDampedEnvironment(0.5, 1.1 * 0.2**0.5, 0.4, 1.1).approximate("matsubara", Nk=4)
        s = HEOMSolver(QH, (e, sx), 6, options=OPT).run(up, TS)
        self.same(bath.run(H, TS, PSI, bath.under(0.1, 1.1, 0.4, 0.5).on(A.x)), s)

    def test_measured_memory(self):
        s = np.linspace(0, 10, 101)
        for c, v in (([0.1], [1 + 2j]), ([0.1, 0.05], [1, 0.3])):
            e = bath.custom(t=s, corr=np.exp(-np.outer(s, v)) @ c).on(A.x)
            self.same(bath.run(H, TS, PSI, e), bath.run(H, TS, PSI, bath.exps(c, v).on(A.x)))

    def test_what_a_fit_misses_is_told(self):
        w = np.linspace(-20, 20, 4000)
        for k, cut, T, ham, o, s, t in (
            (0.1, 10, 0.5, H, A.x, PSI, 10),
            (0.25, 0.05, 0.105, 0.25 * A.z + 0.5 * A.x, A.z, A.ket(0), 5),
            (0.01, 3, 0.5, H, A.x, PSI, 100),
        ):
            e, ts = bath.drude(k, cut, T), np.linspace(0, t, 11)
            whole = bath.run(ham, ts, s, e.on(o), tol=1e-5)
            for n in (3, 4):
                m = e.fit(n)
                self.assertGreater(m._modes.worst, 0.99 * max(abs(m.spectrum(w) - e.spectrum(w))) / max(e.spectrum(w)))
                with self.assertWarnsRegex(UserWarning, "may be off by.*Use more"):
                    r = bath.run(ham, ts, s, m.on(o))
                off = max(np.abs(np.linalg.eigvalsh(a.rho - b.rho)).sum() / 2 for a, b in zip(r.states, whole.states))
                self.assertTrue(off < np.max(r.err) < 60 * off, (off, r.err))

    def test_points_that_stop_early(
        self,
    ):  # J is 4% of its peak at the end: the runs let it fade, and need no step there
        w, e = np.linspace(0, 30, 300), bath.ohmic(0.1, 5, T=0.5).on(A.x)
        c = bath.custom(w, 0.1 * w * np.exp(-w / 5), T=0.5).on(A.x)
        for m in bath.HOW:
            for ham in (H, DRIVE):
                self.same(bath.run(ham, TS, PSI, c, method=m), bath.run(ham, TS, PSI, e, method=m), 2e-4)

    def test_seven_places(self):  # light harvesting: one exponential for each bath is enough, and it finds that out
        S = q.qudit(4)
        p = [q.op(np.diag(np.eye(4)[i]), S) for i in range(4)]
        ham = q.op(np.diag([37.7, 60.3, 0, 20.7]) + 16.5 * (np.eye(4, k=1) + np.eye(4, k=-1)), S)
        e = bath.drude(6.6, 6.0, T=39.3)
        r = bath.run(ham, [0, 0.1, 0.5], S.ket(0), [e.on(x) for x in p], tol=1e-2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = bath.run(ham, [0, 0.1, 0.5], S.ket(0), [e.fit(1).on(x) for x in p], tol=1e-3)
        self.same(r, s, 1e-2)
        self.assertLess(np.max(r.err), 1e-2)

    def test_goes_on_from_runs_that_needed_less(self):
        """At rest the bath is not felt, so one exponential does. What comes next needs more, and its past with them."""
        h, e, push = 1.5 * A.n, bath.drude(0.5, 0.3, 0.2).on(A.n), 25 * np.pi * A.y
        whole = bath.run(h + push * (q.step(5) - q.step(5.01)), [0, 5.01, 7, 9, 13], A.ket(0), e, tol=1e-5).states[1:]
        r = bath.run(h + push, [0, 0.01], bath.run(h, [0, 5], A.ket(0), e), e)
        r = bath.run(h, [0, 1.99, 3.99, 7.99], r, e)
        off = max(np.abs(np.linalg.eigvalsh(a.rho - b.rho)).sum() / 2 for a, b in zip(r.states, whole))
        self.assertTrue(off < 1e-4 and off < 1.2 * np.max(r.err), (off, r.err))
        e, r = bath.drude(0.2, 1, 0.5).on(A.x), PSI  # and in many short pieces
        for _ in range(20):
            r = bath.run(H, [0, 0.25, 0.5], r, e)
        self.near(r.last.rho, bath.run(H, 10, PSI, e).last.rho, 1e-4)
        c = q.mode()  # levels are added on the way
        h, e = c.n + 0.5 * c.x, bath.drude(0.1, 1, T=1).on(c.x)
        r = bath.run(h, [0, 1], bath.run(h, [0, 0.5, 1], c.ket(0), e), e)
        self.near(r.last.mean(c.n), bath.run(h, [0, 2], c.ket(0), e).last.mean(c.n), 1e-5)

    def test_parts_of_the_memory(self):
        def both(ham, Qh, start, qstart, cs, qs, depth, name):
            """The parts at every time, ours next to QuTiP's."""
            s = HEOMSolver(Qh, qs, depth, options=OPT | dict(store_ados=True, atol=1e-11, rtol=1e-9))
            z = s.run(qstart, t)
            r = bath.run(ham, t, start, cs, depth=depth, tol=1e-7, check=False, keep=True)
            theirs = [name(x) for x in s.ados.exponents]
            place = [next(k for k, (n, w) in enumerate(theirs) if n == m and abs(w - v) < 1e-6) for m, v in names(r)]
            self.assertGreater(len(r.memory), 20)
            self.near(r.memory[(0,) * len(place)], [x.rho for x in r.states], 1e-12)
            for n, x in r.memory.items():
                y = np.array([a.extract(tuple(np.array(n)[np.argsort(place)])).full() for a in z.ado_states])
                # two fermions in the bath change sign with their order
                self.assertLess(min(abs(x - y).max(), abs(x + y).max() if cs[0].env._fermi else 1), 1e-6, n)
            return r

        t, one = np.linspace(0, 6, 7), lambda r, k: tuple(int(j == k) for j in range(len(r.terms)))
        names = lambda r: [(i, v) for i, _, v in r.terms]  # noqa: E731
        es = bath.exps(*bath.under(0.1, 1.1, 0.3, 0.5).fit(4).terms), bath.exps(*WARM.fit(3).terms)
        qs = []
        for i, (e, o) in enumerate(zip(es, (sx, sz))):
            v, c, d, *_ = e._modes
            qs.append((qe.ExponentialBosonicEnvironment((c + d) / 2, v, (c - d) / 2j, v, tag=i), o))
        cs = es[0].on(A.x), es[1].on(A.z)
        r = both(H, QH, PSI, up, cs, qs, 3, lambda x: (x.tag, x.vk))
        for i, c in enumerate(cs):  # the first parts hold the heat that flows
            X, C0 = c.op.matrix(), c.env.corr(0.0)
            I = sum(v * np.trace(X @ r.memory[one(r, k)], 0, 1, 2) for k, (b, _, v) in enumerate(r.terms) if b == i)
            self.near(I - 2 * C0.imag * np.trace(X @ X @ r.memory[one(r, -1)], 0, 1, 2), bath.current(r, c), 1e-12)
        s = np.linspace(0, 4, 161)
        r = bath.run(H, s, PSI, cs[0], keep=True)  # and what is in H, in the link and in the bath stays the same in all
        link = sum(np.trace(A.x.matrix() @ r.memory[one(r, k)], 0, 1, 2) for k in range(len(r.terms)))
        self.near(np.gradient(r.mean(H) + link.real, s)[2:-2], -bath.current(r, cs[0])[2:-2], 2e-3)

        e = qe.LorentzianEnvironment(0.2, -0.1, 0.5, 1.1, 0.3).approx_by_pade(Nk=2)
        rows = lambda s: np.array(
            [(x.coefficient, x.exponent) for x in e.exponents if x.type.name == s]
        ).T  # noqa: E731
        c = bath.exps(*rows("+"), hole=rows("-")).on(f.a)
        names = lambda r: [("-" if str(o) == str(f.a) else "+", v) for _, o, v in r.terms]  # noqa: E731
        dot = 0.2 * sm.dag() * sm
        r = both(0.2 * f.n, dot, f.ket(0), qt.ket2dm(qt.basis(2, 0)), [c], [(e, sm)], 2, lambda x: (x.type.name, x.vk))
        a, I = f.a.matrix(), 0
        for k, (_, o, _) in enumerate(r.terms):
            I = I + (1j if str(o) == str(f.a) else -1j) * np.trace(o.dag.matrix() @ r.memory[one(r, k)], 0, 1, 2)
        self.near(I, bath.current(r, c), 1e-12)

    def test_drive_and_noise(self):
        e = qe.DrudeLorentzEnvironment(0.5, 0.1, 1.0).approximate("pade", Nk=3)
        L = qt.liouvillian(QDRIVE, [0.1**0.5 * sm])
        s = HEOMSolver(L, (e, sx), 5, options=OPT).run(up, TS)
        self.same(bath.run(DRIVE, TS, PSI, WARM.on(A.x), A.loss(0.1)), s)

    def test_pulse_from_points(self):
        x, e = np.linspace(0, 10, 101), WEAK.on(A.x)
        for m in bath.HOW:
            r = bath.run(H + q.data(x, np.sin(x)) * A.x, TS, PSI, e, method=m)
            self.same(r, bath.run(H + q.sin(q.t) * A.x, TS, PSI, e, method=m), 1e-3)

    def test_one_level_and_a_lead(self):
        for e, l in (
            (bath.lorentz(0.5, 0.2, 1, 0.2, mu=0.1), qe.LorentzianEnvironment(0.2, 0.1, 0.5, 1.0, 0.2)),
            (bath.lorentz(0.5, -0.3, 2, 0.5), qe.LorentzianEnvironment(0.5, 0, 0.5, 2.0, -0.3)),
        ):
            s = HEOMSolver(0.3 * sm.dag() * sm, (l.approx_by_pade(Nk=7), sm), 2, options=OPT)
            for n in (0, 1):
                r = bath.run(0.3 * f.n, TS, f.ket(n), e.on(f.a))
                self.same(r, s.run(qt.ket2dm(qt.basis(2, n)), TS), 1e-4)

    def test_two_fermions(self):
        l, r_ = bath.lorentz(0.5, 0.2, 1, 0.3, mu=0.4).on(f.a), bath.lorentz(0.4, 0, 1, 0.3, mu=-0.3).on(g.a)
        ham = 0.3 * f.n + 0.1 * g.n + 0.5 * f.n * g.n + 0.2 * (f.a.dag * g.a + g.a.dag * f.a)
        c, d = qt.fcreate(2, 0).dag(), qt.fcreate(2, 1).dag()
        Qh = 0.3 * c.dag() * c + 0.1 * d.dag() * d + 0.5 * c.dag() * c * d.dag() * d + 0.2 * (c.dag() * d + d.dag() * c)
        ls = [
            (qe.LorentzianEnvironment(0.3, m, k, 1.0, w).approx_by_pade(Nk=2), o)
            for m, k, w, o in ((0.4, 0.5, 0.2, c), (-0.3, 0.4, 0.0, d))
        ]
        v, loss = qt.tensor(qt.basis(2, 1), qt.basis(2, 0)), 0.2
        s = HEOMSolver(Qh, ls, 3, options=OPT).run(v * v.dag(), TS)
        self.same(bath.run(ham, TS, f.ket(1) * g.ket(0), [l, r_], tol=1e-3), s, 2e-3)
        r = bath.run(ham, TS, f.ket(1) * g.ket(0), [l, r_], f.loss(loss), tol=1e-3)
        swapped = bath.run(ham, TS, g.ket(0) * f.ket(1), [r_, l], f.loss(loss), tol=1e-3)
        for o in (f.n, g.n, f.n * g.n):
            self.near(swapped.mean(o), r.mean(o), 1e-3)
        t = np.linspace(0, 4, 161)
        r = bath.run(ham, t, f.ket(1) * g.ket(0), [l, r_], f.loss(loss), tol=1e-3)
        out = bath.current(r, l) + bath.current(r, r_) + loss * r.mean(f.n)
        self.near(np.gradient(r.mean(f.n + g.n), t)[2:-2], -out[2:-2], 2e-3)  # no particle gets lost

    def test_a_dot_between_leads(self):  # Landauer's formula, exact for one level
        w = np.linspace(-60, 60, 240001)
        G = 0.3 * 4 / ((w - 0.1) ** 2 + 4)  # one lead's density, and below what it does to the level
        own = 2 * 0.3 / (w - 0.1 + 2j) / 2
        total = lambda y: np.sum(y) * (w[1] - w[0]) / (2 * np.pi)  # noqa: E731
        full = lambda mu: 1 / (1 + np.exp(np.clip((w - mu) / 0.3, -700, 700)))  # noqa: E731
        a, b = (bath.lorentz(0.3, 0.1, 2, 0.3, mu=m).on(f.a) for m in (0.5, -0.5))
        s = bath.steady(0.2 * f.n, [a, b])
        want = total(G * G / abs(w - 0.2 - 2 * own) ** 2 * (full(0.5) - full(-0.5)))
        self.near([bath.current(s, b), bath.current(s, a)], [want, -want])
        # QuTiP is 0.02 off here: for noise that takes a fermion it leaves out a sign in the matrices with an odd number
        s = bath.steady(0.2 * f.n, a, f.loss(0.2))
        self.near(s.mean(f.n), total(G / abs(w - 0.2 - own + 0.1j) ** 2 * full(0.5)))
        s = bath.steady(0.2 * f.n, bath.lorentz(0.3, 0.1, 2, 0, mu=0.5).on(f.a), tol=1e-3)
        self.near(s.mean(f.n), total(G / abs(w - 0.2 - own) ** 2 * (w < 0.5)), 1e-3)

    def test_depth(self):
        e = WARM.on(A.x)
        whole = bath.run(H, TS, PSI, e)
        for d in (0, 2):
            with self.assertWarnsRegex(UserWarning, f"At depth {d} the answer"):
                r = bath.run(H, TS, PSI, e, depth=d)
            off = abs(np.array([a.rho - b.rho for a, b in zip(r.states, whole.states)])).max()
            self.assertGreater(2 * np.max(r.err) + 1e-2, off)
        r = pickle.loads(pickle.dumps(bath.run(H, TS, PSI, e, keep=True)))
        self.same(r, whole, 1e-12)
        with self.assertRaisesRegex(q.PhysicsError, "saved"):
            bath.current(r, e)

    def test_slow_runs_say_so_first(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            bath.run(H, TS, PSI, WARM.on(A.x))
            self.assertEqual(len(w), 0)
            with mock.patch.object(bath, "SLOW", 0):
                bath.run(H, TS, PSI, WARM.on(A.x))
        self.assertEqual([x.filename for x in w], [__file__])
        self.assertRegex(str(w[0].message), 'take about 0 minutes or more.*method="lindblad" is quick')
        with mock.patch.object(bath, "SLOW", 0), self.assertWarnsRegex(UserWarning, "more. A larger tol"):
            bath.run(0 * A.z, 1, PSI, noise=A.dephase(q.sin(4 * q.t)))

    def test_goes_on(self):
        e = WARM.on(A.x)
        a = bath.run(H, 4, PSI, e)
        b, whole = bath.run(H, 4, a, e), bath.run(H, 8, PSI, e)
        self.near(b.last.rho, whole.last.rho)
        again = bath.drude(0.1, 1, T=0.5).on(A.x)  # the same numbers, as after a cell is run again
        self.near(bath.run(H, 4, a, again).last.rho, b.last.rho, 1e-12)
        self.near(bath.current(a, again), bath.current(a, e), 1e-15)
        self.assertGreater(abs(bath.run(H, 4, a.last, e).last.rho - whole.last.rho).max(), 1e-2)  # it forgot
        a = bath.run(DRIVE, 4, PSI, e)
        self.near(bath.run(DRIVE, [4, 8], a, e).last.rho, bath.run(DRIVE, 8, PSI, e).last.rho)
        fade_ = q.exp(-q.t)  # which bath matters most turns round on the way
        e = [bath.drude(0.2, 1, T=1).on(fade_ * A.x), bath.drude(0.1, 2, T=0.5).on((1 - fade_) * A.x)]
        a = bath.run(H, [0, 2], PSI, e, keep=True)
        b = bath.run(H, [2, 4, 8], a, e, keep=True)
        self.near(b.last.rho, bath.run(H, 8, PSI, e).last.rho)
        for n in b.memory.keys() & a.memory.keys():
            self.near(b.memory[n][0], a.memory[n][-1], 1e-12)

    def test_lists_and_order(self):
        e, k = WARM.on(A.x), [0.1, 0.5]
        for m in bath.HOW:
            r = bath.run(k * A.z + 0.2 * A.x, TS, PSI, e, method=m)
            for i, x in enumerate(k):
                self.near(r.mean(A.z)[i], bath.run(x * A.z + 0.2 * A.x, TS, PSI, e, method=m).mean(A.z), 1e-6)
        r = bath.run(H, TS, A.rx([0, 1.0]) * A.ket(0), e)
        self.near(r.mean(A.z)[1], bath.run(H, TS, A.rx(1.0) * A.ket(0), e).mean(A.z), 1e-6)
        self.assertEqual(bath.current(r, e).shape, (2, len(TS)))
        two = H + 0.2 * B.n + 0.1 * A.x * B.x
        for m in bath.HOW:
            r = bath.run(two, TS, A.ket(1) * B.ket(0), WEAK.on(A.x), B.loss(0.1), method=m)
            s = bath.run(0.2 * B.n + two - 0.2 * B.n, TS, B.ket(0) * A.ket(1), WEAK.on(A.x), B.loss(0.1), method=m)
            for o in (A.z, B.n, A.x * B.x):
                self.near(r.mean(o), s.mean(o), 1e-6)

    def test_modes(self):
        c, t = q.mode(), np.linspace(0, 4, 5)
        for m in bath.HOW:
            a = bath.run(c.n, t, c.ket(1), bath.drude(0.005, 2, 1).on(c.x), method=m, tol=1e-3)
            d = q.mode(dim=14)
            b = bath.run(d.n, t, d.ket(1), bath.drude(0.005, 2, 1).on(d.x), method=m, tol=1e-3)
            self.near(a.mean(c.n), b.mean(d.n), 2e-3)
        self.assertGreater(a.mean(c.n)[0], 0.999)

    def test_mixed_start(self):
        mix = q.state(0.3 * A.ket(0).rho + 0.7 * A.ket(1).rho, A)
        for m, ham in zip(bath.HOW, (DRIVE, DRIVE, H)):
            r, a, b = (bath.run(ham, TS, s, WEAK.on(A.x), method=m).mean(A.z) for s in (mix, A.ket(0), A.ket(1)))
            self.near(r, 0.3 * a + 0.7 * b, 1e-3)


class Weak(Case):
    def test_redfield(self):
        w, u = np.linalg.eigh(H.matrix())  # QuTiP leaves out the shift of the levels, so it goes in by hand
        x, c = u.conj().T @ A.x.matrix() @ u, WEAK.fit(9).terms
        shift = np.imag((c[0] / (c[1] - 1j * (w - w[:, None])[..., None])).sum(-1))
        lam, X = u @ (x * 1j * shift) @ u.conj().T, A.x.matrix()

        def rest(rho):
            d = lam @ rho - rho @ lam.conj().T
            return -(X @ d - d @ X)

        R, _ = qt.bloch_redfield_tensor(QH, [(sx, QWEAK)], sec_cutoff=-1, fock_basis=True), None
        e = np.eye(4).reshape(4, 2, 2)  # columns on top of each other, as QuTiP has them
        R = R + qt.Qobj(np.array([rest(m.T).T.ravel() for m in e]).T, dims=R.dims)
        s, rows = qt.mesolve(R, up, TS, options=OPT), np.ix_([0, 2, 1, 3], [0, 2, 1, 3])  # ours lies row by row
        self.near(bath.table(H, WEAK.on(A.x)), R.full()[rows], 2e-4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.same(bath.run(H, TS, PSI, WEAK.on(A.x), method="redfield"), s, 2e-4)

    def test_lindblad(self):
        s = qt.ulmesolve(QH, up, TS, [(sx, QWEAK)], options=OPT | {"ULME_creation": "eigen"})
        self.same(bath.run(H, TS, PSI, WEAK.on(A.x), method="lindblad"), s, 2e-4)

    def test_jumps_and_table(self):
        e = WEAK.on(A.x)
        none = bath.drude(0, 1, 1).on(A.x)
        self.near(bath.table(H + 0.2 * A.y, none), channel.liouvillian(H + 0.2 * A.y), 1e-12)
        o, c = UL_transform(QH, [(sx, QWEAK)], options={"ULME_creation": "eigen"})
        [L], s = bath.jumps(H, e), qt.Qobj((H + bath.shift(H, e)).matrix())
        self.near(qt.liouvillian(s, [qt.Qobj(L.matrix())]).full(), qt.liouvillian(o, c)(0).full(), 1e-4)
        lead, u = bath.lorentz(0.1, 0.1, 2, 0.3, mu=0.2), bath.drude(0.01 * q.GHz, 2 * q.GHz, 20 * q.mK).on(A.x)
        dot = 0.3 * f.n + 0.2 * g.n + 0.1 * (f.a.dag * g.a + g.a.dag * f.a)
        for ham, e, start, t in (
            (H, e, PSI, 10),
            (H + 0.2 * B.n + 0.1 * A.x * B.x, [e, WEAK.on(B.x + A.z)], PSI * B.ket(0), 10),
            (dot, [lead.on(f.a), lead.on(g.a)], f.ket(1) * g.ket(0), 10),
            (0.5 * q.GHz * A.n, u, PSI, 10 * q.ns),
        ):
            with self.subTest(str(ham)):
                r = q.run(ham + bath.shift(ham, e), t, start, bath.jumps(ham, e), tol=1e-6)
                self.near(r.last.rho, bath.run(ham, t, start, e, method="lindblad").last.rho)
                end = expm(np.asarray(bath.table(ham, e) * t)) @ start.rho.ravel()
                self.near(end.reshape(start.rho.shape), bath.run(ham, t, start, e, method="redfield").last.rho)

    def test_close_to_the_whole_when_weak(self):  # the error falls with the square of the coupling, here as k
        for ham in (H, DRIVE):
            off = []
            for k in (0.02, 0.002):
                e = bath.drude(k, 3, T=0.5).on(A.x)
                whole = bath.run(ham, TS, PSI, e, tol=1e-5).mean(A.z)
                off.append([abs(bath.run(ham, TS, PSI, e, method=m).mean(A.z) - whole).max() for m in bath.HOW[1:]])
            self.assertLess(np.max(off[0]), 0.03)
            self.assertLess(np.max(np.divide(off[1], off[0])), 0.15)

    def test_short_pulse_in_a_long_run(self):
        x = np.r_[np.linspace(0, 8, 9), np.linspace(9.99, 10.01, 21), np.linspace(12, 80, 60)]
        p = q.data(x, np.pi / 2 / 0.0053 * np.exp(-(((x - 10) / 0.003) ** 2))) * A.x
        for m in bath.HOW[1:]:
            e = bath.drude(0.001, 1, T=0.5).on(A.z)
            n = bath.run(p + 0.5 * A.z, [0, 80], A.ket(0), e, method=m).last.mean(A.n)
            self.near(n, q.run(p + 0.5 * A.z, [0, 80], A.ket(0)).last.mean(A.n), 1e-3)

    def test_moving_and_still_are_one(self):  # two ways to the same operators
        e, live = bath.ohmic(0.05, 2, T=0.5).on(A.x), H + 1e-9 * q.cos(q.t) * A.z
        for m in bath.HOW[1:]:
            self.same(bath.run(H, TS, PSI, e, method=m), bath.run(live, TS, PSI, e, method=m), 1e-5)

    def test_fermions(self):
        e = bath.lorentz(0.01, 0.1, 2, 0.3, mu=0.2).on(f.a)
        t = np.linspace(0, 100, 11)
        n = 1 / (1 + np.exp((0.3 - 0.2) / 0.3))
        for m in bath.HOW:
            r = bath.run(0.3 * f.n, t, None, e, method=m)
            rate = 0.01 * 4 / (0.2**2 + 4)
            self.near(r.mean(f.n), n * (1 - np.exp(-rate * t)), 3e-3)
            self.near(bath.current(r, e)[5], -rate * n * np.exp(-rate * t[5]), 1e-4)

    def test_negative_chances_are_told(self):
        with self.assertWarnsRegex(UserWarning, "below 0.*redfield is an approximation"):
            bath.run(H, TS, A.ry(0.4) * A.ket(0), bath.drude(0.4, 1, 0.1).on(A.x), method="redfield")


class Rates(Case):
    def test_exact(self):
        r = bath.run(0.5 * A.z, TS, A.h * A.ket(0), noise=A.dephase(q.sin(q.t)))
        self.near(abs(r.mean(A.a)), 0.5 * np.exp(-(1 - np.cos(TS))), 1e-6)
        r = bath.run(0 * A.z, TS, PSI, noise=q.jump(A.a, q.sin(q.t) + 0.5))
        self.near(r.mean(A.n), np.exp(-(1 - np.cos(TS) + 0.5 * TS)), 1e-6)

    def test_qutip(self):
        rate = lambda t: np.sin(t) + 0.5  # noqa: E731
        t, o = np.linspace(0, 6, 5), dict(progress_bar="", norm_steps=99, norm_tol=0.01)
        s = qt.nm_mcsolve(0.5 * sz, qt.basis(2, 1), t, [(sm, rate)], e_ops=[sz], ntraj=300, options=o, seeds=5)
        r = bath.run(0.5 * A.z, t, PSI, noise=q.jump(A.a, q.sin(q.t) + 0.5))
        self.near(r.mean(A.z), s.expect[0], 0.12)

    def test_with_a_bath(self):  # the bath and the rate act one after the other on a dephasing qubit
        r = bath.run(0.5 * A.z, TS, A.h * A.ket(0), WARM.on(A.z), A.dephase(0.5 * q.sin(q.t)))
        s = bath.run(0.5 * A.z, TS, A.h * A.ket(0), WARM.on(A.z))
        self.near(abs(r.mean(A.a)), abs(s.mean(A.a)) * np.exp(-(1 - np.cos(TS)) / 2))
        for m in bath.HOW[1:]:
            r = bath.run(0.5 * A.z, TS, A.h * A.ket(0), WEAK.on(A.z), A.dephase(0.5 * q.sin(q.t)), method=m)
            s = bath.run(0.5 * A.z, TS, A.h * A.ket(0), WEAK.on(A.z), method=m)
            self.near(abs(r.mean(A.a)), abs(s.mean(A.a)) * np.exp(-(1 - np.cos(TS)) / 2))

    def test_mode(self):
        c = q.mode(dim=14)
        r = bath.run(0 * c.n, np.linspace(0, 8, 5), c.ket(1), noise=c.loss(0.3 * q.sin(q.t)))
        self.near(r.mean(c.n), np.exp(-0.3 * (1 - np.cos(r.t))), 1e-5)

    def test_impossible(self):
        for L in (A.dephase(-1 * q.sin(q.t)), A.loss(0.2 - 0.5 * q.sin(q.t)), q.jump(A.a.dag, q.cos(q.t) - 0.5)):
            with self.assertRaisesRegex(q.PhysicsError, "not possible"):
                bath.run(H, TS, PSI, noise=L)
        with self.assertWarnsRegex(UserWarning, "undid more"):
            bath.run(H, 1, PSI, noise=A.dephase(-0.1 * q.sin(q.t)), check=False)


class Steady(Case):
    def test_is_where_runs_end(self):
        e = bath.drude(0.2, 1, T=0.5).on(A.x)
        for m in bath.HOW:
            s = bath.steady(H, e, method=m)
            self.near(s.rho, bath.run(H, 80, PSI, e, method=m).last.rho)
            self.near(bath.steady(H, e, A.loss(0.1), m).rho, bath.run(H, 80, PSI, e, A.loss(0.1), m).last.rho)
        s = bath.steady(q.sweep([0.2, 0.5]) * A.z + 0.3 * A.x, e)
        self.near(s[1].rho, bath.steady(H, e).rho)

    def test_weak_bath_gives_its_temperature(self):
        w, u = np.linalg.eigh(H.matrix())
        p = np.exp(-w / 0.5)
        want = u * p / p.sum() @ u.conj().T
        for m in bath.HOW:
            self.near(bath.steady(H, bath.drude(1e-4, 3, 0.5).on(A.x), method=m).rho, want, 1e-3)

    def test_qutip(self):
        e = qe.DrudeLorentzEnvironment(0.5, 0.2, 1.0).approximate("pade", Nk=4)
        s, _ = HEOMSolver(QH, (e, sx), 7, options=OPT).steady_state()
        self.near(bath.steady(H, bath.drude(0.2, 1, 0.5).on(A.x)).rho, s.full())

    def test_heat_flows_from_hot_to_cold(self):
        hot, cold = bath.drude(0.001, 2, T=1).on(A.x), bath.drude(0.001, 2, T=0.3).on(A.x + A.z)
        flow = []
        for m in bath.HOW:
            s = bath.steady(H, [hot, cold], method=m, tol=1e-6)
            self.near(bath.current(s, hot), -bath.current(s, cold), 1e-7)
            flow.append(bath.current(s, cold))
            self.assertGreater(flow[-1], 2e-5)
        self.near(np.divide(flow, flow[0]), np.ones(3), 0.05)


class Tensors(Case):
    def test_memory(self):
        e, t = WARM.on(A.x), np.linspace(0, 8, 33)
        short = [bath.run(H, t, s, e) for s in STARTS]
        long = bath.memory(short, 30)
        self.assertLess(np.max(long.err), 5e-4)
        want = bath.run(H, long.t, PSI, e)
        for o in (A.x, A.y, A.z):
            self.near(long[1].mean(o), want.mean(o), 1e-3)
        m = np.array([[x.rho.T.ravel() for x in r.states] for r in short]).transpose(1, 2, 0)
        maps = [qt.Qobj(x @ np.linalg.inv(m[0]), dims=[[[2], [2]]] * 2) for x in m]
        s = ttmsolve(maps, up, long.t, num_learning=len(t) - 1, options=dict(store_states=True))
        self.same(long[1], s, 1e-3)

    def test_floquet_takes_a_coupling(self):
        T, e = np.pi, bath.ohmic(0.004, 3, T=0.5).on(A.x)
        self.near(e.spectrum(np.array([-1.0, 2.0])), e.env.spectrum(np.array([-1.0, 2.0])), 1e-15)
        r = floquet.run(DRIVE, TS * 10, PSI, T, env=e)
        self.near(r.mean(A.z), bath.run(DRIVE, TS * 10, PSI, e, method="redfield").mean(A.z), 0.02)
        with self.assertRaisesRegex(q.PhysicsError, "trades"):
            floquet.run(0.1 * f.n + 0.1 * q.cos(2 * q.t) * f.n, TS, None, T, env=bath.lorentz(0.1, 0, 1, 1).on(f.a))


class Refused(Case):
    def test_messages(self):
        c, e, x = q.mode(), WARM.on(A.x), np.linspace(0, 5, 20)
        shorts = lambda h, end: [bath.run(h, np.linspace(0, end, int(4 * end) + 3), s, e) for s in STARTS]  # noqa: E731
        r, lead = bath.run(H, 1, PSI, e), bath.lorentz(0.1, 0, 1, 1)
        for why, go in (
            ("below 0 K", lambda: bath.drude(0.1, 1, -1)),
            ("above 0", lambda: bath.drude(0.1, 0, 1)),
            ("0 or more", lambda: bath.under(-0.1, 1, 1, 1)),
            ("plain number", lambda: bath.ohmic(1 * q.GHz, 1 * q.GHz)),
            ("above 0", lambda: bath.ohmic(0.1, 1, s=0)),
            ("one number", lambda: bath.drude([0.1, 0.2], 1, 1)),
            ("a unit", lambda: bath.drude(0.1, 1 * q.GHz, 20 * q.mK)),
            ("a unit", lambda: bath.drude(0.1, 1, 20 * q.mK)),
            ("an energy or a rate", lambda: bath.drude(1 * q.ns, 1, 1)),
            ("needs none", lambda: WARM.spectrum(1 * q.GHz)),
            ("needs one too", lambda: bath.drude(1 * q.GHz, 1 * q.GHz, 0).corr(1)),
            ("whole number of", lambda: WARM.fit(0)),
            ("3 exponentials miss", lambda: bath.ohmic(0.1, 1).fit(3)),
            (
                "points stop where the bath is still 100% of its peak",
                lambda: bath.custom(x / 10, x * np.exp(-x / 5), T=1).fit(1),
            ),
            ("no sum of exponentials yet", lambda: WARM.terms),
            ("custom takes", lambda: bath.custom(x, x)),
            ("custom takes", lambda: bath.custom(t=x, corr=x, T=1)),
            ("must rise", lambda: bath.custom(x[::-1], x, T=1)),
            ("same length", lambda: bath.custom(x, x[1:], T=1)),
            ("no negative noise", lambda: bath.custom(x, np.cos(x), T=1)),
            ("0 at w = 0", lambda: bath.custom(x, 1 + x, T=1)),
            ("falls 100% of its peak below 0", lambda: bath.custom(t=x, corr=-np.exp(-x))),
            ("better than 3.%", lambda: bath.custom(t=x, corr=1.0 * (x < 1))),
            ("starts at t = 0", lambda: bath.custom(t=x[1:], corr=np.exp(-x[1:]))),
            ("never forgets", lambda: bath.exps([1], [1j])),
            ("same length", lambda: bath.exps([1, 2], [1])),
            ("its own mirror", lambda: WARM.on(A.a)),
            ("takes an operator", lambda: WARM.on(3)),
            ("plain numbers with no unit", lambda: WARM.on(1 * q.GHz * A.x)),
            ("takes one particle out", lambda: lead.on(f.n)),
            ("takes one particle out", lambda: lead.on(f.a.dag)),
            ("particles out of a fermion", lambda: lead.on(q.spin(1).jx)),
            ("env is a bath on an operator", lambda: bath.run(H, 1, PSI, WARM)),
            ("method is", lambda: bath.run(H, 1, PSI, e, method="exact")),
            ("whole number", lambda: bath.run(H, 1, PSI, e, depth=-1)),
            ("between 0 and 1", lambda: bath.run(H, 1, PSI, e, tol=0)),
            ("real energies", lambda: bath.run(H + 1j * A.x, 1, PSI, e)),
            ("no units", lambda: bath.run(1 * q.GHz * A.z, 1 * q.ns, PSI, e)),
            ("isn't in H or start", lambda: bath.run(H, 1, PSI, WARM.on(B.x))),
            ("start is a state", lambda: bath.run(H, 1, 3, e)),
            ("other baths", lambda: bath.run(H, 1, r, bath.drude(0.1, 1, 0.51).on(A.x))),
            ("one for each swept value", lambda: bath.run(H, 1, bath.run(H * [1, 2], 1, PSI, e), e)),
            ("top level", lambda: bath.run(q.mode(dim=3).x, 5, None, WARM.on(A.x)) and None),
            ("stay fixed", lambda: bath.steady(DRIVE, e)),
            ("more than one steady", lambda: bath.steady(0.5 * A.z, WARM.on(A.z))),
            ("bath.steady needs a bath", lambda: bath.steady(H, None)),
            ("bath.run follows a rate", lambda: q.run(H, 6, PSI, noise=A.dephase(q.sin(q.t)))),
            ("stays fixed", lambda: bath.jumps(DRIVE, e)),
            ("takes no lists", lambda: bath.table(H * [1, 2], e)),
            ("needs a bath on", lambda: bath.shift(H, None)),
            ("env is a bath on", lambda: bath.jumps(H, WARM)),
            ("needs a size", lambda: bath.jumps(c.n, WARM.on(c.x))),
            ("1 GB is the most", lambda: bath.table(q.mode(dim=100).n + 0 * A.n, e)),
            ("isn't in H|top level|own mirror|real energies", lambda: bath.table(H + 1j * A.x, e)),
            ("keep=True is for the parts", lambda: bath.run(H, 1, PSI, e, method="redfield", keep=True)),
            ("keep=True is for the parts", lambda: bath.run(H, 1, PSI, keep=True)),
            ("keep=True is for one run", lambda: bath.run(H * [1, 2], 1, PSI, e, keep=True)),
            ("0.5 GB is the most", lambda: bath.run(H, np.linspace(0, 1, 10**6), PSI, e, keep=True)),
            ("did not run with that", lambda: bath.current(r, WARM.on(A.z))),
            ("current takes", lambda: bath.current(r, WARM)),
            ("takes a list of results", lambda: bath.memory([PSI], 3)),
            ("really different", lambda: bath.memory([bath.run(H, x, PSI, e)] * 4, 9)),
            ("0.2 wrong. With a fixed H, let them go on to about t = 2.2", lambda: bath.memory(shorts(H, 0.5), 100)),
            ("or H changes with time", lambda: bath.memory(shorts(DRIVE, 8), 100)),
        ):
            with self.subTest(why), self.assertRaisesRegex(q.PhysicsError, why):
                go()


class Page(Case):
    def test_examples(self):
        blocks = re.findall(r"```python run\n(.*?)```", PAGE.read_text(), re.S)
        self.assertTrue(blocks)
        for b in blocks:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(b, {})
            want = "".join(x[2:] + "\n" for x in b.split("# prints\n")[1].splitlines())
            self.assertEqual(out.getvalue(), want, b)
        for n in bath.__all__:
            self.assertIn("`" + n + "(", PAGE.read_text())


if __name__ == "__main__":
    unittest.main()
