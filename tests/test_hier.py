"""Coupled matrices (qlay._core.hier and settle) against a dense table, and against QuTiP's HEOMSolver."""

import itertools
import unittest
from unittest import mock

import numpy as np
from scipy.linalg import expm

import qlay as q
from qlay import _core as core, bath
from tests.test_core import c, dist, f, need, prog

SX, SZ = np.array([[0, 1], [1, 0]], complex), np.diag([1, -1]).astype(complex)


def call(H, m, damp, links, x0, t, tol=1e-8, keep=True, ops=(), L=(), p=None):
    """hier with H, the jumps and the link operators as plain matrices, or with a program p as it is. Gives x and X_0"""
    p = p or program(H, ops, L)
    d = int(np.prod(p["dims"]))
    o = core.hier(p, m, c(damp), pack(links), c(x0), f(t), tol, keep)
    return np.array([arr(x, d) for x in o["x"]]), arr(o["x1"], d), o


def arr(b, d):
    return np.frombuffer(b, "<c16").reshape(-1, d, d)


def pack(links):
    """(a, b, l, r, c) each"""
    a = np.array([k[:4] for k in links], "<i8").reshape(-1, 4)
    return a.tobytes(), c([k[4] for k in links])


def program(H, ops=(), L=()):
    d = len(H)
    loc = [(None, d, c(x)) for x in (H, *L, *ops)]
    one = [[([(0, k)], [(0, 0)])] for k in range(len(loc))]
    n = 1 + len(L)
    return prog([d], loc, one[0], one[1:n], one[n:], [[1.0]])


def table(H, m, damp, links, ops=(), L=()):
    """The (m D D, m D D) table of the whole right side, row by row"""
    d, e = len(H), np.eye(len(H))
    o = [*ops, e]  # -1 is nothing there
    one = -1j * (np.kron(H, e) - np.kron(e, H.T))
    for x in L:
        n = x.conj().T @ x
        one = one + np.kron(x, x.conj()) - (np.kron(n, e) + np.kron(e, n.T)) / 2
    T = np.kron(np.eye(m), one) + np.kron(np.diag(damp), np.eye(d * d))
    for a, b, l, r, k in links:
        T[a * d * d : (a + 1) * d * d, b * d * d : (b + 1) * d * d] += k * np.kron(o[l], o[r].T)
    return T


def drude(lam, gam, T, terms):
    """C(t) = sum c_k exp(-v_k t) of a Drude bath, the real and the imaginary part of each c apart"""
    v = np.array([gam, *(2 * np.pi * T * np.arange(1, terms + 1))])
    re = np.array([lam * gam / np.tan(gam / (2 * T)), *(4 * lam * gam * T * v[1:] / (v[1:] ** 2 - gam**2))])
    return re + np.array([-1j * lam * gam, *[0] * terms]), v


def heom(cs, vs, depth, scaled=True):
    """m, the damping and the links (with Q as operator 0) of the hierarchy, and the level numbers of each matrix"""
    n = sorted((n for n in itertools.product(range(depth + 1), repeat=len(cs)) if sum(n) <= depth), key=sum)
    at, links = {n: k for k, n in enumerate(n)}, []
    for a, x in enumerate(n):
        for k, ck in enumerate(cs):
            up, down = (tuple(y + s * (j == k) for j, y in enumerate(x)) for s in (1, -1))
            w = abs(ck) ** 0.5 if scaled else 1
            if up in at:
                z = (x[k] + 1) ** 0.5 * w if scaled else 1
                links += [(a, at[up], 0, -1, -1j * z), (a, at[up], -1, 0, 1j * z)]
            if down in at:
                z = x[k] ** 0.5 / w if scaled else x[k]
                links += [(a, at[down], 0, -1, -1j * z * ck), (a, at[down], -1, 0, 1j * z * np.conj(ck))]
    return len(n), [-np.dot(x, vs) for x in n], links, n


def start(m, rho):
    x = np.zeros((m, *rho.shape), complex)
    x[0] = rho
    return x


@need("hier")
class Hier(unittest.TestCase):
    H, up = 0.5 * SZ + 0.6 * SX, np.diag([1, 0]).astype(complex)

    def test_table(self):
        """Links of every kind, some back to the same matrix and some one way only, with jumps and a growing matrix"""
        rng = np.random.default_rng(1)
        r = lambda *n: rng.normal(size=n) + 1j * rng.normal(size=n)
        m, d = 4, 5
        H, ops, L = r(d, d), [r(d, d), np.diag(r(d)), np.diag(r(d - 2), 2)], [0.3 * np.diag(r(d)), 0.2 * r(d, d)]
        H, damp = H + H.conj().T, -2 * rng.random(m) + 1j * rng.normal(size=m)
        damp[2] = 0.2
        ends = [(0, 1), (1, 0), (1, 2), (2, 1), (2, 2), (0, 3), (3, 0), (3, 3), (2, 0)]
        links = [(a, b, l, s, 0.3 * r()) for a, b in ends for l, s in [(0, -1), (-1, 0), (1, 2), (-1, -1), (2, -1)]]
        x0, t = r(m, d, d), [0, 0.4, 0.4, 1.5]
        T = table(H, m, damp, links, ops, L)
        want = np.array([(expm(T * s) @ x0.ravel()).reshape(m, d, d) for s in t])
        for u in [1, 3e10]:  # in rad/s too
            got, first, o = call(
                u * H, m, u * damp, [(*k[:4], u * k[4]) for k in links], x0, np.array(t) / u, 1e-9, True, ops,
                [u**0.5 * x for x in L],
            )  # fmt: skip
            np.testing.assert_allclose(got, want, atol=1e-6)
            np.testing.assert_array_equal(first, got[:, 0])
            k = [(*k[:4], u * k[4]) for k in links]
            read = call(u * H, m, u * damp, k, x0, np.array(t) / u, 1e-9, False, ops, [u**0.5 * x for x in L])[1]
            np.testing.assert_allclose(read, first, atol=1e-6)
            self.assertLess(abs(want[-1, 0] - first[-1]).max(), max(1e-12, 10 * o["err"]))

    def test_heom(self):
        """A qubit in a Drude bath with a memory: every matrix of the hierarchy is QuTiP's"""
        import qutip as qt
        from qutip.solver import heom as qh

        lam, gam, T, depth, t = 0.3, 0.8, 0.5, 6, np.linspace(0, 6, 7)
        cs, vs = drude(lam, gam, T, 2)
        m, damp, links, n = heom(cs, vs, depth, scaled=False)
        bath = qh.BosonicBath(qt.Qobj(SZ), cs.real, vs, cs.imag[:1], vs[:1])
        s = qh.HEOMSolver(
            qt.Qobj(self.H),
            bath,
            depth,
            options={"atol": 1e-13, "rtol": 1e-11, "store_ados": True, "nsteps": 10**6, "progress_bar": ""},
        )
        want = s.run(qt.Qobj(self.up), t)
        tol = 1e-7
        got, first, o = call(self.H, m, damp, links, start(m, self.up), t, tol, True, [SZ])
        for k in range(len(t)):
            self.assertLess(dist(first[k], want.states[k].full()), tol)
            for a, x in enumerate(n):
                ado = want.ado_states[k].extract(tuple(x[list(vs).index(e.vk)] for e in s.ados.exponents))
                np.testing.assert_allclose(got[k][a], ado.full(), atol=2 * tol)
        self.assertLess(o["err"], tol)
        # the usual scaled hierarchy is the same physics, and takes the same steps
        m, damp, links, _ = heom(cs, vs, depth)
        _, again, o2 = call(self.H, m, damp, links, start(m, self.up), t, tol, True, [SZ])
        np.testing.assert_allclose(again, first, atol=1e-10)
        self.assertEqual(o2["steps"], o["steps"])
        # times are read off inside the steps: many cost no more of them, and are as good
        t = np.linspace(0, 6, 121)
        want = call(self.H, m, damp, links, start(m, self.up), t, 1e-9, True, [SZ])[1]
        for tol in [1e-2, 1e-4, 1e-6]:
            _, many, o = call(self.H, m, damp, links, start(m, self.up), t, tol, False, [SZ])
            self.assertLess(max(dist(a, b) for a, b in zip(many, want)), tol)
            few = call(self.H, m, damp, links, start(m, self.up), [0, 6], tol, False, [SZ])[2]
            self.assertEqual(o["steps"], few["steps"])

    def test_marks(self):
        """Marks at the first and at the last time, two at one time and some outside change nothing"""
        m, damp, links, _ = heom(*drude(0.3, 0.8, 0.5, 1), 3)
        p, x0 = program(self.H, [SZ]), start(m, self.up)
        want = call(None, m, damp, links, x0, [0, 1, 2], p=p)[0]
        for marks in [[0], [2], [1, 1], [-1, 0, 0, 0.5, 0.5, 2, 2, 3]]:
            p["marks"] = f(marks)
            np.testing.assert_allclose(call(None, m, damp, links, x0, [0, 1, 2], p=p)[0], want, atol=1e-7)

    def test_stiff(self):
        """Damping far faster than the qubit is exact: it costs no more steps, over many turns"""
        steps = []
        for v in [1e2, 1e4, 1e6]:
            m, damp, links, _ = heom([0.01 * v], [v], 2)
            _, got, o = call(self.H, m, damp, links, start(m, self.up), [0, 50], 1e-6, False, [SZ])
            want = expm(50 * table(self.H, m, damp, links, [SZ])) @ start(m, self.up).ravel()
            self.assertLess(dist(got[-1], want[:4].reshape(2, 2)), 1e-6)
            steps.append(o["steps"])
        self.assertLess(max(steps), 1.5 * min(steps), steps)

    def test_moving(self):
        """H with a drive that starts late, against QuTiP"""
        import qutip as qt
        from qutip.solver import heom as qh

        cs, vs = drude(0.2, 1.0, 1.0, 1)
        m, damp, links, _ = heom(cs, vs, 5)
        t = np.linspace(0, 8, 9)
        p = prog(
            [2],
            [(None, 2, c(self.H)), (None, 2, c(SX)), (None, 2, c(SZ))],
            [([(0, 0)], [(0, 0)]), ([(0, 1)], [(0, 1), (1, 0), (3, 0), (7, 0), (1, 0), (10, 0), (3, 0)])],
            track=[[([(0, 2)], [(0, 0)])]],
            num=[[1.0], [2.0]],
            data=[(f([3, 5]), c([[0, 0, 0.75, -0.25]]))],  # 0 until 3, 1 from 5
        )
        p["marks"] = f([3, 5])
        _, got, _ = call(None, m, damp, links, start(m, self.up), t, 1e-7, False, p=p)

        def drive(t):
            u = min(max(t - 3, 0), 2)
            return np.cos(2 * t) * (0.75 * u**2 - 0.25 * u**3)

        bath = qh.BosonicBath(qt.Qobj(SZ), cs.real, vs, cs.imag[:1], vs[:1])
        options = {"atol": 1e-12, "rtol": 1e-10, "nsteps": 10**6, "max_step": 0.1, "progress_bar": ""}
        s = qh.HEOMSolver(qt.QobjEvo([qt.Qobj(self.H), [qt.Qobj(SX), drive]]), bath, 5, options=options)
        want = s.run(qt.Qobj(self.up), t)
        for a, b in zip(got, want.states):
            self.assertLess(dist(a, b.full()), 1e-6)

    @need("settle")
    def test_settle(self):
        """Where it settles is QuTiP's steady state, and nothing moves there, whatever the units"""
        import qutip as qt
        from qutip.solver import heom as qh

        # a weak link and one far stronger than the damping
        for lam, gam, terms, depth, u in [(0.3, 0.8, 2, 6, 1), (0.3, 0.8, 2, 6, 3e10), (3, 0.3, 1, 10, 1)]:
            cs, vs = drude(lam, gam, 0.5, terms)
            m, damp, links, _ = heom(cs, vs, depth)
            bath = qh.BosonicBath(qt.Qobj(SZ), cs.real, vs, cs.imag[:1], vs[:1])
            want = qh.HEOMSolver(qt.Qobj(self.H), bath, depth).steady_state()[0].full()
            T = table(self.H, m, damp, links, [SZ])
            k = [(*k[:4], u * k[4]) for k in links]
            o = core.settle(program(u * self.H, [SZ]), m, c(np.multiply(u, damp)), pack(k), 1e-8)
            x = arr(o["x"], 2)
            self.assertLess(dist(x[0], want), 1e-8)
            self.assertLess(abs(T @ x.ravel()).max(), 1e-6)
            self.assertLess(o["err"], 1e-8)
            self.assertAlmostEqual(np.trace(x[0]), 1, 8)

    @need("settle")
    def test_settle_jumps(self):
        """One matrix with jumps alone is the master equation; a dark state and a bath that only blurs are told apart"""
        low = np.array([[0, 1], [0, 0]], complex)
        o = core.settle(program(self.H, [], [0.5 * low]), 1, c([0]), pack([]), 1e-9)
        rho = arr(o["x"], 2)[0]
        self.assertLess(abs(table(self.H, 1, [0], [], [], [0.5 * low]) @ rho.ravel()).max(), 1e-9)
        cs, vs = drude(0.3, 0.8, 0.5, 1)
        m, damp, links, _ = heom(cs, vs, 4)
        for H, o in ((SZ, SZ), (0 * SZ, SX)):  # the second has an exact null vector in the way
            with self.assertRaisesRegex(core.Fail, "more than one steady state"):
                core.settle(program(H, [o]), m, c(damp), pack(links), 1e-6)
        A, B, e = q.qubit(), q.qubit(), bath.drude(0.05, 2, T=0.5)
        for H, o in (
            (0.5 * A.z, A.z),
            (0.5 * A.z + 0.5 * B.z, A.x),
            (0.5 * A.z + 0.5 * B.z, A.x + B.x),
            (0 * A.z, A.x),
        ):
            with self.assertRaisesRegex(q.PhysicsError, "more than one steady state"):  # at once, not deeper and deeper
                bath.steady(H, e.on(o))

    def test_stops_when_no_depth_helps(self):
        A, calls = q.qubit(), []

        def hier(*a):
            calls.append(1)
            raise core.Fail("or the matrices grow without end" if grow else "too narrow")

        with mock.patch.object(core, "hier", hier):
            for grow, most in ((True, 200), (False, 1)):
                calls.clear()
                with self.assertRaisesRegex(q.PhysicsError, "could not finish"):
                    bath.run(A.z, [0, 1], A.ket(0), bath.drude(0.1, 1, T=1).on(A.x))
                self.assertLessEqual(len(calls), most)

    def test_steps_and_going_on(self):
        """A square pulse, and runs in two pieces, also when the coupling that was the stronger one is now the weaker."""
        A = q.qubit()
        H, e, push = 1.5 * A.n, bath.drude(0.5, 0.3, 0.2).fit(3).on(A.n), 25 * np.pi * A.y
        r = bath.run(H + push * (q.step(5) - q.step(5.01)), [0, 5, 5.01, 7, 9], A.ket(0), e)
        two = bath.run(H + push, [0, 0.01], A.ket(0), e)
        two = bath.run(H, [0, 1.99, 3.99], two, e)
        self.assertLess(abs(r.mean(A.a)[2:] - two.mean(A.a)).max(), 1e-4)
        both = [bath.drude(0.2, 1, 0.5).on(q.exp(-q.t / 3) * A.x), bath.drude(0.1, 2, 0.5).on(A.z)]
        H = 0.5 * A.z + 0.3 * A.x
        one, half = (bath.run(H, t, A.ket(1), both) for t in ([0, 6, 8, 10], [0, 6]))
        self.assertLess(abs(one.mean(A.z)[1:] - bath.run(H, [6, 8, 10], half, both).mean(A.z)).max(), 1e-4)

    def test_refused(self):
        p, x = program(self.H, [SZ]), start(2, self.up)
        ok = dict(m=2, damp=[0, -1], links=[(0, 1, 0, -1, 1)], x0=x, t=[0, 1], tol=1e-4)
        for bad, says in [
            (dict(links=[(0, 2, 0, -1, 1)]), "past the last"),
            (dict(links=[(0, 1, 1, -1, 1)]), "past the last"),
            (dict(damp=[0]), "1 damps"),
            (dict(x0=x[:1]), "the start must be 2"),
            (dict(x0=x * np.nan), "finite"),
            (dict(damp=[0, np.inf]), "not finite"),
            (dict(t=[1, 0]), "must not fall"),
            (dict(tol=0), "tol must be"),
        ]:
            with self.subTest(says), self.assertRaisesRegex(core.Fail, says):
                call(None, **{**ok, **bad}, p=p)


if __name__ == "__main__":
    unittest.main()
