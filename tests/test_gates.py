"""The gates, shared modes, flux, spin states and povm, against QuTiP and known answers. docs/contract.md section 8."""

import pickle
import unittest
from tempfile import NamedTemporaryFile

import numpy as np
import qutip as qt
from scipy.linalg import expm

import qlay as q
from qlay import PhysicsError, channel, control, info, optics, plot

PI = np.pi


def same(o, want, up_to_phase=False):
    """o's matrix is want, a QuTiP object or an array."""
    m, w = o.matrix(), want.full() if hasattr(want, "full") else np.asarray(want)
    if up_to_phase:
        w = w * np.exp(1j * np.angle(np.vdot(w, m)))
    np.testing.assert_allclose(m, w, atol=1e-12)


class Gates(unittest.TestCase):
    def test_against_qutip(self):
        A, B, C, g = q.qubit(), q.qubit(), q.qubit(), qt.gates
        for o, want in (
            (q.cx(A, B), g.cnot()),
            (q.cy(A, B), g.cy_gate()),
            (q.cz(A, B), g.cz_gate()),
            (q.cz(A, B), g.csign()),
            (q.cp(A, B, 0.7), g.cphase(0.7)),
            (q.cp(A, B, PI / 2), g.cs_gate()),
            (q.cp(A, B, PI / 4), g.ct_gate()),
            (q.swap(A, B), g.swap()),
            (q.swap(A, B, 0.5), g.sqrtswap()),
            (q.swap(A, B, power=0.3), g.swapalpha(0.3)),
            (q.iswap(A, B), g.iswap()),
            (q.iswap(A, B, 0.5), g.sqrtiswap()),
            (q.ccx(A, B, C), g.toffoli()),
            (q.cswap(A, B, C), g.fredkin()),
            (q.qft(A, B, C), qt.qft([2, 2, 2])),
            (A.p(0.4), g.phasegate(0.4)),
            (A.s, g.s_gate()),
            (A.t, g.t_gate()),
            (A.h, g.snot()),
            (A.h * A.s * A.h, g.sqrtnot()),
            (A.rx(0.3), g.rx(0.3)),
            (A.ry(0.3), g.ry(0.3)),
            (A.rz(0.3), g.rz(0.3)),
            (A.rz(0.5) * A.rx(0.3) * A.rz(-0.5), g.qrot(0.3, 0.5)),
            (A.h * B.h * C.h, g.hadamard_transform(3)),
            (np.exp(0.3j) * A.h, g.globalphase(0.3) * g.snot()),
            (q.exp(1j * PI / 8 * (2 * A.x * B.x + A.y * B.y)), g.berkeley()),
            (q.exp(-0.5j * 0.7 * A.x * B.x), g.molmer_sorensen(0.7)),
        ):
            same(o, want)

    def test_lists_and_powers(self):
        A, B, a, b = q.qubit(), q.qubit(), q.qudit(3), q.qudit(3)
        both = A.ket(1) * B.ket(0)
        np.testing.assert_allclose((q.iswap(A, B, [0, 0.5, 1]) * both).mean(B.n), [0, 0.5, 1], atol=1e-12)
        np.testing.assert_allclose((q.swap(A, B, [0, 0.5, 1]) * both).mean(B.n), [0, 0.5, 1], atol=1e-12)
        x = A.p([0, PI / 2, PI]) * A.h * A.ket(0)
        np.testing.assert_allclose(x.mean(A.x), [1, 0, -1], atol=1e-12)
        self.assertEqual((q.cp(A, B, [0, PI]) * A.h * (A.ket(0) * B.ket(1))).mean(A.x).round(9).tolist(), [1, -1])
        same(q.swap(a, b, 0.5) * q.swap(a, b, 0.5), q.swap(a, b).matrix())  # any size
        same(q.qft(a, A), qt.qft([3, 2]))
        same(q.qft(a) * q.qft(a).dag, np.eye(3))
        same(q.cswap(A, a, b), np.kron(np.diag([1, 0]), np.eye(9)) + np.kron(np.diag([0, 1]), q.swap(a, b).matrix()))
        S = q.spin(0.5)  # any part of two levels
        self.assertAlmostEqual((q.cy(A, S) * (A.ket(1) * S.ket(0))).mean(S.jz), -0.5)

    def test_order_and_fermions(self):
        A, B, C = q.qubit("A"), q.qubit("B"), q.qubit("C")
        psi = C.ket(1) * A.ket(1) * B.ket(1)  # another order than the gate's
        self.assertEqual((q.ccx(A, B, C) * psi).measure(shots=3), {"011": 3})
        self.assertEqual((q.cswap(C, A, B) * (C.ket(1) * B.ket(0) * A.ket(1))).measure(shots=3), {"110": 3})
        f, g, h = q.fermion(), q.fermion(), q.fermion()
        s = f.ket(1) * g.ket(1) * h.ket(0)
        U = q.iswap(g, h, 0.5)  # hopping, e^(i pi/4 (g.a.dag h.a + h.a.dag g.a))
        want = q.exp(1j * PI / 4 * (g.a.dag * h.a + h.a.dag * g.a)) * s
        self.assertAlmostEqual(abs(np.vdot((U * s).v, want.v)), 1)
        self.assertRaisesRegex(PhysicsError, "odd and by an even", lambda: q.cx(f, g) * s)

    def test_refused(self):
        A, B, c = q.qubit(), q.qubit(), q.mode()
        for why, f in {
            "two different": lambda: q.cy(A, A),
            "three different": lambda: q.ccx(A, B, A),
            "three different parts": lambda: q.cswap(A, B, A),
            "parts of 2 levels": lambda: q.iswap(A, q.qudit(3)),
            "same fixed number": lambda: q.swap(A, c),
            "goes on parts": lambda: q.cx(A.x, B),
            "fixed size": lambda: q.qft(A, c),
            "4,096": lambda: q.qft(*(q.qubit() for _ in range(13))),
            "no unit": lambda: A.p(1 * q.GHz),
            "real number": lambda: q.cp(A, B, 1j),
            "power is a real": lambda: q.swap(A, B, 1j),
            "NaN": lambda: q.iswap(A, B, np.nan),
        }.items():
            self.assertRaisesRegex(PhysicsError, why, f)

    def test_that_do_nothing(self):  # a loop over an angle or a coupling starts at 0
        A, B = q.qubit("A"), q.qubit("B")
        for U in (q.propagator(0 * A.z, 1), q.exp(0 * A.z), q.propagator(0 * A.z, 1 * q.us)):
            self.assertEqual(U.parts, [A])
            np.testing.assert_allclose(U.matrix(), np.eye(2))
            self.assertAlmostEqual(channel.fidelity(U, A.x), 1 / 3)
        self.assertAlmostEqual(info.power(q.exp(-1j * (0 * A.x * B.x + 0.3 * B.z))), 0)
        e = q.eig(0 * A.z + 1 * q.GHz * B.z) / q.GHz  # 0 goes with any unit
        np.testing.assert_allclose(e, [-1, -1, 1, 1])
        a, b = q.modes(2, 2)
        self.assertEqual((0 * a.x + b.n + 1).matrix().shape, (6, 6))
        self.assertAlmostEqual(q.run(0 * a.x + a.n, 1, start=a.ket(2)).mean(a.n)[-1], 2)  # 0 adds no photon

    def test_long_leaps(self):  # an operator that moves many levels at once goes past none of them unseen
        c, d, x = q.mode(), q.mode(), (qt.create(90) + qt.destroy(90)).full() / 2**0.5
        for U, want in ((q.exp(0.01 * (c.a**3 - c.a.dag**3)), 1.0072195), (c.a.dag**3, 4), (q.exp(0 * c.x), 1)):
            self.assertAlmostEqual((U * q.state([0, 1, 0, 0], c)).mean(c.n), want, 6)
        cube = abs(expm(-0.05j * np.linalg.matrix_power(x, 3))[:, 0]) ** 2 @ np.arange(90)
        for U in (q.exp(-0.05j * c.x**3), q.propagator(0.05 * c.x**3, 1)):
            self.assertAlmostEqual((U * c.ket(0)).mean(c.n), cube)
        pair = q.exp(0.3 * (c.a * d.a - c.a.dag * d.a.dag))  # it makes a photon in each, and n + 1 of them help
        self.assertAlmostEqual((pair * (c.ket(0) * d.ket(1))).mean(c.n), 2 * np.sinh(0.3) ** 2)
        m = np.zeros((150, 150))
        m[-1, 0] = m[0, -1] = 0.4  # a matrix of one's own, larger than a mode starts with
        M, want = q.op(m, c), 149 * np.sin(0.4) ** 2
        self.assertAlmostEqual((q.exp(-1j * M) * c.ket(0)).mean(c.n), want)
        self.assertAlmostEqual(q.run(M, 1, start=c.ket(0)).mean(c.n)[-1], want, 1)
        np.testing.assert_allclose(q.eig(M, k=1), [-0.4])
        for H, h in (
            (c.n**2 + c.a**3 + c.a.dag**3, lambda a: (a.dag() * a) ** 2 + a**3 + a.dag() ** 3),
            (c.p**2 / 2 + c.x**4, lambda a: -((a - a.dag()) ** 2) / 4 + (a + a.dag()) ** 4 / 4),
        ):  # the lowest state skips levels, the top one too
            np.testing.assert_allclose(q.eig(H, k=1), h(qt.destroy(90)).eigenenergies()[:1], atol=1e-6)
        self.assertRaisesRegex(q.PhysicsError, "no partner", q.eig, c.n + 0.1 * c.a**7)
        one = [q.op(np.diag(np.eye(12)[k]), c) for k in (8, 7)]
        r = q.run(c.n, 1, start=c.ket(7), noise=c.loss(0.1), track=one, method="jump", shots=20)
        self.assertEqual([r.mean(o)[0] for o in one], [0, 1])

    def test_in_a_jump(self):  # a displaced jump on a mode that sizes itself
        d, a = q.mode(), qt.destroy(40)
        D, G = q.exp(-0.5j * d.p), (-0.5j * qt.momentum(40)).expm()
        opts = {"atol": 1e-10, "rtol": 1e-9}
        for L, M in ((D * d.a, G * a), (d.a * D, a * G), (D.dag * d.a * D, G.dag() * a * G)):
            r = q.run(0, [0, 0.4, 0.8], start=d.ket(1), noise=q.jump(L, 1))
            w = qt.mesolve(0 * a, qt.fock_dm(40, 1), [0, 0.4, 0.8], [M], e_ops=[a.dag() * a], options=opts)
            np.testing.assert_allclose(r.mean(d.n), w.expect[0], atol=1e-4)
        big = d.D(2).matrix(dim=200)  # a gate reaches some levels far, not twice as far as there are
        np.testing.assert_allclose(big, qt.displace(300, 2).full()[:200, :200], atol=1e-9)


class States(unittest.TestCase):
    """QuTiP's states and operators on a part that take a line here, as docs/guide/parts.md lists them."""

    def test_one_liners(self):
        c, d, A, B = q.mode(dim=6), q.qudit(5), q.qubit(), q.qubit()
        e = np.eye(5)
        for o, want in (
            (q.qft(d) * (2 * PI / 5 * d.n) * q.qft(d).dag, qt.phase(5)),
            (q.op(np.outer(e[1], e[3]), d), qt.projection(5, 1, 3)),
            (q.op(np.eye(5, k=2) + np.eye(5, k=-2), d), qt.tunneling(5, 2)),
            (q.op(np.diag([1, 2, 3, 4], 1), d), qt.qdiags([1, 2, 3, 4], 1)),
            (A.a, qt.sigmap()),
            (A.a.dag, qt.sigmam()),
        ):
            same(o, want)
        for o, want in ((c.x, qt.position(6)), (c.p, qt.momentum(6)), (c.a.dag, qt.create(6)), (c.n, qt.num(6))):
            np.testing.assert_allclose(o.matrix(), want.full(), atol=1e-12)
        a, b = q.mode(dim=4), q.mode(dim=4)
        big = qt.squeezing(qt.tensor(qt.destroy(30), qt.qeye(30)), qt.tensor(qt.qeye(30), qt.destroy(30)), 0.1 + 0.2j)
        z, out = 0.1 + 0.2j, np.reshape(big.full(), [30] * 4)[:4, :4, 0, 0]
        s = q.exp((np.conj(z) * a.a * b.a - z * a.a.dag * b.a.dag) / 2) * (q.mode().ket(0) * a.ket(0) * b.ket(0))
        np.testing.assert_allclose(abs(s.part(a, b).rho), abs(np.outer(out, out.conj())), atol=1e-6)
        for s, want in (
            (q.qft(d) * d.ket(2), qt.ket2dm(qt.phase_basis(5, 2))),
            (q.state(np.eye(5) / 5, d), qt.maximally_mixed_dm(5)),
            (A.ket(0) * B.ket(1), qt.ket2dm(qt.ket("01"))),
        ):
            np.testing.assert_allclose(s.rho, want.full(), atol=1e-12)

    def test_spin_coherent(self):
        for j in (0.5, 1, 3.5):
            S = q.spin(j)
            for th, ph in ((0, 0), (0.7, 0.4), (PI, 1), (2.5, -2), (4, 0.3)):
                want = qt.ket2dm(qt.spin_coherent(j, th, ph)).full()
                np.testing.assert_allclose(S.coherent(th, ph).rho, want, atol=1e-12)
        S = q.spin(400)
        s = S.coherent(1, 2)  # large, and it points where it should
        self.assertAlmostEqual(s.mean(S.jx) / 400, np.sin(1) * np.cos(2), 9)
        self.assertAlmostEqual(s.mean(S.jy) / 400, np.sin(1) * np.sin(2), 9)
        S = q.spin(2)
        np.testing.assert_allclose(S.coherent([0, PI / 2, PI]).mean(S.jz), [2, 0, -2], atol=1e-12)
        np.testing.assert_allclose(S.coherent(PI / 2, [0, PI / 2]).mean(S.jy), [0, 2], atol=1e-12)
        self.assertRaisesRegex(PhysicsError, "no unit", S.coherent, 1 * q.GHz)
        self.assertRaisesRegex(PhysicsError, "real", S.coherent, 1, 1j)

    def test_povm(self):
        A, B, c = q.qubit(), q.qubit(), q.mode()
        psi = A.ry(1.0) * A.ket(0)
        # three even directions in a plane: each 2/3 of a projector
        ks = [np.array([np.cos(x), np.sin(x)]) for x in (0, PI / 3, 2 * PI / 3)]
        E = [q.op(2 / 3 * np.outer(k, k), A) for k in ks]
        want = qt.measurement.measurement_statistics_povm(
            qt.Qobj(psi.v), [qt.Qobj((2 / 3) ** 0.5 * np.outer(k, k)) for k in ks]
        )[1]
        n = psi.measure(povm=E, shots=10**6)
        np.testing.assert_allclose([n[k] / 1e6 for k in range(3)], want, atol=3e-3)
        self.assertEqual(sum(n.values()), 10**6)
        self.assertEqual(n, psi.measure(povm=E, shots=10**6))  # same seed, same counts
        mix = q.state(0.3 * A.ket(0).rho + 0.7 * A.ket(1).rho, A) * B.ket(1)
        n = mix.measure(povm=[0.8 * A.n * B.n, 1 - 0.8 * A.n * B.n], shots=10**6)  # a detector that misses a fifth
        self.assertAlmostEqual(n[0] / 1e6, 0.56, 2)
        n = c.coherent([0, 1]).measure(povm=[q.op([[1]], c), 1 - q.op([[1]], c)], shots=10**5)  # photons, or none
        self.assertEqual(n[0], {0: 10**5})
        self.assertAlmostEqual(n[1][0] / 1e5, np.exp(-1), 2)
        f, g = q.fermion(), q.fermion()
        self.assertEqual((f.ket(1) * g.ket(1)).measure(povm=[g.n, 1 - g.n], shots=4), {0: 4})
        for why, es in {
            "below 0": [A.z, 1 - A.z],
            "below 0 in some": [A.a, 1 - A.a],
            "add up to 1": [0.5 * A.n, 0.4 * (1 - A.n)],
            "up to 1": [],
            "one operator": [A.ket(0), A.ket(1)],
            "no unit": [1 * q.GHz * A.n, 1 - A.n],
            "fixed in time": [q.cos(q.t) ** 2 * A.n, 1 - q.cos(q.t) ** 2 * A.n],
            "has no": [c.n, 1 - c.n],
        }.items():
            self.assertRaisesRegex(PhysicsError, why, lambda: psi.measure(povm=es))
        self.assertRaisesRegex(PhysicsError, "not both", lambda: psi.measure([A.z], povm=E))


class Modes(unittest.TestCase):
    def test_operators(self):
        a, b, c = m = q.modes(3, 4)
        x, y, z = big = [q.mode(dim=12) for _ in m]
        s, t = [p.ket(1) * r.ket(2) * u.ket(1) for p, r, u in (m, big)]
        s2, t2 = [p.ket(0) * r.ket(1) * u.ket(3) for p, r, u in (m, big)]
        s, t = (s + 0.5j * s2), (t + 0.5j * t2)  # at the limit, where a product of cut matrices goes wrong
        for f in (
            lambda a, b, c: a.n,
            lambda a, b, c: b.x * b.x,
            lambda a, b, c: b.p * b.x,
            lambda a, b, c: a.a * a.a.dag * c.n,
            lambda a, b, c: c.a * a.a.dag * c.a * b.a.dag,
            lambda a, b, c: (a.x * b.x * c.x) ** 2,
        ):
            self.assertAlmostEqual(s.mean(f(*m)), t.mean(f(*big)), 9)
        self.assertAlmostEqual(s.var(a.x), t.var(x.x), 9)
        self.assertEqual(s.dims, [35])  # QuTiP's count of them, C(7, 3)
        self.assertEqual(qt.enr_nstates([5, 5, 5], 4), 35)
        self.assertEqual(sorted(s.measure(shots=999)), ["013", "121"])
        self.assertEqual(repr(0.5 * a.a.dag * b.a + c.n), "0.5*a.a.dag*b.a + c.n")
        one = pickle.loads(pickle.dumps(a.a.dag * b.a * a.a))
        np.testing.assert_allclose(one.matrix(), (a.a.dag * b.a * a.a).matrix())

    def test_enr(self):  # QuTiP's own cut space, in its own order
        a, b = q.modes(2, 3)
        n, at_, _ = qt.enr_state_dictionaries([4, 4], 3)
        from qlay.op import shells

        order = [at_[tuple(int(i) for i in x)] for x in shells(2, n)[0]]
        for o, want in zip((a.a, b.a), qt.enr_destroy([4, 4], 3)):
            np.testing.assert_allclose(o.matrix(), want.full()[np.ix_(order, order)], atol=1e-12)
        hold = a.a.dag * b.a + b.a.dag * a.a + 0.3 * a.n
        x, y = qt.enr_destroy([4, 4], 3)
        e = (x.dag() * y + y.dag() * x + 0.3 * x.dag() * x).eigenenergies()
        np.testing.assert_allclose(q.eig(hold, k=10), e, atol=1e-9)

    def test_states(self):
        a, b = q.modes(2, 12, name="m")
        c, d = q.mode(), q.mode()
        self.assertEqual(a.all, q.modes(2, 12, name="m")[0].all)
        self.assertNotEqual(a.all, q.modes(12, 2, name="m")[0].all)  # as many levels, and other ones
        s, t = a.coherent(0.5) * b.thermal(0.1), c.coherent(0.5) * d.thermal(0.1)
        for o, w in ((a.a, c.a), (a.n, c.n), (b.n, d.n), (a.n * b.n, c.n * d.n), (a.x * a.p, c.x * c.p)):
            self.assertAlmostEqual(s.mean(o), t.mean(w), 3)  # thermal leaves out 1e-4 at most
        x = np.linspace(-2, 2, 9)
        np.testing.assert_allclose(s.wigner(a, x, x), t.wigner(c, x, x), atol=1e-4)
        np.testing.assert_allclose(s.husimi(b, x, x), t.husimi(d, x, x), atol=1e-4)
        np.testing.assert_allclose((a.coherent([0, 0.5]) * b.ket(1)).mean(a.n + b.n), [1, 1.25], atol=1e-6)
        p = s.part(b)
        self.assertEqual(p.rho.shape, (13, 13))
        self.assertAlmostEqual(p.mean(b.n), s.mean(b.n), 12)
        self.assertRaisesRegex(PhysicsError, "has no", p.mean, a.n)
        back = q.state(s.rho, a, b)
        self.assertAlmostEqual(back.mean(a.n * b.n), s.mean(a.n * b.n), 9)
        back = q.state(s.part(a, b).rho, a, b)
        self.assertAlmostEqual(back.mean(a.n * b.n), s.mean(a.n * b.n), 9)
        self.assertAlmostEqual((a.D(0.3j) * (a.ket(0) * b.ket(1))).mean(a.a), 0.3j, 6)
        bs = lambda a, b: q.exp(-0.4j * (a.a.dag * b.a + a.a * b.a.dag))  # noqa: E731
        s, t = bs(a, b) * (a.ket(2) * b.ket(1)), bs(c, d) * (c.ket(2) * d.ket(1))
        self.assertAlmostEqual(s.mean(a.n * a.n), t.mean(c.n * c.n), 9)
        self.assertAlmostEqual((q.swap(a, b) * s).mean(b.n), s.mean(a.n), 9)
        self.assertAlmostEqual((1j * a.ket(1) * b.ket(1) + a.ket(0) * b.ket(2)).mean(a.a.dag * b.a), -0.5j * 2**0.5)

    def test_runs(self):
        a, b = q.modes(2, 11)
        c, d, A = q.mode(), q.mode(), q.qubit()

        def job(a, b, **kw):
            H = a.n - b.n + 0.5 * (a.a.dag * b.a + a.a * b.a.dag) + 0.4 * q.cos(q.t) * (a.a + a.a.dag)
            H = H + 0.3 * (A.a.dag * b.a + A.a * b.a.dag)
            noise = [a.loss(0.2), b.loss(0.3, thermal=0.05), b.dephase(0.1), a.gain(0.01)]
            return q.run(H, [0, 1, 2, 3], start=A.ket(1) * a.ket(1), noise=noise, track=[a.n, b.n], **kw)

        r, w = job(a, b), job(c, d)
        for o, v in ((a.n, c.n), (b.n, d.n), (a.a.dag * b.a, c.a.dag * d.a), (A.n, A.n)):
            np.testing.assert_allclose(r.mean(o), w.mean(v), atol=2e-4)
        self.assertEqual(sorted(r.dims), [2, 78])
        j = job(a, b, method="jump", shots=400)
        self.assertLess((abs(j.mean(b.n) - w.mean(d.n)) / (j.sem(b.n) + 1e-3)).max(), 5)
        H = lambda a, b: (a.n + 0.3 * (a.a + a.a.dag) + a.a.dag * b.a + a.a * b.a.dag) * q.GHz  # noqa: E731
        N = lambda a, b: [a.loss(1 * q.GHz), b.loss(2 * q.GHz, thermal=0.02)]  # noqa: E731
        s, t = q.steady(H(a, b), N(a, b)), q.steady(H(c, d), N(c, d))
        self.assertAlmostEqual(s.mean(a.n), t.mean(c.n), 5)
        U, V = [q.propagator(q.sin(q.t) * (a.a.dag * b.a + a.a * b.a.dag), 2) for a, b in ((a, b), (c, d))]
        self.assertAlmostEqual((U * a.ket(11)).mean(b.n), (V * (c.ket(11) * d.ket(0))).mean(d.n), 6)

    def test_many(self):  # one photon on a line of 20, where 20 modes would need 2^20 levels
        m = q.modes(20, 1)
        H = sum(m[i].a.dag * m[i + 1].a + m[i + 1].a.dag * m[i].a for i in range(19)) + 0.5 * m[3].n
        h = np.eye(20, k=1) + np.eye(20, k=-1)
        h[3, 3] = 0.5
        p = abs(expm(-3j * h)[:, 0]) ** 2
        r = q.run(H, [0, 3], start=m[0].ket(1), noise=[x.loss(0.2) for x in m])
        np.testing.assert_allclose([r.mean(x.n)[-1] for x in m], p * np.exp(-0.6), atol=1e-5)
        self.assertEqual(r.dims, [21])

    def test_never_past_it_in_silence(self):  # a steady state is right, or refused
        c, d = q.mode(), q.mode()
        work = lambda a, b, k: (a.a.dag * b.a + b.a.dag * a.a, [a.loss(1), b.loss(1), a.gain(k)])  # noqa: E731
        for most in (1, 2, 3, 4):
            a, b = q.modes(2, most)
            for k in (0.003, 0.03, 0.1, 0.3):
                want = q.steady(*work(c, d, k)).mean(c.n)
                try:
                    self.assertAlmostEqual(q.steady(*work(a, b, k)).mean(a.n), want, delta=1e-3)
                except PhysicsError:
                    self.assertGreater((2 * want) ** (most + 1), 1e-7)

    def test_the_limit(self):
        a, b = q.modes(2, 3)
        c = q.modes(2, 3)[0]
        drive = 2 * (a.a + a.a.dag)
        for why, f in {
            "about 4 here": lambda: a.ket(2) * b.ket(2),
            "levels 0 to 3": lambda: a.ket(4),
            "most=": lambda: a.coherent(2),
            "both states": lambda: a.ket(0) * a.ket(1),
            "about 4 here. Give most=4": lambda: a.a.dag * a.ket(3),
            "photons in q.modes": lambda: a.D(1) * a.ket(0),
            "photons in": lambda: (a.D(1) + a.D(-1)) * a.ket(0),
            "in q.modes": lambda: a.S(1) * a.ket(0),
            "past that number": lambda: q.propagator(q.cos(q.t) * drive, 1) * a.ket(0),
            "most=3 photons": lambda: q.run(drive, 1),
            "most=3 photons in": lambda: q.run(drive, 1, method="jump", noise=a.loss(0.1)),
            "most=3 photons in q": lambda: q.steady(drive, [a.loss(1), b.loss(1)]),
            "most=3": lambda: q.run(0.4 * (a.a * a.a + a.a.dag * a.a.dag), 1),  # it skips a level
            "about 4": lambda: a.ket(3).measure([a.x]),
            "start=q.state": lambda: q.run(a.n, 1, start=(a.ket(1) * b.ket(1)).part(a)),
            "2 modes and": lambda: a.ket(1).wigner(),
            "one q.modes set": lambda: q.op(np.eye(16), a, c),
            "Take it out": lambda: a.ket(1)._to([a], [4]),
            "whole number": lambda: q.modes(2, 0.5),
            "n, the number": lambda: q.modes(0, 1),
            "past the limit": lambda: q.modes(20, 5),
            "moves these energies. Give q.modes a larger most": lambda: q.eig(a.n + b.n + drive / 4, k=3),
        }.items():
            with self.subTest(why):
                self.assertRaisesRegex(PhysicsError, why, f)

    def test_rates_far_apart(self):  # what leaves the fast mode at the limit must not come back in the slow one
        H = lambda a, b: 2.63 * a.n - 4.62 * b.n  # noqa: E731
        for most, hot in ((3, 0.01), (4, 0.1), (2, 0.01)):
            for slow in (1e-3, 1e-8):
                a, b = q.modes(2, most)
                s = q.steady(H(a, b), [a.loss(slow), b.loss(1, thermal=hot)])
                self.assertAlmostEqual(s.mean(a.n), 0, 7)
                self.assertAlmostEqual(s.mean(b.n), hot, delta=2e-4)
        a, b = q.modes(2, 3)
        self.assertRaisesRegex(PhysicsError, "larger most", q.steady, a.n, [b.loss(1), a.gain(1e-9)])
        kick = lambda a, b: q.steady(  # gates in H, which add photons and which do not  # noqa: E731
            a.n - 0.2 * q.exp(0.3j * a.x) - 0.2 * q.exp(-0.3j * a.x) + 0.3 * b.x * q.exp(1j * PI * a.n),
            [a.loss(1), b.loss(1)],
        )
        s, t = kick(*q.modes(2, 7)), kick(c := q.mode(dim=8), d := q.mode(dim=8))
        a, b = s.parts[0].modes
        np.testing.assert_allclose([s.mean(a.n), s.mean(b.n)], [t.mean(c.n), t.mean(d.n)], atol=1e-5)
        a, b = q.modes(2, 3)
        r = q.run(H(a, b), [0, 1e4], noise=[a.loss(1e-6), b.loss(1, thermal=0.01)], start=a.ket(0))
        self.assertAlmostEqual(r.mean(a.n)[-1], 0, 7)


class Everywhere(unittest.TestCase):
    """Two shared modes, next to two free ones, through the rest of qlay."""

    def both(self, f, most=6, atol=1e-8):
        got, want = f(*q.modes(2, most)), f(q.mode(dim=7), q.mode(dim=7))
        np.testing.assert_allclose(got, want, atol=atol)

    def mixed(self, a, b, A):
        hop = a.a.dag * b.a + b.a.dag * a.a
        start = q.exp(-0.5j * hop) * (a.ket(2) * b.ket(1) * A.ket(0))
        H = 0.7 * hop + 0.3 * (A.a.dag * a.a + a.a.dag * A.a)
        return q.run(H, [0, 0.5, 1], noise=[a.loss(0.2), b.loss(0.1)], start=start)

    def test_info(self):
        A = q.qubit()

        def f(a, b):
            s = self.mixed(a, b, A).last
            return [
                info.entropy(s),
                info.entropy(s.part(b)),
                info.mutual(s, a, b),
                info.mutual(s, b, [a, A]),
                info.conditional(s, b, a),
                info.negativity(s.part(b, a), a),
                info.negativity(s, [a, b], log=True),
                np.linalg.eigvalsh(info.transpose(s, b))[0],
                *info.covariance(s).ravel(),
                *info.covariance(s, b.x, A.z).ravel(),
                *info.schmidt(q.swap(a, b, 0.5) * (a.ket(2) * b.ket(1)), b)[:2],
            ]

        self.both(f)
        a, b = q.modes(2, 2)
        s = info.random(a, b)
        self.assertEqual((s.dims, s.part(a).rho.shape), ([6], (3, 3)))

    def test_channel(self):
        A, lose = q.qubit(), [np.diag([1, 0.6**0.5]), np.array([[0, 0.4**0.5], [0, 0]])]

        def f(a, b):
            s = self.mixed(a, b, A).last
            k = 0.5 * a.n  # a phase kick, half of the time
            m = channel.kraus([0.5**0.5 * q.exp(1j * k), 0.5**0.5 * q.exp(-1j * k)])
            return [(m * s).mean(a.a.dag * b.a), (channel.kraus(lose, A) * s).mean(a.n * A.n)]

        self.both(f)
        a, b = q.modes(2, 3)
        hop = a.a.dag * b.a + b.a.dag * a.a
        job = dict(noise=[a.loss(0.3), b.loss(0.1)])
        m, s = q.propagator(hop, 0.5, **job), a.ket(1) * b.ket(2)
        self.assertAlmostEqual((m * s).mean(a.n), q.run(hop, 0.5, start=s, **job).last.mean(a.n), 4)
        self.assertAlmostEqual(channel.process(channel.tomography(lambda s: m * s, a, b), m), 1, 6)
        self.assertAlmostEqual((channel.kraus([np.diag([1, -1, 1, -1])], a) * s).mean(b.n), 2, 9)
        self.assertRaisesRegex(PhysicsError, "total chance", channel.kraus, a.D(0.1))

    def test_optics(self):
        t, w, (a, b) = np.linspace(0, 3, 4), np.linspace(-2, 2, 5), q.modes(2, 6)
        H = (
            lambda a, b: 0.3 * (a + a.dag()) + 0.4 * (a.dag() * b + b.dag() * a) + 0.5 * (a.dag() * a) ** 2
        )  # noqa: E731
        x, y = qt.tensor(qt.destroy(6), qt.qeye(6)), qt.tensor(qt.qeye(6), qt.destroy(6))
        h = 0.3 * (a.a + a.a.dag) + 0.4 * (a.a.dag * b.a + b.a.dag * a.a) + 0.5 * a.n * a.n
        noise = [a.loss(1), b.loss(1)]
        g2 = qt.coherence_function_g2(H(x, y), None, t, [x, y], x)[0]
        np.testing.assert_allclose(optics.g2(h, t, a.a, noise), g2, atol=1e-4)
        light = qt.spectrum(H(x, y), w, [x, y], y.dag(), y)
        np.testing.assert_allclose(optics.spectrum(h, w, b.a, noise), light, atol=1e-6)
        self.assertAlmostEqual(optics.counts(h, noise, noise[1])[0], q.steady(h, noise).mean(b.n), 5)
        c = optics.corr(a.n, t, b.a, right=a.a.dag, start=a.ket(3))
        self.assertEqual(abs(c).max(), 0)
        a, b = q.modes(2, 3)
        h = a.n + 0.5 * (a.a + a.a.dag)
        for f in (
            lambda: optics.g2(h, t, a.a, [a.loss(1), b.loss(1)]),
            lambda: optics.corr(a.n, t, b.a, right=a.a.dag, start=a.ket(3)),
        ):
            self.assertRaisesRegex(PhysicsError, "larger most", f)

    def test_control(self):
        A, (a, b) = q.qubit(), q.modes(2, 6)
        H = A.a.dag * a.a + A.a * a.a.dag
        p = control.pulse(H, [A.x, A.y], a.ket(1) * b.ket(0), t=6, steps=40)
        self.assertGreater(p.fidelity, 0.999)
        self.assertAlmostEqual(q.run(p.H, 6, start=A.ket(0)).mean(a.n)[-1], 1, 2)

    def test_results(self):
        A, (a, b), (c, d) = q.qubit(), q.modes(2, 4, name="c"), (q.mode(dim=6), q.mode(dim=6))
        r, w = self.mixed(a, b, A), self.mixed(c, d, A)
        click = lambda p, n: [q.op(np.diag([1.0] + [0] * n), p), q.op(np.diag([0.0] + [1] * n), p)]  # noqa: E731
        self.assertEqual(r.measure(povm=click(a, 4)), w.measure(povm=click(c, 5)))
        with NamedTemporaryFile(suffix=".npz") as f:
            r.save(f.name)
            back = q.load(f.name)
        (x, y), _ = back.parts[0].modes, self.assertEqual(back.measure(shots=50), r.measure(shots=50))
        self.assertEqual([x.name, y.name, back.parts[0].most], ["c0", "c1", 4])
        np.testing.assert_allclose(back.mean(x.a.dag * y.a), r.mean(a.a.dag * b.a), atol=1e-12)
        m = q.propagator(A.x, 0.3, noise=A.loss(0.5))
        for g in (m * r, m @ r):
            for i, s in enumerate(g.states):
                self.assertAlmostEqual(info.distance(s, m * r.states[i]), 0, 9)
        swept = q.run(A.x * q.sweep([0.3, 0.7]), 1, start=A.ket(0))
        np.testing.assert_allclose((m * swept).mean(A.n)[1, -1], (m * swept[1].last).mean(A.n))

    def test_pictures(self):
        (a, b), A = q.modes(2, 2), q.qubit()
        r = self.mixed(*q.modes(2, 4), A)
        names = lambda ax: [x.get_text() for x in ax.get_xticklabels()]  # noqa: E731
        self.assertEqual(len(r.plot().axes[0].lines), 3)  # n of each mode, and of the qubit
        s = q.swap(a, b, 0.5) * (a.ket(1) * b.ket(1))
        self.assertEqual(names(plot.matrix(s).axes[0]), ["00", "10", "01", "20", "11", "02"])
        c = q.mode(dim=3)
        s = a.ket(2) * c.ket(1) + a.ket(1) * b.ket(1) * c.ket(0)
        ax = plot.schmidt(s, b).axes[0]
        self.assertEqual((ax.get_xlabel(), ax.get_ylabel()), ("level of a, c", "level of b"))
        self.assertEqual(names(ax), ["10", "11", "12", "20", "21", "22"])
        at_ = np.argwhere(abs(ax.collections[0].get_array().reshape(3, 6)) > 0.1).tolist()
        self.assertEqual(at_, [[0, 4], [1, 0]])  # b empty with a at 2 and c at 1, b at 1 with a at 1 and c at 0
        self.assertRaisesRegex(PhysicsError, "not all", plot.schmidt, a.ket(1), [a, b])
        for f in (plot.bars, plot.wigner, plot.husimi):
            f(s, a)
            self.assertRaisesRegex(PhysicsError, "3 parts", f, s)


class Flux(unittest.TestCase):
    def test_everywhere(self):  # a fixed flux is a smaller EJ, also in the other modules
        c, t = q.mode(dim=5), np.linspace(0, 2, 3)

        def f(T):
            H = 0.2 * (T.a * c.a.dag + T.a.dag * c.a)
            s = q.run(T.H + 5.6 * c.n + H, 4, noise=[c.loss(0.1), T.loss(0.05)], start=T.ket(1)).last
            m = q.propagator(T.H, 1, noise=T.loss(0.1))
            x = T.H - 5.8 * T.n + 0.1 * (T.a + T.a.dag)
            return [info.entropy(s), info.negativity(s, T), (m * T.ket(1)).mean(T.n), *optics.g2(x, t, T.a, T.loss(1))]

        np.testing.assert_allclose(
            f(q.transmon(20, 0.25, flux=0.1)), f(q.transmon(20 * np.cos(PI / 10), 0.25)), atol=1e-9
        )
        T = q.transmon(20, 0.25, flux=0.1 * q.sin(q.t), dim=6)
        s, noise = T.ket(0) + T.ket(1), T.loss(0.1)
        self.assertAlmostEqual(
            (q.propagator(T.H, 2, noise=noise) * s).mean(T.charge),
            q.run(T.H, 2, start=s, noise=noise).last.mean(T.charge),
            5,
        )
        self.assertRaisesRegex(PhysicsError, "no steady state", optics.g2, T.H, t, T.a, noise)
        self.assertRaisesRegex(PhysicsError, "stay fixed", control.pulse, T.H, T.charge, T.ket(1), 3)

    def gaps(self, EJ, EC, ng=0, N=40):
        n = np.arange(-N, N + 1)
        e = np.linalg.eigvalsh(np.diag(4 * EC * (n - ng) ** 2) - EJ / 2 * (np.eye(81, k=1) + np.eye(81, k=-1)))
        return e[1:4] - e[0]

    def test_fixed(self):
        f = [0, 0.1, 0.25, 0.3]
        e = q.eig(q.transmon(80, 0.25, flux=f).H, k=4)
        for x, y in zip(f, e):
            np.testing.assert_allclose(y[1:] - y[0], self.gaps(80 * np.cos(np.pi * x), 0.25), atol=1e-8)
        with self.assertWarnsRegex(UserWarning, "EJ/EC"):
            q.transmon(20, 0.25, flux=0.5)
        self.assertRaisesRegex(PhysicsError, "no unit", q.transmon, 20, 0.25, flux=1 * q.GHz)

    def test_moving(self):
        for ng in (0, 0.3):  # the levels at each flux, from H(t) on the levels of flux 0
            T = q.transmon(50, 0.25, ng=ng, flux=q.t, dim=20)
            for f in (0, 0.1, -0.2, 0.3, 0.4):
                e = np.linalg.eigvalsh(q.low.mat(T.H, [T], [20], f))
                np.testing.assert_allclose(e[1:4] - e[0], self.gaps(50 * np.cos(np.pi * f), 0.25, ng), atol=1e-5)

    def test_run(self):
        # a slow swing to flux 0.2 and back, in GHz, against the same H in the charge basis
        n, T = np.arange(-15, 16), q.transmon(20 * q.GHz, 0.25 * q.GHz, flux=0.2 * q.gauss(5 * q.ns, 1 * q.ns))
        hop, w = (np.eye(31, k=1) + np.eye(31, k=-1)) / 2, 2 * PI
        H0, H1 = qt.Qobj(np.diag(w * n**2.0)), qt.Qobj(-20 * w * hop)
        e, v = (H0 + H1).eigenstates(eigvals=2)
        c = lambda t: np.cos(0.2 * PI * np.exp(-((t - 5) ** 2) / 2))  # noqa: E731
        opts = {"atol": 1e-10, "rtol": 1e-9, "nsteps": 10**6}
        want = qt.sesolve([H0, [H1, c]], (v[0] + v[1]).unit(), [0, 10], options=opts).states[-1]
        s = q.run(T.H, [0, 10] * q.ns, start=T.ket(0) + T.ket(1)).last.v[:, 0]
        turn = np.vdot(v[0].full(), want.full()) / np.vdot(v[1].full(), want.full())  # the phase the swing gives
        self.assertLess(abs(s[0] / s[1] - turn), 2e-3)  # no sign of a level matters: evenness keeps 0 and 1 apart
        self.assertAlmostEqual(abs(s[0]) ** 2, abs(np.vdot(v[0].full(), want.full())) ** 2, 3)

    def test_refused(self):
        T = q.transmon(50, 0.25, flux=0.5 * q.sin(q.t))
        self.assertRaisesRegex(PhysicsError, r"flux of T reaches 0\.3.* at t = .*dim=20", q.run, T.H, 3)
        q.run(T.H, 0.5)
        q.run(q.transmon(50, 0.25, flux=0.5 * q.sin(q.t), dim=25).H, 1.5)
        amps = q.transmon([50, 60], 0.25, flux=0.2 * q.gauss(1, 0.3))
        r = q.run(amps.H, 2, start=amps.ket(1))
        one = q.transmon(60, 0.25, flux=0.2 * q.gauss(1, 0.3))
        np.testing.assert_allclose(
            r[1].last.mean(amps.n), q.run(one.H, 2, start=one.ket(1)).last.mean(one.n), atol=1e-6
        )


if __name__ == "__main__":
    unittest.main()
