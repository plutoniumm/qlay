"""qlay.channel against QuTiP, exact answers and q.run. QuTiP stacks columns: docs/guide/channel.md has the change."""

import pickle
import re
import sys
import time
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import qutip as qt
from qutip.core.qobj import to_tensor_rep

import qlay as q
from qlay import PhysicsError, channel, spins

PAGE = Path(__file__).parent.parent / "docs" / "guide" / "channel.md"
A, B, C = q.qubit("A"), q.qubit("B"), q.qubit("C")
X, Y, Z = (o.matrix() for o in (A.x, A.y, A.z))
I = np.eye(2)


def flip(x):
    """The other order of each index pair: from rows to columns, as QuTiP has it, and back."""
    D = round(len(x) ** 0.5)
    return x.reshape(D, D, D, D).transpose(1, 0, 3, 2).reshape(D * D, D * D)


def sup(m):
    """A Map on qubits as a QuTiP super."""
    return qt.kraus_to_super([qt.Qobj(k, dims=[[2] * len(m.parts)] * 2) for k in m.kraus])


def gate(th, *parts):
    return channel.kraus([np.diag(np.exp(1j * np.array(th)))], *parts)


class Channel(unittest.TestCase):
    def near(self, a, b, tol=1e-9):
        np.testing.assert_allclose(a, b, atol=tol, rtol=0)

    def no(self, words, f, *args, **kw):
        self.assertRaisesRegex(PhysicsError, words, f, *args, **kw)

    def test_propagator(self):
        H = 0.5 * A.x + 0.3 * A.z * B.z + 0.2 * B.y
        noise = [A.loss(0.3, thermal=0.2), B.dephase(0.1), q.jump(A.a * B.a, 0.4)]
        m = q.propagator(H, 1.3, noise=noise, tol=1e-8)
        self.assertEqual((m.parts, m.dims), ((A, B), [2, 2]))
        a, i, n = qt.Qobj(A.a.matrix()), qt.qeye(2), qt.Qobj(A.n.matrix())
        x, y, z = qt.sigmax(), qt.sigmay(), qt.sigmaz()
        h = 0.5 * x & i
        h = h + 0.3 * (z & z) + 0.2 * (i & y)
        c = [0.36**0.5 * (a & i), 0.06**0.5 * (a.dag() & i), 0.2**0.5 * (i & n), 0.4**0.5 * (a & a)]
        L = qt.liouvillian(h, c)
        self.near(flip(m.super), (1.3 * L).expm().full(), 1e-7)
        self.near(flip(channel.liouvillian(H, noise)), L.full(), 1e-12)
        self.near(flip(channel.liouvillian(0, noise)), sum(qt.lindblad_dissipator(o) for o in c).full(), 1e-12)
        self.near((m**0).super, np.eye(16))
        self.near((m * m).super, q.propagator(H, 2.6, noise=noise, tol=1e-8).super, 1e-7)
        self.near((m**3).super, np.linalg.matrix_power(m.super, 3))
        self.near(sum(k.conj().T @ k for k in m.kraus), np.eye(4), 1e-14)
        one = q.propagator(0, 0, noise=A.loss(1))  # no time at all
        self.near(one.kraus, [np.eye(2)])
        self.assertIsInstance(q.propagator(H, 1), q.op(I, A).__class__)  # no noise: a gate, as before
        self.assertIsInstance(q.propagator(H, 1, noise=[]), q.op(I, A).__class__)

    def test_moving(self):  # H and noise that change with time, and units
        pulse = q.gauss(50 * q.ns, 10 * q.ns) * 5 * q.MHz
        H, w = 1 * q.MHz * A.n + pulse * A.x, [A.noise(1 * q.us, 0.5 * q.us), A.dephase(pulse)]
        m = q.propagator(H, 0.1 * q.us, noise=w, tol=1e-6)
        for s in (A.ket(0), A.h * A.ket(0), A.thermal(0.3), A.rx([0.1, 1, 2]) * A.ket(0)):
            r = q.run(H, [0, 0.1] * q.us, start=s, noise=w, tol=1e-6).last
            self.near((m * s).rho, r.rho, 1e-5)
            self.assertIs((m * s).axis, s.axis)
        L = channel.liouvillian(1 * q.MHz * A.x, A.loss(1 / q.us))
        self.near(L * (1 * q.ns), channel.liouvillian(2e-3 * np.pi * A.x, A.loss(1e-3)))
        self.near(channel.liouvillian(0, A.loss(2 / q.us)) * (1 * q.us), channel.liouvillian(0, A.loss(2)))

    def test_weak_noise(self):  # 1 - F is what people read from a map, so noise far below tol is in it
        loss = lambda kt: ((1 + np.exp(-kt / 2)) / 2) ** 2  # the process fidelity, when H leaves the levels alone
        H, t, w = np.pi * 4e8 * q.MHz * A.z, 10 * q.us, A.dephase(1 / (1000 * q.ms))  # at the frequency of light
        for x in (
            channel.fidelity(q.propagator(0, t, noise=w)),
            channel.fidelity(q.propagator(H, t, noise=w), q.propagator(H, t)),
        ):
            self.assertAlmostEqual((1 - x) / (1e-5 / 3), 1, 4)
        H = np.pi / 4 * A.z * B.z
        m = q.propagator(H, 1, noise=[A.loss(1e-5), B.loss(1e-5)])
        self.assertAlmostEqual((1 - channel.process(m, q.propagator(H, 1))) / (1 - loss(1e-5) ** 2), 1, 5)
        pulse = q.gauss(5, 1) * A.z
        for k in (1e-7, 1e-9):
            m = q.propagator(pulse, 10, noise=A.loss(k))
            self.assertAlmostEqual((1 - channel.process(m, q.propagator(pulse, 10))) / (1 - loss(10 * k)), 1, 3)
        m = q.propagator(0, 1 * q.ns, noise=A.loss(1 / (100 * q.us)))
        self.assertAlmostEqual((m**100000 * A.ket(1)).mean(A.n), np.exp(-1), 8)

    def test_both_ways(self):  # the table and the run give one answer, and the table is fast
        c = q.mode(dim=5)
        for H, w in (
            (0.3 * c.n * c.n + 0.2 * A.z * c.n + 0.4 * A.x, [c.loss(0.3), c.dephase(0.2), A.dephase(0.1)]),
            (0.7 * A.x * B.x, [A.loss(0.3), B.loss(0.1, thermal=0.5)]),
        ):
            m = q.propagator(H, 1.5, noise=w)
            with patch.object(channel, "BIG", 0):
                self.near(q.propagator(H, 1.5, noise=w).super, m.super, 1e-8)
                self.near([x.super for x in q.propagator(H, [0, 1.5], noise=w)], [(m**0).super, m.super], 1e-8)
        c, t = q.mode(dim=20), time.perf_counter()
        m = q.propagator(c.n, 1, noise=c.dephase(0.1))
        self.assertLess(time.perf_counter() - t, 1)  # 0.01 s
        n = np.subtract.outer(np.arange(20), np.arange(20))
        self.near(np.diag(m.super).reshape(20, 20), np.exp(-1j * n - 0.1 * n**2))

    def test_alike(self):  # spins.many gives the numbers of the N qubits it stands for
        S, Q = spins.many(3), [q.qubit() for _ in range(3)]
        jx, a = sum(p.x for p in Q) / 2, sum(p.a for p in Q)
        g, u = q.propagator(S.jx, 1), q.propagator(jx, 1)
        self.assertAlmostEqual(channel.fidelity(g), 0.51716, 5)
        for f in (1, q.gauss(0.5, 0.2)):
            m = q.propagator(f * S.jx, 1, noise=S.loss(0.3, shared=True))
            n = q.propagator(f * jx, 1, noise=q.jump(a, 0.3))
            self.assertAlmostEqual(channel.process(m), channel.process(n), 8)
            self.assertAlmostEqual(channel.fidelity(m, g), channel.fidelity(n, u), 8)
            self.assertAlmostEqual(channel.unitarity(m), channel.unitarity(n), 8)
            self.no("one j to another", q.propagator, f * S.jx, 1, noise=S.loss(0.3))
        self.no("one j to another", channel.random, S)
        self.no("superposition", channel.tomography, lambda s: s, S)

    def test_times(self):  # a list of times gives a list, from the first time on, in one pass
        core, t = sys.modules["qlay.run"]._core, np.array([0.5, 0.8, 1.7, 3])
        x, z, lower = qt.sigmax(), qt.sigmaz(), qt.Qobj(A.a.matrix())
        wave = lambda t: np.cos(2 * t)  # noqa: E731
        for H, h in ((0.5 * A.z + A.x, 0.5 * z + x), (0.5 * A.z + q.cos(2 * q.t) * A.x, [0.5 * z, [x, wave]])):
            tight = {"atol": 1e-12, "rtol": 1e-12}
            with patch.object(core, "flow", wraps=core.flow) as flow:
                gates, maps = q.propagator(H, t), q.propagator(H, t, noise=A.loss(0.3))
                gates = [g.matrix() for g in gates]
            self.assertEqual(flow.call_count, 2 * isinstance(h, list))
            self.near(gates, [u.full() for u in qt.propagator(h, t, options=tight)], 1e-7)
            right = qt.propagator(h, t, [0.3**0.5 * lower], options=tight)
            self.near([flip(m.super) for m in maps], [u.full() for u in right], 1e-7)
            self.near(maps[0].super, np.eye(4), 1e-12)
            one = q.propagator(H, t[:1]) + q.propagator(H, t[:1], noise=A.loss(0.3))
            self.assertEqual(len(one), 2)
            self.near(one[0].matrix(), I, 1e-9)
        g = q.propagator(H, t)[2]
        self.near(pickle.loads(pickle.dumps(g)).matrix(), g.matrix())
        c, f = q.mode(), q.sin(q.t)  # a mode finds its size, and units
        psi = c.coherent(1)
        for g, at in zip(q.propagator(f * c.x, [-1, 0, 2]), (-1, 0, 2)):
            self.near((g * psi).mean(c.p), q.run(f * c.x, [-1, at + (at < 0) * 1e-9], start=psi).last.mean(c.p), 1e-4)
        for H in (1 * q.MHz * A.x, 1 * q.MHz * q.cos(3 * q.MHz * q.t) * A.x):
            for w in (None, A.loss(1 / q.us)):
                late, end = q.propagator(H, [0, 0.1, 0.3] * q.us, noise=w)[2], q.propagator(H, 0.3 * q.us, noise=w)
                self.near((late * A.ket(0)).rho, (end * A.ket(0)).rho, 1e-7)

    def test_lindblad(self):
        rng = np.random.default_rng(1)
        any_ = lambda: rng.normal(size=(4, 8)).view(complex)  # noqa: E731
        h, t = any_(), np.linspace(0, 1, 5)
        two = [[2, 2], [2, 2]]
        L = qt.liouvillian(qt.Qobj(h + h.conj().T, dims=two), [qt.Qobj(0.4 * any_(), dims=two) for _ in range(3)])
        H, w = channel.lindblad(flip(L.full()), A, B)  # QuTiP's own superoperator
        self.near(flip(channel.liouvillian(H, w)), L.full(), 1e-12)
        ops = np.array([o.matrix() for o in w])
        size = np.einsum("kij,lij->kl", ops.conj(), ops)
        self.near(size, np.diag(np.sort(np.diag(size).real)[::-1]), 1e-12)
        self.near([np.trace(o) for o in (H.matrix(), *ops)], np.zeros(len(ops) + 1), 1e-12)
        start = A.h * A.ket(0) * B.ket(1)
        right = qt.mesolve(L, qt.Qobj(start.rho, dims=two), t, options={"atol": 1e-12, "rtol": 1e-10})
        self.near(q.run(H, t, start=start, noise=w, tol=1e-7).last.rho, right.states[-1].full(), 1e-6)
        self.near(q.steady(H, w, tol=1e-8).rho, qt.steadystate(L).full(), 1e-7)
        H, w = channel.lindblad(channel.liouvillian(1 * q.MHz * A.z, [A.loss(2 / q.us), A.dephase(3 / q.us)]), A)
        self.near(H.matrix() / q.MHz, Z)  # the same pieces again, with their units, the fastest first
        self.near(w[0].matrix() ** 2 * q.us, 1.5 * I)
        self.near(w[1].matrix() ** 2 * q.us, 2 * A.a.matrix())
        f, g, S, (a, b) = q.fermion(), q.fermion(), spins.many(3), q.modes(2, 2)
        for H, w, *parts in (
            (f.a.dag * g.a + g.a.dag * f.a, [f.loss(0.3), g.dephase(0.3)], f, g),
            (S.jx, S.loss(0.2) + S.dephase(0.1), S),
            (a.a.dag * b.a + b.a.dag * a.a, a.loss(0.3), a, b),
            (0, A.loss(1), A),
            (A.x, None, A),
            (0 * A.x, None, A),
        ):
            x = channel.liouvillian(H, w)
            H, w = channel.lindblad(x, *parts)
            self.near(channel.liouvillian(H, w), x, 1e-12)
        H, w, s = f.a.dag * g.a + g.a.dag * f.a, [f.loss(0.3), g.dephase(0.3)], f.ket(1) * g.ket(0)
        H2, w2 = channel.lindblad(channel.liouvillian(H, w), f, g)
        self.near(*(q.run(h, 1, start=s, noise=n, tol=1e-7).last.rho for h, n in ((H, w), (H2, w2))), 1e-6)
        fast = 2e10 * A.z + A.x  # weak noise beside a fast H
        H, w = channel.lindblad(channel.liouvillian(fast, A.loss(1)), A)
        self.assertEqual(len(w), 1)
        self.near(w[0].matrix(), A.a.matrix(), 1e-4)
        x = channel.liouvillian(A.x, A.loss(1))
        self.no("total chance", channel.lindblad, x + 0.1 * np.eye(4), A)
        self.no("mirror", channel.lindblad, 1j * channel.liouvillian(0, A.loss(1)), A)
        self.no("rate below 0, -1,.*bath.run", channel.lindblad, x - channel.liouvillian(0, A.dephase(1)), A)
        self.no(r"shape \(16, 16\)", channel.lindblad, x, A, B)
        self.no("table of rates", channel.lindblad, x * q.us, A)
        self.no(r"give x.full\(\)", channel.lindblad, L, A, B)

    def test_one_part_of_many(self):  # against q.run on all of it, parts in any order
        S, d, c = q.spin(1), q.qudit(3), q.mode(dim=4)
        H = 0.4 * A.x * S.jz + 0.2 * c.n * c.n * A.z
        w = [c.loss(0.3), q.jump(S.jm, 0.2), A.dephase(0.1)]
        m = q.propagator(H, 2, noise=w, tol=1e-8)
        s = S.ket(0) * (c.ket(3) + c.ket(1)) * d.ket(1) * A.ket(1)
        s = q.run(0.5 * (d.a.dag * A.a + d.a * A.a.dag) * (1 + S.jx), 1, start=s, noise=d.loss(0.1)).last  # mixed, tied
        s = q.cx(A, B) * A.h * (s * B.ket(0))
        out, r = m * s, q.run(H, 2, start=s, noise=w, tol=1e-8).last
        self.assertEqual(out.parts, s.parts)
        self.near(out.rho, r.part(*s.parts).rho, 1e-6)
        self.assertLessEqual(out.v.shape[1], len(out.v))

    def test_fermions(self):
        f = [q.fermion(x) for x in "abcd"]
        hop = lambda i, j: f[i].a.dag * f[j].a + f[j].a.dag * f[i].a  # noqa: E731
        s = f[0].ket(1) * f[2].ket(1) * f[3].ket(0)
        s = q.run(hop(0, 1) + 0.7 * hop(1, 2) + 0.4 * hop(2, 3), 1.1, start=s).last
        for H, w in ((0.6 * hop(3, 1), f[3].loss(0.5)), (0.3 * f[2].n, f[2].loss(0.4, thermal=0.2))):
            m = q.propagator(H, 1.4, noise=w, tol=1e-8)
            r = q.run(H, 1.4, start=s, noise=w, tol=1e-8).last
            self.near((m * s).rho, r.part(*s.parts).rho, 1e-6)
            two = m * q.propagator(hop(0, 3), 0.5)  # a map after a gate that shares one part with it
            self.near((two * s).rho, (m * (q.propagator(hop(0, 3), 0.5) * s)).rho, 1e-8)
        mix = channel.kraus(q.qubit().h)
        self.no("even and an odd", channel.random, f[0])
        for how in ("kraus", "choi", "super"):
            self.no("even and an odd", getattr(channel, how), getattr(mix, how), f[0])
        one = channel.kraus([0.6 * (f[0].a + f[0].a.dag), 0.8 * np.eye(2)], f[0])  # one odd, one even: two outcomes
        self.assertEqual(one.kraus.shape, (2, 2, 2))

    def test_orders(self):  # each table by its own definition, and QuTiP's after the change the page gives
        P = [I, X, Y, Z]
        for n, parts in ((1, [A]), (2, [A, B])):
            D, m = 2**n, channel.random(*parts, rank=3, seed=n)
            rho = channel.random(*parts, seed=5).stinespring[:D, :1]
            rho = rho @ rho.conj().T / np.vdot(rho, rho).real
            out = sum(k @ rho @ k.conj().T for k in m.kraus)
            self.near((m * q.state(rho, *parts)).rho, out)
            self.near((m.super @ rho.ravel()).reshape(D, D), out)
            self.near(np.einsum("aibj,ij->ab", m.choi.reshape([D] * 4), rho), out)
            ps = P if n == 1 else [np.kron(a, b) for a in P for b in P]
            self.near(sum(m.chi[i, j] * ps[i] @ rho @ ps[j] for i in range(D * D) for j in range(D * D)), out)
            r = [np.trace(p @ rho).real for p in ps]
            self.near(m.pauli @ r, [np.trace(p @ out).real for p in ps])
            w = m.stinespring
            self.near(w.conj().T @ w, np.eye(D))
            self.near(np.einsum("akbk->ab", (w @ rho @ w.conj().T).reshape(D, 3, D, 3)), out)
            S = sup(m)
            y = np.diag([(-1) ** (f"{np.base_repr(i, 4)}".count("2")) for i in range(D * D)])  # QuTiP turns Y over
            self.near(flip(m.super), S.full())
            self.near(flip(m.choi), qt.to_choi(S).full())
            self.near(D * D * y @ m.chi @ y, qt.to_chi(S).full())
            self.near(y @ m.pauli @ y, qt.to_superpauli(S).full())
            self.near(m.chi.T, qt.qpt(S, [[qt.qeye(2), qt.sigmax(), qt.sigmay(), qt.sigmaz()]] * n))
            v = qt.to_stinespring(S)[0].full()
            self.near(np.einsum("akbk->ab", (v @ rho @ v.conj().T).reshape(D, 3, D, 3)), out)
            for how in ("choi", "super", "pauli", "kraus"):
                again = getattr(channel, how)(getattr(m, how), *parts)
                self.near(again.super, m.super)
                self.assertEqual(again.v.shape, m.v.shape)
        s = channel.kraus(A.s)
        self.near(s.pauli[:, 1], [0, 0, 1, 0], 1e-12)  # the S gate takes X to Y

    def test_tables(self):  # the rest of the page's list
        a, b = (channel.random(A, rank=1, seed=i).kraus[0] for i in (2, 3))
        m = channel.random(A, seed=1)
        u, v, S = qt.Qobj(a), qt.Qobj(b), sup(m)
        self.near(flip(np.kron(a, I)), qt.spre(u).full())
        self.near(flip(np.kron(I, b.T)), qt.spost(v).full())
        self.near(flip(np.kron(a, b.T)), qt.sprepost(u, v).full())
        self.near(flip(np.kron(a, I) - np.kron(I, a.T)), qt.spre(u).full() - qt.spost(u).full())
        self.near(m.super.reshape(m.dims * 4), to_tensor_rep(S))
        two = channel.random(A, B, seed=4)
        self.near(two.super.reshape(two.dims * 4), to_tensor_rep(sup(two)))
        self.near(a.T.ravel(), qt.operator_to_vector(u).full()[:, 0])
        self.near(channel.pauli(m.pauli, A).super, m.super)

    def test_maps_together(self):
        m, n = channel.random(A, seed=1), channel.random(B, A, rank=2, seed=2)
        s = channel.random(A, B, seed=3) * (A.ket(1) * B.ket(0))
        self.near(((m * n) * s).rho, (m * (n * s)).rho)
        self.near(((n * m) * s).rho, (n * (m * s)).rho)
        self.near(((A.h * m) * s).rho, (A.h * (m * s)).rho)
        self.near(((m * q.cx(A, B)) * s).rho, (m * (q.cx(A, B) * s)).rho)
        two = m * channel.random(C, seed=4)  # other parts: side by side
        self.assertEqual(two.parts, (A, C))
        self.near(two.pauli, np.kron(m.pauli, channel.random(C, seed=4).pauli))
        self.near(two.super, qt_join(m, channel.random(C, seed=4)))
        for f in (lambda: 0.5 * m + 0.5 * n, lambda: m + n, lambda: sum([m, n]), lambda: m / 2, lambda: [1, 2] * m):
            self.no("not added.*channel.super", f)
        r = q.run(A.x, [0, 1, 2], start=A.ket(0), noise=A.loss(0.1))
        self.near((m * r).mean(A.n)[-1], (m * r.last).mean(A.n))
        self.no("has no A", lambda: m * B.ket(0))
        self.no("A map goes first", lambda: A.ket(0) * m)

    def test_numbers(self):
        for parts in ([A], [A, B]):
            m, n = channel.random(*parts, rank=2, seed=1), channel.random(*parts, seed=2)
            u = channel.random(*parts, rank=1, seed=3)
            U = q.op(u.kraus[0], *parts)
            S, T, V = sup(m), sup(n), qt.Qobj(u.kraus[0], dims=[[2] * len(parts)] * 2)
            self.assertAlmostEqual(channel.fidelity(m, U), qt.average_gate_fidelity(S, V))
            self.assertAlmostEqual(channel.fidelity(m), qt.average_gate_fidelity(S))
            self.assertAlmostEqual(channel.process(m, U), qt.process_fidelity(S, V))
            self.assertAlmostEqual(channel.process(m), qt.process_fidelity(S))
            self.assertAlmostEqual(channel.process(m, n), qt.process_fidelity(S, T))
            self.assertAlmostEqual(channel.unitarity(m), qt.unitarity(S))
            self.assertAlmostEqual(channel.unitarity(U), 1)
        self.assertAlmostEqual(channel.fidelity(q.cx(A, B), q.cx(B, A)), qt.average_gate_fidelity(*self.two()))
        half = q.propagator(0, 1, noise=A.loss(0.1), tol=1e-8)  # beside a part it leaves alone
        self.assertAlmostEqual(channel.process(half * B.x, B.x), channel.process(half))
        d = q.qudit(3)
        self.assertAlmostEqual(channel.unitarity(channel.kraus(q.op(np.eye(3)[[1, 2, 0]], d))), 1)
        self.no("noise", channel.fidelity, m, n)
        self.no("different parts.*re-ran", channel.process, channel.random(A), q.qubit().x)
        self.no("map or a gate", channel.process, I)

    @staticmethod
    def two():
        g = q.cx(B, A)
        back = np.eye(4)[[0, 2, 1, 3]]
        return [qt.Qobj(x, dims=[[2, 2]] * 2) for x in (q.cx(A, B).matrix(), back @ g.matrix() @ back)]

    def test_distance(self):
        for th in ([0, 0.5], [0, 3], [0, np.pi], [0, 0.3, 0.6, 0.9], [0, 0.1, 0.2, 3], [0, 2, 4, 5], [0, 0, 1e-5, 0]):
            parts = [A] if len(th) == 2 else [A, B]
            p = np.sort(th)
            gap = max(np.append(np.diff(p), p[0] + 2 * np.pi - p[-1]))  # how far the phases stay from all around
            exact = 2.0 if gap <= np.pi else 2 * abs(np.sin(gap / 2))
            g = channel.random(*parts, rank=1, seed=len(th))  # the same gate on both sides changes nothing
            self.assertAlmostEqual(channel.distance(g * gate(th, *parts), g) / exact, 1, 6)
        for p in (0.01, 0.5, 1):
            for parts in ([A], [A, B], [A, B, C]):
                D = 2 ** len(parts)
                m = channel.pauli(np.diag([1] + [1 - p] * (D * D - 1)), *parts)
                self.assertAlmostEqual(channel.distance(m, gate(np.zeros(D), *parts)), 2 * p * (1 - D**-2), 6)
        rng = np.random.default_rng(0)
        for k in range(12):  # no state does better, and the best one of many comes close
            parts = [A] if k % 2 else [A, B]
            m, n = (channel.random(*parts, rank=1 + (k + i) % 4, seed=k + 50 * i) for i in (0, 1))
            D, d = 2 ** len(parts), channel.distance(m, n)
            J, best = (m.choi - n.choi).reshape([D] * 4), 0
            for _ in range(300):
                x = rng.normal(size=(D, 2 * D)).view(complex)
                x = x / np.linalg.norm(x)
                out = np.einsum("aibj,ik,jl->akbl", J, x, x.conj()).reshape(D * D, -1)
                best = max(best, abs(np.linalg.eigvalsh(out)).sum())
            self.assertLess(best, d + 1e-9)
            self.assertGreater(best, (0.95 if D == 2 else 0.8) * d)
        self.assertEqual(channel.distance(m, m), 0)
        loss = [q.propagator(0, 1, noise=A.loss(k), tol=1e-9) for k in (0.3, 0.3001)]
        self.assertAlmostEqual(channel.distance(*loss) / (2 * (np.exp(-0.3) - np.exp(-0.3001))), 1, 3)

    def test_tomography(self):
        H, w = 0.3 * A.x * B.x + 0.1 * A.z, [A.loss(0.2), B.dephase(0.3)]
        m = q.propagator(H, 1, noise=w, tol=1e-7)
        t = channel.tomography(lambda s: q.run(H, [0, 1], start=s, noise=w, tol=1e-7), A, B)
        self.near(t.super, m.super, 1e-5)
        env = lambda s: q.run(0.8 * A.x * C.x, [0, 1], start=s * C.ket(0)).last  # noqa: E731  C is the outside world
        c, s = np.cos(0.8), np.sin(0.8)
        self.near(channel.tomography(env, A).super, channel.kraus([c * A.x * A.x, s * A.x]).super, 1e-5)
        self.near(channel.tomography(lambda s: A.h * s, A).super, channel.kraus(A.h).super, 1e-9)
        self.no("no map.*picks one outcome", channel.tomography, lambda s: (A.z + 1.1) * s, A)
        self.no("gives one State", channel.tomography, lambda s: s.rho, A)

    def test_random_and_cliffords(self):
        d = q.qudit(3)
        m = channel.random(A, d, rank=4, seed=7)
        self.assertEqual(m.kraus.shape, (4, 6, 6))
        self.near(sum(k.conj().T @ k for k in m.kraus), np.eye(6))
        self.near(m.super, channel.random(A, d, rank=4, seed=7).super, 0)
        self.assertEqual(channel.random(A).kraus.shape, (4, 2, 2))
        mean = sum(channel.random(A, seed=i).pauli for i in range(400)) / 400
        self.near(mean, np.diag([1, 0, 0, 0]), 0.06)
        g = [x.matrix() for x in channel.cliffords(A)]
        self.assertEqual(len(g), 24)
        for x in qt.gates.qubit_clifford_group():
            self.assertEqual(sum(abs(abs(np.trace(x.full().conj().T @ y)) - 2) < 1e-9 for y in g), 1)
        self.near(g[0], I)

    def test_refused(self):
        turn = np.eye(4)[[0, 2, 1, 3]]  # the transpose: each state stays a state, half of a pair does not
        self.no("negative chance", channel.super, turn, A)
        self.no("negative chance", channel.pauli, np.diag([1, 1, -1, 1]), A)
        self.no("total chance", channel.super, 0.9 * np.eye(4), A)
        self.no("total chance", channel.kraus, [A.a], A)
        loss = channel.kraus([A.a * 0.6, A.x * A.x - 0.2 * A.n], A)
        self.no("order QuTiP uses", channel.choi, flip(loss.choi), A)
        self.no("mirror", channel.choi, loss.choi + 0.1j * np.eye(4), A)
        self.no(r"shape \(4, 4\), you gave \(2, 2\)", channel.choi, I, A)
        self.no("shape", channel.kraus, [np.eye(3)], A)
        self.no("none", channel.kraus, [], A)
        self.no("same length", channel.kraus, [[[1, 0], [0]]], A)
        self.no("array of numbers", channel.choi, "abc", A)
        self.no(r"m \* state", channel.kraus, A.ket(0), A)
        self.no(r"give x.full\(\)", channel.kraus, [qt.sigmax()], A)
        self.no("one at a time.*for x in angles", channel.fidelity, A.rx([0.1, 0.2]), A.x)
        self.no("NaN", channel.kraus, [I * np.nan], A)
        self.no("Say which parts", channel.choi, np.eye(4))
        self.no("twice", channel.random, A, A)
        self.no("two levels", lambda: channel.random(q.qudit(3)).pauli)
        self.no("whole number", lambda: channel.random(A) ** -1)
        self.no("rank", channel.random, A, rank=5)
        self.no("one qubit", channel.cliffords, q.mode())
        c = q.mode()
        self.no("dim=10", q.propagator, c.n, 1, noise=c.loss(1))
        self.no("dim=10", channel.liouvillian, c.n, c.loss(1))
        c = q.mode(dim=5)
        for f in (1, 1e-9, q.cos(q.t)):  # however weak
            self.no("lifts a mode past", q.propagator, f * (c.a + c.a.dag), 1, noise=c.loss(1))
        self.no("undone", q.propagator, A.z, -1, noise=A.loss(1))
        self.no("no lists", q.propagator, A.z, 1, noise=A.loss([1, 2]))
        self.no("no lists", q.propagator, [1, 2] * A.z, 1)
        self.no("Times must rise", q.propagator, A.z, [2, 1], noise=A.loss(1))
        self.no("fewer times", q.propagator, A.z, np.arange(2**25), noise=A.loss(1))
        c = q.qudit(32)
        self.no("and 1 GB is the most.*fewer times", q.propagator, q.cos(q.t) * c.n, np.arange(100), noise=c.loss(1))
        self.no("no lists", channel.liouvillian, [1, 2] * A.z)
        self.no("re-ran", q.propagator, A.z, 1, noise=B.loss(1))
        self.no("real energies", q.propagator, A.a, 1, noise=A.loss(1))
        self.no("unit", q.propagator, q.GHz * A.z, 1, noise=A.loss(1))
        self.no("tol", q.propagator, A.z, 1, tol=0)
        self.no("stay fixed", channel.liouvillian, q.cos(q.t) * A.z)
        self.no("GB", channel.liouvillian, q.mode(dim=100).n)
        many = [q.qubit() for _ in range(7)]
        self.no("GB", q.propagator, sum(p.x for p in many), 1, noise=many[0].loss(1))

    def test_page(self):  # every example prints what the page says, and every name has one
        text = PAGE.read_text()
        for name in channel.__all__:
            self.assertIn(name, text)
        for code in re.findall(r"```python run\n(.*?)```", text, re.S):
            code, said = code.split("# prints\n")
            got = StringIO()
            with redirect_stdout(got):
                exec(code, {})
            self.assertEqual(got.getvalue().strip(), re.sub("^# ?", "", said, flags=re.M).strip(), code)


def qt_join(m, n):
    """QuTiP's super_tensor in qlay's order."""
    return flip(qt.super_tensor(sup(m), sup(n)).full())


if __name__ == "__main__":
    unittest.main()
