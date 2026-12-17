import pickle
import re
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import qutip
from qutip import piqs

import qlay as q
from qlay import PhysicsError, info, spins
from qlay.low import mat
from qlay.state import State

PAGE = Path(__file__).parent.parent / "docs" / "guide" / "spins.md"
KINDS = ("loss", "gain", "dephase")
ALL = dict(loss=0.3, gain=0.11, dephase=0.17)


def qubits(N):
    """N real qubits, and the sums over them of x/2, y/2, z/2, n and a as matrices."""
    A = [q.qubit() for _ in range(N)]
    return A, [
        mat(sum(f(x) for x in A), A, [2] * N)
        for f in (lambda x: x.x / 2, lambda x: x.y / 2, lambda x: x.z / 2, lambda x: x.n, lambda x: x.a)
    ]


def copies(N):
    """For each level (j, m) of many(N), all its copies among N qubits: (2^N, number of copies)."""
    S, (_, (jx, jy, jz, _, a)) = spins.many(N), qubits(N)
    e, u = np.linalg.eigh(10 * (jx @ jx + jy @ jy + jz @ jz) + jz)
    out = []
    for j, m in zip(S.j, S.m):
        low = a.conj().T @ out[-1] / np.sqrt(j * (j + 1) - m * (m + 1)) if m < j else None
        out.append(u[:, abs(e - 10 * j * (j + 1) - j) < 1e-6] if low is None else low)
    return S, out


def noise(rho, Ls):
    """sum_L of L rho L-dagger - {L-dagger L, rho}/2"""
    g = sum(L.conj().T @ L for L in Ls)
    return sum(L @ rho @ L.conj().T for L in Ls) - (g @ rho + rho @ g) / 2


def turn(N):
    """Level i here is level turn(N)[i] of PIQS, where m = +j is all up."""
    S = spins.many(N)
    return np.array([np.flatnonzero((S.j == j) & (S.m == -m))[0] for j, m in zip(S.j, S.m)])


class Spins(unittest.TestCase):
    def test_proof(self):
        """On every swap-symmetric state, noise on the levels is the same noise on N real qubits."""
        for N in (1, 2, 3, 4, 5):
            S, E = copies(N)
            np.testing.assert_array_equal([x.shape[1] for x in E], S.copies)
            A, sums = qubits(N)
            for o, full in zip((S.jx, S.jy, S.jz, S.n, S.a), sums):  # each operator is the sum over N qubits
                o = o.matrix()
                for i, x in enumerate(E):
                    np.testing.assert_allclose(
                        full @ x, sum(o[k, i] * E[k] for k in np.flatnonzero(o[:, i])) + 0 * x, atol=1e-12
                    )
            one = [(S.jz, None, None)]
            for kind in KINDS:
                alone = [L.matrix() for L in getattr(S, kind)(0.7)], [
                    mat(L, A, [2] * N) for x in A for L in getattr(x, kind)(0.7)
                ]
                full = dict(loss=sums[4], gain=sums[4].conj().T, dephase=2**0.5 * sums[3])[kind] * 0.7**0.5
                one += [alone, ([L.matrix() for L in getattr(S, kind)(0.7, shared=True)], [full])]
            one += [
                (
                    [L.matrix() for L in S.loss(0.7, thermal=0.4)],
                    [mat(L, A, [2] * N) for x in A for L in x.loss(0.7, thermal=0.4)],
                )
            ]
            for few, full in one[1:]:
                for i, k in zip(*np.nonzero(S.j[:, None] == S.j)):
                    x = np.zeros((S.dim, S.dim))
                    x[i, k] = 1
                    y = noise(x, few)
                    self.assertLess(abs(y[S.j[:, None] != S.j]).max(initial=0), 1e-14)
                    want = sum(y[a, b] * E[a] @ E[b].conj().T / S.copies[a] for a, b in zip(*np.nonzero(y)))
                    got = noise(E[i] @ E[k].conj().T / S.copies[i], full)
                    np.testing.assert_allclose(got, want + 0 * got, atol=1e-12)

    def test_piqs(self):
        """The whole table of PIQS, H and all six kinds of noise at once, for even and odd N."""
        for N in (1, 2, 5, 6):
            S, i = spins.many(N), turn(N)
            jx, jy, jz = (x.full()[np.ix_(i, i)] for x in piqs.jspin(N))
            for mine, its in ((S.jx, jx), (S.jy, -jy), (S.jz, -jz), (S.a, piqs.jspin(N, "-").full()[np.ix_(i, i)])):
                np.testing.assert_allclose(mine.matrix(), its, atol=1e-12)
            d = piqs.Dicke(
                N, 0.9 * piqs.jspin(N, "x") - 0.4 * piqs.jspin(N, "z"), emission=0.3, pumping=0.11, dephasing=0.34
            )
            d.collective_emission, d.collective_pumping, d.collective_dephasing = 0.05, 0.07, 0.26
            table = d.liouvillian().full()
            Ls = S.loss(0.3) + S.gain(0.11) + S.dephase(0.17)
            Ls += S.loss(0.05, shared=True) + S.gain(0.07, shared=True) + S.dephase(0.13, shared=True)
            Ls, H = [L.matrix() for L in Ls], (0.9 * S.jx + 0.4 * S.jz).matrix()
            x = np.random.default_rng(N).normal(size=(2, S.dim, S.dim))
            x = (x[0] + 1j * x[1]) * (S.j[:, None] == S.j)
            y = np.zeros_like(x)
            y[np.ix_(i, i)] = x
            its = (table @ y.ravel("F")).reshape(y.shape, order="F")[np.ix_(i, i)]
            np.testing.assert_allclose(noise(x, Ls) - 1j * (H @ x - x @ H), its, atol=1e-11)

    def test_names(self):
        """The PIQS names that are one line here."""
        for N in range(1, 200):  # entropy reads N back from the size
            D = (N + 2) ** 2 // 4 if N % 2 == 0 else (N + 1) * (N + 3) // 4
            self.assertEqual(round(2 * D**0.5) - 2, N)
        for N in (1, 2, 5, 8):
            S = spins.many(N)
            self.assertEqual((S.dim, len(set(S.j))), (piqs.num_dicke_states(N), piqs.num_dicke_ladders(N)))
            self.assertEqual(S.copies.sum(), 2**N)
            for j, m, c in zip(S.j, S.m, S.copies):
                self.assertEqual(c, piqs.state_degeneracy(N, j))
                self.assertAlmostEqual(S.copies[S.m == m].sum(), piqs.energy_degeneracy(N, m))
                self.assertEqual((S.m == m).sum(), piqs.m_degeneracy(N, m))
            i = turn(N)
            same = lambda s, rho: np.testing.assert_allclose(s.rho, rho.full()[np.ix_(i, i)], atol=1e-12)  # noqa: E731
            same(S.ket(N), piqs.excited(N)), same(S.ket(0), piqs.ground(N)), same(
                S.ket((N + 1) // 2), piqs.superradiant(N)
            )
            same(S.ket(0) + S.ket(N), piqs.ghz(N)), same(S.dicke(N / 2, 1 - N / 2), piqs.dicke(N, N / 2, N / 2 - 1))
            # PIQS starts from all up, and its css has <Jy> = -N/2 sin(theta) sin(phi), against its own words
            same(S.coherent(np.pi - 0.7, 0.3), piqs.css(N, 0.7, 0.3, coordinates="polar"))
            s = S.thermal(0.4)
            rho, d, js = s.rho, s.rho / S.copies, np.unique(S.j)[::-1]
            small = [np.sort(np.linalg.eigvalsh(rho[S.j == j][:, S.j == j])) for j in js]
            full = [
                np.sort(np.linalg.eigvalsh(d[S.j == j][:, S.j == j]))
                for j in js
                for _ in range(int(S.copies[S.j == j][0]))
            ]
            its = np.zeros_like(rho)
            its[np.ix_(i, i)] = rho
            its = qutip.Qobj(its)
            for mine, theirs in ((small, piqs.dicke_blocks(its)), (full, piqs.dicke_blocks_full(its))):
                self.assertEqual(len(mine), len(theirs))
                for a, b in zip(mine, theirs):
                    np.testing.assert_allclose(
                        a, np.sort(np.linalg.eigvalsh(b.full() if hasattr(b, "full") else b)), atol=1e-12
                    )
            tr = sum(S.copies[S.j == j][0] * np.sqrt(np.linalg.eigvalsh(d[S.j == j][:, S.j == j])).sum() for j in js)
            self.assertAlmostEqual(tr, piqs.dicke_function_trace(np.sqrt, its), 10)
            rates = sum(abs(L.matrix()) ** 2 for L in S.loss(0.3) + S.gain(0.11) + S.dephase(0.17))
            rates = rates - np.diag(rates.sum(0))
            pim = piqs.Pim(N, emission=0.3, pumping=0.11, dephasing=0.34).coefficient_matrix()
            np.testing.assert_allclose(rates, np.asarray(pim.todense())[np.ix_(i, i)], atol=1e-12)

    def test_entropy(self):
        S, E = copies(4)
        r = q.run(S.jx + 0.2 * S.jz, t=1.5, start=S.ket(3), noise=S.loss(0.4) + S.dephase(0.2, shared=True), tol=1e-8)
        s = r.last
        full = qutip.Qobj(
            sum(s.rho[a, b] * E[a] @ E[b].conj().T / S.copies[a] for a, b in zip(*np.nonzero(S.j[:, None] == S.j)))
        )
        self.assertAlmostEqual(spins.entropy(s), qutip.entropy_vn(full, 2), 6)
        self.assertAlmostEqual(spins.purity(s), (full * full).tr().real, 8)
        i = turn(4)
        rho = np.zeros((9, 9), complex)
        rho[np.ix_(i, i)] = s.rho
        self.assertAlmostEqual(spins.purity(s), piqs.purity_dicke(qutip.Qobj(rho)), 8)
        self.assertAlmostEqual(spins.entropy(s, np.e), piqs.entropy_vn_dicke(qutip.Qobj(rho)), 6)
        hot = S.thermal(T=1e12, w=1)
        self.assertAlmostEqual(spins.entropy(hot), 4)
        self.assertAlmostEqual(spins.purity(hot), 1 / 16)
        c = q.mode(dim=3)
        self.assertAlmostEqual(spins.entropy(c.ket(1) * hot), 4)  # beside a mode, and with a list
        np.testing.assert_allclose(spins.purity(S.thermal([0, 0.5])), [1, (10 / 16) ** 4])
        x, y = spins.many(2), spins.many(3)  # two groups of spins in one state, and a list
        both = x.thermal([0.2, 0.7]) * y.coherent(0.3)
        np.testing.assert_allclose(spins.entropy(both), spins.entropy(x.thermal([0.2, 0.7])), atol=1e-9)
        with tempfile.TemporaryDirectory() as d:  # a loaded result knows its kind of part
            T = spins.many(4, "S")
            r = q.run(0 * T.n, 1, T.ket(4), T.loss(1))
            r.save(f"{d}/r.npz")
            self.assertAlmostEqual(spins.entropy(q.load(f"{d}/r.npz").last), spins.entropy(r.last), 10)
        self.assertIs(spins.entropy, info.entropy)

    def test_run(self):
        """q.run against N qubits: lists, units, times, a mode before and after, fermions, random runs."""
        N = 3
        S, (A, _) = spins.many(N), qubits(N)
        each = lambda f: [f(x) for x in A]  # noqa: E731
        t = np.linspace(0, 4, 9)
        H, full = 0.8 * S.jx + 0.5 * S.n, sum(each(lambda x: 0.4 * x.x + 0.5 * x.n))
        ks = [0, 0.2, 1]
        wave = 0.2 * (1 + q.sin(q.t))
        for k in (0.3, ks, wave):
            for kind in KINDS:
                a = q.run(H, t, noise=getattr(S, kind)(k), tol=1e-7)
                b = q.run(full, t, noise=each(lambda x: getattr(x, kind)(k)), tol=1e-7)
                for o in "n", "a":
                    np.testing.assert_allclose(
                        a.mean(getattr(S, o)), b.mean(sum(each(lambda x: getattr(x, o)))), atol=2e-6
                    )
                np.testing.assert_allclose(a.var(S.jx), b.var(sum(each(lambda x: x.x / 2))), atol=1e-5)
        up = A[0].ket(1) * A[1].ket(1) * A[2].ket(1)
        a = q.run(H, t, S.ket(3), S.noise(T1=5, T2=4), tol=1e-7).mean(S.jz)
        np.testing.assert_allclose(
            a, q.run(full, t, up, each(lambda x: x.noise(5, 4)), tol=1e-7).mean(sum(each(lambda x: x.z / 2))), atol=2e-6
        )
        th = q.sweep([0.4, 2], "th")  # a swept start, beside the same turn of each qubit
        turned = A[0].rz(0.3) * A[0].ry(th) * A[0].ket(0)
        for x in A[1:]:
            turned = turned * (x.rz(0.3) * x.ry(th) * x.ket(0))
        s = S.coherent(th, 0.3)
        np.testing.assert_allclose(s.mean(S.a), turned.mean(sum(each(lambda x: x.a))), atol=1e-12)
        a, b = q.run(H, t, s, S.loss(0.3), tol=1e-7), q.run(full, t, turned, each(lambda x: x.loss(0.3)), tol=1e-7)
        np.testing.assert_allclose(a.mean(S.jy), b.mean(sum(each(lambda x: x.y / 2))), atol=2e-6)
        # superradiance: a lossy mode, in both orders, with units
        c, g = q.mode(), 20 * q.MHz
        join = lambda a: g * (c.a * a.dag + c.a.dag * a)  # noqa: E731
        ts = np.linspace(0, 20, 6) * q.ns
        b = q.run(
            sum(each(lambda x: join(x.a))),
            ts,
            up * c.ket(0),
            [c.loss(60 * q.MHz)] + each(lambda x: x.loss(1 / (90 * q.ns))),
            tol=1e-6,
        )
        for H in (g * (c.a * S.a.dag + c.a.dag * S.a), g * (S.a.dag * c.a + S.a * c.a.dag)):
            a = q.run(H, ts, S.ket(3), [c.loss(60 * q.MHz), S.loss(1 / (90 * q.ns))], tol=1e-6)
            np.testing.assert_allclose(a.mean(c.n), b.mean(c.n), atol=3e-6)
            np.testing.assert_allclose(a.mean(S.n), b.mean(sum(each(lambda x: x.n))), atol=3e-6)
        # between two fermions that hop, pushed by the spins
        f, h = q.fermion(), q.fermion()
        hop = f.a.dag * h.a + h.a.dag * f.a
        a = q.run(f.n + S.jx * hop, t, f.ket(1) * S.ket(1) * h.ket(0), S.loss(0.2), tol=1e-7).mean(h.n)
        b = q.run(
            f.n + sum(each(lambda x: x.x / 2)) * hop,
            t,
            f.ket(1) * h.ket(0) * _w(A),
            each(lambda x: x.loss(0.2)),
            tol=1e-7,
        )
        np.testing.assert_allclose(a, b.mean(h.n), atol=2e-6)
        r = q.run(0.8 * S.jx, t, S.ket(3), S.loss(0.3), method="jump", shots=2000)
        want = q.run(0.8 * S.jx, t, S.ket(3), S.loss(0.3)).mean(S.n)
        self.assertLess(abs(r.mean(S.n) - want).max(), 5 * r.sem(S.n).max() + 1e-3)

    def test_two_j(self):
        """A superposition of two j is refused wherever it is made or used. Its means would be right, the state not."""
        for N in (3, 4):
            S, E = copies(N)
            A, (jx, jy, jz, n, a) = qubits(N)
            i, k = 1, np.flatnonzero(S.j == N / 2 - 1)[0]  # one spin up in each of the two j
            v = 0.6 * np.eye(S.dim)[i] + 0.8j * np.eye(S.dim)[k]
            two, real = State([S], [S.dim], v), q.state(0.6 * E[i][:, 0] + 0.8j * E[k][:, 0], *A)
            H = 0.8 * S.jx + 0.3 * S.jz * S.jz + 0.4 * q.cos(2 * q.t) * S.jy
            X, Y, Z = (sum(getattr(x, o) for x in A) / 2 for o in "xyz")
            t = np.linspace(0, 3, 7)
            few = S.loss(0.3) + S.gain(0.1) + S.dephase(0.2) + S.loss(0.2, shared=True)
            full = [m for x in A for m in (x.loss(0.3), x.gain(0.1), x.dephase(0.2))]
            full.append(q.jump(sum(x.a for x in A), 0.2))
            b = q.run(0.8 * X + 0.3 * Z * Z + 0.4 * q.cos(2 * q.t) * Y, t, real, full, tol=1e-7)
            with mock.patch.object(spins.many, "_allow", lambda *x: None):  # as it was without the refusal
                r = q.run(H, t, two, few, tol=1e-7)
            for mine, its in ((S.jx, X), (S.jy, Y), (S.jz, Z), (S.jx * S.jx, X * X), (S.jy * S.jz * S.jx, Y * Z * X)):
                np.testing.assert_allclose(r.mean(mine), b.mean(its), atol=3e-6)
            self.assertAlmostEqual(info.purity(real), 1)
            self.assertLess(info.purity(two), 0.9)  # but the state is not the real one, nor any other of N equal spins
            ok = State([S], [S.dim], np.eye(S.dim)[i])
            swap = q.op(np.outer(np.eye(S.dim)[k], np.eye(S.dim)[i]) + np.outer(np.eye(S.dim)[i], np.eye(S.dim)[k]), S)
            c, B = q.mode(dim=3), q.qubit()
            for bad in (
                lambda: S.ket(1) + S.dicke(N / 2 - 1, N / 2 - 1),
                lambda: S.ket(1) - 2j * S.dicke(N / 2 - 1, N / 2 - 1),
                lambda: q.state(v, S),
                lambda: q.state(np.outer(v, v.conj()), S),
                lambda: q.run(H, 1, two),
                lambda: q.run(H, 1, two, few, method="jump"),
                lambda: q.run(c.n, 1, B.ket(0) * two * c.ket(1), few),
                lambda: (swap + 1) * ok,
                lambda: q.run(swap, 0.5, ok),
                lambda: c.ket(1) * S.ket(1) + c.ket(2) * S.dicke(N / 2 - 1, N / 2 - 1),
            ):
                self.assertRaisesRegex(PhysicsError, "two different j", bad)
            mix = q.state(0.5 * S.ket(1).rho + 0.5 * S.dicke(N / 2 - 1, N / 2 - 1).rho, S)  # as the message says
            for tol in (0.05, 1e-4):
                r = q.run(H, 2, c.ket(1) * mix * B.ket(0), few + c.loss(0.5), tol=tol)
                q.run(H, 1, r.last, few, tol=tol)  # and goes on from there
            q.run(H, [0, 1], mix, few, method="jump", shots=50)
        S = spins.many(60)  # from about 45 spins on q.eig mixes the states of one energy
        self.assertEqual(q.eig(S.jx, k=3).round(6).tolist(), [-30, -29, -29])
        q.eig(S.jx, k=1, states=True)
        self.assertRaisesRegex(PhysicsError, "same energy", q.eig, S.jx, 3, states=True)
        e, s = q.eig(S.jx + 1e-3 * (S.jx**2 + S.jy**2 + S.jz**2), k=3, states=True)
        self.assertAlmostEqual(s[1].mean(S.jx), -29, 5)

    def test_steady(self):
        S = spins.many(6)
        s = q.steady(0 * S.n, S.loss(0.5, thermal=0.3))
        np.testing.assert_allclose(s.rho, S.thermal(0.3).rho, atol=1e-4)
        self.assertAlmostEqual(S.thermal(0.3).mean(S.n), 6 * 0.3 / 1.6)
        self.assertAlmostEqual(
            S.thermal(T=20 * q.mK, w=1 * q.GHz).mean(S.n), 6 / (1 + np.exp(0.0479924307 * 1 / 0.02)), 6
        )
        d = piqs.Dicke(6, 0.7 * piqs.jspin(6, "x"), emission=1, dephasing=0.4, collective_emission=0.3)
        table = np.vstack([d.liouvillian().full(), np.eye(16).ravel()])  # the last row: total chance 1
        its = np.linalg.lstsq(table, np.eye(257)[256], rcond=None)[0].reshape(16, 16).T
        s = q.steady(0.7 * S.jx, S.loss(1) + S.dephase(0.2) + S.loss(0.3, shared=True), tol=1e-6)
        i = turn(6)
        np.testing.assert_allclose(s.rho, its[np.ix_(i, i)], atol=1e-6)
        with self.assertRaisesRegex(PhysicsError, "for ever"):  # each j keeps its chance
            q.steady(S.n, S.loss(1, shared=True))
        e = q.eig(S.n + 0.5 * S.jx, k=3)
        want = np.linalg.eigvalsh((S.n + 0.5 * S.jx).matrix())[:3]
        np.testing.assert_allclose(e, want, atol=1e-9)

    def test_largest_j(self):
        """A run that stays in the largest j carries only its N + 1 levels, and gives what all levels give."""
        N = 5
        S, c, A = spins.many(N), q.mode(), q.qubit()
        t, g = [0, 0.4, 1.1], q.sweep([0.7, 1.9], "g")
        H = g * (c.a * S.a.dag + c.a.dag * S.a) + 0.3 * S.jz**2 * A.x
        join = q.op(np.ones((S.dim, S.dim)), S)  # joins every j to every other
        all_ = mock.patch.object(spins.many, "_need", lambda self, *x: self.dim)
        for noise, start, few in (
            (c.loss(2), S.ket(N), True),
            (c.loss(2) + S.loss(0.3, shared=True), A.ket(1) * S.coherent(0.6, 0.2), True),
            (S.dephase(0.3, shared=True), S.ket(0) + 1j * S.ket(N), True),
            (c.loss(2), S.dicke(1.5, 0.5), False),
            (c.loss(2) + S.loss(0.1), S.ket(N), False),
        ):
            self.assertEqual(S._need(start, [H, *noise]), N + 1 if few else S.dim)
            r = q.run(H, t, start, noise, tol=1e-7)
            with all_:
                full = q.run(H, t, start, noise, tol=1e-7)
            self.assertEqual(r.dims[r.parts.index(S)], S.dim)
            for o in S.n, S.jy, c.n, join, S.loss(1)[1].dag * S.loss(1)[1]:
                np.testing.assert_allclose(r.mean(o), full.mean(o), atol=3e-6)
            np.testing.assert_allclose(r.var(S.jx), full.var(S.jx), atol=3e-6)
            np.testing.assert_allclose(r.part(S)[1].rho, full.part(S)[1].rho, atol=3e-6)
            on = q.run(0 * S.n, 0.5, r[1].last, S.loss(1), tol=1e-7)  # and goes on with noise on each spin
            np.testing.assert_allclose(on.mean(S.n)[-1], r[1].mean(S.n)[-1] * np.exp(-0.5), atol=3e-6)
        self.assertEqual(S._need(S.ket(0), [S.n, join]), S.dim)
        r = q.run(0.8 * S.jx, t, S.ket(N), S.loss(0.3, shared=True), method="jump", shots=1000)
        want = q.run(0.8 * S.jx, t, S.ket(N), S.loss(0.3, shared=True)).mean(S.n)
        self.assertLess(abs(r.mean(S.n) - want).max(), 5 * r.sem(S.n).max() + 1e-3)

    def test_seen(self):
        """A detector sees all spins together. For each spin alone it is refused, not given in silence."""
        S, t = spins.many(4, "S"), [0, 0.3]
        want = q.run(0 * S.n, t, S.ket(4), S.loss(1, shared=True)).mean(S.n)[-1]
        for f in S.count, S.homodyne, S.heterodyne:
            self.assertRaisesRegex(PhysicsError, "shared=True", f, 1)
            self.assertRaisesRegex(PhysicsError, "True or False", f, 1, shared=0.5)
            r = q.run(0 * S.n, t, S.ket(4), detect=f(1, eff=0.8, shared=True), shots=2000, track=S.n)
            self.assertLess(abs(r.mean(S.n)[-1] - want), 5 * r.sem(S.n)[-1])
        spins.many(1).count(1)

    def test_big(self):
        """What does not fit is refused before it is made, and a thermal state has only the columns it needs."""
        S = spins.many(300)
        tracemalloc.start()
        for f in (lambda: S.thermal(1.0), lambda: S.loss(1), lambda: S.gain(1), lambda: S.dephase(1)):
            self.assertRaisesRegex(PhysicsError, "With 300 spins, .* GB", f)
        self.assertLess(tracemalloc.get_traced_memory()[1], 2**25)
        tracemalloc.stop()
        self.assertAlmostEqual(S.thermal(0.001).mean(S.n), 0.3 / 1.002, 9)
        S = spins.many(4)  # where all levels fit, also the faintest stay
        self.assertAlmostEqual(info.relative(S.ket(4), S.thermal(1e-5)), 4 * np.log2(1.00002 / 1e-5), 8)

    def test_clebsch(self):
        half = np.arange(0, 3, 0.5)
        ms = lambda j: np.arange(-j, j + 1)  # noqa: E731
        for j1 in half:
            for j2 in half:
                for j in np.arange(abs(j1 - j2), j1 + j2 + 1):
                    for m1 in ms(j1):
                        for m2 in ms(j2):
                            if abs(m1 + m2) <= j:
                                got = spins.clebsch(j1, j2, j, m1, m2, m1 + m2)
                                self.assertAlmostEqual(got, qutip.clebsch(j1, j2, j, m1, m2, m1 + m2), 10)
        # at large j, where rounding ruins a sum of floats: the squares still add up to 1
        big = sum(spins.clebsch(60, 50, 70, m1, 10 - m1, 10) ** 2 for m1 in range(-40, 61))
        self.assertAlmostEqual(big, 1, 13)
        self.assertEqual(spins.clebsch(1, 1, 1, 1, 0, 0), 0)
        self.assertEqual(spins.clebsch(1, 1, 3, 0, 0, 0), 0)
        for bad in (
            (1, 1, 1, 2, -1, 1),
            (0.7, 1, 1, 0.7, 0, 0.7),
            (1, 1, 1, 0.5, 0.5, 1),
            (-1, 1, 1, 0, 0, 0),
            (1, 1, 1, np.nan, 0, 0),
        ):
            self.assertRaisesRegex(PhysicsError, "steps of 1", spins.clebsch, *bad)

    def test_refused(self):
        S = spins.many(4, "S")
        for bad in (0, -2, 2.5, "3", True, 1001):
            self.assertRaisesRegex(PhysicsError, "1 to 1000", spins.many, bad)
        for k in (-1, 5, 1.5, True):
            self.assertRaisesRegex(PhysicsError, "0 to 4", S.ket, k)
        for jm in ((3, 0), (2, 0.5), (1, 2), ("a", 0), ([2, 1], 0)):
            self.assertRaisesRegex(PhysicsError, "down to 0", S.dicke, *jm)
        for f in (S.loss, S.gain, S.dephase):
            self.assertRaisesRegex(PhysicsError, "negative", f, -1)
            self.assertRaisesRegex(PhysicsError, "True or False", f, 1, 0.1)
            self.assertRaisesRegex(PhysicsError, "rate", f, 5 * q.ns)
        self.assertRaisesRegex(PhysicsError, "below 0", S.loss, 1, thermal=-0.1)
        self.assertRaisesRegex(PhysicsError, "real", S.coherent, 1j)
        self.assertRaisesRegex(PhysicsError, "unit", S.coherent, 1 * q.ns)
        self.assertRaisesRegex(PhysicsError, "change with time", S.coherent, q.t)
        self.assertRaisesRegex(PhysicsError, "S.thermal", S.thermal, 5 * q.mK)
        self.assertRaisesRegex(
            PhysicsError, "same kind of unit|has a unit|unit", q.run, S.n * q.GHz, 5 * q.ns, noise=S.loss(1)
        )

    def test_copies(self):
        S = spins.many(4, "S")
        for o in (S.jx, S.n, *S.loss(0.3), *S.dephase(0.2)):
            np.testing.assert_array_equal(pickle.loads(pickle.dumps(o)).matrix(), o.matrix())
        self.assertEqual(pickle.loads(pickle.dumps(S)), spins.many(4, "S"))
        self.assertNotEqual(S, spins.many(5, "S"))

    def test_page(self):
        text = PAGE.read_text()
        blocks = re.findall(r"```python run\n(.*?)```", text, re.S)
        self.assertGreater(len(blocks), 5)
        code = "\nprint('====')\n".join(blocks)
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, cwd=PAGE.parent.parent.parent
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        for b, got in zip(blocks, out.stdout.split("====\n")):
            want = "\n".join(x[2:] for x in b.split("# prints\n")[1].splitlines())
            self.assertEqual(got.strip(), want.strip(), b)
        for name in spins.__all__:
            self.assertIn(f"`{name}", text)


def _w(A):
    """One of three qubits up, the same under any swap."""
    k = [[x.ket(i) for i in (0, 1)] for x in A]
    return k[0][1] * k[1][0] * k[2][0] + k[0][0] * k[1][1] * k[2][0] + k[0][0] * k[1][0] * k[2][1]


if __name__ == "__main__":
    unittest.main()
