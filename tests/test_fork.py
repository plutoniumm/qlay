"""A forked worker runs qlay, also once its parent has used it: the parent's threads and GPU are not there."""

import multiprocessing
import unittest
import warnings

import qlay as q

try:
    from qlay import _core

    REAL = not _core.__file__.endswith(".py")
except ImportError:
    REAL = False


def work(job):
    n, device = job  # 1 qubit takes the one-thread pool, 15 the big one
    A = [q.qubit() for _ in range(n)]
    try:
        r = q.run(sum(a.x for a in A) + A[0].z, t=1, noise=A[0].loss(0.1) if n == 1 else None, device=device)
        return r.mean(A[0].z).tolist()
    except q.PhysicsError as e:
        return str(e)


@unittest.skipUnless(REAL and "fork" in multiprocessing.get_all_start_methods(), "needs the real core and fork")
class Fork(unittest.TestCase):
    def test_fork(self):
        jobs = [(1, "cpu"), (15, "auto")]
        q.status()
        want = [work(j) for j in jobs]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # Python 3.12 warns of any fork next to threads
            with multiprocessing.get_context("fork").Pool(2) as pool:
                *got, gpu = pool.map_async(work, jobs + [(1, "gpu")]).get(60)
        self.assertEqual(got, want)
        self.assertIn("forked", gpu)


if __name__ == "__main__":
    unittest.main()
