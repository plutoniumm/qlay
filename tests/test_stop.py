"""The stop button: SIGINT stops a long run within a second, for every engine, and the next run is right."""

import os
import queue
import signal
import subprocess
import sys
import threading
import time
import unittest

try:
    from qlay import _core

    REAL = not _core.__file__.endswith(".py")
except ImportError:
    REAL = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Each job takes a minute or more on 4 threads, unless it is stopped.
CHILD = r'''
import sys
import numpy as np
from qlay import _core as core


def c(x):
    return np.asarray(x, "<c16").tobytes()


def f(x):
    return np.asarray(x, "<f8").tobytes()


def prog(dims, loc, h, l=(), num=((1,),), batch=1):
    p = {"dims": list(dims), "cap": list(dims), "batch": batch, "loc": loc, "h": h, "l": list(l)}
    return {**p, "track": [], "num": f(num), "data": []}


def mode(d):
    n = np.arange(d)
    return [(1, d, c(np.append(np.sqrt(n[1:]), 0))), (-1, d, c(np.sqrt(n))), (0, d, c(n))]


def driven(d, batch, moving=True):
    """n + e cos(1.3 t) (a + a dag), or without the cos, with loss 0.05: e sweeps"""
    drive = [(0, 1), (0, 3), (1, 0), (3, 0), (7, 0), (3, 0)] if moving else [(0, 1)]
    h = [([(0, 2)], [(0, 0)]), ([(0, 0)], drive), ([(0, 1)], drive)]
    num = [[1] * batch, np.linspace(0.3, 0.4, batch), [0.05**0.5] * batch, [1.3] * batch]
    return prog([d], mode(d), h, [[([(0, 0)], [(0, 2)])]], num, batch)


def chain(m, batch=1):
    """an open chain of m spins, S.S between neighbours"""
    s = [(None, 2, c(np.array(x) / 2)) for x in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
    h = [([(i, k), (i + 1, k)], [(0, 0)]) for i in range(m - 1) for k in range(3)]
    return prog([2] * m, s, h, num=[np.linspace(1, 2, batch)], batch=batch)


def coherent(d, a):
    v = [np.exp(-abs(a) ** 2 / 2)]
    for k in range(1, d):
        v.append(v[-1] * a / k**0.5)
    return c(v)


def state(d, r):
    v = np.random.default_rng(0).normal(size=(d, r)) + 0j
    return c(v / np.linalg.norm(v))


def job(name):
    grid, sweep = f(np.linspace(-6, 6, 121)), name.endswith("sweep")
    if name.startswith("flow"):
        p = driven(300, 4 if sweep else 1)
        return lambda: core.flow(p, coherent(300, 6), 1, f([0, 10000]), 1e-3, False, "cpu")
    if name == "pure":
        return lambda: core.flow(chain(16), state(2**16, 1), 1, f([0, 1e5]), 1e-6, False, "cpu")
    if name.startswith("jump"):
        p = driven(30, 4 if sweep else 1)
        return lambda: core.jump(p, coherent(30, 2), 1, f([0, 1000]), 1e-8, 20000, 0, "cpu")
    if name == "steady":
        p = driven(300, 80, False)
        return lambda: core.steady(p, 1e-12, "cpu")
    if name.startswith("eig"):
        p = chain(9, 2000) if sweep else chain(16)
        return lambda: core.eig(p, 10, 1e-12)
    d, r = {"wigner": (1500, 1), "husimi": (4000, 4000)}[name]
    v = state(d, r)
    return lambda: getattr(core, name)(v, d, r, grid, grid, "cpu")


run = job(sys.argv[1])
print("ready", flush=True)
try:
    run()
    print("finished", flush=True)
except KeyboardInterrupt:
    print("stopped", flush=True)
e = np.frombuffer(core.eig(prog([5], mode(5)[2:], [([(0, 0)], [(0, 0)])]), 3, 1e-10)["e"], "<f8")
print("small", *np.round(e, 9), flush=True)
'''

JOBS = ["flow", "flow sweep", "pure", "jump", "jump sweep", "steady", "eig", "eig sweep", "wigner", "husimi"]


@unittest.skipUnless(REAL, "the real core is not built")
class Stop(unittest.TestCase):
    def test_stop(self):
        """Each engine, also in a sweep and with many random runs, is stopped by SIGINT within a second."""
        for job in JOBS:
            with self.subTest(job):
                env = {**os.environ, "RAYON_NUM_THREADS": "4", "PYTHONPATH": ROOT}
                p = subprocess.Popen([sys.executable, "-c", CHILD, job], stdout=subprocess.PIPE, text=True, env=env)
                lines = queue.Queue()
                reader = threading.Thread(
                    target=lambda: ([lines.put(x.strip()) for x in p.stdout], lines.put("ended")), daemon=True
                )
                reader.start()
                try:
                    self.assertEqual(lines.get(timeout=60), "ready")
                    time.sleep(0.5)
                    p.send_signal(signal.SIGINT)
                    sent = time.monotonic()
                    self.assertEqual(lines.get(timeout=120), "stopped")
                    self.assertLess(time.monotonic() - sent, 1)
                    self.assertEqual(lines.get(timeout=60), "small 0.0 1.0 2.0")
                finally:
                    p.kill()
                    p.wait()
                    reader.join()
                    p.stdout.close()


if __name__ == "__main__":
    unittest.main()
