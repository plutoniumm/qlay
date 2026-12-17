"""A built wheel works: the core loads, the design's first example runs, and (given a path) tests/test_core.py passes."""

import sys
import unittest

import qlay
from qlay import _core

print("qlay", qlay.__file__, "device", _core.device())
if hasattr(qlay, "run"):  # ponytail: skipped until the Python layer has landed
    c = qlay.mode()
    r = qlay.run(0, t=1, start=c.coherent(2) + c.coherent(-2), noise=c.loss(0.1))
    assert abs(r.mean(c.n)[-1] - 3.617) < 1e-3, "the cat in a leaky cavity should end at mean n 3.617"
if len(sys.argv) > 1:  # a path to tests/test_core.py
    sys.path.insert(0, sys.argv[1].rsplit("/", 1)[0])
    ok = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromName("test_core")).wasSuccessful()
    sys.exit(not ok)
