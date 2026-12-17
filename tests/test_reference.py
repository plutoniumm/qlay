"""docs/reference.md names every public name, and every signature in it is the real one."""

import inspect
import re
import unittest
from pathlib import Path

import qlay as q
from qlay import plot

PAGE = (Path(__file__).parent.parent / "docs" / "reference.md").read_text()
NAMES = [n for n in dir(q) if not n.startswith("_") and not inspect.ismodule(getattr(q, n))]


def sigs():
    """name -> every signature string it really has: top level, parts, states, results, plots."""
    A = q.qubit()
    objs = [q.mode(), A, q.qudit(3), q.spin(1), q.fermion(), q.transmon(20, 0.25), A.ket(0), q.run(A.x, t=[0, 1]), A.x]
    out = {}
    for n in NAMES:
        try:
            out[n] = {str(inspect.signature(getattr(q, n)))}
        except (TypeError, ValueError):
            pass  # a number, not a function
    for o in objs:
        for n in dir(o):
            if not n.startswith("_") and inspect.ismethod(getattr(o, n)):
                out.setdefault(n, set()).add(str(inspect.signature(getattr(o, n))))
    for n in ("bars", "bloch", "levels", "lines", "plot", "wigner", "husimi", "matrix", "sphere", "schmidt", "qubism"):
        out.setdefault(n, set()).add(str(inspect.signature(getattr(plot, n))))
    return out


class Reference(unittest.TestCase):
    def test_every_name_is_there(self):
        for n in NAMES:
            self.assertTrue(re.search(r"`(q\.)?%s\b" % n, PAGE), f"{n} is missing from docs/reference.md")

    def test_signatures_are_real(self):
        real = sigs()
        for name, args in re.findall(r"`(\w+)(\([^`]*\))`", PAGE):
            self.assertIn(args, real.get(name, set()), f"{name}{args} in docs/reference.md is not a real signature")


if __name__ == "__main__":
    unittest.main()
