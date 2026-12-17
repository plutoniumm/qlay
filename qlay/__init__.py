"""qlay: quantum physics in a notebook, on a Rust core. The everyday names; `from qlay import plot` for pictures."""

from .check import PhysicsError
from .fn import cos, data, gauss, sin, step, sweep, t
from .gates import ccx, cp, cswap, cx, cy, cz, iswap, qft, swap
from .op import exp, jump, mean, op
from .parts import fermion, mode, modes, qubit, qudit, spin, transmon
from .result import load
from .run import eig, from_qutip, propagator, run, status, steady
from .state import state
from .units import GHz, J, MHz, eV, kHz, meV, mK, ms, ns, us
from .watch import watch


def __dir__():  # tab completion on q. lists the names, not the modules behind them
    return [n for n, x in globals().items() if not n.startswith("_") and type(x).__name__ != "module"]
