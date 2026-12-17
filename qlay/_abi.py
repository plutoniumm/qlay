"""Arrays to and from the core: little-endian bytes, row by row. docs/contract.md section 4."""

import numpy as np

C, F = np.dtype("<c16"), np.dtype("<f8")


def pack(x, dtype=None):
    x = np.asarray(x)
    return x.astype(dtype or (C if x.dtype.kind == "c" else F)).tobytes()


def unpack(b, dtype, shape):
    return np.frombuffer(b, dtype).reshape(shape)
