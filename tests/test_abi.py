import unittest

import numpy as np

from qlay._abi import C, F, pack, unpack


class Abi(unittest.TestCase):
    def test_there_and_back(self):
        x = np.arange(24.0).reshape(4, 6)
        for y, d in ((x, F), (x * 1j, C), (x[::2, 1:], F), (x.T, F), (x.astype(">f8"), F), (np.arange(3), F)):
            np.testing.assert_array_equal(unpack(pack(y), d, y.shape), y)
        self.assertEqual(len(pack([1, 2], C)), 32)


if __name__ == "__main__":
    unittest.main()
