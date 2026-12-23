import unittest

import numpy as np

from tensora.backend import NumpyBackend


class BackendTests(unittest.TestCase):
    def test_grouped_attention_preserves_float32(self):
        q = np.ones((2, 2, 4), dtype=np.float32)
        k = np.ones((2, 1, 4), dtype=np.float32)
        v = np.arange(8, dtype=np.float32).reshape(k.shape)
        output = NumpyBackend().attention(q, k, v)
        self.assertEqual(output.dtype, np.float32)
        expected = np.stack([v[0], v.mean(axis=0)])
        np.testing.assert_allclose(output, np.repeat(expected, 2, axis=1))

    def test_silu_large_magnitudes(self):
        x = np.array([-100, 0, 100], dtype=np.float32)
        with np.errstate(over="raise"):
            output = NumpyBackend().silu(x)
        expected = x / (1 + np.exp(-x.astype(np.float64)))
        np.testing.assert_allclose(output, expected, rtol=0.02)
