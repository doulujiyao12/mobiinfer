import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from reference import check, golden, pack, quantize, validate
from rsi import summarize, sweep
from verify import synthetic


class LinearTest(unittest.TestCase):
    def test_full_range_and_layout(self):
        # Nibble 0x8 encodes -8. The adjacent high nibble 0x9 encodes -7.
        q = ((np.arange(512 * 128) + np.arange(512 * 128) // 64) % 16 - 8).astype(np.int8).reshape(512, 2, 64)
        s = np.arange(1024, dtype=np.float16).reshape(512, 2)
        for bits, tile in [(8, 256), (16, 64)]:
            packed, meta = pack(q, s, -s, bits)
            self.assertEqual(packed[0], 0x98)
            self.assertEqual(packed.size, q.size // 2)
            for n in [0, 63, 64, 255, 256, 511]:
                for g in range(2):
                    block = (n // tile) * 2 + g
                    self.assertEqual(meta[block * 2 * tile + n % tile], s[n, g])
                    self.assertEqual(meta[(block * 2 + 1) * tile + n % tile], -s[n, g])
                    for k in range(64):
                        offset = (n % tile) * 32 + k // 2
                        if bits == 16:
                            offset = (k // 8) * 256 + (n % 64) * 4 + (k % 8) // 2
                        code = (int(packed[block * tile * 32 + offset]) >> ((k % 2) * 4)) & 15
                        self.assertEqual(code - (16 if code >= 8 else 0), q[n, g, k])

    def test_affine_terms_and_independent_group_scales(self):
        w = np.zeros((3, 128), np.float32)
        w[0, :64], w[0, 64:] = 15, -30
        w[1] = -w[0]
        x = np.repeat(np.array([2, 3], np.float16), 64)
        for bits in [8, 16]:
            np.testing.assert_allclose(golden(x, *quantize(w), bits), [-3840, 3840, 0], rtol=1e-6)

    def test_each_row_has_its_own_scales_and_correction(self):
        x, w = synthetic("edge", 256, 192, 8)
        x[0] = 0
        x[1] *= 100
        x[2, 64:128] = 0
        weights = quantize(w)
        for m in range(1, 9):
            validate(x[:m], w)
            for bits in (8, 16):
                y = golden(x[:m], *weights, bits)
                by_row = np.stack([golden(row, *weights, bits) for row in x[:m]])
                np.testing.assert_array_equal(y, by_row)
                self.assertTrue((y[0] == 0).all())
                self.assertEqual(check(y.astype(np.float16), y, y)["fp16_exact"], y.size)

    def test_row_error_cannot_hide_behind_larger_values(self):
        ref = np.array([[1000, 1000], [0.001, -0.001]], np.float64)
        y = ref.astype(np.float16)
        y[1, 0] = 0.0015
        with self.assertRaises(RuntimeError):
            check(y, ref, ref)

    def test_shape_and_width_limits(self):
        w = np.zeros((256, 64))
        for shape in [(0, 64), (9, 64), (1, 1, 64), (2, 128)]:
            with self.assertRaises(ValueError):
                validate(np.zeros(shape, np.float16), w)
        with self.assertRaises(ValueError):
            validate(np.zeros((2, 64), np.float32), w)

    def test_sweep_fails_on_serial_mismatch(self):
        x, w = synthetic("random", 256, 64, 2)
        y = golden(x, *quantize(w), 8).astype(np.float16)

        def entry(m):
            return (dict(m=m, n=256, k=64, bits=8, ticks=12, kernel_sha256="test", row_relative_l2=[0] * m),
                    x[-m:], y[-m:], w, w, None, None)

        with patch("rsi.load", side_effect=[entry(1), entry(2)]), \
                patch("rsi.replay_rows", return_value=([10, 10], y[::-1])):
            with self.assertRaisesRegex(ValueError, "differs from serial"):
                sweep([Path("one"), Path("two")], 8, None, None, 1)

    def test_speedup_and_committed_token_threshold(self):
        stats = summarize(15, [10, 11, 9])
        self.assertEqual(stats["speedup"], 2)
        self.assertEqual(stats["break_even_tokens"], 1.5)
        self.assertEqual(stats["ticks_per_row"], 5)

    def test_refine_does_not_increase_group_mse(self):
        w = np.random.default_rng(82).normal(size=(512, 256)).astype(np.float32)
        losses = []
        for refine in (False, True):
            q, s, c = quantize(w, refine)
            reconstructed = (q.astype(np.float32) + c[..., None]) * s[..., None]
            losses.append(np.square(reconstructed - w.reshape(q.shape)).mean(-1))
        self.assertTrue((losses[1] <= losses[0]).all())
        self.assertLess(losses[1].sum(), losses[0].sum())

    def test_shape_guards(self):
        for k in (0, 63, 65, 2112):
            with self.assertRaises(ValueError):
                validate(np.zeros(k, np.float16), np.zeros((1, k)))
        for bits, n in [(8, 64), (16, 65)]:
            with self.assertRaises(ValueError):
                pack(*quantize(np.zeros((n, 64))), bits)

    def test_corruption_is_detected(self):
        ref = np.ones(256, np.float64)
        for value in (np.nan, 0):
            y = ref.astype(np.float16)
            y[0] = value
            with self.assertRaises(RuntimeError):
                check(y, ref, ref)


if __name__ == "__main__":
    unittest.main()
