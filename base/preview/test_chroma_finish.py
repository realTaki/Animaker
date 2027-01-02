import unittest

import numpy as np

from chroma_finish import chroma_finish


class ChromaFinishTest(unittest.TestCase):
    def test_odd_shape_range_and_repeatability(self):
        rgb = np.random.default_rng(17).integers(0, 256, (113, 89, 3), dtype=np.uint8)
        out = chroma_finish(rgb)
        self.assertEqual(out.shape, rgb.shape)
        self.assertEqual(out.dtype, rgb.dtype)
        np.testing.assert_array_equal(out, chroma_finish(rgb))
        error = (out.astype(float) - rgb) @ np.array([.2126, .7152, .0722])
        self.assertLessEqual(np.abs(error).max(), .501)
        self.assertGreater(np.count_nonzero(rgb != out), rgb.size // 2)
        np.testing.assert_array_equal(chroma_finish(rgb, 0), rgb)

    def test_ink_and_color_edge(self):
        rgb = np.zeros((9, 13, 3), np.uint8)
        rgb[:, :6] = [148, 88, 70]
        rgb[:, 7:] = [67, 112, 125]
        rgb[:, 6] = [30, 30, 30]
        out = chroma_finish(rgb)
        for i in (0, 3, 9, 12):
            np.testing.assert_array_equal(rgb[:, i], out[:, i])
        self.assertFalse(np.array_equal(rgb[:, 6], out[:, 6]))
        self.assertLess(np.abs(((out[:, 6].astype(float)-rgb[:, 6]) @ [.2126,.7152,.0722])).max(), .501)
        gray = np.repeat(rgb[:, :, :1], 3, axis=-1)
        np.testing.assert_array_equal(chroma_finish(gray), gray)
        for value in (0, 45, 255):
            single = np.full((1, 1, 3), value, np.uint8)
            np.testing.assert_array_equal(chroma_finish(single), single)

    def test_composite_contract(self):
        with self.assertRaises(ValueError):
            chroma_finish(np.zeros((3, 3, 4), np.uint8))
        with self.assertRaises(ValueError):
            chroma_finish(np.zeros((3, 3, 3), np.uint8), np.nan)


if __name__ == "__main__":
    unittest.main()
