import unittest

import numpy as np

from assembleguide.common.video_source import Frame, PairStats, pair_files


class FakeSource:
    def __init__(self, times):
        self.frames = iter(Frame(i, t, np.zeros((2, 2, 3), np.uint8)) for i, t in enumerate(times))

    def read(self):
        return next(self.frames, None)


class PairTests(unittest.TestCase):
    def run_pair(self, top, side, offset=0.0, tolerance=40.0):
        stats = PairStats()
        pairs = list(pair_files(FakeSource(top), FakeSource(side), stats, offset, tolerance))
        return pairs, stats

    def test_positive_offset(self):
        pairs, stats = self.run_pair([0, 0.1, 0.2], [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], 0.3)
        self.assertEqual([p.side.index for p in pairs], [3, 4, 5])
        self.assertTrue(all(abs(p.skew_ms) < 1e-8 for p in pairs))
        self.assertEqual(stats.paired, 3)

    def test_negative_offset(self):
        pairs, stats = self.run_pair([0, 0.1, 0.2, 0.3], [0, 0.1, 0.2, 0.3], -0.2)
        self.assertEqual([p.top.index for p in pairs], [2, 3])
        self.assertEqual(stats.top_unpaired, 2)

    def test_different_fps_no_reuse(self):
        pairs, stats = self.run_pair([i / 30 for i in range(30)], [i / 24 for i in range(24)])
        self.assertEqual(len(pairs), 24)
        self.assertEqual(len({p.side.index for p in pairs}), 24)
        self.assertTrue(all(a.side.index < b.side.index for a, b in zip(pairs, pairs[1:])))
        self.assertEqual(stats.top_unpaired, 6)

    def test_missing_and_eof(self):
        pairs, stats = self.run_pair([0, 0.1, 0.2, 0.3], [0, 0.1], tolerance=15)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(stats.top_unpaired, 2)

    def test_nearest_and_skew(self):
        pairs, _ = self.run_pair([0.08], [0, 0.05, 0.09, 0.14], tolerance=40)
        self.assertEqual(pairs[0].side.index, 2)
        self.assertAlmostEqual(pairs[0].skew_ms, 10)

    def test_outside_tolerance(self):
        pairs, _ = self.run_pair([0.05], [0, 0.1], tolerance=10)
        self.assertEqual(pairs, [])

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            self.run_pair([0], [0], tolerance=0)


if __name__ == "__main__":
    unittest.main()
