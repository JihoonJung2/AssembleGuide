#!/usr/bin/env python3
"""Small deterministic unit tests for request-time baselines (no model needed)."""

import unittest

from experiments.exp1_judge.exp1_compare_five_methods import (
    fixed_wait,
    hand_mask,
    metrics,
    settle,
    single,
)


def mk(raw, motion, step_ms=100):
    assert len(raw) == len(motion)
    return [
        {"frame": i, "ms": i * step_ms, "hand": bool(h), "motion": bool(m)}
        for i, (h, m) in enumerate(zip(raw, motion))
    ]


class Exp1BaselinesTest(unittest.TestCase):
    def test_single_motion_fall(self):
        f = mk([0] * 7, [0, 1, 1, 0, 1, 0, 0])
        self.assertEqual([v["frame"] for v in single(f)], [3, 5])

    def test_single_never_issues_when_still(self):
        self.assertEqual(single(mk([0] * 8, [0] * 8)), [])

    def test_hand_mask_signal_gating(self):
        f = mk([0, 1, 1, 0, 0, 0], [0, 1, 0, 1, 0, 0])
        self.assertEqual([v["frame"] for v in hand_mask(f)], [4])

    def test_hand_mask_does_not_claim_pixel_mask(self):
        f = mk([0, 0, 1, 0, 0], [0, 0, 0, 0, 0])
        self.assertEqual([v["frame"] for v in hand_mask(f)], [3])

    def test_fixed_wait_not_before_delay(self):
        f = mk([0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0] * 11)
        self.assertEqual([v["frame"] for v in fixed_wait(f, wait_ms=700)], [8])

    def test_fixed_wait_reset_on_redetection(self):
        f = mk([0, 1, 0, 0, 0, 1] + [0] * 10, [0] * 16)
        self.assertEqual([v["frame"] for v in fixed_wait(f, wait_ms=700)], [12])

    def test_fixed_wait_no_hand_never_triggers(self):
        self.assertEqual(fixed_wait(mk([0] * 10, [1] * 5 + [0] * 5)), [])

    def test_settle_only_after_stability(self):
        f = mk([0] * 12, [0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(
            [
                v["frame"]
                for v in settle(f, stable_frames=3, motion_confirm_frames=2, cooldown_frames=2)
            ],
            [6],
        )

    def test_settle_no_spurious_starts(self):
        self.assertEqual(
            settle(mk([0] * 8, [0, 1, 0, 0, 0, 0, 0, 0]), stable_frames=3, motion_confirm_frames=3),
            [],
        )

    def test_metrics(self):
        x = metrics({"matched_steps": 3, "placement_steps": 4, "request_count": 6})
        self.assertEqual(x["request_precision"], 0.5)
        self.assertEqual(x["step_recall"], 0.75)
        self.assertAlmostEqual(x["request_f1"], 0.6)


if __name__ == "__main__":
    unittest.main()
