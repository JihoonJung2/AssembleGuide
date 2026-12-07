"""Run: python -m unittest discover -s scripts -p 'test_verify_core.py' -v"""

import unittest

from assembleguide.verify.core import ExpectedStep, Observation, verify_frame, verify_majority


class VerifyCoreTest(unittest.TestCase):
    def setUp(self):
        self.expected = ExpectedStep(1, "R2x4", 2, 3, 0)
        self.good = Observation(True, 2, 3, 0, "R2x4", 0.96)

    def test_correct(self):
        self.assertEqual(verify_frame(self.expected, self.good).status, "CORRECT")

    def test_wrong_brick(self):
        self.assertEqual(
            verify_frame(self.expected, Observation(True, 2, 3, 0, "B2x4", 0.99)).status,
            "WRONG_BLOCK",
        )

    def test_wrong_position(self):
        self.assertEqual(
            verify_frame(self.expected, Observation(True, 3, 3, 0, "R2x4", 0.99)).status,
            "WRONG_POSITION",
        )

    def test_wrong_layer(self):
        self.assertEqual(
            verify_frame(self.expected, Observation(True, 2, 3, 1, "R2x4", 0.99)).status,
            "WRONG_LAYER",
        )

    def test_multiple_errors(self):
        v = verify_frame(self.expected, Observation(True, 5, 3, 1, "B2x4", 0.99))
        self.assertEqual(v.status, "MULTIPLE_ERRORS")
        self.assertEqual(v.errors, ("WRONG_BLOCK", "WRONG_POSITION", "WRONG_LAYER"))

    def test_no_change(self):
        self.assertEqual(
            verify_frame(self.expected, Observation(False, None, None, None, None, None)).status,
            "NO_CHANGE",
        )

    def test_low_confidence(self):
        self.assertEqual(
            verify_frame(self.expected, Observation(True, 2, 3, 0, "R2x4", 0.30)).status, "UNKNOWN"
        )

    def test_missing_position(self):
        self.assertEqual(
            verify_frame(self.expected, Observation(True, None, 3, 0, "R2x4", 0.96)).status,
            "UNKNOWN",
        )

    def test_majority_correct(self):
        frames = [
            self.good,
            self.good,
            self.good,
            self.good,
            Observation(True, 2, 3, 0, "R2x4", 0.10),
        ]
        v = verify_majority(self.expected, frames)
        self.assertEqual(v.status, "CORRECT")
        self.assertEqual((v.winning_votes, v.total_frames), (4, 5))

    def test_majority_not_enough_support(self):
        frames = [self.good, self.good, Observation(True, 2, 3, 0, "B2x4", 0.99)]
        self.assertEqual(verify_majority(self.expected, frames).status, "UNKNOWN")

    def test_majority_unknown_denominator(self):
        unknown = Observation(True, 2, 3, 0, "R2x4", 0.10)
        self.assertEqual(
            verify_majority(self.expected, [self.good] * 3 + [unknown] * 3).status, "UNKNOWN"
        )

    def test_orientation_optional(self):
        with_orientation = ExpectedStep(1, "R2x4", 2, 3, 0, orientation=90)
        v = verify_frame(with_orientation, Observation(True, 2, 3, 0, "R2x4", 0.96, orientation=0))
        self.assertEqual(v.status, "WRONG_ORIENTATION")


if __name__ == "__main__":
    unittest.main()
