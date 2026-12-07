"""Run: python -m unittest discover -s scripts -p 'test_verify_event_bridge.py' -v"""

import json
import tempfile
import unittest
from pathlib import Path

from assembleguide.verify.core import ExpectedStep, Observation
from assembleguide.verify.event_bridge import Event, load_observations, load_requests, replay


class VerifyEventBridgeTest(unittest.TestCase):
    def setUp(self):
        self.steps = [ExpectedStep(1, "R2x4", 2, 3, 0), ExpectedStep(2, "B2x2", 4, 1, 0)]
        self.good1 = Observation(True, 2, 3, 0, "R2x4", 0.9)
        self.good2 = Observation(True, 4, 1, 0, "B2x2", 0.9)
        self.bad = Observation(True, 2, 3, 0, "B2x4", 0.9)

    def test_correct_advances_to_next_step(self):
        rows = replay(
            [Event(1, 1.0), Event(2, 2.0)], self.steps, {1: [self.good1] * 4, 2: [self.good2] * 4}
        )
        self.assertEqual([r["status"] for r in rows], ["CORRECT", "CORRECT"])
        self.assertEqual([r["expected_step_id"] for r in rows], [1, 2])
        self.assertEqual(rows[-1]["completed_steps"], 2)

    def test_wrong_does_not_advance(self):
        rows = replay(
            [Event(1, 1.0), Event(2, 2.0)], self.steps, {1: [self.bad] * 4, 2: [self.good1] * 4}
        )
        self.assertEqual([r["status"] for r in rows], ["WRONG_BLOCK", "CORRECT"])
        self.assertEqual([r["expected_step_id"] for r in rows], [1, 1])
        self.assertEqual(rows[-1]["completed_steps"], 1)

    def test_unknown_does_not_advance(self):
        rows = replay([Event(1, 1.0), Event(2, 2.0)], self.steps, {2: [self.good1] * 4})
        self.assertEqual([r["status"] for r in rows], ["UNKNOWN", "CORRECT"])
        self.assertEqual([r["expected_step_id"] for r in rows], [1, 1])

    def test_extra_request_never_marks_correct(self):
        rows = replay(
            [Event(1, 1.0), Event(2, 2.0)],
            self.steps[:1],
            {1: [self.good1] * 4, 2: [self.good1] * 4},
        )
        self.assertEqual([r["status"] for r in rows], ["CORRECT", "UNKNOWN"])
        self.assertEqual(rows[-1]["advanced"], 0)

    def test_malformed_csv_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "requests.csv"
            p.write_text("frame,time_s\n2,2.0\n1,1.0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_requests(p)

    def test_frame_key_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "obs.json"
            p.write_text(
                json.dumps(
                    {
                        "by_frame": {
                            "3": [
                                {
                                    "change_detected": True,
                                    "stud_x": 2,
                                    "stud_y": 3,
                                    "layer": 0,
                                    "brick_id": "R2x4",
                                    "confidence": 0.95,
                                }
                            ]
                        }
                    }
                )
            )
            self.assertEqual(load_observations(p)[3][0].brick_id, "R2x4")


if __name__ == "__main__":
    unittest.main()
