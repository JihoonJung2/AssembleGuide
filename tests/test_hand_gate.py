import unittest

from assembleguide.hand.gate import HandGate


class GateTests(unittest.TestCase):
    def test_no_hand_no_request(self):
        g = HandGate()
        self.assertFalse(any(g.update(i * 0.05, False, False).request for i in range(20)))

    def test_one_request_per_cycle(self):
        g = HandGate()
        g.update(0, True, False)
        results = [g.update(i * 0.05, False, False) for i in range(1, 30)]
        self.assertEqual(sum(r.request for r in results), 1)
        self.assertAlmostEqual(results[9].quiet_s, 0.45)

    def test_motion_resets_quiet(self):
        g = HandGate()
        g.update(0, True, False)
        for i in range(1, 8):
            self.assertFalse(g.update(i * 0.05, False, False).request)
        self.assertFalse(g.update(0.4, False, True).request)
        for i in range(9, 17):
            self.assertFalse(g.update(i * 0.05, False, False).request)
        self.assertTrue(any(g.update(i * 0.05, False, False).request for i in range(17, 22)))

    def test_hand_returns(self):
        g = HandGate()
        g.update(0, True, False)
        for i in range(1, 8):
            g.update(i * 0.05, False, False)
        self.assertEqual(g.update(0.4, True, False).state, "HAND_IN")
        self.assertFalse(g.update(0.45, False, False).request)

    def test_gap_disarms(self):
        g = HandGate()
        g.update(0, True, False)
        g.update(0.05, False, False)
        self.assertEqual(g.update(0.4, False, False).reason, "frame_gap_reset")
        self.assertFalse(any(g.update(0.4 + i * 0.05, False, False).request for i in range(1, 20)))

    def test_second_cycle(self):
        g = HandGate()
        times = []
        for i in range(40):
            if g.update(i * 0.05, i in (0, 20), False).request:
                times.append(i)
        self.assertEqual(len(times), 2)

    def test_invalid_time(self):
        g = HandGate()
        g.update(0, False, False)
        with self.assertRaises(ValueError):
            g.update(0, False, False)

    def test_min_frames(self):
        g = HandGate(0.1, 5, 1)
        g.update(0, True, False)
        for i in range(1, 5):
            self.assertFalse(g.update(i * 0.1, False, False).request)
        self.assertTrue(g.update(0.5, False, False).request)


if __name__ == "__main__":
    unittest.main()
