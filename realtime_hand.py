"""Causal hand/motion gate for integration, NOT the offline v4.1 algorithm.
A request is an invitation to inspect a placement, never an assembly verdict.
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class GateResult:
    state: str
    request: bool = False
    quiet_s: float = 0.0
    reason: str = ""


class HandGate:
    def __init__(self, quiet_s=0.41, quiet_frames=5, max_gap_s=0.15):
        if not (
            math.isfinite(quiet_s)
            and math.isfinite(max_gap_s)
            and quiet_s > 0
            and quiet_frames >= 2
            and max_gap_s > 0
        ):
            raise ValueError("Invalid gate settings")
        self.quiet_s, self.quiet_frames, self.max_gap_s = quiet_s, quiet_frames, max_gap_s
        self.last_t = None
        self.armed = False
        self.quiet_start = None
        self.n_quiet = 0

    def reset_quiet(self):
        self.quiet_start = None
        self.n_quiet = 0

    def update(self, t, hand, motion):
        if not math.isfinite(t) or (self.last_t is not None and t <= self.last_t):
            raise ValueError("Timestamps must be finite and strictly increasing")
        gap = self.last_t is not None and t - self.last_t > self.max_gap_s
        self.last_t = t
        if gap:
            self.reset_quiet()
            self.armed = False
        if hand:
            self.armed = True
            self.reset_quiet()
            return GateResult("HAND_IN", reason="hand_detected")
        if gap:
            return GateResult("IDLE", reason="frame_gap_reset")
        if not self.armed:
            return GateResult("IDLE", reason="await_hand")
        if motion:
            self.reset_quiet()
            return GateResult("SETTLING", reason="motion")
        if self.quiet_start is None:
            self.quiet_start = t
        self.n_quiet += 1
        elapsed = t - self.quiet_start
        if elapsed + 1e-9 >= self.quiet_s and self.n_quiet >= self.quiet_frames:
            self.armed = False
            self.reset_quiet()
            return GateResult("JUDGE_REQUEST", True, elapsed, "quiet_after_hand")
        return GateResult("SETTLING", quiet_s=elapsed, reason="quiet_wait")
