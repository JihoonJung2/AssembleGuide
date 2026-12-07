"""AssembleGuide B / independent verification core (integration-ready prototype).

Inputs are already interpreted results from A (change/board position/layer)
and C (recognized brick and confidence). This module performs no image inference.

All thresholds are demonstration defaults, not measured accuracy claims.
No assembly step advances automatically: the caller owns sequence updates.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ExpectedStep:
    step_id: int
    brick_id: str
    stud_x: int
    stud_y: int
    layer: int
    orientation: int | None = None


@dataclass(frozen=True)
class Observation:
    # A: board change + discrete stud coordinates and layer
    change_detected: bool | None
    stud_x: int | None
    stud_y: int | None
    layer: int | None
    # C: classification + calibrated confidence (if available)
    brick_id: str | None
    confidence: float | None
    # Optional, only when a reliable orientation estimator is available
    orientation: int | None = None


@dataclass(frozen=True)
class Verdict:
    status: str
    errors: tuple[str, ...] = ()
    winning_votes: int = 0
    total_frames: int = 0
    details: str = ""


# Statuses: CORRECT, WRONG_BLOCK, WRONG_POSITION, WRONG_LAYER,
# WRONG_ORIENTATION, MULTIPLE_ERRORS, NO_CHANGE, UNKNOWN.


def verify_frame(
    expected: ExpectedStep,
    observed: Observation,
    *,
    min_confidence: float = 0.60,
) -> Verdict:
    """Classify ONE observation. Missing/uncertain evidence never yields CORRECT."""
    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence must be between 0 and 1")

    if observed.change_detected is False:
        return Verdict("NO_CHANGE", details="A reported no committed board change")
    if observed.change_detected is None:
        return Verdict("UNKNOWN", details="Missing A change result")
    if observed.confidence is not None and not 0.0 <= observed.confidence <= 1.0:
        raise ValueError("observation.confidence must be between 0 and 1")
    if (
        observed.brick_id is None
        or observed.confidence is None
        or observed.confidence < min_confidence
        or observed.stud_x is None
        or observed.stud_y is None
        or observed.layer is None
        or (expected.orientation is not None and observed.orientation is None)
    ):
        return Verdict("UNKNOWN", details="Missing or low-confidence A/C result")

    errors = []
    if observed.brick_id != expected.brick_id:
        errors.append("WRONG_BLOCK")
    if (observed.stud_x, observed.stud_y) != (expected.stud_x, expected.stud_y):
        errors.append("WRONG_POSITION")
    if observed.layer != expected.layer:
        errors.append("WRONG_LAYER")
    if expected.orientation is not None and observed.orientation != expected.orientation:
        errors.append("WRONG_ORIENTATION")

    if not errors:
        return Verdict("CORRECT")
    return Verdict(errors[0] if len(errors) == 1 else "MULTIPLE_ERRORS", tuple(errors))


def verify_majority(
    expected: ExpectedStep,
    frames: Sequence[Observation],
    *,
    min_confidence: float = 0.60,
    min_agreeing_frames: int = 3,
    min_agreement_fraction: float = 0.60,
) -> Verdict:
    """Temporal majority. Unknowns remain in the denominator (conservative).

    This is not an independent-probability confidence estimate: neighboring
    video frames are correlated. Tune only with separate validation data.
    """
    if min_agreeing_frames < 1 or not 0.5 < min_agreement_fraction <= 1.0:
        raise ValueError("Invalid majority parameters")
    if not frames:
        return Verdict("UNKNOWN", total_frames=0, details="No observations")

    decisions = [verify_frame(expected, f, min_confidence=min_confidence) for f in frames]
    counted = Counter((d.status, d.errors) for d in decisions if d.status != "UNKNOWN")
    if not counted:
        return Verdict(
            "UNKNOWN", total_frames=len(frames), details="No sufficiently complete observations"
        )
    (status, errors), n = counted.most_common(1)[0]
    if n < min_agreeing_frames or n / len(frames) < min_agreement_fraction:
        return Verdict(
            "UNKNOWN",
            winning_votes=n,
            total_frames=len(frames),
            details="No sufficiently strong consistent majority",
        )
    return Verdict(status, errors, winning_votes=n, total_frames=len(frames))


if __name__ == "__main__":
    # SYNTHETIC illustration only: no real D2 result here.
    expected = ExpectedStep(step_id=1, brick_id="R2x4", stud_x=2, stud_y=3, layer=0)
    correct = Observation(True, 2, 3, 0, "R2x4", 0.93)
    uncertain = Observation(True, 2, 3, 0, "R2x4", 0.30)
    verdict = verify_majority(expected, [correct, correct, correct, uncertain, correct])
    print("[MOCK ONLY]", verdict)
