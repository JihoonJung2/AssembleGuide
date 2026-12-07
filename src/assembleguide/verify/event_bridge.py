"""AssembleGuide B: replay VERIFY_REQUEST events through the independent verify core.

Does NOT infer bricks from video. External A/C observations must be supplied as JSON.
No observed data => UNKNOWN, never CORRECT. A caller advances an expected step only
when verify_majority returns CORRECT. This program is an offline replay tool, not
an integrated real-time pipeline.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .core import ExpectedStep, Observation, Verdict, verify_majority


@dataclass(frozen=True)
class Event:
    frame: int
    time_s: float


def load_requests(path: Path) -> list[Event]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"frame", "time_s"}.issubset(reader.fieldnames):
            raise ValueError("verify_requests.csv requires frame,time_s columns")
        events = [Event(int(r["frame"]), float(r["time_s"])) for r in reader]
    if len({e.frame for e in events}) != len(events):
        raise ValueError("Repeated VERIFY_REQUEST frame")
    if any(
        events[i].frame >= events[i + 1].frame or events[i].time_s >= events[i + 1].time_s
        for i in range(len(events) - 1)
    ):
        raise ValueError("VERIFY_REQUEST timestamps must be strictly increasing")
    return events


def load_expected(path: Path) -> list[ExpectedStep]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, list) or not obj:
        raise ValueError("Expected steps JSON must be a non-empty array")
    steps = [ExpectedStep(**x) for x in obj]
    ids = [s.step_id for s in steps]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate expected step_id")
    return steps


def load_observations(path: Path) -> dict[int, list[Observation]]:
    """JSON: {"by_frame": {"183": [{Observation fields}, ...]}}."""
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or not isinstance(obj.get("by_frame"), dict):
        raise ValueError('Observation JSON must contain an object "by_frame"')
    observations: dict[int, list[Observation]] = {}
    for frame, values in obj["by_frame"].items():
        if not isinstance(values, list):
            raise ValueError(f"Observations for frame {frame} must be an array")
        observations[int(frame)] = [Observation(**o) for o in values]
    return observations


def replay(
    events: Iterable[Event],
    expected_steps: list[ExpectedStep],
    observations: dict[int, list[Observation]],
    *,
    min_confidence: float = 0.6,
    min_agreeing_frames: int = 3,
    min_agreement_fraction: float = 0.6,
) -> list[dict]:
    """No auto-advance on UNKNOWN/NO_CHANGE/errors; each event is evaluated once."""
    next_step_index = 0
    rows: list[dict] = []
    for event in events:
        if next_step_index >= len(expected_steps):
            verdict = Verdict("UNKNOWN", details="No remaining expected step; review extra request")
            step_id = ""
        else:
            expected = expected_steps[next_step_index]
            step_id = expected.step_id
            verdict = verify_majority(
                expected,
                observations.get(event.frame, []),
                min_confidence=min_confidence,
                min_agreeing_frames=min_agreeing_frames,
                min_agreement_fraction=min_agreement_fraction,
            )
        advanced = verdict.status == "CORRECT"
        if advanced:
            next_step_index += 1
        rows.append(
            {
                "request_frame": event.frame,
                "request_time_s": event.time_s,
                "expected_step_id": step_id,
                "status": verdict.status,
                "errors": ";".join(verdict.errors),
                "winning_votes": verdict.winning_votes,
                "total_frames": verdict.total_frames,
                "advanced": int(advanced),
                "details": verdict.details,
                "completed_steps": next_step_index,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline VERIFY_REQUEST replay for B verification core"
    )
    parser.add_argument("--requests", required=True, type=Path)
    parser.add_argument(
        "--expected",
        required=True,
        type=Path,
        help="Team's expected step sequence; sample file is MOCK ONLY",
    )
    parser.add_argument(
        "--observations",
        required=True,
        type=Path,
        help="A/C observations keyed by VERIFY_REQUEST frame; sample is MOCK ONLY",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--source",
        choices=["MOCK", "AC_EXTERNAL"],
        default="MOCK",
        help="Label provenance; AC_EXTERNAL only for genuinely measured A/C results",
    )
    a = parser.parse_args()
    events = load_requests(a.requests)
    steps = load_expected(a.expected)
    obs = load_observations(a.observations)
    rows = replay(events, steps, obs)
    a.output.mkdir(parents=True, exist_ok=True)
    output = a.output / "verification_events.csv"
    fields = [
        "request_frame",
        "request_time_s",
        "expected_step_id",
        "status",
        "errors",
        "winning_votes",
        "total_frames",
        "advanced",
        "details",
        "completed_steps",
        "source",
    ]
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({**r, "source": a.source})
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(
        f"VERIFY_REQUEST 입력: {len(events)} / 조립 단계 완료: {sum(r['advanced'] for r in rows)}/{len(steps)}"
    )
    print("판정 분포:", ", ".join(f"{k}={v}" for k, v in counts.items()) or "없음")
    print(f"출력: {output}")
    if a.source == "MOCK":
        print("[MOCK ONLY] 테스트용 A/C 데이터를 사용한 파이프라인 점검. 실제 조립 정오 판정 아님.")
    else:
        print("[EXTERNAL DATA] 원본 A/C 측정과 설계 GT 품질은 별도 검증해야 함.")


if __name__ == "__main__":
    main()
