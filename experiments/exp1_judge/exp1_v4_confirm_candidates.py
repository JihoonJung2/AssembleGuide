#!/usr/bin/env python3
"""AssembleGuide Experiment 1: conservative OFFLINE v4 fast-boundary confirmation.

This is a diagnostic candidate generator, NOT production VERIFY_REQUEST logic.
It re-checks fast hand-exit proposals after a short additional observation window,
then deduplicates accepted candidates with v3 requests. No video reprocessing.

Inputs: precomputed v3 state_machine_frames.csv, fast_candidates.csv,
        and v3 verify_requests.csv.
"""

from __future__ import annotations

import argparse
import csv
from bisect import bisect_left
from pathlib import Path


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def confirm_fast_candidates(
    states: list[dict],
    candidates: list[dict],
    *,
    confirm_ms: int = 180,
    max_motion_frames: int = 1,
    quiet_tail_frames: int = 3,
    min_change: float = 0.010,
):
    """Confirm a candidate ONLY if the following 180ms stays hand-free and quiet.

    This cannot catch MediaPipe false negatives that persist through the whole
    window. It is not evidence of physically clear hands or correct placements.
    """
    if not states:
        raise ValueError("상태 머신 CSV가 비어 있습니다")
    ts = [int(r["timestamp_ms"]) for r in states]
    if any(a >= b for a, b in zip(ts, ts[1:])):
        raise ValueError("상태 머신 타임스탬프가 증가해야 합니다")
    approved, rejected = [], []
    for c in candidates:
        candidate_t_ms = round(float(c["time_s"]) * 1000)
        start = bisect_left(ts, candidate_t_ms)
        end = bisect_left(ts, candidate_t_ms + confirm_ms)
        base = {
            "fast_time_s": round(float(c["time_s"]), 3),
            "confirm_time_s": "",
            "status": "REJECTED",
            "reason": "",
            "motion_frames": "",
            "change_ratio_at_confirmation": "",
        }
        if start >= len(states) or end >= len(states):
            base["reason"] = "VIDEO_ENDED_BEFORE_CONFIRMATION"
            rejected.append(base)
            continue
        window = states[start : end + 1]
        motion_count = sum(int(r["motion_active"]) for r in window)
        base["motion_frames"] = motion_count
        last = window[-1]
        change = float(last["change_ratio"])
        base["change_ratio_at_confirmation"] = round(change, 6)
        base["confirm_time_s"] = round(ts[end] / 1000, 3)

        if any(int(r["hand_detected"]) for r in window):
            base["reason"] = "HAND_REAPPEARED"
        elif motion_count > max_motion_frames or any(
            int(r["motion_active"]) for r in window[-quiet_tail_frames:]
        ):
            base["reason"] = "MOTION_NOT_STABLE"
        elif change < min_change:
            base["reason"] = "CHANGE_BELOW_THRESHOLD"
        else:
            base["status"] = "CONFIRMED_CANDIDATE"
            base["reason"] = ""
            approved.append(base)
            continue
        rejected.append(base)
    return approved, rejected


def fuse_confirmed(approved: list[dict], v3: list[dict], *, dedup_ms: int = 1000):
    """Match each confirmed FAST to at most one v3 event within tolerance."""
    fast = sorted(approved, key=lambda r: float(r["confirm_time_s"]))
    old = sorted(v3, key=lambda r: float(r["time_s"]))
    used = set()
    output = []
    for f in fast:
        t = float(f["confirm_time_s"])
        matches = [
            (abs(t - float(v["time_s"])), j)
            for j, v in enumerate(old)
            if j not in used and abs(t - float(v["time_s"])) * 1000 <= dedup_ms
        ]
        if matches:
            _, j = min(matches)
            used.add(j)
            output.append(
                {
                    "time_s": round(t, 3),
                    "source": "CONFIRMED_FAST+V3",
                    "fast_time_s": f["fast_time_s"],
                    "v3_time_s": old[j]["time_s"],
                    "status": "OFFLINE_CANDIDATE",
                }
            )
        else:
            output.append(
                {
                    "time_s": round(t, 3),
                    "source": "CONFIRMED_FAST_ONLY",
                    "fast_time_s": f["fast_time_s"],
                    "v3_time_s": "",
                    "status": "OFFLINE_CANDIDATE",
                }
            )
    for j, v in enumerate(old):
        if j not in used:
            output.append(
                {
                    "time_s": v["time_s"],
                    "source": "V3_ONLY",
                    "fast_time_s": "",
                    "v3_time_s": v["time_s"],
                    "status": "OFFLINE_CANDIDATE",
                }
            )
    return sorted(output, key=lambda r: float(r["time_s"]))


def match_to_gt(rows: list[dict], gt: list[float], max_delay: float = 1.5):
    """Ordered match, no re-use; match is a timing proxy, not correctness."""
    matched = []
    extra = []
    j = 0
    for r in sorted(rows, key=lambda x: float(x["time_s"])):
        t = float(r["time_s"])
        while j < len(gt) and t > gt[j] + max_delay:
            j += 1
        if j < len(gt) and gt[j] <= t <= gt[j] + max_delay:
            matched.append((j + 1, round(t - gt[j], 3)))
            j += 1
        else:
            extra.append(round(t, 3))
    return matched, [i + 1 for i in range(len(gt)) if i + 1 not in {p for p, _ in matched}], extra


def main():
    p = argparse.ArgumentParser(description="B 파트 v4: FAST 후보 확인 + v3 오프라인 중복 통합")
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--fast", type=Path, required=True)
    p.add_argument("--v3", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--confirm-ms", type=int, default=180)
    p.add_argument("--max-motion-frames", type=int, default=1)
    p.add_argument("--quiet-tail-frames", type=int, default=3)
    p.add_argument("--min-change", type=float, default=0.010)
    p.add_argument("--dedup-ms", type=int, default=1000)
    p.add_argument("--gt-exits", default="")
    p.add_argument("--max-delay", type=float, default=1.5)
    a = p.parse_args()
    if (
        a.confirm_ms < 0
        or a.max_motion_frames < 0
        or a.quiet_tail_frames < 1
        or not 0 < a.min_change < 1
        or a.dedup_ms < 0
        or a.max_delay <= 0
    ):
        p.error("매개변수 범위를 확인하세요")

    states = read_csv(a.state)
    fast = read_csv(a.fast)
    v3 = read_csv(a.v3)
    approved, rejected = confirm_fast_candidates(
        states,
        fast,
        confirm_ms=a.confirm_ms,
        max_motion_frames=a.max_motion_frames,
        quiet_tail_frames=a.quiet_tail_frames,
        min_change=a.min_change,
    )
    fused = fuse_confirmed(approved, v3, dedup_ms=a.dedup_ms)
    cols = [
        "fast_time_s",
        "confirm_time_s",
        "status",
        "reason",
        "motion_frames",
        "change_ratio_at_confirmation",
    ]
    write_csv(a.output_dir / "confirmed_fast.csv", approved, cols)
    write_csv(a.output_dir / "rejected_fast.csv", rejected, cols)
    write_csv(
        a.output_dir / "fused_candidates.csv",
        fused,
        ["time_s", "source", "fast_time_s", "v3_time_s", "status"],
    )
    print(
        f"FAST 원본 {len(fast)}건 → 추가 확인 통과 {len(approved)}건 / 보류·제외 {len(rejected)}건"
    )
    for r in rejected:
        print(f"  제외: {float(r['fast_time_s']):.3f}s | {r['reason']}")
    print(f"기존 v3 {len(v3)}건 → 통합 후보 {len(fused)}건")
    for r in fused:
        print(f"  {float(r['time_s']):.3f}s | {r['source']}")
    print("결과 폴더:", a.output_dir)
    if a.gt_exits:
        gt = [float(x.strip()) for x in a.gt_exits.split(",") if x.strip()]
        m, missing, extras = match_to_gt(fused, gt, max_delay=a.max_delay)
        print(f"[GT 시간 대응] {len(m)}/{len(gt)} | 누락 {missing} | 미대응 후보 {extras}")
        for k, dt in m:
            print(f"  배치 {k}: GT 손 이탈 후 {dt:.3f}초")
    print(
        "주의: v4는 실험용 오프라인 후보 비교이며, 실제 조립 정오 판정/VERIFY_REQUEST가 아닙니다."
    )
    print("지속적인 MediaPipe 미검출은 이 조건으로도 손가림과 구분할 수 없습니다.")


if __name__ == "__main__":
    main()
