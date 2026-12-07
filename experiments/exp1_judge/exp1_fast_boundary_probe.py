#!/usr/bin/env python3
"""AssembleGuide Exp1: fast hand-exit boundary candidates (offline v4 probe).

Input: v3 state_machine_frames.csv. This is an *experimental probe*;
it does not replace the v3 verification state machine or A/C correctness checks.
"""

from __future__ import annotations

import argparse
import csv
from collections import deque
from pathlib import Path


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def propose_boundaries(
    rows: list[dict],
    exit_ms: int = 230,
    quiet_frames: int = 5,
    hand_window: int = 8,
    hand_confirm: int = 3,
    min_change: float = 0.01,
    min_gap_ms: int = 700,
) -> list[dict]:
    """Tentative hand-exit proposals; intentionally NOT VERIFY_REQUEST events."""
    proposals: list[dict] = []
    recent_hand: deque[int] = deque(maxlen=hand_window)
    last_raw_t: int | None = None
    quiet_run = 0
    armed = False
    last_candidate_t = -(10**9)
    last_t = -1
    last_frame = -1

    for r in rows:
        t = int(r["timestamp_ms"])
        f = int(r["frame"])
        if t <= last_t or f <= last_frame:
            raise ValueError("프레임이나 타임스탬프가 증가하지 않습니다")
        last_t, last_frame = t, f
        raw = int(r["hand_detected"]) == 1
        moving = int(r["motion_active"]) == 1
        recent_hand.append(int(raw))
        if raw:
            last_raw_t = t
        quiet_run = 0 if moving else quiet_run + 1
        if sum(recent_hand) >= hand_confirm:
            armed = True
        if not armed or last_raw_t is None or raw:
            continue
        if t - last_raw_t < exit_ms or quiet_run < quiet_frames:
            continue
        if t - last_candidate_t < min_gap_ms:
            continue
        if r["state"] not in {"WORK_ACTIVE", "STABILIZING", "DEFERRED_WORK"}:
            continue
        change = float(r["change_ratio"])
        if change < min_change:
            continue
        proposals.append(
            {
                "frame": f,
                "time_s": round(t / 1000.0, 3),
                "change_ratio": round(change, 6),
                "state": r["state"],
                "quiet_frames": quiet_run,
                "raw_absence_ms": t - last_raw_t,
                "kind": "FAST_EXIT_CANDIDATE",
            }
        )
        armed = False  # rearm only after further confirmed raw hand detections
        recent_hand.clear()
        last_candidate_t = t
    return proposals


def compare_to_gt(times: list[float], gt: list[float], max_delay: float = 1.5) -> dict:
    """Simple ordered non-reuse match. Earlier-than-GT events remain extras."""
    matched: list[tuple[int, float, float]] = []
    unassigned: list[float] = []
    next_gt = 0
    for t in sorted(times):
        while next_gt < len(gt) and t > gt[next_gt] + max_delay:
            next_gt += 1
        if next_gt < len(gt) and gt[next_gt] <= t <= gt[next_gt] + max_delay:
            matched.append((next_gt + 1, t, round(t - gt[next_gt], 3)))
            next_gt += 1
        else:
            unassigned.append(t)
    matched_steps = {x[0] for x in matched}
    return {
        "matched": matched,
        "missing": [i + 1 for i in range(len(gt)) if i + 1 not in matched_steps],
        "extra": unassigned,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="연속 배치 손 이탈 경계 후보 실험 (v3 파일 변경 없음)")
    p.add_argument("--state", type=Path, required=True, help="v3 state_machine_frames.csv 경로")
    p.add_argument("--output", type=Path, required=True, help="후보 결과 CSV 경로")
    p.add_argument("--gt-exits", default="", help="GT 손 이탈 시각, 초 단위 쉼표 구분")
    p.add_argument("--old-requests", type=Path, help="v3 verify_requests.csv 경로 (비교용)")
    p.add_argument("--exit-ms", type=int, default=230)
    p.add_argument("--quiet-frames", type=int, default=5)
    p.add_argument("--hand-window", type=int, default=8)
    p.add_argument("--hand-confirm", type=int, default=3)
    p.add_argument("--min-change", type=float, default=0.01)
    p.add_argument("--min-gap-ms", type=int, default=700)
    p.add_argument("--max-delay", type=float, default=1.5)
    a = p.parse_args()
    if (
        min(a.exit_ms, a.min_gap_ms) < 0
        or a.quiet_frames < 1
        or a.hand_window < 1
        or not 1 <= a.hand_confirm <= a.hand_window
        or not 0 < a.min_change < 1
        or a.max_delay <= 0
    ):
        p.error("매개변수 범위가 올바르지 않습니다")
    rows = read_csv(a.state)
    if not rows:
        p.error("상태 머신 CSV가 비어 있습니다")
    props = propose_boundaries(
        rows,
        exit_ms=a.exit_ms,
        quiet_frames=a.quiet_frames,
        hand_window=a.hand_window,
        hand_confirm=a.hand_confirm,
        min_change=a.min_change,
        min_gap_ms=a.min_gap_ms,
    )
    fields = ["frame", "time_s", "change_ratio", "state", "quiet_frames", "raw_absence_ms", "kind"]
    write_csv(a.output, props, fields)
    print(f"빠른 작업 경계 후보: {len(props)}건")
    print(f"결과: {a.output}")
    for r in props:
        print(
            f"  {r['time_s']:.3f}s | raw_absence={r['raw_absence_ms']}ms | change={r['change_ratio']:.2%} | {r['state']}"
        )
    gt = [float(s) for s in a.gt_exits.split(",") if s.strip()]
    if gt:
        print("\n[후보만 GT 비교: 정식 판정 아님]")
        result = compare_to_gt([r["time_s"] for r in props], gt, max_delay=a.max_delay)
        print(
            f"대응 {len(result['matched'])}/{len(gt)} | 누락 단계 {result['missing']} | 대응되지 않은 후보 {result['extra']}"
        )
        for step, t, delay in result["matched"]:
            print(f"  배치 {step}: 후보 {t:.3f}s, 손 이탈 후 {delay:.3f}s")
        if a.old_requests:
            old = read_csv(a.old_requests)
            baseline = compare_to_gt([float(r["time_s"]) for r in old], gt, max_delay=a.max_delay)
            print(
                f"\n[v3 비교] 대응 {len(baseline['matched'])}/{len(gt)} | 누락 단계 {baseline['missing']} | 추가 후보 {baseline['extra']}"
            )
    print(
        "\n주의: 이는 raw hand 미검출을 바탕으로 한 실험 후보로, 실제 손가림 중 조기 후보가 발생할 수 있습니다."
    )
    print(
        "GT의 손 이탈보다 앞선 후보와 중복 후보를 반드시 점검한 뒤 v4 VERIFY 로직 반영 여부를 결정하세요."
    )


if __name__ == "__main__":
    main()
