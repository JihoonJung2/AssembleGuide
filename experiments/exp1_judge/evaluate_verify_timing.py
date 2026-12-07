#!/usr/bin/env python3
"""Compare candidate VERIFY_REQUEST events against hand/work-interval GT.

This evaluates event TIMING only; it does not evaluate assembly correctness.
An event matches one placement step iff it occurs at/after HAND_OUT and strictly
before the next HAND_IN. Events during a hand interval are early; unassigned events
are extraneous. Each placement step receives at most one matching request.

Example:
python scripts/evaluate_verify_timing.py \
 --gt results/exp1/ground_truth/D02_P1_01_TOP_steps.csv \
 --requests results/exp1/state_machine_v2/D02_P1_01_TOP/verify_requests.csv \
 --output results/exp1/timing_review/D02_P1_01_TOP
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_rows(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save_rows(path: Path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(gt_path: Path, req_path: Path):
    gt_src = read_rows(gt_path)
    req_src = read_rows(req_path)
    if not gt_src:
        raise ValueError("GT에 손 작업 구간이 없습니다")
    required = {"step", "hand_in_s", "hand_out_s", "placement"}
    if not required.issubset(gt_src[0]):
        raise ValueError(f"GT 필수 열: {sorted(required)}")
    gt = []
    for r in gt_src:
        row = {
            "step": int(r["step"]),
            "hand_in_s": float(r["hand_in_s"]),
            "hand_out_s": float(r["hand_out_s"]),
            "placement": int(r["placement"]),
            "block": r.get("block", ""),
        }
        if row["placement"] not in (0, 1):
            raise ValueError("placement는 0 또는 1이어야 합니다")
        if not row["hand_in_s"] < row["hand_out_s"]:
            raise ValueError(f"잘못된 구간: {row['step']}")
        gt.append(row)
    gt.sort(key=lambda r: r["hand_in_s"])
    for idx, r in enumerate(gt):
        if idx and gt[idx - 1]["hand_out_s"] > r["hand_in_s"]:
            raise ValueError("GT 손 작업 구간이 서로 겹칩니다")
        if idx and gt[idx - 1]["step"] >= r["step"]:
            raise ValueError("step 정렬이 올바르지 않습니다")
    if req_src and "time_s" not in req_src[0]:
        raise ValueError("요청 CSV에 time_s 열이 필요합니다")
    req_times = sorted(float(r["time_s"]) for r in req_src)
    if any(t < 0 for t in req_times):
        raise ValueError("음수 요청 시각이 존재합니다")

    matched = {r["step"]: [] for r in gt}
    events = []
    for t in req_times:
        work = next((r for r in gt if r["hand_in_s"] <= t < r["hand_out_s"]), None)
        if work is not None:
            events.append(
                {
                    "time_s": round(t, 3),
                    "step": work["step"],
                    "status": "EARLY_DURING_HAND",
                    "latency_s": "",
                }
            )
            continue
        candidate = None
        for i, r in enumerate(gt):
            next_in = gt[i + 1]["hand_in_s"] if i + 1 < len(gt) else float("inf")
            if r["hand_out_s"] <= t < next_in:
                candidate = r
                break
        if candidate is None:
            events.append(
                {"time_s": round(t, 3), "step": "", "status": "EXTRA_OUTSIDE_STEP", "latency_s": ""}
            )
        elif candidate["placement"] == 0:
            events.append(
                {
                    "time_s": round(t, 3),
                    "step": candidate["step"],
                    "status": "EXTRA_NO_PLACEMENT",
                    "latency_s": "",
                }
            )
        elif matched[candidate["step"]]:
            events.append(
                {
                    "time_s": round(t, 3),
                    "step": candidate["step"],
                    "status": "DUPLICATE",
                    "latency_s": round(t - candidate["hand_out_s"], 3),
                }
            )
        else:
            matched[candidate["step"]].append(t)
            events.append(
                {
                    "time_s": round(t, 3),
                    "step": candidate["step"],
                    "status": "MATCHED",
                    "latency_s": round(t - candidate["hand_out_s"], 3),
                }
            )

    step_rows = []
    for r in gt:
        times = matched[r["step"]]
        status = "NOT_PLACED" if r["placement"] == 0 else ("MATCHED" if times else "MISSING")
        step_rows.append(
            {
                "step": r["step"],
                "block": r["block"],
                "placement": r["placement"],
                "hand_in_s": r["hand_in_s"],
                "hand_out_s": r["hand_out_s"],
                "verify_time_s": round(times[0], 3) if times else "",
                "latency_s": round(times[0] - r["hand_out_s"], 3) if times else "",
                "status": status,
            }
        )
    placed = [r for r in gt if r["placement"] == 1]
    matched_events = [e for e in events if e["status"] == "MATCHED"]
    latencies = [float(e["latency_s"]) for e in matched_events]
    summary = {
        "session": gt_path.stem.removesuffix("_steps"),
        "placement_steps": len(placed),
        "matched_steps": len(matched_events),
        "missing_steps": len(placed) - len(matched_events),
        "request_count": len(events),
        "early_events": sum(e["status"] == "EARLY_DURING_HAND" for e in events),
        "duplicate_events": sum(e["status"] == "DUPLICATE" for e in events),
        "other_extra_events": sum(
            e["status"] in ("EXTRA_NO_PLACEMENT", "EXTRA_OUTSIDE_STEP") for e in events
        ),
        "mean_request_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else "",
    }
    return summary, step_rows, events


def main():
    parser = argparse.ArgumentParser(
        description="검증 요청 시각 vs 손 작업/블록 배치 GT (정오 판정 아님)"
    )
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--requests", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    a = parser.parse_args()
    summary, steps, events = evaluate(a.gt, a.requests)
    save_rows(a.output / "summary.csv", [summary], list(summary))
    save_rows(a.output / "step_alignment.csv", steps, list(steps[0]))
    save_rows(a.output / "request_audit.csv", events, ["time_s", "step", "status", "latency_s"])
    print(
        f"{summary['session']}: 배치 {summary['placement_steps']}개 / 요청 대응 {summary['matched_steps']}개 / 누락 {summary['missing_steps']}개"
    )
    print(
        f"조기 {summary['early_events']} / 중복 {summary['duplicate_events']} / 기타 불필요 {summary['other_extra_events']}"
    )
    print(f"요청 지연(대응된 건만): {summary['mean_request_latency_s']}초")
    print(f"저장 위치: {a.output}")
    print(
        "주의: 손 이탈 이후 VERIFY_REQUEST 후보의 시간상 대응 평가일 뿐, 조립 정오 판정이 아닙니다."
    )


if __name__ == "__main__":
    main()
