#!/usr/bin/env python3
"""Offline diagnostic: fuse v3 VERIFY_REQUEST candidates and fast hand-exit candidates.

Does NOT issue real VERIFY_REQUESTs, perform assembly verification, or alter v3 data.
Cross-source candidates within --dedup-ms are considered the same proposed step.
This heuristic must be validated against held-out GT; it is not production logic.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def load(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows and path.stat().st_size == 0:
        raise ValueError(f"Empty CSV: {path}")
    return rows


def gt_match(times, gt, max_delay):
    matched = []
    extras = []
    j = 0
    for t in sorted(times):
        while j < len(gt) and t > gt[j] + max_delay:
            j += 1
        if j < len(gt) and gt[j] <= t <= gt[j] + max_delay:
            matched.append((j + 1, round(t - gt[j], 3)))
            j += 1
        else:
            extras.append(t)
    return matched, [i + 1 for i in range(len(gt)) if i + 1 not in {x[0] for x in matched}], extras


def fuse(fast_rows, v3_rows, tolerance_s):
    fast = sorted(fast_rows, key=lambda r: float(r["time_s"]))
    v3 = sorted(v3_rows, key=lambda r: float(r["time_s"]))
    used_v3 = set()
    fused = []
    for f in fast:
        t = float(f["time_s"])
        options = [
            (abs(t - float(v["time_s"])), j)
            for j, v in enumerate(v3)
            if j not in used_v3 and abs(t - float(v["time_s"])) <= tolerance_s
        ]
        if options:
            _, j = min(options)
            used_v3.add(j)
            fused.append(
                {
                    "time_s": t,
                    "source": "FAST+V3",
                    "fast_time_s": t,
                    "v3_time_s": float(v3[j]["time_s"]),
                    "pair_gap_s": round(abs(t - float(v3[j]["time_s"])), 3),
                }
            )
        else:
            fused.append(
                {
                    "time_s": t,
                    "source": "FAST_ONLY",
                    "fast_time_s": t,
                    "v3_time_s": "",
                    "pair_gap_s": "",
                }
            )
    for j, v in enumerate(v3):
        if j not in used_v3:
            t = float(v["time_s"])
            fused.append(
                {
                    "time_s": t,
                    "source": "V3_ONLY",
                    "fast_time_s": "",
                    "v3_time_s": t,
                    "pair_gap_s": "",
                }
            )
    return sorted(fused, key=lambda r: r["time_s"])


def main():
    parser = argparse.ArgumentParser(
        description="v3 + fast 경계 후보 중복 정리 실험 (실제 검증 판정 아님)"
    )
    parser.add_argument("--fast", type=Path, required=True)
    parser.add_argument("--v3", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dedup-ms", type=int, default=1000)
    parser.add_argument("--gt-exits", default="")
    parser.add_argument("--max-delay", type=float, default=1.5)
    args = parser.parse_args()
    if args.dedup_ms < 0 or args.max_delay <= 0:
        parser.error("dedup-ms must be >=0 and max-delay >0")
    fast = load(args.fast)
    old = load(args.v3)
    fused = fuse(fast, old, args.dedup_ms / 1000)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["time_s", "source", "fast_time_s", "v3_time_s", "pair_gap_s"]
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(fused)
    print(f"원본 fast={len(fast)}건 / v3={len(old)}건 → 중복 통합 후 후보={len(fused)}건")
    for x in fused:
        print(
            f"  {x['time_s']:.3f}s | {x['source']}"
            + (f" | v3={x['v3_time_s']:.3f}s" if x["source"] == "FAST+V3" else "")
        )
    print("결과:", args.output)
    if args.gt_exits:
        gt = [float(x.strip()) for x in args.gt_exits.split(",") if x.strip()]
        matched, missing, extras = gt_match([x["time_s"] for x in fused], gt, args.max_delay)
        print(
            f"[GT 후보 시점 대응] {len(matched)}/{len(gt)} | 누락 {missing} | 미대응 후보 {extras}"
        )
        for step, delay in matched:
            print(f"  배치 {step}: GT 이후 {delay:.3f}초")
    print(
        "주의: 중복 통합은 시간 기준의 오프라인 후보 실험이며 정식 VERIFY_REQUEST 및 조립 정오 검증이 아닙니다."
    )


if __name__ == "__main__":
    main()
