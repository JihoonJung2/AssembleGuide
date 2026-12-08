#!/usr/bin/env python3
"""AssembleGuide B: six-session independent, timing-only validation GT audit.

Run from ~/Projects/AssembleGuide_local:
    python scripts/evaluate_exp1_validation_gt.py

The six rep03 GT files must be in results/exp1/validation/gt/.
GT action types are NOT inferred from color masks or candidate counts; this tool
assumes the six annotated intervals per session, as relevant, are PLACE events,
according to the user's separate manual action labels. The evaluation is a
candidate-timing proxy, NOT assembly correctness or true online performance.
No algorithm parameters are changed. Rep04 test data are not used.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean

SESSIONS = [f"D{d:02d}_P{p}_03" for d in (1, 2) for p in (1, 2, 3)]
METHODS = {
    "v3": "state_machine_v3/verify_requests.csv",
    "v4": "v4_confirm/fused_candidates.csv",
    "v4.1": "v4_1_guard/candidates.csv",
}
MAX_DELAY_S = 1.5


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def match(gt: list[dict[str, str]], candidates: list[dict[str, str]]):
    intervals = sorted(
        [(int(g["step"]), float(g["t_hand_in"]), float(g["t_hand_out"])) for g in gt],
        key=lambda x: x[1],
    )
    times = sorted((float(c["time_s"]), c.get("source", "v3")) for c in candidates)
    used: set[int] = set()
    match_events: list[dict] = []
    missed: list[int] = []
    delays: list[float] = []
    for i, (step, _hand_in, hand_out) in enumerate(intervals):
        next_in = intervals[i + 1][1] if i + 1 < len(intervals) else float("inf")
        limit = min(hand_out + MAX_DELAY_S, next_in)
        # One-to-one, earliest valid candidate after the actual hand exit.
        index = next(
            (j for j, (t, _) in enumerate(times) if j not in used and hand_out <= t <= limit),
            None,
        )
        if index is None:
            missed.append(step)
        else:
            used.add(index)
            t, src = times[index]
            delay = t - hand_out
            delays.append(delay)
            match_events.append(
                {
                    "type": "MATCH",
                    "step": step,
                    "time_s": round(t, 3),
                    "delay_s": round(delay, 3),
                    "source": src,
                }
            )

    unmatched: list[dict] = []
    for j, (t, src) in enumerate(times):
        if j in used:
            continue
        early_steps = [step for step, start, end in intervals if start <= t < end]
        unmatched.append(
            {
                "type": "EARLY_DURING_HAND" if early_steps else "OTHER_UNMATCHED",
                "step": early_steps[0] if early_steps else "",
                "time_s": round(t, 3),
                "delay_s": "",
                "source": src,
            }
        )

    return intervals, delays, missed, match_events, unmatched


def main() -> None:
    root = Path.cwd()
    base = root / "results/exp1/validation"
    files = []
    for session in SESSIONS:
        files.append(base / "gt" / f"{session}_TOP_hand_gt_manual.csv")
        files.extend(base / session / subpath for subpath in METHODS.values())
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise SystemExit("필요한 입력 CSV가 없습니다:\n" + "\n".join(missing))

    summary: list[dict] = []
    events: list[dict] = []
    totals = {
        m: {"gt": 0, "matched": 0, "candidates": 0, "early": 0, "extra": 0, "delays": []}
        for m in METHODS
    }
    for session in SESSIONS:
        gt = read_csv(base / "gt" / f"{session}_TOP_hand_gt_manual.csv")
        if not gt:
            raise SystemExit(f"GT 파일이 비어 있습니다: {session}")
        print(f"\n[{session}] GT {len(gt)}구간")
        for method, subpath in METHODS.items():
            candidates = read_csv(base / session / subpath)
            intervals, delays, missed, matched_events, unmatched = match(gt, candidates)
            early = [x for x in unmatched if x["type"] == "EARLY_DURING_HAND"]
            row = {
                "session": session,
                "method": method,
                "gt_places": len(intervals),
                "matched": len(delays),
                "missed": len(missed),
                "candidates": len(candidates),
                "unmatched": len(unmatched),
                "early_during_hand": len(early),
                "mean_delay_s": f"{mean(delays):.3f}" if delays else "",
                "missed_steps": ";".join(map(str, missed)),
                "unmatched_times_s": ";".join(str(x["time_s"]) for x in unmatched),
            }
            summary.append(row)
            for e in matched_events + unmatched:
                events.append({"session": session, "method": method, **e})
            for step in missed:
                events.append(
                    {
                        "session": session,
                        "method": method,
                        "type": "MISS",
                        "step": step,
                        "time_s": "",
                        "delay_s": "",
                        "source": "",
                    }
                )
            total = totals[method]
            total["gt"] += len(intervals)
            total["matched"] += len(delays)
            total["candidates"] += len(candidates)
            total["extra"] += len(unmatched)
            total["early"] += len(early)
            total["delays"].extend(delays)
            print(
                f"  {method:<4} 대응 {len(delays)}/{len(intervals)} | 누락 {missed or '-'} | "
                f"미대응 {len(unmatched)} (손동작 중 {len(early)}) | 지연 {row['mean_delay_s']}s"
            )

    out_summary = base / "validation_gt_evaluation_summary.csv"
    out_events = base / "validation_gt_evaluation_events.csv"
    write_csv(out_summary, summary, list(summary[0]))
    write_csv(
        out_events, events, ["session", "method", "type", "step", "time_s", "delay_s", "source"]
    )

    print("\n===== VALIDATION 6개 영상 전체 =====")
    for method, r in totals.items():
        rate = 100 * r["matched"] / r["gt"]
        delay = f"{mean(r['delays']):.3f}s" if r["delays"] else "-"
        print(
            f"{method}: 대응 {r['matched']}/{r['gt']} ({rate:.1f}%) | "
            f"후보 {r['candidates']} | 미대응 {r['extra']} | 손동작 중 조기 후보 {r['early']} | "
            f"평균 지연 {delay}"
        )
    print("\n결과 저장:", out_summary, "및", out_events)
    print(
        "주의: 독립 GT를 이용한 오프라인 시간 기준 후보 대응 지표이며, 블록 조립 정오 정확도는 아님."
    )


if __name__ == "__main__":
    # 옵션 없음: --help 는 설명만 보여주고 끝냄 (실수로 실행돼 결과 파일을 쓰지 않게)
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
