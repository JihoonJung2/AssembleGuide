#!/usr/bin/env python3
"""18 team-test sessions: post-hoc hand-exit timing evaluation.

All hand intervals are eligible, including the transient interval.
This is not assembly correctness and not an independent blind Test.
Existing evaluation files are never overwritten.
"""
import csv
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "results/exp1"
OUT = EXP / "official18_hand_timing_posthoc"
METHODS = ("v4", "v4.1")
EXPECTED = {
    "v4": (100, 7, 5, 434.2),
    "v4.1": (99, 4, 4, 488.6),
}


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paths(session, method):
    rep = session[-2:]
    base = EXP if rep == "02" else EXP / (
        "validation" if rep == "03" else "test"
    )
    gt = base / "gt" / f"{session}_TOP_hand_gt_manual.csv"

    name = (
        "v4_confirm/fused_candidates.csv"
        if method == "v4"
        else "v4_1_guard/candidates.csv"
    )
    candidate = (
        EXP / name.split("/")[0] / session / name.split("/")[1]
        if rep == "02"
        else base / session / name
    )
    return gt, candidate


def main():
    if OUT.exists():
        raise SystemExit(f"[중단] 결과 폴더가 이미 존재함: {OUT}")

    manifest = read(ROOT / "splits/d2_sessions.csv")
    sessions = sorted(
        r["session_id"] for r in manifest if r["split"] == "test"
    )
    if len(sessions) != 18 or len(set(sessions)) != 18:
        raise ValueError("팀 공통 Test 18세션 확인 실패")

    details = []
    events = []
    totals = {
        m: {"gt": 0, "matched": 0, "unmatched": 0,
            "early": 0, "delays": []}
        for m in METHODS
    }

    for session in sessions:
        for method in METHODS:
            gt_path, candidate_path = paths(session, method)
            if not gt_path.is_file() or not candidate_path.is_file():
                raise FileNotFoundError(
                    f"입력 누락: {gt_path} 또는 {candidate_path}"
                )

            gt = read(gt_path)
            candidates = read(candidate_path)
            intervals = []
            prev_out = -1.0

            for i, row in enumerate(gt, 1):
                start = float(row["t_hand_in"])
                end = float(row["t_hand_out"])
                if (
                    int(row["step"]) != i
                    or not math.isfinite(start)
                    or not math.isfinite(end)
                    or not prev_out < start < end
                    or Path(row["video"]).stem != f"{session}_TOP"
                ):
                    raise ValueError(f"GT 오류: {session} step {i}")
                intervals.append((start, end))
                prev_out = end

            times = sorted(float(r["time_s"]) for r in candidates)
            if any(not math.isfinite(t) or t < 0 for t in times):
                raise ValueError(f"후보 시각 오류: {session}/{method}")

            used = set()
            delays = []

            for i, (_, hand_out) in enumerate(intervals):
                next_in = (
                    intervals[i + 1][0]
                    if i + 1 < len(intervals)
                    else float("inf")
                )
                limit = min(hand_out + 1.5, next_in)
                match = next(
                    (j for j, t in enumerate(times)
                     if j not in used and hand_out <= t <= limit),
                    None
                )

                if match is None:
                    events.append({
                        "session": session, "method": method,
                        "step": i + 1, "event": "MISS",
                        "time_s": "", "delay_s": ""
                    })
                else:
                    used.add(match)
                    delay = times[match] - hand_out
                    delays.append(delay)
                    events.append({
                        "session": session, "method": method,
                        "step": i + 1, "event": "MATCH",
                        "time_s": f"{times[match]:.3f}",
                        "delay_s": f"{delay:.3f}"
                    })

            extras = [t for j, t in enumerate(times) if j not in used]
            early = sum(
                any(a <= t < b for a, b in intervals) for t in extras
            )

            details.append({
                "session": session,
                "team_split": "test",
                "prior_exp1_split": {
                    "02": "development",
                    "03": "validation",
                    "04": "test",
                }[session[-2:]],
                "method": method,
                "gt": len(intervals),
                "matched": len(delays),
                "missed": len(intervals) - len(delays),
                "unmatched": len(extras),
                "early": early,
                "mean_delay_ms": (
                    round(mean(delays) * 1000, 1) if delays else ""
                ),
            })

            t = totals[method]
            t["gt"] += len(intervals)
            t["matched"] += len(delays)
            t["unmatched"] += len(extras)
            t["early"] += early
            t["delays"].extend(delays)

    summary = []
    for method in METHODS:
        t = totals[method]
        avg = round(mean(t["delays"]) * 1000, 1)
        actual = (t["matched"], t["unmatched"], t["early"], avg)
        if t["gt"] != 107 or actual != EXPECTED[method]:
            raise ValueError(
                f"이전 평가와 불일치: {method} "
                f"현재={actual}, 이전={EXPECTED[method]}, GT={t['gt']}"
            )
        summary.append({
            "method": method,
            "sessions": 18,
            "gt_hand_intervals": t["gt"],
            "matched": t["matched"],
            "missed": t["gt"] - t["matched"],
            "matched_pct": round(t["matched"] / t["gt"] * 100, 1),
            "unmatched": t["unmatched"],
            "early": t["early"],
            "mean_delay_ms": avg,
            "evaluation_type": "posthoc_hand_exit_timing",
            "independent_blind_test": "no",
        })

    OUT.mkdir(parents=True)
    save(OUT / "comparison.csv", summary)
    save(OUT / "session_details.csv", details)
    save(OUT / "events.csv", events)

    print("[통과] 팀 Test 18세션 / GT 107구간")
    print("[통과] 기존 터미널 평가 결과와 v4·v4.1 모두 일치")
    for r in summary:
        print(
            f"{r['method']}: {r['matched']}/{r['gt_hand_intervals']}"
            f" ({r['matched_pct']}%) | 미대응 {r['unmatched']}"
            f" | 조기 {r['early']} | 지연 {r['mean_delay_ms']}ms"
        )
    print(f"저장: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
