#!/usr/bin/env python3
"""AssembleGuide B: final rep04 Test timing audit with independent human action labels.

Run *after* all six rep04 sessions have been processed:
    python scripts/evaluate_exp1_test_gt.py

Frozen definition (same as Validation): a candidate matches at most one GT event
if it occurs from hand exit to min(hand exit + 1.5 s, next hand entry).
All real board-state-changing PLACE / REMOVE / REPOSITION intervals are eligible.
PLACE_REMOVE_TRANSIENT has no confirmed net change and is audited separately.
No parameters are tuned here. This is not assembly correctness verification.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean

SESSIONS = [f"D{d:02d}_P{p}_04" for d in (1, 2) for p in (1, 2, 3)]
METHODS = {
    "v3": "state_machine_v3/verify_requests.csv",
    "v4": "v4_confirm/fused_candidates.csv",
    "v4.1": "v4_1_guard/candidates.csv",
}
MAX_DELAY_S = 1.5

# Labels collected by independent manual viewing, before Test candidates were run.
# Codes preserve the meaning of each *hand interval*, NOT individual bricks.
# In D01_P3_04 interval 6, two bricks are removed in one hand interval.
# In D02_P2_04 interval 4, placement then removal is one transient operation.
ACTIONS = {
    "D01_P1_04": ["PLACE"] * 4,
    "D01_P2_04": ["PLACE"] * 5,
    "D01_P3_04": [
        "PLACE",
        "PLACE",
        "PLACE",
        "PLACE",
        "REMOVE",
        "REMOVE",
        "REPOSITION",
        "REPOSITION",
        "PLACE",
        "PLACE",
    ],
    "D02_P1_04": ["PLACE"] * 5,
    "D02_P2_04": [
        "PLACE",
        "PLACE",
        "PLACE",
        "PLACE_REMOVE_TRANSIENT",
        "PLACE",
        "PLACE",
        "PLACE",
    ],
    "D02_P3_04": [
        "PLACE",
        "PLACE",
        "REMOVE",
        "REPOSITION",
        "PLACE",
        "PLACE",
        "PLACE",
        "REPOSITION",
        "PLACE",
    ],
}
ELIGIBLE = {"PLACE", "REMOVE", "REPOSITION"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def save_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def validated_intervals(session: str, rows: list[dict]) -> list[dict]:
    labels = ACTIONS[session]
    if len(rows) != len(labels):
        raise ValueError(f"{session}: GT {len(rows)}구간, 행동 라벨 {len(labels)}구간 — 불일치")
    intervals: list[dict] = []
    previous_out = -1.0
    for i, (r, action) in enumerate(zip(rows, labels), 1):
        if int(r["step"]) != i:
            raise ValueError(f"{session}: step 인덱스가 연속되지 않습니다 (기대={i})")
        start, end = float(r["t_hand_in"]), float(r["t_hand_out"])
        if not previous_out < start < end:
            raise ValueError(f"{session}: 구간 {i} 시간 중복 또는 역전")
        if r.get("video") and Path(r["video"]).stem != f"{session}_TOP":
            raise ValueError(f"{session}: GT 영상 이름 불일치: {r['video']}")
        intervals.append(
            {"session": session, "step": i, "action": action, "t_hand_in": start, "t_hand_out": end}
        )
        previous_out = end
    return intervals


def evaluate(intervals: list[dict], rows: list[dict], session: str, method: str):
    times = sorted((float(r["time_s"]), r.get("source", method)) for r in rows)
    used: set[int] = set()
    events: list[dict] = []
    matched = {action: 0 for action in ELIGIBLE}
    missed = {action: 0 for action in ELIGIBLE}
    delays: list[float] = []
    for i, item in enumerate(intervals):
        action = item["action"]
        if action not in ELIGIBLE:
            continue
        exit_t = item["t_hand_out"]
        next_start = intervals[i + 1]["t_hand_in"] if i + 1 < len(intervals) else float("inf")
        limit = min(exit_t + MAX_DELAY_S, next_start)
        match_i = next(
            (j for j, (t, _) in enumerate(times) if j not in used and exit_t <= t <= limit), None
        )
        if match_i is None:
            missed[action] += 1
            events.append(
                {
                    "session": session,
                    "method": method,
                    "type": "MISS",
                    "step": item["step"],
                    "action": action,
                    "time_s": "",
                    "delay_s": "",
                    "source": "",
                }
            )
        else:
            used.add(match_i)
            t, src = times[match_i]
            delta = t - exit_t
            matched[action] += 1
            delays.append(delta)
            events.append(
                {
                    "session": session,
                    "method": method,
                    "type": "MATCH",
                    "step": item["step"],
                    "action": action,
                    "time_s": f"{t:.3f}",
                    "delay_s": f"{delta:.3f}",
                    "source": src,
                }
            )

    unmatched = []
    for j, (t, src) in enumerate(times):
        if j in used:
            continue
        inside = next(
            (item for item in intervals if item["t_hand_in"] <= t < item["t_hand_out"]), None
        )
        if inside is not None:
            kind = (
                "DURING_TRANSIENT_HAND"
                if inside["action"] == "PLACE_REMOVE_TRANSIENT"
                else "EARLY_DURING_HAND"
            )
            step, action = inside["step"], inside["action"]
        else:
            # Distinguish a candidate just after a transient action from a generic extra.
            transient = next(
                (
                    item
                    for i, item in enumerate(intervals)
                    if item["action"] == "PLACE_REMOVE_TRANSIENT"
                    and item["t_hand_out"]
                    <= t
                    <= min(
                        item["t_hand_out"] + MAX_DELAY_S,
                        intervals[i + 1]["t_hand_in"] if i + 1 < len(intervals) else float("inf"),
                    )
                ),
                None,
            )
            kind = "AFTER_TRANSIENT" if transient else "OTHER_UNMATCHED"
            step = transient["step"] if transient else ""
            action = transient["action"] if transient else ""
        event = {
            "session": session,
            "method": method,
            "type": kind,
            "step": step,
            "action": action,
            "time_s": f"{t:.3f}",
            "delay_s": "",
            "source": src,
        }
        unmatched.append(event)
        events.append(event)
    return matched, missed, delays, unmatched, events


def main() -> None:
    base = Path.cwd() / "results/exp1/test"
    missing = []
    for session in SESSIONS:
        missing.append(base / "gt" / f"{session}_TOP_hand_gt_manual.csv")
        missing.extend(base / session / path for path in METHODS.values())
    absent = [str(f) for f in missing if not f.is_file()]
    if absent:
        raise SystemExit(
            "입력 파일이 없습니다. Test 자동 처리가 끝났는지 확인하세요:\n" + "\n".join(absent)
        )

    intervals_by_session = {
        session: validated_intervals(
            session, read_csv(base / "gt" / f"{session}_TOP_hand_gt_manual.csv")
        )
        for session in SESSIONS
    }
    manifest = [interval for session in SESSIONS for interval in intervals_by_session[session]]
    expected = {a: sum(x["action"] == a for x in manifest) for a in ELIGIBLE}
    actual_transients = sum(x["action"] == "PLACE_REMOVE_TRANSIENT" for x in manifest)

    summaries = []
    all_events = []
    overall = {
        m: {
            "matched": 0,
            "unmatched": 0,
            "early": 0,
            "delays": [],
            "by_action": {a: 0 for a in ELIGIBLE},
        }
        for m in METHODS
    }
    for session in SESSIONS:
        gt = intervals_by_session[session]
        n_eligible = sum(x["action"] in ELIGIBLE for x in gt)
        print(f"\n[{session}] GT {len(gt)}구간 / 상태변화 {n_eligible}구간")
        for method, relative in METHODS.items():
            rows = read_csv(base / session / relative)
            matched, missed, delays, extra, events = evaluate(gt, rows, session, method)
            matches = sum(matched.values())
            early = sum(e["type"] == "EARLY_DURING_HAND" for e in extra)
            row = {
                "session": session,
                "method": method,
                "gt_state_change": n_eligible,
                "matched": matches,
                "missed": n_eligible - matches,
                "gt_place": sum(x["action"] == "PLACE" for x in gt),
                "matched_place": matched["PLACE"],
                "gt_remove": sum(x["action"] == "REMOVE" for x in gt),
                "matched_remove": matched["REMOVE"],
                "gt_reposition": sum(x["action"] == "REPOSITION" for x in gt),
                "matched_reposition": matched["REPOSITION"],
                "transient_intervals": sum(x["action"] == "PLACE_REMOVE_TRANSIENT" for x in gt),
                "candidates": len(rows),
                "unmatched": len(extra),
                "early_during_hand": early,
                "unmatched_near_transient": sum(
                    e["type"] in ("DURING_TRANSIENT_HAND", "AFTER_TRANSIENT") for e in extra
                ),
                "mean_delay_s": f"{mean(delays):.3f}" if delays else "",
                "missed_steps": ";".join(str(e["step"]) for e in events if e["type"] == "MISS"),
                "unmatched_times_s": ";".join(str(e["time_s"]) for e in extra),
            }
            summaries.append(row)
            all_events.extend(events)
            totals = overall[method]
            totals["matched"] += matches
            totals["unmatched"] += len(extra)
            totals["early"] += early
            totals["delays"].extend(delays)
            for action in ELIGIBLE:
                totals["by_action"][action] += matched[action]
            print(
                f"  {method:<4} 대응 {matches}/{n_eligible} | PLACE {matched['PLACE']}/{row['gt_place']} "
                f"| REMOVE {matched['REMOVE']}/{row['gt_remove']} "
                f"| REPOSITION {matched['REPOSITION']}/{row['gt_reposition']} "
                f"| 미대응 {len(extra)} (손동작 중 {early}) | 평균 지연 {row['mean_delay_s']}s"
            )

    out_summary = base / "test_gt_evaluation_summary.csv"
    out_events = base / "test_gt_evaluation_events.csv"
    out_manifest = base / "test_gt_action_manifest.csv"
    save_csv(out_summary, summaries, list(summaries[0]))
    save_csv(
        out_events,
        all_events,
        ["session", "method", "type", "step", "action", "time_s", "delay_s", "source"],
    )
    save_csv(out_manifest, manifest, ["session", "step", "action", "t_hand_in", "t_hand_out"])

    n_gt = sum(expected.values())
    print(
        f"\n===== TEST 6개 최종 집계: 상태변화 {n_gt}구간 ",
        f"(PLACE {expected['PLACE']}, REMOVE {expected['REMOVE']}, "
        f"REPOSITION {expected['REPOSITION']}) / 배치-철회 {actual_transients}구간 =====",
        sep="",
    )
    for method, r in overall.items():
        rate = 100 * r["matched"] / n_gt
        md = f"{mean(r['delays']):.3f}s" if r["delays"] else "-"
        print(
            f"{method}: 대응 {r['matched']}/{n_gt} ({rate:.1f}%) "
            f"| PLACE {r['by_action']['PLACE']}/{expected['PLACE']} "
            f"| REMOVE {r['by_action']['REMOVE']}/{expected['REMOVE']} "
            f"| REPOSITION {r['by_action']['REPOSITION']}/{expected['REPOSITION']} "
            f"| 미대응 {r['unmatched']} | 손동작 중 조기 후보 {r['early']} "
            f"| 평균 지연 {md}"
        )
    print("\n저장:", out_summary, out_events, out_manifest, sep="\n  ")
    print(
        "주의: 오프라인 GT 시간 대응 평가입니다. PLACE/REMOVE/REPOSITION의 실제 정오·물체 상태는 검증하지 않습니다."
    )
    print(
        "PLACE_REMOVE_TRANSIENT는 지속적인 상태 변화가 확인되지 않아 주요 분모에서 제외하고 별도로 기록했습니다."
    )


if __name__ == "__main__":
    # 옵션 없음: --help 는 설명만 보여주고 끝냄 (실수로 실행돼 결과 파일을 쓰지 않게)
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
