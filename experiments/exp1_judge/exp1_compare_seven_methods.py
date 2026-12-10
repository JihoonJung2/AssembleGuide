#!/usr/bin/env python3
"""AssembleGuide Exp1 — reproducible *evaluation* of seven saved candidate streams.

Run at the repository root:
    python experiments/exp1_judge/exp1_compare_seven_methods.py --split both --check-reference

Consumes existing candidate CSVs, does NOT regenerate baselines or alter algorithms.
Outputs in results/exp1/seven_methods_recheck/{validation,test}/.
This is an offline GT hand-exit timing proxy, not board/assembly correctness.
The seven-method Test comparison is POST-HOC (conducted after initial Test review).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path
from statistics import mean

METHODS = ("single", "hand_mask", "fixed_wait", "settle", "v3", "v4", "v4.1")
ACTIONS = ("PLACE", "REMOVE", "REPOSITION")
FROZEN_PATHS = {
    "v3": "state_machine_v3/verify_requests.csv",
    "v4": "v4_confirm/fused_candidates.csv",
    "v4.1": "v4_1_guard/candidates.csv",
}
# Reference values from the seven-method comparisons, with Test baseline
# early counts corrected after rechecking the event-level evaluator.
# Earlier Test baseline early=0 values came from a reporting-only omission.
# Validate matched, unmatched and early exactly; mean delay is rounded to 0.1 ms.
REFERENCE = {
    "validation": {
        "single": (33, 192, 182, 80.5),
        "hand_mask": (33, 60, 50, 80.5),
        "fixed_wait": (30, 9, 9, 667.6),
        "settle": (33, 10, 5, 386.5),
        "v3": (28, 5, 4, 941.4),
        "v4": (32, 5, 4, 419.3),
        "v4.1": (32, 4, 4, 452.1),
    },
    "test": {
        "single": (39, 109, 94, 71.3),
        "hand_mask": (39, 36, 25, 72.2),
        "fixed_wait": (29, 3, 2, 640.8),
        "settle": (35, 3, 0, 390.0),
        "v3": (26, 1, 0, 830.4),
        "v4": (35, 2, 0, 421.5),
        "v4.1": (34, 1, 0, 476.5),
    },
}


def load_test_evaluator(root: Path):
    module_path = root / "scripts/evaluate_exp1_test_gt.py"
    if not module_path.is_file():
        raise FileNotFoundError(f"Missing Test GT evaluator: {module_path}")
    spec = importlib.util.spec_from_file_location("exp1_test_gt_evaluator", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import evaluator: {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if abs(mod.MAX_DELAY_S - 1.5) > 1e-9:
        raise RuntimeError("Expected frozen MAX_DELAY_S=1.5 in Test evaluator")
    return mod


def candidate_path(root: Path, split: str, session: str, method: str) -> Path:
    if method in FROZEN_PATHS:
        return root / "results/exp1" / split / session / FROZEN_PATHS[method]
    if split == "validation":
        return (root / "results/exp1/five_methods_validation/sessions"
                / session / method / "verify_requests.csv")
    return (root / "results/exp1/test/seven_methods_comparison/candidates"
            / session / f"{method}.csv")


def save_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Empty output rows: {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_split(root: Path, split: str, ev, output_root: Path, check_reference: bool):
    suffix = "03" if split == "validation" else "04"
    sessions = [f"D{d:02d}_P{p}_{suffix}" for d in (1, 2) for p in (1, 2, 3)]
    base = root / "results/exp1" / split

    # Preflight: fail before creating any output.
    needed = [base / "gt" / f"{s}_TOP_hand_gt_manual.csv" for s in sessions]
    needed.extend(candidate_path(root, split, s, method)
                  for s in sessions for method in METHODS)
    missing = [p for p in needed if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{split}: {len(missing)} required inputs missing:\n" +
            "\n".join(f"  {p.relative_to(root)}" for p in missing)
        )

    aggregate = {m: {"matched": 0, "missed": 0, "unmatched": 0,
                     "early": 0, "delays": [], "by_action": {a: 0 for a in ACTIONS}}
                 for m in METHODS}
    n_gt = 0
    n_transient = 0
    action_gt = {a: 0 for a in ACTIONS}
    session_rows = []
    event_rows = []

    for session in sessions:
        gt_raw = ev.read_csv(base / "gt" / f"{session}_TOP_hand_gt_manual.csv")
        if split == "test":
            intervals = ev.validated_intervals(session, gt_raw)
        else:
            # Same timing evaluator, but validation's manual GT consists of 33
            # hand intervals treated as eligible PLACE operations in prior audit.
            intervals = []
            prev_out = float("-inf")
            for i, r in enumerate(gt_raw, 1):
                start, end = float(r["t_hand_in"]), float(r["t_hand_out"])
                if int(r["step"]) != i or not prev_out < start < end:
                    raise ValueError(f"Invalid GT steps/times: {session} step {i}")
                intervals.append({"session": session, "step": i, "action": "PLACE",
                                  "t_hand_in": start, "t_hand_out": end})
                prev_out = end
        expected = {a: sum(r["action"] == a for r in intervals) for a in ACTIONS}
        eligible = sum(expected.values())
        n_gt += eligible
        n_transient += sum(r["action"] == "PLACE_REMOVE_TRANSIENT" for r in intervals)
        for a in ACTIONS:
            action_gt[a] += expected[a]

        for method in METHODS:
            path = candidate_path(root, split, session, method)
            candidates = ev.read_csv(path)
            if any("time_s" not in x or not x["time_s"] for x in candidates):
                raise ValueError(f"Invalid candidate time_s in {path}")
            matched, missed, delays, extras, events = ev.evaluate(
                intervals, candidates, session, method)
            t = aggregate[method]
            nmatched = sum(matched.values())
            nmissed = sum(missed.values())
            early = sum(e["type"] == "EARLY_DURING_HAND" for e in extras)
            t["matched"] += nmatched
            t["missed"] += nmissed
            t["unmatched"] += len(extras)
            t["early"] += early
            t["delays"].extend(delays)
            for a in ACTIONS:
                t["by_action"][a] += matched[a]
            session_rows.append({
                "split": split, "session": session, "method": method,
                "gt": eligible, "matched": nmatched, "missed": nmissed,
                "unmatched": len(extras), "early": early,
                "place": matched["PLACE"], "remove": matched["REMOVE"],
                "reposition": matched["REPOSITION"],
                "transient_intervals": sum(r["action"] == "PLACE_REMOVE_TRANSIENT" for r in intervals),
                "mean_delay_ms": round(mean(delays) * 1000, 1) if delays else "",
                "candidates_file": str(path.relative_to(root)),
            })
            event_rows.extend(events)

    summary = []
    discrepancies = []
    print(f"\n=== {split.upper()} | GT {n_gt} | transient {n_transient} ===")
    for method in METHODS:
        t = aggregate[method]
        actual = (t["matched"], t["unmatched"], t["early"],
                  round(mean(t["delays"]) * 1000, 1) if t["delays"] else None)
        row = {
            "split": split, "method": method, "gt": n_gt,
            "matched": t["matched"], "recall_pct": round(t["matched"] / n_gt * 100, 1),
            "missed": t["missed"], "unmatched": t["unmatched"],
            "early": t["early"],
            "place": t["by_action"]["PLACE"], "gt_place": action_gt["PLACE"],
            "remove": t["by_action"]["REMOVE"], "gt_remove": action_gt["REMOVE"],
            "reposition": t["by_action"]["REPOSITION"], "gt_reposition": action_gt["REPOSITION"],
            "transient_intervals": n_transient, "mean_delay_ms": actual[3],
        }
        summary.append(row)
        print(f"{method:<11} {t['matched']}/{n_gt} | 미대응 {t['unmatched']} | "
              f"조기 {t['early']} | 지연 {actual[3]}ms")
        if check_reference:
            ref = REFERENCE[split][method]
            if actual != ref:
                discrepancies.append(f"{split}/{method}: current={actual}, reference={ref}")

    out = output_root / split
    save_csv(out / "comparison.csv", summary)
    save_csv(out / "session_details.csv", session_rows)
    save_csv(out / "events.csv", event_rows)
    print(f"저장: {out.relative_to(root)}")
    if discrepancies:
        print("[주의] 이전 결과와 불일치:\n  " + "\n  ".join(discrepancies))
    elif check_reference:
        print("[일치] 이전 7가지 방법 집계와 전부 동일")
    return discrepancies


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("validation", "test", "both"), default="both")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, default=Path("results/exp1/seven_methods_recheck"))
    parser.add_argument("--check-reference", action="store_true")
    args = parser.parse_args()
    root = args.repo_root.resolve()
    out = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    ev = load_test_evaluator(root)
    splits = ("validation", "test") if args.split == "both" else (args.split,)
    problems = []
    try:
        for split in splits:
            problems.extend(run_split(root, split, ev, out, args.check_reference))
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"[입력 확인 필요] {exc}\n")
    if problems:
        parser.exit(1, f"[불일치] {len(problems)}개 항목이 기존 결과와 다릅니다. CSV와 평가 기준을 확인하세요.\n")
    print("\n완료: 기존 후보 CSV는 변경하지 않았습니다.")


if __name__ == "__main__":
    main()
