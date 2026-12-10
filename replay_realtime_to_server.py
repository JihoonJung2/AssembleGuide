"""Replay saved D01 multiframe decisions into the existing API, all pending.
This is a diagnostic adapter, not live inference or actual assembly approval.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

from assembleguide.common.api_client import request
from replay_d2_to_server import integer, number

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs/realtime/verify_check"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def prepare(decisions, votes):
    ds, vs = rows(decisions), rows(votes)
    if not ds or [int(d["request_id"]) for d in ds] != list(range(1, len(ds) + 1)):
        raise ValueError("Expected nonempty sequential D01 requests")
    grouped = {}
    for v in vs:
        grouped.setdefault(int(v["request_id"]), []).append(v)
    items, blocked = [], []
    step, ref, stopped, previous_t = 1, 0, False, -1.0
    for d in ds:
        rid, status = int(d["request_id"]), d["verdict"]
        if (
            d["assembly_verdict"] != "pending"
            or int(d["step_before"]) != step
            or int(d["reference_top_before"]) != ref
        ):
            raise ValueError(f"Request {rid}: inconsistent replay state")
        if status == "BLOCKED":
            if (
                not stopped
                or grouped.get(rid)
                or int(d["step_after"]) != step
                or int(d["reference_top_after"]) != ref
            ):
                raise ValueError(f"Request {rid}: invalid blocked row")
            blocked.append(rid)
            continue
        if stopped or status not in ("NO_CHANGE", "CORRECT", "UNKNOWN"):
            raise ValueError(f"Request {rid}: unsupported or out-of-order decision")
        samples = grouped.pop(rid, [])
        t = number(d, "decision_video_time_s")
        if not samples or len(samples) != int(d["samples"]) or t is None or t <= previous_t:
            raise ValueError(f"Request {rid}: invalid samples or timestamp")
        indices = [int(v["top_index"]) for v in samples]
        if indices != sorted(set(indices)) or any(
            int(v["step"]) != step or int(v["reference_top_index"]) != ref for v in samples
        ):
            raise ValueError(f"Request {rid}: invalid frame references")
        last = samples[-1]
        if abs(number(last, "time_s") - t) > 1e-6:
            raise ValueError(f"Request {rid}: decision/sample time mismatch")
        after_step, after_ref = int(d["step_after"]), int(d["reference_top_after"])
        if status == "CORRECT":
            if (
                after_step != step + 1
                or after_ref != int(last["top_index"])
                or int(d["votes"]) < 3
                or int(d["votes"]) / len(samples) < 0.6
            ):
                raise ValueError(f"Request {rid}: invalid simulated advance")
        elif after_step != step or after_ref != ref:
            raise ValueError(f"Request {rid}: non-CORRECT advanced")
        block = last.get("observed_block") or None if status != "NO_CHANGE" else None
        score = number(last, "similarity_score") if block else None
        if score is not None and not 0 <= score <= 1:
            raise ValueError("Score outside [0,1]")
        good_geometry = status == "CORRECT" and last["geometry_ok"].lower() == "true"
        # x/y in frame_votes.csv are stud indices, not millimetres. Do not mislabel them.
        rot = integer(last, "orientation") if good_geometry else None
        layer = integer(last, "layer") if good_geometry else None
        if rot not in (None, 0, 90) or (layer is not None and layer < 1):
            raise ValueError("Invalid geometry")
        items.append(
            {
                "request_id": rid,
                "diagnostic_verdict": status,
                "step_after": after_step,
                "reference_top_after": after_ref,
                "samples": len(samples),
                "votes": int(d["votes"]),
                "representative_sample": last,
                "event": {
                    "method": "final",
                    "step": step,
                    "t": t,
                    "state": "judge",
                    "hand_present": False,
                    "pred_block": block,
                    "pred_score": score,
                    "pred_x_mm": None,
                    "pred_y_mm": None,
                    "pred_rot": rot,
                    "pred_layer": layer,
                    "verdict": "pending",
                    "error_type": None,
                    "latency_s": None,
                },
            }
        )
        step, ref, previous_t = after_step, after_ref, t
        stopped = status == "UNKNOWN"
    if grouped or not items:
        raise ValueError("Unmatched samples or empty replay")
    return items, blocked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--decisions", type=Path, default=RUN / "step_verdicts.csv")
    p.add_argument("--votes", type=Path, default=RUN / "frame_votes.csv")
    p.add_argument("--api", default=os.environ.get("ASSEMBLEGUIDE_API", "http://127.0.0.1:8001"))
    p.add_argument("--output-dir", type=Path, default=ROOT / "runs/realtime/server_check")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    items, blocked = prepare(a.decisions, a.votes)
    if a.dry_run:
        print(json.dumps({"events": items, "skipped_blocked": blocked}, indent=2, allow_nan=False))
        return
    base = a.api.rstrip("/")
    if request(base, "/health").get("status") != "ok":
        raise RuntimeError("API health check failed")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    sid = request(
        base,
        "/sessions",
        {"design_id": "D01", "participant": "REPLAY_REALTIME_D01_P1_01", "mode": "ar"},
    )["session_id"]
    path = "/sessions/" + sid + "/steps"
    receipt_path = a.output_dir / f"{sid}_receipt.json"
    receipt = {
        "session_id": sid,
        "mode": "saved_multiframe_replay",
        "complete": False,
        "note": "All API verdicts pending. Diagnostic verdicts in receipt only. Method final is a schema compatibility label, not v4.1. Scores are uncalibrated last-frame similarities. No physical timing or verified completion. Re-running creates a new session.",
        "skipped_blocked": blocked,
        "records": [],
    }

    def save():
        receipt_path.write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")

    save()
    for item in items:
        event = {"session_id": sid, **item["event"]}
        result = request(base, path, event)
        if result["session_id"] != sid:
            raise RuntimeError("Session ID mismatch")
        receipt["records"].append({**item, "event": event, "event_id": result["event_id"]})
        save()
        print(
            f"REQ {item['request_id']} | STEP {event['step']} | {item['diagnostic_verdict']} | saved=pending",
            flush=True,
        )
    saved = request(base, path)
    if len(saved) != len(items) or any(
        row["event_id"] != rec["event_id"] or any(row.get(k) != v for k, v in rec["event"].items())
        for row, rec in zip(saved, receipt["records"])
    ):
        raise RuntimeError("Read-back mismatch")
    receipt["complete"] = True
    save()
    print(f"READBACK OK: {len(saved)}/{len(items)} events; all pending.")
    print("BLOCKED skipped:", blocked)
    print("RECEIPT:", receipt_path)


if __name__ == "__main__":
    main()
