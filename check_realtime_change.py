"""Inspect TOP block changes at saved causal hand-gate requests (D2 replay).
Uses A's existing board/change modules; no new model, no hand re-inference.
Diagnostic reference advances on a non-edge detected region ONLY for this check.
No real assembly approval, layer judgement, or live performance measurement.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from assembleguide.common.imageio import tile
from assembleguide.common.video_source import FileSource
from check_top_recognition import write_jpg

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def read_requests(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("No judge requests")
    ids = [int(r["request_id"]) for r in rows]
    indices = [int(r["top_index"]) for r in rows]
    times = [float(r["time_s"]) for r in rows]
    if (
        ids != list(range(1, len(rows) + 1))
        or indices[0] <= 0
        or any(b <= a for a, b in zip(indices, indices[1:]))
    ):
        raise ValueError("Request IDs or frame indices invalid")
    if any(not math.isfinite(t) or t <= 0 for t in times) or any(
        b <= a for a, b in zip(times, times[1:])
    ):
        raise ValueError("Invalid request timestamps")
    return rows


def classify(ref, cur, observe):
    if cur is None or ref is None:
        return "BOARD_NOT_TRACKED", None, False
    obs = observe(ref, cur)
    if obs is None:
        return "NO_NEW_BLOCK", None, False
    if obs.region.touches_edge:
        return "EDGE_TOUCH_REVIEW", obs, False
    return "CHANGE_DETECTED", obs, True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--top", default=os.getenv("TOP"))
    p.add_argument(
        "--requests", type=Path, default=ROOT / "runs/realtime/hand_check_full/judge_requests.csv"
    )
    p.add_argument("--output", type=Path, default=ROOT / "runs/realtime/change_check")
    a = p.parse_args()
    if not a.top:
        p.error("Set TOP or pass --top")
    top = Path(a.top).resolve()
    rows = read_requests(a.requests.resolve())
    out = a.output.resolve()
    os.chdir(ROOT)
    from assembleguide.board.pose import RectifyGrid, estimate_pose, rectify
    from assembleguide.change.block import observe_new_block

    cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8-sig"))
    board = cfg["board"]
    grid = RectifyGrid.from_config(board, board_path=board["config"])

    def rect(frame):
        pose = estimate_pose(
            frame,
            min_markers=board["min_markers"],
            pad_px=board["pad_px"],
            board_path=board["config"],
        )
        return rectify(frame, pose, grid) if pose.ok and not pose.stale else None

    def observe(ref, cur):
        return observe_new_block(ref, cur, grid, cfg["change"])

    out.mkdir(parents=True, exist_ok=False)
    src = FileSource(top)
    results = []
    panels = []
    try:
        # The D01_P1_01 frame 0 was previously visually inspected as an empty board.
        first = src.read()
        if first is None or first.index != 0:
            raise RuntimeError("Cannot read initial frame")
        ref = rect(first.image)
        if ref is None:
            raise RuntimeError("Cannot track initial board; inspect start image before retry")
        ref_id = 0
        write_jpg(out / "00_TOP.jpg", first.image)
        write_jpg(out / "00_rectified.jpg", ref)
        panels.append(
            np.hstack([tile(first.image, "START f0", 400, 300), tile(ref, "REFERENCE 0", 400, 300)])
        )
        for r in rows:
            rid = int(r["request_id"])
            index = int(r["top_index"])
            expected_time = float(r["time_s"])
            if abs(index / src.fps - expected_time) > 0.002:
                raise ValueError(f"Timestamp mismatch at request {rid}; check original TOP file")
            frame = None
            while src.index <= index:
                frame = src.read()
                if frame is None:
                    raise RuntimeError(f"Video ended before requested frame {index}")
            if frame is None or frame.index != index:
                raise RuntimeError(f"Cannot retrieve frame {index}")
            cur = rect(frame.image)
            status, obs, promote = classify(ref, cur, observe)
            row = dict(
                request_id=rid,
                top_index=index,
                time_s=frame.time_s,
                reference_request_id=ref_id,
                status=status,
                raw_x_mm="",
                raw_y_mm="",
                raw_angle_deg="",
                raw_area_mm2="",
                diagnostic_reference_updated=int(promote),
                assembly_verdict="pending",
            )
            write_jpg(out / f"{rid:02d}_TOP.jpg", frame.image)
            if cur is not None:
                write_jpg(out / f"{rid:02d}_rectified.jpg", cur)
            if obs is not None:
                crop = cv2.cvtColor(obs.crop, cv2.COLOR_RGB2BGR)
                write_jpg(out / f"{rid:02d}_crop.jpg", crop)
                row.update(
                    raw_x_mm=float(obs.center_mm[0]),
                    raw_y_mm=float(obs.center_mm[1]),
                    raw_angle_deg=obs.angle_deg,
                    raw_area_mm2=float(obs.region.area_mm2),
                )
            results.append(row)
            panels.append(
                np.hstack(
                    [
                        tile(frame.image, f"REQ {rid} TOP {frame.time_s:.3f}s", 400, 300),
                        tile(cur, f"{status} | ref {ref_id}", 400, 300),
                    ]
                )
            )
            if promote:
                ref, ref_id = cur.copy(), rid
            print(
                f'REQ {rid} @ {frame.time_s:.3f}s: {status} | ref={row["reference_request_id"]} | area={row["raw_area_mm2"]} | pending',
                flush=True,
            )
    finally:
        src.close()
    with (out / "change_requests.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    write_jpg(out / "contact_sheet.jpg", np.vstack(panels))
    counts = {
        s: sum(r["status"] == s for r in results)
        for s in ["CHANGE_DETECTED", "NO_NEW_BLOCK", "EDGE_TOUCH_REVIEW", "BOARD_NOT_TRACKED"]
    }
    summary = dict(
        mode="saved_request_change_diagnostic",
        requests=len(results),
        counts=counts,
        reference_policy="provisional detected region only; NOT accepted-step references",
        assembly_verdict="not_run",
        limitations=[
            "TOP only",
            "initial frame assumed empty based on prior D01 visual check",
            "no block identity or placement verification",
            "NO_NEW_BLOCK means detector returned None, not proven absence",
            "no live timing test",
        ],
    )
    (out / "change_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SAVED:", out, flush=True)
    print(counts, flush=True)


if __name__ == "__main__":
    main()
