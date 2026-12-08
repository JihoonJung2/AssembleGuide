"""Bridge saved causal requests to existing A/C diagnostics (D01 file replay).
Uses exact logged paired indices, no hand re-inference, no accepted-step update.
This is not a live timing or accuracy evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def manifest(requests, changes):
    if not requests or len(requests) != len(changes):
        raise ValueError("Request/change CSV lengths differ or empty")
    selected = []
    previous_top = previous_side = -1
    ref = 0
    for i, (r, c) in enumerate(zip(requests, changes), 1):
        rid, ti, si = (int(r[k]) for k in ("request_id", "top_index", "side_index"))
        t, st = float(r["time_s"]), float(r["side_time_s"])
        if (
            rid != i
            or ti <= previous_top
            or si <= previous_side
            or not all(math.isfinite(v) and v >= 0 for v in (t, st))
        ):
            raise ValueError(f"Invalid request sequence at {i}")
        if (
            int(c["request_id"]) != rid
            or int(c["top_index"]) != ti
            or abs(float(c["time_s"]) - t) > 1e-6
        ):
            raise ValueError(f"CSV mismatch at request {rid}")
        if int(c["reference_request_id"]) != ref:
            raise ValueError(f"Unexpected diagnostic reference at request {rid}")
        status = c["status"]
        if status not in (
            "CHANGE_DETECTED",
            "NO_NEW_BLOCK",
            "EDGE_TOUCH_REVIEW",
            "BOARD_NOT_TRACKED",
        ):
            raise ValueError(f"Unknown status {status}")
        promoted = status == "CHANGE_DETECTED"
        if int(c["diagnostic_reference_updated"]) != int(promoted):
            raise ValueError(f"Reference update mismatch at request {rid}")
        if promoted:
            selected.append(
                dict(
                    candidate=len(selected) + 1,
                    request_id=rid,
                    reference_request_id=ref,
                    top_index=ti,
                    side_index=si,
                    time_s=t,
                    side_time_s=st,
                )
            )
            ref = rid
        previous_top, previous_side = ti, si
    if not selected:
        raise ValueError("No detected changes to inspect")
    return selected


def write_rows(path, data):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def extract(top, side, selected, preview, offset):
    from assembleguide.common.video_source import PairedFileSource
    from check_top_recognition import write_jpg

    wanted = {r["top_index"]: r for r in selected}
    found = set()
    initial = False
    with PairedFileSource(top, side, offset, 40.0) as source:
        for pair in source:
            if pair.top.index == 0:
                write_jpg(preview / "00_TOP.jpg", pair.top.image)
                write_jpg(preview / "00_SIDE.jpg", pair.side.image)
                initial = True
            r = wanted.get(pair.top.index)
            if r is None:
                continue
            if (
                pair.side.index != r["side_index"]
                or abs(pair.time_s - r["time_s"]) > 1e-6
                or abs(pair.side.time_s - r["side_time_s"]) > 1e-6
            ):
                raise ValueError(
                    f'Pair mismatch at request {r["request_id"]}; use original videos and matching offset'
                )
            name = f'{r["candidate"]:02d}'
            write_jpg(preview / f"{name}_TOP.jpg", pair.top.image)
            write_jpg(preview / f"{name}_SIDE.jpg", pair.side.image)
            found.add(pair.top.index)
            print(
                f'PAIR {name}: request {r["request_id"]} TOP {pair.top.index} SIDE {pair.side.index}',
                flush=True,
            )
            if len(found) == len(wanted):
                break
    if not initial or found != set(wanted):
        raise RuntimeError("Missing initial or requested pairs")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--top", default=os.getenv("TOP"))
    p.add_argument("--side", default=os.getenv("SIDE"))
    p.add_argument(
        "--requests", type=Path, default=ROOT / "runs/realtime/hand_check_full/judge_requests.csv"
    )
    p.add_argument(
        "--changes", type=Path, default=ROOT / "runs/realtime/change_check/change_requests.csv"
    )
    p.add_argument("--output", type=Path, default=ROOT / "runs/realtime/observation_check")
    p.add_argument("--side-offset", type=float, default=1.3)
    p.add_argument("--plate-surface-z-mm", type=float, default=None)
    p.add_argument("--calibration", type=Path, default=ROOT / "configs/calibration/d2.yaml")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/d1")
    a = p.parse_args()
    if not a.top or not a.side:
        p.error("Set TOP and SIDE or pass both paths")
    if not math.isfinite(a.side_offset):
        p.error("Invalid offset")
    selected = manifest(rows(a.requests), rows(a.changes))
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    preview = out / "frame_preview"
    preview.mkdir()
    write_rows(out / "request_map.csv", selected)
    # Existing diagnostics accept candidate/time_s; request map retains original IDs.
    write_rows(out / "candidates.csv", selected)
    extract(Path(a.top).resolve(), Path(a.side).resolve(), selected, preview, a.side_offset)

    def run(script, *args):
        subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], cwd=ROOT, check=True)

    run("check_top_recognition.py", "--run-dir", out, "--data-dir", a.data_dir.resolve())
    extra = [] if a.plate_surface_z_mm is None else ["--plate-surface-z-mm", a.plate_surface_z_mm]
    run("check_d2_geometry.py", "--run-dir", out, "--calibration", a.calibration.resolve(), *extra)
    pred = rows(out / "top_recognition/predictions.csv")
    geo = rows(out / "geometry_check/geometry.csv")
    if len(pred) != len(selected) or len(geo) != len(selected):
        raise RuntimeError("Output row count mismatch")
    combined = []
    for m, r, g in zip(selected, pred, geo):
        if any(
            int(x["candidate"]) != m["candidate"] or abs(float(x["time_s"]) - m["time_s"]) > 1e-6
            for x in (r, g)
        ):
            raise RuntimeError("Output ID/time mismatch")
        combined.append(
            dict(
                **m,
                pred_block=r.get("pred_block", ""),
                similarity_score=r.get("similarity_score", ""),
                recognition_status=r["status"],
                geometry_ok=g["geometry_ok"],
                geometry_reason=g["reason"],
                layer=g["layer"],
                height_mm=g["height_mm"],
                corrected_x_mm=g["corrected_x_mm"],
                corrected_y_mm=g["corrected_y_mm"],
                corrected_angle_deg=g["corrected_angle_deg"],
                assembly_verdict="pending",
            )
        )
    write_rows(out / "observations.csv", combined)
    summary = dict(
        mode="saved_causal_request_observation_diagnostic",
        selected_requests=len(selected),
        geometry_ok=sum(r["geometry_ok"].lower() == "true" for r in combined),
        predicted=sum(r["recognition_status"] == "PREDICTED" for r in combined),
        side_offset_s=a.side_offset,
        assembly_verdict="not_run",
        limitations=[
            "single frame per detected change",
            "diagnostic change references, not accepted-step references",
            "D1 registration and uncalibrated similarity; area filter not exercised",
            "provisional D2 alignment/calibration",
            "no live timing or multi-frame judgement",
        ],
    )
    (out / "observation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("SAVED:", out)


if __name__ == "__main__":
    main()
