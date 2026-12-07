"""Offline D01 A/C -> B interface diagnostic; never advances accepted state.
Uses adjacent candidate CSVs, one observation per candidate, provisional calibration.
Similarity is used as an explicitly uncalibrated confidence proxy for this check only.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [int(r["candidate"]) for r in rows]
    if ids != list(range(1, len(rows) + 1)):
        raise ValueError(f"Invalid candidate IDs: {path}")
    return rows


def number(row, key):
    v = row.get(key, "")
    if v is None or v == "":
        return None
    val = float(v)
    return val if math.isfinite(val) else None


def orientation(angle, block, angle_tol):
    if block["w"] == block["h"]:
        return None, 0
    if angle is None:
        return None, None
    a = angle % 180
    d0, d90 = min(a, 180 - a), abs(a - 90)
    if min(d0, d90) > angle_tol:
        return None, None
    rot = 0 if d0 <= d90 else 90
    return rot, rot


def snap(cx, cy, sx, sy, stud_mm, tol):
    if cx is None or cy is None:
        return None, None
    x, y = cx / stud_mm - sx / 2, cy / stud_mm - sy / 2
    ix, iy = round(x), round(y)
    if max(abs(x - ix), abs(y - iy)) > tol:
        return None, None
    return ix, iy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--geometry",
        type=Path,
        default=ROOT / "runs/integration/sync_check_1300/geometry_check/geometry.csv",
    )
    p.add_argument(
        "--recognition",
        type=Path,
        default=ROOT / "runs/integration/D01_P1_01/top_recognition/predictions.csv",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=ROOT / "runs/integration/sync_check_1300/verify_check/verify.csv",
    )
    p.add_argument("--min-score", type=float, default=0.6)
    p.add_argument("--snap-tol-studs", type=float, default=0.45)
    p.add_argument("--angle-tol-deg", type=float, default=15.0)
    a = p.parse_args()
    if (
        not 0 <= a.min_score <= 1
        or not 0 <= a.snap_tol_studs < 0.5
        or not 0 <= a.angle_tol_deg < 45
    ):
        p.error("Invalid diagnostic thresholds")
    from assembleguide.common.design import STUD_MM, footprint, load_blocks, load_design, resolve
    from assembleguide.verify.core import ExpectedStep, Observation, verify_frame

    design = load_design(ROOT / "designs/D01.json")
    blocks = load_blocks(ROOT / "configs/blocks.yaml")
    w, h = design["plate"]
    gs, rs = read_rows(a.geometry), read_rows(a.recognition)
    if len(gs) != len(rs) or len(gs) != len(design["steps"]):
        raise ValueError(
            "This D01 diagnostic requires one aligned candidate per design step; no production step mapping implied"
        )
    observations = []
    for g, r in zip(gs, rs):
        if (
            abs(float(g["time_s"]) - float(r["time_s"])) > 0.04
            or g["reference_candidate"] != r["reference_candidate"]
        ):
            raise ValueError("Geometry/recognition CSV candidate mismatch")
        if int(g["reference_candidate"]) != int(g["candidate"]) - 1:
            raise ValueError("Expected adjacent-reference diagnostic CSVs")
        block_id = (
            r["pred_block"]
            if r.get("status") == "PREDICTED" and r.get("pred_block") in blocks
            else None
        )
        score = number(r, "similarity_score") if block_id else None
        if score is not None and not 0 <= score <= 1:
            score = None
        ok = g["geometry_ok"].lower() == "true"
        layer = int(g["layer"]) if ok and g.get("layer") else None
        rot, footprint_rot = (
            orientation(number(g, "corrected_angle_deg"), blocks[block_id], a.angle_tol_deg)
            if block_id and ok
            else (None, None)
        )
        x = y = None
        if footprint_rot is not None:
            sx, sy = footprint(blocks[block_id], footprint_rot)
            x, y = snap(
                number(g, "corrected_x_mm"),
                number(g, "corrected_y_mm"),
                sx,
                sy,
                STUD_MM,
                a.snap_tol_studs,
            )
            if x is not None and not (0 <= x and 0 <= y and x + sx <= w and y + sy <= h):
                x = y = None
        # raw detected change can coexist with unknown height; do not use raw position as fallback
        change = True if g.get("raw_x_mm") and g.get("raw_y_mm") else None
        observations.append(Observation(change, x, y, layer, block_id, score, rot))
    first = observations[0]
    step = design["steps"][0]
    first_square = blocks[step["block"]]["w"] == blocks[step["block"]]["h"]
    anchor = None
    if (
        first.brick_id == step["block"]
        and first.layer == step.get("layer", 1)
        and first.confidence is not None
        and first.confidence >= a.min_score
        and first.stud_x is not None
        and first.stud_y is not None
        and (first_square or first.orientation == step.get("rot", 0) % 180)
    ):
        proposed = resolve(design, blocks, start=(first.stud_x, first.stud_y))
        if all(0 <= t.x and 0 <= t.y and t.x + t.sx <= w and t.y + t.sy <= h for t in proposed):
            anchor = proposed
    print("DIAGNOSTIC ONLY: adjacent reference, one frame per candidate, provisional geometry.")
    print(
        "Similarity proxy is NOT calibrated confidence. No accepted-step advance; all assembly verdicts pending."
    )
    print("First anchor:", (first.stud_x, first.stud_y) if anchor else "UNAVAILABLE")
    fields = [
        "candidate",
        "time_s",
        "diagnostic_step",
        "expected_block",
        "expected_x",
        "expected_y",
        "expected_layer",
        "expected_orientation",
        "observed_block",
        "observed_x",
        "observed_y",
        "observed_layer",
        "observed_orientation",
        "similarity_score",
        "geometry_reason",
        "verify_status",
        "errors",
        "details",
        "assembly_verdict",
    ]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, (g, _r, o, s) in enumerate(zip(gs, rs, observations, design["steps"])):
            row = dict(
                candidate=g["candidate"],
                time_s=g["time_s"],
                diagnostic_step=s["step"],
                expected_block=s["block"],
                expected_layer=s.get("layer", 1),
                observed_block=o.brick_id,
                observed_x=o.stud_x,
                observed_y=o.stud_y,
                observed_layer=o.layer,
                observed_orientation=o.orientation,
                similarity_score=o.confidence,
                geometry_reason=g["reason"],
                assembly_verdict="pending",
            )
            if anchor is not None:
                t = anchor[i]
                expected_rot = None if t.sx == t.sy else t.rot % 180
                e = ExpectedStep(t.step, t.block, t.x, t.y, t.layer, expected_rot)
                v = verify_frame(e, o, min_confidence=a.min_score)
                row.update(
                    expected_x=t.x,
                    expected_y=t.y,
                    expected_orientation=expected_rot,
                    verify_status=v.status,
                    errors=";".join(v.errors),
                    details=v.details,
                )
            else:
                row.update(verify_status="UNKNOWN", details="No reliable diagnostic first anchor")
            writer.writerow(row)
            print(
                f"CAND {i+1}: expected={s['block']} ({row.get('expected_x')},{row.get('expected_y')}) | observed={o.brick_id} ({o.stud_x},{o.stud_y}) layer={o.layer} | {row['verify_status']} | pending"
            )
    print("SAVED:", a.output)


if __name__ == "__main__":
    main()
