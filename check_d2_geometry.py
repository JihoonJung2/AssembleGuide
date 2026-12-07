"""D2 A-geometry integration diagnostic, not a final assembly judge.
Uses adjacent candidate pairs only for diagnosis; does not advance accepted state.
No retraining, API events, or formal evaluation. Run from the project root.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def read_image(path, wh):
    if not path.is_file():
        raise FileNotFoundError(path)
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    if (image.shape[1], image.shape[0]) != tuple(wh):
        raise ValueError(f"Wrong resolution for {path}: {image.shape[1::-1]}, expected {wh}")
    return image


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration", type=Path, default=ROOT / "configs/calibration/d2.yaml")
    p.add_argument("--run-dir", type=Path, default=ROOT / "runs/integration/sync_check_1300")
    p.add_argument(
        "--plate-surface-z-mm",
        type=float,
        default=None,
        help="Explicit provisional override if configuration has no measured value",
    )
    args = p.parse_args()
    cal = yaml.safe_load(args.calibration.read_text(encoding="utf-8-sig"))
    top, side = cal["top"], cal["side"]
    z = (
        args.plate_surface_z_mm
        if args.plate_surface_z_mm is not None
        else cal["plate_surface_z_mm"]
    )
    if z is None or not math.isfinite(z):
        p.error(
            "plate_surface_z_mm is missing: explicitly supply --plate-surface-z-mm 0 for a provisional diagnostic only"
        )
    z_assumed = args.plate_surface_z_mm is not None or cal["plate_surface_z_mm"] is None
    run = args.run_dir.resolve()
    os.chdir(ROOT)
    from assembleguide.board.pose3d import CameraIntrinsics
    from assembleguide.geometry import observe_geometry
    from assembleguide.layer.estimate import LayerConfig

    camera = CameraIntrinsics(
        matrix=np.asarray(top["camera_matrix"], dtype=np.float64),
        dist_coeffs=np.asarray(top["dist_coeffs"], dtype=np.float64),
    )
    layer_cfg = LayerConfig(
        base_y=float(side["base_y"]),
        px_per_mm=float(side["px_per_mm"]),
        block_height_mm=float(side["block_height_mm"]),
        tolerance_mm=float(side["tolerance_mm"]),
    )
    roi = tuple(map(int, side["roi"]))
    if not (
        0 <= roi[0] < roi[2] <= side["resolution_wh"][0]
        and 0 <= roi[1] < roi[3] <= side["resolution_wh"][1]
    ):
        raise ValueError("SIDE ROI outside source frame")
    with (run / "candidates.csv").open(encoding="utf-8-sig", newline="") as f:
        times = [float(r["time_s"]) for r in csv.DictReader(f)]
    if (
        not times
        or any(not math.isfinite(t) or t < 0 for t in times)
        or any(b <= a for a, b in zip(times, times[1:]))
    ):
        raise ValueError("Invalid candidate times")
    preview = run / "frame_preview"
    out = run / "geometry_check"
    out.mkdir(parents=True, exist_ok=True)
    print(
        f'CALIBRATION: {cal["status"]}; plate_surface_z_mm={z}; override_or_assumed={z_assumed}',
        flush=True,
    )
    print(
        "Diagnostic references: adjacent candidates, NOT accepted-step references. All verdicts pending.",
        flush=True,
    )
    ref_top = read_image(preview / "00_TOP.jpg", top["resolution_wh"])
    ref_side = read_image(preview / "00_SIDE.jpg", side["resolution_wh"])
    fields = [
        "candidate",
        "time_s",
        "reference_candidate",
        "geometry_ok",
        "reason",
        "layer",
        "layer_reason",
        "height_mm",
        "side_bbox",
        "reprojection_error_px",
        "raw_x_mm",
        "raw_y_mm",
        "raw_angle_deg",
        "corrected_x_mm",
        "corrected_y_mm",
        "corrected_angle_deg",
        "corrected_area_mm2",
        "plate_surface_z_mm",
        "plate_z_assumed",
        "calibration_status",
        "assembly_verdict",
    ]
    with (out / "geometry.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, t in enumerate(times, 1):
            cur_top = read_image(preview / f"{i:02d}_TOP.jpg", top["resolution_wh"])
            cur_side = read_image(preview / f"{i:02d}_SIDE.jpg", side["resolution_wh"])
            o = observe_geometry(
                ref_top,
                cur_top,
                ref_side,
                cur_side,
                layer_cfg=layer_cfg,
                camera=camera,
                side_roi=roi,
                plate_surface_z_mm=z,
                max_reprojection_error_px=float(cal["max_reprojection_error_px"]),
            )
            row = dict(
                candidate=i,
                time_s=t,
                reference_candidate=i - 1,
                geometry_ok=o.ok,
                reason=o.reason,
                layer=o.layer,
                plate_surface_z_mm=z,
                plate_z_assumed=z_assumed,
                calibration_status=cal["status"],
                assembly_verdict="pending",
            )
            if o.layer_result is not None:
                row.update(
                    layer_reason=o.layer_result.reason,
                    height_mm=o.layer_result.height_mm,
                    side_bbox=o.layer_result.bbox,
                )
            if o.pose3d is not None:
                row["reprojection_error_px"] = o.pose3d.reprojection_error_px
            if o.block is not None:
                row.update(
                    raw_x_mm=o.block.center_mm[0],
                    raw_y_mm=o.block.center_mm[1],
                    raw_angle_deg=o.block.angle_deg,
                )
            if o.center_mm is not None:
                row.update(corrected_x_mm=o.center_mm[0], corrected_y_mm=o.center_mm[1])
            row.update(
                corrected_angle_deg=getattr(o, "corrected_angle_deg", None),
                corrected_area_mm2=getattr(o, "corrected_area_mm2", None),
            )
            writer.writerow(row)
            f.flush()
            print(
                f'CAND {i} @ {t:.3f}s: {o.reason} | layer={o.layer} | height={row.get("height_mm")} | center={o.center_mm} | reproj={row.get("reprojection_error_px")} | pending',
                flush=True,
            )
            ref_top, ref_side = cur_top, cur_side
    print("SAVED:", out / "geometry.csv")
    print("Geometry diagnostic only. No verified placement, no accepted-step advancement.")


if __name__ == "__main__":
    main()
