"""D01 offline AR replay using member A's renderer; never accepts a placement.
Default is planar 2D; optional 3D uses the provisional D2 calibration only.
Run from the integration worktree. Each image is a diagnostic guide on the
previous candidate frame, not a real-time accepted-step reference.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def read_frame(path, wh):
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None or tuple(img.shape[1::-1]) != tuple(wh):
        raise ValueError(f"Invalid frame or resolution: {path}")
    return img


def save_frame(path, img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError(f"Cannot encode {path}")
    buf.tofile(str(path))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=ROOT / "runs/integration/sync_check_1300")
    p.add_argument("--calibration", type=Path, default=ROOT / "configs/calibration/d2.yaml")
    p.add_argument("--mode", choices=["2d", "3d"], default="2d")
    p.add_argument("--plate-surface-z-mm", type=float, default=None)
    args = p.parse_args()
    run = args.run_dir.resolve()
    cal = yaml.safe_load(args.calibration.read_text(encoding="utf-8-sig"))
    top, side = cal["top"], cal["side"]
    z = (
        args.plate_surface_z_mm
        if args.plate_surface_z_mm is not None
        else cal.get("plate_surface_z_mm")
    )
    if args.mode == "3d" and (z is None or not np.isfinite(z)):
        p.error(
            "3D requires explicit --plate-surface-z-mm 0 for the provisional diagnostic, or a measured setting"
        )
    os.chdir(ROOT)
    from assembleguide.board.pose import estimate_pose
    from assembleguide.board.pose3d import CameraIntrinsics
    from assembleguide.common.design import load_blocks, load_design, resolve
    from assembleguide.geometry import GeometryObservation, render_guidance

    design = load_design(ROOT / "designs/D01.json")
    blocks = load_blocks(ROOT / "configs/blocks.yaml")
    with (run / "verify_check/verify.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or len(rows) != len(design["steps"]):
        raise ValueError("Expected one D01 diagnostic row per step")
    if [int(r["candidate"]) for r in rows] != list(range(1, len(rows) + 1)) or any(
        r["assembly_verdict"] != "pending" for r in rows
    ):
        raise ValueError("Expected consecutive candidates with pending assembly verdicts")
    first = rows[0]
    if not first["expected_x"] or not first["expected_y"]:
        raise ValueError("Missing diagnostic anchor")
    anchor = (int(first["expected_x"]), int(first["expected_y"]))
    targets = resolve(design, blocks, start=anchor)
    recommended_first = resolve(design, blocks)[0]
    w, h = design["plate"]
    camera = None
    if args.mode == "3d":
        camera = CameraIntrinsics(
            matrix=np.asarray(top["camera_matrix"], dtype=np.float64),
            dist_coeffs=np.asarray(top["dist_coeffs"], dtype=np.float64),
        )
    out = run / "ar_check" / args.mode
    out.mkdir(parents=True, exist_ok=True)
    fields = [
        "candidate",
        "reference_candidate",
        "step",
        "block",
        "target_x",
        "target_y",
        "target_layer",
        "verify_status",
        "render_requested",
        "board_tracked",
        "assembly_verdict",
        "image",
    ]
    with (out / "ar.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, (r, target) in enumerate(zip(rows, targets), 1):
            if (
                int(r["diagnostic_step"]),
                r["expected_block"],
                int(r["expected_x"]),
                int(r["expected_y"]),
                int(r["expected_layer"]),
            ) != (target.step, target.block, target.x, target.y, target.layer):
                raise ValueError(f"Design/Verify mismatch at candidate {i}")
            if i == 1:
                target = recommended_first  # guide first placement at design's recommended start, no hindsight
            if not (
                0 <= target.x
                and 0 <= target.y
                and target.x + target.sx <= w
                and target.y + target.sy <= h
            ):
                raise ValueError(f"Target outside board at candidate {i}")
            frame = read_frame(run / "frame_preview" / f"{i-1:02d}_TOP.jpg", top["resolution_wh"])
            pose = estimate_pose(frame)
            tracked = bool(pose.ok and not pose.stale)
            obs = GeometryObservation(pose=pose, reason="pending")
            rendered = render_guidance(
                frame,
                obs,
                target if tracked else None,
                len(targets),
                status="pending",
                camera=camera,
                block_height_mm=float(side["block_height_mm"]),
                plate_surface_z_mm=float(z or 0),
                max_reprojection_error_px=float(cal["max_reprojection_error_px"]),
            )
            # Add external diagnostic context, not a production verdict.
            banner = np.zeros((130, rendered.shape[1], 3), dtype=np.uint8)
            cv2.putText(
                banner,
                f"D01 OFFLINE | Step {i}/{len(targets)} | {target.block}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                banner,
                f"Prior candidate {i-1} | target ({target.x}, {target.y}) layer {target.layer}",
                (20, 73),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                banner,
                f'Later diagnostic: {r["verify_status"]} | assembly PENDING | requested {args.mode.upper()}',
                (20, 109),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (100, 220, 255),
                2,
                cv2.LINE_AA,
            )
            name = f"{i:02d}_guide.jpg"
            save_frame(out / name, np.vstack((banner, rendered)))
            writer.writerow(
                dict(
                    candidate=i,
                    reference_candidate=i - 1,
                    step=target.step,
                    block=target.block,
                    target_x=target.x,
                    target_y=target.y,
                    target_layer=target.layer,
                    verify_status=r["verify_status"],
                    render_requested=args.mode,
                    board_tracked=tracked,
                    assembly_verdict="pending",
                    image=name,
                )
            )
            print(
                f'STEP {i}: {target.block} ({target.x},{target.y}) | board={tracked} | later diagnostic={r["verify_status"]} | pending'
            )
    print("SAVED:", out)
    print(
        "Offline guide replay only. No acceptance, reference advancement, or measured AR accuracy."
    )
    if args.mode == "3d":
        print("3D requested; A renderer can fall back to 2D. Inspect its overlay mode label.")


if __name__ == "__main__":
    main()
