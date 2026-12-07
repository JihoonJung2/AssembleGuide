"""D2 TOP-only A -> C integration diagnostic. Not an assembly judge or accuracy experiment.
Uses consecutive candidate images as diagnostic references, not accepted step state.
No SIDE, calibration, server events, training, or experiment result dependencies.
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
CLASSES = ("B2x2", "B2x4", "R2x2", "R2x4", "Y2x2", "Y2x8", "B2x2S", "R2x2S")


def read_image(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"Cannot decode {path}")
    return im


def write_jpg(path, im):
    ok, buf = cv2.imencode(".jpg", im)
    if not ok:
        raise ValueError(f"Cannot encode {path}")
    buf.tofile(str(path))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=ROOT.parent / "AssembleGuide/data/d1")
    p.add_argument("--run-dir", type=Path, default=ROOT / "runs/integration/D01_P1_01")
    a = p.parse_args()
    data, run = a.data_dir.resolve(), a.run_dir.resolve()
    os.chdir(ROOT)
    from assembleguide.board.pose import RectifyGrid, estimate_pose, rectify
    from assembleguide.change.block import observe_new_block
    from assembleguide.recog.recognizer import Recognizer

    cfg_path = ROOT / "configs/default.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8-sig"))
    board = cfg["board"]
    rcfg = cfg["recog"]
    if rcfg["backbone"] != "dinov2_vits14" or not rcfg["use_head"]:
        raise ValueError("Expected team final DINOv2 + Head config")
    n = int(rcfg["shots"])
    if n != 5:
        raise ValueError("Expected 5-shot registration")
    with (run / "candidates.csv").open(encoding="utf-8-sig", newline="") as f:
        candidates = list(csv.DictReader(f))
    if not candidates:
        raise ValueError("No candidates")
    times = [float(r["time_s"]) for r in candidates]
    if any(not math.isfinite(t) or t < 0 for t in times) or any(
        b <= a for a, b in zip(times, times[1:])
    ):
        raise ValueError("Invalid candidate times")

    # Registration uses available labeled D1 crops, not expected D01 answers.
    # Do not provide area: camera height correction is not available and D1/D2
    # area measurements are not yet harmonized. C skips the area filter on NaN.
    supports = {k: sorted((data / k).glob("*.jpg"))[:n] for k in CLASSES}
    for k, paths in supports.items():
        if len(paths) != n:
            raise ValueError(f"Need {n} JPGs for {k}: {data/k}")
    model = Recognizer.from_config(str(cfg_path), device="cpu")
    for k, paths in supports.items():
        model.register(k, [read_image(x) for x in paths])
    print("REGISTER OK: " + ", ".join(f"{k}={len(v)}" for k, v in supports.items()), flush=True)
    print("TOP ONLY: area filter not exercised; raw geometry is uncalibrated.")

    preview = run / "frame_preview"
    out = run / "top_recognition"
    out.mkdir(parents=True, exist_ok=True)
    grid = RectifyGrid.from_config(board, board_path=board["config"])
    rects = []
    for i in range(len(candidates) + 1):
        im = read_image(preview / f"{i:02d}_TOP.jpg")
        pose = estimate_pose(
            im, min_markers=board["min_markers"], pad_px=board["pad_px"], board_path=board["config"]
        )
        print(f"FRAME {i:02d}: markers={pose.markers}, pose_ok={pose.ok}", flush=True)
        rect = rectify(im, pose, grid) if pose.ok and not pose.stale else None
        rects.append(rect)
        if rect is not None:
            write_jpg(out / f"{i:02d}_rectified.jpg", rect)
    fields = [
        "candidate",
        "time_s",
        "reference_candidate",
        "status",
        "pred_block",
        "similarity_score",
        "candidates",
        "raw_center_x_mm",
        "raw_center_y_mm",
        "raw_angle_deg",
        "raw_area_mm2",
        "assembly_verdict",
    ]
    rows = []
    for i, t in enumerate(times, 1):
        row = dict(candidate=i, time_s=t, reference_candidate=i - 1, assembly_verdict="pending")
        ref, cur = rects[i - 1], rects[i]
        if ref is None or cur is None:
            row["status"] = "BOARD_NOT_TRACKED"
        else:
            obs = observe_new_block(ref, cur, grid, cfg["change"])
            if obs is None:
                row["status"] = "NO_NEW_BLOCK"
            elif obs.region.touches_edge:
                row["status"] = "EDGE_TOUCH_REVIEW"
                write_jpg(out / f"{i:02d}_crop.jpg", cv2.cvtColor(obs.crop, cv2.COLOR_RGB2BGR))
            else:
                crop = cv2.cvtColor(obs.crop, cv2.COLOR_RGB2BGR)
                write_jpg(out / f"{i:02d}_crop.jpg", crop)
                pred = model.predict(crop)
                score = float(pred.score)
                row.update(
                    status="PREDICTED" if math.isfinite(score) else "INVALID_SCORE",
                    pred_block=pred.block_id,
                    similarity_score=score if math.isfinite(score) else "",
                    candidates=";".join(pred.candidates),
                    raw_center_x_mm=float(obs.center_mm[0]),
                    raw_center_y_mm=float(obs.center_mm[1]),
                    raw_angle_deg=obs.angle_deg,
                    raw_area_mm2=float(obs.region.area_mm2),
                )
        rows.append(row)
        print(
            f"CAND {i} @ {t:.3f}s: {row['status']} | block={row.get('pred_block','-')} | score={row.get('similarity_score','-')} | pending",
            flush=True,
        )
    with (out / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("SAVED:", out / "predictions.csv")
    print("TOP DIAGNOSTIC COMPLETE. No calibrated position, layer or assembly verdict.")


if __name__ == "__main__":
    main()
