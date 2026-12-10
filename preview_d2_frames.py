"""Inspect D2 TOP/SIDE frames at candidate times; does not judge or assume sync."""

import argparse
import csv
import math
import os
from pathlib import Path

import cv2
import numpy as np

from assembleguide.common.imageio import save_jpg, tile


def read_frames(path, times):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid FPS: {path}")
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        targets = [round(t * fps) if t >= 0 else -1 for t in times]
        wanted = set(i for i in targets if i >= 0)
        images = {}
        if wanted:
            for i in range(max(wanted) + 1):
                ok, frame = cap.read()
                if not ok:
                    break
                if i in wanted:
                    images[i] = frame.copy()
        print(
            f"{path.name}: FPS={fps:.6f}, metadata frames={count}, read targets={len(images)}/{len(wanted)}"
        )
        return fps, [(i, images.get(i)) for i in targets]
    finally:
        cap.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--top", default=os.getenv("TOP"))
    p.add_argument("--side", default=os.getenv("SIDE"))
    p.add_argument(
        "--candidates", type=Path, default=Path("runs/integration/D01_P1_01/candidates.csv")
    )
    p.add_argument(
        "--side-offset",
        type=float,
        default=0.0,
        help="SIDE local time minus TOP local time, seconds; default is unverified",
    )
    args = p.parse_args()
    if not args.top or not args.side:
        p.error("Set TOP and SIDE or supply --top and --side")
    if not math.isfinite(args.side_offset):
        p.error("Invalid offset")
    with args.candidates.open(encoding="utf-8-sig", newline="") as f:
        times = [float(r["time_s"]) for r in csv.DictReader(f)]
    if (
        not times
        or any(not math.isfinite(t) or t < 0 for t in times)
        or any(b <= a for a, b in zip(times, times[1:]))
    ):
        raise ValueError("Candidate times must be finite and strictly increasing")
    times = [0.0] + times
    tf, top = read_frames(args.top, times)
    sf, side = read_frames(args.side, [t + args.side_offset for t in times])
    folder = args.candidates.resolve().parent / "frame_preview"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for j, ((ti, a), (si, b)) in enumerate(zip(top, side)):
        label = "START" if j == 0 else f"CAND {j}"
        if a is not None:
            save_jpg(folder / f"{j:02d}_TOP.jpg", a)
        if b is not None:
            save_jpg(folder / f"{j:02d}_SIDE.jpg", b)
        rows.append(
            np.hstack(
                [
                    tile(a, f"{label} TOP {ti/tf:.3f}s / f{ti}"),
                    tile(b, f"{label} SIDE {si/sf:.3f}s / f{si}"),
                ]
            )
        )
    save_jpg(folder / "contact_sheet.jpg", np.vstack(rows))
    print(f'PREVIEW SAVED: {folder / "contact_sheet.jpg"}')
    print(
        "Preview only. Start frame is not verified empty; TOP/SIDE synchronization and calibration are not verified."
    )
    if any(x is None for _, x in top + side):
        print("WARNING: some requested frames could not be read.")


if __name__ == "__main__":
    main()
