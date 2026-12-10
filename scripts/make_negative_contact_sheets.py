from pathlib import Path

import cv2
import numpy as np


ROOT = Path(r"C:\AssembleGuide_data\raw\webcam")

OUTPUT = Path(
    "results/webcam_calibration/contact_sheets"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

VIDEOS = [
    ("calib_wave_SIDE.mp4", 0.15),
    ("calib_wave_TOP.mp4", 0.15),
    ("calib_stack_SIDE.mp4", 0.5),
]

TILE_W = 420
TILE_H = 260
COLS = 4


for filename, interval in VIDEOS:

    path = ROOT / filename

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    frame_count = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if fps <= 0 or frame_count <= 0:
        cap.release()
        raise RuntimeError(f"Invalid video: {path}")

    duration = frame_count / fps

    tiles = []

    try:

        for t in np.arange(0, duration, interval):

            cap.set(
                cv2.CAP_PROP_POS_MSEC,
                float(t) * 1000,
            )

            ret, frame = cap.read()

            if not ret or frame is None:
                continue

            tile = np.full(
                (TILE_H, TILE_W, 3),
                255,
                dtype=np.uint8,
            )

            image = cv2.resize(
                frame,
                (TILE_W, 236),
            )

            tile[24:, :] = image

            cv2.putText(
                tile,
                f"{t:.2f}s",
                (10, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )

            tiles.append(tile)

    finally:
        cap.release()

    if not tiles:
        raise RuntimeError(f"No frames: {path}")

    rows = (len(tiles) + COLS - 1) // COLS

    sheet = np.full(
        (rows * TILE_H, COLS * TILE_W, 3),
        230,
        dtype=np.uint8,
    )

    for i, tile in enumerate(tiles):

        row = i // COLS
        col = i % COLS

        y = row * TILE_H
        x = col * TILE_W

        sheet[
            y:y+TILE_H,
            x:x+TILE_W,
        ] = tile

    destination = OUTPUT / (
        path.stem + "_negative.jpg"
    )

    saved = cv2.imwrite(
        str(destination),
        sheet,
    )

    if not saved:
        raise RuntimeError(
            f"Save failed: {destination}"
        )

    print(
        f"{filename}: "
        f"{len(tiles)} frames, "
        f"{duration:.3f}s"
    )

    print("Saved:", destination)

print("RESULT: PASS")
