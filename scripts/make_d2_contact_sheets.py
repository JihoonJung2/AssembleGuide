from pathlib import Path
import math

import cv2
import numpy as np


VIDEO_DIR = Path(r"C:\AssembleGuide_data\d2_side")

OUTPUT_DIR = Path(
    "results/d2_calibration/contact_sheets"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

INTERVAL = 1.0
COLS = 4

TILE_W = 480
TILE_H = 230
HEADER_H = 30

success = 0
failed = []

for path in sorted(VIDEO_DIR.glob("*.mp4")):

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        failed.append(path.name)
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or count <= 0:
        failed.append(path.name)
        cap.release()
        continue

    duration = count / fps

    times = np.arange(
        0,
        duration,
        INTERVAL,
    )

    rows = math.ceil(len(times) / COLS)

    sheet = np.zeros(
        (
            HEADER_H + rows * TILE_H,
            COLS * TILE_W,
            3,
        ),
        dtype=np.uint8,
    )

    cv2.putText(
        sheet,
        f"{path.stem} | {duration:.2f}s",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )

    valid_frames = 0

    for i, t in enumerate(times):

        cap.set(
            cv2.CAP_PROP_POS_MSEC,
            float(t) * 1000,
        )

        ok, frame = cap.read()

        row = i // COLS
        col = i % COLS

        x = col * TILE_W
        y = HEADER_H + row * TILE_H

        if not ok:
            cv2.putText(
                sheet,
                f"{t:.1f}s READ FAILED",
                (x + 10, y + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )
            continue

        crop = frame[250:650, 800:1800]

        if crop.size == 0:
            crop = frame

        h, w = crop.shape[:2]

        scale = min(
            TILE_W / w,
            (TILE_H - 30) / h,
        )

        resized = cv2.resize(
            crop,
            (
                int(w * scale),
                int(h * scale),
            ),
        )

        rh, rw = resized.shape[:2]

        dx = x + (TILE_W - rw) // 2
        dy = y + 25

        sheet[
            dy:dy + rh,
            dx:dx + rw,
        ] = resized

        cv2.putText(
            sheet,
            f"{t:.1f}s",
            (x + 10, y + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )

        valid_frames += 1

    cap.release()

    output = OUTPUT_DIR / f"{path.stem}.jpg"

    ok, encoded = cv2.imencode(
        ".jpg",
        sheet,
        [cv2.IMWRITE_JPEG_QUALITY, 92],
    )

    if ok and valid_frames > 0:
        encoded.tofile(str(output))
        success += 1

        print(
            f"{path.stem}: "
            f"{valid_frames}/{len(times)} frames SAVED"
        )
    else:
        failed.append(path.name)

print()
print("===== CONTACT SHEET RESULT =====")
print("Success:", success)
print("Failed:", failed)
print("Output:", OUTPUT_DIR)
