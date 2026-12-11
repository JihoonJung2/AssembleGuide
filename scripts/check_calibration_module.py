from pathlib import Path
from time import perf_counter
import csv

import cv2

from assembleguide.layer.calibration import (
    calibrate_layer
)


VIDEO_DIR = Path(
    r"C:\AssembleGuide_data\d2_side"
)

REFERENCE_CSV = Path(
    "results/d2_calibration/auto_calibration/"
    "layer_calibration.csv"
)

OUTPUT_DIR = Path(
    "results/d2_calibration/module_validation"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


with REFERENCE_CSV.open(
    "r",
    encoding="utf-8-sig"
) as f:

    reference = {
        row["session_id"]: row
        for row in csv.DictReader(f)
    }


rows = []
failed = []

videos = sorted(
    VIDEO_DIR.glob("*_SIDE.mp4")
)


for path in videos:

    session_id = path.stem.replace(
        "_SIDE",
        ""
    )

    cap = cv2.VideoCapture(str(path))

    ok, frame = cap.read()

    cap.release()

    if not ok:
        failed.append(
            (session_id, "video_read_failed")
        )
        continue

    if session_id not in reference:
        failed.append(
            (session_id, "reference_missing")
        )
        continue

    start = perf_counter()

    result = calibrate_layer(frame)

    latency_ms = (
        perf_counter() - start
    ) * 1000

    if not result.ok:
        failed.append(
            (session_id, result.reason)
        )
        continue

    old = reference[session_id]

    old_base_y = float(old["base_y"])
    old_slope = float(old["base_y_slope"])

    new_base_y = result.config.base_y
    new_slope = result.config.base_y_slope

    base_y_diff = abs(
        new_base_y - old_base_y
    )

    slope_diff = abs(
        new_slope - old_slope
    )

    old_roi = (
        int(old["roi_x1"]),
        int(old["roi_y1"]),
        int(old["roi_x2"]),
        int(old["roi_y2"])
    )

    roi_diff = max(
        abs(a - b)
        for a, b in zip(
            old_roi,
            result.roi
        )
    )

    if (
        base_y_diff <= 1.0
        and slope_diff <= 0.001
        and roi_diff <= 2
    ):
        status = "PASS"
    else:
        status = "REVIEW"

    rows.append({
        "session_id": session_id,
        "old_base_y": old_base_y,
        "new_base_y": new_base_y,
        "base_y_diff": round(base_y_diff, 6),
        "old_slope": old_slope,
        "new_slope": new_slope,
        "slope_diff": round(slope_diff, 8),
        "roi_diff_px": roi_diff,
        "rmse_px": result.plate.rmse_px,
        "latency_ms": round(latency_ms, 3),
        "status": status
    })

    print(
        f"{session_id} | "
        f"base_diff={base_y_diff:.3f}px | "
        f"slope_diff={slope_diff:.6f} | "
        f"roi_diff={roi_diff}px | "
        f"rmse={result.plate.rmse_px:.3f}px | "
        f"{latency_ms:.2f}ms | "
        f"{status}"
    )


if rows:

    output = (
        OUTPUT_DIR / "module_validation.csv"
    )

    with output.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


passed = sum(
    row["status"] == "PASS"
    for row in rows
)

review = sum(
    row["status"] == "REVIEW"
    for row in rows
)


print()
print("===== MODULE VALIDATION =====")
print("Videos:", len(videos))
print("Reference sessions:", len(reference))
print("Success:", len(rows))
print("PASS:", passed)
print("REVIEW:", review)
print("Failed:", len(failed))

missing_videos = sorted(
    set(reference)
    - {
        path.stem.replace("_SIDE", "")
        for path in videos
    }
)

print("Missing videos:", missing_videos)

if rows:

    print(
        "Max base Y diff:",
        max(r["base_y_diff"] for r in rows)
    )

    print(
        "Max slope diff:",
        max(r["slope_diff"] for r in rows)
    )

    print(
        "Max ROI diff:",
        max(r["roi_diff_px"] for r in rows)
    )

    print(
        "Mean calibration latency:",
        round(
            sum(r["latency_ms"] for r in rows)
            / len(rows),
            3
        ),
        "ms"
    )

    print(
        "Max calibration latency:",
        max(r["latency_ms"] for r in rows),
        "ms"
    )

for item in failed:
    print("FAILED:", item)

print("Output:", OUTPUT_DIR)
