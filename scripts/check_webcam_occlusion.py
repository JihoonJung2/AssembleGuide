from pathlib import Path
from dataclasses import replace
from collections import Counter
import csv
import cv2

from assembleguide.layer.estimate import (
    LayerConfig,
    estimate_layer,
)

from assembleguide.layer.calibration import (
    CalibrationConfig,
    calibrate_layer,
)

ROOT = Path(r"C:\AssembleGuide_data\raw\webcam")

VIDEO = ROOT / "D02_P1_01W_SIDE.mp4"

OUTPUT = Path(
    "results/webcam_calibration/occlusion_sweep"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

ROI = (400, 266, 920, 420)

BASE_CFG = LayerConfig(
    base_y=389.0,
    px_per_mm=2.43,
    block_height_mm=19.2,
    tolerance_mm=6.0,
    diff_thresh=25,
    min_area_px=100,
    kernel_px=3,
    min_height_mm=6.0,
)

CAL_CFG = CalibrationConfig(
    reference_base_x=660.0,
    reference_base_y=389.0,
    reference_edge_y=427.528,
    px_per_mm=2.43,
    frame_width=1280,
    frame_height=720,
    min_plate_width=200,
    min_plate_area=4444,
    min_edge_points=67,
    max_fit_rmse_px=2.0,
    roi_pad_x=20,
    roi_pad_top=120,
    roi_pad_bottom=20,
)

STEPS = [
    ("S1", 1.0, [3.0, 3.5, 4.0, 4.5, 5.0], 1),
    ("S2", 5.0, [7.0, 7.25, 7.5, 7.75, 8.0], 1),
    ("S3", 8.0, [10.0, 10.5, 11.0, 11.5, 12.0], 1),
    ("S4", 12.5, [14.0, 14.5, 15.0, 15.5, 16.0], 2),
    ("S5", 16.0, [18.0, 18.25, 18.5, 18.75, 19.0], 2),
    ("S6", 19.0, [21.5, 21.75, 22.0, 22.25, 22.5], 2),
]

SAMPLES = []

for step, ref_t, times, layer in STEPS:
    for i, cur_t in enumerate(times, start=1):
        SAMPLES.append(
            (f"{step}_{i:02d}", ref_t, cur_t, layer)
        )

NEGATIVES = [
    ("N01", 0.0, 0.5, None),
    ("N02", 0.5, 1.0, None),
    ("N03", 3.5, 4.5, None),
    ("N04", 4.0, 5.0, None),
    ("N05", 7.0, 8.0, None),
    ("N06", 10.0, 11.0, None),
    ("N07", 11.0, 12.0, None),
    ("N08", 14.5, 15.5, None),
    ("N09", 18.0, 19.0, None),
    ("N10", 21.5, 22.5, None),
]

ALL_SAMPLES = SAMPLES + NEGATIVES

times = {0.0}

for _, ref_t, cur_t, _ in ALL_SAMPLES:
    times.add(ref_t)
    times.add(cur_t)

frames = {}

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError("Cannot open video")

try:
    for t in sorted(times):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)

        ret, frame = cap.read()

        if not ret or frame is None:
            raise RuntimeError(f"Read failed: {t}")

        frames[t] = frame
finally:
    cap.release()

calibration = calibrate_layer(
    frames[0.0],
    base_config=BASE_CFG,
    calibration_config=CAL_CFG,
)

if not calibration.ok:
    raise RuntimeError(calibration.reason)

AUTO_CFG = calibration.config

print("===== CALIBRATION =====")
print("Base Y:", AUTO_CFG.base_y)
print("Slope:", AUTO_CFG.base_y_slope)
print("ROI:", ROI)
print("Positive samples:", len(SAMPLES))
print("Negative samples:", len(NEGATIVES))

details = []
summary = []

for color_filter in [False, True]:

    for kernel in [3, 1]:

        for area in [100, 75, 50, 30, 20, 10]:

            cfg = replace(
                AUTO_CFG,
                use_color_filter=color_filter,
                kernel_px=kernel,
                min_area_px=area,
            )

            counts = Counter()
            step_correct = Counter()

            for sample, ref_t, cur_t, expected in ALL_SAMPLES:

                result = estimate_layer(
                    frames[ref_t],
                    frames[cur_t],
                    cfg,
                    roi=ROI,
                )

                predicted = result.layer

                if expected is None:

                    if predicted is None:
                        status = "NO_FALSE_LAYER"
                    else:
                        status = "FALSE_POSITIVE"

                else:

                    if predicted is None:
                        status = "UNKNOWN"
                    elif predicted == expected:
                        status = "CORRECT"
                        step = sample.split("_")[0]
                        step_correct[step] += 1
                    else:
                        status = "WRONG"

                counts[status] += 1

                details.append({
                    "sample": sample,
                    "ref_time": ref_t,
                    "cur_time": cur_t,
                    "expected": expected,
                    "predicted": predicted,
                    "height_mm": result.height_mm,
                    "reason": result.reason,
                    "bbox": result.bbox,
                    "color_filter": color_filter,
                    "kernel": kernel,
                    "min_area": area,
                    "status": status,
                })

            row = {
                "color_filter": color_filter,
                "kernel": kernel,
                "min_area": area,
                "correct": counts["CORRECT"],
                "wrong": counts["WRONG"],
                "unknown": counts["UNKNOWN"],
                "false_positive": counts["FALSE_POSITIVE"],
                "no_false_layer": counts["NO_FALSE_LAYER"],
                "accuracy_pct": round(
                    counts["CORRECT"] / len(SAMPLES) * 100,
                    2,
                ),
            }

            for step in range(1, 7):
                name = f"S{step}"
                row[name] = step_correct[name]

            summary.append(row)

summary.sort(
    key=lambda r: (
        r["false_positive"],
        r["wrong"],
        -r["correct"],
    )
)

def save_csv(path, rows):

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)

save_csv(
    OUTPUT / "sweep_details.csv",
    details,
)

save_csv(
    OUTPUT / "sweep_summary.csv",
    summary,
)

print("\n===== OCCLUSION SWEEP =====")

for row in summary:

    print(
        f"color={str(row['color_filter']):5s} | "
        f"kernel={row['kernel']} | "
        f"area={row['min_area']:3d} | "
        f"correct={row['correct']:2d}/30 | "
        f"wrong={row['wrong']:2d} | "
        f"unknown={row['unknown']:2d} | "
        f"FP={row['false_positive']:2d}/10 | "
        f"S2={row['S2']}/5 | "
        f"S3={row['S3']}/5 | "
        f"accuracy={row['accuracy_pct']:.2f}%"
    )

print("\n===== TOP CANDIDATES =====")

for row in summary[:5]:
    print(row)

print("\nConfigurations:", len(summary))
print("Total evaluations:", len(details))
print("Saved:", OUTPUT.resolve())
