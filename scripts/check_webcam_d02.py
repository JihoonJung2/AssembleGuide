from pathlib import Path
from dataclasses import replace
from collections import defaultdict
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

OUTPUT = Path("results/webcam_calibration/d02_comparison")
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

SAMPLES = [
    ("S1_01", 1.0, 3.0, 1),
    ("S1_02", 1.0, 3.5, 1),
    ("S1_03", 1.0, 4.0, 1),
    ("S1_04", 1.0, 4.5, 1),
    ("S1_05", 1.0, 5.0, 1),
    ("S2_01", 5.0, 7.0, 1),
    ("S2_02", 5.0, 7.25, 1),
    ("S2_03", 5.0, 7.5, 1),
    ("S2_04", 5.0, 7.75, 1),
    ("S2_05", 5.0, 8.0, 1),
    ("S3_01", 8.0, 10.0, 1),
    ("S3_02", 8.0, 10.5, 1),
    ("S3_03", 8.0, 11.0, 1),
    ("S3_04", 8.0, 11.5, 1),
    ("S3_05", 8.0, 12.0, 1),
    ("S4_01", 12.5, 14.0, 2),
    ("S4_02", 12.5, 14.5, 2),
    ("S4_03", 12.5, 15.0, 2),
    ("S4_04", 12.5, 15.5, 2),
    ("S4_05", 12.5, 16.0, 2),
    ("S5_01", 16.0, 18.0, 2),
    ("S5_02", 16.0, 18.25, 2),
    ("S5_03", 16.0, 18.5, 2),
    ("S5_04", 16.0, 18.75, 2),
    ("S5_05", 16.0, 19.0, 2),
    ("S6_01", 19.0, 21.5, 2),
    ("S6_02", 19.0, 21.75, 2),
    ("S6_03", 19.0, 22.0, 2),
    ("S6_04", 19.0, 22.25, 2),
    ("S6_05", 19.0, 22.5, 2),
]


def read_frame(cap, t, fps):
    index = int(round(t * fps))

    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ret, frame = cap.read()

    if not ret or frame is None:
        raise RuntimeError(f"Frame read failed: {index}")

    return frame


cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError("Cannot open video")

details = []
stats = defaultdict(
    lambda: {
        "correct": 0,
        "wrong": 0,
        "unknown": 0,
    }
)

try:
    fps = cap.get(cv2.CAP_PROP_FPS)

    empty = read_frame(cap, 0.0, fps)

    calibration = calibrate_layer(
        empty,
        base_config=BASE_CFG,
        calibration_config=CAL_CFG,
    )

    if not calibration.ok:
        raise RuntimeError(calibration.reason)

    auto_cfg = calibration.config

    color_cfg = replace(
        BASE_CFG,
        use_color_filter=True,
    )

    position_cfg = replace(
        BASE_CFG,
        base_x=auto_cfg.base_x,
        base_y_slope=auto_cfg.base_y_slope,
    )

    combined_cfg = replace(
        position_cfg,
        use_color_filter=True,
    )

    methods = {
        "baseline": BASE_CFG,
        "color": color_cfg,
        "position": position_cfg,
        "combined": combined_cfg,
        "auto": auto_cfg,
    }

    print("===== CALIBRATION =====")
    print("Base Y:", auto_cfg.base_y)
    print("Slope:", auto_cfg.base_y_slope)
    print("Offset:", calibration.offset_y)
    print("Fixed ROI:", ROI)

    for sample, ref_t, cur_t, expected in SAMPLES:

        ref = read_frame(cap, ref_t, fps)
        cur = read_frame(cap, cur_t, fps)

        print("\n" + "=" * 65)
        print(
            f"{sample} | ref={ref_t}s | "
            f"cur={cur_t}s | expected={expected}"
        )

        for method, cfg in methods.items():

            result = estimate_layer(
                ref,
                cur,
                cfg,
                roi=ROI,
            )

            if result.layer is None:
                status = "UNKNOWN"
            elif result.layer == expected:
                status = "CORRECT"
            else:
                status = "WRONG"

            stats[method][status.lower()] += 1

            if result.height_mm is not None:
                height = round(result.height_mm, 3)
                nominal_error = round(
                    abs(height - expected * 19.2), 3
                )
            else:
                height = None
                nominal_error = None

            print(
                f"{method:10s} | "
                f"layer={str(result.layer):4s} | "
                f"height={str(height):8s} | "
                f"{status:7s} | "
                f"reason={result.reason} | "
                f"bbox={result.bbox}"
            )

            details.append({
                "sample": sample,
                "ref_time": ref_t,
                "cur_time": cur_t,
                "method": method,
                "expected_layer": expected,
                "predicted_layer": result.layer,
                "height_mm": height,
                "nominal_error_mm": nominal_error,
                "status": status,
                "reason": result.reason,
                "bbox": result.bbox,
                "base_y": cfg.base_y,
                "base_y_slope": cfg.base_y_slope,
                "px_per_mm": cfg.px_per_mm,
            })

finally:
    cap.release()

details_path = OUTPUT / "comparison_details.csv"

with details_path.open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(details[0].keys())
    )
    writer.writeheader()
    writer.writerows(details)

print("\n===== D02 COMPARISON SUMMARY =====")

summary = []

for method, values in stats.items():
    total = sum(values.values())
    accuracy = 100.0 * values["correct"] / total

    print(
        f"{method:10s} | "
        f"correct={values['correct']}/{total} | "
        f"wrong={values['wrong']} | "
        f"unknown={values['unknown']} | "
        f"accuracy={accuracy:.2f}%"
    )

    summary.append({
        "method": method,
        "total": total,
        **values,
        "accuracy_pct": round(accuracy, 3),
    })

summary_path = OUTPUT / "comparison_summary.csv"

with summary_path.open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(summary[0].keys())
    )
    writer.writeheader()
    writer.writerows(summary)

print("\nEvaluations:", len(details))
print("Details:", details_path.resolve())
print("Summary:", summary_path.resolve())
