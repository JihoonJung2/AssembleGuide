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

OUTPUT = Path(
    "results/webcam_calibration/negative_validation"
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
    use_color_filter=True,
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


SAMPLES = []


def add_samples(video, category, ref_t, cur_times):

    for cur_t in cur_times:

        SAMPLES.append({
            "video": video,
            "category": category,
            "ref_time": ref_t,
            "cur_time": cur_t,
        })


# 1. Empty plate: 10 samples

add_samples(
    "calib_empty",
    "empty_plate",
    0.0,
    [0.5, 1.0, 2.0, 3.0, 4.0,
     5.0, 6.0, 7.0, 8.0, 9.0],
)


# 2. Hand wave: 4 samples

add_samples(
    "calib_wave",
    "hand_wave",
    0.0,
    [1.20, 1.35, 1.50, 1.65],
)


# 3. After hand exit: 6 samples

add_samples(
    "calib_wave",
    "after_hand_exit",
    0.0,
    [1.80, 1.95, 2.10, 2.25, 2.40, 2.55],
)


# 4. Stable blocks: 6 samples

add_samples(
    "calib_stack",
    "stable_block",
    4.5,
    [4.75, 5.0, 5.5],
)

add_samples(
    "calib_stack",
    "stable_block",
    10.5,
    [10.75, 11.0, 11.5],
)


# 5. Removal in progress: 7 samples

add_samples(
    "calib_stack",
    "removal_in_progress",
    5.5,
    [6.0, 6.5, 7.0],
)

add_samples(
    "calib_stack",
    "removal_in_progress",
    11.5,
    [12.0, 12.5, 13.0, 13.5],
)


# 6. Completed removal: 7 samples

add_samples(
    "calib_stack",
    "completed_removal",
    5.5,
    [7.5, 7.75, 8.0],
)

add_samples(
    "calib_stack",
    "completed_removal",
    11.5,
    [14.0, 14.5, 15.0, 16.0],
)


STRESS_CATEGORIES = {
    "hand_wave",
    "removal_in_progress",
}


def read_frames(video, times):

    cap = cv2.VideoCapture(str(video))

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open: {video}"
        )

    frames = {}

    try:

        for t in sorted(times):

            cap.set(
                cv2.CAP_PROP_POS_MSEC,
                t * 1000,
            )

            ret, frame = cap.read()

            if not ret or frame is None:
                raise RuntimeError(
                    f"Frame read failed: {video}, {t}"
                )

            frames[t] = frame

    finally:
        cap.release()

    return frames


def save_csv(path, rows):

    if not rows:
        raise RuntimeError("No rows to save")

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


if len(SAMPLES) != 40:
    raise RuntimeError(
        f"Unexpected sample count: {len(SAMPLES)}"
    )


videos = sorted({
    sample["video"]
    for sample in SAMPLES
})

details = []


for video in videos:

    samples = [
        sample
        for sample in SAMPLES
        if sample["video"] == video
    ]

    times = {0.0}

    for sample in samples:

        times.add(sample["ref_time"])
        times.add(sample["cur_time"])

    frames = read_frames(
        ROOT / f"{video}_SIDE.mp4",
        times,
    )

    calibration = calibrate_layer(
        frames[0.0],
        base_config=BASE_CFG,
        calibration_config=CAL_CFG,
    )

    if not calibration.ok:
        raise RuntimeError(
            f"{video}: {calibration.reason}"
        )

    original_cfg = replace(
        calibration.config,
        fallback_min_area_px=None,
    )

    adaptive_cfg = replace(
        calibration.config,
        fallback_min_area_px=30,
    )

    print(f"\n===== {video} =====")

    print("Base Y:", calibration.config.base_y)
    print("Samples:", len(samples))

    for sample in samples:

        ref = frames[sample["ref_time"]]
        cur = frames[sample["cur_time"]]

        original = estimate_layer(
            ref,
            cur,
            original_cfg,
            roi=ROI,
        )

        adaptive = estimate_layer(
            ref,
            cur,
            adaptive_cfg,
            roi=ROI,
        )

        original_fp = original.layer is not None
        adaptive_fp = adaptive.layer is not None

        new_fp = (
            not original_fp
            and adaptive_fp
        )

        if sample["category"] in STRESS_CATEGORIES:
            group = "stress"
        else:
            group = "stable"

        details.append({
            **sample,
            "group": group,
            "original_layer": original.layer,
            "original_reason": original.reason,
            "original_height_mm": original.height_mm,
            "adaptive_layer": adaptive.layer,
            "adaptive_reason": adaptive.reason,
            "adaptive_height_mm": adaptive.height_mm,
            "adaptive_bbox": adaptive.bbox,
            "original_fp": int(original_fp),
            "adaptive_fp": int(adaptive_fp),
            "new_fp": int(new_fp),
            "matched": int(original == adaptive),
        })

        if original_fp or adaptive_fp:

            print(
                f"DETECTION: {sample['category']} "
                f"{sample['ref_time']:.2f}s -> "
                f"{sample['cur_time']:.2f}s"
            )

            print("  ORIGINAL:", original)
            print("  ADAPTIVE:", adaptive)
            print("  NEW FP:", new_fp)


summary = []

categories = list(dict.fromkeys(
    sample["category"]
    for sample in SAMPLES
))


for category in categories + [
    "STABLE_TOTAL",
    "STRESS_TOTAL",
    "ALL",
]:

    if category == "ALL":
        rows = details

    elif category == "STABLE_TOTAL":

        rows = [
            row for row in details
            if row["group"] == "stable"
        ]

    elif category == "STRESS_TOTAL":

        rows = [
            row for row in details
            if row["group"] == "stress"
        ]

    else:

        rows = [
            row for row in details
            if row["category"] == category
        ]

    count = len(rows)

    original_fp = sum(
        row["original_fp"] for row in rows
    )

    adaptive_fp = sum(
        row["adaptive_fp"] for row in rows
    )

    new_fp = sum(
        row["new_fp"] for row in rows
    )

    summary.append({
        "category": category,
        "samples": count,
        "original_fp": original_fp,
        "adaptive_fp": adaptive_fp,
        "new_fp": new_fp,
        "original_fp_pct": round(
            original_fp / count * 100, 2
        ),
        "adaptive_fp_pct": round(
            adaptive_fp / count * 100, 2
        ),
    })


save_csv(
    OUTPUT / "negative_details.csv",
    details,
)

save_csv(
    OUTPUT / "negative_summary.csv",
    summary,
)


print("\n===== NEGATIVE VALIDATION SUMMARY =====")

for row in summary:

    print(
        f"{row['category']:24s} | "
        f"N={row['samples']:2d} | "
        f"original_FP={row['original_fp']} | "
        f"adaptive_FP={row['adaptive_fp']} | "
        f"new_FP={row['new_fp']}"
    )


print("\n===== REASON DISTRIBUTION =====")

print(
    "Original:",
    dict(Counter(
        row["original_reason"]
        for row in details
    )),
)

print(
    "Adaptive:",
    dict(Counter(
        row["adaptive_reason"]
        for row in details
    )),
)


stable_new_fp = sum(
    row["new_fp"]
    for row in details
    if row["group"] == "stable"
)

stress_new_fp = sum(
    row["new_fp"]
    for row in details
    if row["group"] == "stress"
)


print("\n===== FINAL RESULT =====")

print("Samples:", len(details))
print("Total evaluations:", len(details) * 2)
print("Stable new FP:", stable_new_fp)
print("Stress new FP:", stress_new_fp)

if stable_new_fp == 0 and stress_new_fp == 0:
    print("REGRESSION: PASS - no additional FP")
else:
    print("REGRESSION: REVIEW - additional FP found")

print("Saved:", OUTPUT.resolve())
