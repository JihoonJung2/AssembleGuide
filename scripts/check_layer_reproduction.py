from pathlib import Path
from collections import Counter
from dataclasses import replace
import csv

import cv2

from check_d2_layer import (
    BASE_CFG,
    ROI,
    read_frames
)

from assembleguide.layer.estimate import (
    estimate_layer
)

from assembleguide.layer.calibration import (
    calibrate_layer
)


VIDEO_DIR = Path(
    r"C:\AssembleGuide_data\d2_side"
)

GT_CSV = Path(
    r"C:\AssembleGuide_data\labels\d2_layer_gt_draft.csv"
)

CAL_CSV = Path(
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


def load_csv(path):

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as f:

        return list(csv.DictReader(f))


def evaluate(result, expected):

    if result.layer is None:
        return "UNKNOWN"

    if result.layer == expected:
        return "CORRECT"

    return "WRONG"


gt_rows = load_csv(GT_CSV)

cal_rows = {
    row["session_id"]: row
    for row in load_csv(CAL_CSV)
}

sessions = {}

for row in gt_rows:

    if row["valid"] != "1":
        continue

    session_id = row["session_id"]

    if session_id not in sessions:
        sessions[session_id] = []

    sessions[session_id].append(row)


details = []
failed = []

old_counts = Counter()
new_counts = Counter()


for session_id, rows in sorted(
    sessions.items()
):

    video = (
        VIDEO_DIR
        / f"{session_id}_SIDE.mp4"
    )

    if not video.exists():
        failed.append(
            (session_id, "video_missing")
        )
        continue

    if session_id not in cal_rows:
        failed.append(
            (session_id, "calibration_missing")
        )
        continue

    cap = cv2.VideoCapture(str(video))

    ok, initial_frame = cap.read()

    cap.release()

    if not ok:
        failed.append(
            (session_id, "initial_frame_failed")
        )
        continue

    calibration = calibrate_layer(
        initial_frame,
        base_config=BASE_CFG
    )

    if not calibration.ok:
        failed.append(
            (session_id, calibration.reason)
        )
        continue

    old = cal_rows[session_id]

    old_config = replace(
        BASE_CFG,
        base_x=float(old["base_x"]),
        base_y=float(old["base_y"]),
        base_y_slope=float(
            old["base_y_slope"]
        ),
        px_per_mm=float(old["px_per_mm"]),
        use_color_filter=True
    )

    new_config = calibration.config

    times = set()

    for row in rows:

        times.add(float(row["ref_time"]))
        times.add(float(row["cur_time"]))

    times = sorted(times)

    try:

        frames = read_frames(
            video,
            times
        )

    except Exception as exc:

        failed.append(
            (session_id, str(exc))
        )

        continue

    frame_map = dict(
        zip(times, frames)
    )

    matched = 0

    for row in rows:

        expected = int(
            row["expected_layer"]
        )

        ref = frame_map[
            float(row["ref_time"])
        ]

        cur = frame_map[
            float(row["cur_time"])
        ]

        old_result = estimate_layer(
            ref,
            cur,
            old_config,
            roi=ROI
        )

        new_result = estimate_layer(
            ref,
            cur,
            new_config,
            roi=ROI
        )

        old_status = evaluate(
            old_result,
            expected
        )

        new_status = evaluate(
            new_result,
            expected
        )

        old_counts[old_status] += 1
        new_counts[new_status] += 1

        if (
            old_result.layer
            == new_result.layer
        ):
            status = "MATCH"
            matched += 1

        else:
            status = "DIFFERENT"

        height_diff = ""

        if (
            old_result.height_mm is not None
            and new_result.height_mm is not None
        ):

            height_diff = round(
                abs(
                    old_result.height_mm
                    - new_result.height_mm
                ),
                6
            )

        details.append({
            "session_id": session_id,
            "step": row["step"],
            "evaluation_split": row[
                "evaluation_split"
            ],
            "expected_layer": expected,
            "old_layer": old_result.layer,
            "new_layer": new_result.layer,
            "old_height_mm": old_result.height_mm,
            "new_height_mm": new_result.height_mm,
            "height_diff_mm": height_diff,
            "old_status": old_status,
            "new_status": new_status,
            "comparison": status
        })

        if status == "DIFFERENT":

            print(
                "DIFFERENT:",
                session_id,
                "step",
                row["step"],
                old_result.layer,
                "->",
                new_result.layer
            )

    print(
        f"{session_id}: "
        f"{matched}/{len(rows)} MATCH"
    )


if details:

    output = (
        OUTPUT_DIR
        / "layer_reproduction.csv"
    )

    with output.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                details[0].keys()
            )
        )

        writer.writeheader()
        writer.writerows(details)


total = len(details)

matched = sum(
    row["comparison"] == "MATCH"
    for row in details
)

height_diffs = [
    row["height_diff_mm"]
    for row in details
    if row["height_diff_mm"] != ""
]


print()
print("===== LAYER REPRODUCTION =====")

print("Expected pairs:", sum(
    len(rows)
    for rows in sessions.values()
))

print("Evaluated pairs:", total)
print("Matched:", matched)
print("Different:", total - matched)
print("Failed sessions:", len(failed))

if total > 0:

    print(
        "Match rate:",
        round(matched / total * 100, 2),
        "%"
    )

    print("Old correct:", old_counts["CORRECT"])
    print("Old wrong:", old_counts["WRONG"])
    print("Old unknown:", old_counts["UNKNOWN"])

    print("New correct:", new_counts["CORRECT"])
    print("New wrong:", new_counts["WRONG"])
    print("New unknown:", new_counts["UNKNOWN"])

    print(
        "Old accuracy:",
        round(
            old_counts["CORRECT"]
            / total * 100,
            2
        ),
        "%"
    )

    print(
        "New accuracy:",
        round(
            new_counts["CORRECT"]
            / total * 100,
            2
        ),
        "%"
    )


if height_diffs:

    print(
        "Mean height difference:",
        round(
            sum(height_diffs)
            / len(height_diffs),
            6
        ),
        "mm"
    )

    print(
        "Max height difference:",
        max(height_diffs),
        "mm"
    )


for item in failed:
    print("FAILED:", item)

print("Output:", OUTPUT_DIR)
