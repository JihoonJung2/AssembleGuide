from pathlib import Path
from dataclasses import replace
import csv

import cv2

from check_d2_layer import (
    BASE_CFG,
    ROI,
    read_frames,
    evaluate,
    format_height,
)

from assembleguide.layer.estimate import estimate_layer


VIDEO_DIR = Path(r"C:\AssembleGuide_data\d2_side")

CALIBRATION_CSV = Path(
    "results/d2_calibration/auto_calibration/"
    "layer_calibration.csv"
)

OUTPUT = Path(
    "results/d2_calibration/auto_comparison"
)

OUTPUT.mkdir(parents=True, exist_ok=True)


SESSIONS = {
    "D01_P1_01": {
        "times": [2, 8.5, 11.5, 15, 19.5, 23],
        "expected": [1, 1, 1, 1, 1],
        "manual_slope": 0.0613,
        "skip": [4, 5],
    },
    "D02_P1_01": {
        "times": [1, 4.5, 8.5, 11.5, 14.5, 17.5, 20.5],
        "expected": [1, 1, 1, 2, 2, 2],
        "manual_slope": 0.1044,
        "skip": [5, 6],
    },
    "D01_P3_04": {
        "times": [0, 3, 18, 21.5, 24, 28],
        "expected": [1, 1, 1, 1, 1],
        "manual_slope": 0.089853,
        "skip": [],
    },
}


with CALIBRATION_CSV.open(
    "r", encoding="utf-8-sig"
) as f:
    calibration = {
        row["session_id"]: row
        for row in csv.DictReader(f)
    }


METHODS = [
    "baseline",
    "color",
    "position",
    "combined",
    "auto_calibration",
]

totals = {}

for name in METHODS:
    totals[name] = {
        "CORRECT": 0,
        "WRONG": 0,
        "UNKNOWN": 0,
    }

records = []
summary = []
skipped = 0


for session_id, session in SESSIONS.items():

    path = VIDEO_DIR / f"{session_id}_SIDE.mp4"

    frames = read_frames(
        path,
        session["times"],
    )

    cal = calibration[session_id]

    position_cfg = replace(
        BASE_CFG,
        base_x=1200,
        base_y_slope=session["manual_slope"],
    )

    configs = {
        "baseline": BASE_CFG,

        "color": replace(
            BASE_CFG,
            use_color_filter=True,
        ),

        "position": position_cfg,

        "combined": replace(
            position_cfg,
            use_color_filter=True,
        ),

        "auto_calibration": replace(
            BASE_CFG,
            base_x=1200,
            base_y=float(cal["base_y"]),
            base_y_slope=float(cal["base_y_slope"]),
            px_per_mm=float(cal["px_per_mm"]),
            use_color_filter=True,
        ),
    }

    session_output = OUTPUT / session_id
    session_output.mkdir(
        parents=True,
        exist_ok=True,
    )

    session_totals = {}

    for name in METHODS:
        session_totals[name] = {
            "CORRECT": 0,
            "WRONG": 0,
            "UNKNOWN": 0,
        }

    print(f"\n===== {session_id} =====")

    print(
        f'Auto base_y={cal["base_y"]}, '
        f'slope={cal["base_y_slope"]}'
    )

    for i, expected in enumerate(
        session["expected"], start=1
    ):

        print(f"\nSTEP {i} | Expected: {expected}")

        if i in session["skip"]:
            print("SKIPPED: Hand-contaminated frame pair")
            skipped += 1
            continue

        ref = frames[i - 1]
        cur = frames[i]

        for name, cfg in configs.items():

            result = estimate_layer(
                ref,
                cur,
                cfg,
                roi=ROI,
            )

            status = evaluate(
                result,
                expected,
            )

            totals[name][status] += 1
            session_totals[name][status] += 1

            print(
                f"{name:18s} "
                f"layer={str(result.layer):4s} "
                f"height={format_height(result.height_mm):>6s} "
                f"status={status}"
            )

            records.append({
                "session_id": session_id,
                "step": i,
                "ref_time": session["times"][i - 1],
                "cur_time": session["times"][i],
                "method": name,
                "expected_layer": expected,
                "predicted_layer": result.layer,
                "height_mm": result.height_mm,
                "status": status,
                "reason": result.reason,
                "base_y": cfg.base_y,
                "base_y_slope": cfg.base_y_slope,
                "px_per_mm": cfg.px_per_mm,
                "bbox": result.bbox,
            })

            preview = cur.copy()

            if result.bbox is not None:
                x, y, w, h = result.bbox

                cv2.rectangle(
                    preview,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    3,
                )

            x1 = ROI[0]
            x2 = ROI[2]

            y1 = round(
                cfg.base_y
                + cfg.base_y_slope
                * (x1 - cfg.base_x)
            )

            y2 = round(
                cfg.base_y
                + cfg.base_y_slope
                * (x2 - cfg.base_x)
            )

            cv2.line(
                preview,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                3,
            )

            text = (
                f"{name} | "
                f"Layer: {result.layer} | "
                f"Height: {format_height(result.height_mm)} | "
                f"{status}"
            )

            cv2.putText(
                preview,
                text,
                (40, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2,
            )

            image_path = (
                session_output
                / f"step{i}_{name}.jpg"
            )

            if not cv2.imwrite(
                str(image_path), preview
            ):
                raise RuntimeError(
                    f"Cannot save: {image_path}"
                )

    print("\n--- SESSION SUMMARY ---")

    for name, counts in session_totals.items():

        total = sum(counts.values())

        if total == 0:
            continue

        accuracy = counts["CORRECT"] / total * 100

        print(
            f"{name:18s} "
            f"correct={counts['CORRECT']}/{total} "
            f"wrong={counts['WRONG']} "
            f"unknown={counts['UNKNOWN']} "
            f"accuracy={accuracy:.2f}%"
        )

        summary.append({
            "session_id": session_id,
            "method": name,
            "total": total,
            "correct": counts["CORRECT"],
            "wrong": counts["WRONG"],
            "unknown": counts["UNKNOWN"],
            "accuracy_pct": round(accuracy, 2),
        })


print("\n===== FINAL COMPARISON =====")

for name, counts in totals.items():

    total = sum(counts.values())

    if total == 0:
        continue

    accuracy = counts["CORRECT"] / total * 100

    print(
        f"{name:18s} "
        f"correct={counts['CORRECT']}/{total} "
        f"wrong={counts['WRONG']} "
        f"unknown={counts['UNKNOWN']} "
        f"accuracy={accuracy:.2f}%"
    )

    summary.append({
        "session_id": "ALL",
        "method": name,
        "total": total,
        "correct": counts["CORRECT"],
        "wrong": counts["WRONG"],
        "unknown": counts["UNKNOWN"],
        "accuracy_pct": round(accuracy, 2),
    })


def save_csv(path, rows):

    if not rows:
        return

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
    OUTPUT / "comparison_details.csv",
    records,
)

save_csv(
    OUTPUT / "comparison_summary.csv",
    summary,
)

print()
print("Skipped frame pairs:", skipped)
print("Total evaluations:", len(records))
print("Output:", OUTPUT)
