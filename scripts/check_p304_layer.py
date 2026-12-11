from dataclasses import replace
from pathlib import Path

import cv2

from check_d2_layer import (
    VIDEO_DIR,
    BASE_CFG,
    ROI,
    read_frames,
    evaluate,
    format_height,
)

from assembleguide.layer.estimate import estimate_layer

SLOPE = 0.089853

path = VIDEO_DIR / "D01_P3_04_SIDE.mp4"

times = [0, 3, 18, 21.5, 24, 28]
frames = read_frames(path, times)

position_cfg = replace(
    BASE_CFG,
    base_x=1200,
    base_y_slope=SLOPE,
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
}

totals = {}

for name in configs:
    totals[name] = {
        "CORRECT": 0,
        "WRONG": 0,
        "UNKNOWN": 0,
    }

output = Path("results/d2_calibration/p304")
output.mkdir(parents=True, exist_ok=True)

print("===== D01_P3_04 =====")
print(f"Slope: {SLOPE}")

for i in range(1, len(frames)):
    ref = frames[i - 1]
    cur = frames[i]

    print(f"\nSTEP {i} | Expected: 1")

    for name, cfg in configs.items():
        result = estimate_layer(
            ref,
            cur,
            cfg,
            roi=ROI,
        )

        status = evaluate(result, 1)
        totals[name][status] += 1

        print(
            f"{name:10s} "
            f"layer={result.layer} "
            f"height={format_height(result.height_mm)} "
            f"bbox={result.bbox} "
            f"status={status}"
        )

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
            + cfg.base_y_slope * (x1 - cfg.base_x)
        )

        y2 = round(
            cfg.base_y
            + cfg.base_y_slope * (x2 - cfg.base_x)
        )

        cv2.line(
            preview,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            3,
        )

        cv2.imwrite(
            str(output / f"step{i}_{name}.png"),
            preview,
        )

print("\n===== FINAL COMPARISON =====")

for name, counts in totals.items():
    total = sum(counts.values())
    accuracy = counts["CORRECT"] / total * 100

    print(
        f"{name:10s} "
        f"correct={counts['CORRECT']}/{total} "
        f"wrong={counts['WRONG']} "
        f"unknown={counts['UNKNOWN']} "
        f"accuracy={accuracy:.2f}%"
    )

print(f"\nImages saved: {output}")
