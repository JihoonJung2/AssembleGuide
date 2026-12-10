from pathlib import Path
from dataclasses import replace

from check_d2_layer import (
    VIDEO_DIR,
    BASE_CFG,
    ROI,
    SESSIONS,
    read_frames,
    evaluate,
)

from assembleguide.layer.estimate import estimate_layer

SLOPES = {
    "D01": 0.0613,
    "D02": 0.1044,
}

totals = {
    "baseline": [0, 0, 0],
    "color": [0, 0, 0],
    "position": [0, 0, 0],
    "combined": [0, 0, 0],
}

for design, session in SESSIONS.items():

    position_cfg = replace(
        BASE_CFG,
        base_x=1200,
        base_y_slope=SLOPES[design],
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

    path = VIDEO_DIR / f"{design}_P1_01_SIDE.mp4"
    frames = read_frames(path, session["times"])

    print(f"\n===== {design} =====")
    print(f"Slope: {SLOPES[design]}")

    for i, expected in enumerate(session["expected"], 1):

        print(f"\nSTEP {i} | Expected: {expected}")

        if (design == "D01" and i == 4) or (
            design == "D02" and i == 5
        ):
            print("SKIPPED: Hand present in frame")
            continue

        for name, cfg in configs.items():

            result = estimate_layer(
                frames[i - 1],
                frames[i],
                cfg,
                roi=ROI,
            )

            status = evaluate(result, expected)

            if status == "CORRECT":
                totals[name][0] += 1
            elif status == "WRONG":
                totals[name][1] += 1
            else:
                totals[name][2] += 1

            height = result.height_mm

            if height is None:
                height_text = "None"
            else:
                height_text = f"{height:.2f}"

            print(
                f"{name:10s} "
                f"layer={result.layer} "
                f"height={height_text} "
                f"status={status}"
            )

print("\n===== FINAL COMPARISON =====")

for name, counts in totals.items():
    correct, wrong, unknown = counts
    total = sum(counts)

    print(
        f"{name:10s} "
        f"correct={correct}/{total} "
        f"wrong={wrong} "
        f"unknown={unknown} "
        f"accuracy={correct / total * 100:.2f}%"
    )
