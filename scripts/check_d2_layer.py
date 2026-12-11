from pathlib import Path
from dataclasses import replace

import cv2

from assembleguide.layer.estimate import (
    LayerConfig,
    estimate_layer,
)

VIDEO_DIR = Path.home() / "Downloads"

BASE_CFG = LayerConfig(
    base_y=470,
    px_per_mm=3.4,
)

COLOR_CFG = replace(
    BASE_CFG,
    use_color_filter=True,
)

ROI = (950, 310, 1710, 580)

SESSIONS = {
    "D01": {
        "times": [2, 8.5, 11.5, 15, 19.5, 23],
        "expected": [1, 1, 1, 1, 1],
    },
    "D02": {
        "times": [1, 4.5, 8.5, 11.5, 14.5, 17.5, 20.5],
        "expected": [1, 1, 1, 2, 2, 2],
    },
}


def read_frames(path, times):
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {path}")

    frames = []

    try:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()

            if not ok:
                raise RuntimeError(f"Cannot read: {path}, {t}s")

            frames.append(frame)
    finally:
        cap.release()

    return frames


def evaluate(result, expected):
    if result.layer is None:
        return "UNKNOWN"

    if result.layer == expected:
        return "CORRECT"

    return "WRONG"


def format_height(height):
    if height is None:
        return "None"

    return f"{height:.2f}"


def main():
    totals = {
        "baseline": {"CORRECT": 0, "WRONG": 0, "UNKNOWN": 0},
        "color": {"CORRECT": 0, "WRONG": 0, "UNKNOWN": 0},
    }

    output_dir = Path("results/d2_calibration")
    output_dir.mkdir(parents=True, exist_ok=True)

    for design, session in SESSIONS.items():
        path = VIDEO_DIR / f"{design}_P1_01_SIDE.mp4"

        frames = read_frames(path, session["times"])

        print(f"\n===== {design} =====")
        print(f"Frame shape: {frames[0].shape}")

        for i, expected in enumerate(session["expected"], start=1):
            ref = frames[i - 1]
            cur = frames[i]

            baseline = estimate_layer(
                ref, cur, BASE_CFG, roi=ROI
            )

            color = estimate_layer(
                ref, cur, COLOR_CFG, roi=ROI
            )

            print(f"\nSTEP {i} | Expected layer: {expected}")

            for name, result in [
                ("baseline", baseline),
                ("color", color),
            ]:
                status = evaluate(result, expected)
                totals[name][status] += 1

                print(
                    f"  {name:8s} "
                    f"layer={result.layer} "
                    f"height={format_height(result.height_mm)} "
                    f"bbox={result.bbox} "
                    f"status={status}"
                )

            preview = cur.copy()

            x0, y0, x1, y1 = ROI
            cv2.rectangle(
                preview, (x0, y0), (x1, y1),
                (255, 255, 255), 2
            )

            for result, box_color in [
                (baseline, (0, 0, 255)),
                (color, (0, 255, 0)),
            ]:
                if result.bbox is not None:
                    x, y, w, h = result.bbox

                    cv2.rectangle(
                        preview,
                        (x, y),
                        (x + w, y + h),
                        box_color,
                        3,
                    )

            cv2.imwrite(
                str(output_dir / f"{design}_step{i}.png"),
                preview,
            )

    print("\n===== FINAL COMPARISON =====")

    for name, counts in totals.items():
        total = sum(counts.values())
        accuracy = counts["CORRECT"] / total * 100

        print(
            f"{name}: "
            f"correct={counts['CORRECT']}/{total}, "
            f"wrong={counts['WRONG']}, "
            f"unknown={counts['UNKNOWN']}, "
            f"accuracy={accuracy:.2f}%"
        )

    print(f"\nImages saved to: {output_dir}")


if __name__ == "__main__":
    main()
