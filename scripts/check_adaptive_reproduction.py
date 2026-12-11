from pathlib import Path
from dataclasses import replace
from collections import Counter
from time import perf_counter
import ast
import csv

import cv2
import numpy as np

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
    "results/webcam_calibration/adaptive_reproduction"
)

OUTPUT.mkdir(parents=True, exist_ok=True)


SESSIONS = [
    (
        "D01_P1_01W",
        Path("scripts/check_webcam_d01.py"),
    ),
    (
        "D02_P1_01W",
        Path("scripts/check_webcam_adaptive.py"),
    ),
]


def load_settings(path):

    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    required = {
        "ROI",
        "BASE_CFG",
        "CAL_CFG",
        "STEPS",
        "NEGATIVES",
    }

    namespace = {
        "LayerConfig": LayerConfig,
        "CalibrationConfig": CalibrationConfig,
    }

    for node in tree.body:

        if not isinstance(node, ast.Assign):
            continue

        if len(node.targets) != 1:
            continue

        target = node.targets[0]

        if not isinstance(target, ast.Name):
            continue

        if target.id not in required:
            continue

        expression = ast.Expression(body=node.value)

        value = eval(
            compile(expression, str(path), "eval"),
            {"__builtins__": {}},
            namespace,
        )

        namespace[target.id] = value

    missing = required - namespace.keys()

    if missing:
        raise RuntimeError(
            f"Missing settings: {missing}"
        )

    return namespace


def read_frames(video, times):

    frames = {}

    cap = cv2.VideoCapture(str(video))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video}")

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


def original_adaptive(ref, cur, cfg, roi, area):

    result = estimate_layer(
        ref, cur, cfg, roi=roi
    )

    fallback_used = False
    recovered = False

    if (
        result.layer is None
        and result.reason == "small_region"
    ):

        fallback_used = True

        fallback_cfg = replace(
            cfg,
            min_area_px=area,
        )

        candidate = estimate_layer(
            ref,
            cur,
            fallback_cfg,
            roi=roi,
        )

        if (
            candidate.layer is not None
            and candidate.reason == "ok"
        ):

            result = candidate
            recovered = True

    return result, fallback_used, recovered


def evaluate(result, expected):

    if expected is None:

        if result.layer is None:
            return "NO_FALSE_LAYER"

        return "FALSE_POSITIVE"

    if result.layer is None:
        return "UNKNOWN"

    if result.layer == expected:
        return "CORRECT"

    return "WRONG"


details = []
summary = []

for session, script in SESSIONS:

    settings = load_settings(script)

    roi = settings["ROI"]

    samples = []

    for step, ref_t, times, layer in settings["STEPS"]:

        for i, cur_t in enumerate(times, start=1):

            samples.append(
                (
                    f"{step}_{i:02d}",
                    ref_t,
                    cur_t,
                    layer,
                )
            )

    samples.extend(settings["NEGATIVES"])

    times = {0.0}

    for _, ref_t, cur_t, _ in samples:

        times.add(ref_t)
        times.add(cur_t)

    frames = read_frames(
        ROOT / f"{session}_SIDE.mp4",
        times,
    )

    calibration = calibrate_layer(
        frames[0.0],
        base_config=settings["BASE_CFG"],
        calibration_config=settings["CAL_CFG"],
    )

    if not calibration.ok:
        raise RuntimeError(calibration.reason)

    base_cfg = replace(
        calibration.config,
        min_area_px=100,
        kernel_px=3,
        use_color_filter=True,
        fallback_min_area_px=None,
    )

    for area in [30, 20]:

        new_cfg = replace(
            base_cfg,
            fallback_min_area_px=area,
        )

        counts = Counter()

        old_times = []
        new_times = []

        for sample, ref_t, cur_t, expected in samples:

            ref = frames[ref_t]
            cur = frames[cur_t]

            start = perf_counter()

            old, used, recovered = original_adaptive(
                ref,
                cur,
                base_cfg,
                roi,
                area,
            )

            old_ms = (perf_counter() - start) * 1000

            start = perf_counter()

            new = estimate_layer(
                ref,
                cur,
                new_cfg,
                roi=roi,
            )

            new_ms = (perf_counter() - start) * 1000

            old_times.append(old_ms)
            new_times.append(new_ms)

            if old == new:
                comparison = "MATCH"
            else:
                comparison = "DIFFERENT"

            counts[comparison] += 1

            status = evaluate(new, expected)

            counts[status] += 1

            if used:
                counts["FALLBACK_USED"] += 1

            if recovered:
                counts["RECOVERED"] += 1

            details.append({
                "session": session,
                "fallback_area": area,
                "sample": sample,
                "ref_time": ref_t,
                "cur_time": cur_t,
                "expected_layer": expected,
                "old_layer": old.layer,
                "new_layer": new.layer,
                "old_height_mm": old.height_mm,
                "new_height_mm": new.height_mm,
                "old_bbox": old.bbox,
                "new_bbox": new.bbox,
                "old_reason": old.reason,
                "new_reason": new.reason,
                "fallback_used": used,
                "recovered": recovered,
                "comparison": comparison,
                "status": status,
                "old_ms": round(old_ms, 3),
                "new_ms": round(new_ms, 3),
            })

            if comparison == "DIFFERENT":

                print(
                    f"DIFFERENT: {session} "
                    f"area={area} sample={sample}"
                )

                print("  OLD:", old)
                print("  NEW:", new)

        row = {
            "session": session,
            "fallback_area": area,
            "samples": len(samples),
            "matched": counts["MATCH"],
            "different": counts["DIFFERENT"],
            "correct": counts["CORRECT"],
            "wrong": counts["WRONG"],
            "unknown": counts["UNKNOWN"],
            "false_positive": counts["FALSE_POSITIVE"],
            "no_false_layer": counts["NO_FALSE_LAYER"],
            "fallback_used": counts["FALLBACK_USED"],
            "recovered": counts["RECOVERED"],
            "old_mean_ms": round(
                float(np.mean(old_times)), 3
            ),
            "new_mean_ms": round(
                float(np.mean(new_times)), 3
            ),
        }

        summary.append(row)

        print("\n" + "=" * 65)

        print(
            f"{session} | fallback_area={area}"
        )

        print("=" * 65)

        for key, value in row.items():
            print(f"{key}: {value}")


def save_csv(path, rows):

    if not rows:
        raise RuntimeError("No results")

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
    OUTPUT / "reproduction_details.csv",
    details,
)

save_csv(
    OUTPUT / "reproduction_summary.csv",
    summary,
)

matched = sum(
    row["matched"] for row in summary
)

different = sum(
    row["different"] for row in summary
)

print("\n===== FINAL REPRODUCTION SUMMARY =====")

print("Total comparisons:", len(details))
print("Matched:", matched)
print("Different:", different)

print("Saved:", OUTPUT.resolve())

if different == 0:
    print("RESULT: PASS")
else:
    print("RESULT: FAILED")
    raise SystemExit(1)
