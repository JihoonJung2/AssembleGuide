from pathlib import Path
from dataclasses import replace
from collections import defaultdict
from time import perf_counter
import csv

from check_d2_layer import (
    BASE_CFG,
    ROI,
    read_frames,
    evaluate,
)

from assembleguide.layer.estimate import estimate_layer


VIDEO_DIR = Path(r"C:\AssembleGuide_data\d2_side")

GT_CSV = Path(
    r"C:\AssembleGuide_data\labels\d2_layer_gt_draft.csv"
)

CAL_CSV = Path(
    "results/d2_calibration/auto_calibration/layer_calibration.csv"
)

OUTPUT_DIR = Path(
    "results/d2_calibration/full_comparison"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(path):
    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as f:
        return list(csv.DictReader(f))


def save_csv(path, rows):
    if not rows:
        return

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


gt_rows = load_csv(GT_CSV)

calibration = {
    r["session_id"]: r
    for r in load_csv(CAL_CSV)
}

sessions = defaultdict(list)

excluded = []

for row in gt_rows:

    if row["valid"] == "1":
        sessions[row["session_id"]].append(row)
    else:
        excluded.append(row)


details = []
failed = []


for session_id, rows in sorted(sessions.items()):

    print()
    print("=" * 60)
    print("SESSION:", session_id)
    print("=" * 60)

    video = VIDEO_DIR / f"{session_id}_SIDE.mp4"

    if not video.exists():
        failed.append({
            "session_id": session_id,
            "reason": "video_missing",
        })
        continue

    if session_id not in calibration:
        failed.append({
            "session_id": session_id,
            "reason": "calibration_missing",
        })
        continue

    cal = calibration[session_id]

    slope = float(cal["base_y_slope"])
    base_x = float(cal["base_x"])
    base_y = float(cal["base_y"])
    scale = float(cal["px_per_mm"])

    baseline = BASE_CFG

    color = replace(
        BASE_CFG,
        use_color_filter=True,
    )

    position = replace(
        BASE_CFG,
        base_x=base_x,
        base_y_slope=slope,
    )

    combined = replace(
        position,
        use_color_filter=True,
    )

    auto_calibration = replace(
        combined,
        base_y=base_y,
        px_per_mm=scale,
    )

    methods = {
        "baseline": baseline,
        "color": color,
        "position": position,
        "combined": combined,
        "auto_calibration": auto_calibration,
    }

    times = sorted({
        float(row[key])
        for row in rows
        for key in ("ref_time", "cur_time")
    })

    try:
        frames = read_frames(video, times)
        frame_map = dict(zip(times, frames))

    except Exception as e:
        failed.append({
            "session_id": session_id,
            "reason": str(e),
        })
        continue

    for row in rows:

        ref_time = float(row["ref_time"])
        cur_time = float(row["cur_time"])
        expected = int(row["expected_layer"])

        ref = frame_map[ref_time]
        cur = frame_map[cur_time]

        print(
            f'Step {row["step"]} | '
            f'{ref_time:.1f}s -> {cur_time:.1f}s | '
            f'GT={expected}'
        )

        for method, cfg in methods.items():

            start = perf_counter()

            result = estimate_layer(
                ref,
                cur,
                cfg,
                roi=ROI,
            )

            elapsed_ms = (
                perf_counter() - start
            ) * 1000

            status = evaluate(
                result,
                expected,
            ).upper()

            if result.height_mm is None:
                height = ""
                nominal_error = ""
            else:
                height = round(
                    result.height_mm,
                    3,
                )

                nominal_error = round(
                    abs(
                        result.height_mm
                        - expected * cfg.block_height_mm
                    ),
                    3,
                )

            details.append({
                "session_id": session_id,
                "split": row["split"],
                "evaluation_split": row["evaluation_split"],
                "step": row["step"],
                "ref_time": ref_time,
                "cur_time": cur_time,
                "method": method,
                "expected_layer": expected,
                "design_layer": row["design_layer"],
                "predicted_layer": result.layer,
                "height_mm": height,
                "nominal_error_mm": nominal_error,
                "status": status,
                "reason": result.reason,
                "latency_ms": round(elapsed_ms, 3),
                "base_y": cfg.base_y,
                "base_y_slope": cfg.base_y_slope,
                "px_per_mm": cfg.px_per_mm,
                "note": row["note"],
            })

            print(
                f"  {method:17s} "
                f"pred={str(result.layer):4s} "
                f"{status}"
            )


def summarize(rows, group, layer, method):

    total = len(rows)

    correct = sum(
        r["status"] == "CORRECT"
        for r in rows
    )

    wrong = sum(
        r["status"] == "WRONG"
        for r in rows
    )

    unknown = sum(
        r["status"] == "UNKNOWN"
        for r in rows
    )

    errors = [
        r["nominal_error_mm"]
        for r in rows
        if r["nominal_error_mm"] != ""
    ]

    if errors:
        mae = round(
            sum(errors) / len(errors),
            3,
        )
    else:
        mae = ""

    return {
        "group": group,
        "layer": layer,
        "method": method,
        "total": total,
        "correct": correct,
        "wrong": wrong,
        "unknown": unknown,
        "accuracy_pct": round(
            100 * correct / total,
            2,
        ),
        "unknown_pct": round(
            100 * unknown / total,
            2,
        ),
        "nominal_mae_mm": mae,
        "mean_latency_ms": round(
            sum(r["latency_ms"] for r in rows)
            / total,
            3,
        ),
    }


summary = []

method_names = [
    "baseline",
    "color",
    "position",
    "combined",
    "auto_calibration",
]

groups = [
    "ALL",
    "development",
    "holdout_candidate",
]

for group in groups:

    for layer in ("ALL", 1, 2):

        for method in method_names:

            selected = []

            for row in details:

                if row["method"] != method:
                    continue

                if group != "ALL":
                    if row["evaluation_split"] != group:
                        continue

                if layer != "ALL":
                    if row["expected_layer"] != layer:
                        continue

                selected.append(row)

            if selected:
                summary.append(
                    summarize(
                        selected,
                        group,
                        layer,
                        method,
                    )
                )


save_csv(
    OUTPUT_DIR / "comparison_details.csv",
    details,
)

save_csv(
    OUTPUT_DIR / "comparison_summary.csv",
    summary,
)

save_csv(
    OUTPUT_DIR / "excluded_gt.csv",
    excluded,
)

save_csv(
    OUTPUT_DIR / "failed_sessions.csv",
    failed,
)


print()
print("===== FULL COMPARISON RESULT =====")

print("GT records:", len(gt_rows))
print("Excluded:", len(excluded))
print("Evaluation records:", len(details))
print("Failed sessions:", len(failed))

for row in summary:

    if row["layer"] != "ALL":
        continue

    print(
        f'{row["group"]:18s} '
        f'{row["method"]:17s} '
        f'{row["correct"]}/{row["total"]} '
        f'accuracy={row["accuracy_pct"]:.2f}% '
        f'wrong={row["wrong"]} '
        f'unknown={row["unknown"]}'
    )

print()
print("Output:", OUTPUT_DIR)
