"""Benchmark standalone geometry and AR latency."""

import argparse
import csv
import platform
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from check_geometry import make_scene

from assembleguide.common.design import Placement
from assembleguide.geometry import (
    observe_geometry,
    render_guidance,
)

WARMUP = 5
REPEATS = 50


def summarize(values):
    values = np.asarray(values)

    return {
        "mean_ms": float(np.mean(values)),
        "median_ms": float(np.median(values)),
        "min_ms": float(np.min(values)),
        "max_ms": float(np.max(values)),
        "p95_ms": float(np.percentile(values, 95)),
    }


def benchmark(name, layer, same_color=False):
    scene = make_scene(
        layer,
        same_color=same_color,
    )

    placement = Placement(
        step=layer,
        block="R2x4",
        x=8,
        y=3,
        sx=4,
        sy=2,
        rot=0,
        layer=layer,
    )

    geometry_times = []
    ar_times = []
    total_times = []

    reasons = {}

    for i in range(WARMUP + REPEATS):
        start = perf_counter()

        result = observe_geometry(**scene)

        middle = perf_counter()

        render_guidance(
            scene["cur_top"],
            result,
            placement,
            total_steps=2,
            camera=scene["camera"],
        )

        end = perf_counter()

        if i < WARMUP:
            continue

        geometry_times.append((middle - start) * 1000)

        ar_times.append((end - middle) * 1000)

        total_times.append((end - start) * 1000)

        reasons[result.reason] = reasons.get(result.reason, 0) + 1

    print("\n" + "=" * 60)
    print("CASE:", name)
    print("=" * 60)
    print("Iterations:", REPEATS)
    print("Reasons:", reasons)

    rows = []

    measurements = [
        ("Geometry", geometry_times),
        ("AR", ar_times),
        ("Total", total_times),
    ]

    for stage, values in measurements:
        stats = summarize(values)

        print(f"\n[{stage}]")

        for key, value in stats.items():
            print(f"{key}: {value:.3f}")

        rows.append(
            {
                "case": name,
                "stage": stage,
                "iterations": REPEATS,
                **stats,
            }
        )

    if same_color:
        expected = "top_change_ambiguous"
    else:
        expected = "ok"

    if reasons.get(expected, 0) == REPEATS:
        print("\nSTATUS CHECK: PASS")
        passed = True
    else:
        print("\nSTATUS CHECK: FAIL")
        passed = False

    return rows, passed


def main():
    print("ASSEMBLEGUIDE GEOMETRY BENCHMARK")
    print("Platform:", platform.platform())
    print("Processor:", platform.processor())
    print("Python:", platform.python_version())
    print("OpenCV:", cv2.__version__)
    print("NumPy:", np.__version__)
    print("OpenCV threads:", cv2.getNumThreads())
    print("Input: Synthetic scenes")
    print("Warm-up:", WARMUP)
    print("Repeats:", REPEATS)

    all_rows = []
    all_passed = True

    cases = [
        ("layer1", 1, False),
        ("layer2", 2, False),
        ("same_color", 2, True),
    ]

    for name, layer, same_color in cases:
        rows, passed = benchmark(name, layer, same_color)

        all_rows.extend(rows)

        if not passed:
            all_passed = False

    output = Path("results/benchmark/geometry_latency.csv")

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "case",
                "stage",
                "iterations",
                "mean_ms",
                "median_ms",
                "min_ms",
                "max_ms",
                "p95_ms",
            ],
        )

        writer.writeheader()
        writer.writerows(all_rows)

    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)

    for row in all_rows:
        if row["stage"] == "Total":
            print(
                f'{row["case"]}: ' f'Mean={row["mean_ms"]:.3f} ms, ' f'P95={row["p95_ms"]:.3f} ms'
            )

    print("\nSaved:", output)

    if all_passed:
        print("ALL STATUS CHECKS PASSED")
        return 0

    print("STATUS CHECK FAILED")
    return 1


if __name__ == "__main__":
    # 옵션 없음: --help 는 설명만 보여주고 끝냄 (실수로 실행돼 결과 파일을 쓰지 않게)
    argparse.ArgumentParser(description=__doc__).parse_args()
    raise SystemExit(main())
