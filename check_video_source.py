"""Check paired video input without running AI models or the server."""

import argparse
import csv
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from assembleguide.common.video_source import PairedFileSource, PairedWebcamSource


def tile(image, label, width=560, height=420):
    h, w = image.shape[:2]
    scale = min(width / w, (height - 35) / h)
    resized = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))))
    out = np.zeros((height, width, 3), dtype=np.uint8)
    rh, rw = resized.shape[:2]
    x, y = (width - rw) // 2, 35 + (height - 35 - rh) // 2
    out[y : y + rh, x : x + rw] = resized
    cv2.putText(out, label, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("file", "webcam"), default="file")
    p.add_argument("--top", default=os.getenv("TOP"))
    p.add_argument("--side", default=os.getenv("SIDE"))
    p.add_argument("--top-index", type=int, default=0)
    p.add_argument("--side-index", type=int, default=1)
    p.add_argument("--side-offset", type=float, default=0.0)
    p.add_argument("--max-skew-ms", type=float, default=40.0)
    p.add_argument("--output", type=Path, default=Path("runs/realtime/video_source_check"))
    p.add_argument("--preview", action="store_true")
    p.add_argument(
        "--realtime", action="store_true", help="Pace file preview using nominal file timestamps"
    )
    p.add_argument("--max-pairs", type=int, default=0, help="0 = until EOF or q/Ctrl+C")
    a = p.parse_args()
    if a.max_pairs < 0:
        p.error("--max-pairs must be nonnegative")
    if a.mode == "file":
        if not a.top or not a.side:
            p.error("Supply --top and --side, or set TOP and SIDE")
        source = PairedFileSource(a.top, a.side, a.side_offset, a.max_skew_ms)
    else:
        if a.side_offset != 0 or a.realtime:
            p.error("Webcam mode uses host timestamps, not file offset or file pacing")
        source = PairedWebcamSource(a.top_index, a.side_index, a.max_skew_ms)
    errors = []
    dimensions = None
    stop = "eof" if a.mode == "file" else "stopped"
    start_wall = time.monotonic()
    first_t = None
    try:
        with source:
            a.output.mkdir(parents=True, exist_ok=True)
            with (a.output / "pairs.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "top_index",
                        "side_index",
                        "top_time_s",
                        "side_time_s",
                        "side_aligned_time_s",
                        "skew_ms",
                    ]
                )
                for pair in source:
                    if first_t is None:
                        first_t = pair.time_s
                        start_wall = time.monotonic()
                        dimensions = {
                            "top_wh": list(pair.top.image.shape[1::-1]),
                            "side_wh": list(pair.side.image.shape[1::-1]),
                        }
                        print("FRAME SIZE:", dimensions, flush=True)
                    if a.realtime:
                        delay = pair.time_s - first_t - (time.monotonic() - start_wall)
                        if delay > 0:
                            time.sleep(delay)
                    writer.writerow(
                        [
                            pair.top.index,
                            pair.side.index,
                            f"{pair.top.time_s:.6f}",
                            f"{pair.side.time_s:.6f}",
                            f"{pair.side.time_s-pair.side_offset_s:.6f}",
                            f"{pair.skew_ms:.6f}",
                        ]
                    )
                    errors.append(abs(pair.skew_ms))
                    n = len(errors)
                    if n == 1 or n % 100 == 0:
                        print(
                            f"PAIR {n}: TOP {pair.top.time_s:.3f}s | SIDE {pair.side.time_s:.3f}s | residual {pair.skew_ms:+.2f} ms",
                            flush=True,
                        )
                    if a.preview:
                        view = np.hstack(
                            [
                                tile(pair.top.image, f"TOP {pair.top.time_s:.3f}s"),
                                tile(
                                    pair.side.image,
                                    f"SIDE {pair.side.time_s:.3f}s | residual {pair.skew_ms:+.1f}ms",
                                ),
                            ]
                        )
                        cv2.imshow("AssembleGuide input check - q to quit", view)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            stop = "user_quit"
                            break
                    if a.max_pairs and n >= a.max_pairs:
                        stop = "max_pairs"
                        break
    except KeyboardInterrupt:
        stop = "user_interrupt"
    finally:
        if a.preview:
            cv2.destroyAllWindows()
    summary = {
        "mode": a.mode,
        "stop_reason": stop,
        "side_offset_s": a.side_offset,
        "max_skew_ms": a.max_skew_ms,
        "frame_size": dimensions,
        **asdict(source.stats),
        "mean_abs_skew_ms": float(np.mean(errors)) if errors else None,
        "max_abs_skew_ms": max(errors) if errors else None,
        "timestamp_basis": (
            "nominal_frame_index_over_fps" if a.mode == "file" else "host_monotonic_after_grab"
        ),
        "physical_sync_verified": False,
        "assembly_verdict": "not_run",
    }
    if a.mode == "file":
        summary.update(top_fps=source.top.fps, side_fps=source.side.fps)
    (a.output / "video_source_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print("SAVED:", a.output.resolve())
    if not errors:
        raise SystemExit("No accepted pairs; check offset, input and tolerance")


if __name__ == "__main__":
    main()
