"""Replay paired D2 input through B's MediaPipe settings and causal hand gate.
No future frames used by gate; file adapter may look ahead for nearest pairing.
No block change check, no Verify verdict, no accepted reference/step update.
"""

import argparse
import csv
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from check_video_source import tile
from realtime_hand import HandGate
from video_source import PairedFileSource, PairedWebcamSource


class HandDetector:
    def __init__(self, stack, model):
        import mediapipe as mp

        self.mp = mp
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.35,
            min_hand_presence_confidence=0.35,
            min_tracking_confidence=0.35,
        )
        self.normal = stack.enter_context(
            mp.tasks.vision.HandLandmarker.create_from_options(options)
        )
        self.rotated = stack.enter_context(
            mp.tasks.vision.HandLandmarker.create_from_options(options)
        )
        self.last_ms = -1

    def detect(self, frame):
        # Separate trackers for each view and orientation. Preserve native frame.
        ms = max(int(frame.time_s * 1000), self.last_ms + 1)
        self.last_ms = ms

        def run(detector, bgr):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return detector.detect_for_video(
                self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ms
            ).hand_landmarks

        normal = run(self.normal, frame.image)
        if normal:
            return len(normal), False
        rotated = run(self.rotated, cv2.rotate(frame.image, cv2.ROTATE_90_CLOCKWISE))
        return len(rotated), bool(rotated)


class Motion:
    def __init__(self, roi, native_wh):
        self.roi, self.native_wh = roi, native_wh
        self.previous = None

    def update(self, image):
        h, w = image.shape[:2]
        nw, nh = self.native_wh
        x1, y1, x2, y2 = self.roi
        x1, x2 = round(x1 * w / nw), round(x2 * w / nw)
        y1, y2 = round(y1 * h / nh), round(y2 * h / nh)
        crop = image[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
        if not crop.size:
            raise ValueError("Empty motion ROI")
        gray = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        last, self.previous = self.previous, gray
        if last is None or last.shape != gray.shape:
            return None
        diff = cv2.absdiff(last, gray)
        mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)[1]
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return float(cv2.countNonZero(mask) / mask.size)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["file", "webcam"], default="file")
    p.add_argument("--top", default=os.getenv("TOP"))
    p.add_argument("--side", default=os.getenv("SIDE"))
    p.add_argument("--top-index", type=int, default=0)
    p.add_argument("--side-index", type=int, default=1)
    p.add_argument("--side-offset", type=float, default=0.0)
    p.add_argument("--max-skew-ms", type=float, default=40.0)
    p.add_argument(
        "--model", type=Path, default=Path.home() / ".cache/assembleguide/hand_landmarker.task"
    )
    p.add_argument("--output", type=Path, default=Path("runs/realtime/hand_check"))
    p.add_argument("--top-roi", type=int, nargs=4, default=(324, 216, 726, 1015))
    p.add_argument("--side-roi", type=int, nargs=4, default=(950, 310, 1710, 580))
    p.add_argument("--motion-threshold", type=float, default=0.006)
    p.add_argument("--quiet-s", type=float, default=0.41)
    p.add_argument("--max-gap-s", type=float, default=0.15)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--max-pairs", type=int, default=0)
    a = p.parse_args()
    if not a.model.is_file():
        p.error(f"Model missing: {a.model}")
    if not 0 < a.motion_threshold <= 1 or a.max_pairs < 0:
        p.error("Invalid threshold or pair limit")
    for roi, wh in [(a.top_roi, (1080, 1920)), (a.side_roi, (1920, 1080))]:
        x1, y1, x2, y2 = roi
        if not (0 <= x1 < x2 <= wh[0] and 0 <= y1 < y2 <= wh[1]):
            p.error("Invalid ROI")
    gate = HandGate(a.quiet_s, 5, a.max_gap_s)
    if a.mode == "file" and not (a.top and a.side):
        p.error("Set TOP and SIDE or provide paths")
    if a.mode == "webcam" and a.side_offset != 0:
        p.error("Webcam offset must be zero")
    if a.mode == "webcam":
        print("WARNING: webcam ROI/capture settings and hardware sync are unvalidated.", flush=True)
    a.output.mkdir(parents=True, exist_ok=False)
    requests = []
    n = 0
    top_hands = side_hands = any_hands = 0
    gaps = 0
    stop = "eof" if a.mode == "file" else "stopped"
    start = time.perf_counter()
    mt = Motion(a.top_roi, (1080, 1920))
    ms = Motion(a.side_roi, (1920, 1080))
    previous_t = None
    try:
        with ExitStack() as stack:
            source = stack.enter_context(
                PairedFileSource(a.top, a.side, a.side_offset, a.max_skew_ms)
                if a.mode == "file"
                else PairedWebcamSource(a.top_index, a.side_index, a.max_skew_ms)
            )
            top_detector = HandDetector(stack, a.model)
            side_detector = HandDetector(stack, a.model)
            f = stack.enter_context(
                (a.output / "hand_states.csv").open("w", newline="", encoding="utf-8")
            )
            writer = csv.writer(f)
            writer.writerow(
                [
                    "top_index",
                    "side_index",
                    "time_s",
                    "side_time_s",
                    "skew_ms",
                    "top_hand_count",
                    "side_hand_count",
                    "top_rotated",
                    "side_rotated",
                    "top_motion_ratio",
                    "side_motion_ratio",
                    "state",
                    "request",
                    "quiet_s",
                    "reason",
                ]
            )
            print("HAND DETECTORS READY", flush=True)
            for pair in source:
                th, tr = top_detector.detect(pair.top)
                sh, sr = side_detector.detect(pair.side)
                tm, sm = mt.update(pair.top.image), ms.update(pair.side.image)
                hand = bool(th or sh)
                motion = tm is None or sm is None or max(tm, sm) >= a.motion_threshold
                if previous_t is not None and pair.time_s - previous_t > a.max_gap_s:
                    gaps += 1
                previous_t = pair.time_s
                r = gate.update(pair.time_s, hand, motion)
                n += 1
                top_hands += bool(th)
                side_hands += bool(sh)
                any_hands += hand
                writer.writerow(
                    [
                        pair.top.index,
                        pair.side.index,
                        pair.time_s,
                        pair.side.time_s,
                        pair.skew_ms,
                        th,
                        sh,
                        int(tr),
                        int(sr),
                        tm,
                        sm,
                        r.state,
                        int(r.request),
                        r.quiet_s,
                        r.reason,
                    ]
                )
                if r.request:
                    requests.append(
                        [
                            len(requests) + 1,
                            pair.top.index,
                            pair.side.index,
                            pair.time_s,
                            pair.side.time_s,
                            r.quiet_s,
                            "pending",
                        ]
                    )
                    print(f"REQUEST {len(requests)} at {pair.time_s:.3f}s (pending)", flush=True)
                if n % 100 == 0:
                    print(f"PAIR {n}: {r.state} TOP={th} SIDE={sh}", flush=True)
                if a.preview:
                    view = np.hstack(
                        [
                            tile(pair.top.image, f"TOP {pair.time_s:.2f}s | hand {th}"),
                            tile(pair.side.image, f"SIDE {pair.side.time_s:.2f}s | hand {sh}"),
                        ]
                    )
                    cv2.putText(
                        view,
                        f"{r.state} | requests {len(requests)} | PENDING ONLY",
                        (10, view.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 255),
                        2,
                    )
                    cv2.imshow("AssembleGuide hand gate - q to quit", view)
                    if cv2.waitKey(1) & 255 == ord("q"):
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
    with (a.output / "judge_requests.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["request_id", "top_index", "side_index", "time_s", "side_time_s", "quiet_s", "verdict"]
        )
        w.writerows(requests)
    elapsed = time.perf_counter() - start
    summary = dict(
        mode=a.mode,
        stop_reason=stop,
        processed_pairs=n,
        top_hand_frames=top_hands,
        side_hand_frames=side_hands,
        any_hand_frames=any_hands,
        judge_requests=len(requests),
        request_times_s=[r[3] for r in requests],
        frame_gap_resets=gaps,
        side_offset_s=a.side_offset,
        quiet_s=a.quiet_s,
        quiet_frames=5,
        max_gap_s=a.max_gap_s,
        motion_threshold=a.motion_threshold,
        elapsed_wall_s=elapsed,
        physical_sync_verified=False,
        assembly_verdict="not_run",
        algorithm="causal_integration_gate_not_v4.1",
        limitations=[
            "no block change or placement validation",
            "no accepted-step reference updates",
            "file timestamps and D01 offset approximate",
            "webcam timing and ROI not validated",
        ],
    )
    (a.output / "hand_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("SAVED:", a.output.resolve())
    if not n:
        raise SystemExit("No paired frames processed")


if __name__ == "__main__":
    main()
