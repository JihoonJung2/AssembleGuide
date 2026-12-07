#!/usr/bin/env python3
"""Manually annotate hand-over-board intervals with video hotkeys.

Usage:
    python scripts/label_hand_intervals_fixed.py /path/to/D01_P1_02_TOP.mp4

Requires: opencv-python / opencv-contrib-python with GUI support.
Output: results/hand_gt/<video_stem>_hand_gt_manual.csv

This is *independent* manual ground truth: no detector predictions are used.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import cv2

HELP_LINES = [
    "SPACE  play/pause     I  hand in     O  hand out",
    "J/L  -/+ 1 frame     A/D  -/+ 0.5 second",
    "Z/C  -/+ 3 seconds   U  undo   S  save   Q  quit",
]


def write_csv(output: Path, intervals: list[tuple[int, int]], fps: float, video_name: str) -> None:
    """Write completed intervals atomically to prevent half-written labels."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(output.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "video",
                "step",
                "hand_in_frame",
                "hand_out_frame",
                "t_hand_in",
                "t_hand_out",
                "label_source",
            ],
        )
        writer.writeheader()
        for i, (start, end) in enumerate(intervals, start=1):
            writer.writerow(
                {
                    "video": video_name,
                    "step": i,
                    "hand_in_frame": start,
                    "hand_out_frame": end,
                    "t_hand_in": f"{start / fps:.3f}",
                    "t_hand_out": f"{end / fps:.3f}",
                    "label_source": "human_video_review",
                }
            )
    os.replace(temp, output)


def make_view(frame, idx, fps, nframes, intervals, open_in, playing, msg):
    h, w = frame.shape[:2]
    scale = min(1100 / w, 850 / h, 1.0)
    view = cv2.resize(frame, (round(w * scale), round(h * scale))) if scale < 1 else frame.copy()
    vh, vw = view.shape[:2]
    # Black banner; constant-size lettering regardless of video dimensions.
    banner = 176
    canvas = cv2.copyMakeBorder(view, banner, 0, 0, 0, cv2.BORDER_CONSTANT, value=(22, 22, 22))
    t = idx / fps
    total = (nframes - 1) / fps if nframes > 0 else 0
    state = "PLAY" if playing else "PAUSE"
    current = "Hand IN at %.3fs" % (open_in / fps) if open_in is not None else "No open interval"
    rows = [
        f"{state}    Frame {idx}    Time {t:.3f}s / {total:.3f}s    Intervals {len(intervals)}",
        current,
        *HELP_LINES,
        msg[:110],
    ]
    for i, line in enumerate(rows):
        clr = (120, 255, 120) if i == 1 and open_in is not None else (235, 235, 235)
        cv2.putText(
            canvas, line, (12, 24 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.51, clr, 1, cv2.LINE_AA
        )
    # Timeline at bottom, for a quick overview of completed intervals.
    if nframes > 1:
        y = banner + vh - 7
        cv2.line(canvas, (0, y), (vw - 1, y), (90, 90, 90), 4)
        for start, end in intervals:
            xs = max(0, min(vw - 1, round((start / (nframes - 1)) * (vw - 1))))
            xe = max(0, min(vw - 1, round((end / (nframes - 1)) * (vw - 1))))
            cv2.line(canvas, (xs, y), (xe, y), (40, 205, 40), 5)
        if open_in is not None:
            xs = max(0, min(vw - 1, round((open_in / (nframes - 1)) * (vw - 1))))
            xe = max(0, min(vw - 1, round((idx / (nframes - 1)) * (vw - 1))))
            cv2.line(canvas, (xs, y), (xe, y), (0, 210, 235), 5)
        xc = max(0, min(vw - 1, round((idx / (nframes - 1)) * (vw - 1))))
        cv2.circle(canvas, (xc, y), 5, (255, 255, 255), -1)
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(description="Keyboard hand-interval video annotation")
    parser.add_argument("video", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        help="Custom CSV path; default results/hand_gt/<video>_hand_gt_manual.csv",
    )
    args = parser.parse_args()
    video = args.video.expanduser().resolve()
    if not video.is_file():
        parser.error(f"영상 파일을 찾을 수 없습니다: {video}")
    output = args.output or Path("results/hand_gt") / f"{video.stem}_hand_gt_manual.csv"

    # Never silently overwrite previously annotated ground truth.
    if output.exists():
        print(f"이미 정답 CSV가 있습니다: {output}")
        print("덮어쓰지 않았습니다. 새 --output 경로를 지정해 주세요.")
        return 2

    print(f"[1/4] 영상 열기: {video}", flush=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열지 못했습니다: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or nframes <= 0:
        cap.release()
        raise RuntimeError("FPS 또는 총 프레임 수를 확인할 수 없습니다.")

    print(f"[2/4] 영상 정보: {nframes} frames, {fps:.3f} FPS", flush=True)
    print("[3/4] 첫 프레임 디코딩 중...", flush=True)
    ok, first_frame = cap.read()  # VideoCapture is already at frame 0; do NOT seek back to 0.
    if not ok or first_frame is None:
        cap.release()
        raise RuntimeError("첫 프레임 디코딩 실패")
    print(f"[3/4] 첫 프레임 디코딩 성공: {first_frame.shape}", flush=True)

    window = "Hand GT annotator - click window to use keys"
    try:
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    except cv2.error as e:
        cap.release()
        raise RuntimeError(
            "OpenCV 창을 만들 수 없습니다. GUI가 있는 OpenCV 패키지가 필요합니다."
        ) from e

    intervals: list[tuple[int, int]] = []
    open_in: int | None = None
    playing = False  # start paused so user's first keypress is predictable
    idx = 0
    force_seek = False  # frame 0 has already been read above
    frame = first_frame
    message = "Paused at first frame. Press SPACE to play."
    saved = False

    # Display the first image immediately; the original version sought to frame 0
    # before its first imshow, which may stall on some macOS video backends.
    print("[4/4] 라벨러 창 표시 중...", flush=True)
    cv2.imshow(window, make_view(frame, idx, fps, nframes, intervals, open_in, playing, message))
    cv2.waitKey(1)
    print("[4/4] 첫 장면 표시 요청 완료. 창을 클릭한 뒤 키를 사용하세요.", flush=True)

    try:
        while True:
            if force_seek:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok:
                    message = f"Frame {idx} could not be read. Paused."
                    playing = False
                    idx = max(0, idx - 1)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError(f"영상 프레임 읽기 실패: {idx}")
                force_seek = False
            elif playing:
                ok, next_frame = cap.read()
                if not ok:
                    playing = False
                    message = "End of video. Press S to save."
                else:
                    frame = next_frame
                    idx += 1
                    if idx >= nframes - 1:
                        playing = False
                        message = "End of video. Press S to save."

            view = make_view(frame, idx, fps, nframes, intervals, open_in, playing, message)
            cv2.imshow(window, view)
            # 1/fps wait when playing; small wait when paused.
            key = cv2.waitKeyEx(max(1, round(1000 / fps)) if playing else 50)
            if key < 0:
                try:
                    if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
                continue
            if key == 32:  # SPACE
                playing = not playing
                message = "Playing" if playing else "Paused"
            elif key in (ord("i"), ord("I")):
                playing = False
                if open_in is not None:
                    message = "Already inside an interval; mark hand OUT first."
                elif intervals and idx <= intervals[-1][1]:
                    message = "New interval must begin after the previous hand OUT."
                else:
                    open_in = idx
                    message = f"Hand IN: {idx/fps:.3f}s"
            elif key in (ord("o"), ord("O")):
                playing = False
                if open_in is None:
                    message = "Mark hand IN (I) before hand OUT (O)."
                elif idx <= open_in:
                    message = "Hand OUT must be later than HAND IN."
                else:
                    intervals.append((open_in, idx))
                    message = f"Interval {len(intervals)}: {open_in/fps:.3f} -> {idx/fps:.3f}s"
                    open_in = None
                    write_csv(output, intervals, fps, video.name)
                    saved = True
            elif key in (ord("u"), ord("U")):
                playing = False
                if open_in is not None:
                    open_in = None
                    message = "Cancelled unsaved HAND IN."
                elif intervals:
                    intervals.pop()
                    write_csv(output, intervals, fps, video.name)
                    saved = True
                    message = "Undid last interval; CSV updated."
                else:
                    message = "Nothing to undo."
            elif key in (ord("s"), ord("S")):
                write_csv(output, intervals, fps, video.name)
                saved = True
                message = f"Saved {len(intervals)} intervals to CSV."
            elif key in (ord("q"), ord("Q"), 27):
                if open_in is not None:
                    print("WARNING: One HAND IN was not closed; it was not saved.")
                if intervals or saved:
                    write_csv(output, intervals, fps, video.name)
                    saved = True
                print(f"Complete intervals: {len(intervals)}")
                if saved:
                    print(f"Saved to: {output.resolve()}")
                else:
                    print("No intervals to save.")
                return 0
            elif key in (
                ord("j"),
                ord("J"),
                ord(","),
                ord("a"),
                ord("A"),
                ord("z"),
                ord("Z"),
                ord("l"),
                ord("L"),
                ord("."),
                ord("d"),
                ord("D"),
                ord("c"),
                ord("C"),
            ):
                playing = False
                jumps = {
                    ord("j"): -1,
                    ord("J"): -1,
                    ord(","): -1,
                    ord("l"): 1,
                    ord("L"): 1,
                    ord("."): 1,
                    ord("a"): -max(1, round(fps * 0.5)),
                    ord("A"): -max(1, round(fps * 0.5)),
                    ord("d"): max(1, round(fps * 0.5)),
                    ord("D"): max(1, round(fps * 0.5)),
                    ord("z"): -max(1, round(fps * 3)),
                    ord("Z"): -max(1, round(fps * 3)),
                    ord("c"): max(1, round(fps * 3)),
                    ord("C"): max(1, round(fps * 3)),
                }
                idx = max(0, min(nframes - 1, idx + jumps[key]))
                force_seek = True
                message = f"Seek to {idx / fps:.3f}s"
    finally:
        # Closing window with the X button also saves completed intervals.
        if intervals and not saved:
            write_csv(output, intervals, fps, video.name)
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
