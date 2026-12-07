"""AssembleGuide B: CSV-only MediaPipe hand detection.

Uses the same HandLandmarker parameters and rotated fallback as the existing
hand_detection_demo.py workflow. This script writes only the per-frame CSV
(no annotated video), so it avoids extra disk usage. It can run directly
from Downloads when a Desktop/iCloud script is temporarily unavailable.

Usage:
    python -u ~/Downloads/hand_detection_csv_only.py \
      ~/Downloads/AssembleGuide_D2/d2_top/D01_P3_01_TOP.mp4
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import mediapipe as mp


def main() -> int:
    parser = argparse.ArgumentParser(description="MediaPipe 손 검출: CSV만 저장")
    parser.add_argument("video", type=Path, help="상단 촬영 원본 영상")
    parser.add_argument("--output-dir", type=Path, default=Path("results/hand_demo"))
    args = parser.parse_args()

    video_path = args.video.expanduser()
    model_path = Path.home() / ".cache/assembleguide/hand_landmarker.task"
    if not video_path.is_file():
        raise FileNotFoundError(f"원본 영상이 없습니다: {video_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"MediaPipe 모델이 없습니다: {model_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = args.output_dir / f"{video_path.stem}_hand_v2.csv"
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {video_path}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        capture.release()
        raise RuntimeError("영상 FPS 정보를 읽을 수 없습니다")

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )

    fieldnames = ["frame", "timestamp_ms", "hand_detected", "hand_count", "rotated_fallback"]
    frame_idx = 0
    hand_frames = 0
    fallback_frames = 0

    def detect(detector, frame, timestamp_ms):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        return detector.detect_for_video(image, timestamp_ms).hand_landmarks

    try:
        with (
            mp.tasks.vision.HandLandmarker.create_from_options(options) as normal_detector,
            mp.tasks.vision.HandLandmarker.create_from_options(options) as rotated_detector,
            output_csv.open("w", newline="", encoding="utf-8") as output_file,
        ):
            writer = csv.DictWriter(output_file, fieldnames=fieldnames)
            writer.writeheader()
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                timestamp_ms = int(frame_idx * 1000 / fps)
                landmarks = detect(normal_detector, frame, timestamp_ms)
                used_rotation = False
                if not landmarks:
                    rotated = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                    landmarks = detect(rotated_detector, rotated, timestamp_ms)
                    used_rotation = bool(landmarks)
                hand_detected = bool(landmarks)
                hand_frames += int(hand_detected)
                fallback_frames += int(used_rotation)
                writer.writerow(
                    {
                        "frame": frame_idx,
                        "timestamp_ms": timestamp_ms,
                        "hand_detected": int(hand_detected),
                        "hand_count": len(landmarks),
                        "rotated_fallback": int(used_rotation),
                    }
                )
                frame_idx += 1
                if frame_idx % 100 == 0:
                    print(f"진행: {frame_idx} 프레임 처리", flush=True)
    finally:
        capture.release()

    print(f"전체 처리 프레임: {frame_idx} (약 {frame_idx / fps:.1f}초)")
    print(f"손 검출 프레임: {hand_frames}/{frame_idx}")
    print(f"그중 회전 입력으로 검출: {fallback_frames}")
    print(f"검출 기록: {output_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
