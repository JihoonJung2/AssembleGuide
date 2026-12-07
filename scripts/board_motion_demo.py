
from pathlib import Path
import csv
import sys

import cv2
import numpy as np

# 1. 입력 영상
if len(sys.argv) != 2:
    raise SystemExit(
        "사용법: python scripts/board_motion_demo.py 영상경로"
    )

video_path = Path(sys.argv[1]).expanduser()

if not video_path.is_file():
    raise FileNotFoundError(video_path)

# 2. 결과 저장 폴더
output_dir = Path("results/hand_demo")
output_dir.mkdir(parents=True, exist_ok=True)

output_video = output_dir / f"{video_path.stem}_motion.mp4"
output_csv = output_dir / f"{video_path.stem}_motion.csv"
output_preview = output_dir / f"{video_path.stem}_roi_preview.jpg"

# 3.  D2 상단 영상의 조립판 영역
# BOARD_ROI = (324, 216, 726, 1015)
#임시변경
BOARD_ROI = (324, 216, 726, 1015)  # D01
# BOARD_ROI = (347, 206, 746, 1009)  # D02

# 움직임 판정 초기값
PIXEL_DIFF_THRESHOLD = 25
MOTION_RATIO_THRESHOLD = 0.006

# 4. 영상 열기
cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("영상을 열 수 없습니다.")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0 or width <= 0 or height <= 0:
    cap.release()
    raise RuntimeError("영상 정보를 읽을 수 없습니다.")

# 입력 해상도에 맞게 ROI 좌표 조정
x1 = round(BOARD_ROI[0] * width / 1080)
y1 = round(BOARD_ROI[1] * height / 1920)
x2 = round(BOARD_ROI[2] * width / 1080)
y2 = round(BOARD_ROI[3] * height / 1920)

writer = cv2.VideoWriter(
    str(output_video),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height),
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("출력 영상을 생성할 수 없습니다.")

# 5. 움직임 감지
previous_gray = None
frame_idx = 0
motion_frames = 0
records = []

kernel = np.ones((3, 3), dtype=np.uint8)

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # 조립판 영역만 추출
        board = frame[y1:y2, x1:x2]

        gray = cv2.cvtColor(
            board, cv2.COLOR_BGR2GRAY
        )

        # 작은 노이즈 제거
        gray = cv2.GaussianBlur(
            gray, (5, 5), 0
        )

        motion_ratio = 0.0

        if previous_gray is not None:
            # 이전 프레임과 현재 프레임 비교
            difference = cv2.absdiff(
                previous_gray, gray
            )

            _, motion_mask = cv2.threshold(
                difference,
                PIXEL_DIFF_THRESHOLD,
                255,
                cv2.THRESH_BINARY,
            )

            # 작은 점 형태의 노이즈 제거
            motion_mask = cv2.morphologyEx(
                motion_mask,
                cv2.MORPH_OPEN,
                kernel,
            )

            changed_pixels = cv2.countNonZero(
                motion_mask
            )

            motion_ratio = (
                changed_pixels / motion_mask.size
            )

        previous_gray = gray

        # 움직임 상태 판단
        motion_active = (
            motion_ratio >= MOTION_RATIO_THRESHOLD
        )

        if motion_active:
            motion_frames += 1

        # 조립판 위치 표시
        color = (
            (0, 0, 255)
            if motion_active
            else (0, 200, 0)
        )

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            5,
        )

        status = (
            "MOTION" if motion_active else "STILL"
        )

        # 상태 및 움직임 비율 표시
        cv2.rectangle(
            frame,
            (10, 10),
            (500, 115),
            (255, 255, 255),
            -1,
        )

        cv2.putText(
            frame,
            status,
            (25, 53),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            color,
            3,
        )

        cv2.putText(
            frame,
            f"Motion: {motion_ratio * 100:.2f}%",
            (25, 94),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            2,
        )

        # 첫 프레임에 ROI 표시된 이미지 저장
        if frame_idx == 0:
            cv2.imwrite(
                str(output_preview),
                frame,
            )

        # 프레임별 움직임 기록
        records.append({
            "frame": frame_idx,
            "timestamp_ms": round(
                frame_idx * 1000 / fps
            ),
            "motion_ratio": round(
                motion_ratio, 6
            ),
            "motion_active": int(
                motion_active
            ),
        })

        writer.write(frame)
        frame_idx += 1

finally:
    cap.release()
    writer.release()

# 6. CSV 저장
with output_csv.open(
    "w", newline="", encoding="utf-8"
) as f:
    csv_writer = csv.DictWriter(
        f,
        fieldnames=[
            "frame",
            "timestamp_ms",
            "motion_ratio",
            "motion_active",
        ],
    )

    csv_writer.writeheader()
    csv_writer.writerows(records)

# 7. 결과 출력
print(f"전체 프레임: {frame_idx}")
print(f"움직임 감지 프레임: {motion_frames}")
print(f"조립판 ROI: {(x1, y1, x2, y2)}")
print(f"ROI 미리보기: {output_preview}")
print(f"결과 영상: {output_video}")
print(f"결과 CSV: {output_csv}")