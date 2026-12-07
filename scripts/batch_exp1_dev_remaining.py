#!/usr/bin/env python3
"""AssembleGuide B / 개발용 D2 TOP 8세션 일괄 전처리 (CSV-only).

기존에 개발에 사용한 4세션과, Validation/Test로 잠정 지정한 세션은 건드리지 않는다.
D01/D02 공통 설정: hold=700ms / stable=10 / deferred_quiet=300ms /
min_change=0.010. 카메라별 ROI는 이전 개발용 영상에서 사용한 고정 후보값이다.

주의: VERIFY_REQUEST는 검증 요청 후보이며, 조립 정오 판정/GT 평가가 아니다.
이 파일은 삭제/덮어쓰기를 하지 않고 기존 결과를 재사용한다.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

SESSIONS = (
    "D01_P2_01",
    "D01_P2_02",
    "D01_P3_02",
    "D02_P1_02",
    "D02_P2_01",
    "D02_P2_02",
    "D02_P3_01",
    "D02_P3_02",
)
ROIS = {
    "D01": (324, 216, 726, 1015),
    "D02": (347, 206, 746, 1009),
}
MOTION_PIXEL_THRESHOLD = 25
MOTION_RATIO_THRESHOLD = 0.006


def count_csv(path: Path, required: tuple[str, ...]) -> int:
    if not path.is_file():
        return 0
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not set(required).issubset(set(reader.fieldnames or [])):
            raise ValueError(f"기존 CSV의 헤더가 맞지 않습니다: {path}")
        n = 0
        for row in reader:
            if int(row["frame"]) != n:
                raise ValueError(f"프레임 순서가 잘못된 CSV: {path} / {n}")
            n += 1
    if n == 0:
        raise ValueError(f"비어 있는 CSV: {path}")
    return n


def num_requests(path: Path) -> int:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return sum(1 for _ in csv.DictReader(f))


def motion_csv(
    video: Path, roi_base: tuple[int, int, int, int], out_csv: Path, preview: Path
) -> int:
    """기존 board_motion_demo의 ROI grayscale absdiff + blur + open 방식.
    MP4 출력은 생략한다. 임계값은 기존과 동일(25, 0.006).
    """
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열지 못했습니다: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if fps <= 0 or w <= 0 or h <= 0:
        cap.release()
        raise RuntimeError(f"잘못된 영상 정보: {video}")
    x1, y1, x2, y2 = (
        round(roi_base[0] * w / 1080),
        round(roi_base[1] * h / 1920),
        round(roi_base[2] * w / 1080),
        round(roi_base[3] * h / 1920),
    )
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        cap.release()
        raise ValueError(f"잘못된 ROI: {(x1,y1,x2,y2)}; {w}x{h}")
    kernel = np.ones((3, 3), np.uint8)
    prev = None
    idx = 0
    active_frames = 0
    # CSV는 임시 파일에 기록한 뒤 성공했을 때만 원래 이름으로 옮긴다.
    fd, temp_str = tempfile.mkstemp(prefix=".motion_", suffix=".csv", dir=str(out_csv.parent))
    os.close(fd)
    temp = Path(temp_str)
    try:
        with temp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=["frame", "timestamp_ms", "motion_ratio", "motion_active"]
            )
            writer.writeheader()
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx == 0 and not preview.exists():
                    marked = frame.copy()
                    cv2.rectangle(marked, (x1, y1), (x2, y2), (0, 255, 255), 3)
                    cv2.putText(
                        marked,
                        "PROVISIONAL ROI - VERIFY",
                        (max(5, x1), max(32, y1 - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (0, 255, 255),
                        2,
                    )
                    cv2.imwrite(str(preview), marked, [cv2.IMWRITE_JPEG_QUALITY, 75])
                gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                gray = cv2.GaussianBlur(gray, (5, 5), 0)
                ratio = 0.0
                if prev is not None:
                    diff = cv2.absdiff(prev, gray)
                    _, mask = cv2.threshold(diff, MOTION_PIXEL_THRESHOLD, 255, cv2.THRESH_BINARY)
                    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                    ratio = float(np.count_nonzero(mask)) / float(mask.size)
                is_active = int(ratio >= MOTION_RATIO_THRESHOLD)
                active_frames += is_active
                writer.writerow(
                    {
                        "frame": idx,
                        "timestamp_ms": round(idx * 1000 / fps),
                        "motion_ratio": round(ratio, 6),
                        "motion_active": is_active,
                    }
                )
                prev = gray
                idx += 1
                if idx % 300 == 0:
                    print(f"    움직임: {idx}프레임 처리", flush=True)
        if idx == 0:
            raise ValueError(f"프레임을 읽지 못했습니다: {video}")
        if out_csv.exists():
            raise FileExistsError(f"기존 움직임 CSV가 생겨 복사하지 않았습니다: {out_csv}")
        os.replace(temp, out_csv)
        print(f"    움직임 완료: {idx}프레임, 감지 {active_frames}프레임", flush=True)
    finally:
        cap.release()
        if temp.exists():
            temp.unlink()
    return idx


def invoke(cmd: list[str]) -> None:
    print("    실행:", Path(cmd[1]).name if len(cmd) > 1 else cmd[0], flush=True)
    subprocess.run(cmd, check=True)


def main() -> int:
    p = argparse.ArgumentParser(description="D2 개발용 TOP 영상 8개 CSV-only 일괄 실행")
    p.add_argument(
        "--video-dir", type=Path, default=Path.home() / "Downloads/AssembleGuide_D2/d2_top"
    )
    p.add_argument(
        "--hand-script", type=Path, default=Path.home() / "Downloads/hand_detection_csv_only.py"
    )
    p.add_argument(
        "--v3-script", type=Path, default=Path.home() / "Downloads/state_machine_change_guard_v3.py"
    )
    p.add_argument("--only", choices=SESSIONS, help="먼저 1개 영상만 실행할 때 사용")
    p.add_argument(
        "--dry-run", action="store_true", help="파일 생성 없이 실행 대상/준비 여부만 표시"
    )
    a = p.parse_args()
    selected = (a.only,) if a.only else SESSIONS
    hand_dir = Path("results/hand_demo")
    state_dir = Path("results/exp1/state_machine_v3")
    # 유효성을 먼저 확인하여 중간까지 처리하고 뒤에서 멈추는 것을 최소화
    for session in selected:
        v = a.video_dir.expanduser() / f"{session}_TOP.mp4"
        if not v.is_file():
            raise FileNotFoundError(f"영상이 없습니다: {v}")
    print("[AssembleGuide B] 개발용 영상 일괄 처리 (Test/Validation 제외)")
    print("대상:", ", ".join(selected))
    if a.dry_run:
        for session in selected:
            hand = hand_dir / f"{session}_TOP_hand_v2.csv"
            motion = hand_dir / f"{session}_TOP_motion.csv"
            req = state_dir / session / "verify_requests.csv"
            print(
                f"  {session}: hand={'있음' if hand.exists() else '생성'} | motion={'있음' if motion.exists() else '생성'} | v3={'있음' if req.exists() else '생성'}"
            )
        print("위 목록은 계획이며, 실행/평가를 하지 않았습니다.")
        return 0
    for script in (a.hand_script, a.v3_script):
        if not script.expanduser().is_file():
            raise FileNotFoundError(f"다운로드 폴더에 실행 코드가 없습니다: {script}")
    hand_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for pos, session in enumerate(selected, 1):
        print(f"\n[{pos}/{len(selected)}] {session}", flush=True)
        video = a.video_dir.expanduser() / f"{session}_TOP.mp4"
        roi = ROIS[session.split("_")[0]]
        hand = hand_dir / f"{session}_TOP_hand_v2.csv"
        motion = hand_dir / f"{session}_TOP_motion.csv"
        preview = hand_dir / f"{session}_TOP_roi_preview.jpg"
        output = state_dir / session
        hand_n = count_csv(hand, ("frame", "timestamp_ms", "hand_detected")) if hand.exists() else 0
        if hand_n:
            print(f"    손 CSV 재사용: {hand_n}프레임", flush=True)
        else:
            print("    MediaPipe 손 검출 시작", flush=True)
            with tempfile.TemporaryDirectory(prefix=".hand_", dir=str(hand_dir)) as tmp:
                invoke(
                    [
                        sys.executable,
                        "-u",
                        str(a.hand_script.expanduser()),
                        str(video),
                        "--output-dir",
                        tmp,
                    ]
                )
                produced = Path(tmp) / hand.name
                hand_n = count_csv(produced, ("frame", "timestamp_ms", "hand_detected"))
                if hand.exists():
                    raise FileExistsError(f"기존 손 CSV를 덮어쓰지 않습니다: {hand}")
                os.replace(produced, hand)
        motion_n = (
            count_csv(motion, ("frame", "timestamp_ms", "motion_ratio", "motion_active"))
            if motion.exists()
            else 0
        )
        if motion_n:
            print(f"    움직임 CSV 재사용: {motion_n}프레임", flush=True)
        else:
            print(f"    움직임 CSV 생성: {session[:3]} ROI={roi} (임시)", flush=True)
            motion_n = motion_csv(video, roi, motion, preview)
        if hand_n != motion_n:
            raise ValueError(f"손/움직임 프레임 수 불일치 {session}: {hand_n} / {motion_n}")
        req = output / "verify_requests.csv"
        if req.exists():
            needed = (
                "state_machine_frames.csv",
                "skipped_requests.csv",
                "deferred_activity.csv",
                "pending_at_end.csv",
            )
            if not all((output / name).exists() for name in needed):
                raise ValueError(f"기존 v3 결과가 불완전합니다(임의로 덮어쓰지 않음): {output}")
            print("    v3 결과 재사용", flush=True)
        else:
            with tempfile.TemporaryDirectory(prefix=".state_", dir=str(state_dir)) as tmp:
                invoke(
                    [
                        sys.executable,
                        "-u",
                        str(a.v3_script.expanduser()),
                        "--video",
                        str(video),
                        "--hand",
                        str(hand),
                        "--motion",
                        str(motion),
                        "--output",
                        tmp,
                        "--roi",
                        *map(str, roi),
                    ]
                )
                if req.exists():
                    raise FileExistsError(f"기존 검증 요청을 덮어쓰지 않습니다: {req}")
                output.mkdir(parents=True, exist_ok=True)
                for f in Path(tmp).glob("*.csv"):
                    os.replace(f, output / f.name)
        count = num_requests(req)
        pending = num_requests(output / "pending_at_end.csv")
        skipped = num_requests(output / "skipped_requests.csv")
        rows.append(
            {
                "session_id": session,
                "frames": hand_n,
                "verify_request_candidates": count,
                "skipped_candidates": skipped,
                "pending_at_end": pending,
                "roi": " ".join(map(str, roi)),
                "ground_truth_evaluated": "NO",
            }
        )
        print(f"    완료: 요청 후보 {count}, 보류 {skipped}, 종료 미완료 {pending}", flush=True)
    summary = Path("results/exp1") / "batch_dev_preprocess_summary.csv"
    # 기존 summary는 덮어쓰지 않고 증가하는 번호를 붙인다.
    if summary.exists():
        k = 2
        while True:
            candidate = summary.with_name(f"batch_dev_preprocess_summary_{k}.csv")
            if not candidate.exists():
                summary = candidate
                break
            k += 1
    with summary.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\n일괄 처리 결과:", summary)
    print(
        "주의: 요청 후보의 개수는 정답 대비 성공 횟수가 아닙니다. ROI 미리보기 확인 및 GT 평가가 별도로 필요합니다."
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        ValueError,
        RuntimeError,
        FileNotFoundError,
        FileExistsError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"\n[중단] {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
