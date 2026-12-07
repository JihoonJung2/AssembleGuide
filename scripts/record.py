"""웹캠 촬영 도구: 미리보기(마커 확인) + 녹화. 상단·측면 2대를 같은 루프에서 같이 녹화한다.

    python scripts/record.py --top 1                      # 상단만
    python scripts/record.py --top 1 --side 2 --name D01_P1_01
    python scripts/record.py --top 1 --name D1_R2x2       # D1 (파일: D1_R2x2_TOP.mp4)

키: r 녹화 시작/정지 · s 카메라 설정창(노출·화이트밸런스·초점 수동) · n 다음 이름 입력 · q 종료
상단 미리보기에 찾은 마커 ID 를 표시한다 (4개 = 초록). 저장: --out 폴더/{name}_TOP.mp4, _SIDE.mp4
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from assembleguide.board.pose import estimate_pose


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--top", type=int, required=True, help="상단 카메라 번호")
    p.add_argument("--side", type=int, default=None, help="측면 카메라 번호 (없으면 상단만)")
    p.add_argument("--name", default="test", help="파일 이름 앞부분 (세션 ID 또는 D1_블록)")
    p.add_argument("--out", type=Path, default=Path("C:/AssembleGuide_data/raw/webcam"))
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    return p.parse_args()


def open_cam(index: int, args) -> cv2.VideoCapture:
    """윈도우 DirectShow 로 열고 해상도·fps·MJPG 설정.

    MJPG 가 아니면 USB 대역폭 때문에 fps 가 떨어진다.
    """
    for mjpg in (True, False):  # MJPG 가 안 되는 장치면 기본 형식으로 다시
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            raise RuntimeError(
                f"카메라 {index} 를 열 수 없음: 다른 프로그램(카메라 앱, 줌, 남은 python)이 "
                "쓰고 있거나 번호가 바뀜. 창을 다 닫고 USB 를 다시 꽂은 뒤 번호 확인"
            )
        if mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, args.fps)
        for _ in range(60):  # 켜질 때 처음 몇 프레임은 비어 있을 수 있음 (최대 약 2초)
            ok, _f = cap.read()
            if ok:
                return cap
            time.sleep(0.03)
        cap.release()
    raise RuntimeError(f"카메라 {index} 가 열렸지만 프레임이 안 나옴 (USB 다시 꽂기, 다른 포트)")


def overlay(frame: np.ndarray, text: str, color) -> np.ndarray:
    out = frame.copy()
    cv2.putText(out, text, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    return out


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cams = {"TOP": open_cam(args.top, args)}
    if args.side is not None:
        cams["SIDE"] = open_cam(args.side, args)
    writers: dict[str, cv2.VideoWriter] = {}
    name, pose, n, t0 = args.name, None, 0, 0.0
    print("r 녹화 · s 설정창 · n 이름 바꾸기 · q 종료")
    fails = 0
    while True:
        frames = {k: c.read()[1] for k, c in cams.items()}
        if any(f is None for f in frames.values()):
            fails += 1
            if fails > 60:  # 잠깐 끊기는 건 넘기고, 2초 넘게 안 나오면 종료
                print("프레임을 못 읽음 (2초 이상). 카메라 연결 확인")
                break
            time.sleep(0.03)
            continue
        fails = 0
        for k, w in writers.items():
            w.write(frames[k])
        n += 1
        if n % 5 == 0 or pose is None:  # 마커 확인은 5프레임마다 (녹화 속도 유지)
            pose = estimate_pose(frames["TOP"], None)
        ok4 = len(pose.markers) == 4
        rec = f"REC {time.time() - t0:5.1f}s  " if writers else ""
        top = overlay(
            frames["TOP"],
            f"{rec}{name}  markers {pose.markers}",
            (0, 200, 0) if ok4 else (0, 0, 255),
        )
        if writers:
            cv2.circle(top, (top.shape[1] - 30, 30), 12, (0, 0, 255), -1)
        views = [cv2.resize(top, (640, 360))]
        if "SIDE" in frames:
            views.append(cv2.resize(overlay(frames["SIDE"], "SIDE", (255, 255, 0)), (640, 360)))
        cv2.imshow("record (r/s/n/q)", np.hstack(views))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            for c in cams.values():
                c.set(cv2.CAP_PROP_SETTINGS, 1)  # 드라이버 설정창: 노출·WB·초점 자동 끄기
        if key == ord("n") and not writers:
            name = input("새 이름 (예 D01_P2_01): ").strip() or name
        if key == ord("r"):
            if writers:
                for w in writers.values():
                    w.release()
                print(f"[saved] {args.out / name}_*.mp4  ({time.time() - t0:.1f}s)")
                writers = {}
            else:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                for k, f in frames.items():
                    path = args.out / f"{name}_{k}.mp4"
                    if path.exists():
                        print(f"[주의] {path.name} 덮어씀")
                    writers[k] = cv2.VideoWriter(str(path), fourcc, args.fps, f.shape[1::-1])
                t0 = time.time()
                print(f"[REC] {name}")
    for w in writers.values():
        w.release()
    for c in cams.values():
        c.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
