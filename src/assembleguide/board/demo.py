"""판 인식 확인용 데모: 원본(마커 표시) + 펴진 판(칸 격자)을 나란히 보여준다.

촬영 전에 사진 한 장으로 "마커 4개가 잡히는지, 판이 테두리에 맞는지"를 확인할 때 쓴다.

    python -m assembleguide.board.demo --source 사진.jpg --save check.png
    python -m assembleguide.board.demo --source 영상.mp4        # 창으로 재생 (q 종료)
    python -m assembleguide.board.demo --source 0               # 웹캠 번호
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from assembleguide.board.pose import RectifyGrid, draw_grid, estimate_pose, rectify


def render(frame: np.ndarray, pose, grid: RectifyGrid, stud_mm: float) -> np.ndarray:
    """원본(축소) + 펴진 판을 한 장으로."""
    h = grid.size[1]
    left = cv2.resize(frame, (round(frame.shape[1] * h / frame.shape[0]), h))
    msg = f"markers {pose.markers}" + (" (stale)" if pose.stale else "")
    color = (0, 180, 0) if len(pose.markers) == 4 else (0, 0, 255)
    cv2.putText(left, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    right = (
        draw_grid(rectify(frame, pose, grid), grid, stud_mm)
        if pose.ok
        else np.full((h, grid.size[0], 3), 255, np.uint8)
    )
    return np.hstack([left, right])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", required=True, help="사진·영상 경로 또는 웹캠 번호")
    ap.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    ap.add_argument("--save", type=Path, default=None, help="첫 프레임 결과를 그림으로 저장")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))["board"]
    board_cfg = yaml.safe_load(Path(cfg["config"]).read_text(encoding="utf-8"))
    stud = board_cfg["plate"]["stud_mm"]
    grid = RectifyGrid.from_config(cfg, cfg["config"])
    src = int(args.source) if args.source.isdigit() else args.source
    still = isinstance(src, str) and Path(src).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    cap = None if still else cv2.VideoCapture(src)
    pose = None
    while True:
        if still:
            frame = cv2.imread(src)
        else:
            ok, frame = cap.read()
            if not ok:
                break
        pose = estimate_pose(frame, pose, cfg["min_markers"], cfg["pad_px"], cfg["config"])
        view = render(frame, pose, grid, stud)
        if args.save:
            cv2.imwrite(str(args.save), view)
            print(f"[saved] {args.save}  markers={pose.markers}")
            break
        cv2.imshow("board demo (q: quit)", view)
        if cv2.waitKey(0 if still else 1) & 0xFF == ord("q") or still:
            break
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
