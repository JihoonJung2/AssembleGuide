"""판 자세 추정과 판 펴기.

마커 4개의 판 좌표(mm)를 configs/board.yaml 에서 알고 있으므로, 영상에서 찾은 마커 모서리로
영상 픽셀 → 판 mm 호모그래피(평면 대응)를 구한다. 판 펴기는 이 호모그래피로 '위에서 똑바로
본 영상'을 만든다 → 카메라 높이·각도가 달라도 1 mm = 항상 같은 픽셀.

- 마커가 1~2개 가려져도 남은 마커(min_markers 이상)로 추정한다.
- 모자라면 직전 자세를 그대로 쓴다 (stale=True).
- 화면 끝에 걸린 마커는 흰 테두리를 덧대서(pad_px) 찾는다.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import yaml

from assembleguide.common.types import BoardPose


@lru_cache(maxsize=4)
def load_board(path: str = "configs/board.yaml") -> dict:
    """판 규격 + 마커 모서리 4점의 판 좌표(mm)."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    ox, oy = cfg["plate"]["origin_on_sheet_mm"]
    m = cfg["aruco"]["marker_mm"]
    corners = {}
    for mid, (x, y) in cfg["aruco"]["markers"].items():
        x, y = x - ox, y - oy  # 시트 좌표 → 판 좌표
        corners[int(mid)] = np.float32([[x, y], [x + m, y], [x + m, y + m], [x, y + m]])
    w, h = cfg["plate"]["studs"]
    s = cfg["plate"]["stud_mm"]
    return {**cfg, "marker_corners_mm": corners, "plate_mm": (w * s, h * s)}


@lru_cache(maxsize=4)
def _detector(dict_name: str) -> cv2.aruco.ArucoDetector:
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    return cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())


def estimate_pose(
    frame: np.ndarray,
    prev: BoardPose | None = None,
    min_markers: int = 2,
    pad_px: int = 40,
    board_path: str = "configs/board.yaml",
) -> BoardPose:
    """BGR 프레임 → 판 자세. 마커가 min_markers 개보다 적으면 직전 자세 유지."""
    board = load_board(board_path)
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if pad_px:
        gray = cv2.copyMakeBorder(gray, *[pad_px] * 4, cv2.BORDER_CONSTANT, value=255)
    corners, ids, _ = _detector(board["aruco"]["dict"]).detectMarkers(gray)
    found = []
    src, dst = [], []
    if ids is not None:
        for c, i in zip(corners, ids.ravel(), strict=True):
            if int(i) in board["marker_corners_mm"] and int(i) not in found:
                found.append(int(i))
                src.append(c[0] - pad_px)
                dst.append(board["marker_corners_mm"][int(i)])
    if len(found) < min_markers:
        return BoardPose(prev.H if prev else None, found, stale=prev is not None)
    H, _ = cv2.findHomography(np.concatenate(src), np.concatenate(dst), 0)
    if H is None:
        return BoardPose(prev.H if prev else None, found, stale=prev is not None)
    return BoardPose(H, sorted(found))


@dataclass(frozen=True)
class RectifyGrid:
    """펴진 영상의 좌표 규칙: 판 왼쪽 위에서 margin_mm 바깥부터, 1 mm = px_per_mm 픽셀."""

    px_per_mm: float = 4.0
    margin_mm: float = 24.0
    plate_mm: tuple[float, float] = (192.0, 96.0)

    @classmethod
    def from_config(cls, cfg: dict, board_path: str = "configs/board.yaml") -> RectifyGrid:
        """configs/default.yaml 의 board 설정으로."""
        return cls(cfg["rectify_px_per_mm"], cfg["margin_mm"], load_board(board_path)["plate_mm"])

    @property
    def size(self) -> tuple[int, int]:
        """(너비, 높이) 픽셀."""
        w, h = self.plate_mm
        m, s = self.margin_mm, self.px_per_mm
        return round((w + 2 * m) * s), round((h + 2 * m) * s)

    def mm_to_px(self, x_mm: float, y_mm: float) -> tuple[float, float]:
        """판 좌표(mm) → 펴진 영상 픽셀."""
        return (x_mm + self.margin_mm) * self.px_per_mm, (y_mm + self.margin_mm) * self.px_per_mm

    def px_to_mm(self, u: float, v: float) -> tuple[float, float]:
        """펴진 영상 픽셀 → 판 좌표(mm)."""
        return u / self.px_per_mm - self.margin_mm, v / self.px_per_mm - self.margin_mm

    def matrix(self) -> np.ndarray:
        """판 mm → 펴진 영상 픽셀 (3x3)."""
        s, m = self.px_per_mm, self.margin_mm
        return np.array([[s, 0, s * m], [0, s, s * m], [0, 0, 1]], dtype=np.float64)


def rectify(frame: np.ndarray, pose: BoardPose, grid: RectifyGrid | None = None) -> np.ndarray:
    """판을 위에서 똑바로 본 영상. 크기·좌표는 grid 규칙을 따른다."""
    if not pose.ok:
        raise ValueError("판 자세 없음: 마커를 아직 못 찾음")
    grid = grid or RectifyGrid()
    return cv2.warpPerspective(frame, grid.matrix() @ pose.H, grid.size)


def draw_grid(rect: np.ndarray, grid: RectifyGrid, stud_mm: float = 16.0) -> np.ndarray:
    """펴진 영상 위에 판 칸 격자 (확인용)."""
    out = rect.copy()
    w, h = grid.plate_mm
    for i in range(round(w / stud_mm) + 1):
        p0 = grid.mm_to_px(i * stud_mm, 0)
        p1 = grid.mm_to_px(i * stud_mm, h)
        cv2.line(out, tuple(map(round, p0)), tuple(map(round, p1)), (255, 0, 255), 1)
    for j in range(round(h / stud_mm) + 1):
        p0 = grid.mm_to_px(0, j * stud_mm)
        p1 = grid.mm_to_px(w, j * stud_mm)
        cv2.line(out, tuple(map(round, p0)), tuple(map(round, p1)), (255, 0, 255), 1)
    return out
