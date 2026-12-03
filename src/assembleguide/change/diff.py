"""변화 검출 두 가지.

- find_change: Lab 차분 (기준 영상 필요). 손·팔이 들어왔는지 보는 데 쓴다. 밝기(L) 차이는
  그림자에도 생기므로 가중치(l_weight)를 낮춘다.
- find_color_blob: 판 초록이 아닌 '색 있는' 픽셀 덩어리 (기준 영상 필요 없음). 블록은 초록을
  쓰지 않으므로 판 위 블록을 찾는 데 쓴다. 사람 몸 그림자는 초록을 어둡게만 해서 잡히지 않는다.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml

from assembleguide.board.pose import RectifyGrid
from assembleguide.common.types import ChangeRegion


def load_change_config(path: str = "configs/default.yaml") -> dict:
    """configs/default.yaml 의 change 설정."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))["change"]


def find_change(
    ref_img: np.ndarray, cur_img: np.ndarray, grid: RectifyGrid, cfg: dict | None = None
) -> ChangeRegion | None:
    """펴진 영상 2장 → 가장 큰 변화 덩어리 (없거나 min_area_mm2 보다 작으면 None)."""
    cfg = cfg or load_change_config()
    a = cv2.cvtColor(ref_img, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = cv2.cvtColor(cur_img, cv2.COLOR_BGR2LAB).astype(np.float32)
    d = a - b
    d[..., 0] *= cfg["l_weight"]
    diff = np.sqrt((d**2).sum(-1))
    return _largest(diff > cfg["diff_thresh"], grid, cfg)


def find_color_blob(
    cur_img: np.ndarray, grid: RectifyGrid, cfg: dict | None = None
) -> ChangeRegion | None:
    """펴진 영상 1장 → 판 영역 안에서 초록이 아닌 색 덩어리 중 가장 큰 것 (블록 후보)."""
    cfg = cfg or load_change_config()
    c = cfg["color"]
    hsv = cv2.cvtColor(cur_img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lo, hi = c["plate_hue"]
    mask = (s >= c["sat_min"]) & (v >= c["val_min"]) & ~((h >= lo) & (h <= hi))
    pad = c["plate_pad_mm"]
    pw, ph = grid.plate_mm
    u0, v0 = (round(t) for t in grid.mm_to_px(-pad, -pad))
    u1, v1 = (round(t) for t in grid.mm_to_px(pw + pad, ph + pad))
    roi = np.zeros_like(mask)
    roi[max(0, v0) : v1, max(0, u0) : u1] = True
    return _largest(mask & roi, grid, cfg)


def _largest(mask: np.ndarray, grid: RectifyGrid, cfg: dict) -> ChangeRegion | None:
    """bool 마스크 → 잡음 제거 후 가장 큰 덩어리."""
    mask = mask.astype(np.uint8)
    k = max(1, round(cfg["open_mm"] * grid.px_per_mm))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area_mm2 = stats[big, cv2.CC_STAT_AREA] / grid.px_per_mm**2
    if area_mm2 < cfg["min_area_mm2"]:
        return None
    x, y, w, h = stats[big, :4]
    x0, y0 = grid.px_to_mm(x, y)
    x1, y1 = grid.px_to_mm(x + w, y + h)
    H, W = mask.shape
    touches = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1
    return ChangeRegion(labels == big, (x0, y0, x1, y1), float(area_mm2), bool(touches))
