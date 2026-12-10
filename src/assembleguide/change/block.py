"""New block detection and geometry extraction."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from assembleguide.board.pose import RectifyGrid
from assembleguide.change.diff import (
    _largest,
    load_change_config,
)
from assembleguide.common.types import ChangeRegion


@dataclass
class BlockObservation:
    region: ChangeRegion
    center_mm: tuple[float, float]
    angle_deg: float | None
    size_mm: tuple[float, float]
    crop: np.ndarray


def find_new_block(
    ref_img: np.ndarray,
    cur_img: np.ndarray,
    grid: RectifyGrid,
    cfg: dict | None = None,
) -> ChangeRegion | None:
    """Detect changed colored pixels on the board."""

    if ref_img.shape != cur_img.shape:
        raise ValueError("Frame sizes must match")

    if cfg is None:
        cfg = load_change_config()

    ref_lab = cv2.cvtColor(ref_img, cv2.COLOR_BGR2LAB).astype(np.float32)

    cur_lab = cv2.cvtColor(cur_img, cv2.COLOR_BGR2LAB).astype(np.float32)

    diff = ref_lab - cur_lab
    diff[..., 0] *= cfg["l_weight"]

    distance = np.sqrt((diff**2).sum(axis=-1))

    diff_mask = distance > cfg["diff_thresh"]

    hsv = cv2.cvtColor(cur_img, cv2.COLOR_BGR2HSV)

    h = hsv[..., 0]
    s = hsv[..., 1]
    v = hsv[..., 2]

    color_cfg = cfg["color"]

    lo, hi = color_cfg["plate_hue"]

    color_mask = (
        (s >= color_cfg["sat_min"]) & (v >= color_cfg["val_min"]) & ~((h >= lo) & (h <= hi))
    )

    pad = color_cfg["plate_pad_mm"]
    pw, ph = grid.plate_mm

    u0, v0 = (round(t) for t in grid.mm_to_px(-pad, -pad))

    u1, v1 = (round(t) for t in grid.mm_to_px(pw + pad, ph + pad))

    roi = np.zeros_like(diff_mask, dtype=bool)

    roi[
        max(0, v0) : v1,
        max(0, u0) : u1,
    ] = True

    # Suppress brightness-only changes.
    ref_hsv = cv2.cvtColor(ref_img, cv2.COLOR_BGR2HSV).astype(np.int16)

    cur_hsv = hsv.astype(np.int16)

    hue_diff = np.abs(ref_hsv[..., 0] - cur_hsv[..., 0])

    hue_diff = np.minimum(hue_diff, 180 - hue_diff)

    sat_diff = np.abs(ref_hsv[..., 1] - cur_hsv[..., 1])

    hue_tol = color_cfg.get("shadow_hue_tol", 5)

    sat_tol = color_cfg.get("shadow_sat_tol", 25)

    same_color = (
        (hue_diff <= hue_tol)
        & (sat_diff <= sat_tol)
        & (ref_hsv[..., 1] >= color_cfg["sat_min"])
        & (ref_hsv[..., 2] >= color_cfg["val_min"])
    )

    mask = diff_mask & color_mask & roi & ~same_color

    return _largest(mask, grid, cfg, hue=h)


def extract_geometry(
    frame: np.ndarray,
    region: ChangeRegion,
    grid: RectifyGrid,
    square_ratio: float = 1.15,
    crop_margin_mm: float = 0.0,
) -> BlockObservation:
    """Extract center, orientation, size and RGB crop.

    crop_margin_mm: 크롭을 블록 둘레로 이만큼 넓힘. 등록 사진(D1 크롭, 여백 8 mm)과 같은 모양으로 맞추기용.
    """

    mask = region.mask.astype(np.uint8)

    points = cv2.findNonZero(mask)

    if points is None:
        raise ValueError("Empty block mask")

    rect = cv2.minAreaRect(points)

    (cx, cy), (w, h), angle = rect

    center_mm = grid.px_to_mm(cx, cy)

    if w >= h:
        long_px = w
        short_px = h
    else:
        long_px = h
        short_px = w
        angle += 90

    if short_px <= 0:
        angle_deg = None
    elif long_px / short_px < square_ratio:
        angle_deg = None
    else:
        angle_deg = float(angle % 180)

    size_mm = (
        float(long_px / grid.px_per_mm),
        float(short_px / grid.px_per_mm),
    )

    x, y, bw, bh = cv2.boundingRect(points)

    pad = round(crop_margin_mm * grid.px_per_mm)
    crop_bgr = frame[
        max(0, y - pad) : y + bh + pad,
        max(0, x - pad) : x + bw + pad,
    ].copy()

    crop = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)

    return BlockObservation(
        region=region,
        center_mm=center_mm,
        angle_deg=angle_deg,
        size_mm=size_mm,
        crop=crop,
    )


def observe_new_block(
    ref_img: np.ndarray,
    cur_img: np.ndarray,
    grid: RectifyGrid,
    cfg: dict | None = None,
) -> BlockObservation | None:
    """Detect a new block and extract its geometry."""

    if cfg is None:
        cfg = load_change_config()

    region = find_new_block(ref_img, cur_img, grid, cfg)

    if region is None:
        return None

    return extract_geometry(
        cur_img, region, grid, crop_margin_mm=float(cfg.get("crop_margin_mm", 0.0))
    )


def _grad(img: np.ndarray) -> np.ndarray:
    """흑백 기울기 크기 (윤곽·스터드 무늬)."""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def find_stacked_block(
    ref_img: np.ndarray,
    cur_img: np.ndarray,
    grid: RectifyGrid,
    cells: tuple[int, int, int, int],
    cfg: dict,
    stud_mm: float = 16.0,
) -> ChangeRegion | None:
    """같은 색 블록 위에 같은 색 블록을 쌓은 경우 (색 차분으로는 안 보임, 트러블슈팅 43).

    cells = 설계상 예상 자리 (x, y, sx, sy) 칸. 예상 자리 ± search_mm 안에서 블록 크기 창을 옮겨 가며
    흑백 기울기(윤곽·스터드 무늬) 차이 평균이 가장 큰 자리를 찾는다. 평균이 min_grad_diff 미만이면 None.
    """
    x, y, sx, sy = cells
    d = np.abs(_grad(cur_img) - _grad(ref_img))
    s, pad = grid.px_per_mm, float(cfg["search_mm"])
    bw, bh = round(sx * stud_mm * s), round(sy * stud_mm * s)
    H, W = d.shape
    u0, v0 = grid.mm_to_px(x * stud_mm - pad, y * stud_mm - pad)
    u1, v1 = grid.mm_to_px((x + sx) * stud_mm + pad, (y + sy) * stud_mm + pad)
    u0, v0 = max(0, int(u0)), max(0, int(v0))
    u1, v1 = min(W, int(np.ceil(u1))), min(H, int(np.ceil(v1)))
    if u1 - u0 < bw or v1 - v0 < bh:
        return None
    ii = cv2.integral(d[v0:v1, u0:u1])
    step = max(1, round(s))  # 1 mm 간격
    best, pos = -1.0, None
    for v in range(0, v1 - v0 - bh + 1, step):
        for u in range(0, u1 - u0 - bw + 1, step):
            m = (ii[v + bh, u + bw] - ii[v, u + bw] - ii[v + bh, u] + ii[v, u]) / (bw * bh)
            if m > best:
                best, pos = m, (u0 + u, v0 + v)
    if pos is None or best < float(cfg["min_grad_diff"]):
        return None
    mask = np.zeros((H, W), bool)
    mask[pos[1] : pos[1] + bh, pos[0] : pos[0] + bw] = True
    bx0, by0 = grid.px_to_mm(pos[0], pos[1])
    bx1, by1 = grid.px_to_mm(pos[0] + bw, pos[1] + bh)
    return ChangeRegion(mask, (bx0, by0, bx1, by1), float(bw * bh / s**2), False)


def fit_footprint(
    mask: np.ndarray, grid: RectifyGrid, w_mm: float, h_mm: float
) -> tuple[tuple[float, float], float] | None:
    """변화 영역 안에서 블록 크기(w_mm × h_mm, 판 축 방향) 창이 가장 잘 차는 자리 (트러블슈팅 44).

    합치기가 옆면·옆 블록까지 붙여 영역이 블록보다 커졌을 때 영역 중심 대신 쓴다. 1 mm 간격으로 창을 옮겨
    창 안 영역 비율(채움)이 가장 큰 자리. 영역이 창보다 좁은 축은 영역 가운데에 고정.
    반환: (창 중심 mm, 채움 0~1), 빈 마스크면 None.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    s = grid.px_per_mm
    bw, bh = max(1, round(w_mm * s)), max(1, round(h_mm * s))
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    H, W = mask.shape
    pad = np.zeros((H + 2 * bh, W + 2 * bw), np.uint8)  # 창이 영상 밖으로 나가도 되게 둘레를 0 으로
    pad[bh : bh + H, bw : bw + W] = mask.astype(np.uint8)
    ii = cv2.integral(pad)

    def starts(lo, hi, size):
        if hi - lo <= size:
            return [round((lo + hi - size) / 2)]
        return list(range(lo, hi - size + 1, max(1, round(s)))) + [hi - size]

    best, pos = -1.0, None
    for v in starts(y0, y1, bh):
        for u in starts(x0, x1, bw):
            a, b = u + bw, v + bh  # 둘레 패딩만큼 밀린 좌표
            m = ii[b + bh, a + bw] - ii[b, a + bw] - ii[b + bh, a] + ii[b, a]
            if m > best:
                best, pos = float(m), (u, v)
    cx, cy = grid.px_to_mm(pos[0] + bw / 2, pos[1] + bh / 2)
    return (cx, cy), best / (bw * bh)
