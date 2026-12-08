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

    return _largest(mask, grid, cfg)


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
