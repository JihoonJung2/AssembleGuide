"""Side-view layer estimation."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class LayerConfig:
    base_y: float
    px_per_mm: float
    block_height_mm: float = 19.2
    tolerance_mm: float = 6.0
    diff_thresh: int = 25
    min_area_px: int = 100
    use_color_filter: bool = False
    sat_min: int = 70
    val_min: int = 50
    shadow_hue_tol: int = 5
    shadow_sat_tol: int = 25
    base_x: float = 0.0
    base_y_slope: float = 0.0


@dataclass
class LayerResult:
    layer: int | None
    height_mm: float | None
    bbox: tuple[int, int, int, int] | None
    reason: str


def classify_height(
    height_mm: float,
    cfg: LayerConfig,
) -> int | None:
    """Classify the measured top height."""

    error1 = abs(
        height_mm - cfg.block_height_mm
    )

    error2 = abs(
        height_mm - 2 * cfg.block_height_mm
    )

    if error1 <= cfg.tolerance_mm:
        return 1

    if error2 <= cfg.tolerance_mm:
        return 2

    return None


def estimate_layer(
    ref_frame: np.ndarray,
    cur_frame: np.ndarray,
    cfg: LayerConfig,
    roi: tuple[int, int, int, int] | None = None,
) -> LayerResult:
    """Estimate the layer of a newly placed block."""

    if cfg.px_per_mm <= 0:
        raise ValueError("Invalid pixel scale")

    if ref_frame.shape != cur_frame.shape:
        raise ValueError("Frame sizes must match")

    diff = cv2.absdiff(ref_frame, cur_frame)

    diff = np.max(diff, axis=2)

    mask = (
        diff >= cfg.diff_thresh
    ).astype(np.uint8) * 255

    if cfg.use_color_filter:
        ref_hsv = cv2.cvtColor(
            ref_frame, cv2.COLOR_BGR2HSV
        ).astype(np.int16)

        cur_hsv = cv2.cvtColor(
            cur_frame, cv2.COLOR_BGR2HSV
        ).astype(np.int16)

        h = cur_hsv[..., 0]
        s = cur_hsv[..., 1]
        v = cur_hsv[..., 2]

        red = (h <= 12) | (h >= 165)
        blue = (h >= 90) & (h <= 135)
        yellow = (h >= 15) & (h <= 35)

        color_mask = (
            (red | blue | yellow)
            & (s >= cfg.sat_min)
            & (v >= cfg.val_min)
        )

        hue_diff = np.abs(
            ref_hsv[..., 0] - h
        )

        hue_diff = np.minimum(
            hue_diff, 180 - hue_diff
        )

        sat_diff = np.abs(
            ref_hsv[..., 1] - s
        )

        same_color = (
            (hue_diff <= cfg.shadow_hue_tol)
            & (sat_diff <= cfg.shadow_sat_tol)
            & (ref_hsv[..., 1] >= cfg.sat_min)
            & (ref_hsv[..., 2] >= cfg.val_min)
        )

        valid = color_mask & ~same_color

        mask = cv2.bitwise_and(
            mask,
            valid.astype(np.uint8) * 255,
        )

    if roi is not None:
        x0, y0, x1, y1 = roi

        roi_mask = np.zeros_like(mask)
        roi_mask[y0:y1, x0:x1] = 255

        mask = cv2.bitwise_and(
            mask, roi_mask
        )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (3, 3)
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )

    n, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
    )

    if n <= 1:
        return LayerResult(
            None, None, None, "no_change"
        )

    index = 1 + int(
        np.argmax(stats[1:, cv2.CC_STAT_AREA])
    )

    area = stats[index, cv2.CC_STAT_AREA]

    if area < cfg.min_area_px:
        return LayerResult(
            None, None, None, "small_region"
        )

    x, y, w, h = map(
        int, stats[index, :4]
    )

    local_base_y = (
        cfg.base_y
        + cfg.base_y_slope * (x - cfg.base_x)
    )

    height_mm = (
        local_base_y - y
    ) / cfg.px_per_mm

    layer = classify_height(
        height_mm, cfg
    )

    if layer is None:
        reason = "uncertain_height"
    else:
        reason = "ok"

    return LayerResult(
        layer,
        float(height_mm),
        (x, y, w, h),
        reason,
    )
