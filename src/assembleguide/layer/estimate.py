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
    kernel_px: int = 3
    # 윗변이 이 높이(mm) 미만인 덩어리는 버림 (그림자·노출 변화). None = 가장 큰 덩어리 그대로
    min_height_mm: float | None = None
    # A: optional SIDE colour filtering and position-dependent baseline.
    use_color_filter: bool = False
    sat_min: int = 70
    val_min: int = 50
    shadow_hue_tol: int = 5
    shadow_sat_tol: int = 25
    base_x: float = 0.0
    base_y_slope: float = 0.0
    fallback_min_area_px: int | None = None

    @classmethod
    def from_config(cls, side_cal: dict, layer_cfg: dict | None = None) -> LayerConfig:
        """보정 파일의 side 섹션 + default.yaml 의 layer 섹션 → LayerConfig."""
        layer_cfg = layer_cfg or {}

        fallback_area = layer_cfg.get(
            "fallback_min_area_px",
            cls.fallback_min_area_px,
        )

        if fallback_area is not None:
            fallback_area = int(fallback_area)

        return cls(
            base_y=float(side_cal["base_y"]),
            px_per_mm=float(side_cal["px_per_mm"]),
            block_height_mm=float(side_cal["block_height_mm"]),
            tolerance_mm=float(side_cal["tolerance_mm"]),
            diff_thresh=int(layer_cfg.get("diff_thresh", cls.diff_thresh)),
            min_area_px=int(layer_cfg.get("min_area_px", cls.min_area_px)),
            kernel_px=int(layer_cfg.get("kernel_px", cls.kernel_px)),
            min_height_mm=layer_cfg.get("min_height_mm", cls.min_height_mm),
            use_color_filter=layer_cfg.get(
                "use_color_filter", cls.use_color_filter
            ),
            sat_min=int(layer_cfg.get("sat_min", cls.sat_min)),
            val_min=int(layer_cfg.get("val_min", cls.val_min)),
            shadow_hue_tol=int(
                layer_cfg.get("shadow_hue_tol", cls.shadow_hue_tol)
            ),
            shadow_sat_tol=int(
                layer_cfg.get("shadow_sat_tol", cls.shadow_sat_tol)
            ),
            base_x=float(side_cal.get("base_x", cls.base_x)),
            base_y_slope=float(
                side_cal.get("base_y_slope", cls.base_y_slope)
            ),
            fallback_min_area_px=fallback_area,
        )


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

    error1 = abs(height_mm - cfg.block_height_mm)

    error2 = abs(height_mm - 2 * cfg.block_height_mm)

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

    if cfg.fallback_min_area_px is not None:

        if not (
            0 < cfg.fallback_min_area_px < cfg.min_area_px
        ):
            raise ValueError("Invalid fallback minimum area")

    if ref_frame.shape != cur_frame.shape:
        raise ValueError("Frame sizes must match")

    diff = cv2.absdiff(ref_frame, cur_frame)

    diff = np.max(diff, axis=2)

    mask = (diff >= cfg.diff_thresh).astype(np.uint8) * 255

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

        mask = cv2.bitwise_and(mask, roi_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.kernel_px, cfg.kernel_px))

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    if n <= 1:
        return LayerResult(None, None, None, "no_change")

    candidates = np.arange(1, n)

    if cfg.min_height_mm is not None:
        # 블록 윗변은 판 표면보다 위 → 윗변이 판 근처·아래인 덩어리(그림자, 노출 변화)는 버림
        local_bases = cfg.base_y + cfg.base_y_slope * (
            stats[candidates, cv2.CC_STAT_LEFT] - cfg.base_x
        )
        tops_mm = (local_bases - stats[candidates, cv2.CC_STAT_TOP]) / cfg.px_per_mm
        candidates = candidates[tops_mm >= cfg.min_height_mm]

        if candidates.size == 0:
            return LayerResult(None, None, None, "no_block_above_plate")

    index = int(candidates[np.argmax(stats[candidates, cv2.CC_STAT_AREA])])

    area = stats[index, cv2.CC_STAT_AREA]

    fallback_used = False

    if area < cfg.min_area_px:

        if (
            cfg.fallback_min_area_px is None
            or not cfg.use_color_filter
            or area < cfg.fallback_min_area_px
        ):
            return LayerResult(
                None, None, None, "small_region"
            )

        fallback_used = True

    x, y, w, h = map(int, stats[index, :4])

    local_base_y = cfg.base_y + cfg.base_y_slope * (x - cfg.base_x)
    height_mm = (local_base_y - y) / cfg.px_per_mm

    layer = classify_height(height_mm, cfg)

    if fallback_used and layer is None:
        return LayerResult(
            None, None, None, "small_region"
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


def overlap_fraction(
    mask: np.ndarray,
    footprints_mm: list[tuple[float, float, float, float]],
    px_per_mm: float,
    margin_mm: float,
) -> float:
    """펴진 영상의 블록 마스크 중 확정 블록 발자국(x0,y0,x1,y1 mm) 안에 든 비율."""
    m = mask.astype(bool)
    total = int(m.sum())
    if total == 0:
        return 0.0
    inside = np.zeros_like(m)
    h, w = m.shape
    for x0, y0, x1, y1 in footprints_mm:
        u0, v0 = round((x0 + margin_mm) * px_per_mm), round((y0 + margin_mm) * px_per_mm)
        u1, v1 = round((x1 + margin_mm) * px_per_mm), round((y1 + margin_mm) * px_per_mm)
        inside[max(0, v0) : min(h, v1), max(0, u0) : min(w, u1)] = True
    return float((m & inside).sum() / total)


def layer_from_overlap(fraction: float, min_overlap: float) -> int:
    """겹침 비율 → 층 (min_overlap 이상이면 2층)."""
    return 2 if fraction >= min_overlap else 1


def combine_layers(source: str, side: int | None, top: int | None) -> tuple[int | None, str]:
    """설정 layer.source 에 따라 측면·상단 결과 합치기 → (층, 이유).

    side: 측면만 / top: 상단만 / both: 둘 다 있으면 같아야 확정, 측면이 모르면 상단으로.
    """
    if source == "side":
        return side, "side" if side is not None else "side_unknown"
    if source == "top":
        return top, "top" if top is not None else "top_unknown"
    if source != "both":
        raise ValueError(f"Unknown layer.source: {source}")
    if top is None:
        return side, "side_only" if side is not None else "both_unknown"
    if side is None:
        return top, "top_only"
    if side == top:
        return top, "agree"
    return None, "layer_conflict"
