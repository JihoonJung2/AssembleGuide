from dataclasses import dataclass, replace
from typing import Optional, Tuple

import cv2
import numpy as np

from .estimate import LayerConfig


@dataclass(frozen=True)
class CalibrationConfig:
    reference_base_x: float = 1200.0
    reference_base_y: float = 470.0
    reference_edge_y: float = 560.190
    px_per_mm: float = 3.4

    frame_width: int = 1920
    frame_height: int = 1080

    green_lower: Tuple[int, int, int] = (35, 70, 45)
    green_upper: Tuple[int, int, int] = (90, 255, 255)

    min_plate_width: int = 300
    min_plate_area: int = 10000
    min_edge_points: int = 100
    max_fit_rmse_px: float = 3.0

    roi_pad_x: int = 30
    roi_pad_top: int = 180
    roi_pad_bottom: int = 30


@dataclass(frozen=True)
class PlateDetection:
    bbox: Tuple[int, int, int, int]
    roi: Tuple[int, int, int, int]
    edge_y: float
    slope: float
    intercept: float
    rmse_px: float


@dataclass(frozen=True)
class CalibrationResult:
    config: Optional[LayerConfig] = None
    plate: Optional[PlateDetection] = None
    offset_y: Optional[float] = None
    reason: str = "pending"

    @property
    def ok(self) -> bool:
        if self.config is None:
            return False

        if self.plate is None:
            return False

        return self.reason == "ok"

    @property
    def roi(self):
        if self.plate is None:
            return None

        return self.plate.roi


def detect_plate(
    frame: np.ndarray,
    cfg: CalibrationConfig
):
    if frame is None:
        return None, "invalid_frame"

    if not isinstance(frame, np.ndarray):
        return None, "invalid_frame"

    if frame.size == 0:
        return None, "invalid_frame"

    if frame.ndim != 3 or frame.shape[2] != 3:
        return None, "invalid_frame"

    if frame.dtype != np.uint8:
        return None, "invalid_frame_dtype"

    frame_h, frame_w = frame.shape[:2]

    if frame_w != cfg.frame_width:
        return None, "unsupported_resolution"

    if frame_h != cfg.frame_height:
        return None, "unsupported_resolution"

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(
        hsv,
        cfg.green_lower,
        cfg.green_upper
    )

    kernel = np.ones((7, 7), dtype=np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    n, labels, stats, _ = (
        cv2.connectedComponentsWithStats(mask)
    )

    if n <= 1:
        return None, "plate_not_found"

    idx = 1 + np.argmax(stats[1:, 4])

    x, y, w, h, area = [
        int(v) for v in stats[idx]
    ]

    if w < cfg.min_plate_width:
        return None, "plate_too_small"

    if area < cfg.min_plate_area:
        return None, "plate_too_small"

    xs = []
    ys = []

    start_x = x + w // 10
    end_x = x + w * 9 // 10

    for col in range(start_x, end_x):

        pixels = np.flatnonzero(
            labels[:, col] == idx
        )

        if len(pixels) > 0:
            xs.append(col)
            ys.append(int(pixels[-1]))

    if len(xs) < cfg.min_edge_points:
        return None, "insufficient_edge_points"

    slope, intercept = np.polyfit(xs, ys, 1)

    edge_y = (
        slope * cfg.reference_base_x
        + intercept
    )

    predicted = (
        slope * np.array(xs)
        + intercept
    )

    rmse = np.sqrt(
        np.mean(
            (np.array(ys) - predicted) ** 2
        )
    )

    if not np.isfinite(rmse):
        return None, "invalid_edge_fit"

    if rmse > cfg.max_fit_rmse_px:
        return None, "unreliable_edge_fit"

    roi_x1 = max(
        0,
        x - cfg.roi_pad_x
    )

    roi_y1 = max(
        0,
        y - cfg.roi_pad_top
    )

    roi_x2 = min(
        frame_w,
        x + w + cfg.roi_pad_x
    )

    roi_y2 = min(
        frame_h,
        y + h + cfg.roi_pad_bottom
    )

    plate = PlateDetection(
        bbox=(x, y, w, h),
        roi=(
            roi_x1,
            roi_y1,
            roi_x2,
            roi_y2
        ),
        edge_y=round(float(edge_y), 3),
        slope=round(float(slope), 6),
        intercept=float(intercept),
        rmse_px=round(float(rmse), 3)
    )

    return plate, "ok"


def calibrate_layer(
    frame: np.ndarray,
    base_config: Optional[LayerConfig] = None,
    calibration_config: Optional[CalibrationConfig] = None
) -> CalibrationResult:

    if calibration_config is None:
        calibration_config = CalibrationConfig()

    cfg = calibration_config

    values = [
        cfg.reference_base_x,
        cfg.reference_base_y,
        cfg.reference_edge_y,
        cfg.px_per_mm,
        cfg.max_fit_rmse_px
    ]

    if not np.all(np.isfinite(values)):
        return CalibrationResult(
            reason="invalid_calibration_config"
        )

    if cfg.px_per_mm <= 0:
        return CalibrationResult(
            reason="invalid_scale"
        )

    if cfg.max_fit_rmse_px <= 0:
        return CalibrationResult(
            reason="invalid_calibration_config"
        )

    if base_config is None:
        base_config = LayerConfig(
            base_y=cfg.reference_base_y,
            px_per_mm=cfg.px_per_mm
        )

    plate, reason = detect_plate(
        frame,
        cfg
    )

    if plate is None:
        return CalibrationResult(
            reason=reason
        )

    offset_y = (
        plate.edge_y
        - cfg.reference_edge_y
    )

    base_y = (
        cfg.reference_base_y
        + offset_y
    )

    layer_config = replace(
        base_config,
        base_x=cfg.reference_base_x,
        base_y=round(base_y, 3),
        base_y_slope=plate.slope,
        px_per_mm=cfg.px_per_mm,
        use_color_filter=True
    )

    return CalibrationResult(
        config=layer_config,
        plate=plate,
        offset_y=round(offset_y, 3),
        reason="ok"
    )
