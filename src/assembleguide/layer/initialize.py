from __future__ import annotations

import math
import time
from dataclasses import asdict

from assembleguide.layer.calibration import CalibrationConfig, calibrate_layer


def initialize_side_layer(
    initial_side_frame,
    layer_cfg,
    layer_settings,
    side=None,
):
    """Calibrate once from the confirmed empty SIDE frame; never silently fall back."""
    source = layer_settings.get("source", "side")
    if source not in ("side", "top", "both"):
        raise ValueError(f"Unknown layer.source: {source}")
    if source == "top":
        return layer_cfg, {"status": "skipped_top"}
    if not layer_settings.get("auto_calibrate", True):
        return layer_cfg, {"status": "disabled_manual"}
    started = time.perf_counter()
    calibration_config = CalibrationConfig()

    if side is not None:

        width, height = map(
            int, side["resolution_wh"]
        )

        has_base_x = "base_x" in side
        has_edge_y = "reference_edge_y" in side

        if has_base_x != has_edge_y:
            raise ValueError(
                "Both base_x and reference_edge_y are required"
            )

        if has_base_x and has_edge_y:

            base_x = float(side["base_x"])
            base_y = float(side["base_y"])
            edge_y = float(side["reference_edge_y"])
            scale = float(side["px_per_mm"])

            if not (
                math.isfinite(base_x)
                and math.isfinite(base_y)
                and math.isfinite(edge_y)
                and math.isfinite(scale)
                and width > 0
                and height > 0
                and 0 <= base_x < width
                and 0 <= base_y < height
                and 0 <= edge_y < height
                and scale > 0
            ):
                raise ValueError(
                    "Invalid measured SIDE calibration"
                )

            calibration_config = CalibrationConfig(
                reference_base_x=base_x,
                reference_base_y=base_y,
                reference_edge_y=edge_y,
                px_per_mm=scale,
                frame_width=width,
                frame_height=height,
                min_plate_width=max(
                    60, round(300 * width / 1920)
                ),
                min_plate_area=max(
                    1000,
                    round(
                        10000 * width * height
                        / (1920 * 1080)
                    ),
                ),
                min_edge_points=max(
                    30, round(100 * width / 1920)
                ),
                max_fit_rmse_px=max(
                    1.5, 3 * height / 1080
                ),
                roi_pad_x=max(
                    10, round(30 * width / 1920)
                ),
                roi_pad_top=max(
                    40, round(180 * height / 1080)
                ),
                roi_pad_bottom=max(
                    10, round(30 * height / 1080)
                ),
            )

        else:

            if (
                width != 1920
                or height != 1080
                or abs(layer_cfg.base_y - 470.0) > 1e-6
                or abs(layer_cfg.px_per_mm - 3.4) > 1e-6
            ):
                raise ValueError(
                    "Measured SIDE reference is required "
                    "for non-legacy calibration"
                )

    result = calibrate_layer(
        initial_side_frame,
        base_config=layer_cfg,
        calibration_config=calibration_config,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    if not result.ok:
        raise RuntimeError(
            f"Layer calibration failed: {result.reason}. "
            "Check empty green plate, configured SIDE resolution and camera setup."
        )
    return result.config, dict(
        status="ok",
        elapsed_ms=elapsed_ms,
        offset_y=result.offset_y,
        plate=asdict(result.plate),
        config=asdict(result.config),
    )
