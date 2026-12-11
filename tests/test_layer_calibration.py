from dataclasses import replace

import cv2
import numpy as np
import pytest

from assembleguide.layer.estimate import LayerConfig

from assembleguide.layer.calibration import (
    CalibrationConfig,
    calibrate_layer
)


def make_plate_frame(
    slope=0.0,
    edge_y=560,
    width=760,
    height=100
):
    frame = np.zeros(
        (1080, 1920, 3),
        dtype=np.uint8
    )

    x1 = 900
    x2 = x1 + width

    y1 = int(round(
        edge_y + slope * (x1 - 1200)
    ))

    y2 = int(round(
        edge_y + slope * (x2 - 1200)
    ))

    points = np.array([
        [x1, y1 - height],
        [x2, y2 - height],
        [x2, y2],
        [x1, y1]
    ], dtype=np.int32)

    cv2.fillConvexPoly(
        frame,
        points,
        (0, 180, 0)
    )

    return frame


def test_normal_plate():

    frame = make_plate_frame()

    result = calibrate_layer(frame)

    assert result.ok
    assert result.reason == "ok"
    assert result.config is not None
    assert result.plate is not None
    assert result.roi is not None

    assert result.config.use_color_filter
    assert result.config.px_per_mm == 3.4
    assert result.config.base_x == 1200.0

    assert result.plate.edge_y == pytest.approx(
        560.0,
        abs=1.0
    )


def test_sloped_plate():

    frame = make_plate_frame(
        slope=0.10
    )

    result = calibrate_layer(frame)

    assert result.ok

    assert result.config.base_y_slope == pytest.approx(
        0.10,
        abs=0.005
    )


def test_vertical_offset():

    frame1 = make_plate_frame(
        edge_y=560
    )

    frame2 = make_plate_frame(
        edge_y=575
    )

    result1 = calibrate_layer(frame1)
    result2 = calibrate_layer(frame2)

    assert result1.ok
    assert result2.ok

    difference = (
        result2.config.base_y
        - result1.config.base_y
    )

    assert difference == pytest.approx(
        15.0,
        abs=1.0
    )


def test_preserve_layer_config():

    base = LayerConfig(
        base_y=470.0,
        px_per_mm=3.4,
        block_height_mm=19.2,
        tolerance_mm=4.0,
        diff_thresh=30,
        min_area_px=150
    )

    frame = make_plate_frame()

    result = calibrate_layer(
        frame,
        base_config=base
    )

    assert result.ok

    assert result.config.block_height_mm == 19.2
    assert result.config.tolerance_mm == 4.0
    assert result.config.diff_thresh == 30
    assert result.config.min_area_px == 150

    assert base.use_color_filter is False
    assert result.config.use_color_filter is True


def test_plate_not_found():

    frame = np.zeros(
        (1080, 1920, 3),
        dtype=np.uint8
    )

    result = calibrate_layer(frame)

    assert not result.ok
    assert result.reason == "plate_not_found"
    assert result.config is None


def test_small_green_object():

    frame = np.zeros(
        (1080, 1920, 3),
        dtype=np.uint8
    )

    cv2.rectangle(
        frame,
        (100, 100),
        (150, 150),
        (0, 180, 0),
        -1
    )

    result = calibrate_layer(frame)

    assert not result.ok
    assert result.reason == "plate_too_small"


def test_none_frame():

    result = calibrate_layer(None)

    assert not result.ok
    assert result.reason == "invalid_frame"


def test_empty_frame():

    frame = np.empty(
        (0, 0, 3),
        dtype=np.uint8
    )

    result = calibrate_layer(frame)

    assert not result.ok
    assert result.reason == "invalid_frame"


def test_wrong_resolution():

    frame = np.zeros(
        (720, 1280, 3),
        dtype=np.uint8
    )

    result = calibrate_layer(frame)

    assert not result.ok
    assert result.reason == "unsupported_resolution"


def test_grayscale_frame():

    frame = np.zeros(
        (1080, 1920),
        dtype=np.uint8
    )

    result = calibrate_layer(frame)

    assert not result.ok
    assert result.reason == "invalid_frame"


def test_wrong_dtype():

    frame = np.zeros(
        (1080, 1920, 3),
        dtype=np.float32
    )

    result = calibrate_layer(frame)

    assert not result.ok
    assert result.reason == "invalid_frame_dtype"


def test_invalid_scale():

    cfg = replace(
        CalibrationConfig(),
        px_per_mm=0.0
    )

    result = calibrate_layer(
        make_plate_frame(),
        calibration_config=cfg
    )

    assert not result.ok
    assert result.reason == "invalid_scale"


def test_nonfinite_reference():

    cfg = replace(
        CalibrationConfig(),
        reference_base_y=float("nan")
    )

    result = calibrate_layer(
        make_plate_frame(),
        calibration_config=cfg
    )

    assert not result.ok

    assert result.reason == (
        "invalid_calibration_config"
    )


def test_unreliable_edge():

    frame = make_plate_frame()

    cv2.rectangle(
        frame,
        (1100, 550),
        (1400, 650),
        (0, 180, 0),
        -1
    )

    result = calibrate_layer(frame)

    assert not result.ok
    assert result.reason == "unreliable_edge_fit"


def test_invalid_rmse_threshold():

    cfg = replace(
        CalibrationConfig(),
        max_fit_rmse_px=0.0
    )

    result = calibrate_layer(
        make_plate_frame(),
        calibration_config=cfg
    )

    assert not result.ok

    assert result.reason == (
        "invalid_calibration_config"
    )
