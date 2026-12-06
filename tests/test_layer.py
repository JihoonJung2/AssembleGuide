import cv2
import numpy as np
import pytest

from assembleguide.layer.estimate import (
    LayerConfig,
    classify_height,
    estimate_layer,
)


def make_config():
    return LayerConfig(
        base_y=300,
        px_per_mm=5,
    )


def make_frame():
    frame = np.full(
        (400, 640, 3),
        220,
        dtype=np.uint8,
    )

    frame[300:320, 100:540] = (0, 150, 0)

    return frame


def add_block(frame, layer, color):
    output = frame.copy()

    height_px = 96
    bottom = 300 - (layer - 1) * height_px
    top = bottom - height_px

    output[top:bottom, 200:360] = color

    return output


def test_classify_height():
    cfg = make_config()

    assert classify_height(19.2, cfg) == 1
    assert classify_height(38.4, cfg) == 2
    assert classify_height(28.8, cfg) is None


def test_layer1():
    cfg = make_config()

    ref = make_frame()
    cur = add_block(ref, 1, (0, 0, 255))

    result = estimate_layer(ref, cur, cfg)

    assert result.layer == 1
    assert result.reason == "ok"
    assert result.height_mm == pytest.approx(19.2)
    assert result.bbox == (200, 204, 160, 96)


def test_layer2():
    cfg = make_config()

    empty = make_frame()
    ref = add_block(empty, 1, (0, 0, 255))
    cur = add_block(ref, 2, (255, 0, 0))

    result = estimate_layer(ref, cur, cfg)

    assert result.layer == 2
    assert result.reason == "ok"
    assert result.height_mm == pytest.approx(38.4)
    assert result.bbox == (200, 108, 160, 96)


def test_no_change():
    cfg = make_config()

    ref = make_frame()
    cur = ref.copy()

    result = estimate_layer(ref, cur, cfg)

    assert result.layer is None
    assert result.reason == "no_change"


def test_uncertain_height():
    cfg = make_config()

    ref = make_frame()
    cur = ref.copy()

    cur[156:252, 200:360] = (255, 0, 0)

    result = estimate_layer(ref, cur, cfg)

    assert result.layer is None
    assert result.reason == "uncertain_height"
    assert result.height_mm == pytest.approx(28.8)


def test_small_region():
    cfg = make_config()

    ref = make_frame()
    cur = ref.copy()

    cur[200:205, 200:205] = (0, 0, 255)

    result = estimate_layer(ref, cur, cfg)

    assert result.layer is None
    assert result.reason == "small_region"


def test_roi():
    cfg = make_config()

    ref = make_frame()
    cur = add_block(ref, 1, (0, 0, 255))

    cur[20:180, 400:600] = (255, 0, 0)

    result = estimate_layer(
        ref,
        cur,
        cfg,
        roi=(100, 100, 390, 300),
    )

    assert result.layer == 1


def test_invalid_scale():
    cfg = LayerConfig(
        base_y=300,
        px_per_mm=0,
    )

    frame = make_frame()

    with pytest.raises(ValueError):
        estimate_layer(frame, frame, cfg)


def test_frame_size_mismatch():
    cfg = make_config()

    ref = make_frame()
    cur = np.zeros((200, 300, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        estimate_layer(ref, cur, cfg)
