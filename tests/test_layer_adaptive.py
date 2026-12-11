from dataclasses import replace

import numpy as np
import pytest

from assembleguide.layer.estimate import (
    LayerConfig,
    estimate_layer,
)


BASE_CFG = LayerConfig(
    base_y=100.0,
    px_per_mm=2.5,
    block_height_mm=19.2,
    tolerance_mm=6.0,
    diff_thresh=25,
    min_area_px=100,
    kernel_px=3,
    min_height_mm=6.0,
    use_color_filter=True,
)

ADAPTIVE_CFG = replace(
    BASE_CFG,
    fallback_min_area_px=30,
)


def make_frames(x=50, y=52, w=6, h=8):

    ref = np.zeros(
        (140, 180, 3),
        dtype=np.uint8,
    )

    cur = ref.copy()

    cur[y:y+h, x:x+w] = (255, 0, 0)

    return ref, cur


def test_adaptive_disabled_by_default():

    ref, cur = make_frames()

    assert BASE_CFG.fallback_min_area_px is None

    result = estimate_layer(ref, cur, BASE_CFG)

    assert result.layer is None
    assert result.reason == "small_region"


def test_adaptive_recovers_layer_one():

    ref, cur = make_frames(y=52, w=6, h=8)

    result = estimate_layer(
        ref, cur, ADAPTIVE_CFG
    )

    assert result.layer == 1
    assert result.reason == "ok"
    assert result.height_mm == pytest.approx(19.2)


def test_adaptive_recovers_layer_two():

    ref, cur = make_frames(y=4, w=6, h=8)

    result = estimate_layer(
        ref, cur, ADAPTIVE_CFG
    )

    assert result.layer == 2
    assert result.reason == "ok"
    assert result.height_mm == pytest.approx(38.4)


def test_adaptive_rejects_area_below_threshold():

    ref, cur = make_frames(w=4, h=6)

    result = estimate_layer(
        ref, cur, ADAPTIVE_CFG
    )

    assert result.layer is None
    assert result.reason == "small_region"
    assert result.height_mm is None
    assert result.bbox is None


def test_adaptive_accepts_exact_fallback_area():

    ref, cur = make_frames(w=5, h=6)

    result = estimate_layer(
        ref, cur, ADAPTIVE_CFG
    )

    assert result.layer == 1
    assert result.reason == "ok"


def test_adaptive_accepts_exact_primary_area():

    ref, cur = make_frames(w=10, h=10)

    original = estimate_layer(
        ref, cur, BASE_CFG
    )

    adaptive = estimate_layer(
        ref, cur, ADAPTIVE_CFG
    )

    assert original.layer == 1
    assert adaptive == original


def test_adaptive_requires_color_filter():

    ref, cur = make_frames()

    cfg = replace(
        ADAPTIVE_CFG,
        use_color_filter=False,
    )

    result = estimate_layer(ref, cur, cfg)

    assert result.layer is None
    assert result.reason == "small_region"


def test_adaptive_rejects_uncertain_height():

    ref, cur = make_frames(y=28)

    original = estimate_layer(
        ref, cur, BASE_CFG
    )

    adaptive = estimate_layer(
        ref, cur, ADAPTIVE_CFG
    )

    assert adaptive == original
    assert adaptive.layer is None
    assert adaptive.reason == "small_region"


def test_adaptive_preserves_no_change():

    ref, _ = make_frames()

    result = estimate_layer(
        ref, ref.copy(), ADAPTIVE_CFG
    )

    assert result.layer is None
    assert result.reason == "no_change"


def test_adaptive_preserves_normal_block():

    ref, cur = make_frames(w=30, h=20)

    original = estimate_layer(
        ref, cur, BASE_CFG
    )

    adaptive = estimate_layer(
        ref, cur, ADAPTIVE_CFG
    )

    assert original.layer == 1
    assert adaptive == original


@pytest.mark.parametrize(
    "fallback_area",
    [0, -1, 100, 101],
)
def test_adaptive_rejects_invalid_config(
    fallback_area,
):

    ref, cur = make_frames()

    cfg = replace(
        BASE_CFG,
        fallback_min_area_px=fallback_area,
    )

    with pytest.raises(
        ValueError,
        match="Invalid fallback minimum area",
    ):
        estimate_layer(ref, cur, cfg)


def test_adaptive_from_config():

    side_cal = {
        "base_y": 389.0,
        "px_per_mm": 2.43,
        "block_height_mm": 19.2,
        "tolerance_mm": 6.0,
    }

    layer_cfg = {
        "min_area_px": 100,
        "fallback_min_area_px": 30,
        "use_color_filter": True,
    }

    cfg = LayerConfig.from_config(
        side_cal,
        layer_cfg,
    )

    assert cfg.min_area_px == 100
    assert cfg.fallback_min_area_px == 30
    assert cfg.use_color_filter is True


def test_adaptive_from_config_default():

    side_cal = {
        "base_y": 389.0,
        "px_per_mm": 2.43,
        "block_height_mm": 19.2,
        "tolerance_mm": 6.0,
    }

    cfg = LayerConfig.from_config(side_cal)

    assert cfg.fallback_min_area_px is None
