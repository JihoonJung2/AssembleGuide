import numpy as np
import pytest

from assembleguide.layer.estimate import (
    LayerConfig,
    classify_height,
    combine_layers,
    estimate_layer,
    layer_from_overlap,
    overlap_fraction,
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


# ── 12/8 추가: 판 아래 덩어리 무시, 상단 겹침 규칙, 측면·상단 합치기 ──────────


def add_shadow(frame):
    """판 표면선(y=300) 아래로 넓게 밝기가 바뀐 영역 (그림자·자동 노출 흉내)."""
    output = frame.copy()
    output[305:400, 0:640] = 150
    return output


def test_big_shadow_below_plate_wins_without_filter():
    # 12/8 D01_P1_01 2단계 재현: 블록보다 큰 그림자 덩어리를 골라 높이가 음수
    cfg = make_config()
    ref = make_frame()
    cur = add_shadow(add_block(ref, 1, (0, 0, 255)))

    result = estimate_layer(ref, cur, cfg)

    assert result.layer is None
    assert result.height_mm < 0


def test_min_height_ignores_shadow_below_plate():
    cfg = LayerConfig(base_y=300, px_per_mm=5, min_height_mm=6.0)
    ref = make_frame()
    cur = add_shadow(add_block(ref, 1, (0, 0, 255)))

    result = estimate_layer(ref, cur, cfg)

    assert result.layer == 1
    assert result.height_mm == pytest.approx(19.2)


def test_min_height_only_shadow():
    cfg = LayerConfig(base_y=300, px_per_mm=5, min_height_mm=6.0)
    ref = make_frame()

    result = estimate_layer(ref, add_shadow(ref), cfg)

    assert result.layer is None
    assert result.reason == "no_block_above_plate"


def test_from_config_reads_layer_section():
    side = {"base_y": 470, "px_per_mm": 3.4, "block_height_mm": 19.2, "tolerance_mm": 6}
    cfg = LayerConfig.from_config(side, {"diff_thresh": 30, "min_height_mm": 6.0})

    assert cfg.base_y == 470 and cfg.diff_thresh == 30 and cfg.min_height_mm == 6.0
    assert LayerConfig.from_config(side).min_height_mm is None  # 섹션 없으면 예전 동작


def test_overlap_fraction_and_layer():
    px_per_mm, margin = 1.0, 0.0
    mask = np.zeros((100, 100), np.uint8)
    mask[0:32, 0:32] = 1  # 새 블록: 판 (0,0)~(32,32) mm

    on_top = [(0, 0, 64, 32)]  # 확정된 1층 R2x4 바로 위
    beside = [(32, 0, 96, 32)]  # 오른쪽 옆

    assert overlap_fraction(mask, on_top, px_per_mm, margin) == pytest.approx(1.0)
    assert overlap_fraction(mask, beside, px_per_mm, margin) == pytest.approx(0.0)
    assert overlap_fraction(mask, [], px_per_mm, margin) == 0.0
    assert layer_from_overlap(1.0, 0.5) == 2
    assert layer_from_overlap(0.2, 0.5) == 1  # 원근으로 옆 블록에 살짝 걸친 1층


@pytest.mark.parametrize(
    "source, side, top, expected",
    [
        ("side", 1, 2, (1, "side")),
        ("side", None, 1, (None, "side_unknown")),
        ("top", None, 2, (2, "top")),
        ("both", None, 1, (1, "top_only")),  # 측면 실패해도 진행
        ("both", 2, 2, (2, "agree")),
        ("both", 1, 2, (None, "layer_conflict")),  # 다를 때만 보류
    ],
)
def test_combine_layers(source, side, top, expected):
    assert combine_layers(source, side, top) == expected


def test_combine_layers_unknown_source():
    with pytest.raises(ValueError):
        combine_layers("front", 1, 1)


def make_color_config():
    return LayerConfig(
        base_y=300,
        px_per_mm=5,
        use_color_filter=True,
    )


@pytest.mark.parametrize(
    "color",
    [(0, 0, 255), (255, 0, 0), (0, 255, 255)],
)
def test_color_filter_layer1(color):
    cfg = make_color_config()
    ref = make_frame()
    cur = add_block(ref, 1, color)

    result = estimate_layer(ref, cur, cfg)

    assert result.layer == 1
    assert result.reason == "ok"


def test_color_filter_layer2():
    cfg = make_color_config()
    ref = add_block(make_frame(), 1, (0, 0, 255))
    cur = add_block(ref, 2, (255, 0, 0))

    result = estimate_layer(ref, cur, cfg)

    assert result.layer == 2


def test_color_filter_gray_shadow():
    cfg = make_color_config()
    ref = make_frame()
    cur = ref.copy()

    cur[100:280, 100:500] = (100, 100, 100)

    result = estimate_layer(ref, cur, cfg)

    assert result.layer is None
    assert result.reason == "no_change"


def test_color_filter_existing_block_shadow():
    cfg = make_color_config()
    ref = add_block(make_frame(), 1, (0, 0, 255))
    cur = ref.copy()

    cur[204:300, 200:360] = (0, 0, 130)

    result = estimate_layer(ref, cur, cfg)

    assert result.layer is None
    assert result.reason == "no_change"


def test_color_filter_new_block_with_shadow():
    cfg = make_color_config()
    ref = make_frame()
    cur = add_block(ref, 1, (255, 0, 0))

    cur[20:180, 100:500] = (100, 100, 100)

    result = estimate_layer(ref, cur, cfg)

    assert result.layer == 1
    assert result.bbox == (200, 204, 160, 96)


def test_color_filter_green_excluded():
    cfg = make_color_config()
    ref = make_frame()
    cur = add_block(ref, 1, (0, 255, 0))

    result = estimate_layer(ref, cur, cfg)

    assert result.layer is None


def test_color_filter_same_color_stack():
    cfg = make_color_config()
    ref = add_block(make_frame(), 1, (0, 0, 255))
    cur = add_block(ref, 2, (0, 0, 255))

    result = estimate_layer(ref, cur, cfg)

    assert result.layer == 2


@pytest.mark.parametrize("x", [100, 250, 400])
@pytest.mark.parametrize("layer", [1, 2])
def test_position_dependent_height(x, layer):
    cfg = LayerConfig(
        base_y=300,
        px_per_mm=5,
        base_x=100,
        base_y_slope=0.15,
    )

    ref = make_frame()
    cur = ref.copy()

    local_base_y = (
        cfg.base_y
        + cfg.base_y_slope * (x - cfg.base_x)
    )

    top = round(
        local_base_y
        - layer * cfg.block_height_mm * cfg.px_per_mm
    )

    bottom = top + 96

    cur[top:bottom, x:x+100] = (255, 0, 0)

    result = estimate_layer(ref, cur, cfg)

    assert result.layer == layer
    assert result.reason == "ok"

    expected_height = layer * cfg.block_height_mm

    assert result.height_mm == pytest.approx(
        expected_height, abs=0.2
    )


def test_position_correction_recovers_layer1():
    ref = make_frame()
    cur = ref.copy()

    cur[249:345, 400:500] = (255, 0, 0)

    baseline = LayerConfig(
        base_y=300,
        px_per_mm=5,
    )

    corrected = LayerConfig(
        base_y=300,
        px_per_mm=5,
        base_x=100,
        base_y_slope=0.15,
    )

    before = estimate_layer(ref, cur, baseline)
    after = estimate_layer(ref, cur, corrected)

    assert before.layer is None
    assert after.layer == 1
    assert after.height_mm == pytest.approx(19.2)


def test_from_config_extended_parameters():
    from assembleguide.layer.estimate import LayerConfig

    side = {
        "base_y": 389.0,
        "px_per_mm": 2.43,
        "block_height_mm": 19.2,
        "tolerance_mm": 6.0,
        "base_x": 660.0,
        "base_y_slope": 0.05,
    }

    settings = {
        "diff_thresh": 30,
        "min_area_px": 120,
        "kernel_px": 5,
        "min_height_mm": 6.0,
        "use_color_filter": True,
        "sat_min": 80,
        "val_min": 60,
        "shadow_hue_tol": 7,
        "shadow_sat_tol": 30,
    }

    cfg = LayerConfig.from_config(side, settings)

    assert cfg.base_y == 389.0
    assert cfg.px_per_mm == 2.43
    assert cfg.block_height_mm == 19.2
    assert cfg.tolerance_mm == 6.0
    assert cfg.diff_thresh == 30
    assert cfg.min_area_px == 120
    assert cfg.kernel_px == 5
    assert cfg.min_height_mm == 6.0
    assert cfg.use_color_filter is True
    assert cfg.sat_min == 80
    assert cfg.val_min == 60
    assert cfg.shadow_hue_tol == 7
    assert cfg.shadow_sat_tol == 30
    assert cfg.base_x == 660.0
    assert cfg.base_y_slope == 0.05


def test_from_config_preserves_legacy_defaults():
    from assembleguide.layer.estimate import LayerConfig

    side = {
        "base_y": 470.0,
        "px_per_mm": 3.4,
        "block_height_mm": 19.2,
        "tolerance_mm": 6.0,
    }

    cfg = LayerConfig.from_config(side)

    assert cfg == LayerConfig(
        base_y=470.0,
        px_per_mm=3.4,
    )
