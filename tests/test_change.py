import numpy as np
import pytest

from assembleguide.board.pose import RectifyGrid

from assembleguide.change.block import (
    find_new_block,
    observe_new_block,
)


def make_grid():
    return RectifyGrid()


def make_frame(grid):
    width, height = grid.size

    frame = np.full(
        (height, width, 3),
        220,
        dtype=np.uint8,
    )

    pw, ph = grid.plate_mm

    u0, v0 = map(
        round, grid.mm_to_px(0, 0)
    )

    u1, v1 = map(
        round, grid.mm_to_px(pw, ph)
    )

    frame[v0:v1, u0:u1] = (0, 150, 0)

    return frame


def add_block(
    frame, grid, x, y, w, h, color
):
    output = frame.copy()

    u0, v0 = map(
        round, grid.mm_to_px(x, y)
    )

    u1, v1 = map(
        round, grid.mm_to_px(x + w, y + h)
    )

    output[v0:v1, u0:u1] = color

    return output


def test_new_block():
    grid = make_grid()
    ref = make_frame(grid)

    cur = add_block(
        ref, grid,
        32, 16, 64, 32,
        (0, 0, 255),
    )

    result = find_new_block(ref, cur, grid)

    assert result is not None
    assert result.area_mm2 == pytest.approx(
        2048, rel=0.05
    )


def test_existing_large_block():
    grid = make_grid()
    empty = make_frame(grid)

    ref = add_block(
        empty, grid,
        0, 0, 128, 32,
        (0, 255, 255),
    )

    cur = add_block(
        ref, grid,
        144, 48, 32, 32,
        (255, 0, 0),
    )

    result = observe_new_block(ref, cur, grid)

    assert result is not None

    assert result.center_mm == pytest.approx(
        (160, 64), abs=1.0
    )

    assert result.region.area_mm2 == pytest.approx(
        1024, rel=0.05
    )


def test_center():
    grid = make_grid()
    ref = make_frame(grid)

    cur = add_block(
        ref, grid,
        32, 16, 64, 32,
        (0, 0, 255),
    )

    result = observe_new_block(ref, cur, grid)

    assert result is not None

    assert result.center_mm == pytest.approx(
        (64, 32), abs=1.0
    )


def test_horizontal():
    grid = make_grid()
    ref = make_frame(grid)

    cur = add_block(
        ref, grid,
        32, 16, 64, 32,
        (0, 0, 255),
    )

    result = observe_new_block(ref, cur, grid)

    assert result is not None
    assert result.angle_deg is not None

    error = min(
        abs(result.angle_deg),
        abs(result.angle_deg - 180),
    )

    assert error <= 2

    assert result.size_mm == pytest.approx(
        (64, 32), abs=1.0
    )


def test_vertical():
    grid = make_grid()
    ref = make_frame(grid)

    cur = add_block(
        ref, grid,
        32, 16, 32, 64,
        (255, 0, 0),
    )

    result = observe_new_block(ref, cur, grid)

    assert result is not None
    assert result.angle_deg == pytest.approx(
        90, abs=2
    )

    assert result.size_mm == pytest.approx(
        (64, 32), abs=1.0
    )


def test_square():
    grid = make_grid()
    ref = make_frame(grid)

    cur = add_block(
        ref, grid,
        32, 16, 32, 32,
        (0, 0, 255),
    )

    result = observe_new_block(ref, cur, grid)

    assert result is not None
    assert result.angle_deg is None


def test_rgb_crop():
    grid = make_grid()
    ref = make_frame(grid)

    cur = add_block(
        ref, grid,
        32, 16, 64, 32,
        (0, 0, 255),
    )

    result = observe_new_block(ref, cur, grid)

    assert result is not None

    crop = result.crop

    assert crop.ndim == 3
    assert crop.shape[2] == 3

    h, w = crop.shape[:2]

    assert h == pytest.approx(128, abs=4)
    assert w == pytest.approx(256, abs=4)

    center = crop[h // 2, w // 2]

    assert np.array_equal(
        center,
        np.array([255, 0, 0]),
    )


def test_no_change():
    grid = make_grid()
    ref = make_frame(grid)

    result = observe_new_block(
        ref, ref.copy(), grid
    )

    assert result is None


def test_removed_block():
    grid = make_grid()
    empty = make_frame(grid)

    ref = add_block(
        empty, grid,
        32, 16, 64, 32,
        (0, 0, 255),
    )

    result = observe_new_block(
        ref, empty, grid
    )

    assert result is None


def test_shadow():
    grid = make_grid()
    ref = make_frame(grid)

    cur = add_block(
        ref, grid,
        32, 16, 64, 32,
        (0, 80, 0),
    )

    result = observe_new_block(ref, cur, grid)

    assert result is None
