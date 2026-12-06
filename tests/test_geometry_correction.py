"""Tests for height-aware block geometry correction."""

import cv2
import numpy as np
import pytest

from assembleguide.board.pose import RectifyGrid
from assembleguide.board.pose3d import (
    CameraIntrinsics,
    BoardPose3D,
    project_board_points,
)
from assembleguide.common.types import (
    BoardPose,
    ChangeRegion,
)
from assembleguide.change.block import extract_geometry
from assembleguide.change.correction import (
    correct_block_geometry,
)


def make_case(
    layer=1,
    angle=0,
    tilt=0,
    width=64,
    height=32,
):
    grid = RectifyGrid()

    camera = CameraIntrinsics(
        matrix=np.array([
            [900, 0, 640],
            [0, 900, 360],
            [0, 0, 1],
        ], dtype=np.float64),
        dist_coeffs=np.zeros(5),
    )

    rvec = np.array([
        [np.deg2rad(tilt)],
        [0.0],
        [0.0],
    ])

    rotation, _ = cv2.Rodrigues(rvec)

    center = np.array([
        [96.0],
        [48.0],
        [0.0],
    ])

    tvec = np.array([
        [0.0],
        [0.0],
        [550.0],
    ]) - rotation @ center

    pose3d = BoardPose3D(
        rvec=rvec,
        tvec=tvec,
        reprojection_error_px=0.1,
    )

    board = np.array([
        [0, 0, 0],
        [192, 0, 0],
        [192, 96, 0],
        [0, 96, 0],
    ], dtype=np.float64)

    board_pixels = project_board_points(
        board, pose3d, camera
    )

    H, _ = cv2.findHomography(
        board_pixels, board[:, :2]
    )

    pose = BoardPose(
        H=H,
        markers=[0, 1, 2, 3],
    )

    theta = np.deg2rad(angle)

    R = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta), np.cos(theta)],
    ])

    corners = np.array([
        [-width / 2, -height / 2],
        [width / 2, -height / 2],
        [width / 2, height / 2],
        [-width / 2, height / 2],
    ])

    xy = corners @ R.T + np.array([96, 48])

    xyz = np.column_stack((
        xy,
        np.full(4, -19.2 * layer),
    ))

    pixels = project_board_points(
        xyz, pose3d, camera
    )

    apparent = cv2.perspectiveTransform(
        pixels.reshape(-1, 1, 2),
        H,
    ).reshape(-1, 2)

    polygon = np.array([
        grid.mm_to_px(x, y)
        for x, y in apparent
    ])

    polygon = np.round(
        polygon
    ).astype(np.int32)

    w, h = grid.size

    mask = np.zeros(
        (h, w), dtype=np.uint8
    )

    cv2.fillConvexPoly(mask, polygon, 1)

    frame = np.zeros(
        (h, w, 3), dtype=np.uint8
    )

    frame[mask > 0] = (0, 0, 255)

    region = ChangeRegion(
        mask=mask.astype(bool),
        bbox_mm=(
            float(apparent[:, 0].min()),
            float(apparent[:, 1].min()),
            float(apparent[:, 0].max()),
            float(apparent[:, 1].max()),
        ),
        area_mm2=float(
            mask.sum() / grid.px_per_mm ** 2
        ),
        touches_edge=False,
    )

    block = extract_geometry(
        frame, region, grid
    )

    return {
        "block": block,
        "grid": grid,
        "layer": layer,
        "pose": pose,
        "pose3d": pose3d,
        "camera": camera,
    }


def angle_error(actual, expected):
    return abs(
        (actual - expected + 90) % 180 - 90
    )


@pytest.mark.parametrize("layer", [1, 2])
def test_correct_area_and_size(layer):
    case = make_case(layer=layer)

    result = correct_block_geometry(**case)

    assert result.area_mm2 == pytest.approx(
        2048.0, rel=0.03
    )

    assert result.size_mm == pytest.approx(
        (64.0, 32.0), abs=1.0
    )

    raw_error = abs(
        case["block"].region.area_mm2 - 2048.0
    )

    corrected_error = abs(
        result.area_mm2 - 2048.0
    )

    assert corrected_error < raw_error


@pytest.mark.parametrize(
    "angle", [0, 30, 60, 90]
)
def test_correct_rotation(angle):
    case = make_case(
        layer=2,
        angle=angle,
        tilt=20,
    )

    result = correct_block_geometry(**case)

    assert result.angle_deg is not None

    assert angle_error(
        result.angle_deg, angle
    ) <= 2.0

    assert result.size_mm == pytest.approx(
        (64.0, 32.0), abs=1.0
    )


@pytest.mark.parametrize(
    "tilt", [10, 20, 30]
)
def test_correct_tilted_camera(tilt):
    case = make_case(
        layer=2,
        angle=30,
        tilt=tilt,
    )

    result = correct_block_geometry(**case)

    assert result.area_mm2 == pytest.approx(
        2048.0, rel=0.03
    )

    assert result.size_mm == pytest.approx(
        (64.0, 32.0), abs=1.0
    )

    assert result.angle_deg is not None

    assert angle_error(
        result.angle_deg, 30
    ) <= 2.0


def test_square_block_angle():
    case = make_case(
        layer=2,
        angle=30,
        tilt=20,
        width=32,
        height=32,
    )

    result = correct_block_geometry(**case)

    assert result.angle_deg is None

    assert result.size_mm == pytest.approx(
        (32.0, 32.0), abs=1.0
    )

    assert result.area_mm2 == pytest.approx(
        1024.0, rel=0.03
    )


def test_empty_mask():
    case = make_case()

    case["block"].region.mask[:] = False

    with pytest.raises(
        ValueError, match="Empty block contour"
    ):
        correct_block_geometry(**case)
