import numpy as np
import pytest

from assembleguide.board.pose3d import (
    CameraIntrinsics,
    BoardPose3D,
    solve_board_pose,
    estimate_pose3d,
    project_board_points,
    pixel_to_board,
    layer_top_height,
)


def make_camera():
    return CameraIntrinsics(
        matrix=np.array([
            [900, 0, 640],
            [0, 900, 360],
            [0, 0, 1],
        ], dtype=np.float64),
        dist_coeffs=np.zeros(5),
    )


def make_pose():
    return BoardPose3D(
        rvec=np.zeros((3, 1)),
        tvec=np.array([
            [-96.0],
            [-48.0],
            [350.0],
        ]),
    )


def make_points():
    return np.array([
        [0, 0, 0],
        [192, 0, 0],
        [192, 96, 0],
        [0, 96, 0],
        [48, 32, 0],
        [144, 64, 0],
        [96, 16, 0],
        [32, 80, 0],
    ], dtype=np.float64)


def test_layer_height():
    assert layer_top_height(1) == pytest.approx(19.2)
    assert layer_top_height(2) == pytest.approx(38.4)


def test_plate_offset():
    assert layer_top_height(
        1, plate_surface_z_mm=5
    ) == pytest.approx(24.2)

    assert layer_top_height(
        2, plate_surface_z_mm=5
    ) == pytest.approx(43.4)


def test_invalid_layer():
    with pytest.raises(ValueError):
        layer_top_height(3)


def test_solve_pnp():
    camera = make_camera()
    actual_pose = make_pose()
    points = make_points()

    pixels = project_board_points(
        points, actual_pose, camera
    )

    estimated = solve_board_pose(
        points, pixels, camera
    )

    assert estimated.ok

    assert estimated.reprojection_error_px < 0.001

    assert np.allclose(
        estimated.rvec,
        actual_pose.rvec,
        atol=0.001,
    )

    assert np.allclose(
        estimated.tvec,
        actual_pose.tvec,
        atol=0.001,
    )


def test_plane_projection():
    camera = make_camera()
    pose = make_pose()

    point = np.array([
        [64.0, 32.0, 0.0]
    ])

    pixel = project_board_points(
        point, pose, camera
    )[0]

    result = pixel_to_board(
        tuple(pixel), 0, pose, camera
    )

    assert result == pytest.approx(
        (64.0, 32.0), abs=0.001
    )


def check_correction(layer):
    camera = make_camera()
    pose = make_pose()

    height = layer_top_height(layer)

    actual = np.array([160.0, 64.0])

    point = np.array([
        [actual[0], actual[1], -height]
    ])

    pixel = project_board_points(
        point, pose, camera
    )[0]

    before = pixel_to_board(
        tuple(pixel), 0, pose, camera
    )

    after = pixel_to_board(
        tuple(pixel), height, pose, camera
    )

    error_before = np.linalg.norm(
        np.array(before) - actual
    )

    error_after = np.linalg.norm(
        np.array(after) - actual
    )

    assert error_before > 1.0
    assert error_after < 0.001

    return error_before, error_after


def test_layer1_correction():
    check_correction(1)


def test_layer2_correction():
    before, after = check_correction(2)

    assert before > 4.0
    assert after < 0.001


def test_tilted_camera():
    camera = make_camera()

    actual_pose = BoardPose3D(
        rvec=np.array([
            [0.15],
            [-0.12],
            [0.05],
        ]),
        tvec=np.array([
            [-96.0],
            [-48.0],
            [350.0],
        ]),
    )

    points = make_points()

    pixels = project_board_points(
        points, actual_pose, camera
    )

    pose = solve_board_pose(
        points, pixels, camera
    )

    assert pose.ok

    height = layer_top_height(2)

    point = np.array([
        [160.0, 64.0, -height]
    ])

    pixel = project_board_points(
        point, actual_pose, camera
    )[0]

    result = pixel_to_board(
        tuple(pixel), height, pose, camera
    )

    assert result == pytest.approx(
        (160.0, 64.0), abs=0.001
    )


def test_lens_distortion():
    camera = make_camera()

    camera.dist_coeffs = np.array([
        0.08,
        -0.03,
        0.001,
        -0.001,
        0.0,
    ])

    pose = make_pose()

    height = layer_top_height(2)

    point = np.array([
        [160.0, 64.0, -height]
    ])

    pixel = project_board_points(
        point, pose, camera
    )[0]

    result = pixel_to_board(
        tuple(pixel), height, pose, camera
    )

    assert result == pytest.approx(
        (160.0, 64.0), abs=0.001
    )


def test_missing_markers():
    camera = make_camera()

    frame = np.full(
        (720, 1280, 3),
        255,
        dtype=np.uint8,
    )

    pose = estimate_pose3d(
        frame, camera
    )

    assert not pose.ok
    assert pose.markers == ()
