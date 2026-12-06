import numpy as np
import pytest

from assembleguide.board.pose3d import (
    CameraIntrinsics,
    BoardPose3D,
    project_board_points,
    pixel_to_board,
    layer_top_height,
)


def make_camera():
    return CameraIntrinsics(
        matrix=np.array([
            [900.0, 0.0, 640.0],
            [0.0, 900.0, 360.0],
            [0.0, 0.0, 1.0],
        ]),
        dist_coeffs=np.zeros(5),
    )


def make_pose():
    return BoardPose3D(
        rvec=np.zeros((3, 1)),
        tvec=np.array([
            [0.0],
            [0.0],
            [350.0],
        ]),
    )


def test_valid_projection():
    points = np.array([
        [0.0, 0.0, 0.0],
    ])

    result = project_board_points(
        points, make_pose(), make_camera()
    )

    np.testing.assert_allclose(
        result, [[640.0, 360.0]]
    )


def test_point_behind_camera():
    points = np.array([
        [0.0, 0.0, -400.0],
    ])

    with pytest.raises(ValueError):
        project_board_points(
            points, make_pose(), make_camera()
        )


def test_point_on_camera_plane():
    points = np.array([
        [0.0, 0.0, -350.0],
    ])

    with pytest.raises(ValueError):
        project_board_points(
            points, make_pose(), make_camera()
        )


def test_mixed_valid_invalid_points():
    points = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, -400.0],
    ])

    with pytest.raises(ValueError):
        project_board_points(
            points, make_pose(), make_camera()
        )


def test_empty_points():
    points = np.empty((0, 3))

    with pytest.raises(ValueError):
        project_board_points(
            points, make_pose(), make_camera()
        )


def test_nan_point():
    points = np.array([
        [np.nan, 0.0, 0.0],
    ])

    with pytest.raises(ValueError):
        project_board_points(
            points, make_pose(), make_camera()
        )


def test_infinite_point():
    points = np.array([
        [0.0, np.inf, 0.0],
    ])

    with pytest.raises(ValueError):
        project_board_points(
            points, make_pose(), make_camera()
        )


def test_invalid_rotation():
    pose = make_pose()
    pose.rvec[0, 0] = np.nan

    with pytest.raises(ValueError):
        project_board_points(
            [[0.0, 0.0, 0.0]],
            pose,
            make_camera(),
        )


def test_invalid_translation():
    pose = make_pose()
    pose.tvec[2, 0] = np.inf

    with pytest.raises(ValueError):
        project_board_points(
            [[0.0, 0.0, 0.0]],
            pose,
            make_camera(),
        )


def test_invalid_pixel():
    with pytest.raises(ValueError):
        pixel_to_board(
            (np.nan, 360.0),
            19.2,
            make_pose(),
            make_camera(),
        )


def test_invalid_height():
    with pytest.raises(ValueError):
        pixel_to_board(
            (640.0, 360.0),
            np.inf,
            make_pose(),
            make_camera(),
        )


def test_negative_height():
    with pytest.raises(ValueError):
        pixel_to_board(
            (640.0, 360.0),
            -19.2,
            make_pose(),
            make_camera(),
        )


def test_intersection_behind_camera():
    with pytest.raises(ValueError):
        pixel_to_board(
            (640.0, 360.0),
            400.0,
            make_pose(),
            make_camera(),
        )


def test_zero_block_height():
    with pytest.raises(ValueError):
        layer_top_height(
            1, block_height_mm=0.0
        )


def test_negative_block_height():
    with pytest.raises(ValueError):
        layer_top_height(
            1, block_height_mm=-19.2
        )


def test_nan_block_height():
    with pytest.raises(ValueError):
        layer_top_height(
            1, block_height_mm=np.nan
        )


def test_invalid_plate_height():
    with pytest.raises(ValueError):
        layer_top_height(
            2, plate_surface_z_mm=np.inf
        )
