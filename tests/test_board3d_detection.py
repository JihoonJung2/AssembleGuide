import cv2
import numpy as np
import pytest

from assembleguide.board.pose import load_board

from assembleguide.board.pose3d import (
    CameraIntrinsics,
    BoardPose3D,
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
            [450.0],
        ]),
    )


def make_marker_frame(
    camera, pose, marker_ids
):
    board = load_board()

    dictionary = cv2.aruco.getPredefinedDictionary(
        getattr(cv2.aruco, board["aruco"]["dict"])
    )

    frame = np.full(
        (720, 1280),
        255,
        dtype=np.uint8,
    )

    size = 200

    source = np.float32([
        [0, 0],
        [size - 1, 0],
        [size - 1, size - 1],
        [0, size - 1],
    ])

    for marker_id in marker_ids:
        marker = cv2.aruco.generateImageMarker(
            dictionary,
            marker_id,
            size,
        )

        xy = board["marker_corners_mm"][marker_id]

        xyz = np.column_stack(
            (xy, np.zeros(len(xy)))
        )

        pixels = project_board_points(
            xyz, pose, camera
        ).astype(np.float32)

        transform = cv2.getPerspectiveTransform(
            source, pixels
        )

        warped = cv2.warpPerspective(
            marker,
            transform,
            (1280, 720),
            flags=cv2.INTER_NEAREST,
            borderValue=255,
        )

        frame = np.minimum(frame, warped)

    return cv2.cvtColor(
        frame, cv2.COLOR_GRAY2BGR
    )


def test_four_markers():
    camera = make_camera()
    actual = make_pose()

    frame = make_marker_frame(
        camera, actual, [0, 1, 2, 3]
    )

    estimated = estimate_pose3d(
        frame, camera
    )

    assert estimated.ok
    assert estimated.markers == (0, 1, 2, 3)
    assert estimated.reprojection_error_px < 2.0


def test_two_markers():
    camera = make_camera()
    actual = make_pose()

    frame = make_marker_frame(
        camera, actual, [0, 2]
    )

    estimated = estimate_pose3d(
        frame, camera
    )

    assert estimated.ok
    assert estimated.markers == (0, 2)
    assert estimated.reprojection_error_px < 2.0


def test_one_marker():
    camera = make_camera()
    actual = make_pose()

    frame = make_marker_frame(
        camera, actual, [0]
    )

    estimated = estimate_pose3d(
        frame, camera, min_markers=2
    )

    assert not estimated.ok
    assert estimated.markers == (0,)


def test_detected_pose_layer1():
    check_detected_pose(1)


def test_detected_pose_layer2():
    check_detected_pose(2)


def check_detected_pose(layer):
    camera = make_camera()
    actual = make_pose()

    frame = make_marker_frame(
        camera, actual, [0, 1, 2, 3]
    )

    estimated = estimate_pose3d(
        frame, camera
    )

    assert estimated.ok

    height = layer_top_height(layer)

    xyz = np.array([
        [160.0, 64.0, -height]
    ])

    pixel = project_board_points(
        xyz, actual, camera
    )[0]

    result = pixel_to_board(
        tuple(pixel),
        height,
        estimated,
        camera,
    )

    error = np.linalg.norm(
        np.array(result) - np.array([160, 64])
    )

    assert error < 1.0
