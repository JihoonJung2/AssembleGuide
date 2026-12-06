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


@pytest.mark.parametrize("marker_ids", [
    [0, 1, 2],
    [0, 1, 3],
    [0, 2, 3],
    [1, 2, 3],
])
def test_three_marker_combinations(marker_ids):
    camera = make_camera()
    actual = make_pose()

    frame = make_marker_frame(
        camera, actual, marker_ids
    )

    estimated = estimate_pose3d(
        frame, camera
    )

    assert estimated.ok
    assert estimated.markers == tuple(marker_ids)
    assert estimated.reprojection_error_px < 2.0


@pytest.mark.parametrize("marker_ids", [
    [0, 1],
    [0, 2],
    [0, 3],
    [1, 2],
    [1, 3],
    [2, 3],
])
def test_two_marker_combinations(marker_ids):
    camera = make_camera()
    actual = make_pose()

    frame = make_marker_frame(
        camera, actual, marker_ids
    )

    estimated = estimate_pose3d(
        frame, camera
    )

    assert estimated.ok
    assert estimated.markers == tuple(marker_ids)
    assert estimated.reprojection_error_px < 2.0


def test_all_markers_hidden():
    camera = make_camera()

    frame = make_marker_frame(
        camera, make_pose(), []
    )

    estimated = estimate_pose3d(
        frame, camera
    )

    assert not estimated.ok
    assert estimated.markers == ()


def make_tilted_pose(angle_deg):
    angle_rad = np.deg2rad(angle_deg)

    rvec = np.array([
        [angle_rad],
        [0.0],
        [0.0],
    ])

    rotation, _ = cv2.Rodrigues(rvec)

    center = np.array([
        [96.0],
        [48.0],
        [0.0],
    ])

    camera_center = np.array([
        [0.0],
        [0.0],
        [550.0],
    ])

    tvec = camera_center - rotation @ center

    return BoardPose3D(
        rvec=rvec,
        tvec=tvec,
    )


@pytest.mark.parametrize(
    "angle_deg", [0, 10, 20, 30, 40]
)
def test_tilted_board_detection(angle_deg):
    camera = make_camera()
    actual = make_tilted_pose(angle_deg)

    frame = make_marker_frame(
        camera, actual, [0, 1, 2, 3]
    )

    estimated = estimate_pose3d(
        frame, camera
    )

    assert estimated.ok
    assert estimated.markers == (0, 1, 2, 3)
    assert estimated.reprojection_error_px < 2.0


@pytest.mark.parametrize(
    "angle_deg", [0, 10, 20, 30, 40]
)
@pytest.mark.parametrize("layer", [1, 2])
def test_tilted_height_correction(
    angle_deg, layer
):
    camera = make_camera()
    actual = make_tilted_pose(angle_deg)

    frame = make_marker_frame(
        camera, actual, [0, 1, 2, 3]
    )

    estimated = estimate_pose3d(
        frame, camera
    )

    assert estimated.ok

    height = layer_top_height(layer)

    target = np.array([160.0, 64.0])

    xyz = np.array([
        [target[0], target[1], -height]
    ])

    pixel = project_board_points(
        xyz, actual, camera
    )[0]

    corrected = pixel_to_board(
        tuple(pixel),
        height,
        estimated,
        camera,
    )

    error = np.linalg.norm(
        np.array(corrected) - target
    )

    assert error < 2.0, (
        f"Angle={angle_deg}, "
        f"layer={layer}, "
        f"error={error:.3f} mm"
    )


@pytest.mark.parametrize("angle_deg", [20, 40])
@pytest.mark.parametrize("marker_ids", [
    [0, 2],
    [0, 1, 3],
])
def test_tilt_with_marker_occlusion(
    angle_deg, marker_ids
):
    camera = make_camera()
    actual = make_tilted_pose(angle_deg)

    frame = make_marker_frame(
        camera, actual, marker_ids
    )

    estimated = estimate_pose3d(
        frame, camera
    )

    assert estimated.ok
    assert estimated.markers == tuple(marker_ids)
    assert estimated.reprojection_error_px < 2.0

    for layer in [1, 2]:
        height = layer_top_height(layer)

        xyz = np.array([
            [160.0, 64.0, -height]
        ])

        pixel = project_board_points(
            xyz, actual, camera
        )[0]

        corrected = pixel_to_board(
            tuple(pixel),
            height,
            estimated,
            camera,
        )

        error = np.linalg.norm(
            np.array(corrected)
            - np.array([160.0, 64.0])
        )

        assert error < 3.0, (
            f"Angle={angle_deg}, "
            f"markers={marker_ids}, "
            f"layer={layer}, "
            f"error={error:.3f} mm"
        )
