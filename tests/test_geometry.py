import cv2
import numpy as np
import pytest

import assembleguide.geometry as geo

from assembleguide.common.types import BoardPose
from assembleguide.common.design import Placement
from assembleguide.board.pose import RectifyGrid
from assembleguide.board.pose3d import (
    CameraIntrinsics,
    BoardPose3D,
    project_board_points,
)
from assembleguide.change.block import observe_new_block
from assembleguide.layer.estimate import LayerConfig


def make_camera():
    return CameraIntrinsics(
        matrix=np.array([
            [800, 0, 320],
            [0, 800, 240],
            [0, 0, 1],
        ], dtype=np.float64),
        dist_coeffs=np.zeros(5),
    )


def make_pose3d():
    return BoardPose3D(
        rvec=np.zeros((3, 1)),
        tvec=np.array([
            [-96.0],
            [-48.0],
            [400.0],
        ]),
        markers=(0, 1, 2, 3),
        reprojection_error_px=0.1,
    )


def make_pose():
    camera = make_camera()
    pose3d = make_pose3d()

    points = np.array([
        [0, 0, 0],
        [192, 0, 0],
        [192, 96, 0],
        [0, 96, 0],
    ], dtype=np.float64)

    pixels = project_board_points(
        points, pose3d, camera
    )

    H, _ = cv2.findHomography(
        pixels, points[:, :2]
    )

    return BoardPose(
        H=H,
        markers=[0, 1, 2, 3],
    )


@pytest.mark.parametrize("layer", [1, 2])
def test_correct_center(layer):
    camera = make_camera()
    pose3d = make_pose3d()
    pose = make_pose()

    expected = (160.0, 64.0)

    point = np.array([
        [160.0, 64.0, -19.2 * layer]
    ])

    pixel = project_board_points(
        point, pose3d, camera
    )

    apparent = cv2.perspectiveTransform(
        pixel.reshape(-1, 1, 2),
        pose.H,
    ).reshape(-1, 2)[0]

    corrected = geo.correct_center(
        tuple(apparent),
        layer,
        pose,
        pose3d,
        camera,
    )

    assert np.allclose(
        corrected, expected, atol=0.01
    )


@pytest.fixture
def scene(monkeypatch):
    grid = RectifyGrid()

    ref_top = np.zeros(
        (576, 960, 3), dtype=np.uint8
    )

    ref_top[:] = (0, 150, 0)

    cur_top = ref_top.copy()

    cur_top[160:288, 224:480] = (
        0, 0, 255
    )

    block = observe_new_block(
        ref_top, cur_top, grid
    )

    assert block is not None

    ref_side = np.zeros(
        (400, 640, 3), dtype=np.uint8
    )

    cur_side = ref_side.copy()

    cur_side[204:300, 200:360] = (
        0, 0, 255
    )

    cfg = LayerConfig(
        base_y=300,
        px_per_mm=5,
    )

    monkeypatch.setattr(
        geo, "estimate_pose",
        lambda frame: make_pose(),
    )

    monkeypatch.setattr(
        geo, "rectify",
        lambda frame, pose, grid: frame,
    )

    monkeypatch.setattr(
        geo, "estimate_pose3d",
        lambda frame, camera: make_pose3d(),
    )

    return {
        "ref_top": ref_top,
        "cur_top": cur_top,
        "ref_side": ref_side,
        "cur_side": cur_side,
        "layer_cfg": cfg,
        "camera": make_camera(),
        "grid": grid,
    }


def test_board_not_tracked(scene, monkeypatch):
    monkeypatch.setattr(
        geo, "estimate_pose",
        lambda frame: BoardPose(H=None),
    )

    result = geo.observe_geometry(**scene)

    assert not result.ok
    assert result.reason == "board_not_tracked"


def test_no_new_block(scene):
    scene["cur_top"] = scene["ref_top"].copy()

    result = geo.observe_geometry(**scene)

    assert not result.ok
    assert result.reason == "no_new_block"


def test_layer_unknown(scene):
    scene["cur_side"] = scene["ref_side"].copy()

    result = geo.observe_geometry(**scene)

    assert not result.ok
    assert result.layer is None
    assert result.reason == "layer_unknown"


def test_camera_not_calibrated(scene):
    scene["camera"] = None

    result = geo.observe_geometry(**scene)

    assert not result.ok
    assert result.layer == 1
    assert result.center_mm is None
    assert result.reason == "camera_not_calibrated"


def test_pose3d_unavailable(scene, monkeypatch):
    monkeypatch.setattr(
        geo, "estimate_pose3d",
        lambda frame, camera: BoardPose3D(),
    )

    result = geo.observe_geometry(**scene)

    assert not result.ok
    assert result.reason == "pose3d_unavailable"


def test_pose3d_unreliable(scene, monkeypatch):
    pose3d = make_pose3d()
    pose3d.reprojection_error_px = 5.0

    monkeypatch.setattr(
        geo, "estimate_pose3d",
        lambda frame, camera: pose3d,
    )

    result = geo.observe_geometry(**scene)

    assert not result.ok
    assert result.reason == "pose3d_unreliable"


def test_geometry_ok(scene):
    result = geo.observe_geometry(**scene)

    assert result.ok
    assert result.reason == "ok"
    assert result.layer == 1
    assert result.center_mm is not None
    assert np.all(np.isfinite(result.center_mm))
    assert result.angle_deg == pytest.approx(0.0)
    assert result.area_mm2 > 0
    assert result.crop is not None
    assert result.crop.ndim == 3


def test_render_guidance(scene):
    result = geo.observe_geometry(**scene)

    placement = Placement(
        step=1,
        block="R2x4",
        x=1,
        y=1,
        sx=4,
        sy=2,
        rot=0,
        layer=1,
    )

    frame = np.zeros(
        (480, 640, 3), dtype=np.uint8
    )

    output = geo.render_guidance(
        frame,
        result,
        placement,
        total_steps=5,
    )

    assert output.shape == (590, 640, 3)
    assert np.count_nonzero(output) > 0
    assert np.count_nonzero(frame) == 0
