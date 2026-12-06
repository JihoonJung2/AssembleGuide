import numpy as np
import pytest

import assembleguide.geometry as geo

from assembleguide.common.design import Placement
from assembleguide.common.types import BoardPose

from assembleguide.board.pose3d import (
    CameraIntrinsics,
    BoardPose3D,
)

from assembleguide.ar.overlay import placement_polygon
from assembleguide.ar.overlay3d import placement_polygon_3d


def make_camera():
    return CameraIntrinsics(
        matrix=np.array([
            [900, 0, 640],
            [0, 900, 360],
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
            [450.0],
        ]),
        markers=(0, 1, 2, 3),
        reprojection_error_px=0.1,
    )


def make_pose():
    H = np.array([
        [0.5, 0, -224],
        [0, 0.5, -132],
        [0, 0, 1],
    ], dtype=np.float64)

    return BoardPose(
        H=H,
        markers=[0, 1, 2, 3],
    )


def make_placement(layer=1):
    return Placement(
        step=layer,
        block="R2x4",
        x=8,
        y=3,
        sx=4,
        sy=2,
        rot=0,
        layer=layer,
    )


@pytest.mark.parametrize("layer", [1, 2])
def test_height_projection(layer):
    polygon = placement_polygon_3d(
        make_placement(layer),
        make_pose3d(),
        make_camera(),
    )

    xy = np.array([
        [128, 48],
        [192, 48],
        [192, 80],
        [128, 80],
    ], dtype=np.float64)

    depth = 450.0 - 19.2 * layer

    expected = (
        (xy - np.array([96, 48]))
        * 900.0 / depth
        + np.array([640, 360])
    )

    assert polygon.shape == (4, 2)
    assert np.allclose(
        polygon, expected, atol=0.001
    )


def test_layer2_larger_projection():
    camera = make_camera()
    pose = make_pose3d()

    p1 = placement_polygon_3d(
        make_placement(1), pose, camera
    )

    p2 = placement_polygon_3d(
        make_placement(2), pose, camera
    )

    width1 = np.linalg.norm(p1[1] - p1[0])
    width2 = np.linalg.norm(p2[1] - p2[0])

    assert width2 > width1


def test_plate_offset():
    camera = make_camera()
    pose = make_pose3d()
    placement = make_placement()

    p1 = placement_polygon_3d(
        placement, pose, camera
    )

    p2 = placement_polygon_3d(
        placement, pose, camera,
        plate_surface_z_mm=5.0,
    )

    assert not np.allclose(p1, p2)


def test_missing_pose3d():
    with pytest.raises(ValueError):
        placement_polygon_3d(
            make_placement(),
            BoardPose3D(),
            make_camera(),
        )


def test_invalid_layer():
    with pytest.raises(ValueError):
        placement_polygon_3d(
            make_placement(3),
            make_pose3d(),
            make_camera(),
        )


@pytest.fixture
def render_scene(monkeypatch):
    captured = {}

    def fake_draw(frame, pose, placement,
                  total_steps, **kwargs):
        captured.update(kwargs)
        return frame.copy()

    monkeypatch.setattr(
        geo, "draw", fake_draw
    )

    observation = geo.GeometryObservation(
        pose=make_pose(),
        pose3d=make_pose3d(),
        reason="ok",
    )

    frame = np.zeros(
        (720, 1280, 3), dtype=np.uint8
    )

    return frame, observation, captured


def test_render_3d(render_scene):
    frame, observation, captured = render_scene

    geo.render_guidance(
        frame,
        observation,
        make_placement(2),
        total_steps=5,
        camera=make_camera(),
    )

    assert captured["projection_mode"] == "3D"
    assert captured["polygon_override"] is not None


def test_render_without_camera(render_scene):
    frame, observation, captured = render_scene

    geo.render_guidance(
        frame,
        observation,
        make_placement(),
        total_steps=5,
    )

    assert captured["projection_mode"] == "2D"
    assert captured["polygon_override"] is None


def test_render_unreliable_pose(render_scene):
    frame, observation, captured = render_scene

    observation.pose3d.reprojection_error_px = 5.0

    geo.render_guidance(
        frame,
        observation,
        make_placement(),
        total_steps=5,
        camera=make_camera(),
    )

    assert captured["projection_mode"] == "2D"
    assert captured["polygon_override"] is None


def test_render_before_placement(
    render_scene, monkeypatch
):
    frame, observation, captured = render_scene

    observation.reason = "no_new_block"
    observation.pose3d = None

    monkeypatch.setattr(
        geo, "estimate_pose3d",
        lambda frame, camera: make_pose3d(),
    )

    geo.render_guidance(
        frame,
        observation,
        make_placement(),
        total_steps=5,
        camera=make_camera(),
    )

    assert captured["projection_mode"] == "3D"
    assert captured["status"] == "pending"


def test_render_board_missing(render_scene):
    frame, observation, captured = render_scene

    observation.pose = BoardPose(H=None)
    observation.reason = "board_not_tracked"

    geo.render_guidance(
        frame,
        observation,
        make_placement(),
        total_steps=5,
        camera=make_camera(),
    )

    assert captured["projection_mode"] == "2D"
    assert captured["polygon_override"] is None
    assert captured["status"] == "pending"


def test_fallback_behind_camera(render_scene):
    frame, observation, captured = render_scene

    observation.pose3d.tvec[2, 0] = 10.0

    geo.render_guidance(
        frame,
        observation,
        make_placement(2),
        total_steps=5,
        camera=make_camera(),
    )

    assert captured["projection_mode"] == "2D"
    assert captured["polygon_override"] is None


def test_fallback_camera_plane(render_scene):
    frame, observation, captured = render_scene

    observation.pose3d.tvec[2, 0] = 19.2

    geo.render_guidance(
        frame,
        observation,
        make_placement(1),
        total_steps=5,
        camera=make_camera(),
    )

    assert captured["projection_mode"] == "2D"
    assert captured["polygon_override"] is None


def test_fallback_nan_rotation(render_scene):
    frame, observation, captured = render_scene

    observation.pose3d.rvec[0, 0] = np.nan

    geo.render_guidance(
        frame,
        observation,
        make_placement(),
        total_steps=5,
        camera=make_camera(),
    )

    assert captured["projection_mode"] == "2D"
    assert captured["polygon_override"] is None


def test_fallback_infinite_translation(render_scene):
    frame, observation, captured = render_scene

    observation.pose3d.tvec[2, 0] = np.inf

    geo.render_guidance(
        frame,
        observation,
        make_placement(),
        total_steps=5,
        camera=make_camera(),
    )

    assert captured["projection_mode"] == "2D"
    assert captured["polygon_override"] is None


def test_fallback_invalid_block_height(render_scene):
    frame, observation, captured = render_scene

    geo.render_guidance(
        frame,
        observation,
        make_placement(),
        total_steps=5,
        camera=make_camera(),
        block_height_mm=0.0,
    )

    assert captured["projection_mode"] == "2D"
    assert captured["polygon_override"] is None


def test_fallback_nan_reprojection_error(render_scene):
    frame, observation, captured = render_scene

    observation.pose3d.reprojection_error_px = np.nan

    geo.render_guidance(
        frame,
        observation,
        make_placement(),
        total_steps=5,
        camera=make_camera(),
    )

    assert captured["projection_mode"] == "2D"
    assert captured["polygon_override"] is None


def test_stale_board_blocks_3d(render_scene):
    frame, observation, captured = render_scene

    observation.pose.stale = True
    observation.reason = "board_not_tracked"

    geo.render_guidance(
        frame,
        observation,
        make_placement(),
        total_steps=5,
        camera=make_camera(),
    )

    assert captured["projection_mode"] == "2D"
    assert captured["polygon_override"] is None
    assert captured["status"] == "pending"


def test_valid_projection_after_safety_checks(render_scene):
    frame, observation, captured = render_scene

    geo.render_guidance(
        frame,
        observation,
        make_placement(2),
        total_steps=5,
        camera=make_camera(),
    )

    assert captured["projection_mode"] == "3D"

    polygon = captured["polygon_override"]

    assert polygon is not None
    assert polygon.shape == (4, 2)
    assert np.all(np.isfinite(polygon))


def test_real_render_after_projection_failure():
    frame = np.zeros(
        (720, 1280, 3), dtype=np.uint8
    )

    pose3d = make_pose3d()
    pose3d.tvec[2, 0] = 10.0

    observation = geo.GeometryObservation(
        pose=make_pose(),
        pose3d=pose3d,
        reason="ok",
    )

    result = geo.render_guidance(
        frame,
        observation,
        make_placement(2),
        total_steps=5,
        camera=make_camera(),
    )

    assert isinstance(result, np.ndarray)
    assert result.dtype == np.uint8
    assert result.shape[0] >= frame.shape[0]
    assert result.shape[1] == frame.shape[1]
    assert result.shape[2] == 3
    assert np.any(result != 0)
    assert np.all(frame == 0)
