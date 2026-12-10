"""Integration of board, change and layer geometry."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from assembleguide.ar.overlay import (
    draw,
    project_points,
)
from assembleguide.board.pose import (
    RectifyGrid,
    estimate_pose,
    rectify,
)
from assembleguide.board.pose3d import (
    BoardPose3D,
    CameraIntrinsics,
    estimate_pose3d,
    layer_top_height,
    pixel_to_board,
)
from assembleguide.change.block import (
    BlockObservation,
    observe_new_block,
)
from assembleguide.change.correction import (
    correct_block_geometry,
)
from assembleguide.common.design import Placement
from assembleguide.common.types import BoardPose
from assembleguide.layer.estimate import (
    LayerConfig,
    LayerResult,
    estimate_layer,
)


@dataclass
class GeometryObservation:
    pose: BoardPose
    pose3d: BoardPose3D | None = None
    block: BlockObservation | None = None
    layer_result: LayerResult | None = None
    corrected_center_mm: tuple[float, float] | None = None
    reason: str = "pending"
    corrected_area_mm2: float | None = None
    corrected_size_mm: tuple[float, float] | None = None
    corrected_angle_deg: float | None = None
    # resolve_layer 를 쓰면 여기에 최종 층과 이유 (layer_reason 이 비면 측면 결과 그대로)
    resolved_layer: int | None = None
    layer_reason: str = ""

    @property
    def ok(self) -> bool:
        return self.reason == "ok"

    @property
    def layer(self) -> int | None:
        if self.layer_reason:
            return self.resolved_layer

        if self.layer_result is None:
            return None

        return self.layer_result.layer

    @property
    def center_mm(self) -> tuple[float, float] | None:
        return self.corrected_center_mm

    @property
    def angle_deg(self) -> float | None:
        if self.block is None:
            return None

        return self.block.angle_deg

    @property
    def crop(self) -> np.ndarray | None:
        if self.block is None:
            return None

        return self.block.crop

    @property
    def area_mm2(self) -> float | None:
        if self.block is None:
            return None

        return self.block.region.area_mm2


def correct_center(
    center_mm: tuple[float, float],
    layer: int,
    pose: BoardPose,
    pose3d: BoardPose3D,
    camera: CameraIntrinsics,
    block_height_mm: float = 19.2,
    plate_surface_z_mm: float = 0.0,
) -> tuple[float, float]:
    """Correct a planar observation using measured layer."""

    if not pose.ok or pose.stale:
        raise ValueError("Board pose unavailable")

    if not pose3d.ok:
        raise ValueError("3D pose unavailable")

    points = np.array(
        [center_mm],
        dtype=np.float64,
    )

    pixel = project_points(points, pose)[0]

    height = layer_top_height(
        layer,
        block_height_mm,
        plate_surface_z_mm,
    )

    return pixel_to_board(
        tuple(pixel),
        height,
        pose3d,
        camera,
    )


def observe_geometry(
    ref_top: np.ndarray,
    cur_top: np.ndarray,
    ref_side: np.ndarray | None,
    cur_side: np.ndarray | None,
    layer_cfg: LayerConfig,
    camera: CameraIntrinsics | None = None,
    grid: RectifyGrid | None = None,
    side_roi: tuple[int, int, int, int] | None = None,
    plate_surface_z_mm: float = 0.0,
    max_reprojection_error_px: float = 2.0,
    resolve_layer: Callable[[BlockObservation, LayerResult], tuple[int | None, str]] | None = None,
    detect: Callable[[np.ndarray, np.ndarray], BlockObservation | None] | None = None,
) -> GeometryObservation:
    """Observe geometry from synchronized stable frames.

    resolve_layer: (상단 블록, 측면 결과) → (최종 층, 이유). None 이면 측면 결과만 쓴다.
    detect: (펴진 기준, 펴진 현재) → 새 블록. None 이면 observe_new_block (앱은 같은 색 적층 보조를 끼움)
    """

    if grid is None:
        grid = RectifyGrid()

    ref_pose = estimate_pose(ref_top)
    cur_pose = estimate_pose(cur_top)

    result = GeometryObservation(pose=cur_pose)

    if not ref_pose.ok or not cur_pose.ok:
        result.reason = "board_not_tracked"
        return result

    ref_rect = rectify(ref_top, ref_pose, grid)

    cur_rect = rectify(cur_top, cur_pose, grid)

    result.block = (
        detect(ref_rect, cur_rect)
        if detect is not None
        else observe_new_block(ref_rect, cur_rect, grid)
    )

    # 측면이 없으면(트랙 2 폰, 상단만) 측면 층 결과 없음 → resolve_layer 의 상단 겹침 규칙만
    if ref_side is None or cur_side is None:
        result.layer_result = None
    else:
        result.layer_result = estimate_layer(
            ref_side,
            cur_side,
            layer_cfg,
            roi=side_roi,
        )

    if result.block is None:
        if result.layer is not None:
            result.reason = "top_change_ambiguous"
        else:
            result.reason = "no_new_block"

        return result

    if resolve_layer is not None:
        result.resolved_layer, result.layer_reason = resolve_layer(
            result.block, result.layer_result
        )

    if result.layer is None:
        result.reason = "layer_unknown"
        return result

    if camera is None:
        result.reason = "camera_not_calibrated"
        return result

    result.pose3d = estimate_pose3d(cur_top, camera)

    if not result.pose3d.ok:
        result.reason = "pose3d_unavailable"
        return result

    error = result.pose3d.reprojection_error_px

    if error is None or not np.isfinite(error):
        result.reason = "pose3d_unreliable"
        return result

    if error > max_reprojection_error_px:
        result.reason = "pose3d_unreliable"
        return result

    try:
        result.corrected_center_mm = correct_center(
            result.block.center_mm,
            result.layer,
            cur_pose,
            result.pose3d,
            camera,
            layer_cfg.block_height_mm,
            plate_surface_z_mm,
        )
    except ValueError:
        result.reason = "correction_failed"
        return result

    try:
        corrected = correct_block_geometry(
            result.block,
            grid,
            result.layer,
            cur_pose,
            result.pose3d,
            camera,
            layer_cfg.block_height_mm,
            plate_surface_z_mm,
        )

        result.corrected_area_mm2 = corrected.area_mm2
        result.corrected_size_mm = corrected.size_mm
        result.corrected_angle_deg = corrected.angle_deg

    except ValueError:
        result.corrected_area_mm2 = None
        result.corrected_size_mm = None
        result.corrected_angle_deg = None

    result.reason = "ok"

    return result


def render_guidance(
    frame: np.ndarray,
    observation: GeometryObservation,
    placement: Placement | None,
    total_steps: int,
    status: str = "pending",
    camera: CameraIntrinsics | None = None,
    block_height_mm: float = 19.2,
    plate_surface_z_mm: float = 0.0,
    max_reprojection_error_px: float = 2.0,
) -> np.ndarray:
    """Render height-aware guidance with 2D fallback."""

    from assembleguide.ar.overlay3d import (
        placement_polygon_3d,
    )

    if not observation.ok:
        status = "pending"

    polygon = None
    projection_mode = "2D"

    if (
        camera is not None
        and placement is not None
        and observation.pose.ok
        and not observation.pose.stale
    ):
        pose3d = observation.pose3d

        if pose3d is None:
            pose3d = estimate_pose3d(frame, camera)

        error = pose3d.reprojection_error_px

        if (
            pose3d.ok
            and error is not None
            and np.isfinite(error)
            and error <= max_reprojection_error_px
        ):
            try:
                polygon = placement_polygon_3d(
                    placement,
                    pose3d,
                    camera,
                    block_height_mm=block_height_mm,
                    plate_surface_z_mm=plate_surface_z_mm,
                )

                projection_mode = "3D"

            except ValueError:
                polygon = None

    return draw(
        frame,
        observation.pose,
        placement,
        total_steps,
        status=status,
        polygon_override=polygon,
        projection_mode=projection_mode,
    )
