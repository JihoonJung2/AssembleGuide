"""Height-aware AR guidance projection."""

from __future__ import annotations

import numpy as np

from assembleguide.board.pose3d import (
    BoardPose3D,
    CameraIntrinsics,
    layer_top_height,
    project_board_points,
)
from assembleguide.common.design import STUD_MM, Placement


def placement_polygon_3d(
    placement: Placement,
    pose: BoardPose3D,
    camera: CameraIntrinsics,
    stud_mm: float = STUD_MM,
    block_height_mm: float = 19.2,
    plate_surface_z_mm: float = 0.0,
) -> np.ndarray:

    if not pose.ok:
        raise ValueError("3D pose unavailable")

    height = layer_top_height(
        placement.layer,
        block_height_mm,
        plate_surface_z_mm,
    )

    x0 = placement.x * stud_mm
    y0 = placement.y * stud_mm

    x1 = (placement.x + placement.sx) * stud_mm
    y1 = (placement.y + placement.sy) * stud_mm

    corners = np.array(
        [
            [x0, y0, -height],
            [x1, y0, -height],
            [x1, y1, -height],
            [x0, y1, -height],
        ],
        dtype=np.float64,
    )

    polygon = project_board_points(corners, pose, camera)

    if not np.all(np.isfinite(polygon)):
        raise ValueError("Invalid projection")

    return polygon
