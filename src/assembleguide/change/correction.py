"""Height-aware correction of block geometry."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from assembleguide.ar.overlay import project_points
from assembleguide.board.pose import RectifyGrid
from assembleguide.board.pose3d import (
    BoardPose3D,
    CameraIntrinsics,
    layer_top_height,
    pixel_to_board,
)
from assembleguide.change.block import BlockObservation
from assembleguide.common.types import BoardPose


@dataclass
class CorrectedGeometry:
    area_mm2: float
    size_mm: tuple[float, float]
    angle_deg: float | None


def correct_block_geometry(
    block: BlockObservation,
    grid: RectifyGrid,
    layer: int,
    pose: BoardPose,
    pose3d: BoardPose3D,
    camera: CameraIntrinsics,
    block_height_mm: float = 19.2,
    plate_surface_z_mm: float = 0.0,
    square_ratio: float = 1.15,
) -> CorrectedGeometry:
    """Correct detected contours at the measured height."""

    if not pose.ok or pose.stale:
        raise ValueError("Board pose unavailable")

    if not pose3d.ok:
        raise ValueError("3D pose unavailable")

    mask = block.region.mask.astype(np.uint8)

    contours, hierarchy = cv2.findContours(
        mask,
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours or hierarchy is None:
        raise ValueError("Empty block contour")

    height = layer_top_height(
        layer,
        block_height_mm,
        plate_surface_z_mm,
    )

    corrected_contours = []
    total_area = 0.0

    for i, contour in enumerate(contours):
        points = contour.reshape(-1, 2)

        if len(points) < 3:
            continue

        points_mm = np.array(
            [grid.px_to_mm(float(x), float(y)) for x, y in points], dtype=np.float64
        )

        pixels = project_points(points_mm, pose)

        corrected = np.array(
            [
                pixel_to_board(
                    tuple(pixel),
                    height,
                    pose3d,
                    camera,
                )
                for pixel in pixels
            ],
            dtype=np.float32,
        )

        if not np.all(np.isfinite(corrected)):
            raise ValueError("Invalid corrected contour")

        area = cv2.contourArea(corrected)

        parent = hierarchy[0, i, 3]

        if parent == -1:
            total_area += area
            corrected_contours.append(corrected)
        else:
            total_area -= area

    if not corrected_contours:
        raise ValueError("No valid corrected contours")

    if not np.isfinite(total_area) or total_area <= 0:
        raise ValueError("Invalid corrected area")

    all_points = np.concatenate(
        corrected_contours,
        axis=0,
    )

    rect = cv2.minAreaRect(all_points)

    _, (w, h), angle = rect

    if w >= h:
        long_mm = w
        short_mm = h
    else:
        long_mm = h
        short_mm = w
        angle += 90

    if short_mm <= 0:
        raise ValueError("Invalid corrected size")

    if long_mm / short_mm < square_ratio:
        angle_deg = None
    else:
        angle_deg = float(angle % 180)

    return CorrectedGeometry(
        area_mm2=float(total_area),
        size_mm=(
            float(long_mm),
            float(short_mm),
        ),
        angle_deg=angle_deg,
    )
