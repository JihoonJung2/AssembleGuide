"""2D assembly guidance overlay."""

from __future__ import annotations

import cv2
import numpy as np

from assembleguide.common.types import BoardPose
from assembleguide.common.design import Placement, STUD_MM


COLORS = {
    "R": (0, 0, 255),
    "B": (255, 0, 0),
    "Y": (0, 255, 255),
}


def project_points(
    points_mm: np.ndarray,
    pose: BoardPose,
) -> np.ndarray:
    """Convert board coordinates in mm to camera pixels."""

    if not pose.ok:
        raise ValueError("Board pose is unavailable")

    inverse_h = np.linalg.inv(pose.H)

    points = np.asarray(
        points_mm, dtype=np.float32
    ).reshape(-1, 1, 2)

    projected = cv2.perspectiveTransform(
        points, inverse_h
    )

    return projected.reshape(-1, 2)


def placement_polygon(
    placement: Placement,
    pose: BoardPose,
    stud_mm: float = STUD_MM,
) -> np.ndarray:
    """Project the target block footprint."""

    x0 = placement.x * stud_mm
    y0 = placement.y * stud_mm

    x1 = (placement.x + placement.sx) * stud_mm
    y1 = (placement.y + placement.sy) * stud_mm

    corners = np.array(
        [
            [x0, y0],
            [x1, y0],
            [x1, y1],
            [x0, y1],
        ],
        dtype=np.float32,
    )

    return project_points(corners, pose)


def draw(
    frame: np.ndarray,
    pose: BoardPose,
    placement: Placement | None,
    total_steps: int,
    status: str = "pending",
    alpha: float = 0.20,
    polygon_override: np.ndarray | None = None,
    projection_mode: str = "2D",
) -> np.ndarray:
    """Draw assembly guidance on the camera frame."""

    output = frame.copy()

    if not pose.ok or pose.stale:
        panel = np.full(
            (110, output.shape[1], 3),
            35,
            dtype=np.uint8,
        )

        cv2.putText(
            panel,
            "BOARD NOT TRACKED",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

        return np.vstack((panel, output))

    if placement is None:
        panel = np.full(
            (110, output.shape[1], 3),
            35,
            dtype=np.uint8,
        )

        cv2.putText(
            panel,
            "ASSEMBLY COMPLETE",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        return np.vstack((panel, output))

    if polygon_override is None:
        polygon = placement_polygon(
            placement, pose
        )
    else:
        polygon = polygon_override

    polygon = np.round(
        polygon
    ).astype(np.int32)

    color = COLORS.get(
        placement.block[0],
        (255, 255, 255),
    )

    overlay = output.copy()

    cv2.fillConvexPoly(
        overlay, polygon, color
    )

    output = cv2.addWeighted(
        overlay,
        alpha,
        output,
        1.0 - alpha,
        0,
    )

    # Dark outline for contrast.
    cv2.polylines(
        output,
        [polygon],
        True,
        (0, 0, 0),
        6,
        cv2.LINE_AA,
    )

    # Cyan target boundary.
    target_color = (255, 255, 0)

    cv2.polylines(
        output,
        [polygon],
        True,
        target_color,
        3,
        cv2.LINE_AA,
    )

    # Target label.
    label = "TARGET"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 2

    (tw, th), baseline = cv2.getTextSize(
        label, font, font_scale, thickness
    )

    frame_h, frame_w = output.shape[:2]

    if frame_w >= tw + 12 and frame_h >= th + baseline + 12:
        label_x = max(
            6,
            min(
                int(polygon[:, 0].min()),
                frame_w - tw - 6,
            ),
        )

        label_y = max(
            th + 6,
            min(
                int(polygon[:, 1].min()) - 10,
                frame_h - baseline - 6,
            ),
        )

        cv2.rectangle(
            output,
            (label_x - 4, label_y - th - 4),
            (label_x + tw + 4, label_y + baseline + 2),
            (20, 20, 20),
            -1,
        )

        cv2.putText(
            output,
            label,
            (label_x, label_y),
            font,
            font_scale,
            target_color,
            thickness,
            cv2.LINE_AA,
        )

    center = polygon.mean(axis=0).astype(int)

    cv2.drawMarker(
        output,
        (int(center[0]), int(center[1])),
        (255, 255, 255),
        cv2.MARKER_CROSS,
        16,
        2,
    )

    if status == "ok":
        status_color = (0, 255, 0)
    elif status == "error":
        status_color = (0, 0, 255)
    else:
        status_color = (0, 255, 255)

    panel = np.zeros(
        (110, output.shape[1], 3),
        dtype=np.uint8,
    )
    panel[:] = (35, 35, 35)

    lines = [
        f"STEP {placement.step}/{total_steps}  |  BLOCK: {placement.block}",
        f"LAYER: {placement.layer}  |  ROTATION: {placement.rot} deg",
        f"STATUS: {status.upper()}  |  BOARD: TRACKED | AR: {projection_mode}",
    ]

    for i, line in enumerate(lines):
        if i == 2:
            text_color = status_color
        else:
            text_color = (255, 255, 255)

        cv2.putText(
            panel,
            line,
            (15, 28 + i * 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            text_color,
            2,
            cv2.LINE_AA,
        )

    output = np.vstack((panel, output))

    return output
