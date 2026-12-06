"""Calibrated 3D board pose and height correction."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from assembleguide.board.pose import (
    load_board,
    _detector,
)


@dataclass
class CameraIntrinsics:
    matrix: np.ndarray
    dist_coeffs: np.ndarray


@dataclass
class BoardPose3D:
    rvec: np.ndarray | None = None
    tvec: np.ndarray | None = None
    markers: tuple[int, ...] = ()
    reprojection_error_px: float | None = None

    @property
    def ok(self) -> bool:
        return (
            self.rvec is not None
            and self.tvec is not None
        )


def solve_board_pose(
    object_points: np.ndarray,
    image_points: np.ndarray,
    camera: CameraIntrinsics,
) -> BoardPose3D:
    """Estimate board-to-camera rotation and translation."""

    obj = np.asarray(
        object_points, dtype=np.float64
    ).reshape(-1, 3)

    img = np.asarray(
        image_points, dtype=np.float64
    ).reshape(-1, 2)

    if len(obj) != len(img):
        raise ValueError("Point counts must match")

    if len(obj) < 4:
        return BoardPose3D()

    success, rvec, tvec = cv2.solvePnP(
        obj,
        img,
        camera.matrix,
        camera.dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )

    if not success:
        return BoardPose3D()

    rotation, _ = cv2.Rodrigues(rvec)

    camera_points = (
        rotation @ obj.T + tvec.reshape(3, 1)
    )

    if np.any(camera_points[2] <= 0):
        return BoardPose3D()

    projected, _ = cv2.projectPoints(
        obj,
        rvec,
        tvec,
        camera.matrix,
        camera.dist_coeffs,
    )

    projected = projected.reshape(-1, 2)

    error = projected - img

    rmse = np.sqrt(
        np.mean(np.sum(error ** 2, axis=1))
    )

    return BoardPose3D(
        rvec=rvec,
        tvec=tvec,
        reprojection_error_px=float(rmse),
    )


def estimate_pose3d(
    frame: np.ndarray,
    camera: CameraIntrinsics,
    min_markers: int = 2,
    pad_px: int = 40,
    board_path: str = "configs/board.yaml",
) -> BoardPose3D:
    """Detect ArUco markers and estimate 3D board pose."""

    board = load_board(board_path)

    if frame.ndim == 2:
        gray = frame
    else:
        gray = cv2.cvtColor(
            frame, cv2.COLOR_BGR2GRAY
        )

    if pad_px:
        gray = cv2.copyMakeBorder(
            gray,
            pad_px,
            pad_px,
            pad_px,
            pad_px,
            cv2.BORDER_CONSTANT,
            value=255,
        )

    detector = _detector(
        board["aruco"]["dict"]
    )

    corners, ids, _ = detector.detectMarkers(gray)

    found = []
    object_points = []
    image_points = []

    if ids is not None:
        for corner, marker_id in zip(
            corners, ids.ravel(), strict=True
        ):
            marker_id = int(marker_id)

            if marker_id not in board["marker_corners_mm"]:
                continue

            if marker_id in found:
                continue

            xy = board["marker_corners_mm"][marker_id]

            xyz = np.column_stack(
                (xy, np.zeros(len(xy)))
            )

            object_points.append(xyz)

            image_points.append(
                corner[0] - pad_px
            )

            found.append(marker_id)

    if len(found) < min_markers:
        return BoardPose3D(
            markers=tuple(sorted(found))
        )

    result = solve_board_pose(
        np.concatenate(object_points),
        np.concatenate(image_points),
        camera,
    )

    result.markers = tuple(sorted(found))

    return result


def project_board_points(
    points_xyz: np.ndarray,
    pose: BoardPose3D,
    camera: CameraIntrinsics,
) -> np.ndarray:
    """Project 3D board points into image pixels."""

    if not pose.ok:
        raise ValueError("3D board pose unavailable")

    points = np.asarray(
        points_xyz, dtype=np.float64
    ).reshape(-1, 3)

    if len(points) == 0:
        raise ValueError("No points to project")

    if not np.all(np.isfinite(points)):
        raise ValueError("Invalid 3D points")

    if not np.all(np.isfinite(pose.rvec)):
        raise ValueError("Invalid rotation")

    if not np.all(np.isfinite(pose.tvec)):
        raise ValueError("Invalid translation")

    rotation, _ = cv2.Rodrigues(pose.rvec)

    camera_points = (
        rotation @ points.T
        + pose.tvec.reshape(3, 1)
    )

    if not np.all(np.isfinite(camera_points)):
        raise ValueError("Invalid camera points")

    if np.any(camera_points[2] <= 1e-6):
        raise ValueError("Point behind or on camera plane")

    projected, _ = cv2.projectPoints(
        points,
        pose.rvec,
        pose.tvec,
        camera.matrix,
        camera.dist_coeffs,
    )

    projected = projected.reshape(-1, 2)

    if not np.all(np.isfinite(projected)):
        raise ValueError("Invalid projection")

    return projected


def pixel_to_board(
    pixel_xy: tuple[float, float],
    height_mm: float,
    pose: BoardPose3D,
    camera: CameraIntrinsics,
) -> tuple[float, float]:
    """Intersect a camera ray with a constant-height plane.

    Board X points right and Y points down.
    Positive physical height corresponds to negative Z.
    """

    if not pose.ok:
        raise ValueError("3D board pose unavailable")

    if not np.isfinite(height_mm):
        raise ValueError("Invalid height")

    if height_mm < 0:
        raise ValueError("Height must be non-negative")

    if not np.all(np.isfinite(pixel_xy)):
        raise ValueError("Invalid pixel coordinates")

    if not np.all(np.isfinite(pose.rvec)):
        raise ValueError("Invalid rotation")

    if not np.all(np.isfinite(pose.tvec)):
        raise ValueError("Invalid translation")

    pixel = np.asarray(
        pixel_xy, dtype=np.float64
    ).reshape(1, 1, 2)

    normalized = cv2.undistortPoints(
        pixel,
        camera.matrix,
        camera.dist_coeffs,
    ).reshape(2)

    ray_camera = np.array([
        normalized[0],
        normalized[1],
        1.0,
    ])

    rotation, _ = cv2.Rodrigues(
        pose.rvec
    )

    origin = (
        -rotation.T @ pose.tvec.reshape(3)
    )

    direction = rotation.T @ ray_camera

    if abs(direction[2]) < 1e-9:
        raise ValueError("Ray parallel to board")

    target_z = -height_mm

    scale = (
        target_z - origin[2]
    ) / direction[2]

    if scale <= 0:
        raise ValueError("Intersection behind camera")

    point = origin + scale * direction

    if not np.all(np.isfinite(point)):
        raise ValueError("Invalid board intersection")

    return (
        float(point[0]),
        float(point[1]),
    )


def layer_top_height(
    layer: int,
    block_height_mm: float = 19.2,
    plate_surface_z_mm: float = 0.0,
) -> float:
    """Height above the marker reference plane."""

    if layer not in (1, 2):
        raise ValueError("Unsupported layer")

    if not np.isfinite(block_height_mm):
        raise ValueError("Invalid block height")

    if block_height_mm <= 0:
        raise ValueError("Block height must be positive")

    if not np.isfinite(plate_surface_z_mm):
        raise ValueError("Invalid plate surface height")

    return (
        plate_surface_z_mm
        + layer * block_height_mm
    )
