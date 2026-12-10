"""Visual comparison of board height correction."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from assembleguide.board.pose import RectifyGrid
from assembleguide.board.pose3d import (
    BoardPose3D,
    CameraIntrinsics,
    layer_top_height,
    pixel_to_board,
    project_board_points,
)


def make_camera():
    return CameraIntrinsics(
        matrix=np.array(
            [
                [900, 0, 640],
                [0, 900, 360],
                [0, 0, 1],
            ],
            dtype=np.float64,
        ),
        dist_coeffs=np.zeros(5),
    )


def make_pose(tilted=False):
    if tilted:
        rvec = np.array(
            [
                [0.15],
                [-0.12],
                [0.05],
            ]
        )
    else:
        rvec = np.zeros((3, 1))

    return BoardPose3D(
        rvec=rvec,
        tvec=np.array(
            [
                [-96.0],
                [-48.0],
                [350.0],
            ]
        ),
    )


def make_board(grid):
    width, height = grid.size

    frame = np.full(
        (height, width, 3),
        220,
        dtype=np.uint8,
    )

    pw, ph = grid.plate_mm

    u0, v0 = map(round, grid.mm_to_px(0, 0))

    u1, v1 = map(round, grid.mm_to_px(pw, ph))

    frame[v0:v1, u0:u1] = (0, 130, 0)

    for x in range(13):
        u = round(grid.mm_to_px(x * 16, 0)[0])

        cv2.line(
            frame,
            (u, v0),
            (u, v1),
            (80, 170, 80),
            1,
        )

    for y in range(7):
        v = round(grid.mm_to_px(0, y * 16)[1])

        cv2.line(
            frame,
            (u0, v),
            (u1, v),
            (80, 170, 80),
            1,
        )

    return frame


def to_pixel(point, grid):
    return tuple(map(round, grid.mm_to_px(*point)))


def visualize(
    grid,
    actual,
    before,
    after,
    layer,
    height,
    error_before,
    error_after,
    name,
):
    frame = make_board(grid)

    x, y = actual

    p0 = to_pixel((x - 16, y - 16), grid)
    p1 = to_pixel((x + 16, y + 16), grid)

    cv2.rectangle(frame, p0, p1, (255, 0, 0), -1)

    p_actual = to_pixel(actual, grid)
    p_before = to_pixel(before, grid)
    p_after = to_pixel(after, grid)

    cv2.arrowedLine(
        frame,
        p_before,
        p_after,
        (0, 255, 255),
        2,
        tipLength=0.25,
    )

    cv2.circle(frame, p_actual, 13, (255, 255, 255), 2)

    cv2.circle(frame, p_before, 6, (0, 0, 255), -1)

    cv2.drawMarker(
        frame,
        p_after,
        (0, 255, 0),
        cv2.MARKER_CROSS,
        20,
        2,
    )

    panel = np.full(
        (150, frame.shape[1], 3),
        35,
        dtype=np.uint8,
    )

    lines = [
        (name.upper(), (255, 255, 255)),
        (
            f"LAYER: {layer} | HEIGHT: {height:.1f} mm",
            (255, 255, 255),
        ),
        (
            f"BEFORE ERROR: {error_before:.4f} mm",
            (0, 100, 255),
        ),
        (
            f"AFTER ERROR: {error_after:.4f} mm",
            (0, 255, 0),
        ),
    ]

    for i, (line, color) in enumerate(lines):
        cv2.putText(
            panel,
            line,
            (15, 28 + i * 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )

    return np.vstack((panel, frame))


def main():
    camera = make_camera()
    grid = RectifyGrid()

    actual = np.array([160.0, 64.0])

    cases = [
        ("layer1", 1, False),
        ("layer2", 2, False),
        ("tilted_layer1", 1, True),
        ("tilted_layer2", 2, True),
    ]

    output_dir = Path("results/board3d")
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, layer, tilted in cases:
        pose = make_pose(tilted)
        height = layer_top_height(layer)

        point = np.array([[actual[0], actual[1], -height]])

        pixel = project_board_points(point, pose, camera)[0]

        before = pixel_to_board(tuple(pixel), 0, pose, camera)

        after = pixel_to_board(tuple(pixel), height, pose, camera)

        error_before = np.linalg.norm(np.array(before) - actual)

        error_after = np.linalg.norm(np.array(after) - actual)

        output = visualize(
            grid,
            actual,
            before,
            after,
            layer,
            height,
            error_before,
            error_after,
            name,
        )

        path = output_dir / f"{name}.png"

        if not cv2.imwrite(str(path), output):
            raise RuntimeError(f"Save failed: {path}")

        print(f"\n[{name}]")
        print("Actual:", actual)
        print("Before:", before)
        print("After:", after)
        print(f"Before error: {error_before:.4f} mm")
        print(f"After error: {error_after:.4f} mm")
        print("[saved]", path)

    print("\nBoard 3D visual test complete")


if __name__ == "__main__":
    # 옵션 없음: --help 는 설명만 보여주고 끝냄 (실수로 실행돼 결과 파일을 쓰지 않게)
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
