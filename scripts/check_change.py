"""Visual test for new block detection."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from assembleguide.board.pose import RectifyGrid
from assembleguide.change.block import observe_new_block


def make_frame(grid):
    width, height = grid.size

    frame = np.full(
        (height, width, 3),
        220,
        dtype=np.uint8,
    )

    pw, ph = grid.plate_mm

    u0, v0 = map(round, grid.mm_to_px(0, 0))

    u1, v1 = map(round, grid.mm_to_px(pw, ph))

    frame[v0:v1, u0:u1] = (0, 150, 0)

    return frame


def add_block(frame, grid, x, y, w, h, color):
    output = frame.copy()

    u0, v0 = map(round, grid.mm_to_px(x, y))

    u1, v1 = map(round, grid.mm_to_px(x + w, y + h))

    output[v0:v1, u0:u1] = color

    return output


def visualize(frame, result, grid):
    output = frame.copy()

    panel = np.full(
        (110, output.shape[1], 3),
        35,
        dtype=np.uint8,
    )

    if result is None:
        lines = [
            "NO NEW BLOCK",
            "CENTER: N/A",
            "ANGLE: N/A",
        ]

        color = (0, 255, 255)

    else:
        x0, y0, x1, y1 = result.region.bbox_mm

        u0, v0 = map(round, grid.mm_to_px(x0, y0))

        u1, v1 = map(round, grid.mm_to_px(x1, y1))

        cv2.rectangle(
            output,
            (u0, v0),
            (u1 - 1, v1 - 1),
            (0, 255, 255),
            3,
        )

        cx, cy = result.center_mm

        u, v = map(round, grid.mm_to_px(cx, cy))

        cv2.drawMarker(
            output,
            (u, v),
            (255, 255, 255),
            cv2.MARKER_CROSS,
            20,
            2,
        )

        if result.angle_deg is None:
            angle_text = "N/A"
        else:
            angle = result.angle_deg
            angle_text = f"{angle:.1f} deg"

            rad = np.deg2rad(angle)

            length = result.size_mm[0] * grid.px_per_mm / 2

            dx = round(length * np.cos(rad))
            dy = round(length * np.sin(rad))

            cv2.line(
                output,
                (u - dx, v - dy),
                (u + dx, v + dy),
                (255, 255, 255),
                2,
            )

        area = result.region.area_mm2

        lines = [
            "NEW BLOCK DETECTED",
            f"CENTER: ({cx:.1f}, {cy:.1f}) mm",
            f"ANGLE: {angle_text} | AREA: {area:.1f} mm2",
        ]

        color = (0, 255, 0)

    for i, line in enumerate(lines):
        cv2.putText(
            panel,
            line,
            (15, 28 + i * 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )

    return np.vstack((panel, output))


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Save failed: {path}")


def main():
    grid = RectifyGrid()

    empty = make_frame(grid)

    horizontal = add_block(
        empty,
        grid,
        32,
        16,
        64,
        32,
        (0, 0, 255),
    )

    vertical = add_block(
        empty,
        grid,
        32,
        16,
        32,
        64,
        (255, 0, 0),
    )

    existing = add_block(
        empty,
        grid,
        0,
        0,
        128,
        32,
        (0, 255, 255),
    )

    new_small = add_block(
        existing,
        grid,
        144,
        48,
        32,
        32,
        (255, 0, 0),
    )

    shadow = add_block(
        empty,
        grid,
        32,
        16,
        64,
        32,
        (0, 80, 0),
    )

    cases = [
        ("horizontal", empty, horizontal),
        ("vertical", empty, vertical),
        ("new_small", existing, new_small),
        ("no_change", existing, existing.copy()),
        ("removed", horizontal, empty),
        ("shadow", empty, shadow),
    ]

    output_dir = Path("results/change")
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, ref, cur in cases:
        result = observe_new_block(ref, cur, grid)

        output = visualize(cur, result, grid)

        path = output_dir / f"{name}.png"

        save_image(path, output)

        if result is None:
            print(f"[{name}] No new block")

        else:
            print(
                f"[{name}] "
                f"center={result.center_mm}, "
                f"angle={result.angle_deg}, "
                f"area={result.region.area_mm2:.1f}"
            )

            crop_bgr = cv2.cvtColor(
                result.crop,
                cv2.COLOR_RGB2BGR,
            )

            crop_path = output_dir / f"{name}_crop.png"

            save_image(crop_path, crop_bgr)

        print("[saved]", path)

    print("Change visual test complete")


if __name__ == "__main__":
    # 옵션 없음: --help 는 설명만 보여주고 끝냄 (실수로 실행돼 결과 파일을 쓰지 않게)
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
