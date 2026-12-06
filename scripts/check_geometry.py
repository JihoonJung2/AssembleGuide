"""End-to-end synthetic geometry demonstration."""

from pathlib import Path
import runpy

import cv2
import numpy as np

from assembleguide.geometry import (
    observe_geometry,
    render_guidance,
)
from assembleguide.board.pose3d import (
    project_board_points,
    layer_top_height,
)
from assembleguide.layer.estimate import LayerConfig
from assembleguide.common.design import Placement


helpers = runpy.run_path(
    "tests/test_board3d_detection.py"
)


def paint_polygon(frame, points, pose, camera, color):
    pixels = project_board_points(
        np.array(points, dtype=np.float64),
        pose,
        camera,
    )

    polygon = np.round(pixels).astype(np.int32)

    cv2.fillConvexPoly(frame, polygon, color)


def paint_block(frame, pose, camera, height, color):
    points = [
        [128, 48, -height],
        [192, 48, -height],
        [192, 80, -height],
        [128, 80, -height],
    ]

    paint_polygon(
        frame, points, pose, camera, color
    )


def make_scene(layer, same_color=False):
    camera = helpers["make_camera"]()
    pose = helpers["make_pose"]()

    ref_top = helpers["make_marker_frame"](
        camera, pose, [0, 1, 2, 3]
    )

    plate = [
        [0, 0, 0],
        [192, 0, 0],
        [192, 96, 0],
        [0, 96, 0],
    ]

    paint_polygon(
        ref_top, plate, pose, camera,
        (0, 150, 0),
    )

    ref_side = np.zeros(
        (400, 640, 3), dtype=np.uint8
    )

    cfg = LayerConfig(
        base_y=300,
        px_per_mm=5,
    )

    if layer == 2:
        if same_color:
            lower_color = (0, 0, 255)
        else:
            lower_color = (255, 0, 0)

        paint_block(
            ref_top, pose, camera,
            layer_top_height(1),
            lower_color,
        )

        ref_side[204:300, 200:360] = lower_color

    cur_top = ref_top.copy()
    cur_side = ref_side.copy()

    height = layer_top_height(layer)

    paint_block(
        cur_top, pose, camera,
        height, (0, 0, 255),
    )

    y0 = round(
        cfg.base_y - height * cfg.px_per_mm
    )

    y1 = round(
        cfg.base_y
        - (height - 19.2) * cfg.px_per_mm
    )

    cur_side[y0:y1, 200:360] = (
        0, 0, 255
    )

    return {
        "ref_top": ref_top,
        "cur_top": cur_top,
        "ref_side": ref_side,
        "cur_side": cur_side,
        "layer_cfg": cfg,
        "camera": camera,
    }


def add_panel(frame, lines):
    panel = np.full(
        (180, frame.shape[1], 3),
        35,
        dtype=np.uint8,
    )

    for i, line in enumerate(lines):
        cv2.putText(
            panel,
            line,
            (15, 25 + i * 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return np.vstack((panel, frame))


def main():
    output_dir = Path("results/geometry")
    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    cases = [
        ("layer1", 1, "ok"),
        ("layer2", 2, "ok"),
        ("no_change", 1, "no_new_block"),
        ("side_missing", 1, "layer_unknown"),
        ("board_missing", 1, "board_not_tracked"),
    ]

    for name, layer, expected in cases:
        scene = make_scene(layer)

        if name == "no_change":
            scene["cur_top"] = (
                scene["ref_top"].copy()
            )

            scene["cur_side"] = (
                scene["ref_side"].copy()
            )

        elif name == "side_missing":
            scene["cur_side"] = (
                scene["ref_side"].copy()
            )

        elif name == "board_missing":
            scene["cur_top"][:] = 255

        result = observe_geometry(**scene)

        placement = Placement(
            step=layer,
            block="R2x4",
            x=8,
            y=3,
            sx=4,
            sy=2,
            rot=0,
            layer=layer,
        )

        output = render_guidance(
            scene["cur_top"],
            result,
            placement,
            total_steps=2,
            status="pending",
            camera=scene["camera"],
        )

        lines = [
            f"CASE: {name.upper()}",
            f"REASON: {result.reason}",
            f"MEASURED LAYER: {result.layer}",
        ]

        print(f"\n[{name}]")
        print("Expected reason:", expected)
        print("Actual reason:", result.reason)
        print("Measured layer:", result.layer)

        if result.block is not None:
            before = result.block.center_mm

            lines.append(
                f"RAW CENTER: {before[0]:.2f}, "
                f"{before[1]:.2f} mm"
            )

            print("Raw center:", before)

        if result.center_mm is not None:
            after = result.center_mm

            error = np.linalg.norm(
                np.array(after)
                - np.array([160.0, 64.0])
            )

            lines.append(
                f"CORRECTED: {after[0]:.2f}, "
                f"{after[1]:.2f} mm"
            )

            lines.append(
                f"POSITION ERROR: {error:.3f} mm"
            )

            print("Corrected center:", after)
            print(f"Position error: {error:.3f} mm")

        output = add_panel(output, lines)

        path = output_dir / f"{name}.png"

        if not cv2.imwrite(str(path), output):
            raise RuntimeError(f"Save failed: {path}")

        side_path = output_dir / f"{name}_side.png"
        cv2.imwrite(
            str(side_path), scene["cur_side"]
        )

        if result.reason == expected:
            print("STATUS CHECK: PASS")
        else:
            print("STATUS CHECK: FAIL")

        print("[saved]", path)

    print("\nGeometry visual test complete")


if __name__ == "__main__":
    main()
