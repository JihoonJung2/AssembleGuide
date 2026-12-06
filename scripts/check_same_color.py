"""Compare different-color and same-color stacking."""

from pathlib import Path

import cv2
import numpy as np

from check_geometry import make_scene
from assembleguide.geometry import observe_geometry


def main():
    output_dir = Path("results/same_color")
    output_dir.mkdir(parents=True, exist_ok=True)

    expected_center = np.array([160.0, 64.0])
    expected_area = 64.0 * 32.0

    cases = [
        ("different_color", False),
        ("same_color", True),
    ]

    for name, same_color in cases:
        scene = make_scene(
            layer=2,
            same_color=same_color,
        )

        result = observe_geometry(**scene)

        print("\n" + "=" * 50)
        print("CASE:", name)
        print("=" * 50)

        print("Reason:", result.reason)
        print("Geometry OK:", result.ok)
        print("Measured layer:", result.layer)
        print("Expected center:", expected_center)
        print("Expected area:", expected_area)

        if result.block is not None:
            print(
                "Raw center:",
                result.block.center_mm,
            )

            print(
                "Raw size:",
                result.block.size_mm,
            )

            print("Raw angle:", result.angle_deg)
            print("Detected area:", result.area_mm2)

            area_ratio = (
                result.area_mm2 / expected_area
            ) * 100

            print(
                f"Detected area ratio: "
                f"{area_ratio:.2f}%"
            )

            mask = (
                result.block.region.mask.astype(
                    np.uint8
                ) * 255
            )

            cv2.imwrite(
                str(output_dir / f"{name}_mask.png"),
                mask,
            )

        else:
            print("TOP block: NOT DETECTED")

        if result.center_mm is not None:
            error = np.linalg.norm(
                np.array(result.center_mm)
                - expected_center
            )

            print(
                "Corrected center:",
                result.center_mm,
            )

            print(
                f"Position error: {error:.3f} mm"
            )

            if error <= 4.0:
                print("POSITION CHECK: PASS")
            else:
                print("POSITION CHECK: FAIL")

        else:
            print("Corrected center: UNAVAILABLE")

        for key in [
            "ref_top",
            "cur_top",
            "ref_side",
            "cur_side",
        ]:
            path = output_dir / f"{name}_{key}.png"

            cv2.imwrite(
                str(path),
                scene[key],
            )

    print("\nSame-color experiment complete.")
    print("Saved to:", output_dir)


if __name__ == "__main__":
    main()
