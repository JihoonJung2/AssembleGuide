"""Compare raw and height-corrected block geometry."""

import numpy as np

from check_geometry import make_scene
from assembleguide.geometry import observe_geometry


def error_percent(value, expected):
    return abs(value - expected) / expected * 100


def main():
    expected_area = 2048.0
    expected_size = (64.0, 32.0)
    expected_center = np.array([160.0, 64.0])

    for layer in [1, 2]:
        scene = make_scene(layer)
        result = observe_geometry(**scene)

        print("\n" + "=" * 55)
        print(f"LAYER {layer}")
        print("=" * 55)

        print("Reason:", result.reason)

        if not result.ok:
            print("Geometry unavailable")
            continue

        if result.corrected_area_mm2 is None:
            print("Corrected geometry unavailable")
            continue

        raw_area = result.area_mm2
        corrected_area = result.corrected_area_mm2

        raw_area_error = error_percent(
            raw_area, expected_area
        )

        corrected_area_error = error_percent(
            corrected_area, expected_area
        )

        print("\n[AREA]")
        print(f"Expected: {expected_area:.2f} mm2")
        print(f"Raw: {raw_area:.2f} mm2")
        print(f"Corrected: {corrected_area:.2f} mm2")
        print(f"Raw error: {raw_area_error:.2f}%")
        print(
            f"Corrected error: "
            f"{corrected_area_error:.2f}%"
        )

        if raw_area_error > 0:
            reduction = (
                (raw_area_error - corrected_area_error)
                / raw_area_error * 100
            )

            print(
                f"Area error reduction: "
                f"{reduction:.2f}%"
            )

        print("\n[SIZE]")
        print("Expected:", expected_size)
        print("Raw:", result.block.size_mm)
        print("Corrected:", result.corrected_size_mm)

        print("\n[ANGLE]")
        print("Expected: 0.0 deg")
        print("Raw:", result.angle_deg)
        print("Corrected:", result.corrected_angle_deg)

        raw_position_error = np.linalg.norm(
            np.array(result.block.center_mm)
            - expected_center
        )

        corrected_position_error = np.linalg.norm(
            np.array(result.center_mm)
            - expected_center
        )

        print("\n[POSITION]")
        print(
            f"Raw error: "
            f"{raw_position_error:.3f} mm"
        )
        print(
            f"Corrected error: "
            f"{corrected_position_error:.3f} mm"
        )

        print("\n[AREA CHECK]")

        if corrected_area_error < raw_area_error:
            print("IMPROVED")
        else:
            print("NOT IMPROVED")

    print("\nGeometry correction comparison complete.")


if __name__ == "__main__":
    main()
