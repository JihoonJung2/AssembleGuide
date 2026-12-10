from pathlib import Path

import cv2
import yaml

from assembleguide.layer.estimate import LayerConfig

from app_auto_calibration_v4 import (
    initialize_side_layer,
)


ROOT = Path(r"C:\AssembleGuide_data")

WEB_CAM = ROOT / "raw/webcam"

D2 = ROOT / "d2_side"

CONFIG = Path("configs")

default = yaml.safe_load(
    (CONFIG / "default.yaml").read_text(
        encoding="utf-8-sig"
    )
)

webcam = yaml.safe_load(
    (CONFIG / "calibration/webcam.yaml").read_text(
        encoding="utf-8-sig"
    )
)

smartphone = yaml.safe_load(
    (CONFIG / "calibration/d2.yaml").read_text(
        encoding="utf-8-sig"
    )
)


CASES = [
    (
        WEB_CAM / "calib_empty_SIDE.mp4",
        webcam,
        30,
    ),
    (
        WEB_CAM / "calib_stack_SIDE.mp4",
        webcam,
        30,
    ),
    (
        WEB_CAM / "D01_P1_01W_SIDE.mp4",
        webcam,
        30,
    ),
    (
        WEB_CAM / "D02_P1_01W_SIDE.mp4",
        webcam,
        30,
    ),
]


phone_files = sorted(
    D2.glob("D01_P1_01*.mp4")
)

if len(phone_files) != 1:
    raise RuntimeError(
        f"Expected one smartphone video: {phone_files}"
    )

CASES.append(
    (phone_files[0], smartphone, None)
)


passed = 0

for video, cal, expected_fallback in CASES:

    cap = cv2.VideoCapture(str(video))

    try:

        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open: {video}"
            )

        ret, frame = cap.read()

    finally:
        cap.release()

    if not ret or frame is None:
        raise RuntimeError(
            f"Cannot read: {video}"
        )

    side = cal["side"]

    settings = dict(default["layer"])

    settings.update(
        cal.get("layer_overrides", {})
    )

    settings["source"] = "side"
    settings["auto_calibrate"] = True

    base = LayerConfig.from_config(
        side,
        settings,
    )

    corrected, report = initialize_side_layer(
        frame,
        base,
        settings,
        side,
    )

    assert report["status"] == "ok"

    assert corrected.use_color_filter

    assert (
        corrected.fallback_min_area_px
        == expected_fallback
    )

    assert corrected.min_area_px == 100

    assert abs(
        corrected.px_per_mm
        - float(side["px_per_mm"])
    ) < 1e-6

    assert 0 <= corrected.base_y < frame.shape[0]

    if expected_fallback == 30:

        assert abs(
            corrected.base_x - 660.0
        ) < 1e-6

        assert abs(
            corrected.base_y - 389.0
        ) < 3.0

    else:

        assert abs(
            corrected.base_x - 1200.0
        ) < 1e-6

    print("=" * 55)

    print("Video:", video.name)
    print("Resolution:", frame.shape[1::-1])
    print("Base X:", corrected.base_x)
    print("Base Y:", corrected.base_y)
    print("Slope:", corrected.base_y_slope)
    print("Pixel scale:", corrected.px_per_mm)
    print("Primary area:", corrected.min_area_px)
    print("Fallback area:", corrected.fallback_min_area_px)
    print("Color filter:", corrected.use_color_filter)
    print("Latency:", round(report["elapsed_ms"], 3))
    print("RESULT: PASS")

    passed += 1


print("=" * 55)
print(f"APP CALIBRATION: {passed}/{len(CASES)} PASS")
