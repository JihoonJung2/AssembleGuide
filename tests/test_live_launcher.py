from unittest.mock import patch

import pytest

from app_live_integrated import main


def test_same_camera_rejected():
    with pytest.raises(SystemExit) as exc:
        main([
            "--top-index", "0",
            "--side-index", "0",
            "--calibration", "unused.yaml",
            "--model", "unused.task",
        ])

    assert exc.value.code == 2


def test_unmeasured_calibration_rejected():
    with patch(
        "app_live_integrated.validate_calibration",
        side_effect=ValueError("unmeasured"),
    ):
        with pytest.raises(SystemExit) as exc:
            main([
                "--top-index", "0",
                "--side-index", "1",
                "--calibration", "unused.yaml",
                "--model", "unused.task",
            ])

    assert exc.value.code == 2


def test_launcher_connection(tmp_path):
    model = tmp_path / "hand.task"
    model.touch()

    cal = {
        "top": {
            "rotation_deg": 0,
            "resolution_wh": [1280, 720],
        },
        "side": {
            "rotation_deg": 0,
            "resolution_wh": [1280, 720],
        },
    }

    with (
        patch(
            "app_live_integrated.validate_calibration",
            return_value=cal,
        ),
        patch("app_live_integrated.LatestCameraSource") as camera,
        patch("app_live_integrated.run_app") as app,
    ):
        args = [
            "--top-index", "0",
            "--side-index", "1",
            "--calibration", "unused.yaml",
            "--model", str(model),
        ]

        main(args + ["--check-only"])
        app.assert_not_called()

        main(args)
        app.assert_called_once()

        assert app.call_args.kwargs["live_mode"] is True
        assert app.call_args.kwargs["frames"] is camera.return_value
        assert "webcam" in app.call_args.args[0]

        forwarded = app.call_args.args[0]
        index = forwarded.index("--hand-version")
        assert forwarded[index + 1] == "settle"

        app.reset_mock()
        main(args + ["--hand-version", "v4"])
        app.assert_called_once()

        forwarded = app.call_args.args[0]
        index = forwarded.index("--hand-version")
        assert forwarded[index + 1] == "v4"
