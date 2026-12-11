# Automatic SIDE Layer Calibration

## 1. Overview

The SIDE calibration module estimates the plate edge,
baseline slope, and relative vertical offset from an
initial stable empty SIDE frame.

It replaces the previous CSV-based initialization
workflow with automatic session-level calibration.

The shared implementation is integrated into both
the recorded and live auto-calibration V4 applications.

## 2. Files

- src/assembleguide/layer/calibration.py
- src/assembleguide/layer/estimate.py
- app_auto_calibration_v4.py
- app_auto_calibration_v4_live.py
- configs/default.yaml
- configs/calibration/d2.yaml
- configs/calibration/webcam.yaml
- tests/test_layer_calibration.py
- tests/test_layer_adaptive.py
- scripts/check_calibration_module.py
- scripts/check_layer_reproduction.py
- scripts/check_app_device_calibration.py

## 3. Input Requirements

- Empty assembly plate
- Stable frame without hands or blocks
- BGR uint8 image
- Original SIDE camera resolution
- Calibration parameters matching the camera setup

Calibration must run before assembly starts.

Supported recorded camera configurations:

| Parameter | Smartphone D2 | Webcam |
|---|---:|---:|
| SIDE resolution | 1920 x 1080 | 1280 x 720 |
| Reference base X (px) | 1200.0 | 660.0 |
| Reference base Y (px) | 470.0 | 389.0 |
| Reference edge Y (px) | 560.190 | 427.528 |
| Pixels per mm | 3.4 | 2.43 |
| Maximum edge fit RMSE (px) | 3.0 | 2.0 |

The webcam reference edge was obtained from empty
plate recordings. Reference baseline and scale
remain empirical camera-specific parameters.

## 4. App Integration

Both applications import the shared calibration
and layer estimation modules.

For direct module usage:

```python
from assembleguide.layer.calibration import (
    CalibrationConfig,
    calibrate_layer,
)

calibration = calibrate_layer(
    initial_side_frame,
    base_config=layer_cfg,
    calibration_config=device_calibration,
)

if not calibration.ok:
    raise RuntimeError(
        f"Layer calibration failed: {calibration.reason}"
    )

layer_cfg = calibration.config
```

The initial_side_frame, layer_cfg, and
device_calibration variables must be supplied
by the application.

The recorded application supports the legacy D2
reference configuration and explicit measured
webcam reference parameters.

The live application uses its measured-live
calibration workflow and saved reference handling.

Run calibration once before submitting geometry
tasks to worker threads.

Reuse the calibrated LayerConfig throughout the
session. Do not recalibrate on every frame.

## 5. Geometry Interface

Both applications use the shared observe_geometry()
implementation.

Pass the calibrated LayerConfig to the existing
geometry pipeline.

Keep the configured fixed SIDE ROI.

| Device | Fixed SIDE ROI (x1, y1, x2, y2) |
|---|---|
| Smartphone D2 | (950, 310, 1710, 580) |
| Webcam | (400, 266, 920, 420) |

The automatically detected ROI is available through
calibration.roi but has not been validated for final
layer classification.

## 6. Adaptive Layer Estimation

Automatic calibration enables SIDE color filtering
and position-dependent baseline correction.

Other LayerConfig parameters are preserved.

The adaptive fallback handles partially occluded
blocks whose visible colored regions are smaller
than the primary minimum area.

Default configuration:

```yaml
layer:
  min_area_px: 100
  fallback_min_area_px: null
```

Webcam calibration override:

```yaml
layer_overrides:
  fallback_min_area_px: 30
```

The applications merge device-specific overrides
before constructing LayerConfig.

The fallback is disabled by default and remains
disabled for the legacy smartphone D2 configuration.

Fallback conditions:

1. The primary candidate is below the normal area threshold.
2. SIDE color filtering is enabled.
3. The candidate meets the fallback area threshold.
4. The candidate height matches a valid layer.

An unsuccessful fallback preserves the original
small_region rejection.

The selected webcam threshold is 30 square pixels.
It was selected over 20 square pixels because both
produced identical results on the development samples.

## 7. Validation Results

### Calibration module reproduction

- Smartphone D2 recordings: 24
- Successful calibrations: 24/24
- Previous calibration reproduction: 24/24
- Maximum base Y difference: 0.197 px
- Maximum slope difference: 0.000672
- Maximum ROI difference: 1 px
- Latest mean initialization latency: 36.135 ms
- Latest maximum initialization latency: 161.812 ms

### Layer prediction reproduction

- Evaluated recordings: 23
- Evaluated frame pairs: 118
- Matching predictions: 118/118
- Changed predictions: 0
- Mean height difference: 0.030671 mm
- Maximum height difference: 0.1025 mm

### Recorded application calibration

- Webcam recordings: 4/4 passed
- Smartphone recording: 1/1 passed
- Total: 5/5 passed
- Webcam baseline values reproduced at reported precision
- Device-specific fallback settings preserved

### Unit and regression tests

- Adaptive-specific unit tests: 16 passed
- Total integration branch tests: 258 passed
- Recorded application self-tests: 3/3 passed
- Live application self-tests: 4/4 passed

See layer_integration_report.md for detailed
experimental comparisons and limitations.



### Full recorded webcam replay

- D01 and D02 processed to EOF without runtime errors.
- Automatic SIDE calibration passed in both sessions.
- Adaptive fallback configuration was active.
- Valid layer outputs: 44/45 sampled judgment frames.
- Layer 1 outputs: 34.
- Layer 2 outputs: 10.
- Preliminary video-phase agreement: 44/44 available
  layer outputs.

Both sessions remained at system step 2 after
recognition-related verification failures.

The observed layer outputs do not establish final
assembly-step accuracy or independent test accuracy.

See layer_integration_report.md, Section 13, and
results/webcam_calibration/full_replay/ for details.

## 8. Failure Handling

Check calibration.ok before using calibration.config.

If calibration fails:

1. Do not start assembly verification.
2. Check camera resolution and plate visibility.
3. Remove hands and blocks from the plate.
4. Retry initialization with a stable empty frame.

Do not silently fall back to uncalibrated parameters.

Reinitialize calibration if the camera or plate moves.

## 9. Limitations

- Reference parameters are camera-setup-specific.
- Pixels per mm remains a fixed empirical value.
- This is relative baseline correction, not full
  intrinsic or extrinsic camera calibration.
- Plate detection does not guarantee that the plate
  is empty. The application must ensure this condition.
- SIDE color filtering targets red, blue, and yellow.
- Completely occluded blocks may remain unobservable.
- Automatic ROI classification is not yet validated.
- Webcam fallback parameters were selected using
  development recordings.
- Live hardware and full end-to-end verification
  require additional testing.
- The recorded webcam YAML is not a complete
  measured-live calibration file.
- Final ground truth review remains necessary.

## 10. Test Commands

```powershell
python -m pytest tests/test_layer.py tests/test_layer_calibration.py tests/test_layer_adaptive.py -q
python -m pytest -q
python scripts/check_calibration_module.py
python scripts/check_layer_reproduction.py
python scripts/check_adaptive_reproduction.py
python scripts/check_webcam_negative.py
python -m scripts.check_app_device_calibration
```

Recording-based scripts require the corresponding
local videos, calibration CSV files, and draft labels.

## 11. Integration Notes

- Preserve the latest team configuration.
- Keep existing TOP camera calibration settings.
- Do not resize SIDE frames before layer estimation.
- Use the correct device-specific calibration YAML.
- Synchronize TOP and SIDE frames before geometry.
- Keep the configured fixed SIDE ROI.
- Use a verified measured-live calibration for
  physical live-camera sessions.
- Do not interpret selected-frame accuracy as
  final end-to-end system accuracy.
