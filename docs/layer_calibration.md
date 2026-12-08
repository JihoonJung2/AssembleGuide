# Automatic SIDE Layer Calibration

## 1. Overview

This module automatically estimates the SIDE plate edge,
baseline slope, and relative vertical offset.

It replaces the previous CSV-based calibration workflow
with direct initialization from an empty SIDE frame.

## 2. Files

- src/assembleguide/layer/calibration.py
- src/assembleguide/layer/estimate.py
- tests/test_layer_calibration.py
- scripts/check_calibration_module.py
- scripts/check_layer_reproduction.py

## 3. Input Requirements

- Empty assembly plate
- Stable frame without hands or blocks
- BGR uint8 image
- Original SIDE resolution: 1920 x 1080
- Same camera setup as the D2 recordings

Calibration must run before assembly starts.

## 4. App Integration

Import the calibration function:

```python
from assembleguide.layer.calibration import calibrate_layer
```

After obtaining the initial empty SIDE frame:

```python
calibration = calibrate_layer(
    initial_side_frame,
    base_config=layer_cfg
)

if not calibration.ok:
    raise RuntimeError(
        f"Layer calibration failed: {calibration.reason}"
    )

layer_cfg = calibration.config
```

Here, initial_side_frame is a placeholder for the actual
empty SIDE image obtained by the App.

Run calibration once before submitting geometry tasks
to worker threads.

Reuse the calibrated layer_cfg throughout the session.

Do not recalibrate on every frame.

## 5. Geometry Interface

No changes are required in observe_geometry().

Pass the calibrated layer_cfg to the existing function.

Keep the original SIDE ROI:

```python
roi = (950, 310, 1710, 580)
```

The automatically detected ROI is available through
calibration.roi, but has not been validated for final
layer classification.

## 6. Calibration Parameters

| Parameter | Value |
|---|---:|
| Reference base X | 1200.0 px |
| Reference base Y | 470.0 px |
| Reference edge Y | 560.190 px |
| Pixels per mm | 3.4 |
| Maximum edge fit RMSE | 3.0 px |

The module enables the SIDE color filter and applies
position-dependent baseline correction.

Other LayerConfig parameters are preserved.

## 7. Validation Results

### Calibration module

- D2 recordings: 24
- Successful calibrations: 24/24
- Previous calibration reproduction: 24/24
- Maximum base Y difference: 0.197 px
- Maximum slope difference: 0.000672
- Maximum ROI difference: 1 px
- Mean initialization latency: 33.76 ms
- Maximum initialization latency: 68.37 ms

### Layer prediction reproduction

- Evaluated recordings: 23
- Evaluated frame pairs: 118
- Matching predictions: 118/118
- Changed predictions: 0
- Mean height difference: 0.030671 mm
- Maximum height difference: 0.1025 mm

### Preliminary layer evaluation

| Method | Correct | Accuracy |
|---|---:|---:|
| Baseline | 82/118 | 69.49% |
| Color filter | 89/118 | 75.42% |
| Position correction | 101/118 | 85.59% |
| Combined | 116/118 | 98.31% |
| Auto calibration CSV | 118/118 | 100.00% |
| Auto calibration module | 118/118 | 100.00% |

These results use draft ground truth and selected
stable frame pairs. They are preliminary results,
not final end-to-end system accuracy.

### Unit and regression tests

- Calibration tests: 15 passed
- Total feature branch tests: 190 passed

## 8. Failure Handling

Check calibration.ok before using calibration.config.

If calibration fails:

1. Do not start assembly verification.
2. Check camera resolution and plate visibility.
3. Remove hands and blocks from the plate.
4. Retry initialization with a stable empty frame.

Do not silently fall back to uncalibrated parameters.

## 9. Limitations

- Reference values are specific to the D2 camera setup.
- Pixels per mm remains a fixed empirical value.
- This is relative baseline correction, not full
  intrinsic or extrinsic camera calibration.
- Plate detection does not guarantee that the plate
  is empty. The App must ensure this condition.
- SIDE color filtering currently targets red, blue,
  and yellow blocks.
- Automatic ROI classification is not yet validated.
- Live webcam and full system integration require
  additional testing.
- Final ground truth review remains necessary.

## 10. Test Commands

```powershell
python -m pytest tests/test_layer_calibration.py -v
python -m pytest tests -q
python scripts/check_calibration_module.py
python scripts/check_layer_reproduction.py
```

The last two scripts require the local D2 recordings,
calibration CSV, and draft evaluation labels.

## 11. Integration Notes

- Preserve the latest dev configuration.
- No changes to configs/default.yaml are required.
- Keep existing TOP camera calibration settings.
- Do not resize SIDE frames before layer estimation.
- Reinitialize calibration if the camera or plate moves.
- Synchronize TOP and SIDE frames before geometry.
- Integrate into the team's selected final App version.
