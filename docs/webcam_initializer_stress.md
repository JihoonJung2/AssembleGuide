# Webcam SIDE Initializer Stress Test

## Protocol

Integration commit: dfe93dd.

The shared SIDE initializer was called independently
on every decoded frame of three recorded calibration videos.
The existing webcam calibration and layer settings were unchanged.

## Results

| Video | Frames | Success | Rejected | Median base_y |
|---|---:|---:|---:|---:|
| calib_empty | 305 | 305 | 0 | 389.094 |
| calib_stack | 500 | 429 | 71 | 388.149 |
| calib_wave | 79 | 75 | 4 | 387.987 |

Total: 884 frames, 809 successful calls, 75 rejections.

Empty-board base_y range: 387.751 to 389.883 px.

Stack rejections:
- unreliable_edge_fit: 43
- plate_too_small: 28

Wave rejections:
- unreliable_edge_fit: 4

## Interpretation

All empty-board frames produced valid calibration outputs.
The initializer rejected some frames in the stack and wave videos.

The production app calibrates once from a confirmed empty
reference frame, not continuously during assembly.

Successful calibration does not establish physical accuracy
or prove that a frame is empty.
Hand presence was not independently annotated.
This test bypassed the application hand gate.

These results are development stress-test results,
not independent calibration accuracy or live validation.

No algorithm or parameter changes were made.

## Outputs

- results/webcam_calibration/initializer_stress/frame_calibration.csv
- results/webcam_calibration/initializer_stress/summary.csv
