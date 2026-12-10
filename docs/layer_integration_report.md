# SIDE Layer Integration and Experimental Report

Date: 2026-12-10
Branch: feat/layer-integration

## 1. Objectives

- Integrate SIDE layer estimation into the team applications.
- Remove duplicated calibration and geometry implementations.
- Preserve smartphone D2 behavior.
- Support recorded webcam calibration.
- Improve layer estimation under partial occlusion.
- Validate changes through unit and regression tests.

## 2. Implementation Summary

The recorded and live V4 applications now use
shared layer estimation, calibration, and geometry
implementations.

The adaptive fallback is implemented inside the
shared layer estimator rather than calling the
entire estimation pipeline a second time.

Device-specific settings are loaded through the
calibration YAML.

| Setting | Smartphone D2 | Webcam |
|---|---:|---:|
| Primary minimum area | 100 | 100 |
| Fallback minimum area | Disabled | 30 |
| Color filtering after calibration | Enabled | Enabled |
| Position-dependent baseline | Enabled | Enabled |

The existing TOP camera settings are preserved.

## 3. Smartphone D2 Preliminary Evaluation

The draft ground truth contains 130 frame pairs.
Of these, 118 were evaluated and 12 were excluded.

| Method | Correct | Wrong | Unknown | Accuracy |
|---|---:|---:|---:|---:|
| Baseline | 82 | 0 | 36 | 69.49% |
| Color filtering | 89 | 0 | 29 | 75.42% |
| Position correction | 101 | 0 | 17 | 85.59% |
| Combined | 116 | 0 | 2 | 98.31% |
| Auto calibration | 118 | 0 | 0 | 100.00% |

Auto calibration improved selected-frame accuracy
by 30.51 percentage points over the baseline.

The results use draft labels and selected stable
frame pairs. They are preliminary module-level
results, not final end-to-end system accuracy.

## 4. Smartphone Regression Validation

| Metric | Result |
|---|---:|
| Calibration reproduction | 24/24 |
| Layer prediction reproduction | 118/118 |
| Changed layer predictions | 0 |
| Maximum base Y difference | 0.197 px |
| Maximum slope difference | 0.000672 |
| Maximum ROI difference | 1 px |
| Mean height difference | 0.030671 mm |
| Maximum height difference | 0.1025 mm |

The height differences measure agreement between
implementations, not physical measurement error.

## 5. Webcam Occlusion Analysis

The original SIDE estimator rejected some partially
occluded blocks because their visible colored
regions were smaller than the minimum area threshold.

This was observed particularly in D02, where
foreground blocks obscured the bodies of blocks
placed behind them.

Reducing the area threshold conditionally recovered
valid layer predictions while retaining the primary
threshold of 100 square pixels.

Completely occluded blocks remain a limitation.

## 6. Webcam Adaptive Evaluation

| Session | Samples | Original correct | Adaptive correct |
|---|---:|---:|---:|
| D01_P1_01W | 25 | 25 | 25 |
| D02_P1_01W | 30 | 20 | 30 |
| Combined | 55 | 45 | 55 |

| Session | Original accuracy | Adaptive accuracy |
|---|---:|---:|
| D01 | 100.00% | 100.00% |
| D02 | 66.67% | 100.00% |
| Combined | 81.82% | 100.00% |

D02 improvement: 33.33 percentage points.

Combined improvement: 18.18 percentage points.

The adaptive method recovered 10 previously unknown
predictions without changing the correct D01 results.

Fallback thresholds of 20 and 30 square pixels
produced identical classification results on these
development samples.

The more conservative threshold of 30 was selected.

These samples are repeated frame observations from
two recorded assembly sessions, not 55 independent
assembly events or an independent test dataset.

## 7. Adaptive Implementation Reproduction

The previous experimental two-call implementation
was compared with the integrated single-call method.

| Session | Fallback | Comparisons | Matched |
|---|---:|---:|---:|
| D01 | 30 | 35 | 35 |
| D01 | 20 | 35 | 35 |
| D02 | 30 | 40 | 40 |
| D02 | 20 | 40 | 40 |
| Total | - | 150 | 150 |

No LayerResult differences were observed.

The 150 comparisons include repeated evaluation
of the same frame pairs at two thresholds.

## 8. Negative Validation

The initial webcam comparison included 20 negative
frame pairs with no observed false layer predictions.

An additional 40 negative frame pairs were evaluated.

| Category | Samples | Original FP | Adaptive FP |
|---|---:|---:|---:|
| Empty plate | 10 | 0 | 0 |
| Hand wave | 4 | 0 | 0 |
| After hand exit | 6 | 0 | 0 |
| Stable block | 6 | 0 | 0 |
| Removal in progress | 7 | 0 | 0 |
| Completed removal | 7 | 0 | 0 |
| Total | 40 | 0 | 0 |

Stable negative samples: 29.
Stress negative samples: 11.

No additional false layer predictions were observed.

However, the additional negative samples produced
only no_change and uncertain_height outcomes.
They did not directly exercise the small_region
fallback path.

Fallback-specific rejection behavior is also
covered by synthetic unit tests.

These results do not establish a zero false alarm
rate for the full assembly verification system.

## 9. Observed Processing Time

Latest sequential reproduction measurements:

| Session | Fallback | Previous (ms) | Integrated (ms) |
|---|---:|---:|---:|
| D01 | 30 | 95.469 | 98.885 |
| D01 | 20 | 72.491 | 71.217 |
| D02 | 30 | 92.309 | 69.579 |
| D02 | 20 | 106.446 | 84.957 |

For D02 with fallback 30, the observed mean
processing time decreased by approximately 24.62%.

D01 with fallback 30 showed a small increase.

These are sequential measurements, not a controlled
repeated performance benchmark or an end-to-end
real-time latency measurement.

## 10. Recorded Application Calibration

| Recording | Corrected base Y | Fallback | Result |
|---|---:|---:|---|
| calib_empty_SIDE | 388.481 | 30 | PASS |
| calib_stack_SIDE | 388.124 | 30 | PASS |
| D01_P1_01W_SIDE | 387.756 | 30 | PASS |
| D02_P1_01W_SIDE | 387.795 | 30 | PASS |
| D01_P1_01_SIDE | 469.977 | Disabled | PASS |

All five recordings passed direct testing of the
recorded application's initialization function.

The four webcam baseline values matched the
previous experimental outputs at reported precision.

This is application-function validation, not
complete recorded assembly replay validation.

## 11. Final Regression Tests

| Test | Result |
|---|---|
| Full pytest suite | 258/258 PASS |
| Adaptive-specific unit tests | 16/16 PASS |
| Recorded application self-tests | 3/3 PASS |
| Live application self-tests | 4/4 PASS |
| Smartphone calibration reproduction | 24/24 PASS |
| Smartphone layer reproduction | 118/118 PASS |
| Adaptive reproduction | 150/150 MATCH |
| Additional negative validation | 0/40 FP |
| Recorded app calibration | 5/5 PASS |

The final full pytest run completed in 15.49 seconds.

## 12. Result Files

Smartphone results:

- results/d2_calibration/auto_calibration/
- results/d2_calibration/full_comparison/
- results/d2_calibration/module_validation/

Webcam results:

- results/webcam_calibration/adaptive_comparison/
- results/webcam_calibration/adaptive_reproduction/
- results/webcam_calibration/d01_comparison/
- results/webcam_calibration/d02_comparison/
- results/webcam_calibration/negative_validation/
- results/webcam_calibration/occlusion_sweep/
- results/webcam_calibration/stack_comparison/

Raw videos and large contact sheets are maintained
locally and are not included in the repository.

## 13. Remaining Work

- Final independent webcam evaluation.
- Final review of draft ground truth labels.
- Complete recorded assembly replay validation.
- Physical live-camera end-to-end validation.
- Verified measured-live calibration configuration.
- TOP/SIDE timestamp synchronization validation.
- Final Exp3 system-level evaluation.

## 14. Conclusion

The shared SIDE layer estimation and calibration
implementations were integrated into the recorded
and live V4 applications.

The adaptive fallback improved preliminary webcam
layer estimation under partial occlusion while
preserving the tested smartphone D2 behavior.

All executed unit tests and regression checks passed.

The implementation is ready for team review and
further system-level validation. Final independent
and live end-to-end performance remains unverified.
