# Exp3: GT-Reviewed Retrospective SIDE Layer Evaluation

## Evaluation protocol
- 24 sessions: 7 development, 17 retrospective test.
- 130 GT rows: 118 confirmed, 0 pending, 12 excluded.
- 118 selected step pairs, five methods, 590 predictions.
- Existing predictions reused; no new inference.
- Fixed SIDE ROI; no independent blind test.
- Coverage: 118/130 overall, 82/92 retrospective.
- Two deliberate skips are outside the 130 GT rows.

## Results

| Split | Layer | Method | Correct/Total | Accuracy | Unknown |
|---|---|---|---|---:|---:|
| all | all | baseline | 82/118 | 69.49% | 36 |
| all | all | color | 89/118 | 75.42% | 29 |
| all | all | position | 101/118 | 85.59% | 17 |
| all | all | combined | 116/118 | 98.31% | 2 |
| all | all | auto_calibration | 118/118 | 100.00% | 0 |
| all | 1 | baseline | 57/88 | 64.77% | 31 |
| all | 1 | color | 66/88 | 75.00% | 22 |
| all | 1 | position | 72/88 | 81.82% | 16 |
| all | 1 | combined | 86/88 | 97.73% | 2 |
| all | 1 | auto_calibration | 88/88 | 100.00% | 0 |
| all | 2 | baseline | 25/30 | 83.33% | 5 |
| all | 2 | color | 23/30 | 76.67% | 7 |
| all | 2 | position | 29/30 | 96.67% | 1 |
| all | 2 | combined | 30/30 | 100.00% | 0 |
| all | 2 | auto_calibration | 30/30 | 100.00% | 0 |
| development | all | baseline | 24/36 | 66.67% | 12 |
| development | all | color | 27/36 | 75.00% | 9 |
| development | all | position | 26/36 | 72.22% | 10 |
| development | all | combined | 34/36 | 94.44% | 2 |
| development | all | auto_calibration | 36/36 | 100.00% | 0 |
| development | 1 | baseline | 20/29 | 68.97% | 9 |
| development | 1 | color | 23/29 | 79.31% | 6 |
| development | 1 | position | 19/29 | 65.52% | 10 |
| development | 1 | combined | 27/29 | 93.10% | 2 |
| development | 1 | auto_calibration | 29/29 | 100.00% | 0 |
| development | 2 | baseline | 4/7 | 57.14% | 3 |
| development | 2 | color | 4/7 | 57.14% | 3 |
| development | 2 | position | 7/7 | 100.00% | 0 |
| development | 2 | combined | 7/7 | 100.00% | 0 |
| development | 2 | auto_calibration | 7/7 | 100.00% | 0 |
| retrospective_test | all | baseline | 58/82 | 70.73% | 24 |
| retrospective_test | all | color | 62/82 | 75.61% | 20 |
| retrospective_test | all | position | 75/82 | 91.46% | 7 |
| retrospective_test | all | combined | 82/82 | 100.00% | 0 |
| retrospective_test | all | auto_calibration | 82/82 | 100.00% | 0 |
| retrospective_test | 1 | baseline | 37/59 | 62.71% | 22 |
| retrospective_test | 1 | color | 43/59 | 72.88% | 16 |
| retrospective_test | 1 | position | 53/59 | 89.83% | 6 |
| retrospective_test | 1 | combined | 59/59 | 100.00% | 0 |
| retrospective_test | 1 | auto_calibration | 59/59 | 100.00% | 0 |
| retrospective_test | 2 | baseline | 21/23 | 91.30% | 2 |
| retrospective_test | 2 | color | 19/23 | 82.61% | 4 |
| retrospective_test | 2 | position | 22/23 | 95.65% | 1 |
| retrospective_test | 2 | combined | 23/23 | 100.00% | 0 |
| retrospective_test | 2 | auto_calibration | 23/23 | 100.00% | 0 |

The visually confirmed subset now contains all 118 included pairs and is identical to the overall evaluation set.

## Findings
- Auto calibration: 118/118, versus baseline 82/118.
- Overall improvement: +30.51 percentage points.
- Retrospective improvement: +29.27 percentage points.
- Combined and auto calibration both achieve 82/82 retrospectively.
- Auto calibration recovers two additional development cases.
- Unknown predictions count as unsuccessful.

## Wrong-layer case
D02_P2_02 step 4: visually confirmed actual L1, design L2.
- baseline: predicted=, actual=1, status=UNKNOWN
- color: predicted=, actual=1, status=UNKNOWN
- position: predicted=1, actual=1, status=CORRECT
- combined: predicted=1, actual=1, status=CORRECT
- auto_calibration: predicted=1, actual=1, status=CORRECT

## Excluded GT rows
- D01_P2_04 step 1: fast sequence; no verified clean isolated pair at 1s
- D01_P2_04 step 2: fast sequence; no verified clean isolated pair at 1s
- D01_P2_04 step 3: fast sequence; no verified clean isolated pair at 1s
- D01_P2_04 step 4: fast sequence; no verified clean isolated pair at 1s
- D01_P2_04 step 5: fast sequence; no verified clean isolated pair at 1s
- D01_P3_02 step 2: no clean intermediate frame
- D01_P3_02 step 3: no clean intermediate frame
- D02_P2_01 step 4: hand at 16s
- D02_P2_01 step 5: no clean reference
- D02_P2_04 step 4: no clean intermediate frame
- D02_P2_04 step 5: no clean reference
- D02_P3_04 step 2: net change includes retry; excluded from primary

## Limitations and remaining work
- All 118 included SIDE layer labels were visually reviewed with AI assistance; 12 excluded rows remain excluded.
- GT review is not independent or blinded; SIDE images do not establish block identity, position, orientation or end-to-end correctness.
- Selected-pair accuracy is not end-to-end accuracy.
- Event matching, retries, skips and error detection remain pending.
- TOP overlap versus SIDE versus fusion is a separate comparison.
- Final ResNet18 and device-specific base registries passed CPU inference smoke checks. Full registration, physical synchronization and live tests remain pending.
- New blind sessions required after parameter freeze.
- Following the 2026-12-11 team decision, D06 replaces D03-D05 in the final capture plan. Only layers 1 and 2 are in scope. D06 validation remains pending.

## Reproducibility
- splits/exp3_d2_sessions.csv
- results/exp3_layer/gt_review_snapshot.csv
- results/exp3_layer/step_layer_details.csv
- results/exp3_layer/step_layer_summary.csv

## GT review completion
- Confirmed layer labels: L1 = 88, L2 = 30.
- Original timestamps, labels and predictions unchanged.
- D01_P3_01 step 1 contains a moving block in the reference frame; layer label only.
- D01_P3_01 step 2 has a block color mismatch; actual layer L1.
- No new inference or independent blind evaluation was performed.

## Final result verification (2026-12-11)

- Reviewed 130 GT rows across 24 sessions.
- Confirmed 118 rows; excluded 12 rows.
- Verified 590 unique session-step-method predictions.
- Recomputed accuracy and outcome counts from detailed CSV records.
- All 45 primary summary rows matched without discrepancies.
- The remaining 15 visually_confirmed rows match the overall group in sample counts and accuracy.
- No original GT labels, timestamps or predictions were modified.
- No additional inference was performed.
- These results remain retrospective selected-pair results, not independent end-to-end accuracy.

## Final held-out SIDE evaluation (2026-12-11)

### Protocol

- Seven recorded sessions across D01, D02 and D06.
- All 47 reviewer-confirmed physical events included.
- GT source: assembly_gt_1211_final.csv, commit 8e6ee2c.
- Fixed calibration: configs/calibration/webcam_1211.yaml.
- SIDE offset: 0 seconds.
- Automatic calibration from the first SIDE frame.
- Reference frame: 0.2 s before GT hand entry.
- Current frame: 0.2 s after GT hand exit.
- Actual physical layer used as the ground truth.
- UNKNOWN predictions counted as unsuccessful.
- One evaluation run without post-test parameter tuning.

### Results

| Group | Correct | Wrong | Unknown | Total | Accuracy |
|---|---:|---:|---:|---:|---:|
| Overall | 41 | 1 | 5 | 47 | 87.23% |
| Layer 1 | 30 | 0 | 3 | 33 | 90.91% |
| Layer 2 | 11 | 1 | 2 | 14 | 78.57% |
| D01 | 17 | 0 | 2 | 19 | 89.47% |
| D02 | 17 | 1 | 3 | 21 | 80.95% |
| D06 | 7 | 0 | 0 | 7 | 100.00% |

### Automatic calibration

- Successful sessions: 7/7.
- Plate edge fitting RMSE: 0.762-1.827 px.
- Initialization time: 11.59-61.87 ms.
- Color filtering enabled in all sessions.
- Adaptive fallback minimum area: 30 px.

### Failure analysis

| Event | Actual layer | Prediction | Reason |
|---|---:|---|---|
| D01_P2_05W_2_E07 | 1 | UNKNOWN | uncertain_height |
| D01_P3_05W_E06 | 1 | UNKNOWN | uncertain_height |
| D02_P1_05W_E05 | 2 | UNKNOWN | no_change |
| D02_P2_05W_E06 | 2 | UNKNOWN | small_region |
| D02_P3_05W_E01 | 1 | UNKNOWN | uncertain_height |
| D02_P3_05W_E06 | 2 | 1 | incorrect layer |

D02_P2_05W_E04 was physically placed on layer 1
instead of the designed layer 2. The SIDE estimator
correctly predicted layer 1, with a measured height
of 20.49 mm.

### Limitations

- This is a GT-guided SIDE frame-pair evaluation,
  not automatic end-to-end assembly evaluation.
- GT timing was used to select reference and current frames.
- Retry and reposition events remain in the denominator.
- The previous 100% retrospective selected-pair result
  and the final 87.23% result use different protocols.
- No post-test tuning or selective exclusion was performed.
- Physical live-camera verification remains pending
  because the required hardware is unavailable.
- TOP-only and fusion performance were not evaluated here.

### Reproducibility

- scripts/evaluate_exp3_final.py
- results/exp3_layer/final_test_1211/event_details.csv
- results/exp3_layer/final_test_1211/summary.csv
- results/exp3_layer/final_test_1211/protocol.json
- results/exp3_layer/final_test_1211/calibration.json
- Run the evaluation script from the repository root.
- Raw videos are required at the recorded local data path.
- The GT source commit must be available locally.

## Calibration parameter provenance

- `base_x: 366.0` and `reference_edge_y: 687.209` were derived from the dedicated empty-board calibration video `calib_empty_2_SIDE.mp4`, using 30 uniformly sampled frames and median plate-center and fitted-edge coordinates.
- `fallback_min_area_px: 30` was retained from the existing December 8 webcam development configuration.
- These parameters were fixed before the final held-out evaluation and were not adjusted based on its results.
- For legacy December 8 sessions using `configs/calibration/webcam.yaml`, set `layer.auto_calibrate: false` to avoid application termination on SIDE auto-calibration failure.
