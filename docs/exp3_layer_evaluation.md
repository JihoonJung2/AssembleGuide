# Exp3: Preliminary SIDE Layer Evaluation

## Evaluation protocol
- 24 sessions: 7 development, 17 retrospective test.
- 130 GT rows: 17 confirmed, 101 pending, 12 excluded.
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
| visually_confirmed | all | baseline | 15/17 | 88.24% | 2 |
| visually_confirmed | all | color | 15/17 | 88.24% | 2 |
| visually_confirmed | all | position | 16/17 | 94.12% | 1 |
| visually_confirmed | all | combined | 17/17 | 100.00% | 0 |
| visually_confirmed | all | auto_calibration | 17/17 | 100.00% | 0 |
| visually_confirmed | 1 | baseline | 6/8 | 75.00% | 2 |
| visually_confirmed | 1 | color | 7/8 | 87.50% | 1 |
| visually_confirmed | 1 | position | 7/8 | 87.50% | 1 |
| visually_confirmed | 1 | combined | 8/8 | 100.00% | 0 |
| visually_confirmed | 1 | auto_calibration | 8/8 | 100.00% | 0 |
| visually_confirmed | 2 | baseline | 9/9 | 100.00% | 0 |
| visually_confirmed | 2 | color | 8/9 | 88.89% | 1 |
| visually_confirmed | 2 | position | 9/9 | 100.00% | 0 |
| visually_confirmed | 2 | combined | 9/9 | 100.00% | 0 |
| visually_confirmed | 2 | auto_calibration | 9/9 | 100.00% | 0 |

## Findings
- Auto calibration: 118/118, versus baseline 82/118.
- Overall improvement: +30.51 percentage points.
- Retrospective improvement: +29.27 percentage points.
- Combined and auto calibration both achieve 82/82 retrospectively.
- Auto calibration recovers two additional development cases.
- Unknown predictions count as unsuccessful.

## Wrong-layer case
D02_P2_02 step 4: draft actual L1, design L2; GT pending.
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
- Exclusion reasons and pending GT require visual review.
- Confirmed GT is not independently reviewed.
- Selected-pair accuracy is not end-to-end accuracy.
- Event matching, retries, skips and error detection remain pending.
- TOP overlap versus SIDE versus fusion is a separate comparison.
- Final ResNet18, physical synchronization and live tests pending.
- New blind sessions required after parameter freeze.
- D03 remains optional pending team decision.

## Reproducibility
- splits/exp3_d2_sessions.csv
- results/exp3_layer/gt_review_snapshot.csv
- results/exp3_layer/step_layer_details.csv
- results/exp3_layer/step_layer_summary.csv
