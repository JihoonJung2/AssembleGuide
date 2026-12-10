# Final Assembly Validation Protocol

## Before testing

- Freeze the code commit, model, registry and configuration.
- Record model and registry hashes.
- Confirm an empty board at the beginning.
- Use measured calibration for live cameras.
- Keep development and independent test sessions separate.

## Independent ground truth

Use assembly_gt_template.csv.

Record physical events independently of system predictions.
Do not copy predicted values into ground truth.

Include correct placement, wrong block, wrong position,
wrong rotation and wrong layer scenarios.

Record actual physical step and event timestamps.
A system request ID is not a physical step ID.
Record retries and corrections as separate events.

## Evaluation

Match predictions to physical events by session and time.
Freeze the matching rule before inspecting test predictions.
Report unmatched events and unmatched requests separately.

Report:
- Automatic verdict accuracy
- Correct placement acceptance rate
- Incorrect placement detection rate
- Incorrect placement acceptance rate
- UNKNOWN and missed-event rates
- Operator confirmations and skips
- Independently verified final assembly completion

Do not treat system progress as independent accuracy.
Do not count repeated warnings as independent mistakes.
Do not exclude UNKNOWN from the primary denominator.

## Existing diagnostic evidence

Legacy webcam replay:
- D01: 1/5 accepted, 3 UNKNOWN, 1 wrong verdict.
- D02: 1/6 accepted, 4 UNKNOWN, 1 wrong verdict.

Local CPU backbone smoke test:
- ResNet18: 512 dimensions, 54.65 ms mean.
- DINOv2 ViT-S/14: 384 dimensions, 153.02 ms mean.
- Five timed synthetic-input inferences per backbone.
- These are not end-to-end latency measurements.

## Remaining blockers

- Final webcam recognition head.
- Device-specific registries.
- Complete registration datasets.
- Measured live camera calibration.
- Independent assembly correctness labels.
- Railway Linux container and WebSocket inference validation.

No independent end-to-end accuracy is claimed.
