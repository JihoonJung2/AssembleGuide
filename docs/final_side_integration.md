# Final SIDE Integration - Preliminary Validation

## Integration

- Integrated origin/fix/realtime-integration into a separate branch.
- Reused the tested device-aware SIDE calibration initializer.
- Applied webcam color filtering and 30 px adaptive fallback.
- Preserved TOP-only phone initialization.
- Preserved D2 fallback-disabled configuration.

## Verification

- Full regression suite: 270 passed.
- Application self-test: 23 checks passed.
- Performance self-test: 5 additional checks passed.
- Parallel and HD UI self-tests passed.

## Recorded Webcam Replay

| Metric | D01 | D02 |
|---|---:|---:|
| Processed pairs | 515 | 688 |
| Requests | 5 | 6 |
| Valid layer outputs | 25/25 | 30/30 |
| Simulated accepted steps | 1/5 | 1/6 |
| Retry holds | 4 | 5 |
| Processed pairs/s | 8.13 | 8.33 |
| Calibrated base Y (px) | 387.756 | 387.795 |

Both recordings completed without runtime errors.

## Limitations

- Legacy DINOv2 head and registry were used.
- Final webcam ResNet18 head and registry remain unavailable.
- Valid layer output coverage is not layer accuracy.
- Overall assembly completion did not improve.
- Later requests may contain accumulated physical changes.
- No automatic operator confirmation or skip was enabled.
- Physical synchronization and live webcam timing remain unverified.
- Replay throughput is not a controlled performance benchmark.
- Phone TOP-only initialization was tested, but full phone replay
  and WebSocket operation remain unverified.
- Independent GT review and blind evaluation remain pending.

## Reproducibility

See results/final_integration/summary.csv and per-design CSV files.
