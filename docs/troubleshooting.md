# AssembleGuide Troubleshooting

### 이슈 바로가기
- [Exp1 v4 FAST 후보 후속 확인 제외](#exp1--v4-fast-후보가-움직임-안정화-조건에서-거부됨-2026-12-11)

## Exp1 — v4 FAST 후보가 움직임 안정화 조건에서 거부됨 (2026-12-11)

**상태:** 직접 원인 확인 / 파라미터 미변경 / 재평가 전 해결 완료로 표기하지 않음

### 증상
- Test `D01_P2_04` Step 2의 실제 PLACE 손 이탈은 **4.734초**다.
- `settle`은 **5.066초**에 후보를 생성했지만 v4 `fused_candidates.csv`에는 해당 구간의 최종 후보가 없다.
- v4의 FAST 초기 제안은 **4.900초**에 존재했으므로, 초기 제안 생성 실패가 아니라 확인/제외 단계의 문제다.

### 원인과 증거
- 파일 `results/exp1/test/D01_P2_04/v4_confirm/rejected_fast.csv`:
  - `fast_time_s=4.9`, `confirm_time_s=5.1`, `status=REJECTED`
  - `reason=MOTION_NOT_STABLE`, `motion_frames=1`, `change_ratio_at_confirmation=0.186337`
- `experiments/exp1_judge/exp1_v4_confirm_candidates.py`의 `confirm_fast_candidates()`는 180ms 관찰에서 움직임이 허용치를 초과하거나 **마지막 3프레임에 움직임이 있으면** 후보를 거부한다. 전체 움직임이 1프레임이므로 마지막 구간 안정화 조건에 의한 제외로 해석된다.
- 움직임 감지의 물리적 원인(잔여 손 움직임, 조명, 반사 등)은 현재 로그만으로 확정하지 않는다.

### 대응 / 현재 결정
- 코드를 수정하거나 파라미터를 사후 조정하지 않았다. Test를 이용한 사후 튜닝은 평가 신뢰성을 손상시킬 수 있기 때문이다.
- `docs/exp1_final_evaluation.md`의 7방법 추가 분석에 실패 사례와 settle 대비 절충 관계를 명시한다.
- 이후 개선안은 **새로운 독립 촬영 데이터**에서 검증한다. 원본 영상을 다시 확인하면 움직임의 물리적 원인을 더 분명히 할 수 있다.

### 관련 파일
- `experiments/exp1_judge/exp1_fast_boundary_probe.py`
- `experiments/exp1_judge/exp1_v4_confirm_candidates.py`
- `results/exp1/test/D01_P2_04/fast_candidates.csv`
- `results/exp1/test/D01_P2_04/v4_confirm/rejected_fast.csv`
- `results/exp1/test/D01_P2_04/v4_confirm/fused_candidates.csv`
- `results/exp1/test/seven_methods_comparison/comparison.csv`
- `docs/exp1_final_evaluation.md`

## Exp1 — 7가지 방법 평가 재현성 검사 기준값 오류

**증상:** Validation은 모든 방법의 집계가 일치했지만, Test의 single, hand_mask, fixed_wait에서 조기 후보 수 불일치가 발생함.

**원인:** 평가 스크립트의 비교용 참조값에 Test 조기 후보 수가 각각 0건으로 잘못 기록되어 있었음.

**해결:** 참조값을 single 94건, hand_mask 25건, fixed_wait 2건으로 정정함. Validation·Test 재실행 결과 7가지 방법 모두 기존 평가 수치와 일치함.

**관련 파일:**
- `experiments/exp1_judge/exp1_compare_seven_methods.py`
- `results/exp1/seven_methods_recheck/validation/comparison.csv`
- `results/exp1/seven_methods_recheck/test/comparison.csv`

**조치 범위:** 평가 로직, 알고리즘 파라미터, 원본 후보 CSV는 변경하지 않음.
