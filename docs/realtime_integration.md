# 실시간 방식 통합 및 트러블슈팅 (담당 D)

- 작성일: 2026-12-07
- 범위: D01 녹화 영상 기반 통합, 오조립 수정·재판정, 처리 속도 개선, 사용자 UI
- 상태: 녹화 영상 데모 검증 완료(부분 단계 승인); 실제 웹캠 및 전체 조립 성능 검증은 미완료
- 이전 문서: [D2 오프라인 통합](d2_offline_integration.md)

## 1. 시스템 구성

TOP/SIDE 프레임 대응 → 손 검출 및 안정화 → Change 검출 → Geometry 및 Few-shot 인식 → 다중 프레임 Verify → 단계 전환/재판정 → AR 및 UI → 선택적 API 기록.

A의 Geometry/AR, B의 Hand/Verify, C의 DINOv2 Few-shot 모델을 연결했다. 실시간 방식의 순차 처리이지만 이번 측정은 녹화 파일을 입력으로 사용했다.

### 주요 구현 파일

> 12/8 정리(정지훈): 최종 앱 하나만 패키지로 옮기고, 앱이 쓰던 루트 함수도 패키지로 옮김.
> 옛 앱 복사본(`app_realtime.py`, `_retry`, `_perf`, `_parallel`)은 삭제했다. 필요하면 git 기록(`afac13a`)에서 볼 수 있다.

| 파일 | 기능 |
|---|---|
| `src/assembleguide/app.py` (옛 `app_realtime_ui_hd.py`) | 최종 앱: HD 화면, 단계 카드, AR 경고 점멸, 재판정, 병렬 손 검출, `--compare` |
| `src/assembleguide/common/video_source.py` (옛 `video_source.py`) | TOP/SIDE 프레임 대응 |
| `src/assembleguide/hand/gate.py` (옛 `realtime_hand.py` + `check_realtime_hand.py` 일부) | 손 게이트(판정 요청), MediaPipe 손 검출기, 움직임 |
| `src/assembleguide/verify/placement.py` | 승인 조건 `can_advance`, 회전 `orientation`, 칸 맞추기 `snap` |
| `src/assembleguide/common/imageio.py`, `common/api_client.py` | 이미지 읽기·저장, 서버 호출 |
| `tests/test_video_source.py`, `tests/test_hand_gate.py`, `tests/test_app_helpers.py` | 단위 테스트 |

루트의 `check_*.py`, `replay_*.py`, `preview_d2_frames.py` 는 진단 도구로 그대로 두고, 위 패키지 함수를 import 한다.

## 2. 오조립 수정·재판정 검증

대상: `D01_P3_04`, SIDE 오프셋 -1.44초. 843개 프레임 쌍, 판정 요청 9회, 실행 오류 없음. 5단계 중 3단계 모의 승인. 전체 조립 승인 상태는 `pending`으로 유지했다.

| 요청 | 후보 시각(s) | 판정 | 단계 변화 | TOP 기준 프레임 변화 |
|---:|---:|---|---|---|
| 1 | 3.867 | CORRECT | 1→2 | 42→124 |
| 2 | 7.067 | WRONG_POSITION | 2 유지 | 124 유지 |
| 3 | 9.801 | MULTIPLE_ERRORS | 2 유지 | 124 유지 |
| 4 | 13.167 | UNKNOWN (extra_change_review) | 2 유지 | 124 유지 |
| 5 | 17.001 | NO_CHANGE | 2 유지 | 124 유지 |
| 6 | 19.901 | CORRECT | 2→3 | 124→605 |
| 7 | 22.435 | CORRECT | 3→4 | 605→681 |
| 8 | 25.801 | UNKNOWN | 4 유지 | 681 유지 |
| 9 | 28.302 | UNKNOWN | 4 유지 | 681 유지 |

오류 이후 기준 프레임을 유지하고, 잘못된 블록을 제거한 뒤 올바르게 배치했을 때 다음 단계로 이동하는 것을 확인했다. 역방향 및 잔여 변화 검사는 보수적인 보호 장치이며 전체 조립판 무결성이나 자동 롤백을 보장하지 않는다.

## 3. 성능 최적화 실험

동일한 `D01_P3_04` 영상, 843개 프레임 쌍을 처리한 단일 실행 결과 비교.

| 설정 | 처리 시간(s) | 처리량(pairs/s) |
|---|---:|---:|
| Retry baseline | 270.51 | 3.12 |
| AR preview stride 5 | 210.20 | 4.01 |
| Hand max side 960 | 188.87 | 4.46 |
| Hand max side 720 | 173.27 | 4.87 |
| Hand max side 720 + parallel hands | 107.83 | 7.82 |

- 최초 대비 처리량 2.51배(+150.9%), 전체 실행 시간 60.1% 감소.
- 순차 손 검출(720) 82.78초 → 병렬 손 검출 39.10초. 기타 모듈 시간도 변동했으므로 전체 향상을 병렬 처리만의 효과로 단정할 수 없다.
- 모든 설정에서 CORRECT 3, WRONG_POSITION 1, MULTIPLE_ERRORS 1, UNKNOWN 3, NO_CHANGE 1, 모의 승인 3/5로 집계 동일.
- 최종 병렬 버전과 baseline의 `--compare` 결과는 실행자 확인 기준 `completed_both=true`, `decision_trace_equal=true`. 요청 순서, 단계, 기준 프레임, 표본 및 투표, 오류, 판정 시각 등 비교 함수에서 정의한 항목이 일치했다. 별도의 원본 비교 출력 파일은 이 문서 작성 시 확보하지 않았다.
- 최종 HD UI는 별도 화면 개선 버전이며 7.82 pairs/s를 해당 UI의 확정 성능으로 주장하지 않는다.

## 4. 트러블슈팅

| 문제 / 증상 | 원인 또는 진단 | 해결 / 결과 | 상태 |
|---|---|---|---|
| TOP/SIDE의 같은 시각에 조립 상태가 다름 | 녹화 시작 시각 차이 추정; SIDE 손 가림 관찰 | 손 이탈 시점 및 후보 이미지 비교로 D01_P1_01 +1.30초, D01_P3_04 -1.44초 적용 | 영상별 임시 대응; 물리 동기화 미검증 |
| 음수 오프셋에서 초기 SIDE 프레임 없음 | TOP 시작 시각에 대응하는 SIDE 시각이 음수 | 양쪽 영상이 존재하는 첫 쌍을 사용하고 빈 조립판을 육안 확인; P3_04 TOP 42/SIDE 0부터 시작 | 해결(녹화 영상) |
| 오류 이후 검사 중단 | 이전 프로그램은 미승인 변화 이후 후속 판정을 차단 | 현재 단계와 마지막 정상 기준 프레임을 유지하며 다음 손 게이트 요청에서 재판정; 위치 오류 수정 후 STEP 3 전환 확인 | 해결(해당 시나리오) |
| 여러 블록 변화 및 제거 시 잘못된 승인 위험 | 한 개 신규 블록 crop만으로 전체 변화 판단 불가 | 역방향·잔여 변화 검사 및 검토 보류; 기준 프레임 유지 | 부분 대응; 전체 무결성/자동 롤백 미구현 |
| Geometry `layer_unknown` | P3_04의 B2x4는 5개 표본 모두 12.35mm로 추정되어 1층 허용 범위 13.2~25.2mm 밖 | UNKNOWN 유지, 단계 4에서 보류. 측면 bbox·원근·캘리브레이션 점검 필요 | 미해결(A와 협업 필요) |
| 처리 속도 3.12 pairs/s | 매 프레임 AR 처리 및 두 손 검출의 순차 처리; 프로파일링 결과 손 검출/영상 읽기 병목 | AR 갱신 간격 5, 손 검출 긴 변 720, 병렬 손 검출; 7.82 pairs/s 및 비교 결과 일치 | 해결(해당 녹화 영상 기준) |

## 5. 최종 UI 및 실행 방법

Windows Anaconda Prompt, 기존 `assemble` 환경과 팀 저장소의 의존성, D1 데이터 및 학습된 head, MediaPipe 모델이 준비되어 있어야 한다. 저장소 루트에서 실행한다.

```bat
conda activate assemble
pip install -e .
python -m assembleguide.app --self-test
python -m assembleguide.app
```

GUI에서 같은 세션의 `{세션}_TOP.mp4` / `{세션}_SIDE.mp4` 선택, 오프셋 확인, 첫 프레임의 빈 조립판 확인 후 시작한다. 측면 오프셋은 `configs/calibration/d2.yaml` 의 `side_offset_s` 표(지금 D01_P1_01 +1.30, D01_P3_04 -1.44)에서 채우고, 표에 없는 세션은 직접 입력한다. 설계는 세션 이름 앞부분(D01_P1_01 → `designs/D01.json`), `--design` 으로 바꿀 수 있다. GUI 설정은 preview stride 5, hand max side 720, parallel hands 활성화, 임시 plate surface z=0이다. D1 기본 경로는 레포 `data/d1`.

CLI 예:

```bat
python -m assembleguide.app --top D01_P1_01_TOP.mp4 --side D01_P1_01_SIDE.mp4 --model hand_landmarker.task --plate-surface-z-mm 0 --inspect-start start.jpg
python -m assembleguide.app --top D01_P1_01_TOP.mp4 --side D01_P1_01_SIDE.mp4 --model hand_landmarker.task --plate-surface-z-mm 0 --confirm-empty-start --preview
```

화면: TOP/AR, SIDE, 필요 블록, 목표 배치도, 단계별 진행 카드, 판정 메시지, 처리량, Pause/Restart/Stop 및 Flash 설정. 오조립 시 기존 AR 표시선 색상만 빨간색으로 점멸한다. 이전 UI의 정상 판정, 위치 오류 안내, 블록 제거, 재배치 안정화, 다음 단계 전환 화면을 실제 실행에서 확인했다. HD 최종 버전의 화면 개선은 실행자 확인 기준이다.

기존 결과 비교 명령(영상 재처리 없음):

```bat
python app_realtime_parallel.py --compare runs\realtime\retry_d01_p3_04 runs\realtime\perf_v4
```

기존 실행 결과는 `realtime_summary.json`, `step_verdicts.csv`, `frame_votes.csv`, 최적화 버전의 `performance.json`으로 확인한다. GUI 실행 결과는 `runs/realtime/ui_<session>_<timestamp>`, CLI 는 `--output` 없으면 `runs/realtime/<session>_<시각>`에 저장된다. 원본 영상, 모델 바이너리, DB, 개인 로컬 경로 및 전체 runs 디렉터리는 커밋 대상에서 제외하는 것을 권장한다.

## 6. 남은 문제 및 검증 범위

- 실제 웹캠 연결, 물리 동기화, TOP/SIDE 캘리브레이션 및 지연/프레임 누락 검증 필요. 현재 측정은 파일 기반이며 30 FPS 실시간 처리를 입증하지 않는다.
- Geometry 높이 추정 보완 필요. 정상 영상의 초기 실시간 방식 검증은 1/5, 수정 영상은 3/5 모의 승인에 그쳤다. 이번 수정 영상의 행동 라벨 10개 중 판정 요청은 9회였다(첫 번째 제거 행동에 대한 별도 요청 미확인).
- 다른 D2 세션, D02 다층 조립, 전체 오조립 유형 및 실제 사용자 평가에 대한 일반화 검증은 미완료.
- 초기 오프라인/실시간 방식 API 저장·재조회와 Streamlit 연결은 확인했으나 최적화 및 HD GUI 실행에서 API 전송을 다시 검증한 것은 아니다. 서버 승인 상태는 pending 유지.
- 최종 HD UI 실행 결과와 병렬 baseline의 세부 판정 비교 및 반복 성능 측정은 추가 검증 권장.

## 7. 12/8 정리 (정지훈)

PR #7~#12 통합 뒤 D01_P1_01(조정용)로 돌려 보고 고친 것. 자세한 원인은 `docs/troubleshooting.md` 20~22.

| 바꾼 것 | 내용 | 설정 |
|---|---|---|
| 앱 하나로 | 위 1절 표 | – |
| 판정 숫자 설정으로 | 손 게이트 0.41 s·5프레임, 표본 간격, 신뢰도 0.6, 다수결 3표·60%, 칸 허용 0.45, 움직임 0.006 등 → **값은 그대로** 옮김 | `realtime:`, `judge.judge_frames`, `judge.rot_tol_deg` |
| 측면 그림자 무시 | 윗변이 판 표면 6 mm 미만인 덩어리는 버림 (가장 큰 덩어리가 그림자일 때 음수 높이 → 층 모름) | `layer.min_height_mm` (null = 예전) |
| 층 정하는 방법 선택 | side(예전) / top(상단 겹침 규칙) / both(상단 + 측면 확인). **기본 side 유지, 팀 회의에서 결정** | `layer.source` |
| 면적 사용 | 예전 앱은 등록·인식에 면적을 안 넘겨 `use_area` 가 사실상 꺼져 있었음. 2층은 원근 보정 비율로 1층 기준 면적으로 환산 | `recog.use_area` |
| 등록 = 실험 2 최종 구성 | 기존 6종은 미리 등록 파일(`load_registry`), 새 블록 2종은 D1 놓기 5번 + 실측 면적 | `recog.registry_path`, `recog.shots` |
| 연쇄 오류 방지 | 앞 단계 보류 중 뒤 단계 블록이 놓이면 오류 대신 UNKNOWN(`previous_step_unconfirmed`) + "이전 단계 확인" 안내 | `realtime.cascade_guard` |
| 세션 제한 해제 | D01_P1_01·D01_P3_04 만 받던 것 → 이름 규칙만 맞으면 모든 세션, 설계 자동 선택 | `--design` |
| AR 기본 2D | 교수 멘토링(2D 오버레이로 충분) | `--ar-mode` |

실행 결과 `realtime_summary.json` 의 `judge_settings` 에 이 설정들이 기록된다.

**주의 (데이터 분리)**: `splits/d2_sessions.csv` 에서 D01_P3_04 는 `test`(시험용) 세션이다. 2~4절 트러블슈팅·속도 측정은 이 세션으로 했으므로, 앞으로 설정 조정은 `tune` 세션으로만 하고 P3_04 결과는 최종 시험 때만 본다.
