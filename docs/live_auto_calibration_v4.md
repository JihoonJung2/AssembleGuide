# 실시간 웹캠 통합 — 자동 캘리브레이션 및 Hand v4

## 1. 통합 목적 및 기준 코드

`fix/realtime-integration` 브랜치에 있는 `src/assembleguide/app.py`를 기반으로, A 파트의 SIDE 자동 캘리브레이션과 B 파트의 손 판정 v4를 통합하고 실시간 웹캠 입력을 지원하도록 확장했다.

- 추가 실행 파일: `app_auto_calibration_v4_live.py` (저장소 루트)
- 기존 `app.py`, 공통 모듈 및 YAML 설정 파일은 수정하지 않는다.
- 기준 소스는 12/9에 확보한 브랜치 스냅샷이며, 이후 커밋과의 호환성은 별도 확인이 필요하다.

## 2. 주요 변경 사항

| 항목 | 기존 app.py | 실시간 통합 버전 |
|---|---|---|
| 영상 입력 | 녹화 TOP/SIDE 영상 | TOP/SIDE 웹캠 2대 |
| SIDE 층 판정 보정 | YAML의 기존 보정값 사용 | 빈 조립판에서 자동 보정 후 재사용 |
| 손 판정 | 기존 HandGate | v4 기본 적용 (legacy 선택 가능) |
| 영상 동기화 | 세션별 SIDE 시간 오프셋 | 호스트 프레임 수신 시각 기반 최신 프레임 쌍 선택 |
| D1 경로 | 기본 `data/d1` | 자동 탐색 및 폴더 직접 선택 |
| 인식·AR | 최신 Few-shot, 2D AR, 단계 판정 | 기존 방식 유지 |

### A — SIDE 자동 캘리브레이션

- `feat/board-change-layer-ar`의 `layer/calibration.py`, `layer/estimate.py`를 기반으로 보정 기능을 통합했다.
- 조립 시작 전 사용자가 확인한 빈 조립판의 SIDE 프레임에서 판 경계, 기준선 기울기 및 수직 오프셋을 추정한다.
- 보정은 시작 시 1회 수행하며, 이후 같은 보정 설정을 사용한다. 실패 시 오류를 표시하고 조립 판정을 중단한다.
- `side` 및 `both` 모드에서는 항상 활성화하며, `top` 모드에서는 SIDE 높이 보정을 생략한다.
- 웹캠 환경에 맞추기 위해 실측 `live.yaml`의 해상도, ROI, 기준선 및 높이 스케일을 사용한다. 자동 보정은 카메라 내부 파라미터나 높이 스케일의 최초 실측을 대체하지 않는다. 최초 기준 경계가 없는 경우 첫 빈 판의 경계를 저장하며, 그 실행의 수직 오프셋은 0이다.

### B — 손 판정 v4

- `feat/exp1-hand-verify`의 v4(기존 v3 후보 + FAST 후보)를 기본 손 판정 방식으로 적용했다. v4.1은 적용하지 않았다.
- 주요 기준: 손 검출 유지 700ms, FAST 손 부재 230ms, 안정 5프레임, 후속 확인 180ms, v3 안정 10프레임, HSV 변화 하한 1%, 중복 후보 제거 1,000ms.
- 원본 오프라인 후보 생성 로직을 실시간 인과적 처리(`V4HandGate`)에 맞게 변환했다. 미래 프레임을 미리 읽지 않고 후속 관찰 후 판정 요청을 발생시키며, TOP/SIDE 안전 조건과 중복 후보 억제를 적용한다.
- 손 판정은 검증 요청 시점을 결정하는 기능이며, 블록의 종류·위치·회전·층에 대한 최종 판정은 기존 통합 모듈에서 수행한다.

### C/D — 기존 인식 및 통합 기능 유지

- DINOv2 ViT-S/14, 인식 Head, 사전 등록 Registry 및 신규 블록 Few-shot 등록, AR 안내, 오조립 재판정, 연쇄 오류 방지를 유지한다.
- D1 `meta.csv`의 `path`, `block_id`, `area_mm2`를 사용한다. `placement` 열이 없으면 서로 다른 이미지 경로로 등록 사진을 선택한다(서로 다른 실제 배치임을 보장하지 않음).
- 웹캠별 캡처 스레드에서 최신 프레임을 수집하고 허용 시각 차이 및 프레임 나이를 만족하는 쌍을 선택한다. 기본 허용 호스트 시각 차이는 40ms이며, 프레임 누락 및 연결 오류를 기록한다. 하드웨어 동기화는 별도로 검증해야 한다.

## 3. 실행 방법

`fix/realtime-integration` 기반 저장소 루트에서, 팀의 기존 `assemble` 가상환경과 의존성을 준비한 상태로 실행한다.

```bat
conda activate assemble
python -m pip install -e .
python app_auto_calibration_v4_live.py
```

실행 전 준비: 웹캠 2대, D1 이미지 및 `meta.csv`, 모델 Head/Registry, MediaPipe `hand_landmarker.task`, 실측 보정 파일(`configs/calibration/live.yaml`, `status: measured_live`). 기존 D2 녹화 영상용 임시 보정 파일은 실측 웹캠 보정값을 대체하지 않는다.

GUI에서 TOP/SIDE 카메라 번호·회전, 실측 보정 YAML, D1 폴더, D01/D02 설계도 및 층 판정 방식을 선택한다. 손 판정은 기본 v4이다. 보정 파일이 없어도 카메라 영상 확인은 가능하나 실제 조립 판정에는 필요하다. 시작 시 빈 조립판을 확인하고 Enter를 누른다.

D1은 주변 프로젝트에서 자동 탐색하며, 다른 위치에 저장된 경우 GUI에서 `meta.csv`가 포함된 폴더를 선택한다. 특정 사용자 PC 절대 경로는 고정하지 않는다.

## 4. 결과 기록

기본 실행 결과: `runs/live_auto_cal_v4/`

- `realtime_summary.json`: 전체 결과, 자동 캘리브레이션 및 판정 설정
- `step_verdicts.csv`: 단계별 판정
- `frame_votes.csv`: 프레임별 인식 및 판정
- `hand_states.csv`: 손 상태 및 v4 후보 기록
- `performance.json`: 처리량 및 단계별 처리 시간

최초 빈 판 기준 경계는 필요한 경우 `runs/live_calibration_refs/`에 저장된다. 원본 영상, D1 이미지, 모델 가중치, 개인 실측 보정 파일 및 실행 결과는 이번 커밋에 포함하지 않는다.

## 5. 검증 및 남은 작업

브랜치 스냅샷 위에서 다음 자체 테스트를 실행하여 통과를 확인했다(모의 입력 기반).

```bat
python app_auto_calibration_v4_live.py --live-self-test
python app_auto_calibration_v4_live.py --v4-self-test
python app_auto_calibration_v4_live.py --calibration-self-test
python app_auto_calibration_v4_live.py --self-test
```

실제 웹캠 2대의 물리 동기화, 실측 보정 환경, D01/D02 전체 조립 승인율, 처리 지연 및 프레임 누락, 서버 저장·재조회는 추가 검증이 필요하다. 녹화 영상에서 관찰된 B2x2/B2x2S 혼동은 이번 통합에서 해결하지 않았다. TOP 층 판정 모드에서도 현재 프로그램은 웹캠 2대를 요구한다. v4의 오프라인 실험 결과를 실시간 통합 성능으로 간주하지 않는다.

## 6. 참고 개발 문서

- `fix/realtime-integration`: `docs/realtime_integration.md` (7. 12/8 정리)
- `feat/board-change-layer-ar`: `docs/layer_calibration.md`
- `feat/exp1-hand-verify`: `docs/exp1_final_evaluation.md`
