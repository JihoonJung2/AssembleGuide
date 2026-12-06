# D2 오프라인 통합 및 트러블슈팅 (담당 D)

- 작성일: 2026-12-06
- 범위: A/B/C 모듈과 D 서버·대시보드의 오프라인 통합 진단
- 대상: `D01_P1_01_TOP.mp4`, `D01_P1_01_SIDE.mp4` (D01, 5단계)
- 상태: `diagnostic_complete` — 실행 절차 완료, 실제 조립 승인 및 실시간 검증은 미완료

## 1. 통합 구성

| 담당 | 기능 | 통합 연결 |
|---|---|---|
| A | Board, Change, Geometry, Layer, AR | ArUco 평면 보정, 신규 블록 crop, 3D 위치·층 추정, 2D/3D 안내 |
| B | Hand, Verify | MediaPipe 및 v4.1 후보, 단일 후보 Verify 진단 |
| C | Recognition | DINOv2 + 학습된 head, D1의 8개 클래스 × 5장 등록 |
| D | Integration, API, Dashboard | 프레임 대응, 형식 변환, 실행 순서 제어, FastAPI/SQLite/Streamlit |

흐름: D2 TOP/SIDE → 판정 후보 → 대응 프레임 추출 → 신규 블록 검출/인식 → Geometry → Verify → AR 이미지 → API 저장/재조회 → Dashboard.

기존 팀원 알고리즘을 재학습하거나 별도의 비교 실험을 수행하지 않았다. `app_d2_offline.py`는 각 진단 스크립트를 순서대로 호출하며, 기존 `app.py`를 대체하는 실시간 프로그램은 아니다.

## 2. 구현 파일

| 파일 | 용도 |
|---|---|
| `app_integration.py` | 모듈 준비 확인 및 기존 B v4.1 후보 생성 |
| `preview_d2_frames.py` | TOP/SIDE 후보 프레임 추출 |
| `check_top_recognition.py` | A crop → C few-shot 인식 |
| `configs/calibration/d2.yaml` | A가 제공한 초기 근사 보정 설정 |
| `check_d2_geometry.py` | A Geometry 진단 |
| `check_d2_verify.py` | 좌표 및 회전 형식 변환, B Verify 진단 |
| `check_d2_ar.py` | 2D/3D 안내 이미지 생성 |
| `replay_d2_to_server.py` | 오프라인 이벤트 API 전송·재조회 |
| `app_d2_offline.py` | 단일 진입점, 실행 요약 JSON 생성 |
| `server/main.py`, `server/__init__.py` | 세션/이벤트 API 및 SQLite 저장 |
| `dashboard/app.py` | Streamlit 세션 및 단계별 이벤트 조회 |

## 3. 확인 결과

최종 `integration_summary.json`: 8개 절차 완료 (`candidates_reused`, `paired_frame_extraction`, `recognition`, `geometry`, `verify`, `ar_2d`, `ar_3d`, `api_upload_and_readback`). 기존 후보를 재사용한 실행이며 이번 단일 실행에서 B 후보 생성 자체를 다시 실행한 것은 아니다.

| 단계 | 설계 / 인식 블록 | 후보 시간(s) | 유사도 | 높이(mm) | Geometry | Verify |
|---|---|---:|---:|---:|---|---|
| 1 | R2x4 / R2x4 | 6.520 | 0.7613 | 22.35 | ok | CORRECT |
| 2 | B2x2 / B2x2 | 9.797 | 0.8912 | 18.24 | ok | CORRECT |
| 3 | Y2x8 / Y2x8 | 12.672 | 0.9349 | 20.59 | ok | CORRECT |
| 4 | B2x4 / B2x4 | 17.354 | 0.8942 | 15.59 | ok | CORRECT |
| 5 | R2x2 / R2x2 | 20.680 | 0.8319 | 11.76 | layer_unknown | UNKNOWN |

- 블록 종류: 설계 순서와 5/5 일치. 정식 모델 정확도 평가가 아님.
- Geometry: 4/5 출력 성공. 위치 정답과 비교한 정확도가 아님.
- Verify: CORRECT 4, UNKNOWN 1. 인접 후보 비교 및 단일 프레임 진단.
- API: 이벤트 5개 저장 및 재조회 성공. 실제 승인 여부는 모두 `pending`.
- Dashboard: 이전 개별 replay 실행에서 세션, 블록명, 후보 시각 및 대기 상태 표시 확인. 정상 완료 0/5는 의도한 동작.
- AR: 5단계 2D/3D 렌더링 이미지 확인. 2D의 일부 겹침, 3D의 개선된 시각적 대응은 관찰 결과이며 투영 정확도 정량 검증은 아님.

## 4. 트러블슈팅

| 문제 | 원인 / 조치 | 상태 |
|---|---|---|
| A/C 병합 설정 충돌 | `configs/default.yaml`에서 C 인식 설정과 A 변경 검출 설정을 함께 유지 (`shadow_hue_tol: 5`, `shadow_sat_tol: 25`) | 해결 (로컬 통합) |
| TOP 후보에서 SIDE 손 가림 | 같은 영상 시각 및 +0.5초에도 손이 남음. D01에서 SIDE +1.3초로 5개 후보의 손 없는 대응 상태 육안 확인 | 임시 대응. 정확한 동기화 오차 또는 다른 영상의 공통 오프셋으로 확정하지 않음 |
| 조립판 높이 미측정 | `plate_surface_z_mm` 미제공. 명시적으로 0.0을 전달하고 가정으로 기록 | 미검증 |
| 마지막 R2x2 층 불확실 | SIDE bbox `(1465,430,152,116)`의 상단 y=430, 기준 y=470, 3.4px/mm → 11.76mm. 1층 허용 범위 13.2~25.2mm 밖. 검출·원근·보정값 오차 가능 | 미해결. A 확인 필요, UNKNOWN 유지 |
| 직사각형 회전 0°/180° 표현 차이 | 대칭 방향을 같은 방향으로 변환, 정사각형 회전 비교 생략 | 진단 인터페이스 반영 |
| Streamlit `use_container_width` 경고 | 사용 중단 예고이며 실행 성공. 이후 `width="stretch"` 전환 검토 | 비차단 경고 |

### 초기 보정값 (A 제공, 전용 캘리브레이션 촬영으로 측정하지 않음)

- TOP 1080×1920: fx=fy=1200, cx=540, cy=960, distortion=[0,0,0,0,0]
- SIDE 1920×1080: base_y=470, px_per_mm=3.4, block_height_mm=19.2, tolerance_mm=6.0, ROI=(950,310,1710,580)
- A 보고 ArUco 재투영 오차 D01 약 0.84px, D02 약 0.96px. 실제 3D 정확도를 보증하지 않음.
- 통합 실행의 `plate_surface_z_mm=0.0`은 미측정 임시 가정이다.

## 5. 재현 방법 (Windows / Anaconda Prompt)

필요 조건: 팀 A/B/C 병합 코드 및 의존성, `assemble` 환경(또는 동일 패키지 환경), 원본 D01 영상 2개, D1 8개 클래스별 JPG 5장 이상, C의 설정과 해당 head 가중치. 후보를 새로 생성하는 경우 MediaPipe 모델과 B 스크립트도 필요하다. 영상 및 가중치는 팀 공유 위치에서 별도 준비한다. 아래 TOP/SIDE/D1 경로는 각자 로컬 경로로 변경한다.

```cmd
conda activate assemble
set "PYTHONPATH=%CD%\src"
set "TOP=C:\path\to\D01_P1_01_TOP.mp4"
set "SIDE=C:\path\to\D01_P1_01_SIDE.mp4"
set "D1=C:\path\to\data\d1"
set "ASSEMBLEGUIDE_DB=data\assembleguide_d2_diagnostic.sqlite3"
set "ASSEMBLEGUIDE_API=http://127.0.0.1:8001"
start "AssembleGuide API" cmd /k python -m uvicorn server.main:app --host 127.0.0.1 --port 8001
```

API 시작 후 기존 후보 파일이 있는 경우:

```cmd
python app_d2_offline.py --top "%TOP%" --side "%SIDE%" --data-dir "%D1%" --side-offset 1.3 --plate-surface-z-mm 0 --reuse-candidates runs\integration\D01_P1_01\candidates.csv --output runs\integration\repro_d01 --upload
```

후보 파일이 없는 경우 `--reuse-candidates` 옵션과 해당 경로를 생략하여 생성한다. 최종 사용자 실행에서 검증한 경로는 기존 후보 재사용 방식이다. `--output`은 존재하지 않는 새 폴더여야 한다. `--upload` 생략 시 API 전송 대신 payload dry-run을 수행한다.

```cmd
python -m streamlit run dashboard\app.py
```

Streamlit이 표시하는 Local URL(실제 실행에서는 8502)을 열고 해당 오프라인 세션을 확인한다. `--upload`는 실행마다 새 진단 세션을 생성한다.

## 6. 남은 작업 및 한계

- 초기 근사 카메라 보정값, 조립판 높이 및 SIDE 검출 재검증; 실제 웹캠 환경에서 캘리브레이션.
- 인접 후보가 아닌 **승인된 마지막 프레임**을 기준으로 검출/판정.
- 한 설계 단계당 한 후보를 대응시킨 진단 방식을 실제 상태 진행(오류, 수정, 재시도, 누락, 추가 후보 등)으로 확장.
- 유사도를 임시 점수로 사용한 단일 프레임 진단을 실제 다중 프레임 판정으로 확장; C의 area filter 통합 검증.
- 실시간 TOP/SIDE 입력·시간 대응·안정화·자동 단계 전환 및 실제 UI 구현.
- 실제 웹캠 테스트, 정오답 검증 및 end-to-end latency 측정.

이 기록은 중간 오프라인 통합 보고이며 실시간 시스템 완성 또는 정식 성능 평가를 의미하지 않는다. 원본 영상, 개인 경로가 포함된 JSON/로그, 모델 가중치, DB 파일, 전체 `runs/`, 캐시 파일은 코드 PR에 무분별하게 포함하지 않는다.
