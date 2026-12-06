# Geometry Module - Final Implementation Report

## 1. 담당 구현 범위

- Board: ArUco 검출, Homography, 3D 자세 추정
- Change: 신규 블록 검출 및 그림자 대응
- Layer: 측면 영상 기반 1층/2층 판정
- Geometry: 위치, 면적, 크기, 회전각 보정
- AR: 2D/3D 목표 영역 투영 및 시각화
- Designs: D01~D05 조립 설계 및 구조 검증

## 2. 주요 구현 기능

- ArUco 마커 일부 미검출 대응
- 카메라 기울기에 따른 보드 자세 추정
- 블록 높이를 반영한 위치 보정
- 블록 윤곽 기반 면적 및 크기 보정
- 회전각 보정 및 정사각형 예외 처리
- 밝기 변화 및 그림자에 의한 오검출 완화
- 동일 색상 적층 시 불확실한 판정 보류
- 3D 투영 실패 시 2D AR 대체
- 청록색 목표 윤곽선 및 TARGET 표시
- 기존 Geometry 인터페이스 호환성 유지

## 3. 자동화 테스트

- 전체 테스트: 159/159 PASS
- STEP 50 추가 테스트: 86개
- Geometry 통합 시나리오: 5/5 PASS
- 독립 실행 데모: 3/3 정상 실행
- 설계 파일: 5/5 구조 검증 통과
- 전체 설계 단계: 38개

## 4. 위치 보정 성능

| Layer | Raw Error (mm) | Corrected Error (mm) | Reduction |
|---|---:|---:|---:|
| 1 | 3.717 | 0.805 | 78.3% |
| 2 | 5.154 | 1.209 | 76.5% |

- 평균 보정 후 위치 오차: 1.007 mm
- 합성 영상의 두 시나리오 기준

## 5. 면적 보정 성능

| Layer | Expected (mm2) | Raw (mm2) | Corrected (mm2) |
|---|---:|---:|---:|
| 1 | 2048.00 | 2318.25 | 2101.59 |
| 2 | 2048.00 | 2402.31 | 1988.53 |

| Layer | Raw Error | Corrected Error | Reduction |
|---|---:|---:|---:|
| 1 | 13.20% | 2.62% | 80.17% |
| 2 | 17.30% | 2.90% | 83.22% |

- 평균 보정 후 면적 오차: 2.76%

## 6. 크기 및 회전각 보정

기준 크기: 64 x 32 mm

| Layer | Raw Size (mm) | Corrected Size (mm) |
|---|---|---|
| 1 | 67.50 x 34.00 | 64.62 x 32.55 |
| 2 | 67.00 x 35.50 | 61.28 x 32.47 |

- 1층 길이 및 너비 오차: 1 mm 이내
- 2층 길이 오차: 약 2.72 mm
- 합성 윤곽 단위 테스트 회전각 오차: 2도 이내
- 통합 영상 실험 회전각: 0도 유지
- 정사각형 블록의 회전각은 None 처리

## 7. 동일 색상 적층 대응

Different color:
- reason: ok
- layer: 2
- corrected position error: 1.209 mm

Same color:
- reason: top_change_ambiguous
- layer: 2
- Geometry OK: False
- corrected center: unavailable

동일 색상 적층의 정확한 XY 검출을 보장하지 않는다.
불확실한 결과를 성공으로 처리하지 않고 판정을 보류한다.

## 8. 처리 속도 Benchmark

Environment:

- Windows
- Intel CPU
- Python 3.11.5
- OpenCV 5.1.0
- NumPy 2.4.6
- OpenCV threads: 4
- Synthetic scenes
- Warm-up: 5 per case
- Repeats: 50 per case
- Total measured iterations: 150

| Case | Geometry Mean (ms) | AR Mean (ms) | Total Mean (ms) | P95 (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|
| Layer 1 | 114.567 | 7.483 | 122.050 | 166.659 | 178.119 |
| Layer 2 | 96.857 | 6.654 | 103.511 | 130.473 | 291.806 |
| Same Color | 107.796 | 16.700 | 124.496 | 170.821 | 429.136 |

- Overall mean: 116.686 ms
- Expected status checks: 150/150 PASS
- 모든 측정에서 Geometry + AR 처리 시간 1초 미만

본 결과는 개인 담당 모듈의 처리 시간이다.
전체 시스템의 End-to-End latency를 의미하지 않는다.

## 9. 설계 파일 검증

| Design | Layers | Steps | Structural Check |
|---|---:|---:|---|
| D01 | 1 | 5 | PASS |
| D02 | 2 | 6 | PASS |
| D03 | 2 | 8 | PASS |
| D04 | 2 | 9 | PASS |
| D05 | 2 | 10 | PASS |

Total: 38 steps

D03~D05는 추가 설계안이며 실제 조립 검증은 수행하지 않았다.

## 10. 실행 방법

전체 테스트:

    python -m pytest tests/ -q

독립 실행 데모:

    python scripts/demo_geometry.py

Geometry 보정 비교:

    python scripts/check_geometry_correction.py

처리 속도 측정:

    python scripts/benchmark_geometry.py

## 11. 신규 Geometry 반환 필드

- corrected_area_mm2
- corrected_size_mm
- corrected_angle_deg

기존 area_mm2, angle_deg, crop은 변경하지 않는다.
신규 보정값은 보정 실패 시 None으로 반환될 수 있다.
Geometry OK가 모든 신규 보정값의 유효성을 보장하지 않는다.

## 12. 제한 사항

- 실험 결과는 합성 영상 기반이다.
- 실제 카메라 보정 및 D2 영상 검증은 수행하지 않았다.
- 실제 조명, 반사, 가림 환경의 정확도는 추가 검증이 필요하다.
- 동일 색상 적층은 일부 조건에서 정확한 위치 검출이 어렵다.
- 면적 보정은 검출 윤곽이 동일 높이 평면에 있다는 가정을 사용한다.
- 2층 길이 측정에는 일부 오차가 남아 있다.
- 경사형 블록의 방향 및 높이 보정에는 제한이 있다.
- AR의 2D 대체 투영에는 높이 기반 위치 오차가 남을 수 있다.
- 손 검출, 블록 인식, 최종 검증 및 전체 앱 통합은 본 개인 실험 범위에 포함되지 않는다.
- 반복 상태 검증은 실제 데이터셋의 인식 정확도를 의미하지 않는다.

## 13. 결과

개인 담당 Geometry 및 AR 기능 구현과 합성 영상 기반 검증을 완료하였다.
팀 모듈과의 통합을 위한 인터페이스 및 독립 실행 도구를 제공한다.
