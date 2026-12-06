# Geometry 모듈 인터페이스

## 1. 담당 기능

- Board: ArUco 마커 검출 및 2D/3D 자세 추정
- Change: 새로 배치된 블록 검출
- Layer: 측면 영상 기반 1층/2층 판정
- AR: 조립 위치 안내 및 높이 보정
- Designs: D01~D05 조립 설계
- Geometry: 위 기능들의 통합 인터페이스

## 2. 모듈 구성

| 파일 | 기능 |
| --- | --- |
| board/pose.py | 마커 검출 및 평면 좌표 변환 |
| board/pose3d.py | 3D 자세 추정 및 높이 보정 |
| change/diff.py | 기본 변화 검출 |
| change/block.py | 신규 블록 검출 및 정보 추출 |
| layer/estimate.py | 측면 영상 기반 층 판정 |
| ar/overlay.py | 2D AR 출력 |
| ar/overlay3d.py | 높이를 반영한 AR 투영 |
| geometry.py | 통합 인터페이스 |
| designs/ | 조립 설계 JSON |

## 3. 좌표계 및 기본 규격

- 보드 크기: 192 x 96 mm
- 보드 격자: 12 x 6 studs
- Stud 간격: 16 mm
- 기본 블록 높이: 19.2 mm
- 지원 층수: 1층, 2층
- 위치 좌표 단위: mm
- 영상 좌표 단위: pixel
- 회전각 단위: degree
- 보드 위쪽 높이 방향: 음의 Z축

## 4. Geometry 통합 호출 방법

    from assembleguide.geometry import observe_geometry
    from assembleguide.geometry import render_guidance
    from assembleguide.layer.estimate import LayerConfig
    from assembleguide.board.pose3d import CameraIntrinsics

    layer_cfg = LayerConfig(
        base_y=side_base_y,
        px_per_mm=side_px_per_mm,
        block_height_mm=19.2,
    )

    camera = CameraIntrinsics(
        matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
    )

    observation = observe_geometry(
        ref_top=ref_top,
        cur_top=cur_top,
        ref_side=ref_side,
        cur_side=cur_side,
        layer_cfg=layer_cfg,
        camera=camera,
        side_roi=side_roi,
        plate_surface_z_mm=plate_offset,
    )

기준 영상은 마지막으로 정상 판정된 조립 상태를 사용한다.
현재 영상은 손이 제거되고 안정화된 이후의 영상을 사용한다.
카메라 및 측면 영상 보정값은 실제 촬영 환경에서 측정해야 한다.

## 5. GeometryObservation 반환값

| 항목 | 설명 |
| --- | --- |
| ok | Geometry 관측 성공 여부 |
| reason | 관측 결과 및 실패 원인 |
| pose | 2D 보드 자세 |
| pose3d | 3D 보드 자세 |
| block | 신규 블록 관측 정보 |
| layer_result | 층 판정 상세 결과 |
| layer | 판정된 층수 |
| center_mm | 높이 보정된 블록 중심 좌표 |
| angle_deg | 블록 회전각 |
| crop | Recognition용 RGB 이미지 |
| area_mm2 | 검출 영역 면적 |

위치 검증에는 높이 보정된 center_mm을 사용한다.
회전각, 면적, crop에는 아직 완전한 높이 보정이 적용되지 않았다.

## 6. 관측 상태

| reason | 의미 |
| --- | --- |
| ok | 정상 관측 |
| board_not_tracked | 보드 검출 실패 |
| no_new_block | 신규 블록 없음 |
| layer_unknown | 층 판정 실패 |
| camera_not_calibrated | 카메라 보정 정보 없음 |
| pose3d_unavailable | 3D 자세 추정 실패 |
| pose3d_unreliable | 재투영 오차 초과 |
| correction_failed | 위치 보정 실패 |

관측 실패를 조립 오류로 즉시 처리하지 않는다.

## 7. Recognition 연동

    if observation.ok:
        prediction = recognizer.predict(
            observation.crop,
            observation.area_mm2,
        )

블록 종류 인식은 Recognition 모듈에서 담당한다.
Geometry 모듈은 인식에 필요한 이미지와 면적을 전달한다.

## 8. AR 연동

    output = render_guidance(
        frame=cur_top,
        observation=observation,
        placement=target_placement,
        total_steps=total_steps,
        status="pending",
        camera=camera,
        block_height_mm=19.2,
        plate_surface_z_mm=plate_offset,
    )

지원 상태는 pending, ok, error이다.

3D AR은 목표 블록의 예상 상단 면을 표시한다.
신뢰할 수 있는 3D 자세가 없으면 2D AR로 전환한다.
보드 검출 실패 시 안내 영역을 표시하지 않는다.
영상과 관측 정보는 동일한 프레임을 기준으로 사용해야 한다.

## 9. 권장 시스템 통합 순서

1. 조립 설계 불러오기
2. 기준 TOP/SIDE 영상 확보
3. 손 제거 및 영상 안정화 대기
4. 현재 TOP/SIDE 영상 확보
5. Geometry 관측 수행
6. Recognition 블록 종류 인식
7. Verify 종류, 위치, 회전각, 층수 검증
8. AR 안내 출력
9. 정상 조립 판정 시 기준 영상 갱신
10. 다음 조립 단계 진행

손 검출, 안정화, 최종 검증 및 기준 영상 관리는
Geometry 외부의 담당 모듈에서 처리한다.

## 10. 조립 설계

| 설계 | 조립 단계 | 층수 |
| --- | --- | --- |
| D01 | 5 | 1 |
| D02 | 6 | 2 |
| D03 | 8 | 2 |
| D04 | 9 | 2 |
| D05 | 10 | 2 |

D03~D05는 추가 제안 설계이며 실제 조립과
보유 블록 수량 확인이 필요하다.

## 11. 검증 방법

프로젝트 루트에서 다음 명령어를 실행한다.

    python -m pytest -q
    python scripts/check_board3d.py
    python scripts/check_change.py
    python scripts/check_layer.py
    python scripts/check_ar.py
    python scripts/check_geometry.py

현재 로컬 검증 결과:

- 전체 자동 테스트 73개 통과
- Geometry 합성 시나리오 5개 통과
- 조립 설계 총 38단계 소프트웨어 검증 완료

| 층수 | 합성 영상 위치 보정 오차 |
| --- | --- |
| 1층 | 0.805 mm |
| 2층 | 1.209 mm |

위 결과는 합성 영상 기준이며 실제 환경 성능을 의미하지 않는다.

## 12. 현재 제한사항 및 추가 작업

- 실제 카메라 캘리브레이션 필요
- 실제 D2 영상 기반 성능 검증 필요
- 동일 색상 블록 적층 검출 개선 필요
- 경사형 블록 방향 판정 개선 필요
- TOP/SIDE 검출 대상 일치 여부 검증 필요
- 회전각 및 면적의 높이 보정 미완료
- 실제 시스템 처리 속도 검증 필요
- 최종 AR 3D 결과 이미지 확인 필요
- 팀원 모듈과 최종 통합 필요

## 13. GitHub 통합 주의사항

- Recognition 팀원의 최신 설정값을 보존한다.
- 기존 모델 학습 및 인식 설정을 덮어쓰지 않는다.
- 원본 영상, 데이터셋, 모델 가중치는 업로드하지 않는다.
- 가상환경 및 Python 캐시 파일은 업로드하지 않는다.

개발 브랜치: feat/board-change-layer-ar
