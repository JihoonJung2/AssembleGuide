# CLAUDE.md — AssembleGuide

가천대 AI P-실무프로젝트(2026-2) 팀 레포. **손 가림과 새 부품에 강건한 AI 기반 AR 조립 작업 보조 시스템.**
웹캠 2대(상단+측면) + A4 ArUco 마커 판으로 다음에 놓을 블록·위치를 화면에 안내하고, 놓은 결과를 자동 판정한다.
**두 트랙 (12/10 팀 결정)**:
- **트랙 1 — 세팅된 작업장**: 웹캠 상단+측면 고정. 모든 설정·헤드를 웹캠 기준으로 (실험 1·2·3 의 기본 무대).
- **트랙 2 — 세팅 없는 현장**: 작업자가 폰으로 앱을 켜고 위에서 찍으며 조립. 상단만, 모든 설정을 폰 기준으로.
실험 대상은 레고 호환 블록(실제 산업 부품의 대체물). 주 활용 대상: 제조 키팅, 신입 작업자 교육.

## 답변·작업 방식

- 한국어 반말, 짧고 실용적으로. 기호·약어는 처음 쓸 때 뜻을 설명.
- 추상적 설명보다 이 레포의 코드·데이터·실험에 맞춘 구체적 예시.
- 평가 기준(특히 **baseline 대비 우수성**)에 비춰 약점이 보이면 솔직하게 말하고 대안 제시.
- 확인 질문은 꼭 필요할 때만. 범위 밖(LLM 등)은 요청 전엔 만들지 않는다.
- git 명령어는 사용자가 직접 사용한다(작업 완료 후 커밋 필요하다 느끼면 커밋 메세지를 추천한다, 단 커밋메세지는 간략히)
- **Claude는 git 기록·원격을 바꾸는 명령(add, commit, push, pull, merge, rebase, reset, checkout, stash 등)을 실행하지 않는다.** 커밋 메세지·명령어만 추천하고 실행은 사용자가 한다. status·diff·log 같은 읽기 전용 명령은 확인용으로만 쓴다.
- 끝나면 어떤 작업을 했는지 정리해서 사용자에게 알려준다 
- **트러블슈팅 기록**: 작업 중 문제를 해결하면 `docs/troubleshooting.md` 에 알아서 추가한다 (증상 → 원인 → 해결 → 관련 파일, 맨 위 표에 항목 링크). 팀 공유 문서(git 추적).


## 핵심 기여 (코드 우선순위의 기준)

1. **손 가림 강건 판정**: MediaPipe 손 인식 → 상태 머신(손이 판에서 빠진 뒤 안정 대기) → K개 프레임 다수결.
2. **few-shot 블록 인식**: 고정 백본(DINOv2 ViT-S/14 또는 ResNet18) + 우리가 학습한 작은 인식 헤드(메트릭 러닝) + HSV 색 + 실측 면적.
   헤드는 기존 블록으로 한 번만 학습하고, 새 블록은 재학습 없이 사진 3~5장 **등록만** 한다.

기능을 추가할 때 실험 1·2에서 baseline과 비교할 수 있게 **설정으로 끄고 켤 수 있는 형태**를 유지한다.

## 교수 멘토링(11/2, 조해민 교수) 반영 사항

- **2층까지 확정 범위**, 3층은 도전. 설계·D2·D3·사용자 실험 모두 최대 2층 기준.
- "DINOv2가 과하다" 지적 → **ResNet18 임베딩**도 같이 돌려 성능 비교로 백본을 정한다. 가벼운 쪽이 충분하면 그걸 쓴다. "저가 웹캠 2대 + 노트북 CPU" 스토리 → 지연·FPS를 노트북 CPU에서 측정.
- **few-shot 유무 차이를 확실히**: 같은 시험지로 "재학습(YOLO, 블록당 5/20/50/150장)" vs "등록(1/3/5장)" 곡선을 한 그래프로.
- 새 블록은 2종만, **넣는 이유**를 붙인다: "제품 사양 변경으로 같은 색 계열 신규 규격 부품 투입(키팅)".
- 블록 종류는 기본부터(6종), 디테일은 나중에.
- 손이 **오래 머무는 경우**, 2층이 아래층을 가리는 **적층 가림**에 대한 판정 규칙 필요.
- AR은 **카메라 화면 위 2D 오버레이**(다음 위치 사각형·블록 이름·정답 초록/오류 빨강)로 충분. 3D 렌더링 안 함.
- 대시보드는 담당자를 두고 만든다.
- baseline은 관련 연구 수치를 참고해 표로 정리, "우리 목적·조건에서 더 낫다"를 보인다.
- 사용자 실험 지표 다양화: 완료 시간, 오류 수, 오류 발견까지 시간, 도움 요청 수, NASA-TLX(작업 부담 설문), SUS(사용성 설문), 자유 의견.
- 웹캠 2대로 충분. 다중 시점 융합은 핵심 기여로 내세우지 않는다.

## 범위

- 필수: 판 인식, 손 인식 + 다중 프레임 판정, few-shot 인식, 2D AR 안내, 1층 설계, 실험 1
- 필수(확정): 2층 조립·층 판정, 대시보드, 인식 헤드 학습 + 실험 2
- 트랙 2(폰): 폰 브라우저 웹앱 → 노트북 FastAPI 서버로 프레임 전송·추론(네이티브 앱 아님). DINOv2 + 헤드(폰 D1 학습 헤드 그대로, 12/10 결정 — 트러블슈팅 39·40).
  가정: 폰을 판에 거의 수직으로 들고 마커 4개가 화면에 또렷이. 층은 상단만으로 판정(확정된 1층 블록 칸과 겹치면 2층 + 윗면 크기 보조),
  앱·문서에 **"1층 조립 권장"** 명시. 장치별 설정은 `configs/device_*.yaml` 로 분리(헤드·등록 파일·렌즈 보정·해상도).
  사용: 앱 `--device webcam|phone`(phone 은 `--top` 만, 상단 겹침 층), 등록 파일 `scripts/build_registry.py --device`,
  폰 스트림 서버 `server/stream.py` WebSocket `/ws/frames?design=D01&device=phone`(앱 판정 코드 그대로), 시험 `scripts/ws_replay.py`(D2 상단 영상을 폰처럼 전송).
  제출(12/13)에는 트랙 1 완성이 우선, 트랙 2 는 시연 + 폰 인식 정확도까지가 최소 목표.
- 도전: 3층, 사용자 실험, HF Space 데모
- **LLM 연동은 범위 밖** ("향후 확장"으로만 언급). `src/llm/`, `POST /designs/generate`는 만들지 않는다.

일정이 밀리면 필수 → 도전 순서를 지킨다.

## 하드웨어 전제

- 웹캠 2대(Innomaker U20CAM-1080P), 2020 알루미늄 프로파일 거치대(상단 카메라 높이 30~35 cm).
  - **상단(TOP)**: 판·손·블록 인식과 판정 전부. **측면(SIDE)**: 층 높이 확인 전용.
- 작업 판(`configs/board.yaml`, 인쇄본 `docs/board/board_a4.pdf`): A4 가로 종이 + 모서리 ArUco 마커 4개(`DICT_4X4_50`, ID 0~3, 35 mm) + 가운데 **12×6 초록 듀플로 판**(192×96 mm). 듀플로 = 일반 레고의 2배 (스터드 16 mm, 블록 높이 19.2 mm). A3는 카메라 화면을 넘어서 A4 유지.
  - 마커는 판 위치·기울기·크기(mm) 측정용. 1~2개 가려져도 남은 마커로 자세 추정, 전부 안 보이면 직전 자세 유지.
  - 블록은 레고판에 끼운다 → 밀리지 않고 위치가 칸 단위로 딱 맞는다 (판 없이 종이에 놓으면 밀림·대충 놓기가 오경보로 섞임).
- 조명 고정, 자동 노출·화이트밸런스 끔. 1280×720, 30fps (트랙 1 은 720p 유지 — 가벼움을 장점으로. 1080p 안 씀). 판 가운데 조명 반사 주의(트러블슈팅 30).
- 트랙 2: 폰 카메라, 판에 거의 수직으로 들고 찍음. 폰마다 렌즈 보정(`scripts/calibrate_camera.py`) 또는 대략값.
- 웹캠 도착 전에는 노트북 내장 웹캠·휴대폰 영상으로 개발한다. 코드는 카메라 번호·영상 파일 둘 다 입력으로 받게.

## 블록 세트 (configs/blocks.yaml)

- 블록 판별은 **상단 카메라만** 쓴다 → 위에서 봐서 구분 안 되는 블록(예: 아치 vs 같은 크기 일반 블록)은 세트에 넣지 않는다.
- 판 색(초록)과 같은 색 블록은 쓰지 않는다.
- 기본 6종 = 3색 일반 블록: `R2x2 R2x4 B2x2 B2x4 Y2x2 Y2x8`
  - 같은 모양 다른 색(R2x2↔B2x2↔Y2x2): 모양만 보면 틀림 → 색 필요
  - 같은 색 다른 모양(R2x2↔R2x4, Y2x2↔Y2x8): HSV 색 규칙만으론 틀림 → 모양(크기) 필요
  - 기본 6종은 색 + 면적만으로도 구분된다. 이 사실을 숨기지 않고 "기존 부품은 baseline도 되지만 신규 부품에서 무너진다"를 보인다.
- 새 블록 2종 = 경사 2x2: `R2x2S B2x2S` (위에서 보면 2x2 크기, 스터드 한 줄 + 경사면)
  - **같은 색 같은 면적 다른 모양(R2x2↔R2x2S)**: 색(HSV)으로도 면적으로도 못 가름 → 모양 특징(백본)과 등록 방식이 필요한 근거
  - 시나리오: "제품 사양 변경으로 색·크기가 같은 신규 부품 투입(키팅)". YOLO는 재학습 필요.
  - 추가 후보(필요 시): 경사 2x3 `R2x3S`, 경사 4x3 `R3x4S`. 면적이 기존과 달라 근거는 2x2 경사보다 약하다.
- 새 블록은 헤드 학습·설정 조정에 절대 쓰지 않는다.

## 스택

Python 3.11, OpenCV(ArUco, solvePnP), PyTorch(DINOv2, torchvision ResNet18), Ultralytics(YOLO11n-cls), MediaPipe Hand Landmarker, FastAPI, Streamlit, SQLite.
실시간 추론은 노트북 로컬. 학습(헤드, YOLO baseline)은 Kaggle 무료 GPU.
변화 검출은 Lab 색공간 영상 차분, 애매할 때만 SAM 2.1 tiny 보조.

## 레포 구조 (역할은 팀 회의에서 다시 정함)

```txt
assembleguide/
  CLAUDE.md
  README.md
  requirements.txt        # 로컬(노트북)용
  requirements-kaggle.txt # Kaggle 노트북용 (torch는 Kaggle 기본 사용)
  pyproject.toml          # pip install -e . 로 src 를 패키지로
  .gitignore              # data/, *.mp4, *.pt, *.npy, .env, runs/
  configs/
    default.yaml          # 판정·인식 설정값
    blocks.yaml           # 블록 세트
    board.yaml            # 작업 판 규격 (마커 위치, 12x6 듀플로 판)
    exp1_*.yaml exp2_*.yaml
  designs/                # 조립 설계 JSON D01~D05
  docs/
    data_format.md        # 공통 데이터 형식 (모든 모듈 기준)
    api.md                # 서버 API 명세 (폰 WebSocket /ws/frames + REST 기록)
    scenarios.md          # 오류·손 가림·적층·사용자 실험 시나리오
    related_work.md       # 인용 baseline 수치표
  src/assembleguide/
    common/               # types.py(dataclass), design.py(칸→mm), io.py(영상·로그)
    board/                # ArUco, 보정, solvePnP, rectify
    change/               # 변화 검출(방금 놓은 블록)
    layer/                # 측면 카메라 층 판정
    ar/                   # 2D 오버레이
    hand/                 # MediaPipe, 상태 머신
    verify/               # 위치 검증, 다중 프레임 판정
    recog/                # 백본, 헤드, 등록, 색·면적 결합
    baselines/            # HSV 규칙, YOLO11n-cls
    app.py                # 메인 루프(실시간)
  server/                 # FastAPI
  dashboard/              # Streamlit
  experiments/
    exp1_judge/           # 실험 1 오프라인 재생·평가
    exp2_recog/           # 실험 2 few-shot 평가
    exp3_layer/           # 실험 3 층 판정
  kaggle/                 # Kaggle에서 돌릴 노트북 + kernel-metadata.json
  scripts/                # 데이터 다운로드, 동시 녹화, 라벨링 도구, check_design.py
  splits/                 # 학습/조정/시험 분할 목록 (git 포함)
  results/                # 실험 결과 CSV·YAML·그림 (git 포함, 작게)
  notebooks/              # 탐색용 (최종 코드는 src로)
  tests/
  data/                   # git 제외 (kaggle/, d1/, d2/, d3/, registry/)
```

## 공통 데이터 형식 — 자세한 건 `docs/data_format.md`

- **좌표는 판 기준 mm**(원점 = 레고판 왼쪽 위, x 오른쪽 12칸 방향, y 아래 6칸 방향). 픽셀은 모듈 내부에서만. 블록 위치는 왼쪽 위 칸(듀플로 스터드 16 mm, x 0~11, y 0~5), 칸↔mm 변환은 `common/design.py` 한 곳에서만.
- **설계는 관계형**: "1번 블록 바로 오른쪽, 윗변 맞춰"처럼 기준 블록(`ref`) + 방향(`side`: right/left/down/up/on) + 정렬(`align`: start/center/end). 1단계는 판 위 아무 데나, 이후는 기준 블록의 **확정된 실제 위치** 기준으로 판정.
- 층: 1 = 판 위 첫 층, 2 = 그 위. 회전: 0 / 90.
- 블록 ID `{색}{짧은변}x{긴변}{형태}` (R 빨강, B 파랑, Y 노랑, G 초록, W 흰색, K 검정 / 형태: 일반은 생략, S 경사). 예 `R2x4`, `B2x2S`.
- 설계 JSON `{"id","name","plate":[12,6],"max_layer","start":[x,y],"steps":[{"step","block","ref","side","align","offset"?,"rot","layer"}]}` — 검사 `scripts/check_design.py`
- 세션 계획 `splits/d2_sessions.csv`: `session_id,design,participant,split(tune|test),hand_condition,error_plan`
- 영상 `{session_id}_{TOP|SIDE}.mp4` (예 `D02_P1_01_TOP.mp4`)
- 정답 라벨 `data/d2/labels/{session_id}.csv`: `step,t_place,t_hand_out,block_true,x_true,y_true,rot_true,layer_true,correct,error_type` (x_true·y_true는 왼쪽 위 칸)
- 판정 로그 `results/logs/{session_id}_{method}.jsonl` (이벤트마다 한 줄, 실시간·오프라인 공통)
- `error_type`: `none` / `block` / `position` / `rotation` / `layer` / `skip`

## 모듈 인터페이스 (바꾸면 담당자·docs 같이 수정)

| 모듈 | 함수 | 입력 → 출력 |
| --- | --- | --- |
| board | `estimate_pose(frame)`, `rectify(frame, pose)` | BGR 프레임 → `BoardPose`, 위에서 본 영상 |
| hand | `detect(frame, pose)` | → `HandState` (손 유무, 판 위 손 마스크) |
| hand.state | `StateMachine.update(hand_state, t)` | → `idle` / `hand_in` / `settling` / `judge` |
| change | `find_change(ref_img, cur_img)` | 위에서 본 영상 2장 → `ChangeRegion` 또는 `None` |
| recog | `register(block_id, images)`, `predict(crop, area_mm2)` | 사진 3~5장 / 크롭+면적 → `Prediction` |
| layer | `estimate_layer(side_frame, region)` | → 층 번호 |
| verify | `judge(regions, preds, design_step)` | K프레임 결과 + 설계 단계 → `Verdict` |
| ar | `draw(frame, pose, design_step, verdict)` | → 안내가 그려진 프레임 |

메인 루프: 자세 추정 → 손 감지 → 상태 머신이 `judge`일 때만 rectify·변화 검출·인식·층 → K개 모이면 판정 → 맞으면 `ref_img` 갱신 후 다음 단계 → 로그 기록.

판정 규칙:
- 손이 `long_hold_sec` 이상 머물면 판정 보류 유지 + 화면에 "판정 대기" 표시(오경보 내지 않음).
- 위치: 새 블록과 기준 블록의 관계(방향·붙음·정렬)를 본다. 기준 블록이 1칸 어긋나 있어도 관계가 맞으면 정답.
- 적층: 1층 블록은 확정된 값을 유지하고 2층 단계에선 새로 놓인 블록만 검증. 2층 블록이 아래를 가려도 1층을 다시 판정하지 않음. 층 번호는 측면 카메라로 확인.

## 설정값 (configs/default.yaml, 코드에 숫자 박지 않기)

```yaml
judge:
  use_hand_mask: true
  use_settle: true
  settle_frames: 10        # 손 빠진 뒤 안정 대기 프레임
  fixed_wait_sec: 1.0      # 고정 N초 대기 baseline
  use_multi_frame: true
  judge_frames: 5          # 다수결 K
  long_hold_sec: 5.0
  pos_tol_mm: 4
  rot_tol_deg: 15
change:
  min_area_mm2: 50
recog:
  backbone: dinov2_vits14  # 또는 resnet18
  use_head: true
  use_color: true
  use_area: true
  shots: 5
```

## 실험

- **실험 1 (메인, 손 가림 판정)**: `single`(단일 프레임 즉시, baseline) / `hand_mask` / `fixed_wait`(고정 N초 대기) / `settle` / `final`(+다중 프레임).
  지표(단계 단위): 판정 정확도, 오경보율, 놓친 오류율, 판정 지연(손 빠진 뒤 판정까지 초), FPS.
  D2 영상을 오프라인으로 재생해 모든 방법을 같은 영상으로 평가.
- **실험 2 (블록 인식)**: HSV 규칙 / YOLO11n-cls(블록당 5/20/50/150장) / ResNet18 단독 / DINOv2 단독 / 백본+헤드 / 백본+헤드+색·면적(최종).
  지표: 정확도, 필요한 사진 수, 새 블록 추가 시간. 공개 데이터는 5-way 1/3/5-shot, 고정 에피소드.
  Kaggle "Images of LEGO Bricks"는 **블록 종류 단위**로 헤드 학습 10종 / 시험 6종 분할.
  트랙별 백본·헤드: 트랙 1(웹캠) = **ResNet18 + 웹캠 섞어 학습한 헤드 `resnet18_webmix_r3_s0_261210_0426.pt`**
  (README 7.9 규칙으로 선택, 웹캠 검증 8종 91.5% vs 지금 헤드 85.2%. DINOv2 는 +4.95%p 로 기준 미달),
  트랙 2(폰) = **DINOv2 + 폰 D1 헤드** (12/10 결정). 폰 D1 5장 등록 8종 DINOv2 95.4% vs ResNet18 93.7% 로 차이는 작지만,
  실제 앱 크롭 100% vs 84.1%(B2x2 10/10 vs 0/10, 트러블슈팅 39), 조정용 6세션 단계별 채점 판정 맞음 21 vs 17/33,
  '맞음' 버튼 4 vs 8번(트러블슈팅 40). 대가는 판정 1번 약 1.6 s vs 1.3 s. 남은 쌍둥이 오인은 '맞음' 버튼.
  현장 카메라로 **기존 블록도 재등록**(학습 없음): 웹캠 쌍둥이 58.5→67.0% (README 7.8).
- **실험 3**: 층 판정(D3, 2층). **실험 4**: 사용자 실험(종이 설명서 vs AR, 순서 반반 배정, 위 지표 다양화).
- 목표치(팀 설정, 교수님 확인 안 됨): 판정 정확도 95%↑, 오경보·놓친 오류 5%↓, 지연 1초↓, 새 블록 5장 등록 90%↑.
- YOLO가 정확도는 더 높을 수 있다. 승부처는 **필요한 사진 수와 새 블록 추가 시간**이므로 꼭 같이 기록.

### 실험 재현성 규칙
- 실험 스크립트는 끝날 때 `results/{이름}_{yymmdd_HHMM}.csv` 와 같은 이름의 `.yaml` 을 저장한다 (같은 날 여러 번 돌려도 덮어쓰지 않게 시·분까지)
- 결과 yaml 에는 반드시: 명령줄 옵션 전부(`vars(args)`), git commit·dirty, 데이터 폴더 n_files·md5, python·torch·numpy·opencv 버전
- seed 는 `--seed` 옵션으로 받고 random, numpy, torch 를 모두 고정한다
- 숫자 설정은 코드에 쓰지 않고 `configs/default.yaml` 에서 읽는다
- 가중치(.pt)는 덮어쓰지 않게 이름에 시각을 붙이고, 결과 yaml 에 파일명과 md5 를 적는다
- 공통 함수는 `src/assembleguide/common/run_info.py` 하나에 두고 재사용한다 (없으면 만든다: git_info, data_fingerprint, env_info, run_info)
- 발표·보고서에 쓸 실험은 커밋하고 돌린다 (결과 yaml 의 dirty 가 false 여야 함)

## 데이터

- 공개: Kaggle "Images of LEGO Bricks"(16종×400장), B200 LEGO(합성, 일부)
- 자체:
  - D1 블록 크롭: 기본 6종 + 새 블록 2종, 종류당 100~150장 (폰, 트랙 2 기준 데이터)
  - 웹캠 크롭(트랙 1): `data/d1_fixed`(R2x2 R2x2S B2x2 B2x2S, 12/8) + `data/d1_fixed_base`(R2x4 B2x4 Y2x2 Y2x8).
    역할 = **검증·트랙 1 헤드 학습용**(기존 6종만, 놓기 단위 분할 `splits/webcam_head_split_seed0.json`). 시험지 아님 →
    트랙 1 최종 성능은 조명 개선 후 새로 찍는 웹캠 시험지(8종, 한 번만 평가)로 낸다.
  - D2 조립 영상: 설계 5개 × 참여자 3명, 시험용 30~45개 + 조정용 6~9개, 약 30%에 일부러 오류(세션 계획대로)
  - D3 층: 2층 단계 위주
- **데이터 분리**: 헤드 학습에 쓴 블록, 설정 조정에 쓴 D2 조정용 영상, 새 블록 2종(헤드 학습에서)은 최종 시험에서 제외.
  분할은 `splits/`에 파일로 남기고 평가 스크립트는 그 목록만 읽는다. **시험 데이터를 보고 설정을 고치지 않는다.**
- D2는 학습용이 아니라 평가(시험지)용.

## Kaggle 학습 흐름

코드는 git이 원본, Kaggle은 GPU만 빌려 쓴다.
1. `kaggle/` 노트북 첫 셀: `git clone`(비공개 레포면 Kaggle Secrets의 읽기 전용 GitHub 토큰) → `pip install -e .` → `src/` 코드 import
2. 데이터는 Kaggle Dataset으로 붙임(공개 레고 데이터, 우리 D1은 비공개 Kaggle Dataset으로 업로드)
3. 결과: CSV·그림 → `/kaggle/working/results/` → 다운로드해서 레포 `results/`에 커밋. 가중치(`.pt`)는 git에 안 넣고 Kaggle Dataset이나 HF에 올리고 경로만 기록
4. VS Code에서 바로 돌리려면 Kaggle CLI: `kaggle kernels push -p kaggle/exp2_train` → `kaggle kernels output <user>/<kernel> -p results/`

## Git·코드 스타일

- 브랜치: `main`(제출용, 직접 push 금지) ← `dev`(통합) ← `feat/파트-기능`, `exp/실험명`, `fix/내용`
- 커밋: `타입: 내용` (feat / fix / exp / data / refactor / docs / chore, 한글 OK)
- PR은 `dev`로, 팀원 1명 이상 확인 후 merge. 무엇을 바꿨고 어떻게 확인했는지 적기.
- `black` 포맷, `ruff` 린트. 함수·변수 `snake_case`, 클래스 `PascalCase`, 상수 `UPPER_CASE`.
- 공개 함수는 타입 힌트 + 한 줄 docstring(한글 OK). 패키지 추가 시 requirements 갱신.
- 큰 파일(영상, 가중치, 데이터)·`.env`·API 키 커밋 금지.
- 각 모듈은 영상 파일 하나로 단독 실행되는 데모(`python -m assembleguide.hand.demo --video x.mp4`)를 둔다 → 다른 모듈을 기다리지 않고 개발.

## 일정

- 11/4 팀 회의(역할·시나리오 확정, 공통 형식 합의)
- 11/9 baseline 1차 결과: 실험 2 Kaggle(HSV·ResNet18·DINOv2·YOLO 곡선, 1/3/5-shot) + 실험 1 휴대폰 영상 예비 결과
- 11/10~16 1차 산학 멘토링 / 11/17~23 D1·D2 수집, 헤드·YOLO 학습 / 11/24~30 2차 산학 멘토링
- 12/1~7 실험 3·4 / 12/13 최종 제출(PPT, 15분 영상, 결과보고서, 계획서) / 12/15~21 발표

## 표현 주의

"사진 3장만으로 학습" 같은 과장 금지. 정확히는 "헤드는 기존 블록으로 한 번 학습하고, 새 블록은 재학습 없이 사진 3~5장 등록만 한다".

## 참고 문서

노션 'p-실무' → 📚 문서(계획서 v1, 개발 컨벤션, 모듈 인터페이스 & API 명세), 📝 회의록(교수 멘토링 11/2).
노션과 이 파일이 다르면 팀에 확인하고 둘 다 맞춘다.
