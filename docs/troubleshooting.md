# 트러블슈팅 기록

겪은 문제와 해결을 쌓아두는 곳. 같은 문제가 다시 나면 여기부터 찾는다.
새 항목은 맨 위에 추가하고, 형식은 **증상 → 원인 → 해결 → 관련 파일**.

| 분류 | 항목 |
| --- | --- |
| 촬영·판 | [1](#1-판-펴기-후-레고판이-테두리보다-21-크게-나옴) [2](#2-화면-끝-마커가-인식-안-됨) [3](#3-d2-영상-수가-세션-수보다-많음) |
| D1 자동 크롭 | [4](#4-사람-몸-그림자를-블록으로-잡음) [5](#5-영상-중간부터-놓기를-하나도-못-찾음) [6](#6-손이-찍힌-크롭이-섞임) [7](#7-놓기-횟수가-15번보다-적게-잡힘) |
| 학습·실험 | [8](#8-kaggle에서-데이터-폴더를-못-찾음) [9](#9-torchload-가-헤드-파일을-못-읽음-weights_only) [10](#10-헤드를-붙이면-색을-헷갈림) [11](#11-깨진-jpg-때문에-스크립트가-멈춤) [14](#14-헤드-검증-점수가-학습한-블록을-외운-정도를-잼) [15](#15-시험-실행이-커밋된-splits-파일을-덮어씀) [16](#16-kaggle-노트북-마지막-셀-syntaxerror-unterminated-string) [17](#17-yolo-학습이-우리-mlflow-기록에-섞임) [18](#18-d1-새-블록-영상만-어둡게-찍힘-자동-노출) |
| 실시간 앱 | [20](#20-측면-카메라가-1층-블록을-층-모름음수-높이으로-판정) [21](#21-한-단계가-보류되면-다음-단계들이-줄줄이-오류) [22](#22-실시간-앱이-면적설정값을-안-씀) [23](#23-실시간-앱에서-일반-블록을-경사-블록으로-오인-크롭-모양-차이) |
| 환경 | [12](#12-윈도우-콘솔에서-한글특수문자-출력-오류) [13](#13-레포-안에-영상을-넣으면-onedrive-용량이-찬다) [19](#19-blackruff-가-kaggle-노트북까지-고침) |

---

## 촬영·판

### 1. 판 펴기 후 레고판이 테두리보다 21% 크게 나옴
- **증상**: 펴진 영상에서 판이 인쇄된 192×96 mm 테두리보다 크게 나오고 칸 격자가 안 맞음.
- **원인**: 판 PDF를 "용지에 맞춤"으로 **축소 인쇄**(약 83%) → 마커가 35 mm 가 아니라 29 mm. 판 펴기는 마커 = 35 mm 로 계산한다.
- **해결**: `docs/board/board_a4.pdf` 를 **실제 크기(100%)** 로 다시 인쇄. 인쇄 후 **마커 한 변 35 mm, 눈금자 100 mm** 를 자로 확인.
- **관련**: `configs/board.yaml`, `python -m assembleguide.board.demo --source 사진.jpg --save check.png` (격자가 판과 맞는지 확인)

### 2. 화면 끝 마커가 인식 안 됨
- **증상**: 마커가 눈에 보이는데 ID 0·1 이 안 잡힘.
- **원인**: 마커가 화면 끝에 걸려 바깥 흰 여백(quiet zone)이 없음. ArUco 는 마커 둘레 흰 테두리가 있어야 찾는다.
- **해결**: 촬영 때 **마커 4개 + 바깥 흰 여백**까지 화면에 들어오게. 코드는 프레임에 흰 테두리를 덧대서(`board.pad_px`) 일부 구제.
- **관련**: `src/assembleguide/board/pose.py`

### 3. D2 영상 수가 세션 수보다 많음
- **증상**: 24세션인데 상단 27개, 측면 28개.
- **원인**: 다시 찍기, 잘못 누른 짧은 영상, 한쪽 폰만 녹화된 경우.
- **해결**: 상단·측면을 **녹화 시작 시각(±5초)** 으로 짝짓고, 상단 영상 마지막 장면을 판 펴기로 펼쳐 **카드 그림과 비교**해 세션을 확정. 남는 영상은 `raw/extra/` 로 옮기고 이름 변경은 `raw/rename_log.csv` 에 기록.
- **예방**: 세션 하나 끝날 때마다 파일 이름을 바로 바꾸기. 다시 찍은 세션은 메모.

## D1 자동 크롭 (`scripts/extract_d1.py`)

### 4. 사람 몸 그림자를 블록으로 잡음
- **증상**: 크롭이 판 전체로 잘리거나 블록 없는 크롭이 나옴.
- **원인**: "빈 판과 달라진 곳 = 블록" 방식이라, 몸을 기울일 때 판에 진 **그림자**도 변화로 잡힘.
- **해결**: 블록은 **판 위 초록이 아닌 색 덩어리**로 찾는다 (`find_color_blob`). 그림자는 초록을 어둡게만 해서 초록 그대로다.
- **관련**: `src/assembleguide/change/diff.py`, `configs/default.yaml` 의 `change.color`

### 5. 영상 중간부터 놓기를 하나도 못 찾음
- **증상**: 20번 놓았는데 2번만 잡힘.
- **원인**: 빈 판 기준을 **그림자가 진 순간**에 갱신 → 이후 모든 프레임이 기준과 달라 "손이 있음"으로 고정.
- **해결**: 화면이 0.5초(`--bg-frames 5`) 멈춰 있을 때마다 기준을 새로 잡는다. 잘못된 기준이 오래 남지 않는다.

### 6. 손이 찍힌 크롭이 섞임
- **증상**: 미리보기에 블록을 누르는 손이 보임.
- **원인**: 손이 판 위에서 잠깐 멈추면 배경 기준에 흡수돼 "손 없음"이 됨.
- **해결**: **피부색 넓이**로 손을 직접 찾는다 (HSV H 8~25, S 30~130, V≥70, 300 mm² 이상). 범위는 실제 크롭에서 잰 값(빨강 블록 H 6·S 155, 피부 H 11·S 76). YCrCb 피부 범위는 빨강 블록까지 잡아서 버림.

### 7. 놓기 횟수가 15번보다 적게 잡힘
- **증상**: 블록당 8~13번만 잡힘.
- **원인**: 놓고 멈춘 시간이 0.3~0.5초로 짧고, 놓자마자 손이 와서 살짝 고치는 경우.
- **해결**: 놓기 기준 **0.3초**(`--still-frames 3`), 손이 0.8초 안에 잠깐 왔다 가고 자리가 그대로면 **같은 놓기로 합침**(`--merge-gap 8`).

> 확인법: 돌린 뒤 `data/d1/preview/{영상}.jpg` 에서 놓기 수·손·잘림을 눈으로 본다.

## 학습·실험

### 8. Kaggle에서 데이터 폴더를 못 찾음
- **증상**: `FileNotFoundError`, `/kaggle/input` 아래에 데이터 없음.
- **원인**: 레고 **데이터셋이 아니라 작성자의 노트북**을 Input 으로 붙임.
- **해결**: Add Input 에서 `joosthazelzet/lego-brick-images` 의 **Dataset** 을 붙인다. 코드는 심볼릭 링크를 따라가며 폴더를 찾는다.

### 9. `torch.load` 가 헤드 파일을 못 읽음 (weights_only)
- **증상**: `UnpicklingError: Weights only load failed ... PosixPath`.
- **원인**: 저장할 때 설정값에 경로 객체가 섞임. torch 2.6+ 는 기본이 `weights_only=True`.
- **해결**: 저장은 `save_head`(숫자 설정만), 읽기는 `load_head`(예전 파일도 읽음).
- **관련**: `src/assembleguide/recog/head.py`

### 10. 헤드를 붙이면 색을 헷갈림
- **증상**: 경사 구분은 좋아졌는데 8종 정확도가 떨어짐 (파랑 경사 → 빨강 경사).
- **원인**: Kaggle 사진이 한 가지 색 렌더링이라 헤드가 색을 무시하도록 학습됨.
- **해결**: 색은 HSV, 크기는 면적, 모양은 헤드가 맡는 **결합 인식기**.
- **관련**: `src/assembleguide/recog/recognizer.py`, `experiments/exp2_recog/README.md` 7.3절

### 11. 깨진 jpg 때문에 스크립트가 멈춤
- **증상**: `OSError: image file is truncated`.
- **해결**: 읽을 수 없는 이미지는 경고 후 건너뜀 (`slope_check.py` 의 `load_crops`).

### 14. 헤드 검증 점수가 "학습한 블록을 외운 정도"를 잼
- **증상**: 헤드 공동 학습(`d1_head_joint.py`) 검증에서 D1 비중이 큰 후보가 늘 뽑힘 (Kaggle 만 학습한 헤드는 검증 0.2, 헤드 없음보다도 낮음). 시험 결과는 반대 방향.
- **원인**: 기존 6종 중 1종을 빼고 학습한 뒤 **6종 전부**의 점수를 평균 → 6종 중 5종은 헤드가 학습한 블록이라 "처음 보는 블록" 실력이 아니라 외운 정도를 잼. 정답 확률(softmax)이라 D1 로 학습 안 한 헤드는 확률이 고르게 퍼져 더 불리.
- **해결**: 뺀 1종의 **정답률만** 보게 수정 (D1 을 안 본 헤드 없음·Kaggle 만은 6종 전부). 261204 1차 실행 결과는 폐기, 학습 seed 3개로 재실행.
- **관련**: `experiments/exp2_recog/d1_head_joint.py` (`val_score`, `validate`)

### 15. 시험 실행이 커밋된 splits 파일을 덮어씀
- **증상**: `--trials 2` 로 짧게 시험 실행했더니 `splits/d1_head_trials_seed0.json` 이 바뀜 (git diff 2,000줄 삭제).
- **원인**: `make_trials`·`split_placements` 가 저장된 파일과 설정이 다르면 **새로 만들어 덮어씀**.
- **해결**: 같은 seed 로 다시 만들어 원래대로 복구 (git diff 없음 확인). 이제 설정이 다르면 덮어쓰지 않고 에러 → 시험 실행은 `--splits-dir` 를 임시 폴더로.
- **관련**: `experiments/exp2_recog/d1_head.py`

### 16. Kaggle 노트북 마지막 셀 SyntaxError (unterminated string)
- **증상**: 학습·요약은 다 끝났는데 마지막 출력 셀에서 `SyntaxError: unterminated string literal` (`print("` 다음 줄이 끊김).
- **원인**: 노트북(.ipynb)을 스크립트로 만들 때 코드 안의 `"\n"` 이 진짜 줄바꿈으로 들어감 → 문자열이 두 줄로 쪼개짐.
- **해결**: 결과 파일은 이미 저장됐으니 다시 돌릴 필요 없음. 셀을 `"\n".join` 없이 for 문으로 출력하게 고치고, 모든 코드 셀을 `ast.parse` 로 문법 검사.
- **관련**: `kaggle/exp2_head_joint/exp2_head_joint.ipynb`

### 17. YOLO 학습이 우리 MLflow 기록에 섞임
- **증상**: `d1_yolo.py` 를 돌렸더니 MLflow UI 에 폴더 경로 이름의 실험(`.../yolo_work/train`)이 새로 생기고 YOLO 학습마다 run 이 쌓임.
- **원인**: Ultralytics 는 MLflow 가 설치돼 있으면 학습을 **자동으로** 기록한다 (기본 기록 위치가 레포의 `mlflow.db`).
- **해결**: 학습 전에 `ultralytics.settings.update({"mlflow": False})` (Ultralytics 사용자 설정에 저장됨, 되돌리려면 `yolo settings mlflow=True`). 이미 생긴 실험은 UI 에서 삭제.
- **관련**: `experiments/exp2_recog/d1_yolo.py`

### 18. D1 새 블록 영상만 어둡게 찍힘 (자동 노출)
- **증상**: D1 블록 밝기(Lab L)가 R2x2 104 vs R2x2S 75, B2x2 128 vs B2x2S 66. 그런데 같은 사진에 같이 놓고 찍으면 R2x2S 가 오히려 더 밝음.
- **원인**: 휴대폰 자동 노출이 영상마다 다름 (블록 종류마다 영상을 따로 찍음). 인식기가 "어두우면 경사" 같은 지름길 단서를 쓸 수 있음.
- **해결**: 백본 입력 크롭의 블록 픽셀 평균 L 을 `recog.target_l`(123, D1 기존 6종 학습용 크롭 중앙값)로 맞추는 gain 정규화 (`recog.brightness_norm: gain`). 색·면적은 원본 크롭.
  12/5 평가(`results/exp2_d1_incremental_261205_0802.*`): 기존 정확도 97.8% 유지 → 채택. 앞으로 촬영은 노출·화이트밸런스 고정.
- **관련**: `src/assembleguide/recog/brightness.py`, `experiments/exp2_recog/d1_incremental.py --brightness-norm`

## 실시간 앱 (`python -m assembleguide.app`)

### 20. 측면 카메라가 1층 블록을 층 모름(음수 높이)으로 판정
- **증상**: D01_P1_01 2단계에서 B2x2 를 1층에 맞게 놓았는데 판정 보류(`layer_unknown`). 측면 높이가 −6~−7 mm 로 판 아래로 나옴.
- **원인**: 측면은 기준 프레임과의 색 차이 덩어리 중 **가장 큰 것**을 블록으로 본다. 손이 지나간 뒤 판 아래쪽에 생긴 그림자·노출 변화 덩어리가 블록보다 커서 그걸 골랐다.
- **해결**: `layer.min_height_mm`(6 mm): 윗변이 판 표면 근처나 그 아래에 있는 덩어리는 버리고 남은 것 중 가장 큰 것을 쓴다 (`null` 로 두면 예전 방식). 같은 세션에서 18.2 mm → 1층으로 정상 판정.
  측면이 블록을 아예 못 보는 경우(낮게 나옴)는 이걸로 못 고친다 → 상단 겹침 규칙(`layer.source: both|top`)을 쓸지는 팀 회의에서 정한다.
- **관련**: `src/assembleguide/layer/estimate.py`, `configs/default.yaml` 의 `layer:`

### 21. 한 단계가 보류되면 다음 단계들이 줄줄이 오류
- **증상**: 2단계 판정이 보류된 채 3·4단계 블록을 놓으면 `MULTIPLE_ERRORS` 가 연속으로 나옴.
- **원인**: 앱은 2단계 설계와 비교하는데, 실제로 판 위에는 다음 단계 블록이 새로 놓여 있다. 사용자 실수가 아니라 앞 단계 미확정 때문에 생긴 연쇄 오류.
- **해결**: `realtime.cascade_guard`: 앞 단계가 멈춰 있고 새 블록이 **뒤 단계 설계 블록**과 같으면 오류 대신 `UNKNOWN`(`previous_step_unconfirmed`) + 화면에 "앞 단계 확인" 안내.
- **관련**: `src/assembleguide/app.py` (`later_step_block`), `tests/test_app_helpers.py`

### 22. 실시간 앱이 면적·설정값을 안 씀
- **증상**: 실험 2 에서 쓰는 면적 단서와 `configs/default.yaml` 값을 바꿔도 실시간 앱 결과가 안 바뀜.
- **원인**: 앱이 6개 사본(`app_realtime*.py`)으로 나뉘어 있었고, `model.predict(crop)` 에 면적을 안 넘김. 판정 임계값·손 대기 시간·ROI 가 코드에 숫자로 박혀 있었다. D01 세션만 받는 화이트리스트도 있었음.
- **해결**: 앱을 `src/assembleguide/app.py` 하나로 합치고, 수치는 `default.yaml` 의 `realtime:`·`layer:`·`judge:` 와 `configs/calibration/d2.yaml` 에서 읽는다. 면적은 2층이면 원근(위로 갈수록 커 보임)을 1층 기준으로 환산해서 넘긴다. 기존 6종은 `load_registry` 로 미리 등록한 걸 쓴다.
- **관련**: `src/assembleguide/app.py`, `configs/default.yaml`, `docs/realtime_integration.md`

### 23. 실시간 앱에서 일반 블록을 경사 블록으로 오인 (크롭 모양 차이)
- **증상**: D2 조정용 세션 D01_P1_01 2단계에서 B2x2 를 B2x2S 로 오인 (5프레임 중 4프레임, 유사도 0.82). D1 시험에서는 새 블록 92% 로 괜찮았음.
- **원인**: 등록 사진과 판정 크롭의 **자르는 방식이 달랐다**. D1 등록 크롭(`scripts/extract_d1.py`)은 칸 둘레로 8 mm 여백(판 초록이 보임)을 두지만, 실시간 크롭(`change/block.py`)은 블록에 딱 붙게 잘랐다 → 224 로 늘리면 스터드가 크게 보이고 배경이 없음. 촬영 카메라는 같아도 전처리가 달라서 생긴 차이 (train/serve skew).
- **해결**: `change.crop_margin_mm: 8` (D1 과 같은 값, 원리로 정함). 같은 세션에서 B2x2 5프레임 모두 정답, 2~5단계 CORRECT. `0` 이면 예전 동작.
- **남은 한계**: 여백 안에 **옆 블록**이 들어온다 (D1 크롭에는 블록 하나뿐). 같은 세션 마지막 R2x2 는 여백 0 이면 R2x2S 로 확신(0.87, 오경보), 8 mm 면 유사도가 낮아 판정 보류(UNKNOWN) → 오경보는 막았지만 정답도 아님. 후보: 여백 안의 다른 블록 픽셀을 판 색으로 칠하기, 웹캠으로 다시 등록.
- **관련**: `src/assembleguide/change/block.py` (`extract_geometry`), `configs/default.yaml` 의 `change.crop_margin_mm`, `tests/test_change.py`

## 환경

### 12. 윈도우 콘솔에서 한글·특수문자 출력 오류
- **증상**: `UnicodeEncodeError: 'cp949' codec can't encode character '\u2713'`, 또는 한글이 깨져 보임.
- **해결**: 실행 전에 `PYTHONIOENCODING=utf-8` (PowerShell: `$env:PYTHONIOENCODING="utf-8"`).

### 13. 레포 안에 영상을 넣으면 OneDrive 용량이 찬다
- **원인**: 레포가 OneDrive 바탕 화면 안에 있어서 `data/` 도 클라우드로 동기화된다 (git 에는 안 올라감).
- **해결**: 원본 영상은 OneDrive 밖 `C:\AssembleGuide_data\raw\` (`d1/`, `d2_top/`, `d2_side/`, `extra/`). 크롭(`data/d1/`)처럼 작은 것만 레포 `data/` 에.

### 19. black·ruff 가 Kaggle 노트북까지 고침
- **증상**: `black .`, `ruff check --fix .` 후 `kaggle/*.ipynb` 7개가 바뀜 (셀마다 랜덤 `id` 추가, 키 순서 변경, import 쪼개기).
- **원인**: 요즘 ruff 는 `.ipynb` 도 기본으로 검사·수정한다. 노트북은 JSON 이라 코드 몇 줄만 바뀌어도 diff 가 크게 나옴.
- **해결**: `pyproject.toml` 의 black·ruff 설정에 `extend-exclude` 로 `.ipynb` 제외. 이미 바뀐 노트북은 `git restore kaggle/` 로 되돌림.
- **관련**: `pyproject.toml`
