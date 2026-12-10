# 트러블슈팅 기록

겪은 문제와 해결을 쌓아두는 곳. 같은 문제가 다시 나면 여기부터 찾는다.
새 항목은 맨 위에 추가하고, 형식은 **증상 → 원인 → 해결 → 관련 파일**.

| 분류 | 항목 |
| --- | --- |
| 촬영·판 | [1](#1-판-펴기-후-레고판이-테두리보다-21-크게-나옴) [2](#2-화면-끝-마커가-인식-안-됨) [3](#3-d2-영상-수가-세션-수보다-많음) [26](#26-웹캠이-번호로-안-열리거나-10-fps-로만-찍힘-opencv-50-directshow) [27](#27-웹캠-화면에-가로-줄무늬가-흐름-조명-깜빡임) |
| D1 자동 크롭 | [4](#4-사람-몸-그림자를-블록으로-잡음) [5](#5-영상-중간부터-놓기를-하나도-못-찾음) [6](#6-손이-찍힌-크롭이-섞임) [7](#7-놓기-횟수가-15번보다-적게-잡힘) [31](#31-웹캠에서-노랑-블록-놓기를-적게-찾음-옆면이-피부색) |
| 학습·실험 | [8](#8-kaggle에서-데이터-폴더를-못-찾음) [9](#9-torchload-가-헤드-파일을-못-읽음-weights_only) [10](#10-헤드를-붙이면-색을-헷갈림) [11](#11-깨진-jpg-때문에-스크립트가-멈춤) [14](#14-헤드-검증-점수가-학습한-블록을-외운-정도를-잼) [15](#15-시험-실행이-커밋된-splits-파일을-덮어씀) [16](#16-kaggle-노트북-마지막-셀-syntaxerror-unterminated-string) [17](#17-yolo-학습이-우리-mlflow-기록에-섞임) [18](#18-d1-새-블록-영상만-어둡게-찍힘-자동-노출) [32](#32-다른-헤드로-평가하면-헤드-파일이-설정과-다름-오류) |
| 실시간 앱 | [20](#20-측면-카메라가-1층-블록을-층-모름음수-높이으로-판정) [21](#21-한-단계가-보류되면-다음-단계들이-줄줄이-오류) [22](#22-실시간-앱이-면적설정값을-안-씀) [23](#23-실시간-앱에서-일반-블록을-경사-블록으로-오인-크롭-모양-차이) [24](#24-d2-세션-대부분이-측면-시간-차이가-없어-앱이-안-돌거나-1단계에서-멈춤) [28](#28-웹캠-측면에서-1층-블록이-층-모름-높이-25-mm) [29](#29-웹캠-상단에서-pose3d_unreliable-이-자주-뜸-렌즈-왜곡) [30](#30-웹캠에서-b2x2-를-b2x2s-로-오인-폰-등록-사진과-도메인-차이) [33](#33-웹캠-영상에-폰-기준-설정을-쓰면-블록-오인--장치별-설정) [34](#34-폰-스트림-서버가-시작하자마자-initial-empty-reference-not-usable) [35](#35-블록을-제대로-놓았는데-reverse_change_review-로-보류-적층옆면-가림) [36](#36-폰상단만에서-블록을-놓아도-판정-요청이-안-나옴) [37](#37-폰-스트림에서-판정-직후-다음-단계-놓기를-놓침) [38](#38-쌍둥이-블록-오인으로-단계가-계속-막힘--작업자-맞음-버튼) [39](#39-트랙-2폰-resnet18-이-실제-앱에서-쌍둥이를-전부-틀림-dinov2-검토--트랙-2-dinov2) [40](#40-한-단계가-막히면-세션-전체가-멈춤--넘어가기-버튼-단계별-채점) [41](#41-손을-빼자마자-다음-블록을-놓으면-판정이-끊겨-세션이-멈춤) |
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

### 26. 웹캠이 번호로 안 열리거나 10 fps 로만 찍힘 (OpenCV 5.0 DirectShow)
- **증상**: `VIDEOIO(DSHOW): ... can't be used to capture by index`, 또는 녹화가 30 fps 로 저장되는데 실제로는 10 fps (18.6초에 183프레임 → 재생하면 3배 빨리 감기, 앱 시간 계산이 다 틀림).
- **원인**: OpenCV 5.0 DirectShow 가 MJPG 요청을 무시하고 YUY2 로 받음 → USB 대역폭 때문에 1280×720 에서 10 fps. MSMF 로 열면 MJPG 30 fps. 노출 값(-5~-7)과는 무관했음.
- **해결**: `scripts/record.py` 녹화는 MSMF, 설정창(s)이 필요할 때만 `--settings`(DirectShow)로 연다. 설정창에서 바꾼 노출 등은 카메라에 남아 MSMF 로 다시 열어도 유지됨(노출 -9 → MSMF 밝기 104 로 확인).
  카메라마다 스레드로 읽고 저장하고, 녹화 끝에 실제 fps 를 출력 + 프레임별 시각 `{이름}_TOP_ts.csv` 저장. 30 fps 의 80% 미만이면 경고.
- **같이 고친 것**: 같은 이름이면 덮어쓰던 것 → `{이름}_2` 로 저장 (12/8 녹화 3개가 덮어써져 잃음). `--names a b c` 로 이름 순서를 주면 n 키로 터미널 입력 없이 다음 이름.
- **관련**: `scripts/record.py`, `docs/webcam_shoot.md`

### 27. 웹캠 화면에 가로 줄무늬가 흐름 (조명 깜빡임)
- **증상**: 상단·측면 화면에 밝고 어두운 가로 띠가 보이고 천천히 움직임.
- **원인**: 형광등·LED 가 전원 주파수(한국 60 Hz)로 깜빡이는데 노출 시간이 그 주기와 안 맞음. 영상 차분(변화 검출·층 판정)에서 띠가 "바뀐 곳"으로 잡힐 수 있음.
- **해결**: 카메라 설정창(`record.py` 에서 s)에서 **전원 주파수(Powerline frequency / 깜빡임 방지) = 60 Hz**, 노출을 1/60 s·1/120 s 처럼 1/60 의 배수로 수동 고정. 안 되면 스탠드 조명을 켜서 천장등 비중을 줄임.
- **관련**: `docs/webcam_shoot.md`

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

### 31. 웹캠에서 노랑 블록 놓기를 적게 찾음 (옆면이 피부색)
- **증상**: 웹캠 촬영 Y2x2 12번 중 8번, Y2x8 14번 중 2번만 찾음. 빨강·파랑은 12~13번 정상.
- **원인**: 웹캠에서 노랑 블록 **옆면**(어둡고 채도 낮음)이 피부색 범위(H 8~25, S 30~130)에 들어가 손 없는 프레임도 피부 580~1000 mm² (기준 300) → 손으로 보고 버림.
- **해결**: `--skin-edge-only`: 화면 가장자리에 닿은 피부색 덩어리만 손으로 친다 (손은 팔과 이어져 화면 밖까지 감). 손 없는 프레임 0, 손 있는 프레임은 그대로 잡힘. 기본은 꺼짐(폰 데이터 추출 동작 유지). 웹캠 4종 12/12/13/14번.
- **관련**: `scripts/extract_d1.py` (`skin_mm2`)

## 학습·실험

### 32. 다른 헤드로 평가하면 "헤드 파일이 설정과 다름" 오류
- **증상**: `domain_check.py --heads <다른 헤드>` / `d1_fixed_eval.py --head-path <다른 헤드>` 가 `ValueError: 헤드 파일이 설정과 다름 ... md5` 로 멈춤.
- **원인**: `fetch_head` 가 `recog.head_hub.md5`(배포 헤드 한 파일의 md5)로 **어떤 경로든** 검사. 다른 seed·증강 헤드는 당연히 md5 가 다름.
- **해결**: 설정 경로와 다른 헤드를 쓸 때는 `head_hub` 를 `None` 으로 넘겨 md5 검사·HF 다운로드를 건너뜀 (배포 헤드는 그대로 검사).
- **관련**: `src/assembleguide/recog/head.py` (`fetch_head`), `experiments/exp2_recog/domain_check.py`, `d1_fixed_eval.py`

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

### 24. D2 세션 대부분이 측면 시간 차이가 없어 앱이 안 돌거나 1단계에서 멈춤
- **증상**: GUI 에서 "could not convert string to float: ''" (SIDE 보정 칸이 빔). `--side-offset 0` 으로 돌리면 상단은 맞게 봤는데 판정 구간이 "Interrupted stable window" 로 끊기고 다음 단계가 전부 보류.
- **원인**: 폰 2대로 따로 녹화해서 세션마다 측면 영상 시작 시각이 다름. 보정 파일 표에는 수기로 잰 2개 세션만 있었음. 0 으로 두면 측면에서 아직 손이 움직이는 장면이 상단의 "손 뺀 뒤" 시점에 붙어 움직임으로 잡힘.
- **해결**: `scripts/estimate_side_offset.py` — 두 영상의 움직임 그래프를 교차상관해 시간 차이 추정. D01_P1_01 수기값 +1.30 을 그대로 재현. 조정용 세션 값을 `configs/calibration/d2.yaml` 의 `side_offset_s` 에 추가. 웹캠 2대 동시 녹화는 0.
- **관련**: `scripts/estimate_side_offset.py`, `configs/calibration/d2.yaml`, `src/assembleguide/app.py` (GUI 빈 칸 오류 메시지)

### 28. 웹캠 측면에서 1층 블록이 층 모름 (높이 ~25 mm)
- **증상**: 웹캠 세션 D01_P1_01W 1단계 R2x4 를 1층에 놓았는데 `layer_unknown`. 측면 높이가 25.5~26.3 mm (1층 19.2, 2층 38.4 사이).
- **원인**: 층 추정은 덩어리 **윗변(스터드 포함)** 높이를 19.2 mm 배수와 비교한다. 그런데 `side.base_y` 를 판 **표면** 줄(y≈400)로 잡아서, 블록 높이 19.2 + 스터드 ~4.5 + 판 스터드 높이만큼 더 높게 나옴.
- **해결**: `base_y` 를 판 표면에서 스터드 높이(~11 px)만큼 위로 → 389. 다시 돌리니 1층 블록 정상(1층). 폰 보정(`d2.yaml`)도 같은 기준으로 잡혀 있었음.
- **관련**: `configs/calibration/webcam.yaml` 의 `side.base_y`, `src/assembleguide/layer/estimate.py`

### 29. 웹캠 상단에서 pose3d_unreliable 이 자주 뜸 (렌즈 왜곡)
- **증상**: 웹캠 세션에서 3단계부터 "No sufficiently complete observations" (프레임 대부분 `pose3d_unreliable`).
- **원인**: 웹캠 광각 렌즈의 **배럴 왜곡**(가장자리가 휘어 보임). 왜곡 계수 0 이면 마커 재투영 오차 6.5 px → 기준 `max_reprojection_error_px: 2.0` 을 넘어 3D 자세를 버림.
- **임시 해결**: 마커 위치로 k1 만 맞춤 → 1.9 px. 경계값이라 손·조명에 따라 자주 넘음. 초점거리 f=750 도 가정값.
- **해결**: `scripts/calibrate_camera.py` — **마커 종이째** 손으로 들고 여러 각도로 기울여 찍은 영상(레고판만 기울이면 소용없음)에서 흔들림 없는 17자세로 calibrateCamera. RMS 1.0 px, 웹캠 세션 판 재투영 중앙 1.96 → 0.80 px, 2 px 초과 24~45% → 0%. 앱의 `pose3d_unreliable` 사라짐.
  내부 파라미터는 렌즈 값이라 카메라를 옮겨도 그대로 (초점·해상도만 바꾸지 않으면).
- **관련**: `scripts/calibrate_camera.py`, `configs/calibration/webcam.yaml` 의 `top.camera_matrix`·`dist_coeffs`, `results/calib_intrinsic_261208_1825.yaml`

### 30. 웹캠에서 B2x2 를 B2x2S 로 오인 (폰 등록 사진과 도메인 차이)
- **증상**: D01_P1_01W 2단계 B2x2 → B2x2S 5/5 프레임 (WRONG_BLOCK, 오경보). 새 블록을 웹캠 크롭(`data/d1_fixed`)으로 등록해도 똑같음. D02_P1_01W 2단계 R2x4 도 R2x2S 와 표가 갈려 보류.
- **원인(추정)**: 기존 6종 등록은 **폰 크롭**(약 4 px/mm)인데 웹캠 상단은 약 2.25 px/mm 로 해상도가 낮고 색이 더 진하며 판 가운데 조명 반사가 있다. 스터드 4개가 뭉개지면 "스터드 줄 + 매끈한 면" 인 경사 블록과 비슷해진다. #23 의 크롭 방식 차이(train/serve skew)와 같은 계열의 카메라 차이.
- **확인 (12/9)**: 8종 모두 웹캠 크롭으로 등록(`--no-registry --data-dir data/d1_webcam`)해도 그대로 B2x2S (0.82~0.87). 앱이 자른 크롭을 저장해 보니
  ① 판 가운데 **조명 반사로 블록 윗면이 허옇게** 뜸 (D01 B2x2, D02 R2x4 모두) ② 여백에 옆 블록이 들어옴. 옆 블록 픽셀을 판 색으로 칠해도 5프레임 중 1개만 B2x2 로 바뀜 → **주원인은 반사**.
  실험 2 웹캠 시험지(`results/exp2_d1_fixed_261209_2018`)에서도 폰 등록 기존 블록이 같은 쪽으로 무너짐 (R2x2→R2x2S 65%, B2x2→B2x2S 40%, 5-shot).
- **해결 후보**: 조명을 옆으로 옮기거나 종이·트레이싱지로 확산해 반사 줄이기(하드웨어, 원리상 맞는 수정). 시험 데이터 보고 임계값을 고치는 건 안 됨.
- **관련**: `data/registry/base6_*.npz`, `scripts/build_registry.py`, `src/assembleguide/app.py --data-dir`
- **후속 (12/10)**: #33 장치별 설정으로 웹캠 헤드·웹캠 등록을 쓰면 D01_P1_01W 2단계 B2x2 정답.

### 33. 웹캠 영상에 폰 기준 설정을 쓰면 블록 오인 → 장치별 설정
- **증상**: `--device` 없이(기본 = DINOv2 + 폰 학습 헤드 + 폰 등록 파일) D01_P1_01W 를 돌리면 2단계 B2x2 가 `WRONG_BLOCK 5/5` 로 멈춤 (#30 과 같음).
- **원인**: 헤드·기존 블록 등록이 폰 사진 기준. 웹캠은 해상도·색·반사가 달라 쌍둥이(B2x2↔B2x2S)가 무너짐 (실험 2 README 7.8·7.9).
- **해결**: 장치별 설정 `configs/device_{webcam,phone}.yaml` + 앱 `--device webcam` (ResNet18 + 웹캠 섞어 학습한 헤드 r3 + 웹캠 크롭으로 만든 등록 `base6_resnet18_webcam.npz`). 같은 영상에서 1·2단계 정답.
  등록 파일은 실험과 같은 크롭으로 만들었는지 다시 쟀음: 웹캠 검증 8종 5-shot 91.8% (실험 seed 0 = 92.0%).
- **남은 문제**: 3단계(Y2x8)는 인식은 맞는데(0.93~0.95) 변화 검출 안전장치 `reverse_change_review` 로 보류가 반복됨 → 인식이 아니라 변화 검출 쪽. 따로 확인 필요.
- **관련**: `configs/device_*.yaml`, `src/assembleguide/common/config.py`, `scripts/build_registry.py --device`, `runs/realtime/dev_webcam_D01W`

### 34. 폰 스트림 서버가 시작하자마자 "Initial empty reference not usable"
- **증상**: `scripts/ws_replay.py` 로 D2 상단 영상을 `/ws/frames` 에 보내면 바로 error. 앱은 첫 프레임을 빈 판 기준 영상으로 쓰고 **시각 2초 안**이어야 하는데 실패.
- **원인**: 연결하자마자 프레임을 보냈는데 서버는 모델(ResNet18·MediaPipe)을 불러오느라 몇 초 걸림 → 그동안 프레임은 쌓였다 버려지고, 앱이 받은 첫 프레임의 시각이 이미 2초를 넘음(또 손이 들어온 장면일 수 있음).
- **해결**: 서버가 모델을 다 불러오면 `{"type": "ready"}` 를 보내고, **보내는 쪽은 ready 뒤부터** 프레임 전송. 준비 전 프레임은 버리고, 시각 0 = 앱이 처음 받은 프레임. 폰 화면도 ready 전엔 "준비 중" 표시.
- **관련**: `server/stream.py` (QueueSource on_ready), `scripts/ws_replay.py`

### 35. 블록을 제대로 놓았는데 `reverse_change_review` 로 보류 (적층·옆면 가림)
- **증상**: 웹캠 D01_P1_01W 3단계(Y2x8), 폰 D02 조정용 세션 2층 단계에서 인식·위치가 맞는데 "확정된 블록이 사라짐" 안전장치로 보류가 반복됨.
- **원인**: 안전장치는 기준 영상에 있던 블록 색이 지금 바뀌면 "사라짐"으로 본다. 그런데 (1) 웹캠이 살짝 비스듬해 R2x4 옆면 빨간 띠(53 mm², 최소 50 mm² 바로 위)가 찍혔고 아래에 Y2x8 을 붙이자 가려짐, (2) 2층 블록이 1층 블록을 덮으면 1층 색이 바뀜. 둘 다 정상인데 "사라짐"으로 잡힘.
- **해결**: `change.reverse` 설정. 사라진 영역이 `min_area_mm2`(200) 보다 작거나, 그 영역의 60% 이상이 **지금 프레임에서도 블록 색(= 위에 뭔가 덮임)** 이거나 새 블록 바로 옆이면 무시. 블록을 진짜로 빼면 그 자리에 판 초록이 드러나므로 여전히 잡힌다. CLAUDE.md 적층 규칙("2층이 아래를 가려도 1층을 다시 판정하지 않음")과 같은 뜻. `ignore_occluded: false` = 이전 동작.
  처음엔 "새 블록 근처"만 봤는데, 앞 단계가 보류인 채 두 블록이 한꺼번에 판정되면 가장 큰 변화(다른 블록) 근처만 봐서 놓침 → "지금도 블록 색인가"로 바꿈.
- **결과(조정용만)**: D02_P1_01 3단계 보류 → 정답 (2층 단계까지 진행). 시험 세션은 안 봄.
- **관련**: `src/assembleguide/app.py` (`reverse_is_occlusion`, `change_guard`), `configs/default.yaml` `change.reverse`

### 36. 폰(상단만)에서 블록을 놓아도 판정 요청이 안 나옴
- **증상**: 폰 모드로 D2 상단 영상을 돌리면 몇 단계 뒤 손이 들어왔다 나가도 `IDLE (await_hand)` 그대로. 12/8 웹캠 2대에선 같은 장면이 판정됨.
- **원인**: 손 게이트는 **손이 검출돼야** 무장한다. 위에서 내려다본 손(손등·손끝만 보임)을 MediaPipe 가 자주 놓치는데, 2대일 땐 측면 카메라가 대신 잡아줬다. D02_P1_01 3단계는 프레임 286~415 동안 손 0번, 움직임 85/169 프레임.
- **해결**: `realtime.hand_gate.motion_arm_frames` — 손이 안 잡혀도 움직임이 연속 N프레임이면 무장. 기본 0(끔), `device_phone.yaml` 만 3. 잘못 무장해도 "변화 없음(keep_reference_no_change)"으로 끝나 해가 적다.
- **남은 점**: 폰을 손에 들면 화면 전체가 흔들려 움직임이 계속 잡힘 → 조용해질 때까지 판정이 늦어질 수 있음. 필요하면 펴진 판 좌표에서 움직임 측정.
- **관련**: `src/assembleguide/hand/gate.py` (`HandGate(motion_arm_frames)`), `configs/device_phone.yaml`

### 37. 폰 스트림에서 판정 직후 다음 단계 놓기를 놓침
- **증상**: `ws_replay.py` 로 초당 10장 보내면 2단계를 통째로 놓침. 판정 직후 프레임 시각이 11.8→17.3 s, 21.0→26.2 s 로 5초씩 비어 있음.
- **원인**: 판정은 프레임 5장을 차례로 관찰하는데 1080×1920 CPU 에서 한 장에 약 1초(변화 검출 안전장치 454 ms + 위치 351 ms + 인식 201 ms). 그동안 앱 루프가 멈춰 들어온 프레임이 버려짐(줄 크기 2).
- **해결**: (1) 한 판정 안에서 기준 영상 펴기를 한 번만 계산(캐시), (2) 폰 설정 `judge.judge_frames: 3`, `min_agreeing_frames: 2` (과반 다수결 유지). 해상도 줄이기(폰 720p 보정)는 다음 단계.
- **관련**: `src/assembleguide/app.py` (`ref_rect_cache`), `configs/device_phone.yaml`

### 38. 쌍둥이 블록 오인으로 단계가 계속 막힘 → 작업자 '맞음' 버튼
- **증상**: ResNet18 폰 모드에서 B2x2 를 B2x2S 로 봐(3/3) `WRONG_BLOCK` 보류. 뒤 단계가 다 `previous_step_unconfirmed`·`extra_change_review` 로 막혀 끝까지 못 감 (D01 조정용 3개, D02_P1_01 4단계).
- **원인**: 같은 색·같은 면적의 쌍둥이는 모양 특징만으로 가려야 해서 가장 어려움. 인식이 100% 가 아닌 이상 한 번 틀리면 세션 전체가 멈춤.
- **해결**: 위치·회전·층은 맞고 **기대 블록과 색·면적이 같은 블록으로 봤을 때만** '맞음' 버튼을 연다 (`realtime.operator_confirm`, `operator_confirm_twins_only`). 앱은 `C` 키, 폰은 `{"type":"confirm"}`. 누르면 그 단계를 정답으로 넘기고 `action="operator_confirm"` 으로 따로 기록 → 실험 1 시스템 정확도에는 안 섞고, 실험 4 에선 도움 요청 수로 센다. R2x2 자리에 B2x2 를 놓은 진짜 오류(색이 다름)는 못 넘김.
- **관련**: `src/assembleguide/app.py` (`operator_confirm`, `confirm_requested`), `server/stream.py` (`QueueSource.confirm`)

### 39. 트랙 2(폰) ResNet18 이 실제 앱에서 쌍둥이를 전부 틀림 (DINOv2 검토 → 트랙 2 DINOv2)
- **증상**: 폰 모드 ResNet18 로 D2 조정용을 돌리면 B2x2 를 B2x2S 로 봐서(3/3) D01 세션 3개가 2단계에서 멈춤. D1 시험지에선 ResNet18 93.7% vs DINOv2 95.4% 라 차이가 작았는데.
- **원인**: 앱 크롭은 블록 주변 8 mm 여백까지 잘라서 옆에 붙은 블록(빨간 R2x4)이 같이 찍힘. ResNet18 은 이걸 경사면으로 읽음. D1 크롭은 블록 하나만 놓고 찍어 이런 경우가 없었음 → 깨끗한 사진 정확도만으로는 실제 앱 성능을 다 못 봄.
- **확인 (조정용만)**: 앱 크롭 63장(단계별 첫 판정) ResNet18 84.1% vs DINOv2 100%, B2x2 0/10 vs 10/10. 옆 블록을 칠해 지우면 ResNet18 92.1%(B2x2 5/10), DINOv2 96.8%. 앱 끝까지 돌리면 정답 처리 단계 합 9 vs 15. 스트림(D01_P1_01, 초당 10장): 판정 1번 약 1.3 s vs 1.6 s, 왕복 지연 중앙 0.16 vs 0.30 s.
- **결정 (12/10)**: 처음엔 ResNet18 유지로 정했다가, 단계별 채점(#40)에서 '맞음' 버튼이 8번 vs 4번으로 갈려 **트랙 2 만 DINOv2** 로 바꿈 (`configs/device_phone.yaml`, 등록 파일 `data/registry/base6_dinov2_vits14_phone.npz`). 트랙 1(웹캠)은 ResNet18 유지. 남은 쌍둥이 오인은 '맞음' 버튼(#38).
- **관련**: `configs/device_phone.yaml`, `scripts/build_registry.py`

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

### 40. 한 단계가 막히면 세션 전체가 멈춤 → '넘어가기' 버튼, 단계별 채점
- **증상**: 폰 모드 ResNet18 로 D2 조정용 6세션(33단계)을 돌리면 정답 처리 단계 합이 9/33. 한 단계가 보류되면 뒤 단계가 전부 `previous_step_unconfirmed`·`extra_change_review` 로 막힘. 재생에선 '맞음' 버튼을 아무도 안 눌러서 더 나쁘게 나옴.
- **원인**: 앱은 정답이 나와야만 다음 단계로 감. 실제 작업에선 작업자가 오류를 확인하고 계속 조립하는데, 그걸 넘길 방법이 없었음. 평가도 "막히면 끝"이라 단계마다 몇 % 맞는지 알 수 없었음.
- **해결**:
  - '넘어가기' 버튼 (`realtime.operator_skip`). 앱 `S` 키, 폰 `{"type":"skip"}`, 프레임 결과 `skippable`. 보류 중인 단계를 정답 처리 없이 넘기고 `action="operator_skip"` 으로 기록, 요약에 `operator_confirms`·`operator_skips` 를 셈. 넘긴 뒤 기준 영상 = 그 단계 블록이 놓인 마지막 장면.
  - 평가용 `--auto-confirm` (버튼 열리면 바로 누름), `--auto-skip` (WRONG_*·MULTIPLE_ERRORS, 같은 단계 보류 2번, 앞 단계 미확정이면 넘김. 앞 단계 미확정 창은 넘긴 뒤 다음 단계로 다시 판정).
- **확인 (조정용 6세션, 폰 ResNet18, 12/10)**: 33단계 중 시스템 정답 14 + 일부러 넣은 오류 잡음 3 = **17 (52%)**. '맞음' 필요 8 (쌍둥이·낮은 점수), 넘김 5 (MULTIPLE_ERRORS 2·UNKNOWN 3), 영상 끝까지 못 감 3 (D02_P2_01 손 오래 대기). 놓친 오류 0. 같은 조건 DINOv2: 정답 18 + 오류 잡음 3 = **21 (64%)**, '맞음' 4, 넘김 5, 못 감 3 → 백본은 '맞음' 횟수만 바꾸고(8→4) 넘김·못 감 8단계는 두 백본 똑같음. 남은 원인: 손 오래 대기 세션의 `extra_change_review`, 상단만 모드 2층 위치·층(D02 5단계), 오류 블록을 그대로 둔 뒤 다음 단계 관계 판정.
- **관련**: `src/assembleguide/app.py` (`operator_skip`, `skip_requested`, `--auto-confirm`, `--auto-skip`), `server/stream.py` (`QueueSource.skip`), `docs/api.md` 1-5b

### 41. 손을 빼자마자 다음 블록을 놓으면 판정이 끊겨 세션이 멈춤
- **증상**: D02_P2_01(조정용, 손 오래 대기)이 2단계부터 끝까지 `UNKNOWN`(Interrupted stable window) → `extra_change_review` 로 막힘. 두 백본 똑같음.
- **원인**: 손을 오래 대는 게 아니라 **손 뺀 뒤 다음 손까지 간격이 0.67~0.77 s** 로 짧음 (D02_P1_01 은 1.2~2.0 s, 사람이 찍은 손 라벨 `results/exp1/gt/`). 앱은 0.41 s 조용히 기다린 **뒤에** 판정 사진 3장을 새로 모으는데, 그사이 다음 손이 들어와 움직임 0.0063(기준 0.006)으로 1장 모으고 끊김. 판은 9.80~10.30 s 동안 완전히 정지해 있었는데 그 장면을 못 씀. 기준 영상이 1단계에 멈춘 채 블록이 붙어 늘어나 '블록 두 개가 바뀜' 안전장치에 계속 걸림.
- **해결**: 판정 창이 손·움직임으로 **끊겼을 때만**, 요청 전 조용했던 프레임(손 없음·움직임 기준 미만)으로 `judge_frames` 장을 채움 (`realtime.window.lookback_on_interrupt`, `lookback_max_frames`). 평소 판정·대기 시간(0.41 s)·움직임 기준은 그대로라 손 가림 강건성은 안 바뀜. 결과 `window_stop="lookback_fill"`.
- **확인 (조정용 6세션, 폰 DINOv2, 자동 맞음·넘김)**: D02_P2_01 2~4단계 정답 (전엔 2단계부터 막힘). 나머지 5세션 판정은 전과 똑같음. 33단계 중 판정 맞음 21 → **24 (73%)**. 남은 실패는 상단만 모드 2층(D02 5단계 Y2x2, 6단계 R2x4)과 D01 5단계 `UNKNOWN`.
- **관련**: `src/assembleguide/app.py` (`lookback_fill`, `quiet_buf`), `configs/default.yaml` `realtime.window`
