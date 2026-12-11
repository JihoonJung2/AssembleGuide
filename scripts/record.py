"""웹캠 촬영 도구: 미리보기(마커 확인) + 녹화. 상단·측면 2대를 같이 녹화한다.

    python scripts/record.py --top 2 --side 0 --settings      # 설정 맞추기 (s 로 설정창)
    python scripts/record.py --top 2 --side 0 --names calib_empty calib_stack calib_wave
    python scripts/record.py --top 1 --name D1_R2x2            # 상단만, 이름 하나

키: r 녹화 시작/정지 · n 다음 이름 (--names 순서, 없으면 터미널 입력) · s 설정창(--settings 일 때)
    · q / Esc / 창 X 종료. 한/영이 한글이어도 됨 (ㄱ ㅜ ㄴ ㅂ)
상단 미리보기에 찾은 마커 ID 를 표시한다 (4개 = 초록).
저장: --out 폴더/{name}_TOP.mp4, _SIDE.mp4 + 프레임별 시각 {name}_TOP_ts.csv (frame, t_s)
같은 이름이 있으면 덮어쓰지 않고 {name}_2, _3 ... 로 저장한다.

카메라 여는 방식 (트러블슈팅 24)
- 녹화: MSMF. OpenCV 5.0 DirectShow 는 MJPG 요청을 무시해 1280x720 에서 10 fps 로 묶인다.
- --settings: DirectShow 로 열어 s 로 드라이버 설정창(노출·화이트밸런스·초점·60 Hz)을 띄운다.
  설정은 카메라에 남아서 MSMF 로 다시 열어도 유지된다 (12/8 확인). 이 모드에선 녹화 안 함.
카메라마다 따로 스레드에서 읽고 저장해 두 대가 서로를 늦추지 않는다.
"""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from assembleguide.board.pose import estimate_pose


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--top", type=int, required=True, help="상단 카메라 번호")
    p.add_argument("--side", type=int, default=None, help="측면 카메라 번호 (없으면 상단만)")
    p.add_argument("--name", default="test", help="파일 이름 앞부분 (세션 ID 또는 D1_블록)")
    p.add_argument("--names", nargs="+", default=None, help="녹화 이름 순서. n 으로 다음 이름")
    p.add_argument("--out", type=Path, default=Path("C:/AssembleGuide_data/raw/webcam"))
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument(
        "--side-rotate",
        type=int,
        choices=[0, 90, 180, 270],
        default=0,
        help="측면 영상을 시계 방향으로 돌려 저장 (카메라를 눕혀 단 경우)",
    )
    p.add_argument(
        "--settings", action="store_true", help="설정 모드: DirectShow 로 열고 s 로 설정창"
    )
    return p.parse_args()


def open_cam(index: int, args, settings: bool = False) -> cv2.VideoCapture:
    """카메라 열기: 녹화는 MSMF(30 fps), 설정 모드는 DirectShow(설정창용). 해상도·fps·MJPG 설정."""
    apis = [cv2.CAP_DSHOW] if settings else [cv2.CAP_MSMF, cv2.CAP_DSHOW]
    for api in apis:
        cap = cv2.VideoCapture(index, api)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, args.fps)
        for _ in range(60):  # 켜질 때 처음 몇 프레임은 비어 있을 수 있음 (최대 약 2초)
            ok, _f = cap.read()
            if ok:
                name = "DSHOW" if api == cv2.CAP_DSHOW else "MSMF"
                w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                print(f"카메라 {index}: {name} {w:.0f}x{h:.0f}")
                return cap
            time.sleep(0.03)
        cap.release()
    raise RuntimeError(
        f"카메라 {index} 를 열 수 없거나 프레임이 안 나옴: 다른 프로그램(카메라 앱, 줌, 남은 python)이 "
        "쓰고 있거나 번호가 바뀜. 창을 다 닫고 USB 를 다시 꽂은 뒤 번호 확인"
    )


# 시계 방향 회전 각도 → OpenCV 회전 코드
ROTATE_CODES = {
    0: None,
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


class CamThread:
    """카메라 1대: 스레드에서 계속 읽고, 녹화 중이면 바로 저장 + 프레임 시각 기록."""

    def __init__(self, key: str, cap: cv2.VideoCapture, fps: int, rotate: int = 0):
        self.key, self.cap, self.fps = key, cap, fps
        self.rotate = ROTATE_CODES[rotate]
        self.lock = threading.Lock()
        self.frame: np.ndarray | None = None
        self.writer: cv2.VideoWriter | None = None
        self.ts: list[float] = []
        self.t0 = 0.0
        self.fails = 0
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while self.running:
            ok, f = self.cap.read()
            t = time.perf_counter()
            if not ok:
                self.fails += 1
                time.sleep(0.01)
                continue
            self.fails = 0
            if self.rotate is not None:  # 카메라를 눕혀 단 경우: 저장 전에 돌려 영상 파일부터 똑바로
                f = cv2.rotate(f, self.rotate)
            with self.lock:
                self.frame = f
                if self.writer is not None:
                    self.writer.write(f)
                    self.ts.append(t - self.t0)

    def start(self, path: Path, t0: float) -> None:
        """녹화 시작 (t0 = 두 카메라 공통 시작 시각)."""
        with self.lock:
            h, w = self.frame.shape[:2]
            self.writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h)
            )
            self.ts, self.t0 = [], t0

    def stop(self, path: Path) -> tuple[int, float]:
        """녹화 정지 → (프레임 수, 실제 fps). 프레임 시각은 {영상}_ts.csv."""
        with self.lock:
            w, ts, self.writer = self.writer, self.ts, None
        w.release()
        lines = ["frame,t_s"] + [f"{i},{t:.4f}" for i, t in enumerate(ts)]
        path.with_name(path.stem + "_ts.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else 0.0
        return len(ts), fps

    def latest(self) -> np.ndarray | None:
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def close(self) -> None:
        self.running = False
        self.thread.join(timeout=2)
        self.cap.release()


def free_name(out: Path, name: str, keys) -> str:
    """같은 이름 파일이 있으면 name_2, name_3 ... (덮어쓰지 않음)."""
    cand, i = name, 1
    while any((out / f"{cand}_{k}.mp4").exists() for k in keys):
        i += 1
        cand = f"{name}_{i}"
    return cand


# 한/영이 한글이어도 되게: q=ㅂ r=ㄱ n=ㅜ s=ㄴ (같은 자판 자리), 대문자도
KEYS = {
    "q": {ord("q"), ord("Q"), ord("ㅂ"), ord("ㅃ"), 27},  # 27 = Esc
    "r": {ord("r"), ord("R"), ord("ㄱ"), ord("ㄲ")},
    "n": {ord("n"), ord("N"), ord("ㅜ")},
    "s": {ord("s"), ord("S"), ord("ㄴ")},
}
WIN = "record (r/n/s/q)"


def read_key(delay_ms: int) -> str | None:
    """눌린 키 → 'q' / 'r' / 'n' / 's' / None. 창을 X 로 닫아도 'q'."""
    code = cv2.waitKeyEx(delay_ms)
    if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
        return "q"
    return next((k for k, codes in KEYS.items() if code in codes), None)


def overlay(frame: np.ndarray, text: str, color) -> np.ndarray:
    out = frame.copy()
    cv2.putText(out, text, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    return out


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    caps = {"TOP": open_cam(args.top, args, args.settings)}
    if args.side is not None:
        caps["SIDE"] = open_cam(args.side, args, args.settings)
    rot = {"TOP": 0, "SIDE": args.side_rotate}
    cams = {k: CamThread(k, c, args.fps, rot[k]) for k, c in caps.items()}
    names = list(args.names or [args.name])
    idx, name = 0, names[0]
    recording, saved_name, t_rec, pose, n = False, "", 0.0, None, 0
    mode = "설정 모드 (s 설정창, 녹화 안 됨)" if args.settings else "r 녹화 · n 다음 이름"
    print(f"{mode} · q 종료 / 이름 순서: {names}")
    while True:
        frames = {k: c.latest() for k, c in cams.items()}
        if any(f is None for f in frames.values()):
            if any(c.fails > 120 for c in cams.values()):
                print("프레임을 못 읽음. 카메라 연결 확인")
                break
            time.sleep(0.01)
            continue
        n += 1
        if n % 5 == 0 or pose is None:  # 마커 확인은 가끔 (미리보기용)
            pose = estimate_pose(frames["TOP"], None)
        ok4 = len(pose.markers) == 4
        rec = f"REC {time.perf_counter() - t_rec:5.1f}s  " if recording else ""
        label = saved_name if recording else name
        top = overlay(
            frames["TOP"],
            f"{rec}{label}  markers {pose.markers}",
            (0, 200, 0) if ok4 else (0, 0, 255),
        )
        if recording:
            cv2.circle(top, (top.shape[1] - 30, 30), 12, (0, 0, 255), -1)
        views = [cv2.resize(top, (640, 360))]
        if "SIDE" in frames:
            side = overlay(frames["SIDE"], "SIDE", (255, 255, 0))
            sh, sw = side.shape[:2]  # 돌려서 세로 화면이 돼도 비율 유지 (높이 360 에 맞춤)
            views.append(cv2.resize(side, (round(sw * 360 / sh), 360)))
        cv2.imshow(WIN, np.hstack(views))
        key = read_key(15)
        if key == "q":
            break
        if key == "s":
            if args.settings:
                for c in caps.values():
                    c.set(cv2.CAP_PROP_SETTINGS, 1)  # 드라이버 설정창: 노출·WB·초점·전원 주파수
            else:
                print(
                    "설정창은 --settings 로 연 창에서만 (DirectShow). q 로 닫고 --settings 로 다시"
                )
        if key == "n" and not recording:
            if args.names:
                idx = min(idx + 1, len(names) - 1)
                name = names[idx]
                print(f"다음 이름: {name}" + ("  (마지막)" if idx == len(names) - 1 else ""))
            else:
                name = input("새 이름 (예 D01_P2_01): ").strip() or name
        if key == "r" and not args.settings:
            if recording:
                for k, c in cams.items():
                    cnt, fps = c.stop(args.out / f"{saved_name}_{k}.mp4")
                    warn = "  ← 30 fps 보다 많이 낮음!" if fps < args.fps * 0.8 else ""
                    print(f"[saved] {saved_name}_{k}.mp4  {cnt}프레임, 실제 {fps:.1f} fps{warn}")
                print(f"        ({time.perf_counter() - t_rec:.1f}s)")
                recording = False
            else:
                saved_name = free_name(args.out, name, cams)
                if saved_name != name:
                    print(f"[주의] {name} 이 이미 있어 {saved_name} 로 저장")
                t_rec = time.perf_counter()
                for k, c in cams.items():
                    c.start(args.out / f"{saved_name}_{k}.mp4", t_rec)
                recording = True
                print(f"[REC] {saved_name}")
    if recording:
        for k, c in cams.items():
            c.stop(args.out / f"{saved_name}_{k}.mp4")
        print(f"[saved] {saved_name} (q 로 종료하며 저장)")
    for c in cams.values():
        c.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
