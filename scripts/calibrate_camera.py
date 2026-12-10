"""카메라 내부 파라미터(초점거리·렌즈 왜곡) 보정.

A4 작업 판(모서리 ArUco 4개)을 손으로 들고 여러 각도로 기울여 찍은 영상에서
마커 16개 모서리가 다 보이고 흔들리지 않은 프레임을 골라 cv2.calibrateCamera 로 계산한다.

    python -X utf8 scripts/calibrate_camera.py \
        --videos C:/AssembleGuide_data/raw/webcam/calib_intrinsic*_TOP.mp4 \
        --check C:/AssembleGuide_data/raw/webcam/D01_P1_01W_TOP.mp4 \
        --old configs/calibration/webcam.yaml

출력: results/calib_intrinsic_{stamp}.yaml (camera_matrix, dist_coeffs, 오차, run_info)
--check 영상이 있으면 옛 값/새 값으로 판 자세 재투영 오차를 비교해 보여 준다.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import cv2
import numpy as np
import yaml

from assembleguide.board.pose import _detector, load_board
from assembleguide.common.run_info import git_info, run_info, save_yaml, timestamp


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--videos", nargs="+", required=True, help="보정용 영상 (glob 가능)")
    p.add_argument("--board", default="configs/board.yaml")
    p.add_argument("--step", type=int, default=3, help="몇 프레임마다 볼지")
    p.add_argument(
        "--max-motion-px", type=float, default=1.0, help="프레임당 모서리 이동 한도(흔들림)"
    )
    p.add_argument(
        "--min-sharpness", type=float, default=60.0, help="마커 영역 라플라시안 분산 하한"
    )
    p.add_argument("--min-diff-px", type=float, default=25.0, help="고른 프레임끼리 최소 평균 차이")
    p.add_argument("--max-frames", type=int, default=60)
    p.add_argument("--check", nargs="*", default=[], help="옛/새 값 비교용 실제 세션 영상")
    p.add_argument("--old", default=None, help="비교할 옛 보정 파일 (top: 아래 값)")
    p.add_argument("--out", default="results")
    return p.parse_args()


def detect(gray: np.ndarray, board: dict, det) -> tuple[np.ndarray, np.ndarray] | None:
    """마커 4개가 다 보이면 (판 mm 점 16x3, 픽셀 점 16x2)."""
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return None
    found = {int(i): c[0] for c, i in zip(corners, ids.ravel(), strict=True)}
    want = sorted(board["marker_corners_mm"])
    if not all(m in found for m in want):
        return None
    obj = np.concatenate([board["marker_corners_mm"][m] for m in want])
    obj = np.column_stack([obj, np.zeros(len(obj))]).astype(np.float32)
    img = np.concatenate([found[m] for m in want]).astype(np.float32)
    return obj, img


def collect(path: str, board: dict, det, args) -> list[tuple[np.ndarray, np.ndarray]]:
    """흔들림 없고 선명한 프레임 후보."""
    cap = cv2.VideoCapture(path)
    out, prev, k = [], None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        k += 1
        if k % args.step:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        r = detect(gray, board, det)
        if r is None:
            prev = None
            continue
        obj, img = r
        moving = prev is None or np.abs(img - prev).max() / args.step > args.max_motion_px
        prev = img
        if moving:
            continue
        x0, y0 = img.min(0).astype(int)
        x1, y1 = img.max(0).astype(int)
        sharp = cv2.Laplacian(gray[max(y0, 0) : y1, max(x0, 0) : x1], cv2.CV_64F).var()
        if sharp >= args.min_sharpness:
            out.append((obj, img))
    cap.release()
    return out


def pick(cands: list, args) -> list:
    """서로 충분히 다른 자세만 남긴다 (같은 자세가 몰리지 않게)."""
    chosen: list = []
    for obj, img in cands:
        if all(np.linalg.norm(img - c[1], axis=1).mean() >= args.min_diff_px for c in chosen):
            chosen.append((obj, img))
    if len(chosen) > args.max_frames:
        idx = np.linspace(0, len(chosen) - 1, args.max_frames).round().astype(int)
        chosen = [chosen[i] for i in idx]
    return chosen


def calibrate(
    views: list, size: tuple[int, int]
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """calibrateCamera (k1 k2 p1 p2, k3 고정) → rms, K, dist, 자세별 오차."""
    obj = [v[0] for v in views]
    img = [v[1] for v in views]
    flags = cv2.CALIB_FIX_K3
    rms, K, dist, rv, tv = cv2.calibrateCamera(obj, img, size, None, None, flags=flags)
    per = []
    for o, i, r, t in zip(obj, img, rv, tv, strict=True):
        proj, _ = cv2.projectPoints(o, r, t, K, dist)
        per.append(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - i) ** 2, 1))))
    return rms, K, dist, np.array(per)


def pnp_errors(path: str, board: dict, det, K, dist, every: int = 15) -> np.ndarray:
    """실제 세션 영상에서 판 자세 재투영 오차 (마커 4개 보이는 프레임)."""
    cap = cv2.VideoCapture(path)
    errs, k = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        k += 1
        if k % every:
            continue
        r = detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), board, det)
        if r is None:
            continue
        o, i = r
        ok, rv, tv = cv2.solvePnP(o.astype(np.float64), i.astype(np.float64), K, dist)
        proj, _ = cv2.projectPoints(o, rv, tv, K, dist)
        errs.append(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - i) ** 2, 1))))
    cap.release()
    return np.array(errs)


def main() -> None:
    args = parse_args()
    git0 = git_info()
    board = load_board(args.board)
    det = _detector(board["aruco"]["dict"])
    videos = sorted({f for v in args.videos for f in glob.glob(v)})
    if not videos:
        raise SystemExit("영상이 없음")

    cands, size = [], None
    for v in videos:
        cap = cv2.VideoCapture(v)
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap.release()
        c = collect(v, board, det, args)
        print(f"{Path(v).name}: 후보 {len(c)}")
        cands += c
    views = pick(cands, args)
    print(f"고른 자세 {len(views)}개 (후보 {len(cands)})")
    if len(views) < 10:
        raise SystemExit("자세가 10개 미만 — 더 기울여 가며 다시 찍기")

    rms, K, dist, per = calibrate(views, size)
    bad = per > max(3 * np.median(per), 1.0)
    if bad.any():
        print(f"오차 큰 자세 {bad.sum()}개 빼고 다시 계산")
        views = [v for v, b in zip(views, bad, strict=True) if not b]
        rms, K, dist, per = calibrate(views, size)

    # 화면 어디까지 점이 찍혔나 (가장자리 덮였는지)
    pts = np.concatenate([v[1] for v in views])
    cover = [
        pts[:, 0].min() / size[0],
        pts[:, 0].max() / size[0],
        pts[:, 1].min() / size[1],
        pts[:, 1].max() / size[1],
    ]

    print(f"\nRMS {rms:.3f} px, 자세별 최대 {per.max():.3f} px")
    print(f"점이 덮은 범위 x {cover[0]:.0%}~{cover[1]:.0%}, y {cover[2]:.0%}~{cover[3]:.0%}")
    print("camera_matrix:", np.round(K, 1).tolist())
    print("dist_coeffs:", np.round(dist.ravel(), 4).tolist())

    check = {}
    if args.check:
        old = None
        if args.old:
            top = yaml.safe_load(open(args.old, encoding="utf-8"))["top"]
            old = (np.array(top["camera_matrix"], float), np.array(top["dist_coeffs"], float))
        for v in args.check:
            row = {}
            for name, (k_, d_) in [("new", (K, dist))] + ([("old", old)] if old else []):
                e = pnp_errors(v, board, det, k_, d_)
                row[name] = {
                    "n": len(e),
                    "median": float(np.median(e)) if len(e) else None,
                    "p90": float(np.percentile(e, 90)) if len(e) else None,
                    "over_2px": float((e > 2.0).mean()) if len(e) else None,
                }
            check[Path(v).name] = row
            print(
                f"{Path(v).name}: "
                + ", ".join(
                    f"{n} 중앙 {r['median']:.2f} / 90% {r['p90']:.2f} px, 2px 초과 {r['over_2px']:.0%}"
                    for n, r in row.items()
                    if r["n"]
                )
            )

    stamp = timestamp()
    out = Path(args.out) / f"calib_intrinsic_{stamp}.yaml"
    save_yaml(
        out,
        {
            "run": run_info(args, data={"videos": videos}, git=git0),
            "resolution_wh": list(size),
            "n_views": len(views),
            "rms_px": float(rms),
            "per_view_max_px": float(per.max()),
            "coverage_xy": cover,
            "camera_matrix": np.round(K, 3).tolist(),
            "dist_coeffs": np.round(dist.ravel(), 6).tolist(),
            "check_pnp_reprojection": check,
        },
    )
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
