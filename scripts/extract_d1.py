"""D1 블록 영상 → 판 펴기 + 자동 크롭.

영상 1개 = 블록 1종 (파일 이름 D1_{블록ID}_TOP.mp4). 영상은 빈 판으로 시작해야 한다.
프레임마다: 판 자세 → 판 펴기 → 상태 판단
  - 빈 판과의 차분이 펴진 영상 가장자리에 닿음 = 손·팔이 들어와 있음
  - 판 위에 초록 아닌 색 덩어리가 still_frames 동안 그대로 = 블록이 놓여 있음 (한 번의 '놓기')
    (색으로 찾아서 사람 몸 그림자에 흔들리지 않는다)
놓기마다 가운데 프레임 몇 장을 칸 격자에 맞춰 잘라 저장한다. 판이 비면 빈 판 기준을 새로 잡는다.

    python scripts/extract_d1.py --videos "<영상 폴더>/D1_*_TOP.mp4" --out data/d1
    python scripts/extract_d1.py --videos D1_R2x2_TOP.mp4 --out data/d1 --preview  # 확인 그림만

출력: data/d1/{블록}/{블록}_{번호:04d}.jpg + data/d1/meta.csv (docs/data_format.md 7절)
      data/d1/preview/{영상}.jpg  (놓기마다 크롭 한 장씩 모은 확인용 그림)
"""

from __future__ import annotations

import argparse
import glob
import math
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from assembleguide.board.pose import RectifyGrid, estimate_pose, load_board, rectify
from assembleguide.change.diff import find_change, find_color_blob


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--videos", nargs="+", required=True, help="영상 경로 또는 glob")
    p.add_argument("--block", default=None, help="블록 ID (없으면 파일 이름 D1_{ID}_... 에서)")
    p.add_argument("--out", type=Path, default=Path("data/d1"))
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--step", type=int, default=3, help="N 프레임마다 하나 처리 (30fps → 10fps)")
    p.add_argument(
        "--still-frames", type=int, default=3, help="처리 프레임 기준, 이만큼 그대로면 놓기 (0.3초)"
    )
    p.add_argument("--still-tol-mm", type=float, default=3.0, help="그대로의 기준 (상자 이동 mm)")
    p.add_argument(
        "--merge-gap",
        type=int,
        default=8,
        help="손이 이만큼(처리 프레임) 안에 잠깐 들어왔다 나가고 블록이 그대로면 같은 놓기로 합침",
    )
    p.add_argument(
        "--bg-frames",
        type=int,
        default=5,
        help="이만큼(처리 프레임) 화면이 멈춰 있으면 배경 기준 갱신",
    )
    p.add_argument("--skin-min-mm2", type=float, default=300, help="피부색이 이만큼 보이면 손")
    p.add_argument("--skin-h", type=int, nargs=2, default=[8, 25], help="피부 색상(H) 범위")
    p.add_argument("--skin-s", type=int, nargs=2, default=[30, 130], help="피부 채도(S) 범위")
    p.add_argument("--skin-v", type=int, default=70, help="피부 최소 밝기(V)")
    p.add_argument(
        "--skin-edge-only",
        action="store_true",
        help="화면 가장자리에 닿은 피부색 덩어리만 손으로 침 (웹캠: 노랑 블록 옆면이 피부색으로 잡힘)",
    )
    p.add_argument("--per-placement", type=int, default=3, help="놓기마다 저장할 크롭 수")
    p.add_argument("--crop-margin-mm", type=float, default=8.0, help="칸 바깥으로 더 자를 폭")
    p.add_argument("--snap-tol-mm", type=float, default=4.0, help="칸에 맞출 때 무시할 삐져나옴")
    p.add_argument("--bg", default="plate")
    p.add_argument("--light", default="L1")
    p.add_argument("--source", default="PHONE")
    p.add_argument("--preview", action="store_true", help="크롭 저장 없이 확인 그림만")
    return p.parse_args()


def snap_cells(bbox_mm, stud: float, studs: tuple[int, int], tol: float) -> tuple[int, ...]:
    """변화 상자(mm) → 블록이 차지한 칸 (x, y, sx, sy).

    원근 때문에 옆면이 조금 삐져나오므로 tol 만큼은 무시한다.
    """
    x0, y0, x1, y1 = bbox_mm
    cx0 = max(0, math.floor((x0 + tol) / stud))
    cy0 = max(0, math.floor((y0 + tol) / stud))
    cx1 = min(studs[0], math.ceil((x1 - tol) / stud))
    cy1 = min(studs[1], math.ceil((y1 - tol) / stud))
    return cx0, cy0, max(1, cx1 - cx0), max(1, cy1 - cy0)


def pos9(x: int, y: int, sx: int, sy: int, studs: tuple[int, int]) -> str:
    """판 위 9위치 이름 (docs/data_format.md 7절)."""
    cx, cy = (x + sx / 2) / studs[0], (y + sy / 2) / studs[1]
    col = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else ""
    row = "top" if cy < 1 / 3 else "bottom" if cy > 2 / 3 else ""
    return "_".join(filter(None, (row, col))) or "center"


def block_from_name(path: Path) -> str:
    m = re.match(r"D1_([A-Za-z0-9]+?)_", path.name)
    if not m:
        raise ValueError(f"파일 이름에서 블록 ID 를 못 읽음: {path.name} (--block 으로 지정)")
    return m.group(1)


def process_video(path: Path, block: str, cfg: dict, args) -> tuple[list[dict], list[np.ndarray]]:
    """영상 하나 → 놓기 목록 (각 놓기: 칸, 면적, 크롭 이미지들)."""
    board = load_board(cfg["board"]["config"])
    stud, studs = board["plate"]["stud_mm"], tuple(board["plate"]["studs"])
    grid = RectifyGrid.from_config(cfg["board"], cfg["board"]["config"])
    cap = cv2.VideoCapture(str(path))
    pose, ref, idx = None, None, -1
    still_run, run, prev = 0, [], None
    placements = []
    no_pose = 0

    def close_run():
        """still 구간이 충분하면 놓기 하나로 확정."""
        if len(run) >= args.still_frames:
            placements.append(list(run))
        run.clear()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % args.step:
            continue
        pose = estimate_pose(frame, pose, cfg["board"]["min_markers"], cfg["board"]["pad_px"],
                             cfg["board"]["config"])  # fmt: skip
        if not pose.ok:
            no_pose += 1
            continue
        rect = rectify(frame, pose, grid)
        if ref is None:
            ref = prev = rect  # 영상 첫 프레임 = 배경 기준
            continue
        # 배경 기준 갱신: 직전 프레임과 거의 같은 상태(손 움직임 없음)가 bg_frames 동안 이어지면
        # 지금 화면을 기준으로 삼는다 → 사람 몸 그림자·조명 변화가 기준에 눌어붙지 않는다.
        skin = skin_mm2(rect, grid, args) >= args.skin_min_mm2  # 손이 멈춰 있어도 잡힌다
        moving = find_change(prev, rect, grid, cfg["change"])
        prev = rect
        still_run = 0 if skin or (moving is not None and moving.touches_edge) else still_run + 1
        if still_run >= args.bg_frames:
            ref = rect
        hand = find_change(ref, rect, grid, cfg["change"])
        if skin or (hand is not None and hand.touches_edge):  # 손·팔
            close_run()
            continue
        reg = find_color_blob(rect, grid, cfg["change"])  # 판 위 초록 아닌 색 = 블록
        if reg is None:
            close_run()
            continue
        if run and max(abs(a - b) for a, b in zip(run[-1]["bbox"], reg.bbox_mm, strict=True)) > (
            args.still_tol_mm
        ):
            close_run()
        run.append({"frame": idx, "rect": rect, "bbox": reg.bbox_mm, "area": reg.area_mm2})
    close_run()
    cap.release()
    if no_pose:
        print(f"  [경고] 마커를 못 찾은 프레임 {no_pose}개 (처리 프레임 기준)")

    placements = merge_same(placements, args)
    out, previews = [], []
    for k, frames in enumerate(placements):
        settled = frames[2:] if len(frames) > 4 else frames  # 손 빠진 직후는 흔들릴 수 있음
        bbox = np.median([f["bbox"] for f in settled], axis=0)
        x, y, sx, sy = snap_cells(bbox, stud, studs, args.snap_tol_mm)
        m = args.crop_margin_mm
        # 칸 영역과 실제 보이는 블록(원근으로 윗면이 바깥쪽으로 밀림)을 모두 덮도록
        cx0, cy0 = min(x * stud, bbox[0]), min(y * stud, bbox[1])
        cx1, cy1 = max((x + sx) * stud, bbox[2]), max((y + sy) * stud, bbox[3])
        u0, v0 = map(round, grid.mm_to_px(cx0 - m, cy0 - m))
        u1, v1 = map(round, grid.mm_to_px(cx1 + m, cy1 + m))
        pick = np.linspace(0, len(settled) - 1, min(args.per_placement, len(settled))).round()
        crops = [settled[int(i)] for i in pick]
        for f in crops:
            f["crop"] = f["rect"][max(0, v0) : v1, max(0, u0) : u1]
        rot = "" if sx == sy else (0 if sx > sy else 90)
        out.append({"placement": k, "cell": (x, y, sx, sy), "rot": rot, "crops": crops,
                    "pos": pos9(x, y, sx, sy, studs)})  # fmt: skip
        previews.append(crops[len(crops) // 2]["crop"])
    return out, previews


def skin_mm2(rect: np.ndarray, grid: RectifyGrid, args) -> float:
    """펴진 영상의 피부색 넓이(mm²). HSV: 빨강 블록보다 색상이 주황 쪽(H 큼)이고 채도가 낮다.

    촬영 크롭에서 잰 값: 빨강 블록 H 중앙 6·S 155, 피부 H 11·S 76, 노랑 블록은 S 가 높다.
    """
    hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = (h >= args.skin_h[0]) & (h <= args.skin_h[1]) & (s >= args.skin_s[0])
    m = (m & (s <= args.skin_s[1]) & (v >= args.skin_v)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    if args.skin_edge_only:  # 손은 팔과 이어져 화면 밖까지 간다. 판 가운데 떠 있는 덩어리는 버림
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        hh, ww = m.shape
        keep = [
            i
            for i in range(1, n)
            if st[i, 0] == 0
            or st[i, 1] == 0
            or st[i, 0] + st[i, 2] >= ww
            or st[i, 1] + st[i, 3] >= hh
        ]
        return float(np.isin(lab, keep).sum()) / grid.px_per_mm**2
    return float(m.sum()) / grid.px_per_mm**2


def merge_same(placements: list[list[dict]], args) -> list[list[dict]]:
    """손이 잠깐(merge_gap 이내) 들어왔다 나갔는데 블록 자리가 그대로면 같은 놓기로 합친다."""
    merged: list[list[dict]] = []
    for run in placements:
        if merged:
            prev = merged[-1]
            gap = (run[0]["frame"] - prev[-1]["frame"]) / args.step
            same = max(abs(a - b) for a, b in zip(prev[-1]["bbox"], run[0]["bbox"], strict=True))
            if gap <= args.merge_gap and same <= args.still_tol_mm:
                prev.extend(run)
                continue
        merged.append(list(run))
    return merged


def contact_sheet(images: list[np.ndarray], size: int = 160, cols: int = 8) -> np.ndarray:
    """크롭들을 한 장에 모은 확인용 그림."""
    tiles = []
    for i, im in enumerate(images):
        t = cv2.resize(im, (size, size))
        cv2.putText(t, str(i + 1), (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.full((size, size, 3), 255, np.uint8))
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows) if rows else np.full((size, size, 3), 255, np.uint8)


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths = sorted({Path(p) for v in args.videos for p in (glob.glob(v) or [v])})
    meta_path = args.out / "meta.csv"
    meta = pd.read_csv(meta_path) if meta_path.exists() and not args.preview else None
    rows = []
    for path in paths:
        block = args.block or block_from_name(path)
        print(f"[{block}] {path.name}")
        placements, previews = process_video(path, block, cfg, args)
        print(f"  놓기 {len(placements)}번 찾음")
        (args.out / "preview").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out / "preview" / f"{path.stem}.jpg"), contact_sheet(previews))
        if args.preview:
            continue
        d = args.out / block
        d.mkdir(parents=True, exist_ok=True)
        if meta is not None:  # 같은 영상을 다시 돌리면 그 영상 크롭은 지우고 새로
            old = meta[meta.video == path.name]
            for p in old.path:
                (args.out.parent / p).unlink(missing_ok=True)
            meta = meta[meta.video != path.name]
        nums = [int(m.group(1)) for f in d.glob("*.jpg") if (m := re.search(r"_(\d+)$", f.stem))]
        n = max(nums, default=0)
        for pl in placements:
            x, y, sx, sy = pl["cell"]
            for f in pl["crops"]:
                n += 1
                name = f"{block}_{n:04d}.jpg"
                cv2.imwrite(str(d / name), f["crop"])
                rows.append(
                    {
                        "path": f"{args.out.name}/{block}/{name}",
                        "block_id": block,
                        "area_mm2": round(f["area"], 1),
                        "rot": pl["rot"],
                        "layer": 1,
                        "bg": args.bg,
                        "pos": pl["pos"],
                        "light": args.light,
                        "source": args.source,
                        "video": path.name,
                        "placement": f"{path.stem}_p{pl['placement']:02d}",
                        "frame": f["frame"],
                        "cell_x": x,
                        "cell_y": y,
                        "cells_w": sx,
                        "cells_h": sy,
                    }
                )
    if args.preview:
        print(f"[preview] {args.out / 'preview'}")
        return
    new = pd.DataFrame(rows)
    meta = new if meta is None else pd.concat([meta, new], ignore_index=True)
    meta.to_csv(meta_path, index=False)
    print(f"[saved] 크롭 {len(new)}장 → {args.out}, {meta_path}")
    print(meta.groupby("block_id").agg(crops=("path", "size"), placements=("placement", "nunique")))


if __name__ == "__main__":
    main()
