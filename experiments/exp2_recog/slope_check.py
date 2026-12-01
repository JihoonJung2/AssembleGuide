"""우리 블록 예비 확인: 경사 2x2(R2x2S, B2x2S)를 같은 색 일반 2x2와 구분하는가.

촬영 크롭(P_data_preprocessed*)을 공식 ID로 바꿔, 블록마다 '영상 하나'의 크롭으로 등록하고
'다른 영상'의 크롭으로 시험한다 (같은 영상 크롭은 거의 같은 사진이라 섞지 않는다).
8종 중 하나 고르기를 여러 번(trials) 반복해 평균낸다. 크롭 수가 적어 예비 확인용이다.

비교: 색+크기 규칙(HSV baseline 간이판) / ResNet18 / DINOv2 (헤드 없음, --head 로 추가 가능)

    python experiments/exp2_recog/slope_check.py
"""

from __future__ import annotations

import argparse
import csv
import random
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from assembleguide.recog.backbone import BACKBONES, build_transform, embed, load_backbone
from assembleguide.recog.head import EmbeddingHead

# 전처리 zip 의 임시 영문 이름 → 공식 ID (세트 밖 블록은 None 으로 제외)
LABEL_MAP = {
    "red_stud_2x2": "R2x2",
    "red_stud_2x4": "R2x4",
    "blue_stud_2x2": "B2x2",
    "blue_stud_2x4": "B2x4",
    "yellow_stud_2x2": "Y2x2",
    "yellow_stud_2x8": "Y2x8",
    "red_partial_stud_2x2": "R2x2S",
    "blue_partial_stud_2x2": "B2x2S",
}
PAIRS = [("R2x2", "R2x2S"), ("B2x2", "B2x2S")]
MARKER_MM = 35.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--data-dirs",
        nargs="+",
        type=Path,
        default=[Path("P_data_preprocessed"), Path("P_data_preprocessed2")],
    )
    p.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=BACKBONES)
    p.add_argument(
        "--head",
        nargs="*",
        default=[],
        help="백본:헤드.pt (예 dinov2_vits14:runs/heads/dinov2_vits14_head.pt)",
    )
    p.add_argument("--shots", type=int, default=3, help="등록에 쓰는 크롭 수 (한 영상 안에서)")
    p.add_argument("--trials", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    return p.parse_args()


def px_per_mm(data_dir: Path) -> float:
    """빈 판 사진의 ArUco 마커 한 변(px) ÷ 35 mm. 데이터마다 카메라 높이가 달라 면적 보정에 쓴다."""
    imgs = list(data_dir.glob("empty_board.jpg")) + list(data_dir.glob("references/*.jpg"))
    det = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters()
    )
    sides = []
    for f in imgs:
        corners, ids, _ = det.detectMarkers(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE))
        sides += (
            [float(np.linalg.norm(c[0][0] - c[0][1])) for c in corners] if ids is not None else []
        )
    if not sides:
        raise RuntimeError(f"{data_dir}: 빈 판 사진에서 마커를 못 찾음")
    return float(np.median(sides)) / MARKER_MM


def load_crops(data_dirs: list[Path]) -> pd.DataFrame:
    """크롭 목록: block_id, session(데이터폴더/영상), path, 실측 면적(mm², 크롭 상자 기준)."""
    rows = []
    for d in data_dirs:
        scale = px_per_mm(d)
        with open(d / "labeled_top" / "labels.csv", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                bid = LABEL_MAP.get(r["label"])
                if bid is None:
                    continue
                crop = d / "labeled_top" / r["crop_path"]
                try:
                    Image.open(crop).convert("RGB")
                except OSError:
                    print(f"[skip] 읽을 수 없는 이미지: {crop}")
                    continue
                rows.append(
                    {
                        "block_id": bid,
                        "session": f"{d.name}/{r['source_video']}",
                        "path": str(d / "labeled_top" / r["crop_path"]),
                        "area_mm2": float(r["width"]) * float(r["height"]) / scale**2,
                    }
                )
    return pd.DataFrame(rows)


def color_size_feature(path: str, area_mm2: float) -> np.ndarray:
    """색(판 초록·흰 배경 제외한 픽셀의 평균 색상각) + 크기(log 면적)."""
    hsv = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2HSV)
    h, s, v = (hsv[..., i].astype(float) for i in range(3))
    green = (h > 35) & (h < 85)
    mask = (s > 80) & (v > 50) & ~green
    hue = h[mask] if mask.any() else h.ravel()
    ang = hue / 180 * 2 * np.pi
    return np.array([np.cos(ang).mean(), np.sin(ang).mean(), np.log(area_mm2) / 2])


def nearest_prototype(sup: dict[str, np.ndarray], q: np.ndarray, cosine: bool) -> list[str]:
    """등록 평균에 가장 가까운 블록. cosine=False 면 유클리드 거리."""
    names = list(sup)
    protos = np.stack([sup[n].mean(0) for n in names])
    if cosine:
        protos /= np.linalg.norm(protos, axis=1, keepdims=True)
        scores = q @ protos.T
        return [names[i] for i in scores.argmax(1)]
    dist = ((q[:, None, :] - protos[None]) ** 2).sum(-1)
    return [names[i] for i in dist.argmin(1)]


def run_trials(df: pd.DataFrame, feats: np.ndarray, cosine: bool, args) -> pd.DataFrame:
    """블록마다 등록 영상 하나를 무작위로 고르고, 나머지 영상 크롭을 문제로. trials 번 반복."""
    rng = random.Random(args.seed)
    sessions = {b: sorted(g["session"].unique()) for b, g in df.groupby("block_id")}
    out = []
    for t in range(args.trials):
        pick = {b: rng.choice(s) for b, s in sessions.items()}
        sup = {}
        for b, s in pick.items():
            idx = df.index[(df.block_id == b) & (df.session == s)].tolist()
            sup[b] = feats[rng.sample(idx, min(args.shots, len(idx)))]
        q_idx = [i for i in df.index if df.at[i, "session"] != pick[df.at[i, "block_id"]]]
        pred = nearest_prototype(sup, feats[q_idx], cosine)
        out += [
            {"trial": t, "true": df.at[i, "block_id"], "pred": p}
            for i, p in zip(q_idx, pred, strict=True)
        ]
    return pd.DataFrame(out)


def summarize(method: str, res: pd.DataFrame) -> list[dict]:
    rows = [
        {"method": method, "metric": "acc_8way", "value": round((res.true == res.pred).mean(), 4)}
    ]
    for a, b in PAIRS:
        for x, y in ((a, b), (b, a)):
            sub = res[res.true == x]
            rows.append(
                {"method": method, "metric": f"{x}->{y}", "value": round((sub.pred == y).mean(), 4)}
            )
        pair = res[res.true.isin([a, b]) & res.pred.isin([a, b])]
        rows.append(
            {
                "method": method,
                "metric": f"acc_{a}_vs_{b}",
                "value": round((pair.true == pair.pred).mean(), 4),
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    df = load_crops(args.data_dirs).reset_index(drop=True)
    counts = df.groupby("block_id").agg(crops=("path", "size"), sessions=("session", "nunique"))
    print(counts.to_string())

    rows = []
    feats = np.stack([color_size_feature(p, a) for p, a in zip(df.path, df.area_mm2, strict=True)])
    rows += summarize("color_size", run_trials(df, feats, cosine=False, args=args))

    heads = dict(h.split(":", 1) for h in args.head)
    tf = build_transform(224)
    imgs = torch.stack([tf(Image.open(p).convert("RGB")) for p in df.path])
    for bb in args.backbones:
        model, dim = load_backbone(bb, "cpu")
        emb = embed(model, imgs)
        rows += summarize(f"{bb}_proto", run_trials(df, emb.numpy(), cosine=True, args=args))
        if bb in heads:
            ck = torch.load(heads[bb], map_location="cpu")
            hargs = ck["args"]
            head = EmbeddingHead(ck["in_dim"], hargs["hidden"], hargs["out_dim"], hargs["dropout"])
            head.load_state_dict(ck["state_dict"])
            head.eval()
            with torch.no_grad():
                rows += summarize(
                    f"{bb}_head", run_trials(df, head(emb).numpy(), cosine=True, args=args)
                )

    res = pd.DataFrame(rows)
    table = res.pivot_table(index="metric", columns="method", values="value", sort=False)
    print(table.to_string())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"exp2_slope_check_{datetime.now():%y%m%d}"
    res.to_csv(args.out_dir / f"{stem}.csv", index=False)
    cfg = {
        **{
            k: (
                [str(x) for x in v] if isinstance(v, list) else str(v) if isinstance(v, Path) else v
            )
            for k, v in vars(args).items()
        },
        "counts": {
            b: {k: int(v) for k, v in r.items()} for b, r in counts.to_dict("index").items()
        },
        "note": "등록=영상 1개, 시험=다른 영상. 면적은 펴지 않은 원본 프레임 크롭 상자 기준(근사).",
    }
    (args.out_dir / f"{stem}.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    print(f"[saved] {args.out_dir / stem}.csv / .yaml")


if __name__ == "__main__":
    main()
