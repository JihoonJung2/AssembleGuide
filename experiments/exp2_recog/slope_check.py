"""우리 블록 예비 확인: 경사 2x2(R2x2S, B2x2S)를 같은 색 일반 2x2와 구분하는가.

촬영 크롭(P_data_preprocessed*)을 공식 ID로 바꿔, 블록마다 '영상 하나'의 크롭으로 등록하고
'다른 영상'의 크롭으로 시험한다 (같은 영상 크롭은 거의 같은 사진이라 섞지 않는다).
8종 중 하나 고르기를 여러 번(trials) 반복해 평균낸다. 크롭 수가 적어 예비 확인용이다.

비교 (recog.Recognizer 설정만 바꿔서): HSV 색+면적 규칙 / 백본 단독 / 백본+색·면적
/ 백본+헤드 / 백본+헤드+색·면적(최종). 헤드는 runs/heads/ 에 있으면 자동 포함.

    python experiments/exp2_recog/slope_check.py
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image

from assembleguide.common.run_info import git_info, run_info, save_yaml, set_seed, timestamp
from assembleguide.recog.backbone import BACKBONES, load_backbone
from assembleguide.recog.recognizer import CropFeatures, Recognizer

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
        help="백본:헤드.pt. 없으면 설정의 head_path (runs/heads/{backbone}_head.pt)",
    )
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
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


def run_trials(df: pd.DataFrame, feats: CropFeatures, rec: Recognizer, args) -> pd.DataFrame:
    """블록마다 등록 영상 하나를 무작위로 고르고, 나머지 영상 크롭을 문제로. trials 번 반복."""
    rng = random.Random(args.seed)
    sessions = {b: sorted(g["session"].unique()) for b, g in df.groupby("block_id")}
    out = []
    for t in range(args.trials):
        pick = {b: rng.choice(s) for b, s in sessions.items()}
        rec.bank = {}
        for b, s in pick.items():
            idx = df.index[(df.block_id == b) & (df.session == s)].tolist()
            rec.register_features(b, feats.take(rng.sample(idx, min(args.shots, len(idx)))))
        q_idx = [i for i in df.index if df.at[i, "session"] != pick[df.at[i, "block_id"]]]
        preds = rec.predict_features(feats.take(q_idx))
        out += [
            {"trial": t, "true": df.at[i, "block_id"], "pred": p.block_id}
            for i, p in zip(q_idx, preds, strict=True)
        ]
    return pd.DataFrame(out)


def variants(backbones: list[str], heads: dict[str, str]) -> list[tuple[str, dict]]:
    """비교할 방법: (이름, recog 설정 덮어쓰기). 헤드 파일이 없으면 헤드 방법은 건너뛴다."""
    off = {"use_color": False, "use_area": False}
    on = {"use_color": True, "use_area": True}
    out = [("hsv_area", {"backbone": "none", "use_head": False, **on})]
    for bb in backbones:
        out += [
            (f"{bb}_proto", {"backbone": bb, "use_head": False, **off}),
            (f"{bb}_proto+color_area", {"backbone": bb, "use_head": False, **on}),
        ]
        if Path(heads[bb]).exists():
            hp = {"backbone": bb, "use_head": True, "head_path": heads[bb]}
            out += [(f"{bb}_head", {**hp, **off}), (f"{bb}_head+color_area", {**hp, **on})]
        else:
            print(f"[skip] 헤드 파일 없음: {heads[bb]}")
    return out


def summarize(method: str, res: pd.DataFrame) -> list[dict]:
    rows = [
        {"method": method, "metric": "acc_8way", "value": round((res.true == res.pred).mean(), 4)}
    ]
    for a, b in PAIRS:
        for x, y in ((a, b), (b, a)):
            sub = res[res.true == x]
            for metric, target in ((f"recall_{x}", x), (f"{x}->{y}", y)):
                value = round((sub.pred == target).mean(), 4)
                rows.append({"method": method, "metric": metric, "value": value})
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
    git0 = git_info()  # 실행 시작 시점 코드 상태
    stamp = timestamp()
    set_seed(args.seed)
    df = load_crops(args.data_dirs).reset_index(drop=True)
    counts = df.groupby("block_id").agg(crops=("path", "size"), sessions=("session", "nunique"))
    print(counts.to_string())

    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))["recog"]
    heads = {bb: base["head_path"].format(backbone=bb) for bb in BACKBONES}
    heads.update(dict(h.split(":", 1) for h in args.head))
    crops = [cv2.imread(p) for p in df.path]
    areas = df.area_mm2.tolist()

    rows, models, cache = [], {}, {}
    for name, over in variants(args.backbones, heads):
        cfg = {**base, **over}
        bb = cfg["backbone"]
        if bb != "none" and bb not in models:
            models[bb] = load_backbone(bb, "cpu")[0]
        rec = Recognizer(cfg, "cpu", model=models.get(bb))
        key = (bb, cfg["use_head"])  # 특징은 백본·헤드 조합마다 한 번만 계산
        if key not in cache:
            cache[key] = rec.features(crops, areas)
        rows += summarize(name, run_trials(df, cache[key], rec, args))
        print(f"  {name} 완료")

    res = pd.DataFrame(rows)
    table = res.pivot_table(index="metric", columns="method", values="value", sort=False)
    print(table.to_string())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"exp2_slope_check_{stamp}"
    res.to_csv(args.out_dir / f"{stem}.csv", index=False)
    cfg = {
        **run_info(
            args,
            data={"crops": list(args.data_dirs)},
            weights={bb: p for bb, p in heads.items() if Path(p).exists()},
            git=git0,
        ),
        "counts": {
            b: {k: int(v) for k, v in r.items()} for b, r in counts.to_dict("index").items()
        },
        "recog": yaml.safe_load(args.config.read_text(encoding="utf-8"))["recog"],
        "note": "등록=영상 1개, 시험=다른 영상. 면적은 펴지 않은 원본 프레임 크롭 상자 기준(근사).",
    }
    save_yaml(args.out_dir / f"{stem}.yaml", cfg)
    print(f"[saved] {args.out_dir / stem}.csv / .yaml")


if __name__ == "__main__":
    main()
