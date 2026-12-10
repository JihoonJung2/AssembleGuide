"""헤드 환경 차이 검증: 폰(D1)으로 등록한 기존 블록을 웹캠 크롭에서도 모양만으로 맞히는가.

트러블슈팅 30: 폰으로만 학습·등록한 헤드가 웹캠에서 같은 색·크기 짝(일반↔경사)을 못 가름.
증강 헤드(d1_head_joint.py --augment)가 이 차이를 줄이는지 시험지(data/d1_fixed)를 안 쓰고 잰다.

등록: 기존 6종 = D1(폰) 헤드 학습용 놓기 크롭 (앱 등록 파일과 같은 크롭)
문제: ① 웹캠 data/d1_fixed_base (R2x4 B2x4 Y2x2 Y2x8, 판에 다 올라간 놓기만) ← 환경이 다름
      ② 폰 D1 평가용 놓기의 같은 4종                                            ← 기준
점수: 모양 벡터만(색·면적 끔) 6종 중 정답률. 환경 차이 = ② - ①.
      색·면적을 켜면 이 4종은 거의 다 맞아서(트러블슈팅 30) 헤드 차이가 안 보이므로 끈다.

    python experiments/exp2_recog/domain_check.py --heads none runs/heads/A.pt runs/heads/B.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from d1_fewshot import load_d1

from assembleguide.common.design import load_blocks
from assembleguide.common.run_info import file_md5, git_info, run_info, save_yaml, timestamp
from assembleguide.recog.recognizer import Recognizer

STUD_MM = 16.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--heads", nargs="+", required=True, help="헤드 .pt 경로들, none = 헤드 없음")
    p.add_argument("--d1", type=Path, default=Path("data/d1"))
    p.add_argument("--web", type=Path, default=Path("data/d1_fixed_base"))
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--split", type=Path, default=Path("splits/d1_head_split_seed0.json"))
    p.add_argument("--min-area-ratio", type=float, default=0.7, help="판 밖으로 삐져나간 놓기 제외")
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    return p.parse_args()


def read(paths: list[str]) -> list[np.ndarray]:
    """한글 경로도 읽히게."""
    return [cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR) for p in paths]


def main() -> None:
    args = parse_args()
    git0, stamp = git_info(), timestamp()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))["recog"]
    blocks = load_blocks()
    base_ids = sorted(b for b, i in blocks.items() if i["role"] == "base")
    split = json.loads(args.split.read_text(encoding="utf-8"))

    d1 = load_d1(args.d1)
    reg = d1[d1.placement.isin({p for b in base_ids for p in split["train"][b]})]
    web = load_d1(args.web)
    nominal = web.block_id.map(lambda b: blocks[b]["w"] * blocks[b]["h"] * STUD_MM**2)
    ratio = web.groupby("placement").area_mm2.transform("median") / nominal
    web = web[ratio >= args.min_area_ratio].reset_index(drop=True)
    phone_q = d1[
        d1.block_id.isin(set(web.block_id))
        & d1.placement.isin({p for b in base_ids for p in split["eval"][b]})
    ].reset_index(drop=True)
    print("등록(폰):", reg.groupby("block_id").size().to_dict())
    print("문제 웹캠:", web.groupby("block_id").size().to_dict())
    print("문제 폰:", phone_q.groupby("block_id").size().to_dict())
    img_reg, img_web, img_phone = (
        read(reg.abs_path.tolist()),
        read(web.abs_path.tolist()),
        read(phone_q.abs_path.tolist()),
    )

    rows, model, weights = [], None, {}
    for h in args.heads:
        over = {"use_color": False, "use_area": False}
        over |= {"use_head": False} if h == "none" else {"use_head": True, "head_path": h}
        if h != "none" and Path(h) != Path(cfg["head_path"].format(backbone=cfg["backbone"])):
            over["head_hub"] = None  # 설정 md5 는 배포 헤드 전용 → 다른 헤드는 검사·다운로드 안 함
        rec = Recognizer({**cfg, **over}, "cpu", model=model)
        model = rec.model
        if h != "none":
            weights[Path(h).name] = h
        for b, g in reg.groupby("block_id"):
            rec.register(b, [img_reg[i] for i in g.index.map(reg.index.get_loc)])
        for name, q, imgs in [("webcam", web, img_web), ("phone", phone_q, img_phone)]:
            pred = [p.block_id for p in rec.predict_batch(imgs)]
            ok = np.array(pred) == q.block_id.to_numpy()
            row = {"head": Path(h).name, "query": name, "acc": round(float(ok.mean()), 4)}
            for b in sorted(set(q.block_id)):
                m = (q.block_id == b).to_numpy()
                row[f"acc_{b}"] = round(float(ok[m].mean()), 4)
            wrong = pd.Series([f"{t}->{p}" for t, p, o in zip(q.block_id, pred, ok) if not o])
            row["top_errors"] = "; ".join(
                f"{k} {v}" for k, v in wrong.value_counts().head(4).items()
            )
            rows.append(row)
            print(f"  {row['head']:45s} {name:6s} {row['acc']:.3f}  {row['top_errors']}")

    res = pd.DataFrame(rows)
    piv = res.pivot(index="head", columns="query", values="acc")
    piv["gap(phone-webcam)"] = piv["phone"] - piv["webcam"]
    print("\n모양만 6종 정답률\n", piv.round(3))
    stem = f"exp2_domain_check_{stamp}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out_dir / f"{stem}.csv", index=False)
    info = run_info(
        args, data={"d1_meta": args.d1 / "meta.csv", "web_meta": args.web / "meta.csv"}, git=git0
    )
    info["weights"] = {k: {"path": v, "md5": file_md5(v)} for k, v in weights.items()}
    save_yaml(
        args.out_dir / f"{stem}.yaml",
        {**info, "summary": piv.round(4).reset_index().to_dict("records")},
    )
    print(f"[saved] {args.out_dir / stem}.csv / .yaml")


if __name__ == "__main__":
    main()
