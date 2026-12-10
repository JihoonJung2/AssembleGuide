"""헤드 여러 개를 폰 D1 시험지에서 채점 (d1_head_joint.py 와 같은 문제·같은 방식).

트랙 1 웹캠 헤드(webcam_head.py)가 폰 사진에서는 어떤지 확인용. 고르는 데는 안 쓴다 (README 7.9).
문제: D1 평가 놓기(splits/d1_head_split_seed0.json 의 eval), 등록 K 놓기 목록 splits/d1_head_trials_seed0.json.
구성: 색·면적 켬, 8종 중 고르기 = d1_head_joint.py 의 "{백본}_{헤드}+color_area" 와 같음.

    python experiments/exp2_recog/phone_check.py --backbone resnet18 \\
        --heads runs/heads/resnet18_joint_strict_s0_261204_0737.pt runs/heads/resnet18_webmix_r3_s0_261210_0426.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
import yaml
from d1_fewshot import evaluate, load_d1
from d1_fixed_eval import read
from d1_head import make_trials, split_placements

from assembleguide.common.design import load_blocks
from assembleguide.common.run_info import git_info, run_info, save_yaml, set_seed, timestamp
from assembleguide.recog.backbone import BACKBONES, load_backbone
from assembleguide.recog.head import load_head
from assembleguide.recog.recognizer import CropFeatures, Recognizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--d1", type=Path, default=Path("data/d1"))
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--backbone", required=True, choices=BACKBONES)
    p.add_argument("--heads", nargs="+", required=True, type=Path)
    p.add_argument("--shots", nargs="+", type=int, default=[1, 3, 5])
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--splits-dir", type=Path, default=Path("splits"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    git0, stamp = git_info(), timestamp()
    set_seed(args.seed)
    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))["recog"]
    hp = base["head_train"]
    blocks = load_blocks()
    new_ids = {b for b, i in blocks.items() if i["role"] == "new"}
    base_ids = {b for b, i in blocks.items() if i["role"] == "base"}
    df = load_d1(args.d1)
    split = split_placements(df, base_ids, hp["train_frac"], args)  # 저장된 분할 그대로 읽음
    train_pl = {p for v in split["train"].values() for p in v}
    df_eval = df[~df.placement.isin(train_pl)].reset_index(drop=True)
    trials = make_trials(df_eval, args)

    bb = args.backbone
    model = load_backbone(bb, "cpu")[0]
    plain = Recognizer({**base, "backbone": bb, "use_head": False}, "cpu", model=model)
    feats0 = plain.features(read(df_eval.abs_path.tolist()), df_eval.area_mm2.tolist())
    rec = Recognizer(
        {**base, "backbone": bb, "use_head": False, "use_color": True, "use_area": True},
        "cpu",
        model=model,
    )
    rows = []
    for h in args.heads:
        head = load_head(h)
        with torch.no_grad():
            emb = head(torch.from_numpy(feats0.emb)).numpy()
        feats = CropFeatures(emb, feats0.hue, feats0.log_area)
        for k in args.shots:
            res = evaluate(df_eval, feats, rec, trials[str(k)], new_ids)
            rows.append({"head": h.name, "shots": k, **{m: round(v[0], 4) for m, v in res.items()}})
            r = rows[-1]
            print(f"  {h.name:45s} K={k}  8종 {r['acc_single']:.3f}"
                  f"  기존 {r['acc_base_single']:.3f}  새 {r['acc_new_single']:.3f}")  # fmt: skip

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"exp2_phone_check_{stamp}"
    pd.DataFrame(rows).to_csv(out.with_suffix(".csv"), index=False)
    info = run_info(
        args,
        data={"d1": args.d1, "split": args.splits_dir / f"d1_head_split_seed{args.seed}.json"},
        weights={h.name: h for h in args.heads},
        git=git0,
    )
    save_yaml(out.with_suffix(".yaml"), info)
    print(f"[saved] {out}.csv / .yaml")


if __name__ == "__main__":
    main()
