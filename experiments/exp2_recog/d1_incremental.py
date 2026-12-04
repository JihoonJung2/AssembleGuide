"""실험 2 현장형: 기존 6종은 미리 넉넉히 등록해 두고, 새 블록 2종만 K장 등록.

표준 few-shot 평가(d1_head.py)는 8종 모두 K장씩 등록한다. 현장에선 기존 부품은 이미 사진이 많고
K장만으로 버티는 건 신규 부품뿐이라, 그 상황을 따로 잰다. 시험 문제는 표준과 똑같다
(splits/d1_head_split_seed{seed}.json + d1_head_trials_seed{seed}.json 의 남은 놓기).

등록 조건 (모두 같은 시험 문제)
  fewshot   : 기존·새 모두 K장 (표준, d1_head 결과와 같아야 함 → 확인용)
  base_full : 기존 = 헤드 학습용으로 떼어둔 놓기(train) 크롭 전부, 새 = K장  ← 현장형
  base_only : 기존 = train 크롭 전부, 새 = 등록 안 함 (신규 부품 넣기 전) → 기존 정확도만 의미 있음
방법: hsv_area / {백본}_proto / {백본}_proto+color_area (헤드 없음, 학습 없음)
→ "신규 부품 등록 후 기존 정확도 변화" = base_full 기존 − base_only 기존

    python experiments/exp2_recog/d1_incremental.py [--base-crops all|mid] [--mlflow]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import pandas as pd
import yaml
from d1_fewshot import evaluate, load_d1
from d1_head import make_trials, split_placements

from assembleguide.common.design import load_blocks
from assembleguide.common.run_info import git_info, run_info, save_yaml, set_seed, timestamp
from assembleguide.recog.backbone import BACKBONES, load_backbone
from assembleguide.recog.recognizer import Recognizer

CONDITIONS = ("fewshot", "base_full", "base_only")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--d1", type=Path, default=Path("data/d1"))
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=BACKBONES)
    p.add_argument("--shots", nargs="+", type=int, default=[1, 3, 5], help="새 블록 등록 놓기 수 K")
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--seed", type=int, default=0, help="분할·trial (d1_head 와 같은 파일을 읽음)")
    p.add_argument(
        "--base-crops",
        choices=["all", "mid"],
        default="all",
        help="기존 블록 등록: train 놓기의 크롭 전부(all) / 가운데 1장(mid)",
    )
    p.add_argument("--splits-dir", type=Path, default=Path("splits"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--mlflow", action="store_true")
    p.add_argument("--mlflow-experiment", default="exp2_d1_incremental")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    git0 = git_info()
    stamp = timestamp()
    set_seed(args.seed)
    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))["recog"]
    blocks = load_blocks()
    new_ids = {b for b, info in blocks.items() if info["role"] == "new"}
    base_ids = {b for b, info in blocks.items() if info["role"] == "base"}

    df = load_d1(args.d1)
    split = split_placements(df, base_ids, base["head_train"]["train_frac"], args)
    train_pl = {p for v in split["train"].values() for p in v}
    df_train = df[df.placement.isin(train_pl)].reset_index(drop=True)
    if args.base_crops == "mid":
        df_train = df_train[df_train.is_mid].reset_index(drop=True)
    df_eval = df[~df.placement.isin(train_pl)].reset_index(drop=True)
    assert not set(df_train.block_id) & new_ids, "새 블록이 기존 등록에 섞임"
    trials = make_trials(df_eval, args)
    n_base = df_train.groupby("block_id").size().to_dict()
    print("기존 블록 등록 크롭:", n_base)
    crops_eval = [cv2.imread(p) for p in df_eval.abs_path]
    crops_train = [cv2.imread(p) for p in df_train.abs_path]

    mlflow = None
    if args.mlflow:
        import mlflow  # noqa: PLC0415 (선택 설치)

        mlflow.set_experiment(args.mlflow_experiment)
        mlflow.start_run(run_name=f"d1_incremental_{stamp}")
        mlflow.set_tags({"git_commit": git0.get("commit"), "git_dirty": git0.get("dirty")})
        mlflow.log_params({"base_crops": args.base_crops, "seed": args.seed})

    off = {"use_head": False, "use_color": False, "use_area": False}
    on = {"use_head": False, "use_color": True, "use_area": True}
    methods = [("hsv_area", {"backbone": "none", **on})]
    for bb in args.backbones:
        methods += [(f"{bb}_proto", {"backbone": bb, **off})]
        methods += [(f"{bb}_proto+color_area", {"backbone": bb, **on})]

    rows, models, cache = [], {}, {}
    for name, over in methods:
        cfg = {**base, **over}
        bb = cfg["backbone"]
        if bb != "none" and bb not in models:
            models[bb] = load_backbone(bb, "cpu")[0]
        rec = Recognizer(cfg, "cpu", model=models.get(bb))
        if bb not in cache:  # 특징은 백본마다 한 번만 (색·면적은 백본과 무관)
            t0 = time.perf_counter()
            fe = rec.features(crops_eval, df_eval.area_mm2.tolist())
            ft = rec.features(crops_train, df_train.area_mm2.tolist())
            cache[bb] = (fe, ft)
            print(f"  [{bb}] 특징 {time.perf_counter() - t0:.1f}s")
        fe, ft = cache[bb]
        base_bank = {
            b: ft.take(df_train.index[df_train.block_id == b].tolist()) for b in sorted(base_ids)
        }
        fixed_by_cond = {
            "fewshot": None,
            "base_full": base_bank,
            "base_only": {**base_bank, **dict.fromkeys(new_ids)},
        }
        for cond in CONDITIONS:
            for k in args.shots:
                res = evaluate(df_eval, fe, rec, trials[str(k)], new_ids, fixed_by_cond[cond])
                row = {"method": name, "condition": cond, "shots": k}
                row.update({m: round(v[0], 4) for m, v in res.items()})
                if cond == "base_only":  # 새 블록이 후보에 없으니 새·전체 정확도는 의미 없음
                    meaningless = ("acc_new", "acc_single", "acc_vote")
                    meaningless += tuple(f"recall_{b}" for b in new_ids)
                    meaningless += tuple(f"{b}->" for b in new_ids)
                    for m in list(row):
                        if m.startswith(meaningless):
                            row[m] = float("nan")
                rows.append(row)
                print(
                    f"  {name:26s} {cond:9s} K={k}  기존 {row['acc_base_single']:.3f}"
                    f"  새 {row['acc_new_single']:.3f}  R2x2 {row['recall_R2x2']:.3f}"
                )
                if mlflow:
                    with mlflow.start_run(run_name=f"{name}_{cond}_K{k}", nested=True):
                        mlflow.log_params({"method": name, "condition": cond, "shots": k})
                        mlflow.log_metrics(
                            {
                                m.replace(">", "to"): v
                                for m, v in row.items()
                                if m not in ("method", "condition", "shots") and v == v
                            }
                        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"exp2_d1_incremental_{stamp}"
    res = pd.DataFrame(rows)
    res.to_csv(args.out_dir / f"{stem}.csv", index=False)
    save_yaml(
        args.out_dir / f"{stem}.yaml",
        {
            **run_info(
                args,
                data={
                    "d1": args.d1,
                    "split": args.splits_dir / f"d1_head_split_seed{args.seed}.json",
                    "trials": args.splits_dir / f"d1_head_trials_seed{args.seed}.json",
                },
                git=git0,
            ),
            "recog": base,
            "new_blocks": sorted(new_ids),
            "base_register_crops": n_base,
            "note": "시험 문제는 세 조건 모두 같음 (d1_head 평가 놓기 중 trial 등록에 안 쓴 놓기). "
            "base_only 는 새 블록 미등록이라 새·전체 정확도 nan",
        },
    )
    for m in ("acc_base_single", "acc_new_single", "recall_R2x2"):
        t = res.pivot_table(index=["method", "condition"], columns="shots", values=m, sort=False)
        print(f"\n[{m}]\n{(t * 100).round(1).to_string()}")
    print(f"[saved] {args.out_dir / stem}.csv / .yaml")
    if mlflow:
        for f in (f"{stem}.csv", f"{stem}.yaml"):
            mlflow.log_artifact(str(args.out_dir / f))
        mlflow.end_run()


if __name__ == "__main__":
    main()
