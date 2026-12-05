"""실험 2 현장형: 기존 6종은 미리 등록해 두고(다시 등록 안 함), 새 블록 2종만 K장 등록.

표준 few-shot 평가(d1_head.py)는 8종 모두 K장씩 등록한다. 현장에선 기존 부품은 이미 사진이 많고
K장만으로 버티는 건 신규 부품뿐이라, 그 상황을 따로 잰다. 시험 문제는 표준과 똑같다
(splits/d1_head_split_seed{seed}.json + d1_head_trials_seed{seed}.json 의 남은 놓기).

등록 조건 (모두 같은 시험 문제)
  fewshot   : 기존·새 모두 K장 (표준, d1_head 결과와 같아야 함 → 확인용)
  base_full : 기존 = 헤드 학습용으로 떼어둔 놓기(train) 크롭 전부, 새 = K장  ← 현장형
  base_only : 기존 = train 크롭 전부, 새 = 등록 안 함 (신규 부품 넣기 전) → 기존 정확도만 의미 있음
방법: hsv_area / {백본}_proto / {백본}_proto+color_area (학습 없음)
      + --heads-glob 로 이미 학습된 헤드(.pt)를 불러 {백본}_{헤드}+color_area (재학습 없음, seed 별)
      + --register-views: 등록 회전 보기 수별로 따로 평가 (1 이 아니면 이름 끝에 +rot{V}).
        기존 고정 등록·새 블록 K장 등록 모두 같은 보기 수. 시험 크롭은 항상 회전 없이 1장
      + --proto: 블록 대표값 방식별로 따로 평가 (per_view 면 이름 끝에 +pv, 회전 보기 > 1 일 때만)
      + --brightness-norm: 밝기 정규화별로 따로 평가 (gain 이면 이름 끝에 +bn). 등록·시험 모두 적용
지표: 기존(acc_base) / 새(acc_new) / 전체(acc_single, 문제 수 비율) /
      블록별 평균(acc_bal, 8종 같은 비중 = 기존 6 : 새 2)
선택: configs/default.yaml 의 recog.select 기준으로 최종 구성을 고른다 (결과 보기 전에 정한 기준).

    python experiments/exp2_recog/d1_incremental.py [--mlflow] \
        [--heads-glob "runs/heads/*_s*_261204_0737.pt"]
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import cv2
import pandas as pd
import torch
import yaml
from d1_fewshot import evaluate, load_d1
from d1_head import make_trials, split_placements

from assembleguide.common.design import load_blocks
from assembleguide.common.run_info import git_info, run_info, save_yaml, set_seed, timestamp
from assembleguide.recog.backbone import BACKBONES, load_backbone
from assembleguide.recog.head import load_head
from assembleguide.recog.recognizer import CropFeatures, Recognizer

CONDITIONS = ("fewshot", "base_full", "base_only")
SHOW = {  # 표에 보일 지표 (이름: 열 제목)
    "acc_base_single": "기존",
    "acc_new_single": "새",
    "acc_single": "전체(문제 수)",
    "acc_bal_single": "블록별 평균",
}
HEAD_RE = re.compile(
    rf"^(?P<bb>{'|'.join(BACKBONES)})_(?P<head>.+)_s(?P<seed>\d+)_\d{{6}}_\d{{4}}$"
)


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
    p.add_argument(
        "--heads-glob",
        default="",
        help="학습된 헤드 파일 패턴 {백본}_{헤드}_s{seed}_{시각}.pt (비우면 헤드 없음만)",
    )
    p.add_argument(
        "--register-views",
        nargs="+",
        type=int,
        default=None,
        help="등록 회전 보기 수들 (기본: 1 과 설정 recog.register_views)",
    )
    p.add_argument(
        "--brightness-norm",
        nargs="+",
        choices=["none", "gain"],
        default=None,
        help="밝기 정규화들 (기본: none 과 설정 recog.brightness_norm)",
    )
    p.add_argument(
        "--proto",
        nargs="+",
        choices=["mean", "per_view"],
        default=None,
        help="블록 대표값 방식들 (기본: 설정 recog.proto 하나)",
    )
    p.add_argument("--splits-dir", type=Path, default=Path("splits"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--mlflow", action="store_true")
    p.add_argument("--mlflow-experiment", default="exp2_d1_incremental")
    return p.parse_args()


def find_heads(pattern: str, backbones: list[str]) -> list[dict]:
    """헤드 파일 → [{path, bb, head, seed}]."""
    out = []
    for path in sorted(Path().glob(pattern)) if pattern else []:
        m = HEAD_RE.match(path.stem)
        if m is None:
            print(f"[skip] 이름 형식이 다름: {path.name}")
        elif m["bb"] in backbones:
            out.append({"path": path, "bb": m["bb"], "head": m["head"], "seed": int(m["seed"])})
    return out


def with_head(f: CropFeatures, head) -> CropFeatures:
    """백본 특징에 헤드를 씌운 특징 (색·면적은 그대로). emb (N, D) / (N, V, D) 모두."""
    with torch.no_grad():
        emb = head(torch.from_numpy(f.emb).float()).numpy()
    return CropFeatures(emb, f.hue, f.log_area)


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    """seed 평균·표준편차 (헤드 없음은 seed 가 하나라 표준편차 0)."""
    metrics = [c for c in res.columns if c.startswith(("acc_", "recall_")) or "->" in c]
    g = res.groupby(["method", "condition", "shots"], sort=False)[metrics]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=0).add_suffix("_std"))
    out["n_seeds"] = g.size()
    return out.round(4).reset_index()


def select(summ: pd.DataFrame, sel: dict) -> dict:
    """recog.select 기준: 기존 정확도 조건 → 지표 1등 → 동점권이면 가벼운 쪽."""
    m = f"{sel['metric']}_mean"
    s = summ[(summ.condition == sel["condition"]) & (summ.shots == sel["shots"])]
    ok = s[s.acc_base_single_mean >= sel["min_base_acc"]]
    if ok.empty:
        return {"chosen": None, "reason": f"기존 정확도 {sel['min_base_acc']} 넘는 방법 없음"}
    top = ok[m].max()
    tie = ok[ok[m] >= top - sel["tie_margin"]]

    def cost(name: str) -> tuple[int, ...]:
        bb = next((b for b in sel["light_order"] if name.startswith(f"{b}_")), "none")
        has_head = "_proto" not in name and not name.startswith("hsv_area")
        extra = (int("+rot" in name), int("+bn" in name), int("+pv" in name))
        return sel["light_order"].index(bb), int(has_head), *extra

    chosen = min(tie.method, key=cost)
    return {
        "chosen": chosen,
        "score": float(ok.set_index("method").loc[chosen, m]),
        "top": float(top),
        "tie": sorted(tie.method),
        "candidates": int(len(ok)),
        "excluded_base_acc": sorted(set(s.method) - set(ok.method)),
    }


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
    heads = find_heads(args.heads_glob, args.backbones)
    print(f"헤드 {len(heads)}개:", sorted({f"{h['bb']}_{h['head']}" for h in heads}))

    off = {"use_head": False, "use_color": False, "use_area": False}
    on = {"use_head": False, "use_color": True, "use_area": True}
    methods = [("hsv_area", {"backbone": "none", **on}, None)]
    for bb in args.backbones:
        methods += [(f"{bb}_proto", {"backbone": bb, **off}, None)]
        methods += [(f"{bb}_proto+color_area", {"backbone": bb, **on}, None)]
        methods += [
            (f"{bb}_{h['head']}+color_area", {"backbone": bb, **on}, h)
            for h in heads
            if h["bb"] == bb
        ]

    views_list = args.register_views or sorted({1, int(base.get("register_views", 1))})
    args.register_views = views_list
    bn_list = args.brightness_norm or sorted({"none", base.get("brightness_norm", "none")})
    args.brightness_norm = bn_list
    print("등록 회전 보기 수:", views_list, "/ 밝기 정규화:", bn_list)
    rows, models, cache = [], {}, {}
    proto_list = args.proto or [base.get("proto", "mean")]
    args.proto = proto_list
    print("대표값:", proto_list)
    grid = (
        (m, v, bn, pr) for bn in bn_list for v in views_list for pr in proto_list for m in methods
    )
    for (name0, over, h), views, bn, pr in grid:
        name = name0 + ("" if views == 1 else f"+rot{views}") + ("+bn" if bn == "gain" else "")
        name += "+pv" if pr == "per_view" else ""
        cfg = {**base, **over, "brightness_norm": bn, "proto": pr}
        bb = cfg["backbone"]
        if bb == "none" and (views > 1 or bn != "none"):  # 색·면적 규칙엔 백본 입력이 없음
            continue
        if pr == "per_view" and (bb == "none" or views == 1):  # 회전 보기가 없으면 mean 과 같음
            continue
        if bb != "none" and bb not in models:
            models[bb] = load_backbone(bb, "cpu")[0]
        rec = Recognizer(cfg, "cpu", model=models.get(bb))
        key = (bb, views, bn)
        if key not in cache:  # 백본 특징은 (백본, 보기 수, 정규화)마다 한 번만 (헤드는 그 위에)
            t0 = time.perf_counter()
            if (bb, 1, bn) in cache:
                fe = cache[(bb, 1, bn)][0]
            else:
                fe = rec.features(crops_eval, df_eval.area_mm2.tolist())
            # 등록용: 기존 고정 등록(train 크롭) + 새 블록 K장(평가 놓기 크롭) 모두 같은 보기 수
            ft = rec.features(crops_train, df_train.area_mm2.tolist(), views)
            fr = fe if views == 1 else rec.features(crops_eval, df_eval.area_mm2.tolist(), views)
            cache[key] = (fe, ft, fr)
            print(f"  [{bb} 보기 {views} 정규화 {bn}] 특징 {time.perf_counter() - t0:.1f}s")
        fe, ft, fr = cache[key]
        if h is not None:
            head = load_head(h["path"], "cpu")
            fe, ft, fr = with_head(fe, head), with_head(ft, head), with_head(fr, head)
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
                res = evaluate(
                    df_eval, fe, rec, trials[str(k)], new_ids, fixed_by_cond[cond], reg_feats=fr
                )
                row = {"method": name, "condition": cond, "shots": k}
                row.update(register_views=views, brightness_norm=bn, proto=pr)
                row["seed"] = h["seed"] if h else -1
                row["head_file"] = h["path"].name if h else ""
                row.update({m: round(v[0], 4) for m, v in res.items()})
                if cond == "base_only":  # 새 블록이 후보에 없으니 새·전체 정확도는 의미 없음
                    meaningless = ("acc_new", "acc_single", "acc_vote", "acc_bal")
                    meaningless += tuple(f"recall_{b}" for b in new_ids)
                    meaningless += tuple(f"{b}->" for b in new_ids)
                    for m in list(row):
                        if m.startswith(meaningless):
                            row[m] = float("nan")
                rows.append(row)
        print(f"  {name:36s} {h['path'].name if h else ''} 끝")

    res = pd.DataFrame(rows)
    summ = summarize(res)
    sel_cfg = base["select"]
    choice = select(summ, sel_cfg)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"exp2_d1_incremental_{stamp}"
    res.to_csv(args.out_dir / f"{stem}.csv", index=False)
    summ.to_csv(args.out_dir / f"{stem}_summary.csv", index=False)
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
                weights={h["path"].stem: h["path"] for h in heads},
                git=git0,
            ),
            "recog": base,
            "new_blocks": sorted(new_ids),
            "base_register_crops": n_base,
            "select": {**sel_cfg, **choice},
            "note": "시험 문제는 세 조건 모두 같음 (d1_head 평가 놓기 중 trial 등록에 안 쓴 놓기). "
            "base_only 는 새 블록 미등록이라 새·전체·블록별 평균 nan. "
            "D1 헤드는 기존 블록 등록 사진(train 놓기)을 학습 때 이미 봤다.",
        },
    )

    def table(cond: str) -> pd.DataFrame:
        s = summ[summ.condition == cond]
        cols = {}
        for m, title in SHOW.items():
            v = (s[f"{m}_mean"] * 100).round(1).astype(str)
            if (s[f"{m}_std"] > 0).any():
                v = v + "±" + (s[f"{m}_std"] * 100).round(1).astype(str)
            cols[title] = v
        t = pd.DataFrame({"method": s.method, "K": s.shots, **cols})
        if cond == "base_full":  # 기존: 새 블록 등록 전 → 후
            before = summ[summ.condition == "base_only"].set_index(["method", "shots"])
            keys = zip(s.method, s.shots, strict=True)
            pre = [before.loc[key, "acc_base_single_mean"] for key in keys]
            t["기존"] = [f"{p * 100:.1f}→{a}" for p, a in zip(pre, t["기존"], strict=True)]
        return t.pivot(index="method", columns="K").reindex(s.method.unique())

    pd.set_option("display.width", 250)
    for cond, title in (
        ("base_full", "현장형 (기존 미리 등록, 새만 K장)"),
        ("fewshot", "표준 (8종 K장)"),
    ):
        print(f"\n===== {title} — seed 평균 (%) =====")
        print(table(cond).to_string())
    print(f"\n[선택] 기준 {sel_cfg}")
    print(f"       → {choice}")
    print(f"[saved] {args.out_dir / stem}.csv / _summary.csv / .yaml")

    if args.mlflow:
        import mlflow  # noqa: PLC0415 (선택 설치)

        mlflow.set_experiment(args.mlflow_experiment)
        with mlflow.start_run(run_name=f"d1_incremental_{stamp}"):
            mlflow.set_tags(
                {
                    "git_commit": git0.get("commit"),
                    "git_dirty": git0.get("dirty"),
                    "chosen": choice.get("chosen"),
                }
            )
            mlflow.log_params({"base_crops": args.base_crops, "seed": args.seed, **sel_cfg})
            for r in summ.to_dict("records"):
                run_name = f"{r['method']}_{r['condition']}_K{r['shots']}"
                with mlflow.start_run(run_name=run_name, nested=True):
                    mlflow.log_params({k: r[k] for k in ("method", "condition", "shots")})
                    mlflow.log_metrics(
                        {
                            k.replace(">", "to"): v
                            for k, v in r.items()
                            if k not in ("method", "condition", "shots") and v == v
                        }
                    )
            for f in (f"{stem}.csv", f"{stem}_summary.csv", f"{stem}.yaml"):
                mlflow.log_artifact(str(args.out_dir / f))


if __name__ == "__main__":
    main()
