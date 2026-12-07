"""실험 2 본 실험: 우리 블록(D1) 8종, 등록 방식 비교 (+ MLflow 기록).

데이터: data/d1/meta.csv (scripts/extract_d1.py 로 만든 자동 크롭, 놓기마다 3장)
분할: 블록마다 놓기(placement) K번을 등록, 나머지 놓기를 시험. 같은 놓기 사진은 거의 같아서
      등록·시험에 섞지 않는다. trials 번 무작위로 바꿔 평균 → splits/d1_trials_seed{seed}.json 저장
      (YOLO 재학습 비교도 같은 분할을 쓴다).
등록 사진: 등록 놓기마다 가운데 크롭 1장 → K장
시험: 남은 놓기마다 (a) 가운데 1장 정답률, (b) 3장 다수결 정답률 (실시간 판정이 3프레임을 봄)
방법: recog.Recognizer 설정만 바꿔서
      hsv_area / {백본}_proto / {백본}_proto+color_area / {백본}_head / {백본}_head+color_area(최종)
지표: 8종 정확도, 기존 6종(base) 정확도, 새 블록 2종(new: 경사) 정확도, 블록별 정답률

    python experiments/exp2_recog/d1_fewshot.py                 # 결과 csv/yaml
    python experiments/exp2_recog/d1_fewshot.py --mlflow        # + MLflow 기록 (mlflow ui 로 보기)
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from assembleguide.common.design import load_blocks
from assembleguide.common.run_info import git_info, run_info, save_yaml, set_seed, timestamp
from assembleguide.recog.backbone import BACKBONES, load_backbone
from assembleguide.recog.recognizer import Recognizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--d1", type=Path, default=Path("data/d1"))
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=BACKBONES)
    p.add_argument("--shots", nargs="+", type=int, default=[1, 3, 5], help="등록 놓기 수 K")
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--splits-dir", type=Path, default=Path("splits"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--mlflow", action="store_true", help="MLflow 에 기록 (pip install mlflow 필요)")
    p.add_argument("--mlflow-experiment", default="exp2_d1")
    return p.parse_args()


def load_d1(d1: Path) -> pd.DataFrame:
    """meta.csv → 크롭 목록. 놓기 안에서 프레임 순서대로 0,1,2 번호(mid = 가운데)."""
    df = pd.read_csv(d1 / "meta.csv")
    df["abs_path"] = [str(d1.parent / p) for p in df.path]
    df = df.sort_values(["placement", "frame"]).reset_index(drop=True)
    df["k"] = df.groupby("placement").cumcount()
    n = df.groupby("placement")["k"].transform("max")
    df["is_mid"] = df["k"] == (n // 2)
    return df


def make_trials(df: pd.DataFrame, args) -> dict[str, list[dict[str, list[str]]]]:
    """K 별·trial 별로 블록마다 등록할 놓기 목록. 파일이 있고 조건이 같으면 그대로 읽는다."""
    path = args.splits_dir / f"d1_trials_seed{args.seed}.json"
    pls = {b: sorted(g.placement.unique()) for b, g in df.groupby("block_id")}
    meta = {"trials": args.trials, "placements": {b: len(v) for b, v in pls.items()}}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["meta"] == meta and all(str(k) in saved["shots"] for k in args.shots):
            return saved["shots"]
    rng = random.Random(args.seed)
    shots = {
        str(k): [{b: sorted(rng.sample(v, k)) for b, v in pls.items()} for _ in range(args.trials)]
        for k in args.shots
    }
    path.write_text(json.dumps({"meta": meta, "shots": shots}, indent=1), encoding="utf-8")
    print(f"[split] 새로 만듦 → {path}")
    return shots


def variants(backbones: list[str], base: dict) -> list[tuple[str, dict]]:
    """비교할 방법 (이름, recog 설정 덮어쓰기). 헤드 파일이 없으면 헤드 방법은 건너뛴다."""
    off = {"use_color": False, "use_area": False}
    on = {"use_color": True, "use_area": True}
    out = [("hsv_area", {"backbone": "none", "use_head": False, **on})]
    for bb in backbones:
        out += [
            (f"{bb}_proto", {"backbone": bb, "use_head": False, **off}),
            (f"{bb}_proto+color_area", {"backbone": bb, "use_head": False, **on}),
        ]
        if Path(base["head_path"].format(backbone=bb)).exists():
            out += [
                (f"{bb}_head", {"backbone": bb, "use_head": True, **off}),
                (f"{bb}_head+color_area", {"backbone": bb, "use_head": True, **on}),
            ]
        else:
            print(f"[skip] 헤드 파일 없음: {base['head_path'].format(backbone=bb)}")
    return out


def score(q: pd.DataFrame, new_ids: set[str]) -> dict[str, float]:
    """시험 크롭별 예측(pred 열) → 지표. 놓기마다 가운데 1장(single)·3장 다수결(vote).

    YOLO 비교(d1_yolo.py)도 같은 함수로 채점한다.
    """
    rows = []
    for _pl, g in q.groupby("placement"):
        single = g[g.is_mid].pred.iloc[0]
        vote = Counter(g.pred).most_common(1)[0][0]
        if list(Counter(g.pred).values()).count(Counter(g.pred)[vote]) > 1:
            vote = single  # 동점이면 가운데 사진 답
        rows.append({"true": g.block_id.iloc[0], "single": single, "vote": vote})
    r = pd.DataFrame(rows)
    m = {}
    for mode in ("single", "vote"):
        ok = r[mode] == r.true
        m[f"acc_{mode}"] = ok.mean()
        m[f"acc_base_{mode}"] = ok[~r.true.isin(new_ids)].mean()
        m[f"acc_new_{mode}"] = ok[r.true.isin(new_ids)].mean()
        # 블록별 정답률의 평균 (8종이 같은 비중 = 기존 6 : 새 2, 문제 수에 안 휘둘림)
        m[f"acc_bal_{mode}"] = float(np.mean([(g[mode] == b).mean() for b, g in r.groupby("true")]))
    for b, g in r.groupby("true"):
        m[f"recall_{b}"] = (g.single == b).mean()
    for a, b in (("R2x2", "R2x2S"), ("B2x2", "B2x2S")):
        for x, y in ((a, b), (b, a)):
            m[f"{x}->{y}"] = (r[r.true == x].single == y).mean()
    return m


def evaluate(
    df,
    feats,
    rec: Recognizer,
    trials: list[dict],
    new_ids: set[str],
    fixed: dict | None = None,
    reg_feats=None,
) -> dict:
    """한 방법·한 K 의 trial 평균 지표.

    fixed: {블록: CropFeatures 또는 None} 이면 그 블록은 trial 의 K장 대신 이 특징으로 등록
    (None = 등록 안 함). 시험 문제(남은 놓기)는 fixed 와 상관없이 같다.
    reg_feats: trial 등록에 쓸 특징 (feats 와 같은 크롭 순서, 예: 회전 보기 포함). 없으면 feats.
    """
    fixed = fixed or {}
    reg_feats = feats if reg_feats is None else reg_feats
    sums: dict[str, list[float]] = {}
    for tr in trials:
        rec.bank = {}
        sup_pl = {p for v in tr.values() for p in v}
        for b, pl in tr.items():
            if b in fixed:
                if fixed[b] is not None:
                    rec.register_features(b, fixed[b])
                continue
            idx = df.index[df.placement.isin(pl) & df.is_mid].tolist()
            rec.register_features(b, reg_feats.take(idx))
        q = df[~df.placement.isin(sup_pl)]
        preds = rec.predict_features(feats.take(q.index.tolist()))
        m = score(q.assign(pred=[p.block_id for p in preds]), new_ids)
        for k, v in m.items():
            sums.setdefault(k, []).append(float(v))
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in sums.items()}


def main() -> None:
    args = parse_args()
    git0 = git_info()  # 실행 시작 시점 코드 상태
    stamp = timestamp()
    set_seed(args.seed)
    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))["recog"]
    blocks = load_blocks()
    new_ids = {b for b, info in blocks.items() if info["role"] == "new"}
    df = load_d1(args.d1)
    print(df.groupby("block_id").agg(crops=("path", "size"), placements=("placement", "nunique")))
    trials = make_trials(df, args)
    crops = [cv2.imread(p) for p in df.abs_path]
    areas = df.area_mm2.tolist()

    mlflow = None
    if args.mlflow:
        import mlflow  # noqa: PLC0415 (선택 설치)

        mlflow.set_experiment(args.mlflow_experiment)
        mlflow.start_run(run_name=f"d1_{stamp}")
        mlflow.set_tags({"git_commit": git0.get("commit"), "git_dirty": git0.get("dirty")})
        mlflow.log_params(
            {"trials": args.trials, "shots": str(args.shots), "seed": args.seed, "n_crops": len(df)}
        )

    rows, models, cache = [], {}, {}
    for name, over in variants(args.backbones, base):
        cfg = {**base, **over}
        bb = cfg["backbone"]
        if bb != "none" and bb not in models:
            models[bb] = load_backbone(bb, "cpu")[0]
        rec = Recognizer(cfg, "cpu", model=models.get(bb))
        key = (bb, cfg["use_head"])
        if key not in cache:  # 특징은 백본·헤드 조합마다 한 번만
            t0 = time.perf_counter()
            cache[key] = rec.features(crops, areas)
            print(f"  [{bb}, head={cfg['use_head']}] 특징 {time.perf_counter() - t0:.1f}s")
        for k in args.shots:
            res = evaluate(df, cache[key], rec, trials[str(k)], new_ids)
            row = {"method": name, "shots": k, **{m: round(v[0], 4) for m, v in res.items()}}
            row["acc_single_std"] = round(res["acc_single"][1], 4)
            rows.append(row)
            print(
                f"  {name:28s} K={k}  8종 {row['acc_single']:.3f} (다수결 {row['acc_vote']:.3f})"
                f"  기존 {row['acc_base_single']:.3f}  새블록 {row['acc_new_single']:.3f}"
            )
            if mlflow:
                with mlflow.start_run(run_name=f"{name}_K{k}", nested=True):
                    mlflow.log_params({"method": name, "shots": k, **over})
                    mlflow.log_metrics(
                        {
                            m.replace(">", "to"): v
                            for m, v in row.items()
                            if m not in ("method", "shots")
                        }
                    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"exp2_d1_{stamp}"
    res = pd.DataFrame(rows)
    res.to_csv(args.out_dir / f"{stem}.csv", index=False)
    heads = {
        bb: base["head_path"].format(backbone=bb)
        for bb in args.backbones
        if Path(base["head_path"].format(backbone=bb)).exists()
    }
    cfg_out = {
        **run_info(
            args,
            data={"d1": args.d1, "trials": args.splits_dir / f"d1_trials_seed{args.seed}.json"},
            weights=heads,
            git=git0,
        ),
        "recog": base,
        "new_blocks": sorted(new_ids),
        "counts": {
            b: {"crops": int(len(g)), "placements": int(g.placement.nunique())}
            for b, g in df.groupby("block_id")
        },
        "note": "등록=놓기 K번 가운데 크롭, 시험=나머지 놓기. single=가운데 1장, vote=3장 다수결",
    }
    save_yaml(args.out_dir / f"{stem}.yaml", cfg_out)
    table = res.pivot_table(index="method", columns="shots", values="acc_single", sort=False)
    print("\n8종 정확도 (가운데 1장)\n", table.to_string())
    print(f"[saved] {args.out_dir / stem}.csv / .yaml")
    if mlflow:
        mlflow.log_artifact(str(args.out_dir / f"{stem}.csv"))
        mlflow.log_artifact(str(args.out_dir / f"{stem}.yaml"))
        mlflow.end_run()
        print("MLflow: `mlflow ui` 실행 후 http://127.0.0.1:5000 에서 확인")


if __name__ == "__main__":
    main()
