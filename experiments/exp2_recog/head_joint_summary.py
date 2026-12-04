"""d1_head_joint.py 를 학습 seed 여러 개로 돌린 결과를 합쳐 평균 ± 표준편차 표를 만든다.

    python experiments/exp2_recog/head_joint_summary.py [--mlflow] \
        --inputs results/exp2_d1_head_joint_s0_*.csv results/exp2_d1_head_joint_s1_*.csv ...

결과: results/exp2_d1_head_joint_summary_{시각}.csv (방법·K 마다 평균·표준편차·seed 수)
      + .yaml (입력 파일 md5, 효과 판정). 효과 = 새 블록 정확도(색·면적 켬)의 seed 평균이
      헤드 없음보다 effect_threshold 이상 높고, seed 마다 따로 봐도 전부 높을 때.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from assembleguide.common.run_info import file_md5, git_info, run_info, save_yaml, timestamp

METRICS = ["acc_single", "acc_base_single", "acc_new_single", "acc_vote", "acc_new_vote"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--inputs", nargs="+", type=Path, required=True, help="seed 별 결과 csv")
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--mlflow", action="store_true")
    p.add_argument("--mlflow-experiment", default="exp2_d1_head_joint")
    return p.parse_args()


def seed_of(path: Path) -> int:
    """파일 이름 exp2_d1_head_joint_s{seed}_{시각}.csv → seed."""
    return int(path.stem.split("_s", 1)[1].split("_", 1)[0])


def main() -> None:
    args = parse_args()
    git0 = git_info()
    stamp = timestamp()
    hp = yaml.safe_load(args.config.read_text(encoding="utf-8"))["recog"]["head_train"]
    thr = hp["effect_threshold"]

    df = pd.concat([pd.read_csv(f).assign(seed=seed_of(f)) for f in args.inputs])
    seeds = sorted(int(s) for s in df.seed.unique())
    assert len(seeds) == len(args.inputs), f"seed 가 겹침: {[f.name for f in args.inputs]}"
    g = df.groupby(["method", "shots"], sort=False)[METRICS]
    summ = g.mean().round(4).add_suffix("_mean").join(g.std(ddof=0).round(4).add_suffix("_std"))
    summ["n_seeds"] = g.size()
    summ = summ.reset_index()

    # 효과 판정: 같은 백본의 헤드 없음(proto+color_area) 대비 새 블록 정확도 차이
    effect = []
    ca = df[df.method.str.endswith("+color_area")]
    backbones = sorted(
        {m.removesuffix("_proto+color_area") for m in ca.method if m.endswith("_proto+color_area")}
    )
    for (method, k), sub in ca.groupby(["method", "shots"]):
        bb = next((b for b in backbones if method.startswith(f"{b}_")), None)
        head = method.removesuffix("+color_area").removeprefix(f"{bb}_")
        if bb is None or head == "proto":
            continue
        ref = ca[(ca.method == f"{bb}_proto+color_area") & (ca.shots == k)].set_index("seed")
        d = sub.set_index("seed").acc_new_single - ref.acc_new_single
        effect.append(
            {
                "backbone": bb,
                "head": head,
                "shots": int(k),
                "delta_new_mean": round(float(d.mean()), 4),
                "delta_new_min": round(float(d.min()), 4),
                "effect": bool(d.mean() >= thr and (d > 0).all()),
            }
        )
    eff = pd.DataFrame(effect)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"exp2_d1_head_joint_summary_{stamp}"
    summ.to_csv(args.out_dir / f"{stem}.csv", index=False)
    save_yaml(
        args.out_dir / f"{stem}.yaml",
        {
            **run_info(args, git=git0),
            "inputs": {str(f): file_md5(f) for f in args.inputs},
            "seeds": seeds,
            "effect_threshold": thr,
            "effect": effect,
            "note": "효과 = seed 평균 차이 >= 기준, 그리고 모든 seed 에서 차이 > 0",
        },
    )

    show = summ[summ.method.str.endswith("+color_area") | summ.method.str.startswith("hsv")]
    for m in ("acc_new_single", "acc_base_single", "acc_single"):
        t = show.assign(
            v=(show[f"{m}_mean"] * 100).round(1).astype(str)
            + " ± "
            + (show[f"{m}_std"] * 100).round(1).astype(str)
        ).pivot_table(index="method", columns="shots", values="v", aggfunc="first", sort=False)
        print(f"\n[{m}] 평균 ± 표준편차 (%), seed {seeds}")
        print(t.to_string())
    if len(eff):
        print(f"\n새 블록 정확도 차이 (헤드 - 헤드 없음, 색·면적 켬), 기준 {thr}")
        print(eff.pivot_table(index=["backbone", "head"], columns="shots", values="delta_new_mean"))
        print("효과 있음:", eff[eff.effect][["backbone", "head", "shots"]].values.tolist())
    print(f"[saved] {args.out_dir / stem}.csv / .yaml")

    if args.mlflow:
        import mlflow  # noqa: PLC0415 (선택 설치)

        mlflow.set_experiment(args.mlflow_experiment)
        with mlflow.start_run(run_name=f"summary_{stamp}"):
            mlflow.set_tags({"git_commit": git0.get("commit"), "seeds": str(list(seeds))})
            for r in summ.to_dict("records"):
                with mlflow.start_run(run_name=f"{r['method']}_K{r['shots']}", nested=True):
                    mlflow.log_params({"method": r["method"], "shots": r["shots"]})
                    mlflow.log_metrics(
                        {k: v for k, v in r.items() if k not in ("method", "shots")}
                    )
            for f in (f"{stem}.csv", f"{stem}.yaml"):
                mlflow.log_artifact(str(args.out_dir / f))


if __name__ == "__main__":
    main()
