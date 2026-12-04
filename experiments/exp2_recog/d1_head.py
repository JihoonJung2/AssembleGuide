"""실험 2: 헤드를 우리 블록(D1 기존 6종)으로 학습해 few-shot 이 좋아지는지.

Kaggle 렌더링 사진으로 학습한 헤드는 우리 실사 크롭에서 오히려 성능을 떨어뜨렸다 (README 7.6).
그래서 헤드를 D1 기존 6종으로 학습하고, 새 블록(경사 2종)은 학습에 전혀 쓰지 않고 등록만 해 본다.

분할 (splits/ 에 저장, 있으면 그대로 읽음)
  - d1_head_split_seed{seed}.json : 기존 6종 블록마다 놓기를 train_frac(40%) 학습 / 나머지 평가
  - d1_head_trials_seed{seed}.json: 평가용 놓기에서 K번 등록·나머지 시험, trials 번
    (새 블록은 전부 평가용)
비교 (모두 같은 평가 분할): 헤드 없음 / Kaggle 헤드 / D1 헤드(처음부터)
      / D1 헤드(Kaggle 에서 이어서)
      × 색·면적 끔/켬, + HSV 색+면적 baseline
학습: 검증으로 시점을 고르지 않고 고정 판 수(설정) → 평가 데이터를 보고 고르는 일이 없다.
      판마다 블록별로 등록·문제 크롭을 서로 다른 놓기에서 뽑아, 놓기가 달라도 같은 블록이 가깝게.
설정: configs/default.yaml 의 recog.head_train

    python experiments/exp2_recog/d1_head.py [--mlflow]
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from d1_fewshot import evaluate, load_d1
from PIL import Image

from assembleguide.common.design import load_blocks
from assembleguide.common.run_info import git_info, run_info, save_yaml, set_seed, timestamp
from assembleguide.recog.backbone import BACKBONES, build_transform, embed, load_backbone
from assembleguide.recog.head import EmbeddingHead, load_head, prototypical_loss, save_head
from assembleguide.recog.recognizer import CropFeatures, Recognizer
from assembleguide.recog.views import views_of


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
    p.add_argument(
        "--heads-dir", type=Path, default=Path("runs/heads"), help="헤드 가중치 (git 제외)"
    )
    p.add_argument("--episodes", type=int, default=None, help="없으면 설정값 (시험 실행용)")
    p.add_argument("--mlflow", action="store_true")
    p.add_argument("--mlflow-experiment", default="exp2_d1_head")
    return p.parse_args()


# ── 분할 ──────────────────────────────────────────────────────────


def split_placements(df: pd.DataFrame, base_ids: set[str], frac: float, args) -> dict:
    """기존 블록마다 놓기를 학습 / 평가로. 새 블록은 전부 평가."""
    path = args.splits_dir / f"d1_head_split_seed{args.seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    pls = {b: sorted(g.placement.unique()) for b, g in df.groupby("block_id")}
    meta = {"train_frac": frac, "placements": {b: len(v) for b, v in pls.items()}}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["meta"] == meta:
            return saved
        raise ValueError(
            f"{path} 는 다른 설정({saved['meta']})으로 만든 분할. 덮어쓰지 않음 "
            "→ 데이터가 바뀌었으면 파일을 직접 지우고, 시험 실행이면 --splits-dir 를 따로 지정"
        )
    rng = random.Random(args.seed)
    split = {"meta": meta, "train": {}, "eval": {}}
    for b, v in pls.items():
        v = v[:]
        rng.shuffle(v)
        n = round(len(v) * frac) if b in base_ids else 0
        split["train"][b] = sorted(v[:n])
        split["eval"][b] = sorted(v[n:])
    path.write_text(json.dumps(split, indent=1), encoding="utf-8")
    print(f"[split] 새로 만듦 → {path}")
    return split


def make_trials(df_eval: pd.DataFrame, args) -> dict[str, list[dict[str, list[str]]]]:
    """평가용 놓기에서 K 별·trial 별 등록 놓기."""
    path = args.splits_dir / f"d1_head_trials_seed{args.seed}.json"
    pls = {b: sorted(g.placement.unique()) for b, g in df_eval.groupby("block_id")}
    meta = {"trials": args.trials, "placements": {b: len(v) for b, v in pls.items()}}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["meta"] == meta and all(str(k) in saved["shots"] for k in args.shots):
            return saved["shots"]
        raise ValueError(
            f"{path} 는 다른 설정({saved['meta']}, K {list(saved['shots'])})으로 만든 문제 목록. "
            "덮어쓰지 않음 → 시험 실행이면 --splits-dir 를 따로 지정"
        )
    rng = random.Random(args.seed)
    shots = {
        str(k): [{b: sorted(rng.sample(v, k)) for b, v in pls.items()} for _ in range(args.trials)]
        for k in args.shots
    }
    path.write_text(json.dumps({"meta": meta, "shots": shots}, indent=1), encoding="utf-8")
    print(f"[trials] 새로 만듦 → {path}")
    return shots


# ── 헤드 학습 ─────────────────────────────────────────────────────


@torch.no_grad()
def embed_views(model, crops: list[np.ndarray], n_views: int, img_size: int) -> torch.Tensor:
    """(N, V, D) 백본 임베딩 (L2 정규화, 인식기와 같은 전처리)."""
    tf = build_transform(img_size)
    out = []
    for v in range(n_views):
        imgs = [
            tf(Image.fromarray(cv2.cvtColor(views_of(c, n_views)[v], cv2.COLOR_BGR2RGB)))
            for c in crops
        ]
        x = torch.stack(imgs)
        out.append(torch.cat([embed(model, x[i : i + 64]) for i in range(0, len(x), 64)]))
    return torch.stack(out, dim=1)


def train_head(
    emb: torch.Tensor, labels: list[str], placements: list[str], hp: dict, init, seed: int
) -> tuple[EmbeddingHead, list[dict]]:
    """prototypical loss 로 고정 판 수 학습. 판마다 블록별로 등록·문제를 서로 다른 놓기에서."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    if init is None:
        head = EmbeddingHead(emb.shape[-1], hp["hidden"], hp["out_dim"], hp["dropout"])
    else:
        head = copy.deepcopy(init)
    opt = torch.optim.Adam(head.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    classes = sorted(set(labels))
    by_pl = {c: {} for c in classes}
    for i, (c, pl) in enumerate(zip(labels, placements, strict=True)):
        by_pl[c].setdefault(pl, []).append(i)
    log = []
    for ep in range(1, hp["episodes"] + 1):
        head.train()
        s, sy, q, qy = [], [], [], []
        for label, c in enumerate(classes):
            pls = list(by_pl[c])
            rng.shuffle(pls)
            half = max(1, len(pls) // 2)
            sup_idx = [i for p in pls[:half] for i in by_pl[c][p]]
            qry_idx = [i for p in pls[half:] for i in by_pl[c][p]] or sup_idx
            si = rng.choices(sup_idx, k=hp["shot"])
            qi = rng.choices(qry_idx, k=hp["query"])
            s.append(emb[si, [rng.randrange(emb.shape[1]) for _ in si]])
            q.append(emb[qi, [rng.randrange(emb.shape[1]) for _ in qi]])
            sy += [label] * hp["shot"]
            qy += [label] * hp["query"]
        loss, acc = prototypical_loss(
            head(torch.cat(s)),
            torch.tensor(sy),
            head(torch.cat(q)),
            torch.tensor(qy),
            len(classes),
            hp["temperature"],
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ep % 100 == 0 or ep == 1:
            log.append({"episode": ep, "loss": round(loss.item(), 4), "train_acc": round(acc, 4)})
    head.eval()
    return head, log


# ── 실행 ──────────────────────────────────────────────────────────


def main() -> None:
    args = parse_args()
    git0 = git_info()
    stamp = timestamp()
    set_seed(args.seed)
    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))["recog"]
    hp = dict(base["head_train"])
    if args.episodes:
        hp["episodes"] = args.episodes
    blocks = load_blocks()
    new_ids = {b for b, info in blocks.items() if info["role"] == "new"}
    base_ids = {b for b, info in blocks.items() if info["role"] == "base"}

    df = load_d1(args.d1)
    split = split_placements(df, base_ids, hp["train_frac"], args)
    train_pl = {p for v in split["train"].values() for p in v}
    df_train = df[df.placement.isin(train_pl)].reset_index(drop=True)
    df_eval = df[~df.placement.isin(train_pl)].reset_index(drop=True)
    assert not set(df_train.block_id) & new_ids, "새 블록이 헤드 학습에 섞임"
    print("학습 놓기:", {b: len(v) for b, v in split["train"].items()})
    print("평가 놓기:", {b: len(v) for b, v in split["eval"].items()})
    trials = make_trials(df_eval, args)
    crops_eval = [cv2.imread(p) for p in df_eval.abs_path]
    crops_train = [cv2.imread(p) for p in df_train.abs_path]
    areas = df_eval.area_mm2.tolist()

    mlflow = None
    if args.mlflow:
        import mlflow  # noqa: PLC0415 (선택 설치)

        mlflow.set_experiment(args.mlflow_experiment)
        mlflow.start_run(run_name=f"d1_head_{stamp}")
        mlflow.set_tags({"git_commit": git0.get("commit"), "git_dirty": git0.get("dirty")})
        mlflow.log_params({f"head_{k}": v for k, v in hp.items()})

    rows, weights, logs = [], {}, {}

    def run(name: str, rec: Recognizer, feats: CropFeatures, extra: dict) -> None:
        for k in args.shots:
            res = evaluate(df_eval, feats, rec, trials[str(k)], new_ids)
            row = {"method": name, "shots": k, **{m: round(v[0], 4) for m, v in res.items()}}
            row["acc_single_std"] = round(res["acc_single"][1], 4)
            rows.append(row)
            print(
                f"  {name:36s} K={k}  8종 {row['acc_single']:.3f}"
                f"  기존 {row['acc_base_single']:.3f}"
                f"  새블록 {row['acc_new_single']:.3f}"
            )
            if mlflow:
                with mlflow.start_run(run_name=f"{name}_K{k}", nested=True):
                    mlflow.log_params({"method": name, "shots": k, **extra})
                    mlflow.log_metrics(
                        {
                            m.replace(">", "to"): v
                            for m, v in row.items()
                            if m not in ("method", "shots")
                        }
                    )

    hsv_cfg = {**base, "backbone": "none", "use_head": False, "use_color": True, "use_area": True}
    hsv = Recognizer(hsv_cfg)
    run("hsv_area", hsv, hsv.features(crops_eval, areas), {"backbone": "none"})

    for bb in args.backbones:
        model = load_backbone(bb, "cpu")[0]
        plain = Recognizer({**base, "backbone": bb, "use_head": False}, "cpu", model=model)
        base_feats = plain.features(crops_eval, areas)  # 헤드 없는 백본 임베딩
        t0 = time.perf_counter()
        train_emb = embed_views(model, crops_train, hp["views"], base["img_size"])
        print(
            f"[{bb}] 학습 크롭 {len(crops_train)}장 × {hp['views']}보기 임베딩"
            f" {time.perf_counter() - t0:.0f}s"
        )

        heads: dict[str, EmbeddingHead | None] = {"proto": None}
        kaggle_path = Path(base["head_path"].format(backbone=bb))
        kaggle = load_head(kaggle_path) if kaggle_path.exists() else None
        if kaggle is not None:
            heads["kagglehead"] = kaggle
            weights[f"{bb}_kagglehead"] = kaggle_path
        inits = {"d1head": None, **({"d1head_ft": kaggle} if kaggle is not None else {})}
        for hname, init in inits.items():
            t0 = time.perf_counter()
            head, log = train_head(
                train_emb,
                df_train.block_id.tolist(),
                df_train.placement.tolist(),
                hp,
                init,
                args.seed,
            )
            path = args.heads_dir / f"{bb}_{hname}_{stamp}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            save_head(head, train_emb.shape[-1], hp, path)
            weights[f"{bb}_{hname}"] = path
            logs[f"{bb}_{hname}"] = {"train_sec": round(time.perf_counter() - t0, 1), "log": log}
            heads[hname] = head
            print(f"  [{bb}] {hname} 학습 끝: 마지막 {log[-1]}")

        for hname, head in heads.items():
            emb = base_feats.emb
            if head is not None:
                with torch.no_grad():
                    emb = head(torch.from_numpy(emb)).numpy()
            feats = CropFeatures(emb, base_feats.hue, base_feats.log_area)
            for on in (False, True):
                cfg = {**base, "backbone": bb, "use_head": False, "use_color": on, "use_area": on}
                rec = Recognizer(cfg, "cpu", model=model)
                name = f"{bb}_{hname}" + ("+color_area" if on else "")
                run(name, rec, feats, {"backbone": bb, "head": hname, "color_area": on})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"exp2_d1_head_{stamp}"
    res = pd.DataFrame(rows)
    res.to_csv(args.out_dir / f"{stem}.csv", index=False)
    cfg_out = {
        **run_info(
            args,
            data={
                "d1": args.d1,
                "split": args.splits_dir / f"d1_head_split_seed{args.seed}.json",
                "trials": args.splits_dir / f"d1_head_trials_seed{args.seed}.json",
            },
            weights=weights,
            git=git0,
        ),
        "recog": base,
        "head_train": hp,
        "new_blocks": sorted(new_ids),
        "n_crops": {"train": len(df_train), "eval": len(df_eval)},
        "head_logs": logs,
        "note": "기존 6종 놓기 40%로 헤드 학습, 나머지 놓기 + 새 블록 전부로 평가 (같은 분할).",
    }
    save_yaml(args.out_dir / f"{stem}.yaml", cfg_out)
    table = res.pivot_table(index="method", columns="shots", values="acc_new_single", sort=False)
    print("\n새 블록(경사 2종) 정확도\n", table.to_string())
    print(f"[saved] {args.out_dir / stem}.csv / .yaml, 헤드 {args.heads_dir}/")
    if mlflow:
        mlflow.log_artifact(str(args.out_dir / f"{stem}.csv"))
        mlflow.log_artifact(str(args.out_dir / f"{stem}.yaml"))
        mlflow.end_run()


if __name__ == "__main__":
    main()
