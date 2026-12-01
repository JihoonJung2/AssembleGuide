"""실험 2: 고정 백본 + 인식 헤드(메트릭 러닝) vs 백본 단독, 5-way 1/3/5-shot.

분할 (모두 splits/ 에 저장, 있으면 그대로 읽는다)
  - kaggle_classes.yaml      : head_train 10종 / test 6종 (기존)
  - kaggle_head_split.yaml   : head_train 10종 → 학습 7종 / 검증 3종 (헤드 학습·조기 종료용)
  - kaggle_test_pool.json    : 시험 6종 각각 등록용 150장 / 문제용 나머지 (YOLO 비교와 같은 문제)
  - fewshot_episodes_pool_seed0.json : 등록은 등록용 풀에서, 문제는 문제용 풀에서 뽑은 고정 600판

시험 6종은 헤드 학습·설정 선택에 쓰지 않는다. 헤드는 검증 3종 정확도가 가장 높은 시점을 고른다.

    python experiments/exp2_recog/head_fewshot.py --data-root "<...>/LEGO brick images v1"
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from backbone_fewshot import find_data_root, latency_bs1, list_images
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from assembleguide.recog.backbone import BACKBONES, build_transform, embed, load_backbone
from assembleguide.recog.fewshot import classify, prototypes
from assembleguide.recog.head import EmbeddingHead, prototypical_loss

DATASET_NAME = "kaggle_lego16"
# 학습 블록에만 쓰는 보기 변형. 위에서 본 블록은 돌리거나 뒤집어도 같은 블록이다.
VIEWS = {
    "id": lambda im: im,
    "hflip": lambda im: im.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
    "rot90": lambda im: im.transpose(Image.Transpose.ROTATE_90),
    "rot180": lambda im: im.transpose(Image.Transpose.ROTATE_180),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data-root", type=Path, default=None, help="없으면 /kaggle/input 자동 탐색")
    p.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=BACKBONES)
    p.add_argument("--shots", nargs="+", type=int, default=[1, 3, 5])
    p.add_argument("--n-way", type=int, default=5)
    p.add_argument("--n-query", type=int, default=15)
    p.add_argument("--episodes", type=int, default=600, help="시험 판 수")
    p.add_argument("--support-pool", type=int, default=150, help="시험 블록당 등록용 사진 수")
    p.add_argument("--n-val-classes", type=int, default=3)
    # 헤드 학습
    p.add_argument("--train-episodes", type=int, default=3000)
    p.add_argument("--train-shot", type=int, default=5)
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--val-episodes", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--out-dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--temperature", type=float, default=0.1)
    # 공통
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--splits-dir", type=Path, default=Path("splits"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument(
        "--heads-dir", type=Path, default=Path("runs/heads"), help="헤드 가중치 (git 제외)"
    )
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--img-size", type=int, default=224)
    return p.parse_args()


# ── 분할 ─────────────────────────────────────────────────────────


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def save_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def load_or_make_head_split(head_train: list[str], args) -> dict:
    """head_train 10종 → 학습 7종 / 검증 3종."""
    path = args.splits_dir / "kaggle_head_split.yaml"
    if path.exists():
        return load_yaml(path)
    names = sorted(head_train)
    random.Random(args.seed).shuffle(names)
    k = args.n_val_classes
    split = {"seed": args.seed, "train": sorted(names[k:]), "val": sorted(names[:k])}
    save_yaml(path, split)
    print(f"[split] 새로 만듦 → {path}")
    return split


def load_or_make_test_pool(files: dict[str, list[Path]], args) -> dict[str, dict[str, list[str]]]:
    """시험 블록마다 등록용 / 문제용 사진 이름 목록."""
    path = args.splits_dir / "kaggle_test_pool.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rng = random.Random(args.seed)
    pool = {}
    for c in sorted(files):
        names = [f.name for f in files[c]]
        rng.shuffle(names)
        pool[c] = {
            "support": sorted(names[: args.support_pool]),
            "query": sorted(names[args.support_pool :]),
        }
    path.write_text(json.dumps(pool, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[split] 새로 만듦 → {path}")
    return pool


def load_or_make_episodes(pool: dict, args) -> dict[str, list[dict]]:
    """등록은 등록용 풀에서, 문제는 문제용 풀에서. 인덱스로 저장."""
    path = args.splits_dir / f"fewshot_episodes_pool_seed{args.seed}.json"
    meta = {"n_way": args.n_way, "n_query": args.n_query, "episodes": args.episodes}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["meta"] == meta and all(str(k) in saved["shots"] for k in args.shots):
            return saved["shots"]
    rng = random.Random(args.seed)
    classes = sorted(pool)
    shots = {}
    for k in args.shots:
        eps = []
        for _ in range(args.episodes):
            way = rng.sample(classes, args.n_way)
            eps.append(
                {
                    c: {
                        "s": rng.sample(range(len(pool[c]["support"])), k),
                        "q": rng.sample(range(len(pool[c]["query"])), args.n_query),
                    }
                    for c in way
                }
            )
        shots[str(k)] = eps
    path.write_text(json.dumps({"meta": meta, "shots": shots}), encoding="utf-8")
    print(f"[episodes] 새로 만듦 → {path}")
    return shots


# ── 임베딩 ───────────────────────────────────────────────────────


class ViewList(Dataset):
    def __init__(self, paths: list[Path], view: str, transform):
        self.paths, self.view, self.transform = paths, view, transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        im = Image.open(self.paths[i]).convert("RGB")
        return self.transform(VIEWS[self.view](im))


def embed_paths(model, paths: list[Path], views: list[str], args, device) -> torch.Tensor:
    """(N, V, D) 백본 특징. V = 보기 변형 수."""
    tf = build_transform(args.img_size)
    out = []
    for v in views:
        loader = DataLoader(
            ViewList(paths, v, tf), batch_size=args.batch_size, num_workers=args.num_workers
        )
        out.append(torch.cat([embed(model, x.to(device)) for x in loader]))
    return torch.stack(out, dim=1)


# ── 평가·학습 ─────────────────────────────────────────────────────


@torch.no_grad()
def evaluate(sup: dict, qry: dict, episodes: list[dict], head=None) -> np.ndarray:
    """에피소드별 정확도. sup/qry: 클래스 → (N, D) 특징."""
    if head is not None:
        head.eval()
    f = (lambda x: x) if head is None else head
    accs = []
    for ep in episodes:
        s, sy, q, qy = [], [], [], []
        for label, (c, idx) in enumerate(ep.items()):
            s.append(sup[c][idx["s"]])
            q.append(qry[c][idx["q"]])
            sy += [label] * len(idx["s"])
            qy += [label] * len(idx["q"])
        protos = prototypes(f(torch.cat(s)), torch.tensor(sy, device=s[0].device), len(ep))
        pred, _ = classify(f(torch.cat(q)), protos)
        accs.append((pred.cpu() == torch.tensor(qy)).float().mean().item())
    return np.array(accs)


def make_val_episodes(val_emb: dict, args) -> list[dict]:
    """검증 3종: 3-way 5-shot 고정 판. 같은 사진이 등록과 문제에 겹치지 않게."""
    rng = random.Random(args.seed + 1)
    classes = sorted(val_emb)
    eps = []
    for _ in range(args.val_episodes):
        ep = {}
        for c in classes:
            idx = rng.sample(range(len(val_emb[c])), args.train_shot + args.n_query)
            ep[c] = {"s": idx[: args.train_shot], "q": idx[args.train_shot :]}
        eps.append(ep)
    return eps


def train_head(
    train_emb: dict, val_emb: dict, dim: int, args, device
) -> tuple[EmbeddingHead, dict]:
    """학습 7종으로 헤드 학습, 검증 3종 정확도가 가장 높은 시점의 가중치를 돌려준다."""
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    head = EmbeddingHead(dim, args.hidden, args.out_dim, args.dropout).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    val_eps = make_val_episodes(val_emb, args)
    classes = sorted(train_emb)
    n_way = min(args.n_way, len(classes))
    # 헤드 없음 검증 정확도는 기록만 하고, 고르는 건 학습한 헤드 시점들 중에서만
    no_head_acc = float(evaluate(val_emb, val_emb, val_eps).mean())
    best = {"val_acc": -1.0, "episode": 0, "state": None}
    log = [{"episode": 0, "val_acc": round(no_head_acc, 4), "note": "no head"}]
    print(f"    [val] 헤드 없음 {no_head_acc:.4f}")
    t0 = time.perf_counter()
    for ep in range(1, args.train_episodes + 1):
        head.train()
        s, sy, q, qy = [], [], [], []
        for label, c in enumerate(rng.sample(classes, n_way)):
            e = train_emb[c]  # (N, V, D)
            idx = rng.sample(range(e.shape[0]), args.train_shot + args.n_query)
            views = [rng.randrange(e.shape[1]) for _ in idx]
            x = e[idx, views]
            s.append(x[: args.train_shot])
            q.append(x[args.train_shot :])
            sy += [label] * args.train_shot
            qy += [label] * args.n_query
        loss, _ = prototypical_loss(
            head(torch.cat(s)),
            torch.tensor(sy, device=device),
            head(torch.cat(q)),
            torch.tensor(qy, device=device),
            n_way,
            args.temperature,
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ep % args.val_every == 0:
            acc = evaluate(val_emb, val_emb, val_eps, head).mean()
            log.append(
                {"episode": ep, "loss": round(loss.item(), 4), "val_acc": round(float(acc), 4)}
            )
            print(f"    [val] ep {ep} loss {loss.item():.3f} acc {acc:.4f}")
            if acc > best["val_acc"]:
                best = {"val_acc": acc, "episode": ep, "state": copy.deepcopy(head.state_dict())}
    if best["state"] is not None:
        head.load_state_dict(best["state"])
    info = {
        "best_episode": best["episode"],
        "best_val_acc": round(float(best["val_acc"]), 4),
        "no_head_val_acc": round(no_head_acc, 4),
        "train_sec": round(time.perf_counter() - t0, 1),
        "log": log,
    }
    return head, info


def plot(df: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for m, g in df.groupby("method"):
        ls = "-" if m.endswith("_head") else "--"
        ax.errorbar(
            g["shots"],
            g["accuracy_mean"],
            yerr=g["accuracy_ci95"],
            marker="o",
            ls=ls,
            capsize=3,
            label=m,
        )
    ax.set_xlabel("shots (images per class)")
    ax.set_ylabel("accuracy")
    ax.set_xticks(sorted(df["shots"].unique()))
    ax.set_title(f"{DATASET_NAME} test classes, {df['n_way'].iloc[0]}-way (pool split)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = args.data_root or find_data_root()
    print(f"[data] {root}  device={device}")
    cls = load_yaml(args.splits_dir / "kaggle_classes.yaml")
    hs = load_or_make_head_split(cls["head_train"], args)
    test_files = list_images(root, cls["test"])
    pool = load_or_make_test_pool(test_files, args)
    episodes = load_or_make_episodes(pool, args)
    train_files = list_images(root, hs["train"])
    val_files = list_images(root, hs["val"])
    print(f"[split] 학습 {hs['train']}\n        검증 {hs['val']}\n        시험 {cls['test']}")

    rows, heads_info, timing = [], {}, {}
    for bb in args.backbones:
        print(f"[{bb}]")
        model, dim = load_backbone(bb, device)
        t0 = time.perf_counter()
        train_emb = {
            c: embed_paths(model, fs, list(VIEWS), args, device) for c, fs in train_files.items()
        }
        val_emb = {
            c: embed_paths(model, fs, ["id"], args, device)[:, 0] for c, fs in val_files.items()
        }
        sup, qry = {}, {}
        for c, fs in test_files.items():
            by_name = {f.name: f for f in fs}
            sup[c] = embed_paths(
                model, [by_name[n] for n in pool[c]["support"]], ["id"], args, device
            )[:, 0]
            qry[c] = embed_paths(
                model, [by_name[n] for n in pool[c]["query"]], ["id"], args, device
            )[:, 0]
        ms_bs1 = latency_bs1(model, [f for fs in test_files.values() for f in fs], args, device)
        timing[bb] = {
            "embed_sec": round(time.perf_counter() - t0, 1),
            "ms_per_img_bs1": round(ms_bs1, 2),
        }

        head, info = train_head(train_emb, val_emb, dim, args, device)
        heads_info[bb] = info
        args.heads_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"state_dict": head.state_dict(), "in_dim": dim, "args": vars(args)},
            args.heads_dir / f"{bb}_head.pt",
        )

        for method, h in ((f"{bb}_proto", None), (f"{bb}_head", head)):
            for k in args.shots:
                accs = evaluate(sup, qry, episodes[str(k)], h)
                ci = 1.96 * accs.std() / np.sqrt(len(accs))
                rows.append(
                    {
                        "dataset": DATASET_NAME,
                        "method": method,
                        "backbone": bb,
                        "shots": k,
                        "n_way": args.n_way,
                        "episodes": len(accs),
                        "accuracy_mean": round(float(accs.mean()), 4),
                        "accuracy_std": round(float(accs.std()), 4),
                        "train_images_per_class": 0,
                        "add_block_sec": round(
                            k * ms_bs1 / 1000, 3
                        ),  # 헤드 계산은 무시할 만큼 작음
                        "accuracy_ci95": round(float(ci), 4),
                    }
                )
                print(f"  {method:20s} {k}-shot acc {accs.mean():.4f} ± {ci:.4f}")
        del model, train_emb
        if device.type == "cuda":
            torch.cuda.empty_cache()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"exp2_head_{datetime.now():%y%m%d}"
    df = pd.DataFrame(rows)
    df.drop(columns="accuracy_ci95").to_csv(args.out_dir / f"{stem}.csv", index=False)
    cfg = {
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "data_root": str(root),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch": str(torch.__version__),
        "class_split": cls,
        "head_split": hs,
        "timing": timing,
        "heads": {bb: {k: v for k, v in i.items()} for bb, i in heads_info.items()},
        "accuracy_ci95": {f"{r['method']}_{r['shots']}shot": r["accuracy_ci95"] for r in rows},
    }
    save_yaml(args.out_dir / f"{stem}.yaml", cfg)
    plot(df, args.out_dir / f"{stem}.png")
    pivot = df.pivot_table(index="method", columns="shots", values="accuracy_mean")
    print(pivot.to_string())
    print(f"[saved] {args.out_dir / stem}.csv / .yaml / .png, 헤드 가중치 {args.heads_dir}/")


if __name__ == "__main__":
    main()
