"""실험 2: 헤드를 Kaggle 20종 + D1 기존 6종으로 같이 학습하면 새 블록 few-shot 이 좋아지는지.

7.7절 결과: D1 6종만으로는 종류가 적어 과적합, Kaggle 헤드는 사진 스타일이 달라 안 통함.
→ 종류 수(Kaggle)와 사진 스타일(D1)을 둘 다 주는 공동 학습. 매 학습 단계 손실 =
    w × (Kaggle 종류 중 kaggle_way 개 문제) + (1-w) × (D1 기존 6종 문제)

비교 헤드 (모두 검증으로 판 수 선택, 같은 평가 분할 = d1_head.py 와 같은 splits 파일)
  - d1only          : w = 0   (D1 6종만)
  - k20only_{구성}  : w = 1   (Kaggle 만)
  - joint_{구성}    : w ∈ weight_grid 중 검증 최고
  Kaggle 구성(kaggle_select): strict = 경사류 전부 제외 / diverse = 다른 규격 경사류 포함
  (우리 새 블록과 같은 2x2 경사는 어느 쪽이든 제외)
검증: 기존 6종 중 1종을 빼고 학습 → 학습용 놓기 안에서 6종 few-shot, **뺀 1종의 정답률만** 본다
      (6종 돌아가며 평균, 모양 특징만). 경사 2종과 평가용 놓기는 끝까지 보지 않는다.
      (261204 1차 실행은 6종 전체 정답 확률 평균이라 "학습한 5종을 외운 정도"를 재는 버그가 있었음)
seed: --seed 는 분할·검증 문제·Kaggle 종류 선택(고정), --train-seed 는 헤드 학습 난수.
      학습 난수에 따른 흔들림을 보려고 --train-seed 0 1 2 를 따로 돌려
      head_joint_summary.py 로 합친다.
판정: 새 블록 정확도(색·면적 켬)가 헤드 없음보다 effect_threshold(5%p) 이상 높으면 "효과 있음".
필요: data/kaggle_emb/kaggle_emb_{백본}.npz (kaggle/exp2_kaggle_emb 노트북 결과)

    python experiments/exp2_recog/d1_head_joint.py --train-seed 0 [--device cuda] [--mlflow]
    (Kaggle GPU: kaggle/exp2_head_joint 노트북)
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from d1_fewshot import evaluate, load_d1
from d1_head import embed_views, make_trials, split_placements

from assembleguide.common.design import load_blocks
from assembleguide.common.run_info import git_info, run_info, save_yaml, set_seed, timestamp
from assembleguide.recog.augment import augment_copies, context_copies
from assembleguide.recog.backbone import BACKBONES, load_backbone
from assembleguide.recog.head import EmbeddingHead, prototypical_loss, save_head
from assembleguide.recog.recognizer import CropFeatures, Recognizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--d1", type=Path, default=Path("data/d1"))
    p.add_argument("--kaggle-emb-dir", type=Path, default=Path("data/kaggle_emb"))
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=BACKBONES)
    p.add_argument("--shots", nargs="+", type=int, default=[1, 3, 5], help="등록 놓기 수 K")
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--seed", type=int, default=0, help="분할·검증 문제·Kaggle 종류 선택 (고정)")
    p.add_argument("--train-seed", type=int, default=0, help="헤드 학습 난수")
    p.add_argument("--device", default="auto", help="헤드 학습·검증 장치 (auto: GPU 있으면 GPU)")
    p.add_argument("--splits-dir", type=Path, default=Path("splits"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--heads-dir", type=Path, default=Path("runs/heads"))
    p.add_argument("--episode-grid", nargs="+", type=int, default=None, help="시험 실행용")
    p.add_argument(
        "--augment",
        nargs="?",
        const="strong",
        default=None,
        choices=["strong", "mild", "context"],
        help="환경 차이 증강: 학습 크롭마다 망가뜨린 사본 추가."
        " strong(값 없이 --augment) = 설정 head_train.augment, mild = head_train.augment_mild,"
        " context = 배경 증강 head_train.augment_context (여백에 옆 블록·2층 윗면, README 7.10)",
    )
    p.add_argument(
        "--extra-d1",
        type=Path,
        default=None,
        help="헤드 학습에 더할 기존 블록 크롭 meta 폴더 (예: data/d1_fixed_base 웹캠). 새 블록·시험지 금지",
    )
    p.add_argument("--mlflow", action="store_true")
    p.add_argument("--mlflow-experiment", default="exp2_d1_head_joint")
    return p.parse_args()


# ── 학습 ──────────────────────────────────────────────────────────


class D1Data:
    """D1 학습용 임베딩 (N, V, D) + 블록·놓기. 판마다 등록·문제를 서로 다른 놓기에서 뽑는다."""

    def __init__(self, emb: torch.Tensor, labels: list[str], placements: list[str]):
        self.emb, self.classes = emb, sorted(set(labels))
        self.by_pl: dict[str, dict[str, list[int]]] = {c: {} for c in self.classes}
        for i, (c, pl) in enumerate(zip(labels, placements, strict=True)):
            self.by_pl[c].setdefault(pl, []).append(i)

    def episode(self, hp: dict, rng: random.Random):
        s, sy, q, qy = [], [], [], []
        for label, c in enumerate(self.classes):
            pls = list(self.by_pl[c])
            rng.shuffle(pls)
            half = max(1, len(pls) // 2)
            sup = [i for p in pls[:half] for i in self.by_pl[c][p]]
            qry = [i for p in pls[half:] for i in self.by_pl[c][p]] or sup
            si, qi = rng.choices(sup, k=hp["shot"]), rng.choices(qry, k=hp["query"])
            s.append(self.emb[si, [rng.randrange(self.emb.shape[1]) for _ in si]])
            q.append(self.emb[qi, [rng.randrange(self.emb.shape[1]) for _ in qi]])
            sy += [label] * hp["shot"]
            qy += [label] * hp["query"]
        return torch.cat(s), torch.tensor(sy), torch.cat(q), torch.tensor(qy), len(self.classes)


class KaggleData:
    """Kaggle 임베딩 (N, V, D) + 종류. 판마다 kaggle_way 종을 골라 등록·문제 (서로 다른 사진)."""

    def __init__(self, emb: torch.Tensor, labels: np.ndarray):
        self.emb, self.classes = emb, sorted(set(labels.tolist()))
        self.idx = {c: np.flatnonzero(labels == c).tolist() for c in self.classes}

    def episode(self, hp: dict, rng: random.Random):
        s, sy, q, qy = [], [], [], []
        way = rng.sample(self.classes, min(hp["kaggle_way"], len(self.classes)))
        for label, c in enumerate(way):
            idx = rng.sample(self.idx[c], hp["shot"] + hp["query"])
            v = [rng.randrange(self.emb.shape[1]) for _ in idx]
            x = self.emb[idx, v]
            s.append(x[: hp["shot"]])
            q.append(x[hp["shot"] :])
            sy += [label] * hp["shot"]
            qy += [label] * hp["query"]
        return torch.cat(s), torch.tensor(sy), torch.cat(q), torch.tensor(qy), len(way)


def _desc(name: str) -> str:
    """종류 이름에서 부품 번호(첫 단어)를 뺀 설명."""
    return name.split(" ", 1)[1] if " " in name else name


def merge_same_part(labels: np.ndarray) -> np.ndarray:
    """부품 번호(첫 단어)가 같은 종류를 하나로 합친다 (예 '3040 roof tile 1x2' 와 '...1x2x45deg').

    합치지 않으면 같은 모양을 '다른 블록'으로 가르치게 된다. 대표 이름 = 정렬 순 첫 이름.
    """
    names: dict[str, list[str]] = {}
    for c in sorted(set(labels.tolist())):
        names.setdefault(c.split(" ", 1)[0], []).append(c)
    canon = {c: group[0] for group in names.values() for c in group}
    return np.array([canon[c] for c in labels.tolist()])


def select_kaggle(classes: list[str], mode: str, hp: dict, seed: int) -> list[str]:
    """헤드 학습에 쓸 Kaggle 종류. 우리 새 블록과 같은 모양(2x2 경사)은 어느 모드든 제외.

    exclude_words(테크닉 부품 등 우리 블록과 너무 다른 것)는 먼저 뺀다.
    strict : 경사류 전부 제외 → 경사라는 개념을 처음 봄
    diverse: 다른 규격 경사류는 전부 넣고 나머지를 채움 → 같은 계열의 신규 규격이 들어온 상황
    """
    classes = [c for c in classes if not any(w in _desc(c) for w in hp["exclude_words"])]
    slope = [c for c in classes if any(w in _desc(c) for w in hp["slope_words"])]
    same = [c for c in slope if any(w in _desc(c) for w in hp["same_shape_words"])]
    others = [c for c in classes if c not in slope]
    if mode == "strict":
        must = []
    elif mode == "diverse":
        must = [c for c in slope if c not in same]
    else:
        raise ValueError(f"알 수 없는 kaggle_select: {mode}")
    n = hp["kaggle_n_classes"]
    must = must[:n]
    rng = random.Random(seed)
    rest = rng.sample(others, min(len(others), n - len(must)))
    return sorted(must + rest)


def train_snapshots(
    d1: D1Data | None,
    kag: KaggleData | None,
    w: float,
    hp: dict,
    grid: list[int],
    seed: int,
    device: str = "cpu",
) -> tuple[dict[int, dict], list[dict]]:
    """손실 = w·Kaggle + (1-w)·D1. grid 의 판 수마다 가중치를 저장 (한 번 학습으로 여러 시점).

    D1Data·KaggleData 의 emb 는 미리 device 에 올려 둔다 (판마다 옮기지 않게).
    """
    torch.manual_seed(seed)
    rng = random.Random(seed)
    dim = (d1 or kag).emb.shape[-1]
    head = EmbeddingHead(dim, hp["hidden"], hp["out_dim"], hp["dropout"]).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    snaps, log = {}, []
    for ep in range(1, max(grid) + 1):
        head.train()
        loss = torch.zeros(())
        parts = {}
        for name, data, wt in (("d1", d1, 1 - w), ("kaggle", kag, w)):
            if data is None or wt <= 0:
                continue
            s, sy, q, qy, n = data.episode(hp, rng)
            sy, qy = sy.to(device), qy.to(device)
            part, acc = prototypical_loss(head(s), sy, head(q), qy, n, hp["temperature"])
            loss = loss + wt * part
            parts[name] = round(part.item(), 4)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ep in grid:
            snaps[ep] = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            log.append({"episode": ep, **parts})
    return snaps, log


def head_from(state: dict, dim: int, hp: dict) -> EmbeddingHead:
    head = EmbeddingHead(dim, hp["hidden"], hp["out_dim"], hp["dropout"])
    head.load_state_dict(state)
    return head.eval()


# ── 검증 (학습용 놓기 안에서만) ────────────────────────────────────


@torch.no_grad()
def val_score(
    head,
    emb: torch.Tensor,
    labels: list[str],
    placements: list[str],
    hp,
    seed,
    targets: list[str] | None = None,
    device: str = "cpu",
) -> float:
    """기존 6종 few-shot (모양 특징만) 에서 targets 블록 문제의 정답률. emb 는 가운데 크롭 (M, D).

    targets = 헤드 학습에서 뺀 블록 (처음 보는 블록 역할). None 이면 6종 전부 (헤드 없음·Kaggle 만
    처럼 D1 을 안 본 경우). 학습한 블록까지 섞어 재면 "외운 정도"가 점수를 지배한다.
    """
    emb = emb.to(device)
    x = F.normalize(emb if head is None else head.to(device)(emb), dim=-1)
    classes = sorted(set(labels))
    lab = np.array(labels)
    pl = np.array(placements)
    pls = {c: sorted(set(pl[lab == c])) for c in classes}
    rng = random.Random(seed)
    targets = targets or classes
    hits: dict[str, list[float]] = {c: [] for c in targets}
    for _ in range(hp["val_trials"]):
        sup = {c: set(rng.sample(pls[c], min(hp["val_shot"], len(pls[c]) - 1))) for c in classes}
        in_sup = np.array([p in sup[c] for p, c in zip(pl, lab, strict=True)])
        protos = torch.stack(
            [F.normalize(x[np.flatnonzero((lab == c) & in_sup)].mean(0), dim=-1) for c in classes]
        )
        q = np.flatnonzero(~in_sup)
        pred = (x[q] @ protos.T).argmax(1).cpu().numpy()
        for p_i, i in zip(pred, q, strict=True):
            if lab[i] in hits:
                hits[lab[i]].append(float(classes[p_i] == lab[i]))
    return float(np.mean([np.mean(v) for v in hits.values() if v]))


def validate(
    w: float,
    d1_all: dict,
    kag: KaggleData | None,
    val: dict,
    hp: dict,
    grid: list[int],
    seed: int,
    train_seed: int,
    device: str,
) -> dict[int, float]:
    """기존 6종 중 1종씩 빼고 학습 → 6종 few-shot 에서 뺀 1종의 정답률. 판 수별 평균 점수."""
    scores = {ep: [] for ep in grid}
    holdouts = [None] if w >= 1 else sorted(set(d1_all["labels"]))  # Kaggle 만이면 D1 을 안 씀
    for h in holdouts:
        keep = [i for i, lb in enumerate(d1_all["labels"]) if lb != h]
        d1 = None
        if w < 1:
            d1 = D1Data(
                d1_all["emb"][keep].to(device),
                [d1_all["labels"][i] for i in keep],
                [d1_all["placements"][i] for i in keep],
            )
        snaps, _ = train_snapshots(d1, kag, w, hp, grid, train_seed, device)
        dim = d1_all["emb"].shape[-1]
        tg = None if h is None else [h]
        for ep, st in snaps.items():
            head = head_from(st, dim, hp)
            scores[ep].append(
                val_score(head, val["emb"], val["labels"], val["placements"], hp, seed, tg, device)
            )
    return {ep: float(np.mean(v)) for ep, v in scores.items()}


# ── 실행 ──────────────────────────────────────────────────────────


def main() -> None:
    args = parse_args()
    git0 = git_info()
    stamp = timestamp()
    set_seed(args.seed)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = args.device
    tag = (
        {None: "", "strong": "aug_", "mild": "augmild_", "context": "augctx_"}[args.augment]
        + ("web_" if args.extra_d1 else "")
        + f"s{args.train_seed}_{stamp}"
    )
    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))["recog"]
    hp = dict(base["head_train"])
    grid = sorted(args.episode_grid or hp["episode_grid"])
    blocks = load_blocks()
    new_ids = {b for b, info in blocks.items() if info["role"] == "new"}
    base_ids = {b for b, info in blocks.items() if info["role"] == "base"}

    df = load_d1(args.d1)
    split = split_placements(df, base_ids, hp["train_frac"], args)
    train_pl = {p for v in split["train"].values() for p in v}
    df_train = df[df.placement.isin(train_pl)].reset_index(drop=True)
    df_eval = df[~df.placement.isin(train_pl)].reset_index(drop=True)
    assert not set(df_train.block_id) & new_ids, "새 블록이 헤드 학습에 섞임"
    if args.extra_d1:  # 다른 카메라로 찍은 기존 블록 (학습에만, 검증 문제·평가에는 안 씀)
        ext = load_d1(args.extra_d1)
        assert set(ext.block_id) <= base_ids, f"기존 블록만: {set(ext.block_id) - base_ids}"
        ext["is_mid"] = False
        print(f"[extra] {args.extra_d1}: {ext.groupby('block_id').size().to_dict()}")
        df_train = pd.concat([df_train, ext], ignore_index=True)
    trials = make_trials(df_eval, args)
    crops_eval = [cv2.imread(p) for p in df_eval.abs_path]
    crops_train = [cv2.imread(p) for p in df_train.abs_path]
    areas = df_eval.area_mm2.tolist()

    mlflow = None
    if args.mlflow:
        import mlflow  # noqa: PLC0415 (선택 설치)

        mlflow.set_experiment(args.mlflow_experiment)
        mlflow.start_run(run_name=f"d1_head_joint_{tag}")
        mlflow.set_tags(
            {
                "git_commit": git0.get("commit"),
                "git_dirty": git0.get("dirty"),
                "train_seed": args.train_seed,
            }
        )
        mlflow.log_params({f"head_{k}": str(v) for k, v in hp.items()})

    rows, weights, val_rows, chosen, logs = [], {}, [], {}, {}
    kaggle_chosen: dict[str, list[str]] = {}
    head_names: set[str] = set()

    def run(name: str, rec: Recognizer, feats: CropFeatures, extra: dict) -> None:
        for k in args.shots:
            res = evaluate(df_eval, feats, rec, trials[str(k)], new_ids)
            row = {"method": name, "shots": k, **{m: round(v[0], 4) for m, v in res.items()}}
            row["acc_single_std"] = round(res["acc_single"][1], 4)
            rows.append(row)
            print(
                f"  {name:34s} K={k}  8종 {row['acc_single']:.3f}"
                f"  기존 {row['acc_base_single']:.3f}  새블록 {row['acc_new_single']:.3f}"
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

    hsv = Recognizer(
        {**base, "backbone": "none", "use_head": False, "use_color": True, "use_area": True}
    )
    run("hsv_area", hsv, hsv.features(crops_eval, areas), {"backbone": "none"})

    for bb in args.backbones:
        model = load_backbone(bb, "cpu")[0]
        plain = Recognizer({**base, "backbone": bb, "use_head": False}, "cpu", model=model)
        base_feats = plain.features(crops_eval, areas)
        t0 = time.perf_counter()
        train_emb = embed_views(model, crops_train, hp["views"], base["img_size"])
        print(f"[{bb}] 학습 크롭 {len(crops_train)}장 임베딩 {time.perf_counter() - t0:.0f}s")
        d1_all = {
            "emb": train_emb,
            "labels": df_train.block_id.tolist(),
            "placements": df_train.placement.tolist(),
        }
        if (
            args.augment
        ):  # 사본은 원본과 같은 놓기·블록 → 판에서 등록·문제가 다른 놓기로 나뉘는 규칙 유지
            acfg = hp[
                {"strong": "augment", "mild": "augment_mild", "context": "augment_context"}[
                    args.augment
                ]
            ]
            t0 = time.perf_counter()
            make = context_copies if args.augment == "context" else augment_copies
            copies = make(crops_train, acfg["copies"], acfg, args.seed)
            aug = [embed_views(model, c, hp["views"], base["img_size"]) for c in copies]
            d1_all = {
                "emb": torch.cat([train_emb, *aug]),
                "labels": d1_all["labels"] * (1 + len(aug)),
                "placements": d1_all["placements"] * (1 + len(aug)),
            }
            print(
                f"[{bb}] 증강 사본 {len(aug)}×{len(crops_train)}장 {time.perf_counter() - t0:.0f}s"
            )
        mid = df_train.is_mid.to_numpy()
        val = {
            "emb": train_emb[mid, 0],
            "labels": df_train.block_id[mid].tolist(),
            "placements": df_train.placement[mid].tolist(),
        }
        npz = args.kaggle_emb_dir / f"kaggle_emb_{bb}.npz"
        kag_sets: dict[str, KaggleData] = {}
        if npz.exists():
            z = np.load(npz)
            assert z["emb"].shape[1] == hp["views"], "Kaggle 임베딩 보기 수가 설정과 다름"
            all_lab = merge_same_part(z["labels"])
            all_emb = torch.from_numpy(z["emb"].astype(np.float32))
            weights[f"{bb}_kaggle_emb"] = npz
            for mode in hp["kaggle_select"]:
                cls = select_kaggle(sorted(set(all_lab.tolist())), mode, hp, args.seed)
                mask = np.isin(all_lab, cls)
                kag_sets[mode] = KaggleData(all_emb[mask].to(dev), all_lab[mask])
                kaggle_chosen[mode] = cls
                print(f"[{bb}] Kaggle {mode}: {len(cls)}종 {cls}")
        else:
            print(f"[{bb}] Kaggle 임베딩 없음 ({npz}) → d1only 만")

        # 검증: (Kaggle 구성, w) 마다 판 수별 점수
        proto_val = val_score(
            None, val["emb"], val["labels"], val["placements"], hp, args.seed, None, dev
        )
        val_rows.append(
            {"backbone": bb, "kaggle": "-", "w": "none", "episodes": 0, "val": round(proto_val, 4)}
        )
        cands = [(None, 0.0)] + [(m, w) for m in kag_sets for w in [*hp["weight_grid"], 1.0]]
        best = {}
        for mode, w in cands:
            t0 = time.perf_counter()
            sc = validate(
                w, d1_all, kag_sets.get(mode), val, hp, grid, args.seed, args.train_seed, dev
            )
            for ep, v in sc.items():
                val_rows.append(
                    {
                        "backbone": bb,
                        "kaggle": mode or "-",
                        "w": w,
                        "episodes": ep,
                        "val": round(v, 4),
                    }
                )
            ep_best = max(sc, key=sc.get)
            best[(mode, w)] = (ep_best, sc[ep_best])
            print(
                f"  [검증] {mode or 'd1':7s} w={w:.2f}"
                f"  판 수별 {({e: round(v, 3) for e, v in sc.items()})}"
                f"  → {ep_best}판 ({time.perf_counter() - t0:.0f}s)"
            )
        print(f"  [검증] 헤드 없음 {proto_val:.3f}")
        plan = {"d1only": (None, 0.0)}
        for m in kag_sets:
            plan[f"k20only_{m}"] = (m, 1.0)
            plan[f"joint_{m}"] = (m, max(hp["weight_grid"], key=lambda w, m=m: best[(m, w)][1]))
        chosen[bb] = {
            n: {"kaggle": m, "w": w, "episodes": best[(m, w)][0], "val": round(best[(m, w)][1], 4)}
            for n, (m, w) in plan.items()
        }
        print(f"  [선택] {chosen[bb]}")

        # 예전 Kaggle 7종 헤드는 k20only 로 대체 (Kaggle·로컬 실행의 후보를 같게)
        heads: dict[str, EmbeddingHead | None] = {"proto": None}
        full_d1 = D1Data(d1_all["emb"].to(dev), d1_all["labels"], d1_all["placements"])
        for name, (m, w) in plan.items():
            ep = best[(m, w)][0]
            snaps, log = train_snapshots(
                full_d1 if w < 1 else None, kag_sets.get(m), w, hp, [ep], args.train_seed, dev
            )
            head = head_from(snaps[ep], train_emb.shape[-1], hp)
            path = args.heads_dir / f"{bb}_{name}_{tag}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            save_head(head, train_emb.shape[-1], hp, path)
            weights[f"{bb}_{name}"] = path
            logs[f"{bb}_{name}"] = log
            heads[name] = head
        head_names.update(h for h in heads if h != "proto")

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

    # 판정: 새 블록 정확도(색·면적 켬)가 헤드 없음보다 effect_threshold 이상 높은가
    res = pd.DataFrame(rows)
    effect = []
    for bb in args.backbones:
        ref = res[res.method == f"{bb}_proto+color_area"].set_index("shots").acc_new_single
        for name in sorted(head_names):
            sub = res[res.method == f"{bb}_{name}+color_area"].set_index("shots").acc_new_single
            for k, v in sub.items():
                d = float(v - ref[k])
                effect.append(
                    {"backbone": bb, "head": name, "shots": int(k), "delta_new": round(d, 4),
                     "effect": d >= hp["effect_threshold"]}  # fmt: skip
                )
    eff = pd.DataFrame(effect)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"exp2_d1_head_joint_{tag}"
    res.to_csv(args.out_dir / f"{stem}.csv", index=False)
    pd.DataFrame(val_rows).to_csv(args.out_dir / f"{stem}_val.csv", index=False)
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
                weights=weights,
                git=git0,
            ),
            "recog": base,
            "head_train": hp,
            "episode_grid": grid,
            "chosen": chosen,
            "kaggle_classes": kaggle_chosen,
            "effect": effect,
            "head_logs": logs,
            "train_seed": args.train_seed,
            "note": "검증=기존 6종 1종씩 빼고 뺀 블록 정답률(학습용 놓기 안). 평가 분할=d1_head.py",
        },
    )
    print("\n새 블록 정확도 차이 (헤드 - 헤드 없음, 색·면적 켬). 효과 기준", hp["effect_threshold"])
    if len(eff):
        print(
            eff.pivot_table(index=["backbone", "head"], columns="shots", values="delta_new").round(
                3
            )
        )
    print(f"[saved] {args.out_dir / stem}.csv / _val.csv / .yaml")
    if mlflow:
        for f in (f"{stem}.csv", f"{stem}_val.csv", f"{stem}.yaml"):
            mlflow.log_artifact(str(args.out_dir / f))
        mlflow.end_run()


if __name__ == "__main__":
    main()
