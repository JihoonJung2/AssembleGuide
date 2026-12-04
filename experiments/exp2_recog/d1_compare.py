"""실험 2 최종 비교: 등록 방식 vs YOLO 재학습 (D1 현장형).

결과 파일만 읽어 표·그림을 만든다 (새로 학습 안 함).

    python experiments/exp2_recog/d1_compare.py

입력 (기본값 = 12/4 결과)
  --incremental  d1_incremental.py 의 _summary.csv  (우리 방법·HSV 정확도, 헤드 seed 평균)
  --yolo-gpu     d1_yolo.py Kaggle T4 결과          (YOLO 정확도, 20회 평균)
  --yolo-cpu     d1_yolo.py 노트북 CPU 결과         (YOLO 재학습 시간·우리 등록 시간)
출력: results/exp2_d1_compare_{시각}.csv / .yaml / _acc.png / _time.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from assembleguide.common.run_info import (  # noqa: E402
    file_md5,
    git_info,
    run_info,
    save_yaml,
    timestamp,
)

RES = Path("results")

# 표에 넣을 방법: (표시 이름, 출처, 결과 파일 안 이름). 순서 = 그림 색 순서 (고정)
METHODS = [
    ("우리: DINOv2 + 헤드 + 색·면적", "inc", "dinov2_vits14_joint_strict+color_area"),
    ("YOLO 전체 재학습", "yolo", "yolo_full"),
    ("YOLO FC만 재학습", "yolo", "yolo_fc"),
    ("ResNet18 + 색·면적 (헤드 없음)", "inc", "resnet18_proto+color_area"),
    ("HSV 색·면적 규칙 (baseline)", "inc", "hsv_area"),
]
# 범주색 (dataviz 기본 팔레트 1~5번, 밝은 배경 검증 통과). 이름과 같이 표시해 색만으로 구분하지 않음
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
MARKERS = ["o", "s", "D", "^", "v"]
TEXT = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--incremental", type=Path, default=RES / "exp2_d1_incremental_261204_1907_summary.csv"
    )
    p.add_argument("--yolo-gpu", type=Path, default=RES / "exp2_d1_yolo_261204_1141.csv")
    p.add_argument("--yolo-cpu", type=Path, default=RES / "exp2_d1_yolo_261204_2210.csv")
    p.add_argument("--condition", default="base_full", help="현장형 = 기존 고정 + 새 2종만 K장")
    p.add_argument("--out-dir", type=Path, default=RES)
    return p.parse_args()


def build_table(args: argparse.Namespace) -> pd.DataFrame:
    """방법 × K 마다 정확도(블록별 평균·기존·새)와 새 블록 추가 시간(노트북 CPU·GPU)."""
    inc = pd.read_csv(args.incremental)
    inc = inc[inc.condition == args.condition]
    gpu = pd.read_csv(args.yolo_gpu)
    gpu = gpu[gpu.condition == "after"]
    cpu = pd.read_csv(args.yolo_cpu)

    rows = []
    for label, src, name in METHODS:
        for k in sorted(inc.shots.unique()):
            r = {"method": label, "key": name, "shots": int(k)}
            if src == "inc":
                s = inc[(inc.method == name) & (inc.shots == k)].iloc[0]
                for m in ("acc_bal", "acc_base", "acc_new"):
                    r[m] = s[f"{m}_single_mean"]
                    r[f"{m}_std"] = s[f"{m}_single_std"]
                r["std_over"] = f"헤드 학습 seed {int(s.n_seeds)}개"
                t = cpu[(cpu.method == name) & (cpu.condition == "register") & (cpu.shots == k)]
                r["add_sec_cpu"] = t.add_sec.iloc[0] if len(t) else float("nan")
                r["add_kind"] = "등록" if len(t) else ""
            else:
                g = gpu[(gpu.method == name) & (gpu.shots == k)]
                for m in ("acc_bal", "acc_base", "acc_new"):
                    r[m] = g[f"{m}_single"].mean()
                    r[f"{m}_std"] = g[f"{m}_single"].std(ddof=0)
                r["std_over"] = f"분할 {g.trial.nunique()}회"
                r["add_sec_gpu"] = g.add_sec.mean()
                t = cpu[(cpu.method == name) & (cpu.condition == "after") & (cpu.shots == k)]
                r["add_sec_cpu"] = t.add_sec.mean()
                r["add_kind"] = "재학습"
            rows.append(r)
    return pd.DataFrame(rows)


def set_font() -> None:
    """한글 글꼴 (Windows 맑은 고딕, 없으면 나눔고딕, 그것도 없으면 기본)."""
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Malgun Gothic", "NanumGothic", "AppleGothic"):
        if name in have:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def style(ax: plt.Axes) -> None:
    """눈에 덜 띄는 축·격자."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT)
    ax.set_axisbelow(True)


def plot_acc(t: pd.DataFrame, path: Path) -> None:
    """그림 1: 새 블록 사진 수 K 별 블록별 평균 정확도."""
    fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=200)
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for (label, _, name), c, mk in zip(METHODS, COLORS, MARKERS, strict=True):
        d = t[t.key == name]
        ax.plot(
            d.shots,
            d.acc_bal * 100,
            color=c,
            linewidth=2,
            marker=mk,
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=1.5,
            label=label,
            zorder=3,
        )
    # 값 표시는 오른쪽 끝(K 최대)에만 (가운데 점끼리 겹치지 않게)
    k_max = t.shots.max()
    for _, _, name in METHODS:
        v = t[(t.key == name) & (t.shots == k_max)].acc_bal.iloc[0] * 100
        ax.annotate(
            f"{v:.1f}",
            (k_max, v),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=TEXT,
        )
    ax.set_xticks(sorted(t.shots.unique()))
    ax.set_xlim(t.shots.min() - 0.3, k_max + 0.6)
    ax.set_xlabel("새 블록 1종당 사진 수 (K)", color=TEXT)
    ax.set_ylabel("블록별 평균 정확도 (%)", color=TEXT)
    ax.set_ylim(60, 102)
    ax.set_title(
        "새 블록 2종 추가 후 8종 정확도 (기존 6종 그대로 + 새 2종 K장)",
        loc="left",
        fontsize=11,
        color=TEXT,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8, frameon=False)
    fig.text(
        0.01,
        0.01,
        "D1 우리 촬영 블록. 블록별 평균 = 8종 정답률 평균 (기존 6 : 새 2). "
        "YOLO 20회 분할 평균, 우리 방법 헤드 seed 3개 평균",
        fontsize=7,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def plot_time(t: pd.DataFrame, path: Path, k: int) -> None:
    """그림 2: 새 블록 2종 추가 시간 (노트북 CPU, 로그 축).

    로그 축엔 0 이 없어서 막대 대신 점으로 그린다.
    """
    d = t[(t.shots == k) & t.add_sec_cpu.notna()].copy()
    order = [m for _, _, m in METHODS if m in set(d.key)]
    d = d.set_index("key").loc[order].reset_index()
    color = {m: c for (_, _, m), c in zip(METHODS, COLORS, strict=True)}
    marker = {m: mk for (_, _, m), mk in zip(METHODS, MARKERS, strict=True)}

    d = d.sort_values("add_sec_cpu").reset_index(drop=True)  # 빠른 순 (색은 방법을 따라감)

    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=200)
    style(ax)
    ax.grid(axis="y", which="major", color=GRID, linewidth=0.8)
    x = list(range(len(d)))
    for xi, (_, r) in zip(x, d.iterrows(), strict=True):
        sec = r.add_sec_cpu
        ax.vlines(xi, 0.01, sec, color=GRID, linewidth=2, zorder=1)
        ax.plot(
            xi,
            sec,
            marker=marker[r.key],
            markersize=10,
            color=color[r.key],
            markeredgecolor="white",
            markeredgewidth=1.5,
            zorder=3,
        )
        txt = f"{sec:.2f}초" if sec < 10 else f"{sec:.0f}초\n({sec / 60:.1f}분)"
        ax.annotate(
            txt,
            (xi, sec),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            color=TEXT,
        )
    # 줄바꿈한 방법 이름 + 등록/재학습 구분
    names = [
        m.replace(" + 색·면적", "\n+ 색·면적").replace(" 재학습", "\n재학습") for m in d.method
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(
        [n if k in n else f"{n}\n[{k}]" for n, k in zip(names, d.add_kind, strict=True)],
        fontsize=8.5,
    )
    ax.set_xlim(-0.6, len(d) - 0.4)
    ax.set_yscale("log")
    ax.set_ylim(0.03, 2000)
    ax.set_yticks([0.1, 1, 10, 100, 1000])
    ax.set_yticklabels(["0.1초", "1초", "10초", "100초", "1000초"])
    ax.set_ylabel("새 블록 2종 추가 시간 (로그 축)", color=TEXT)
    ax.set_title(
        f"새 블록 2종 추가 시간 (K={k}장, 노트북 CPU, 로그 축)", loc="left", fontsize=11, color=TEXT
    )
    fig.text(
        0.01,
        0.01,
        "등록 = 사진 특징만 계산해 저장 (10회 중앙값). 재학습 = 기존 6종 사진까지 "
        "8종 전체를 다시 학습 (50 epoch, 1회). HSV 규칙은 시간 미측정",
        fontsize=7,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    git0 = git_info()
    stamp = timestamp()
    set_font()

    t = build_table(args)
    k_max = int(t.shots.max())
    stem = f"exp2_d1_compare_{stamp}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t.round(4).to_csv(args.out_dir / f"{stem}.csv", index=False)
    plot_acc(t, args.out_dir / f"{stem}_acc.png")
    plot_time(t, args.out_dir / f"{stem}_time.png", k_max)
    save_yaml(
        args.out_dir / f"{stem}.yaml",
        {
            **run_info(args, git=git0),
            "inputs": {
                str(p): file_md5(p) for p in (args.incremental, args.yolo_gpu, args.yolo_cpu)
            },
            "figures": [f"{stem}_acc.png", f"{stem}_time.png"],
            "note": "정확도: 우리·HSV = d1_incremental 현장형, YOLO = Kaggle T4 20회 평균. "
            "시간: 노트북 CPU (YOLO 재학습 1회, 등록 10회 중앙값). "
            "std 의미가 방법마다 다름(std_over 열)",
        },
    )

    show = t.assign(
        acc=(t.acc_bal * 100).round(1),
        base=(t.acc_base * 100).round(1),
        new=(t.acc_new * 100).round(1),
    )
    print(show.pivot_table(index="method", columns="shots", values="acc", sort=False).to_string())
    print(f"\n[K={k_max}] 기존·새·추가 시간(노트북 CPU 초)")
    print(
        show[show.shots == k_max][["method", "base", "new", "add_sec_cpu"]].to_string(index=False)
    )
    print(f"\n[saved] {args.out_dir / stem}.csv / .yaml / _acc.png / _time.png")


if __name__ == "__main__":
    main()
