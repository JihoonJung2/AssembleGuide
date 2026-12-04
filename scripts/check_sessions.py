"""D2 세션 계획 검사: 오류 계획을 실제로 적용해 놓을 수 있는지(판 밖·겹침·받침) 확인하고
촬영용 세션 카드(층별 배치 그림)를 만든다.

오류 적용 규칙 (docs/data_format.md 3절)
  block:X        블록만 X 로 바꿈 (위치 동일)
  position:dx+N  x 로 N칸 밀기 (dx-N, dy+N, dy-N 도 가능)
  rotation:90    올바른 자리의 중심을 기준으로 90도 돌려 놓음 (판 안으로 맞춤)
  layer:1        2층 대신 1층에, 올바른 자리에서 가장 가까운 빈칸에 놓음
  skip           그 단계를 건너뜀
뒤 단계는 기준 블록의 '실제로 놓인' 위치를 기준으로 놓는다 (관계형 설계).

    python scripts/check_sessions.py                      # 검사만
    python scripts/check_sessions.py --cards docs/d2_cards.md
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import replace
from pathlib import Path

import yaml

from assembleguide.common.design import Placement, footprint, load_blocks, load_design, place_step


def parse_errors(plan: str) -> dict[int, tuple[str, str]]:
    """'3:position:dx+1;5:skip' → {3: ('position','dx+1'), 5: ('skip','')}."""
    out = {}
    for item in filter(None, plan.split(";")):
        step, kind, *rest = item.split(":")
        out[int(step)] = (kind, rest[0] if rest else "")
    return out


def free(p: Placement, placed: list[Placement], plate: tuple[int, int]) -> bool:
    w, h = plate
    inside = p.x >= 0 and p.y >= 0 and p.x + p.sx <= w and p.y + p.sy <= h
    taken = {c for q in placed if q.layer == p.layer for c in q.cells()}
    return inside and not (p.cells() & taken)


def apply_error(
    p: Placement, kind: str, arg: str, blocks: dict, placed: list[Placement], plate
) -> Placement | None:
    """올바른 배치 p 에 오류를 적용한 실제 배치 (skip 이면 None)."""
    if kind == "skip":
        return None
    if kind == "block":
        sx, sy = footprint(blocks[arg], p.rot)
        return replace(p, block=arg, sx=sx, sy=sy)
    if kind == "position":
        m = re.fullmatch(r"d([xy])([+-]\d+)", arg)
        if not m:
            raise ValueError(f"position 형식: dx+1 / dy-1 ({arg})")
        d = int(m.group(2))
        return replace(p, x=p.x + d) if m.group(1) == "x" else replace(p, y=p.y + d)
    if kind == "rotation":
        rot = (p.rot + int(arg)) % 180
        sx, sy = footprint(blocks[p.block], rot)
        cx, cy = p.x + p.sx / 2, p.y + p.sy / 2
        x = min(max(round(cx - sx / 2), 0), plate[0] - sx)
        y = min(max(round(cy - sy / 2), 0), plate[1] - sy)
        return replace(p, rot=rot, sx=sx, sy=sy, x=x, y=y)
    if kind == "layer":
        layer = int(arg)
        cands = [
            replace(p, layer=layer, x=x, y=y)
            for x in range(plate[0] - p.sx + 1)
            for y in range(plate[1] - p.sy + 1)
        ]
        cands = [c for c in cands if free(c, placed, plate)]
        if not cands:
            raise ValueError("layer 오류: 빈자리 없음")
        return min(cands, key=lambda c: (abs(c.x - p.x) + abs(c.y - p.y), c.y, c.x))
    raise ValueError(f"알 수 없는 오류 종류: {kind}")


def simulate(design: dict, blocks: dict, plan: str, plate) -> tuple[list[dict], list[str]]:
    """세션 한 개 → 단계별 (올바른 배치, 실제 배치, 오류) 와 문제 목록."""
    errors = parse_errors(plan)
    actual: dict[int, Placement] = {}
    rows, problems = [], []
    start = design.get("start", (0, 0))
    for step in design["steps"]:
        s = step["step"]
        if "ref" in step and step["ref"] not in actual:
            problems.append(f"step {s}: 기준 step {step['ref']} 이 건너뛰어져 놓을 수 없음")
            continue
        ref = actual.get(step.get("ref"))
        spec = step if ref else {**step, "x": start[0], "y": start[1]}
        correct = place_step(spec, blocks, ref)
        kind, arg = errors.get(s, ("none", ""))
        placed = list(actual.values())
        real = correct if kind == "none" else apply_error(correct, kind, arg, blocks, placed, plate)
        if real is not None:
            if not free(real, placed, plate):
                problems.append(f"step {s}: {kind}:{arg} 적용 시 판 밖이거나 겹침")
            below = {c for q in placed if q.layer == real.layer - 1 for c in q.cells()}
            if real.layer > 1 and not (real.cells() & below):
                problems.append(f"step {s}: 아래층 받침 없음")
            actual[s] = real
        rows.append({"step": s, "correct": correct, "real": real, "error": kind, "arg": arg})
    return rows, problems


def draw(placements: list[Placement], plate, layer: int, mark: set[int]) -> list[str]:
    """한 층 그림. 오류 단계는 번호 대신 '*'."""
    w, h = plate
    grid = [["." for _ in range(w)] for _ in range(h)]
    for p in placements:
        if p.layer == layer:
            for x, y in p.cells():
                grid[y][x] = "*" if p.step in mark else str(p.step)
    return [" ".join(r) for r in grid]


def card(row: dict, design: dict, rows: list[dict], plate) -> str:
    """세션 카드 (마크다운)."""
    real = [r["real"] for r in rows if r["real"] is not None]
    mark = {r["step"] for r in rows if r["error"] != "none"}
    lines = [
        f"### {row['session_id']}  ({design['name']}, {row['participant']}, {row['split']}, "
        f"손: {row['hand_condition']})",
        "",
    ]
    steps = []
    for r in rows:
        c, a = r["correct"], r["real"]
        txt = f"{r['step']}. {c.block} → 칸({c.x},{c.y}) {c.layer}층"
        if r["error"] != "none":
            if a is None:
                how = "건너뛰기 (안 놓음)"
            else:
                turn = " (90도 돌려서)" if a.rot != c.rot else ""
                how = f"{a.block} → 칸({a.x},{a.y}) {a.layer}층{turn}"
            txt = f"{r['step']}. **{how}** -> 원래는 {c.block} 칸({c.x},{c.y}) {c.layer}층"
        steps.append(f"- {txt}")
    lines += steps + ["", "```"]
    layers = range(1, design.get("max_layer", 1) + 1)
    pics = [draw(real, plate, L, mark) for L in layers]
    lines.append("   ".join(f"{L}층".ljust(len(pics[0][0])) for L in layers))
    for i in range(plate[1]):
        lines.append("   ".join(p[i] for p in pics))
    lines += ["```", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--sessions", type=Path, default=Path("splits/d2_sessions.csv"))
    ap.add_argument("--designs", type=Path, default=Path("designs"))
    ap.add_argument("--board", type=Path, default=Path("configs/board.yaml"))
    ap.add_argument("--cards", type=Path, default=None, help="세션 카드 마크다운 저장 경로")
    args = ap.parse_args()

    board = yaml.safe_load(args.board.read_text(encoding="utf-8"))
    plate = tuple(board["plate"]["studs"])
    blocks = load_blocks()
    rows = list(csv.DictReader(args.sessions.open(encoding="utf-8")))
    bad, cards = 0, []
    for row in rows:
        design = load_design(args.designs / f"{row['design']}.json")
        steps, problems = simulate(design, blocks, row["error_plan"], plate)
        status = "OK" if not problems else "문제"
        print(
            f"{row['session_id']:12s} {row['hand_condition']:10s} "
            f"{row['error_plan'] or '-':32s} {status}"
        )
        for p in problems:
            print(f"    - {p}")
        bad += bool(problems)
        cards.append(card(row, design, steps, plate))
    if args.cards:
        head = (
            "# D2 세션 카드\n\n`scripts/check_sessions.py --cards` 로 생성. "
            "**위에서부터 순서대로, 적힌 칸에 놓으면 된다.** "
            "`-> 원래는` 이 붙은 줄은 일부러 틀리는 단계 (앞에 적힌 대로 놓기).\n"
            "칸은 (x, y): x 왼쪽→오른쪽 0~11, y 위→아래 0~5. "
            "그림 = 세션이 끝났을 때 판 모습 (숫자 = 단계, `*` = 일부러 틀린 단계).\n\n"
        )
        args.cards.write_text(head + "\n".join(cards), encoding="utf-8")
        print(f"[saved] {args.cards}")
    print(f"세션 {len(rows)}개, 문제 {bad}개")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
